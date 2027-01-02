/**
 * @file Router.ixx
 * @brief Mixture-of-experts router: which experts each token runs, and with what combine weights.
 *
 * Gemma 4's routing chain (Specifications/Notebooks/Gemma4MoE.md Phase 1):
 *   logits           = proj( rms_norm_without_scale( x ) * scale * hidden_size^-0.5 )
 *   weights, indices = top_k( softmax( logits ) ), renormalized, times per_expert_scale[ index ]
 *
 * Qwen's (RouterConfig::withLearnedScales( false ), Specifications/Dnn/Models/Qwen4/Qwen4.md section 3.5):
 *   logits           = proj( x )
 *   weights, indices = top_k( softmax( logits ) ), renormalized
 */

export module Dnn.Components.Router;

import std;
export import Dnn.Components.RouterConfig;

import Dnn.Component;
import Dnn.ComponentType;
import Dnn.CompositeComponent;
import Dnn.Tensor;
import Dnn.ITensor;
import Dnn.TensorTypes;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeTraits;
import Dnn.TensorOps;
import Dnn.Components.RmsNorm;
import Dnn.Components.Linear;
import Compute.DeviceAllocation;
import Compute.DeviceId;
import Compute.DeviceType;
import Compute.DeviceTypeTraits;
import Compute.IExecutionContext;
import Compute.ExecutionContext;
import Compute.ExecutionContextFactory;
import Compute.OperationTraits;
import Compute.CpuMemoryResource;
import Compute.Observation;
import Serialization.ModelArchive;
import Serialization.Mode;
import Serialization.Tensor;
import Serialization.SafeTensors;

namespace Mila::Dnn
{
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Dnn::Serialization;

    /**
     * @brief Routes each token to its top_k experts.
     *
     * The unscaled RMS norm and the learned `scale` are expressed as one `RmsNorm` child whose weight
     * is `scale * hidden_size^-0.5`, derived whenever `scale` is initialized or loaded. That weight is
     * therefore not a parameter of its own: the flat vocabulary is the checkpoint's -- `proj.weight`,
     * `scale`, `per_expert_scale` -- and the derived weight is never written to it.
     *
     * Inference-only. The projection stays unquantized: the router is a precision holdout
     * (MixtureOfExperts.md section 7.5).
     */
    export template<DeviceType TDeviceType, TensorDataType TPrecision>
        requires PrecisionSupportedOnDevice<TPrecision, TDeviceType>
    class Router : public CompositeComponent<TDeviceType, TPrecision>
    {
    public:
        using MR = typename DeviceTypeTraits<TDeviceType>::memory_resource;
        using CompositeComponentBase = CompositeComponent<TDeviceType, TPrecision>;
        using TensorType = Tensor<TPrecision, MR>;
        using IndexTensorType = Tensor<TensorDataType::INT32, MR>;
        using RmsNormType = RmsNorm<TDeviceType, TPrecision>;
        using LinearType = Linear<TDeviceType, TPrecision>;

        /// One call's result. Both views are router-owned and valid until the next forward().
        struct Routing
        {
            TensorType& weights;
            IndexTensorType& indices;
        };

        explicit Router( const std::string& name, const RouterConfig& config, std::optional<DeviceId> device_id = std::nullopt )
            : CompositeComponentBase( name ), config_( config )
        {
            config_.validate();

            createGraph();

            if ( device_id.has_value() )
            {
                if ( device_id->type != TDeviceType )
                {
                    throw std::invalid_argument( "Router: device type mismatch" );
                }

                owned_exec_context_ = createExecutionContext( device_id.value() );
                this->setExecutionContext( owned_exec_context_.get() );
            }
        }

        ~Router() override = default;

        /**
         * @brief Select experts for every token of @p input.
         *
         * @param input [..., hidden_size], the residual stream the router reads unnormalized.
         * @return Combine weights [..., top_k] and expert indices [..., top_k]. Order within a row
         *         carries no meaning: the combine is a sum over the selected experts.
         */
        Routing forward( const TensorType& input )
        {
            if ( !this->isBuilt() )
            {
                throw std::runtime_error( "Router::forward: must be built before use." );
            }

            auto& logits = proj_->forward( routerInput( input ) );

            return route( input, logits );
        }

        /**
         * @brief forward() for each of up to 8 tokens of a multi-token decode, the projection at decode's arithmetic
         *        (Linear::decode, Gemma4Mtp.md 4.7).
         *
         * Each token's logits equal a one-token forward()'s to FP32 rounding, so a token whose top_k-th and next expert
         * are within that rounding of a tie may select the other.
         */
        Routing decodeTokens( const TensorType& input ) requires ( TDeviceType == DeviceType::Cuda || TDeviceType == DeviceType::Metal )
        {
            if ( !this->isBuilt() )
            {
                throw std::runtime_error( "Router::decodeTokens: must be built before use." );
            }

            auto& logits = proj_->decode( routerInput( input ) );

            return route( input, logits );
        }

        /**
         * @brief Install shared slots for every tensor the router writes (pooling); before build().
         *
         * onBuilding() then allocates none of them, after checking each covers the build shape. The slots are owned
         * and counted by the installer.
         *
         * @param normed  [..., hidden_size], the norm's output; null for a router without learned scales, which has
         *                no norm.
         * @param logits  [..., num_experts], the projection's output.
         * @param weights [..., top_k] combine weights.
         * @param indices [..., top_k] expert indices.
         */
        void installSharedOutputs( std::shared_ptr<TensorType> normed, std::shared_ptr<TensorType> logits,
            std::shared_ptr<TensorType> weights, std::shared_ptr<IndexTensorType> indices )
        {
            if ( this->isBuilt() )
            {
                throw std::logic_error( std::format(
                    "Router '{}': installSharedOutputs must be called before build()", this->getName() ) );
            }

            const std::string n = this->getName();

            if ( config_.hasLearnedScales() )
            {
                this->template getComponentAs<RmsNormType>( n + ".norm" )->installSharedOutput( std::move( normed ) );
            }
            else if ( normed )
            {
                throw std::invalid_argument( std::format( "Router '{}': a norm slot for a router with no norm", n ) );
            }

            this->template getComponentAs<LinearType>( n + ".proj" )->installSharedOutput( std::move( logits ) );

            weights_ = std::move( weights );
            indices_ = std::move( indices );
            outputs_installed_ = true;
        }

        std::vector<std::string> getParameterNames() const override
        {
            if ( !config_.hasLearnedScales() )
            {
                return {};
            }

            return { "scale", "per_expert_scale" };
        }

        /// The projection and the two owned vectors, when learned; the norm's derived weight is not counted.
        dim_t parameterCount() const override
        {
            dim_t count = this->template getComponentAs<LinearType>( this->getName() + ".proj" )->parameterCount();

            if ( scale_ )
            {
                count += scale_->size();
            }

            if ( per_expert_scale_ )
            {
                count += per_expert_scale_->size();
            }

            return count;
        }

        void loadParameter( const std::string& name, const ITensorBlob& blob ) override
        {
            if ( !config_.hasLearnedScales() && ( name == "scale" || name == "per_expert_scale" ) )
            {
                throw std::invalid_argument( std::format(
                    "Router '{}': '{}' given to a router without learned scales", this->getName(), name ) );
            }

            if ( name == "scale" )
            {
                this->loadParameterFromBlob( "scale", blob, *scale_, scale_->shape() );
                deriveNormWeight();
            }
            else if ( name == "per_expert_scale" )
            {
                this->loadParameterFromBlob( "per_expert_scale", blob, *per_expert_scale_, per_expert_scale_->shape() );
            }
            else
            {
                CompositeComponentBase::loadParameter( name, blob );
            }
        }

        /**
         * @brief The checkpoint's vocabulary: the projection, then the two owned vectors.
         *
         * Deliberately not the base recursion, which would also write the norm child's derived
         * weight -- a tensor no checkpoint carries and every load would have to ignore.
         */
        void saveFlatTensors(
            Serialization::SafeTensorsWriter& writer,
            const std::string& prefix,
            Serialization::TensorSavePass pass ) const override
        {
            const std::string owned_prefix = prefix.empty() ? std::string{} : prefix + ".";

            this->template getComponentAs<LinearType>( this->getName() + ".proj" )
                ->saveFlatTensors( writer, owned_prefix + "proj", pass );

            if ( !config_.hasLearnedScales() )
            {
                return;
            }

            this->saveParameterToWriter( writer, owned_prefix + "scale", *scale_, pass );
            this->saveParameterToWriter( writer, owned_prefix + "per_expert_scale", *per_expert_scale_, pass );
        }

        const ComponentType getType() const override
        {
            return ComponentType::Router;
        }

        std::vector<ObservableStage> getObservableStages() const override
        {
            // The ids are what a routing trace records (Dnn/Models/Qwen4/Qwen4-MoE.md 7): which experts each token reads.
            return {
                { "weights", ComputePassMask{ ComputePass::Forward } },
                { "indices", ComputePassMask{ ComputePass::Forward } } };
        }

        MemoryStats getMemoryStats() const override
        {
            MemoryStats stats;

            for ( const auto& child : this->getComponents() )
            {
                stats += child->getMemoryStats();
            }

            for ( const ITensor* tensor : { static_cast<const ITensor*>( scale_.get() ),
                                            static_cast<const ITensor*>( per_expert_scale_.get() ) } )
            {
                if ( tensor )
                {
                    stats.device_parameter_bytes += occupiedTensorBytes( *tensor );
                }
            }

            if ( unit_scale_ )
            {
                stats.device_state_bytes += occupiedTensorBytes( *unit_scale_ );
            }

            // Installed slots are owned and counted by the installer.
            if ( !outputs_installed_ )
            {
                if ( weights_ )
                {
                    stats.device_state_bytes += occupiedTensorBytes( *weights_ );
                }

                if ( indices_ )
                {
                    stats.device_state_bytes += occupiedTensorBytes( *indices_ );
                }
            }

            return stats;
        }

        /**
         * @brief What onBuilding() would allocate for this context, without allocating.
         *
         * Children by name, sized as onBuilding() builds them: both read the input shape.
         */
        MemoryStats getRequiredMemory( const BuildContext& context ) const override
        {
            const auto& input_shape = context.inputShape();

            validateInputShape( input_shape );

            const std::string n = this->getName();

            MemoryStats stats;

            if ( config_.hasLearnedScales() )
            {
                stats += this->template getComponentAs<RmsNormType>( n + ".norm" )->getRequiredMemory( context );
            }

            stats += this->template getComponentAs<LinearType>( n + ".proj" )->getRequiredMemory( context );

            const std::size_t granularity = context.getAllocationGranularity();

            // scale and per_expert_scale are two allocations; without them, the unit scale the selection reads is one.
            if ( !config_.hasLearnedScales() )
            {
                if ( !unit_scale_ )
                {
                    stats.device_state_bytes +=
                        occupiedDeviceBytes( storageBytes<TPrecision>( config_.getNumExperts() ), granularity );
                }
            }
            else if ( !scale_ )
            {
                stats.device_parameter_bytes +=
                    context.occupiedParameterBytes( storageBytes<TPrecision>( config_.getHiddenSize() ) )
                    + context.occupiedParameterBytes( storageBytes<TPrecision>( config_.getNumExperts() ) );
            }

            // Installed slots are owned and counted by the installer; the children read the same declaration.
            if ( !outputs_installed_ && !context.hasInstalledOutput() )
            {
                const dim_t routing_elements = routingElements( input_shape );

                stats.device_state_bytes += occupiedDeviceBytes( storageBytes<TPrecision>( routing_elements ), granularity );
                stats.device_state_bytes +=
                    occupiedDeviceBytes( storageBytes<TensorDataType::INT32>( routing_elements ), granularity );
            }

            return stats;
        }

        std::string toString() const override
        {
            std::ostringstream oss;
            oss << "Router: " << this->getName() << std::endl;
            oss << "Hidden size: " << config_.getHiddenSize() << std::endl;
            oss << "Experts: top " << config_.getTopK() << " of " << config_.getNumExperts() << std::endl;

            return oss.str();
        }

    protected:

        void onExecutionContextSet() override
        {
            CompositeComponentBase::onExecutionContextSet();

            operation_ = std::make_shared<OpType>( this->getExecutionContext(), config_ );
        }

        void onBuilding( const BuildContext& context ) override
        {
            const auto& input_shape = context.inputShape();

            validateInputShape( input_shape );

            const std::string n = this->getName();
            auto device = this->getExecutionContext()->getDeviceId();

            if ( config_.hasLearnedScales() )
            {
                norm_ = this->template getComponentAs<RmsNormType>( n + ".norm" );
                norm_->build( context );
            }

            proj_ = this->template getComponentAs<LinearType>( n + ".proj" );
            proj_->build( context );

            if ( config_.hasLearnedScales() )
            {
                if ( !scale_ )
                {
                    scale_ = this->template makeParameter<TensorType>( context, shape_t{ config_.getHiddenSize() }, n + ".scale" );
                    per_expert_scale_ = this->template makeParameter<TensorType>(
                        context, shape_t{ config_.getNumExperts() }, n + ".per_expert_scale" );
                }

                if ( context.shouldInitializeParameters() )
                {
                    fill( *scale_, 1.0f, this->getExecutionContext() );
                    fill( *per_expert_scale_, 1.0f, this->getExecutionContext() );
                }

                deriveNormWeight();
            }
            else if ( !unit_scale_ )
            {
                // The selection multiplies each weight by its expert's scale; one is exact in every precision.
                unit_scale_ = std::make_shared<TensorType>( device, shape_t{ config_.getNumExperts() }, n + ".unit_scale" );
                fill( *unit_scale_, 1.0f, this->getExecutionContext() );
            }

            shape_t logits_shape = input_shape;
            logits_shape.back() = config_.getNumExperts();

            operation_->setParameters( config_.hasLearnedScales() ? per_expert_scale_.get() : unit_scale_.get(), nullptr );
            operation_->build( context.withShape( logits_shape ) );

            shape_t routing_shape = input_shape;
            routing_shape.back() = config_.getTopK();

            if ( outputs_installed_ )
            {
                const dim_t routing_elements = routingElements( input_shape );

                if ( !weights_ || weights_->size() < routing_elements || !indices_ || indices_->size() < routing_elements )
                {
                    throw std::invalid_argument( std::format(
                        "Router '{}': an installed slot is smaller than the build shape requires", n ) );
                }
            }
            else
            {
                weights_ = std::make_shared<TensorType>( device, routing_shape, n + ".weights" );
                indices_ = std::make_shared<IndexTensorType>( device, routing_shape, n + ".indices" );
            }

            weights_view_.emplace( weights_->view( routing_shape ) );
            indices_view_.emplace( indices_->view( routing_shape ) );
        }

        void onTrainingModeChanging( TrainingMode training_mode ) override
        {
            for ( const auto& child : this->getComponents() )
            {
                child->setTrainingMode( training_mode );
            }
        }

        void save_( ModelArchive& archive, SerializationMode mode ) const override
        {
            CompositeComponentBase::save_( archive, mode );

            if ( !config_.hasLearnedScales() )
            {
                return;
            }

            this->saveParameterToArchive( archive, "scale", *scale_ );
            this->saveParameterToArchive( archive, "per_expert_scale", *per_expert_scale_ );
        }

        void load_( ModelArchive& archive, SerializationMode mode ) override
        {
            CompositeComponentBase::load_( archive, mode );

            for ( const auto& parameter_name : getParameterNames() )
            {
                const std::string prefix = "tensors/" + parameter_name;

                if ( !archive.hasFile( prefix + "/data.bin" ) )
                {
                    throw std::runtime_error( std::format(
                        "Router '{}': archive has no blob for '{}'", this->getName(), parameter_name ) );
                }

                auto blob = readTensorBlob<CpuMemoryResource>( archive, prefix );

                loadParameter( parameter_name, blob );
            }
        }

    private:
        using OpType = typename OperationTraits<OperationType::RouterOp, TDeviceType, TPrecision>::type;

        RouterConfig config_;

        std::unique_ptr<IExecutionContext> owned_exec_context_{ nullptr };
        std::shared_ptr<OpType> operation_{ nullptr };

        std::shared_ptr<RmsNormType> norm_{ nullptr };
        std::shared_ptr<LinearType> proj_{ nullptr };

        std::shared_ptr<TensorType> scale_{ nullptr };
        std::shared_ptr<TensorType> per_expert_scale_{ nullptr };

        // Ones, read by the selection in place of per_expert_scale when the router learns no scales. Not a parameter.
        std::shared_ptr<TensorType> unit_scale_{ nullptr };

        // Self-allocated at build, or installed slots (installSharedOutputs) this router views a prefix of.
        std::shared_ptr<TensorType> weights_{ nullptr };
        std::shared_ptr<IndexTensorType> indices_{ nullptr };
        bool outputs_installed_{ false };
        std::optional<TensorType> weights_view_;
        std::optional<IndexTensorType> indices_view_;

        void createGraph()
        {
            const std::string n = this->getName();
            const dim_t hidden_size = config_.getHiddenSize();

            if ( config_.hasLearnedScales() )
            {
                this->addComponent( std::make_shared<RmsNormType>( n + ".norm",
                    RmsNormConfig( shape_t{ hidden_size } ).withEpsilon( config_.getEpsilon() ).withBias( false ) ) );
            }

            this->addComponent( std::make_shared<LinearType>( n + ".proj",
                LinearConfig( hidden_size, config_.getNumExperts() ).withBias( false ) ) );
        }

        // What the projection reads: the scaled norm of the input under Gemma's chain, the input itself under Qwen's.
        const TensorType& routerInput( const TensorType& input )
        {
            if ( !config_.hasLearnedScales() )
            {
                return input;
            }

            return norm_->forward( input );
        }

        // Top_k of the projection's logits into the routing views, shaped as the input.
        Routing route( const TensorType& input, const TensorType& logits )
        {
            shape_t routing_shape = input.shape();
            routing_shape.back() = config_.getTopK();

            if ( weights_view_->shape() != routing_shape )
            {
                weights_view_.emplace( weights_->view( routing_shape ) );
                indices_view_.emplace( indices_->view( routing_shape ) );
            }

            operation_->forward( logits, *weights_view_, *indices_view_ );

            this->publish( ComputePass::Forward, "weights", *weights_view_ );
            this->publish( ComputePass::Forward, "indices", *indices_view_ );

            return { *weights_view_, *indices_view_ };
        }

        // norm weight = scale * hidden_size^-0.5 -- the unscaled norm, the learned scale and the
        // root-size factor folded into the one multiply RmsNorm applies.
        void deriveNormWeight()
        {
            if ( !norm_ || !scale_ )
            {
                throw std::logic_error( std::format(
                    "Router '{}': the norm weight is derived from scale after build", this->getName() ) );
            }

            auto* weight = static_cast<TensorType*>( norm_->getParameters()[ 0 ] );

            // The integer overload computes in double. Clang 22 loses libstdc++'s double overload here, by which modules are imported.
            const float root_size = static_cast<float>( 1.0 / std::sqrt( config_.getHiddenSize() ) );

            copy( *scale_, *weight, this->getExecutionContext() );
            scale( *weight, root_size, *weight, this->getExecutionContext() );
        }

        dim_t routingElements( const shape_t& input_shape ) const
        {
            return elementCount( input_shape ) / config_.getHiddenSize() * config_.getTopK();
        }

        void validateInputShape( const shape_t& input_shape ) const
        {
            if ( input_shape.empty() || input_shape.back() != config_.getHiddenSize() )
            {
                throw std::invalid_argument( std::format(
                    "Router '{}': input must be [..., {}]", this->getName(), config_.getHiddenSize() ) );
            }
        }
    };
}
