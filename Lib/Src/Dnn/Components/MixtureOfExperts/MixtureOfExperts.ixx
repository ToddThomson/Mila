/**
 * @file MixtureOfExperts.ixx
 * @brief Mixture-of-experts bank: the stacked experts and the weighted combine, routed from outside.
 *
 * Routing is an input, not a child. Gemma 4 routes on the raw residual while its experts read
 * pre_feedforward_layernorm_2 of it (Specifications/Notebooks/Gemma4MoE.md Phase 1), so a bank that owned its
 * router would need a family-specific two-input signature. The block wires Router beside it.
 */

module;
#include "../Activations/Activation/Kernels/ElementwiseActivation.h"

export module Dnn.Components.MixtureOfExperts;

import std;
export import Dnn.Components.MixtureOfExpertsConfig;

import Dnn.Component;
import Dnn.ComponentType;
import Dnn.Tensor;
import Dnn.ITensor;
import Dnn.TensorTypes;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeTraits;
import Dnn.TensorOps;
import Dnn.ActivationType;
import Dnn.Components.Activation;
import Dnn.Quantization.Weight.Policies;
import Compute.DeviceAllocation;
import Compute.DeviceId;
import Compute.DeviceType;
import Compute.DeviceTypeTraits;
import Compute.IExecutionContext;
import Compute.ExecutionContext;
import Compute.ExecutionContextFactory;
import Compute.OperationTraits;
import Compute.Observation;
import Serialization.ModelArchive;
import Serialization.Metadata;
import Serialization.Mode;
import Serialization.Tensor;
import Serialization.SafeTensors;

namespace Mila::Dnn
{
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Dnn::Serialization;
    using namespace Mila::Dnn::Quant::Weight;

    /**
     * @brief Whether the expert bank implements a weight policy: unquantized, per-group FP4, or Q4_0.
     *
     * Answered at compile time, so a model can refuse a policy before it instantiates a network whose bank would
     * refuse it at construction.
     */
    export template<WeightQuantPolicy TWeightQuantization>
    constexpr bool expertBankImplements = []() constexpr
    {
        if constexpr ( HasInt4Codes<TWeightQuantization> )
        {
            return TWeightQuantization::kQuantizationGroupSize == 32;
        }
        else
        {
            return !TWeightQuantization::kIsQuantized || HasFp4E2M1Codes<TWeightQuantization>;
        }
    }();

    // The staging a bank's operation reads a prefill's host experts through, void where it has none.
    template<typename TOperation>
    struct ExpertStagingOf
    {
        using type = void;
    };

    template<typename TOperation>
        requires requires { typename TOperation::ExpertStagingType; }
    struct ExpertStagingOf<TOperation>
    {
        using type = typename TOperation::ExpertStagingType;
    };

    // What trades a bank's experts between device and host memory, void where nothing does.
    template<typename TOperation>
    struct ExpertTraderOf
    {
        using type = void;
    };

    template<typename TOperation>
        requires requires { typename TOperation::ExpertTraderType; }
    struct ExpertTraderOf<TOperation>
    {
        using type = typename TOperation::ExpertTraderType;
    };

    /**
     * @brief Stacked experts: gate_up_proj [E, 2I, H] and down_proj [E, H, I], checkpoint-named.
     *
     * An expert is a row of these tensors, never an object. Inference-only. Under a per-group policy each row is
     * stored as a Linear weight row of that policy is -- packed codes plus per-group scales, saved as
     * gate_up_proj_scale and down_proj_scale -- and a BF16 source is quantized on load.
     *
     * @tparam TGate Gate activation: Silu (SwiGLU experts) or Gelu (GeGLU experts, Gemma).
     * @tparam TWeightQuantization NoWeightQuant, PerGroupFp4<g> or PerGroupInt4<32>; the operation refuses any other.
     */
    export template<DeviceType TDeviceType, TensorDataType TPrecision, ActivationType TGate = ActivationType::Silu,
        WeightQuantPolicy TWeightQuantization = NoWeightQuant>
        requires PrecisionSupportedOnDevice<TPrecision, TDeviceType>
    class MixtureOfExperts : public Component<TDeviceType, TPrecision>
    {
    public:
        using ComponentBase = Component<TDeviceType, TPrecision>;
        using MR = typename DeviceTypeTraits<TDeviceType>::memory_resource;
        using TensorType = Tensor<TPrecision, MR>;
        using IndexTensorType = Tensor<TensorDataType::INT32, MR>;

        static constexpr bool kIsQuantized = TWeightQuantization::kIsQuantized;
        static constexpr TensorDataType kWeightDtype = kIsQuantized ? TWeightQuantization::kStorageDtype : TPrecision;

        // Two codes a byte with one scale per group: the formats whose rows are Linear per-group rows.
        static constexpr bool kIsPacked = HasFp4E2M1Codes<TWeightQuantization> || HasInt4Codes<TWeightQuantization>;

        using WeightTensorType = Tensor<kWeightDtype, MR>;
        using ScaleTensorType = Tensor<TWeightQuantization::kScaleDtype, MR>;
        using ScratchTensorType = Tensor<TensorDataType::FP32, MR>;

        // Experts placed in host memory live in memory the device reads in place: pinned on CUDA.
        using HostMR = typename DeviceTypeTraits<TDeviceType>::host_staging_memory_resource;
        using HostWeightTensorType = Tensor<kWeightDtype, HostMR>;
        using HostScaleTensorType = Tensor<TWeightQuantization::kScaleDtype, HostMR>;

        explicit MixtureOfExperts( const std::string& name, const MixtureOfExpertsConfig& config,
            std::optional<DeviceId> device_id = std::nullopt )
            : ComponentBase( name ), config_( config )
        {
            config_.validate();

            device_experts_ = config_.getNumExperts();

            if ( device_id.has_value() )
            {
                if ( device_id->type != TDeviceType )
                {
                    throw std::invalid_argument( "MixtureOfExperts: device type mismatch" );
                }

                owned_exec_context_ = createExecutionContext( device_id.value() );
                this->setExecutionContext( owned_exec_context_.get() );
            }
        }

        ~MixtureOfExperts() override
        {
            // The stacks a trade is copying are freed with this bank.
            if constexpr ( kHoldsExpertsInHostMemory )
            {
                if ( operation_ )
                    operation_->waitForTrades();
            }
        }

        /**
         * @brief Run every token through its selected experts and combine.
         *
         * @param input    [..., hidden_size], what the experts read.
         * @param weights  [..., top_k] combine weights, as Router produces them.
         * @param indices  [..., top_k] expert indices, as Router produces them.
         * @return [..., hidden_size], component-owned, valid until the next forward().
         */
        TensorType& forward( const TensorType& input, const TensorType& weights, const IndexTensorType& indices )
        {
            if ( !this->isBuilt() )
            {
                throw std::runtime_error( "MixtureOfExperts::forward: must be built before use." );
            }

            if ( output_view_->shape() != input.shape() )
            {
                output_view_.emplace( output_->view( input.shape() ) );
            }

            operation_->forward( input, weights, indices, *gated_, *output_view_ );

            this->publish( ComputePass::Forward, "output", *output_view_ );

            return *output_view_;
        }

        /**
         * @brief forward() at decode's arithmetic for each of up to 8 tokens of a multi-token decode (Gemma4Mtp.md
         *        4.7): each token's output is the one a one-token forward() gives it, bit for bit.
         *
         * Where forward() over several tokens runs the prefill path, this reads each chosen expert from memory once for
         * every token that chose it.
         *
         * @throws std::invalid_argument for more than 8 tokens.
         */
        TensorType& decodeTokens( const TensorType& input, const TensorType& weights, const IndexTensorType& indices )
        {
            if ( !this->isBuilt() )
            {
                throw std::runtime_error( "MixtureOfExperts::decodeTokens: must be built before use." );
            }

            if ( output_view_->shape() != input.shape() )
            {
                output_view_.emplace( output_->view( input.shape() ) );
            }

            operation_->decode( input, weights, indices, *gated_, *output_view_ );

            this->publish( ComputePass::Forward, "output", *output_view_ );

            return *output_view_;
        }

        /**
         * @brief Host work before a decodeTokens() that is recorded or replayed, outside the recording
         *        (DecodeGraph.md): a bank with host experts takes the staging slots it copies them into. decodeTokens()
         *        does it itself when called, and one bank's call serves every bank of the same staging.
         */
        void prepareDecodeTokens()
        {
            if ( !this->isBuilt() )
            {
                throw std::runtime_error( "MixtureOfExperts::prepareDecodeTokens: must be built before use." );
            }

            if constexpr ( kStagesExperts )
                operation_->prepareDecodeTokens();
        }

        /**
         * @brief Install shared slots for the output and the FP32 gated activations (pooling); before build().
         *
         * onBuilding() then allocates neither, after checking each covers the build shape. The slots are owned and
         * counted by the installer.
         *
         * @param output [..., hidden_size] at least as wide as the build input.
         * @param gated  FP32, at least tokens x top_k x expert_intermediate_size elements.
         */
        void installSharedOutputs( std::shared_ptr<TensorType> output, std::shared_ptr<ScratchTensorType> gated )
        {
            if ( this->isBuilt() )
            {
                throw std::logic_error( std::format(
                    "MixtureOfExperts '{}': installSharedOutputs must be called before build()", this->getName() ) );
            }

            output_ = std::move( output );
            gated_ = std::move( gated );
            outputs_installed_ = true;
        }

        /**
         * @brief Hold only these experts in device memory and the rest in host memory the device reads in place
         *        (Models/Qwen4-MoE.md 8, phase F step 1); before build(). Where an expert is read from changes
         *        nothing it computes.
         *
         * The device holds its experts in ascending order, and so does host memory. A Q4_0 bank on CUDA only.
         *
         * @param experts Distinct expert indices in any order; empty holds every expert in host memory.
         * @throws std::logic_error after build().
         * @throws std::invalid_argument for an index out of range or repeated, or a bank that holds every expert on its
         *         device.
         */
        void placeOnDevice( std::vector<dim_t> experts )
        {
            if ( this->isBuilt() )
            {
                throw std::logic_error( std::format(
                    "MixtureOfExperts '{}': placeOnDevice must be called before build()", this->getName() ) );
            }

            if constexpr ( !kHoldsExpertsInHostMemory )
            {
                throw std::invalid_argument( std::format( "MixtureOfExperts '{}': a {} bank on {} holds every expert in "
                    "device memory", this->getName(), tensorDataTypeToString( kWeightDtype ), deviceTypeToString( TDeviceType ) ) );
            }
            else
            {
                const dim_t count = config_.getNumExperts();

                std::ranges::sort( experts );

                if ( ( !experts.empty() && ( experts.front() < 0 || experts.back() >= count ) )
                     || std::ranges::adjacent_find( experts ) != experts.end() )
                {
                    throw std::invalid_argument( std::format(
                        "MixtureOfExperts '{}': the experts on the device must be distinct indices below {}", this->getName(), count ) );
                }

                device_experts_ = std::ssize( experts );
                slots_.clear();

                if ( device_experts_ == count )
                {
                    return;
                }

                // An expert's slot is its row in the device stack, or the device's count plus its row in host memory.
                slots_.assign( static_cast<std::size_t>( count ), 0 );
                dim_t device_row = 0;
                dim_t host_row = device_experts_;

                for ( dim_t expert = 0; expert < count; ++expert )
                {
                    const bool on_device = device_row < device_experts_ && experts[ static_cast<std::size_t>( device_row ) ] == expert;

                    slots_[ static_cast<std::size_t>( expert ) ] = on_device ? device_row++ : host_row++;
                }
            }
        }

        /// Experts held in device memory; the rest are in host memory. One fewer while a trade is under way.
        dim_t expertsOnDevice() const noexcept
        {
            return device_experts_;
        }

        /// Whether the device stack holds @p expert, an index below the bank's count. While a trade is under way
        /// (installExpertTrader) it may hold neither of the two; a copy the trader keeps elsewhere does not count.
        bool isExpertOnDevice( dim_t expert ) const noexcept
        {
            const std::vector<dim_t>& slots = expertSlots();

            return slots.empty() || slots[ static_cast<std::size_t>( expert ) ] < device_experts_;
        }

        std::vector<std::string> getParameterNames() const override
        {
            return { "gate_up_proj", "down_proj" };
        }

        /// The stored tensors, scales and host memory included, so storage accounting sees every byte.
        std::vector<ITensor*> getParameters() const override
        {
            std::vector<ITensor*> parameters;

            for ( ITensor* tensor : { static_cast<ITensor*>( gate_up_proj_.get() ), static_cast<ITensor*>( gate_up_scale_.get() ),
                                      static_cast<ITensor*>( down_proj_.get() ), static_cast<ITensor*>( down_scale_.get() ),
                                      static_cast<ITensor*>( host_gate_up_proj_.get() ), static_cast<ITensor*>( host_gate_up_scale_.get() ),
                                      static_cast<ITensor*>( host_down_proj_.get() ), static_cast<ITensor*>( host_down_scale_.get() ) } )
            {
                if ( tensor )
                {
                    parameters.push_back( tensor );
                }
            }

            return parameters;
        }

        std::vector<ITensor*> getGradients() const override
        {
            return {};
        }

        /// Logical expert weights, whatever their storage.
        dim_t parameterCount() const override
        {
            return stacks_allocated_
                ? config_.getNumExperts() * 3 * config_.getExpertIntermediateSize() * config_.getHiddenSize()
                : 0;
        }

        void loadParameter( const std::string& name, const ITensorBlob& blob ) override
        {
            const dim_t hidden = config_.getHiddenSize();
            const dim_t intermediate = config_.getExpertIntermediateSize();

            if constexpr ( kHoldsExpertsInHostMemory )
            {
                if ( !slots_.empty() )
                {
                    if ( name != "gate_up_proj" && name != "down_proj" && name != "gate_up_proj_scale" && name != "down_proj_scale" )
                    {
                        throw std::invalid_argument( std::format(
                            "MixtureOfExperts '{}': no parameter named '{}'", this->getName(), name ) );
                    }

                    loadSplit( name, blob, name.starts_with( "gate_up" ), name.ends_with( "_scale" ) );

                    return;
                }
            }

            if ( name == "gate_up_proj" )
            {
                loadProjection( name, blob, *gate_up_proj_, gate_up_scale_.get(), 2 * intermediate, hidden );
            }
            else if ( name == "down_proj" )
            {
                loadProjection( name, blob, *down_proj_, down_scale_.get(), hidden, intermediate );
            }
            else if ( name == "gate_up_proj_scale" || name == "down_proj_scale" )
            {
                ScaleTensorType* scales = name == "gate_up_proj_scale" ? gate_up_scale_.get() : down_scale_.get();

                if ( scales == nullptr )
                {
                    throw std::invalid_argument( std::format(
                        "MixtureOfExperts '{}': received '{}' but this bank stores no scales", this->getName(), name ) );
                }

                this->loadParameterFromBlob( name, blob, *scales, scales->shape() );
            }
            else
            {
                throw std::invalid_argument( std::format(
                    "MixtureOfExperts '{}': no parameter named '{}'", this->getName(), name ) );
            }
        }

        void saveFlatTensors(
            Serialization::SafeTensorsWriter& writer,
            const std::string& prefix,
            Serialization::TensorSavePass pass ) const override
        {
            if constexpr ( kHoldsExpertsInHostMemory )
            {
                if ( !slots_.empty() )
                {
                    saveSplit( writer, prefix + ".gate_up_proj", gate_up_proj_.get(), host_gate_up_proj_.get(), pass );
                    saveSplit( writer, prefix + ".gate_up_proj_scale", gate_up_scale_.get(), host_gate_up_scale_.get(), pass );
                    saveSplit( writer, prefix + ".down_proj", down_proj_.get(), host_down_proj_.get(), pass );
                    saveSplit( writer, prefix + ".down_proj_scale", down_scale_.get(), host_down_scale_.get(), pass );

                    return;
                }
            }

            this->saveParameterToWriter( writer, prefix + ".gate_up_proj", *gate_up_proj_, pass );

            if ( gate_up_scale_ )
            {
                this->saveParameterToWriter( writer, prefix + ".gate_up_proj_scale", *gate_up_scale_, pass );
            }

            this->saveParameterToWriter( writer, prefix + ".down_proj", *down_proj_, pass );

            if ( down_scale_ )
            {
                this->saveParameterToWriter( writer, prefix + ".down_proj_scale", *down_scale_, pass );
            }
        }

        void save_( ModelArchive& archive, SerializationMode /*mode*/ ) const override
        {
            requireNotSplit( "save" );

            SerializationMetadata meta = config_.toMetadata();
            meta.set( "type", "MixtureOfExperts" )
                .set( "version", std::int64_t( 1 ) )
                .set( "name", this->getName() );

            archive.writeMetadata( "meta.json", meta );

            this->saveParameterToArchive( archive, "gate_up_proj", *gate_up_proj_ );
            this->saveParameterToArchive( archive, "down_proj", *down_proj_ );

            if ( gate_up_scale_ && down_scale_ )
            {
                this->saveParameterToArchive( archive, "gate_up_proj_scale", *gate_up_scale_ );
                this->saveParameterToArchive( archive, "down_proj_scale", *down_scale_ );
            }
        }

        DeviceId getDeviceId() const override
        {
            return this->getExecutionContext()->getDeviceId();
        }

        void synchronize() override
        {
            this->getExecutionContext()->synchronize();
        }

        const ComponentType getType() const override
        {
            return ComponentType::MixtureOfExperts;
        }

        std::vector<ObservableStage> getObservableStages() const override
        {
            return { { "output", ComputePassMask{ ComputePass::Forward } } };
        }

        MemoryStats getMemoryStats() const override
        {
            MemoryStats stats;

            for ( const ITensor* parameter : { static_cast<const ITensor*>( gate_up_proj_.get() ), static_cast<const ITensor*>( gate_up_scale_.get() ),
                                               static_cast<const ITensor*>( down_proj_.get() ), static_cast<const ITensor*>( down_scale_.get() ) } )
            {
                if ( parameter )
                {
                    stats.device_parameter_bytes += occupiedTensorBytes( *parameter );
                }
            }

            for ( const ITensor* parameter : { static_cast<const ITensor*>( host_gate_up_proj_.get() ), static_cast<const ITensor*>( host_gate_up_scale_.get() ),
                                               static_cast<const ITensor*>( host_down_proj_.get() ), static_cast<const ITensor*>( host_down_scale_.get() ) } )
            {
                if ( parameter )
                {
                    stats.host_parameter_bytes += hostTensorBytes( *parameter );
                }
            }

            stats.device_inactive_parameter_bytes = inactiveBytes( stats.device_parameter_bytes );

            // Installed slots are owned and counted by the installer.
            if ( !outputs_installed_ )
            {
                for ( const ITensor* tensor : { static_cast<const ITensor*>( output_.get() ), static_cast<const ITensor*>( gated_.get() ) } )
                {
                    if ( tensor )
                    {
                        stats.device_state_bytes += occupiedTensorBytes( *tensor );
                    }
                }
            }

            if ( operation_ )
            {
                stats.device_state_bytes += operation_->getStateMemorySize();
                stats.device_scratch_bytes = occupiedDeviceBytes(
                    operation_->getScratchBytes(), allocationGranularity( this->getDeviceId() ) );
            }

            return stats;
        }

        MemoryStats getRequiredMemory( const BuildContext& context ) const override
        {
            const auto& input_shape = context.inputShape();

            validateInputShape( input_shape );

            MemoryStats stats;

            const std::size_t granularity = context.getAllocationGranularity();

            if ( !stacks_allocated_ )
            {
                const dim_t hidden = config_.getHiddenSize();
                const dim_t intermediate = config_.getExpertIntermediateSize();
                stats.device_parameter_bytes += projectionBytes( 2 * intermediate, hidden, device_experts_, context )
                    + projectionBytes( hidden, intermediate, device_experts_, context );
                stats.device_inactive_parameter_bytes = inactiveBytes( stats.device_parameter_bytes );
                stats.host_parameter_bytes += hostProjectionBytes( 2 * intermediate, hidden, hostRows() )
                    + hostProjectionBytes( hidden, intermediate, hostRows() );
            }

            // Installed slots are owned and counted by the installer.
            if ( !outputs_installed_ && !context.hasInstalledOutput() )
            {
                stats.device_state_bytes +=
                    occupiedDeviceBytes( storageBytes<TPrecision>( elementCount( input_shape ) ), granularity );
                stats.device_state_bytes +=
                    occupiedDeviceBytes( storageBytes<TensorDataType::FP32>( gatedElements( input_shape ) ), granularity );
            }

            if ( operation_ )
            {
                stats.device_state_bytes += operation_->getRequiredStateMemorySize( context );
                stats.device_scratch_bytes = occupiedDeviceBytes( operation_->getRequiredScratchBytes( context ), granularity );
            }

            return stats;
        }

        std::string toString() const override
        {
            std::ostringstream oss;
            oss << "MixtureOfExperts: " << this->getName() << std::endl;
            oss << "Experts: " << config_.getNumExperts() << " x intermediate " << config_.getExpertIntermediateSize()
                << ", top " << config_.getTopK() << " per token" << std::endl;

            return oss.str();
        }

    protected:

        void onExecutionContextSet() override
        {
            operation_ = std::make_shared<OpType>( this->getExecutionContext(), config_ );
        }

        void onBuilding( const BuildContext& context ) override
        {
            const auto& input_shape = context.inputShape();

            validateInputShape( input_shape );

            const dim_t experts = config_.getNumExperts();
            const dim_t hidden = config_.getHiddenSize();
            const dim_t intermediate = config_.getExpertIntermediateSize();
            auto device = this->getExecutionContext()->getDeviceId();

            if ( !stacks_allocated_ )
            {
                // A stack holding no expert is not allocated.
                if ( device_experts_ > 0 )
                {
                    gate_up_proj_ = this->template makeParameter<WeightTensorType>(
                        context, shape_t{ device_experts_, 2 * intermediate, storedColumns( hidden ) }, this->getName() + ".gate_up_proj" );
                    down_proj_ = this->template makeParameter<WeightTensorType>(
                        context, shape_t{ device_experts_, hidden, storedColumns( intermediate ) }, this->getName() + ".down_proj" );

                    if constexpr ( kIsPacked )
                    {
                        gate_up_scale_ = this->template makeParameter<ScaleTensorType>(
                            context, shape_t{ device_experts_, 2 * intermediate, groupsPerRow( hidden ) }, this->getName() + ".gate_up_proj_scale" );
                        down_scale_ = this->template makeParameter<ScaleTensorType>(
                            context, shape_t{ device_experts_, hidden, groupsPerRow( intermediate ) }, this->getName() + ".down_proj_scale" );
                    }
                }

                if constexpr ( kHoldsExpertsInHostMemory )
                {
                    if ( const dim_t in_host = hostRows(); in_host > 0 )
                    {
                        host_gate_up_proj_ = std::make_shared<HostWeightTensorType>(
                            device, shape_t{ in_host, 2 * intermediate, storedColumns( hidden ) }, this->getName() + ".gate_up_proj.host" );
                        host_down_proj_ = std::make_shared<HostWeightTensorType>(
                            device, shape_t{ in_host, hidden, storedColumns( intermediate ) }, this->getName() + ".down_proj.host" );
                        host_gate_up_scale_ = std::make_shared<HostScaleTensorType>(
                            device, shape_t{ in_host, 2 * intermediate, groupsPerRow( hidden ) }, this->getName() + ".gate_up_proj_scale.host" );
                        host_down_scale_ = std::make_shared<HostScaleTensorType>(
                            device, shape_t{ in_host, hidden, groupsPerRow( intermediate ) }, this->getName() + ".down_proj_scale.host" );
                    }
                }

                stacks_allocated_ = true;
            }

            // Packed storage has no meaningful initial value: a quantized bank is filled only by a load.
            if constexpr ( !kIsQuantized )
            {
                if ( context.shouldInitializeParameters() )
                {
                    zero( *gate_up_proj_, this->getExecutionContext() );
                    zero( *down_proj_, this->getExecutionContext() );
                }
            }

            operation_->setParameters( gate_up_proj_.get(), down_proj_.get() );

            if constexpr ( kIsPacked )
            {
                operation_->setWeightScales( gate_up_scale_.get(), down_scale_.get() );
            }

            if constexpr ( kHoldsExpertsInHostMemory )
            {
                if ( !slots_.empty() )
                {
                    operation_->setHostExperts( host_gate_up_proj_.get(), host_down_proj_.get(),
                        host_gate_up_scale_.get(), host_down_scale_.get(), slots_ );
                }
            }

            if constexpr ( kStagesExperts )
            {
                if ( staging_ )
                {
                    operation_->setExpertStaging( staging_, staging_bank_ );
                }
            }

            if constexpr ( kTradesExperts )
            {
                if ( trader_ )
                {
                    operation_->setExpertTrader( trader_, trader_bank_ );
                }
            }

            operation_->build( context );

            if ( outputs_installed_ )
            {
                if ( !output_ || output_->size() < elementCount( input_shape )
                     || !gated_ || gated_->size() < gatedElements( input_shape ) )
                {
                    throw std::invalid_argument( std::format(
                        "MixtureOfExperts '{}': an installed slot is smaller than the build shape requires", this->getName() ) );
                }
            }
            else
            {
                output_ = std::make_shared<TensorType>( device, input_shape, this->getName() + ".output" );
                gated_ = std::make_shared<ScratchTensorType>(
                    device, shape_t{ gatedElements( input_shape ) }, this->getName() + ".gated" );
            }

            output_view_.emplace( output_->view( input_shape ) );
        }

        void onTrainingModeChanging( TrainingMode /*training_mode*/ ) override
        {
        }

    private:
        using OpType = typename OperationTraits<OperationType::MoeOp, TDeviceType, TPrecision>::template op_for<functor_of_t<TGate>, TWeightQuantization>;

        // A bank whose operation reads experts from a second stack in host memory: Q4_0 on CUDA.
        static constexpr bool kHoldsExpertsInHostMemory = requires( OpType& op, ITensor* tensor )
        {
            op.setHostExperts( tensor, tensor, tensor, tensor, std::vector<dim_t>{} );
        };

        MixtureOfExpertsConfig config_;

        // Experts in the device stack; the rest are in the host stack. Each expert's slot, empty when every expert is on
        // the device in order (placeOnDevice); where trades have moved them since, expertSlots().
        dim_t device_experts_{ 0 };
        std::vector<dim_t> slots_;
        bool stacks_allocated_{ false };

        std::shared_ptr<HostWeightTensorType> host_gate_up_proj_{ nullptr };
        std::shared_ptr<HostWeightTensorType> host_down_proj_{ nullptr };
        std::shared_ptr<HostScaleTensorType> host_gate_up_scale_{ nullptr };
        std::shared_ptr<HostScaleTensorType> host_down_scale_{ nullptr };

        std::unique_ptr<IExecutionContext> owned_exec_context_{ nullptr };
        std::shared_ptr<OpType> operation_{ nullptr };

        std::shared_ptr<WeightTensorType> gate_up_proj_{ nullptr };
        std::shared_ptr<WeightTensorType> down_proj_{ nullptr };
        // Per-group policies only, of the policy's scale type.
        std::shared_ptr<ScaleTensorType> gate_up_scale_{ nullptr };
        std::shared_ptr<ScaleTensorType> down_scale_{ nullptr };

        // Self-allocated at build, or installed slots (installSharedOutputs) this bank views a prefix of.
        std::shared_ptr<TensorType> output_{ nullptr };
        std::shared_ptr<ScratchTensorType> gated_{ nullptr };
        bool outputs_installed_{ false };
        std::optional<TensorType> output_view_;

        // A packed blob loads as stored; under a per-group policy a BF16 blob is quantized into the packed storage.
        void loadProjection( const std::string& name, const ITensorBlob& blob, WeightTensorType& target,
            ScaleTensorType* scales, dim_t rows, dim_t columns )
        {
            if constexpr ( kIsPacked )
            {
                if ( blob.getMetadata().dtype != kWeightDtype )
                {
                    const shape_t expected{ config_.getNumExperts(), rows, columns };

                    if ( blob.getMetadata().shape != expected )
                    {
                        throw std::invalid_argument( std::format(
                            "MixtureOfExperts '{}': '{}' must be {} to quantize, got {}",
                            this->getName(), name, shapeToString( expected ), shapeToString( blob.getMetadata().shape ) ) );
                    }

                    operation_->quantize( blob, target, *scales, config_.getNumExperts() * rows, columns );

                    return;
                }
            }

            this->loadParameterFromBlob( name, blob, target, target.shape() );
        }

        // Each expert's slot now: as placed before build(), and as trades have moved them after.
        const std::vector<dim_t>& expertSlots() const noexcept
        {
            if constexpr ( kHoldsExpertsInHostMemory )
            {
                if ( this->isBuilt() )
                    return operation_->expertSlots();
            }

            return slots_;
        }

        // The host stack's rows: the experts it holds, and where the device holds some too, one more that holds none, for
        // a trade to copy into.
        dim_t hostRows() const noexcept
        {
            const dim_t in_host = config_.getNumExperts() - device_experts_;

            return in_host > 0 && device_experts_ > 0 ? in_host + 1 : in_host;
        }

        static dim_t storedColumns( dim_t columns ) noexcept
        {
            if constexpr ( kIsQuantized )
            {
                return columns * TWeightQuantization::kStorageBitsPerElement / 8;
            }
            else
            {
                return columns;
            }
        }

        static dim_t groupsPerRow( dim_t columns ) noexcept
        {
            if constexpr ( kIsPacked )
            {
                return columns / TWeightQuantization::kQuantizationGroupSize;
            }
            else
            {
                return 0;
            }
        }

        // The stacked weight and its scales are two parameter tensors, of the experts the device holds.
        std::size_t projectionBytes( dim_t rows, dim_t columns, dim_t experts, const BuildContext& context ) const
        {
            if ( experts == 0 )
            {
                return 0;
            }

            return context.occupiedParameterBytes( storageBytes<kWeightDtype>( experts * rows * storedColumns( columns ) ) )
                + context.occupiedParameterBytes(
                    storageBytes<TWeightQuantization::kScaleDtype>( experts * rows * groupsPerRow( columns ) ) );
        }

        // The host stack's weight and scales, as hostTensorBytes counts them.
        static std::size_t hostProjectionBytes( dim_t rows, dim_t columns, dim_t experts )
        {
            if ( experts == 0 )
            {
                return 0;
            }

            return storageBytes<kWeightDtype>( experts * rows * storedColumns( columns ) )
                + storageBytes<TWeightQuantization::kScaleDtype>( experts * rows * groupsPerRow( columns ) );
        }

        static std::size_t hostTensorBytes( const ITensor& tensor )
        {
            return tensor.getStorageSize();
        }

        void requireNotSplit( std::string_view caller ) const
        {
            if ( !slots_.empty() )
            {
                throw std::logic_error( std::format( "MixtureOfExperts '{}': {} writes a bank held in one place; this one "
                    "holds {} of its {} experts in host memory", this->getName(), caller,
                    config_.getNumExperts() - device_experts_, config_.getNumExperts() ) );
            }
        }

        /**
         * A split bank's projection or its scales, written as the one tensor of every expert in order that a bank held
         * in one place writes: each expert's rows read from whichever stack holds them, so the file does not depend on
         * where the experts were placed when it was saved. A stack that holds no expert is not allocated, and is null.
         */
        template<TensorDataType TStored>
        void saveSplit( Serialization::SafeTensorsWriter& writer, const std::string& flat_name,
            const Tensor<TStored, MR>* device_stack, const Tensor<TStored, HostMR>* host_stack,
            Serialization::TensorSavePass pass ) const
            requires kHoldsExpertsInHostMemory
        {
            const dim_t experts = config_.getNumExperts();
            const ITensor& one_stack = device_experts_ < experts
                ? static_cast<const ITensor&>( *host_stack ) : static_cast<const ITensor&>( *device_stack );

            shape_t shape = one_stack.shape();
            const std::size_t row_bytes = one_stack.getStorageSize() / static_cast<std::size_t>( shape[ 0 ] );
            shape[ 0 ] = experts;

            if ( pass == Serialization::TensorSavePass::Declare )
            {
                writer.declareTensor( flat_name, TStored, shape );

                return;
            }

            operation_->finishTrades();
            const std::vector<dim_t>& slots = expertSlots();

            std::optional<Tensor<TStored, HostMR>> device_rows;

            if ( device_experts_ > 0 )
            {
                device_rows.emplace( device_stack->getDeviceId(), device_stack->shape() );

                // copy() synchronizes the device-to-host path itself, so the rows are present before they are read.
                copy( *device_stack, *device_rows );
            }

            std::vector<std::byte> bank( row_bytes * static_cast<std::size_t>( experts ) );

            for ( dim_t expert = 0; expert < experts; ++expert )
            {
                const dim_t slot = slots[ static_cast<std::size_t>( expert ) ];
                const bool on_device = slot < device_experts_;
                const auto* stack = static_cast<const std::byte*>( on_device ? device_rows->rawData() : host_stack->rawData() );
                const dim_t row = on_device ? slot : slot - device_experts_;

                std::memcpy( bank.data() + static_cast<std::size_t>( expert ) * row_bytes,
                    stack + static_cast<std::size_t>( row ) * row_bytes, row_bytes );
            }

            writer.writeTensorData( flat_name, bank.data(), bank.size() );
        }

        /**
         * A split bank's projection or its scales, each run of experts whose slots follow one another in one stack
         * quantized or copied as one. A BF16 projection is quantized; the bank's own format is copied.
         */
        void loadSplit( const std::string& name, const ITensorBlob& blob, bool gate_up, bool scales )
            requires kHoldsExpertsInHostMemory
        {
            const dim_t experts = config_.getNumExperts();
            const dim_t rows = gate_up ? 2 * config_.getExpertIntermediateSize() : config_.getHiddenSize();
            const dim_t columns = gate_up ? config_.getHiddenSize() : config_.getExpertIntermediateSize();
            const auto& metadata = blob.getMetadata();

            const bool quantizes = !scales && metadata.dtype == TensorDataType::BF16;
            const TensorDataType stored = scales ? TWeightQuantization::kScaleDtype : kWeightDtype;
            const shape_t expected{ experts, rows, quantizes ? columns : scales ? groupsPerRow( columns ) : storedColumns( columns ) };

            if ( ( !quantizes && metadata.dtype != stored ) || metadata.shape != expected )
            {
                throw std::invalid_argument( std::format( "MixtureOfExperts '{}': '{}' must be {} {}, got {} {}",
                    this->getName(), name, quantizes ? "BF16" : tensorDataTypeToString( stored ), shapeToString( expected ),
                    tensorDataTypeToString( metadata.dtype ), shapeToString( metadata.shape ) ) );
            }

            const std::size_t code_bytes = storageBytes<kWeightDtype>( rows * storedColumns( columns ) );
            const std::size_t scale_bytes = storageBytes<TWeightQuantization::kScaleDtype>( rows * groupsPerRow( columns ) );
            const std::size_t source_bytes = quantizes ? storageBytes<TensorDataType::BF16>( rows * columns )
                : scales ? scale_bytes : code_bytes;
            const auto* source = static_cast<const std::byte*>( blob.data() );

            operation_->finishTrades();
            operation_->dropExpertCopies();
            const std::vector<dim_t>& slots = expertSlots();

            const auto stackRow = [&]( dim_t expert, bool of_scales ) -> std::byte*
            {
                const dim_t slot = slots[ static_cast<std::size_t>( expert ) ];
                const bool on_device = slot < device_experts_;
                const dim_t row = on_device ? slot : slot - device_experts_;

                ITensor* stack = on_device
                    ? ( of_scales ? static_cast<ITensor*>( gate_up ? gate_up_scale_.get() : down_scale_.get() )
                                  : static_cast<ITensor*>( gate_up ? gate_up_proj_.get() : down_proj_.get() ) )
                    : ( of_scales ? static_cast<ITensor*>( gate_up ? host_gate_up_scale_.get() : host_down_scale_.get() )
                                  : static_cast<ITensor*>( gate_up ? host_gate_up_proj_.get() : host_down_proj_.get() ) );

                return static_cast<std::byte*>( stack->rawData() ) + static_cast<std::size_t>( row ) * ( of_scales ? scale_bytes : code_bytes );
            };

            for ( dim_t first = 0; first < experts; )
            {
                const bool on_device = slots[ static_cast<std::size_t>( first ) ] < device_experts_;
                dim_t end = first + 1;

                while ( end < experts && slots[ static_cast<std::size_t>( end ) ] == slots[ static_cast<std::size_t>( end - 1 ) ] + 1
                        && ( slots[ static_cast<std::size_t>( end ) ] < device_experts_ ) == on_device )
                {
                    ++end;
                }

                const std::byte* run_source = source + static_cast<std::size_t>( first ) * source_bytes;

                if ( quantizes )
                {
                    operation_->quantizeRows( run_source, stackRow( first, false ), stackRow( first, true ),
                        ( end - first ) * rows, columns );
                }
                else
                {
                    operation_->copyRows( run_source, stackRow( first, scales ), static_cast<std::size_t>( end - first ) * source_bytes );
                }

                first = end;
            }
        }

        // One gated row per token and selected expert, as wide as an expert's intermediate.
        dim_t gatedElements( const shape_t& input_shape ) const
        {
            return elementCount( input_shape ) / config_.getHiddenSize() * config_.getTopK() * config_.getExpertIntermediateSize();
        }

        // A token reads top_k of the experts' equal rows at most from the device; the rest are resident and untouched.
        std::size_t inactiveBytes( std::size_t device_parameter_bytes ) const noexcept
        {
            const auto experts = static_cast<std::size_t>( device_experts_ );

            if ( experts == 0 )
            {
                return 0;
            }

            return device_parameter_bytes / experts * ( experts - std::min( experts, static_cast<std::size_t>( config_.getTopK() ) ) );
        }

        void validateInputShape( const shape_t& input_shape ) const
        {
            if ( input_shape.empty() || input_shape.back() != config_.getHiddenSize() )
            {
                throw std::invalid_argument( std::format(
                    "MixtureOfExperts '{}': input must be [..., {}]", this->getName(), config_.getHiddenSize() ) );
            }
        }

    public:
        /// The staging a prefill reads this bank's host experts through (Models/Qwen4-MoE.md 6); void where none.
        using ExpertStagingType = typename ExpertStagingOf<OpType>::type;

        /// A bank whose host experts a long prefill can copy to the device: Q4_0 on CUDA.
        static constexpr bool kStagesExperts = kHoldsExpertsInHostMemory && !std::is_void_v<ExpertStagingType>;

        /**
         * @brief The bytes of each stack this bank holds in host memory at the current placement, one allocation each:
         *        gate_up codes and scales, then down codes and scales, with the row a trade copies into. Empty when every
         *        expert is on the device.
         */
        std::vector<std::size_t> hostStackBytes() const
        {
            if constexpr ( kHoldsExpertsInHostMemory )
            {
                const dim_t in_host = hostRows();

                if ( !slots_.empty() && in_host != 0 )
                {
                    const dim_t hidden = config_.getHiddenSize();
                    const dim_t intermediate = config_.getExpertIntermediateSize();

                    return {
                        storageBytes<kWeightDtype>( in_host * 2 * intermediate * storedColumns( hidden ) ),
                        storageBytes<TWeightQuantization::kScaleDtype>( in_host * 2 * intermediate * groupsPerRow( hidden ) ),
                        storageBytes<kWeightDtype>( in_host * hidden * storedColumns( intermediate ) ),
                        storageBytes<TWeightQuantization::kScaleDtype>( in_host * hidden * groupsPerRow( intermediate ) ) };
                }
            }

            return {};
        }

        /**
         * @brief The bytes of a staging slot this bank's host experts take at the current placement, 0 when every
         *        expert is on the device or the bank cannot stage.
         */
        std::size_t stagingSlotBytes() const
        {
            if constexpr ( kStagesExperts )
            {
                // The operation copies the host stacks in the order they are listed.
                if ( const std::vector<std::size_t> regions = hostStackBytes(); !regions.empty() )
                    return ExpertStagingType::requiredSlotBytes( regions );
            }

            return 0;
        }

        /**
         * @brief Read a long prefill's host experts through @p staging, as bank @p bank in the order a prefill runs the
         *        banks, before build(). The output is the in-place read's, bit for bit.
         */
        template<typename TStaging>
            requires kStagesExperts && std::same_as<TStaging, ExpertStagingType>
        void installExpertStaging( std::shared_ptr<TStaging> staging, std::size_t bank )
        {
            staging_ = std::move( staging );
            staging_bank_ = bank;
        }

        /// What moves this bank's experts between device and host memory as decode uses them; void where nothing does.
        using ExpertTraderType = typename ExpertTraderOf<OpType>::type;

        /// A bank whose experts can change places after build(): Q4_0 on CUDA.
        static constexpr bool kTradesExperts = kHoldsExpertsInHostMemory && !std::is_void_v<ExpertTraderType>;

        /**
         * @brief Let @p trader move this bank's experts, as its bank @p bank, before build(): the experts decode uses most
         *        go to device memory in exchange for ones used less. Where an expert is read from changes nothing the bank
         *        computes. A bank that holds every expert in one place is left as it is.
         */
        template<typename TTrader>
            requires kTradesExperts && std::same_as<TTrader, ExpertTraderType>
        void installExpertTrader( std::shared_ptr<TTrader> trader, std::size_t bank )
        {
            trader_ = std::move( trader );
            trader_bank_ = bank;
        }

    private:
        // Installed by installExpertStaging, handed to the operation at build.
        std::shared_ptr<std::conditional_t<kStagesExperts, ExpertStagingType, int>> staging_;
        std::size_t staging_bank_{ 0 };

        // Installed by installExpertTrader, handed to the operation at build.
        std::shared_ptr<std::conditional_t<kTradesExperts, ExpertTraderType, int>> trader_;
        std::size_t trader_bank_{ 0 };
    };
}
