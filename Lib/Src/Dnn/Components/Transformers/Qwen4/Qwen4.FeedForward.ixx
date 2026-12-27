/**
 * @file Qwen4.FeedForward.ixx
 * @brief Qwen 4's sparse feed-forward: routed SwiGLU experts beside one shared expert under a per-token sigmoid gate,
 *        as one component named ffn.
 */

export module Dnn.Components.Qwen4FeedForward;

import std;
import Dnn.Tensor;
import Dnn.TensorTypes;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeTraits;
import Dnn.ActivationType;
import Dnn.Component;
import Dnn.ComponentType;
import Dnn.CompositeComponent;
import Compute.DeviceId;
import Compute.DeviceType;
import Compute.DeviceTypeTraits;
import Compute.IExecutionContext;
import Compute.ExecutionContextFactory;
import Dnn.Components.GatedMLP;
import Dnn.Components.Router;
import Dnn.Components.MixtureOfExperts;
import Dnn.Components.SharedExpertGate;
import Dnn.Components.Qwen4Config;
import Dnn.Components.Qwen4BlockWorkspace;
import Dnn.Quantization.Weight.Policies;

namespace Mila::Dnn
{
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Dnn::Quant::Weight;

    /**
     * @brief y = routed( x ) + sigmoid( x . w ) * shared( x ), the feed-forward of every Qwen 4 layer.
     *
     * The router is Qwen's bare chain: the projection, softmax over all experts, top-k, renormalized
     * (Specifications/Dnn/Models/Qwen4/Qwen4.md 3.5). It reads the gated residual's output directly; no norm sits between the two.
     * Children are named as the converter writes them: `router`, `experts`, `shared` and `shared_gate`.
     *
     * @tparam TExpertQuantization The routed bank's weight policy, constrained to those the bank implements.
     * @tparam TDenseQuantization The shared expert's weight policy. The router and the gate stay at the activation
     *         precision (Dnn/Models/Qwen4/Qwen4-MoE.md 9, decision 2).
     */
    export template<DeviceType TDeviceType, TensorDataType TPrecision, WeightQuantPolicy TExpertQuantization = NoWeightQuant,
        WeightQuantPolicy TDenseQuantization = NoWeightQuant>
        requires PrecisionSupportedOnDevice<TPrecision, TDeviceType> && expertBankImplements<TExpertQuantization>
    class Qwen4FeedForward : public CompositeComponent<TDeviceType, TPrecision>
    {
    public:
        using MR = typename DeviceTypeTraits<TDeviceType>::memory_resource;
        using CompositeComponentBase = CompositeComponent<TDeviceType, TPrecision>;
        using TensorType = Tensor<TPrecision, MR>;
        using RouterType = Router<TDeviceType, TPrecision>;
        using ExpertsType = MixtureOfExperts<TDeviceType, TPrecision, ActivationType::Silu, TExpertQuantization>;
        using SharedExpertType = GatedMLP<TDeviceType, TPrecision, ActivationType::Silu, TDenseQuantization>;
        using SharedGateType = SharedExpertGate<TDeviceType, TPrecision>;

        Qwen4FeedForward( const std::string& name, const Qwen4Config& config, std::optional<DeviceId> device_id = std::nullopt )
            : CompositeComponentBase( name ), config_( config )
        {
            createGraph();

            if ( device_id.has_value() )
            {
                if ( device_id->type != TDeviceType )
                {
                    throw std::invalid_argument( "Qwen4FeedForward: device type mismatch" );
                }

                owned_exec_context_ = createExecutionContext( device_id.value() );
                this->setExecutionContext( owned_exec_context_.get() );
            }
        }

        /**
         * @param input [..., H], the gated residual's read of the streams.
         * @return [..., H], the shared gate's output view, valid until the next call.
         */
        TensorType& forward( const TensorType& input )
        {
            // decode() is GatedMLP's capture-free inference path, so it serves prefill too.
            auto& shared = shared_->decode( input );

            auto routing = router_->forward( input );
            auto& routed = experts_->forward( input, routing.weights, routing.indices );

            return shared_gate_->forward( input, routed, shared );
        }

        /**
         * @brief forward() for the few tokens of a multi-token decode, each at a one-token forward()'s arithmetic
         *        (Gemma4Mtp.md 4.7).
         *
         * @param input [..., H] of at most 8 tokens.
         */
        TensorType& decodeTokens( const TensorType& input )
        {
            auto& shared = shared_->decodeTokens( input );

            auto routing = router_->decodeTokens( input );
            auto& routed = experts_->decodeTokens( input, routing.weights, routing.indices );

            return shared_gate_->forward( input, routed, shared );
        }

        /**
         * @brief Take every output of the router, the bank, the shared expert and its gate from the transformer's
         *        workspace (pooling); before build(). The router is Qwen's bare chain, so it has no norm slot.
         */
        void installSharedWorkspace( const Qwen4BlockWorkspace<TDeviceType, TPrecision>& workspace )
        {
            if ( this->isBuilt() )
            {
                throw std::logic_error( std::format(
                    "Qwen4FeedForward '{}': installSharedWorkspace must be called before build()", this->getName() ) );
            }

            router()->installSharedOutputs( nullptr, workspace.router_logits, workspace.routing_weights, workspace.routing_indices );
            experts()->installSharedOutputs( workspace.experts_output, workspace.expert_gated );
            shared()->installSharedOutputs( workspace.shared_gate_up, workspace.shared_activated, workspace.shared_down );
            sharedGate()->installSharedOutput( workspace.ffn_output );
        }

        const ComponentType getType() const override
        {
            return ComponentType::MixtureOfExperts;
        }

        MemoryStats getMemoryStats() const override
        {
            MemoryStats stats;

            for ( const auto& child : this->getComponents() )
                stats += child->getMemoryStats();

            return stats;
        }

        /**
         * @brief What onBuilding() would allocate for this context, without allocating.
         */
        MemoryStats getRequiredMemory( const BuildContext& context ) const override
        {
            MemoryStats stats;

            stats += router()->getRequiredMemory( context );
            stats += experts()->getRequiredMemory( context );
            stats += shared()->getRequiredMemory( context );
            stats += sharedGate()->getRequiredMemory( context );

            return stats;
        }

        std::shared_ptr<RouterType> router() const
        {
            return this->template getComponentAs<RouterType>( this->getName() + ".router" );
        }

        std::shared_ptr<ExpertsType> experts() const
        {
            return this->template getComponentAs<ExpertsType>( this->getName() + ".experts" );
        }

        std::shared_ptr<SharedExpertType> shared() const
        {
            return this->template getComponentAs<SharedExpertType>( this->getName() + ".shared" );
        }

        std::shared_ptr<SharedGateType> sharedGate() const
        {
            return this->template getComponentAs<SharedGateType>( this->getName() + ".shared_gate" );
        }

    protected:

        void onBuilding( const BuildContext& context ) override
        {
            router_ = router();
            router_->build( context );

            experts_ = experts();
            experts_->build( context );

            shared_ = shared();
            shared_->build( context );

            shared_gate_ = sharedGate();
            shared_gate_->build( context );
        }

        void onTrainingModeChanging( TrainingMode training_mode ) override
        {
            for ( const auto& child : this->getComponents() )
                child->setTrainingMode( training_mode );
        }

    private:
        Qwen4Config config_;

        std::shared_ptr<RouterType> router_{ nullptr };
        std::shared_ptr<ExpertsType> experts_{ nullptr };
        std::shared_ptr<SharedExpertType> shared_{ nullptr };
        std::shared_ptr<SharedGateType> shared_gate_{ nullptr };

        std::unique_ptr<IExecutionContext> owned_exec_context_{ nullptr };

        void createGraph()
        {
            const std::string n = this->getName();
            const dim_t model_dim = config_.getModelDim();

            this->addComponent( std::make_shared<RouterType>( n + ".router", config_.getRouterConfig() ) );
            this->addComponent( std::make_shared<ExpertsType>( n + ".experts", config_.getExpertsConfig() ) );
            this->addComponent( std::make_shared<SharedExpertType>( n + ".shared",
                GatedMLPConfig( model_dim, config_.getSharedExpertHiddenDimension() ) ) );
            this->addComponent( std::make_shared<SharedGateType>( n + ".shared_gate", config_.getSharedExpertGateConfig() ) );
        }
    };
}
