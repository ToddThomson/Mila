/**
 * @file ExpertRoutingObserver.ixx
 * @brief The activation observer that copies every router's expert choice to the host for an ExpertRoutingRecorder.
 *
 * Built on the observation seam (Observability.md 6.3), so a network that records nothing pays nothing.
 * See Specifications/MixtureOfExperts.md 8.1.
 */

export module Dnn.Components.ExpertRoutingObserver;

import std;
import Dnn.Components.ExpertRoutingRecorder;
import Dnn.Components.Router;
import Dnn.Component;
import Dnn.CompositeComponent;
import Dnn.ITensor;
import Dnn.Tensor;
import Dnn.TensorOps;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeTraits;
import Compute.CpuMemoryResource;
import Compute.DeviceType;
import Compute.DeviceTypeTraits;
import Compute.IExecutionContext;
import Compute.Observation;

namespace Mila::Dnn
{
    using namespace Mila::Dnn::Compute;

    /**
     * @brief Copies each router's indices and weights to the host and hands them to a recorder.
     *
     * The network's one activation sink (the sink is per execution context, so attaching this replaces any other
     * observer). Routers publish their weights, then their indices, on ComputePass::Forward whether they run in a
     * prefill or a decode; every other component's Prefill and Decode publications reach the recorder as the labels
     * that say which pass a routing belonged to.
     *
     * Each routing costs one synchronize, after both copies are queued: recording is a measurement, not a mode to run
     * in. While it is attached, decode replay is off (DecodeGraph.md 5.4), so a recorded decode runs the called path.
     */
    export template<DeviceType TDeviceType, TensorDataType TPrecision>
    class ExpertRoutingObserver
    {
    public:

        using MR = typename DeviceTypeTraits<TDeviceType>::memory_resource;
        using NetworkType = CompositeComponent<TDeviceType, TPrecision>;
        using RouterType = Router<TDeviceType, TPrecision>;
        using WeightsTensor = Tensor<TPrecision, MR>;
        using IndicesTensor = Tensor<TensorDataType::INT32, MR>;
        using HostWeights = Tensor<TensorDataType::FP32, CpuMemoryResource>;

        /**
         * @brief Attach a recorder to every router of network: returns how many routers it found.
         *
         * Finding none detaches the observer again, so a dense network is left exactly as it was.
         */
        static std::size_t attach( NetworkType& network, std::shared_ptr<ExpertRoutingRecorder> recorder )
        {
            if ( !recorder )
            {
                throw std::invalid_argument( "ExpertRoutingObserver::attach: no recorder" );
            }

            std::vector<std::string> router_paths;

            findRouters( network, *recorder, router_paths );

            if ( router_paths.empty() )
            {
                return 0;
            }

            IExecutionContext* context = network.getExecutionContext();
            ExpertRoutingObserver sink( recorder, context );

            // Order matters: a later observe replaces the passes of the components it matches, so the routers
            // take Forward after everything has taken Prefill and Decode. Each router is matched by its own path:
            // a path holds no '*', so it matches that component alone.
            const ComputePassMask labelling_passes{ ComputePass::Prefill, ComputePass::Decode };
            const ComputePassMask routing_passes{ ComputePass::Forward };

            network.observe( "*", labelling_passes, sink );

            std::size_t observed = 0;

            for ( const auto& router_path : router_paths )
            {
                observed += network.observe( router_path, routing_passes, sink );
            }

            if ( observed == 0 )
            {
                network.stopObserving();
            }

            return observed;
        }

        ExpertRoutingObserver( std::shared_ptr<ExpertRoutingRecorder> recorder, IExecutionContext* context )
            : recorder_( std::move( recorder ) ), context_( context ), held_( std::make_shared<HeldWeights>() )
        {
        }

        void operator()( std::string_view path, ComputePass pass, std::string_view stage, const ITensor& value ) const
        {
            if ( pass != ComputePass::Forward )
            {
                recorder_->finished( path, pass );

                return;
            }

            if ( stage == "weights" )
            {
                holdWeights( path, value );

                return;
            }

            if ( stage == "indices" )
            {
                recordIndices( path, value );
            }
        }

    private:

        /// A router's weights, copied while its indices are still to come.
        struct HeldWeights
        {
            std::string router_path;
            std::optional<HostWeights> weights;
        };

        /// Every Router below component, by path, each one's expert count handed to the recorder.
        static void findRouters( const NetworkType& component, ExpertRoutingRecorder& recorder,
            std::vector<std::string>& router_paths )
        {
            for ( const auto& child : component.getComponents() )
            {
                if ( !child )
                {
                    continue;
                }

                if ( const auto router = std::dynamic_pointer_cast<RouterType>( child ) )
                {
                    const auto experts = static_cast<std::uint32_t>( router->getConfig().getNumExperts() );

                    recorder.expertCount( router->getName(), experts );
                    router_paths.push_back( router->getName() );
                }
                else if ( const auto composite = std::dynamic_pointer_cast<NetworkType>( child ) )
                {
                    findRouters( *composite, recorder, router_paths );
                }
            }
        }

        void holdWeights( std::string_view path, const ITensor& value ) const
        {
            const auto* typed = dynamic_cast<const WeightsTensor*>( &value );

            if ( typed == nullptr )
            {
                const std::string message = std::format( "{}: router weights are not {} on this device", path,
                    TensorDataTypeTraits<TPrecision>::type_name );

                throw std::runtime_error( message );
            }

            // Queued, not waited for: the indices' copy follows and one synchronize covers both.
            held_->router_path = std::string( path );
            auto host = toHost<TensorDataType::FP32>( *typed, context_ );

            held_->weights.emplace( std::move( host ) );
        }

        void recordIndices( std::string_view path, const ITensor& value ) const
        {
            const auto* typed = dynamic_cast<const IndicesTensor*>( &value );

            if ( typed == nullptr )
            {
                const std::string message = std::format( "{}: router indices are not INT32 on this device", path );

                throw std::runtime_error( message );
            }

            const auto& shape = typed->shape();

            if ( shape.empty() || shape.back() <= 0 )
            {
                return;
            }

            const auto host = toHost<TensorDataType::INT32>( *typed, context_ );

            context_->synchronize();

            const auto top_k = static_cast<std::uint32_t>( shape.back() );
            const auto count = static_cast<std::size_t>( host.size() );
            const auto rows = static_cast<std::uint32_t>( count / top_k );
            const std::span<const std::int32_t> experts( host.data(), count );

            std::span<const float> weights;

            const bool weights_match = held_->weights.has_value()
                && held_->router_path == path
                && static_cast<std::size_t>( held_->weights->size() ) == count;

            if ( weights_match )
            {
                weights = std::span<const float>( held_->weights->data(), count );
            }

            recorder_->routed( path, rows, top_k, experts, weights );

            held_->weights.reset();
            held_->router_path.clear();
        }

        std::shared_ptr<ExpertRoutingRecorder> recorder_;
        IExecutionContext* context_{ nullptr };
        std::shared_ptr<HeldWeights> held_;
    };
}
