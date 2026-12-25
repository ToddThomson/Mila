/**
 * @file Qwen4MeasuredNetwork.h
 * @brief Qwen 4's network built as its model's load builds it, for measurements at the network layer.
 *
 * A network of every expert on the device does not fit the 16 GB card, so a measurement takes the plan's placement:
 * its experts on the device, the rest in pinned host memory, and the n-gram tables mapped from beside the weights.
 * Include after `import Mila;`.
 */

#pragma once

import std;

namespace Mila::Measurement
{
    /**
     * @brief The ranking of each layer's experts beside the weights, or an empty one when the package has none.
     *
     * @param directory The package's directory.
     * @param config    The model's configuration, which gives the ranking's shape.
     * @throws std::runtime_error when the file is there and does not rank this model's experts.
     */
    template<typename TNetwork>
    std::vector<std::int32_t> qwen4ExpertRanking( const std::filesystem::path& directory, const Mila::Dnn::Qwen4Config& config )
    {
        using namespace Mila::Dnn;

        const std::filesystem::path file = directory / TNetwork::kExpertRankingFileName;

        if ( !std::filesystem::exists( file ) )
            return {};

        Serialization::WeightsReader reader( file );
        const auto blob = reader.template readTensorBlob<Compute::CpuMemoryResource>( "expert_ranking" );
        const shape_t expected{ config.getNumLayers(), config.getNumExperts() };
        const shape_t with_draft_head{ config.getNumLayers() + 1, config.getNumExperts() };
        const shape_t& stored = blob.getMetadata().shape;

        if ( blob.getMetadata().dtype != TensorDataType::INT32 || ( stored != expected && stored != with_draft_head ) )
            throw std::runtime_error( std::format( "'{}' does not rank this model's experts", file.string() ) );

        std::vector<std::int32_t> ranking( static_cast<std::size_t>( stored[ 0 ] * stored[ 1 ] ) );
        std::memcpy( ranking.data(), blob.data(), ranking.size() * sizeof( std::int32_t ) );

        return ranking;
    }

    /**
     * @brief Build and load `TNetwork` from the best plan for `request`.
     *
     * @param weights       The package's weights file; the ranking and the n-gram tables are read from beside it.
     * @param config        The network's configuration, its log-likelihood window included.
     * @param request       The deployment asked for, its context length fixed.
     * @param prefill_chunk When given, this prefill chunk instead of the plan's. A longer one gives up experts on the
     *                      device until the network is no larger than the plan; a shorter one keeps the plan's experts.
     * @param chosen        When given, receives the plan's chunking, with the chunk built.
     * @throws std::runtime_error when the planner refuses the request.
     */
    template<typename TNetwork, typename TModel>
    std::unique_ptr<TNetwork> buildQwen4MeasuredNetwork( const std::filesystem::path& weights, const Mila::Dnn::Qwen4Config& config,
        const Mila::Deployment::DeploymentRequest& request, std::optional<Mila::Dnn::dim_t> prefill_chunk = {},
        Mila::Dnn::PrefillChunking* chosen = nullptr )
    {
        using namespace Mila::Dnn;

        const auto planned = TModel::planDeployment( weights, request );

        if ( !planned )
            throw std::runtime_error( std::format( "the planner refuses the measured network: {}", planned.error().toString() ) );

        const Mila::Deployment::DeploymentPlan& plan = planned->best();
        Serialization::WeightsReader reader( weights );

        auto network = std::make_unique<TNetwork>( reader.getWeightsMetadata().model_name, config, plan.device() );

        BuildContext context = plan.buildContext();

        if ( prefill_chunk )
            context = context.withPrefillSize( *prefill_chunk );

        std::optional<dim_t> experts = plan.expertsOnDevice();

        if ( experts )
        {
            const auto ranking = qwen4ExpertRanking<TNetwork>( weights.parent_path(), config );
            network->placeExpertsOnDevice( *experts, ranking );

            while ( *experts > 0 && network->getRequiredMemory( context ).totalDeviceBytes() > plan.footprint().totalDeviceBytes() )
                network->placeExpertsOnDevice( --*experts, ranking );
        }

        if ( chosen != nullptr )
        {
            *chosen = plan.prefillChunking();
            chosen->chunk_rows = static_cast<dim_t>( context.getPrefillSize() );
        }

        network->build( context );
        network->loadParameters( reader );
        network->mapNgramTables( Serialization::PackageFiles::besideWeights( weights ) );

        std::cout << std::format( "  Qwen 4 at context {}: {} experts a layer on the device, prefill chunk {}\n",
            plan.contextLength(), experts ? std::to_string( *experts ) : std::string( "every" ),
            context.getPrefillSize() ) << std::flush;

        return network;
    }
}
