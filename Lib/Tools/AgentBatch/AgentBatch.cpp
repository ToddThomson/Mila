/**
 * @file AgentBatch.cpp
 * @brief Times several Qwen 4 35B-A3B agents decoded as one batch, and the same agents taking turns over a SharedModel
 *        with the draft head (Specifications/Direction/DynamicDeployment.md 14.6).
 *
 * The prompts are of one length and the replies of a fixed one, so one position serves the whole batch.
 */

#include <cuda_runtime.h>
#include <algorithm>
#include <cstddef>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <ranges>
#include <sstream>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

import Mila;

#include "Measurement/Qwen4MeasuredNetwork.h"

namespace
{
    namespace fs = std::filesystem;

    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Deployment;
    using namespace Mila::Agents;

    using Clock = std::chrono::steady_clock;
    using ModelType = Qwen4Model<DeviceType::Cuda, TensorDataType::BF16>;
    using NetworkType = Qwen4Transformer<DeviceType::Cuda, TensorDataType::BF16, Quant::Weight::PerGroupInt4<32>,
        EmbeddingTableResidency::File, Quant::KvCache::PerTokenKvFp8<>, Quant::Weight::PerGroupInt8<32>>;
    using Sampler = OperationTraits<OperationType::SamplingOp, DeviceType::Cuda, TensorDataType::BF16>::type;
    using HostTokens = Tensor<TensorDataType::INT32, CpuMemoryResource>;
    using DeviceTokens = Tensor<TensorDataType::INT32, CudaDeviceMemoryResource>;

    struct Options
    {
        fs::path weights;
        std::string model;
        fs::path prompts;
        fs::path output;
        dim_t agents{ 8 };
        dim_t context{ 262144 };
        int reply{ 512 };
        int warm{ 128 };
        std::uint64_t seed{ 1 };

        bool turns{ false };

        /// Prompt tokens of each agent in a prefill chunk; 0 shares the planned chunk among them.
        dim_t chunk{ 0 };

        /// The largest logit's token at every step, and by how much it leads the next: for a batch against each agent alone.
        bool greedy{ false };
    };

    double millisecondsSince( Clock::time_point start )
    {
        return std::chrono::duration<double, std::milli>( Clock::now() - start ).count();
    }

    std::int64_t epochNow()
    {
        return std::chrono::duration_cast<std::chrono::nanoseconds>( std::chrono::system_clock::now().time_since_epoch() ).count();
    }

    struct Prompt
    {
        std::string name;
        std::string role;
        std::vector<std::int32_t> tokens;
    };

    std::vector<Prompt> readPrompts( const fs::path& path, std::string_view role )
    {
        std::ifstream in( path );

        if ( !in )
            throw std::runtime_error( std::format( "cannot read '{}'", path.string() ) );

        std::vector<Prompt> prompts;

        for ( std::string line; std::getline( in, line ); )
        {
            std::istringstream fields( line );
            Prompt prompt;
            std::string ids;

            if ( !std::getline( fields, prompt.name, '\t' ) || !std::getline( fields, prompt.role, '\t' ) || !std::getline( fields, ids ) || prompt.role != role )
                continue;

            std::istringstream values( ids );

            for ( std::int32_t id = 0; values >> id; )
                prompt.tokens.push_back( id );

            prompts.push_back( std::move( prompt ) );
        }

        return prompts;
    }

    template<typename TValue>
    std::string json( const std::vector<TValue>& values )
    {
        std::string text = "[";

        for ( std::size_t i = 0; i < values.size(); ++i )
            text += std::format( "{}{}", i ? "," : "", values[ i ] );

        return text + "]";
    }

    struct Batch
    {
        double prefill_ms{ 0 };
        std::vector<double> at;
        std::vector<std::int64_t> epoch;
        std::vector<std::vector<std::int32_t>> replies;
        std::vector<std::vector<float>> leads;
    };

    class BatchRunner
    {
    public:
        BatchRunner( NetworkType& network, const Qwen4Config& config, DeviceId device, dim_t sequences )
            : network_( network ), device_( device ), sequences_( sequences ),
              sampler_( network.getExecutionContext(), SamplingConfig{}.withVocabularySize( config.getVocabSize() ).withMaximumRows( sequences ) ),
              input_( device, shape_t{ sequences, 1 } )
        {
            if ( cudaMallocHost( &pinned_, sizeof( std::int32_t ) * static_cast<std::size_t>( sequences ) ) != cudaSuccess
                || cudaEventCreateWithFlags( &sampled_, cudaEventDisableTiming ) != cudaSuccess )
                throw std::runtime_error( "no pinned memory or event for the sampled tokens" );
        }

        ~BatchRunner()
        {
            cudaEventDestroy( sampled_ );
            cudaFreeHost( pinned_ );
        }

        BatchRunner( const BatchRunner& ) = delete;
        BatchRunner& operator=( const BatchRunner& ) = delete;

        /// The prompts prefilled together, then @p reply tokens for each, sampled as the model's thinking mode is.
        Batch run( const std::vector<Prompt>& prompts, int reply, std::uint64_t seed )
        {
            const dim_t length = static_cast<dim_t>( prompts.front().tokens.size() );
            std::mt19937_64 generator( seed );
            std::uniform_real_distribution<float> uniform( 0.0f, 1.0f );
            std::vector<float> uniforms( static_cast<std::size_t>( sequences_ ) );
            const SamplingParams sampling{ .temperature = 1.0f, .top_k = 20, .top_p = 0.95f };

            Batch result;
            result.replies.resize( static_cast<std::size_t>( sequences_ ) );

            const auto start = Clock::now();
            const DeviceTokens tokens = promptTokens( prompts );
            const auto& prompt_logits = network_.prefill( tokens );
            network_.synchronize();
            result.prefill_ms = millisecondsSince( start );

            const cudaStream_t stream = static_cast<ExecutionContext<DeviceType::Cuda>*>( network_.getExecutionContext() )->getStream();

            const auto sample = [&]( const auto& logits )
            {
                for ( float& value : uniforms )
                    value = uniform( generator );

                sampler_.enqueueRowsOnDevice( logits, input_, sequences_, sampling, uniforms );
                cudaMemcpyAsync( pinned_, input_.rawData(), sizeof( std::int32_t ) * static_cast<std::size_t>( sequences_ ), cudaMemcpyDeviceToHost, stream );
                cudaEventRecord( sampled_, stream );
            };

            const auto await = [&]
            {
                if ( cudaEventSynchronize( sampled_ ) != cudaSuccess )
                    throw std::runtime_error( "a step failed on the device" );

                result.at.push_back( millisecondsSince( start ) );
                result.epoch.push_back( epochNow() );

                for ( dim_t s = 0; s < sequences_; ++s )
                    result.replies[ static_cast<std::size_t>( s ) ].push_back( pinned_[ s ] );
            };

            sample( prompt_logits );

            // The model's own loop: the next step goes on the stream before the host has the last one's tokens.
            for ( int step = 1; step < reply; ++step )
            {
                network_.tradeExperts( sequences_ );
                const auto& logits = network_.decode( input_, length - 1 + step );
                await();
                sample( logits );
            }

            await();
            network_.synchronize();

            return result;
        }

        /// The prompts prefilled together, then @p reply greedy tokens for each, with each one's lead over the next.
        Batch runGreedy( const std::vector<Prompt>& prompts, int reply )
        {
            const dim_t length = static_cast<dim_t>( prompts.front().tokens.size() );
            Batch result;
            result.replies.resize( static_cast<std::size_t>( sequences_ ) );
            result.leads.resize( static_cast<std::size_t>( sequences_ ) );

            const auto choose = [&]( const auto& logits )
            {
                const auto host = toHost<TensorDataType::FP32>( logits, network_.getExecutionContext() );
                network_.synchronize();
                const dim_t vocabulary = host.size() / sequences_;

                for ( dim_t s = 0; s < sequences_; ++s )
                {
                    const float* row = host.data() + s * vocabulary;
                    const std::ptrdiff_t best = std::max_element( row, row + vocabulary ) - row;
                    float next = std::numeric_limits<float>::lowest();

                    for ( dim_t i = 0; i < vocabulary; ++i )
                    {
                        if ( i != best )
                            next = std::max( next, row[ i ] );
                    }

                    pinned_[ s ] = static_cast<std::int32_t>( best );
                    result.replies[ static_cast<std::size_t>( s ) ].push_back( pinned_[ s ] );
                    result.leads[ static_cast<std::size_t>( s ) ].push_back( row[ best ] - next );
                }

                cudaMemcpy( input_.rawData(), pinned_, sizeof( std::int32_t ) * static_cast<std::size_t>( sequences_ ), cudaMemcpyHostToDevice );
            };

            choose( network_.prefill( promptTokens( prompts ) ) );

            for ( int step = 1; step < reply; ++step )
            {
                network_.tradeExperts( sequences_ );
                choose( network_.decode( input_, length - 1 + step ) );
            }

            return result;
        }

    private:
        DeviceTokens promptTokens( const std::vector<Prompt>& prompts ) const
        {
            const dim_t length = static_cast<dim_t>( prompts.front().tokens.size() );
            HostTokens host( Device::Cpu(), shape_t{ sequences_, length } );

            for ( dim_t s = 0; s < sequences_; ++s )
                std::ranges::copy( prompts[ static_cast<std::size_t>( s ) ].tokens, host.data() + s * length );

            DeviceTokens tokens( device_, host.shape() );
            copy( host, tokens );

            return tokens;
        }

        NetworkType& network_;
        DeviceId device_;
        dim_t sequences_;
        Sampler sampler_;
        DeviceTokens input_;
        std::int32_t* pinned_{ nullptr };
        cudaEvent_t sampled_{ nullptr };
    };

    int runBatch( const Options& options )
    {
        const auto plans = ModelType::planDeployment( options.weights, Mila::Deployment::Request()
            .withWeightQuantization( WeightQuantization::Q4_0Q8_0 ).withKvCacheCompression( KvCacheCompression::FP8 )
            .withContextLength( options.context ).withAllowedDevices( Device::Cuda( 0 ) ) );

        if ( !plans )
            throw std::runtime_error( "the plan was refused: " + plans.error().toString() );

        const Mila::Deployment::Plan& plan = plans->best();
        Serialization::WeightsReader reader( options.weights );
        const Qwen4Config config = Qwen4Config::fromModelSettings( reader.getModelSettings() );
        const std::size_t budget = plan.footprint().totalDeviceBytes();
        const dim_t chunk = options.chunk > 0 ? options.chunk : plan.prefillChunkRows() / options.agents;
        const BuildContext context = plan.buildContext().withShape( shape_t{ options.agents, options.context / options.agents } ).withPrefillSize( chunk );

        NetworkType network( reader.getWeightsMetadata().model_name, config, plan.device() );
        const auto ranking = Mila::Measurement::qwen4ExpertRanking<NetworkType>( options.weights.parent_path(), config );
        dim_t experts = plan.expertsOnDevice().value();
        network.placeExpertsOnDevice( experts, ranking );

        while ( experts > 0 && network.getRequiredMemory( context ).totalDeviceBytes() > budget )
            network.placeExpertsOnDevice( --experts, ranking );

        const std::size_t occupied = network.getRequiredMemory( context ).totalDeviceBytes();
        network.build( context );
        network.loadParameters( reader );
        network.mapNgramTables( Serialization::PackageFiles::besideWeights( options.weights ) );
        network.setDecodeReplay( true );

        std::cout << std::format( "{} agents, {} positions each, prefill chunk {} x {}, {} experts a layer on the device ({} planned), {:.2f} GiB\n", options.agents,
            options.context / options.agents, options.agents, chunk, experts, *plan.expertsOnDevice(), static_cast<double>( occupied ) / ( 1ull << 30 ) ) << std::flush;

        auto prompts = readPrompts( options.prompts, "agent" );
        auto warm = readPrompts( options.prompts, "warm" );

        if ( static_cast<dim_t>( prompts.size() ) < options.agents || warm.empty() )
            throw std::runtime_error( "the prompts file has fewer agents than the batch, or no warm-up prompt" );

        const std::vector<Prompt> every = prompts;
        prompts.resize( static_cast<std::size_t>( options.agents ) );

        for ( std::size_t i = 0; warm.size() < prompts.size(); ++i )
            warm.push_back( warm[ i ] );

        warm.resize( prompts.size() );

        BatchRunner runner( network, config, plan.device(), options.agents );

        if ( options.greedy )
        {
            // One agent: every prompt in turn, each alone.
            std::ofstream out( options.output );

            for ( std::size_t first = 0; first + prompts.size() <= every.size(); first += prompts.size() )
            {
                const Batch replies = runner.runGreedy( { every.begin() + static_cast<std::ptrdiff_t>( first ),
                    every.begin() + static_cast<std::ptrdiff_t>( first + prompts.size() ) }, options.reply );

                for ( std::size_t s = 0; s < replies.replies.size(); ++s )
                    out << std::format( "{{\"name\":\"{}\",\"reply\":{},\"lead\":{}}}\n", every[ first + s ].name, json( replies.replies[ s ] ), json( replies.leads[ s ] ) );
            }

            return 0;
        }

        ( void )runner.run( warm, options.warm, 99 );
        const Batch batch = runner.run( prompts, options.reply, options.seed );

        const double decode_ms = batch.at.back() - batch.at.front();
        const double steps = static_cast<double>( batch.at.size() - 1 );
        std::cout << std::format( "prefill {:.0f} ms, first tokens {:.0f} ms, last agent done {:.0f} ms; {:.2f} ms a step, {:.1f} tok/s in all, {:.1f} each; replayed {}, {} copies, {} traded\n",
            batch.prefill_ms, batch.at.front(), batch.at.back(), decode_ms / steps, 1000.0 * steps * static_cast<double>( options.agents ) / decode_ms,
            1000.0 * steps / decode_ms, network.isDecodeReplayed(), network.expertsCopied(), network.expertsTraded() ) << std::flush;

        if ( !options.output.empty() )
        {
            std::ofstream out( options.output );
            out << std::format( "{{\"agents\":{},\"experts\":{},\"prefill_ms\":{},\"at\":{},\"epoch\":{},\"replies\":[", options.agents, experts, batch.prefill_ms, json( batch.at ), json( batch.epoch ) );

            for ( std::size_t s = 0; s < batch.replies.size(); ++s )
                out << ( s ? "," : "" ) << json( batch.replies[ s ] );

            out << "]}\n";
        }

        return 0;
    }

    /// Each agent's whole reply in turn, its state kept while the others have the device.
    int runTurns( const Options& options )
    {
        Mila::Deployment::Request request;
        request.withKvCacheCompression( KvCacheCompression::FP8 ).withContextLength( options.context ).withAllowedDevices( Device::Cuda( 0 ) );

        // The choice an application makes: with the package's draft head, which an open by request alone leaves out.
        const ChosenDeployment chosen = chooseDeployment( options.model, request, Mila::Deployment::Preferences{ .kv_cache = KvCacheCompression::FP8, .draft_model = true } );

        if ( !chosen.plan || !chosen.plan->speculativeDecode() )
            throw std::runtime_error( "the model was not planned with its draft head" );

        auto shared = std::make_shared<SharedModel>( Agent::Handle::open( options.model, *chosen.plan ) );

        std::cout << std::format( "turns: context {}, {} experts a layer on the device, drafting {}\n", shared->handle().plan().contextLength(),
            shared->handle().plan().expertsOnDevice().value_or( -1 ), shared->handle().plan().speculativeDecode().has_value() ) << std::flush;

        GenerateParams params;
        params.max_new_tokens = options.warm;
        params.sampling = SamplingParams{ .temperature = 1.0f, .top_k = 20, .top_p = 0.95f };
        shared->handle().model().seedSampler( options.seed );

        for ( const Prompt& prompt : readPrompts( options.prompts, "warm" ) )
            ( void )SharedModel::join( shared, TurnPriority::WhenIdle )->generate( prompt.tokens, []( std::int32_t ) {}, params, {} );

        params.max_new_tokens = options.reply;
        std::vector<std::unique_ptr<SharedModel::Seat>> seats;
        std::string out = "[";
        const auto start = Clock::now();
        double decode_ms = 0;
        double tokens = 0;
        dim_t agent = 0;

        for ( const Prompt& prompt : readPrompts( options.prompts, "agent" ) )
        {
            if ( agent++ == options.agents )
                break;

            auto& seat = seats.emplace_back( SharedModel::join( shared, TurnPriority::WhenIdle ) );
            std::vector<double> at;
            std::vector<std::int32_t> reply;
            const double began = millisecondsSince( start );
            ( void )seat->generate( prompt.tokens, [&]( std::int32_t token ) { at.push_back( millisecondsSince( start ) ); reply.push_back( token ); }, params, {} );

            decode_ms += at.back() - at.front();
            tokens += static_cast<double>( at.size() - 1 );
            std::cout << std::format( "agent {} {:10}: first token {:.0f} ms after its turn began, {} tokens at {:.1f} tok/s, done at {:.0f} ms; so far {:.1f} tok/s writing, {:.1f} tok/s with prefills\n", agent, prompt.name,
                at.front() - began, at.size(), 1000.0 * static_cast<double>( at.size() - 1 ) / ( at.back() - at.front() ), at.back(), 1000.0 * tokens / decode_ms,
                1000.0 * ( tokens + static_cast<double>( agent ) ) / at.back() ) << std::flush;
            out += std::format( "{}{{\"name\":\"{}\",\"began\":{},\"at\":{},\"reply\":{}}}", agent > 1 ? "," : "", prompt.name, began, json( at ), json( reply ) );
        }

        if ( !options.output.empty() )
            std::ofstream( options.output ) << out << "]\n";

        return 0;
    }

    Options parse( int argc, char** argv )
    {
        Options options;

        for ( int i = 1; i < argc; ++i )
        {
            const std::string_view argument = argv[ i ];

            if ( argument == "--greedy" ) { options.greedy = true; continue; }

            if ( i + 1 >= argc )
                throw std::invalid_argument( std::format( "{} needs a value", argument ) );

            const std::string value = argv[ ++i ];

            if ( argument == "--weights" )
                options.weights = value;
            else if ( argument == "--turns" )
            {
                options.turns = true;
                options.model = value;
            }
            else if ( argument == "--prompts" )
                options.prompts = value;
            else if ( argument == "--output" )
                options.output = value;
            else if ( argument == "--agents" )
                options.agents = std::stoll( value );
            else if ( argument == "--chunk" )
                options.chunk = std::stoll( value );
            else if ( argument == "--context" )
                options.context = std::stoll( value );
            else if ( argument == "--reply" )
                options.reply = std::stoi( value );
            else if ( argument == "--warm" )
                options.warm = std::stoi( value );
            else if ( argument == "--seed" )
                options.seed = std::stoull( value );
            else
                throw std::invalid_argument( std::format( "unknown argument '{}'", argument ) );
        }

        if ( options.prompts.empty() || options.weights.empty() == options.model.empty() )
        {
            throw std::invalid_argument( "usage: mila-agent-batch ( --weights <qwen4 q4_0-q8_0 weights> | --turns <store name> ) --prompts <prompts.tsv> "
                "[--agents 8] [--chunk <tokens>] [--context 262144] [--reply 512] [--warm 128] [--seed 1] [--greedy] [--output <file.json>]" );
        }

        return options;
    }
}

int main( int argc, char** argv )
{
    try
    {
        const Options options = parse( argc, argv );
        Mila::initialize( 0, std::make_shared<Mila::Logging::ConsoleSink>( Mila::Logging::LogLevel::Warning ) );

        return options.turns ? runTurns( options ) : runBatch( options );
    }
    catch ( const std::exception& error )
    {
        std::cerr << "mila-agent-batch: " << error.what() << '\n';

        return 1;
    }
}
