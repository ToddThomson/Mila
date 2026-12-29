/**
 * @file ExpertRoutingRecorder.cpp
 * @brief Records which experts Qwen 4 35B-A3B or Gemma 4 26B-A4B routes each token to, layer by layer, as .mert traces for
 *        expert_cache_report.py (Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md 7, Gemma/Gemma4Experts.md 5).
 *
 * Reads the routers' published ids through the model's observer; nothing in the library records. Decode replay is
 * off while recording, since an observer needs every step called.
 */

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

import Mila;

namespace
{
    namespace fs = std::filesystem;

    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Deployment;

    using Clock = std::chrono::steady_clock;
    using ModelType = LanguageModel<DeviceType::Cuda, TensorDataType::BF16>;
    using IndexTensor = Tensor<TensorDataType::INT32, CudaDeviceMemoryResource>;
    using HostIndexTensor = Tensor<TensorDataType::INT32, CpuMemoryResource>;

    // The record layout expert_cache_report.py reads (FORMAT_VERSION 1).
    constexpr char kMagic[ 8 ] = { 'M', 'I', 'L', 'A', 'X', 'R', 'T', '\0' };
    constexpr std::uint16_t kFormatVersion = 1;
    constexpr std::uint8_t kRecordTag = 1;
    constexpr std::uint8_t kRecordRouting = 2;
    constexpr std::uint8_t kRecordLayer = 3;
    constexpr std::uint8_t kPassPrefill = 1;
    constexpr std::uint8_t kPassDecode = 2;

    // The most tokens the head drafts a round, as mila-qwen4-draft-rate's default.
    constexpr dim_t kDrafts = 6;

    struct Options
    {
        fs::path weights;

        /// The draft head's weights, to record its routing beside the layers'; empty decodes without one.
        fs::path head;
        fs::path prompts;
        fs::path output;
        dim_t context{ 2048 };
        std::uint64_t seed{ 1 };
    };

    /// A model ready to record, with what the traces and the replies need to know of it.
    struct Recorded
    {
        std::unique_ptr<ModelType> model;
        dim_t experts{ 0 };

        /// The publisher's recommended sampling.
        GenerateParams params;
    };

    /// What one router chose for the rows of one pass.
    struct Routing
    {
        std::string layer;
        std::uint8_t top_k{ 0 };
        std::vector<std::int32_t> ids;
    };

    struct Prompt
    {
        std::string session;
        std::string role;
        std::vector<std::int32_t> tokens;
    };

    /// One .mert file: a tag, then each layer named before its first routing.
    class TraceWriter
    {
    public:
        TraceWriter( const fs::path& path, const std::string& session, const std::string& role )
            : out_( path, std::ios::binary )
        {
            if ( !out_ )
                throw std::runtime_error( std::format( "cannot write '{}'", path.string() ) );

            out_.write( kMagic, sizeof( kMagic ) );
            put<std::uint16_t>( kFormatVersion );
            put<std::uint16_t>( 0 );
            put<std::uint8_t>( kRecordTag );
            text( session );
            text( role );
        }

        void routing( std::uint8_t pass, const std::string& layer, std::uint16_t experts, std::uint8_t top_k,
            const std::vector<std::int32_t>& ids )
        {
            auto [ entry, added ] = layers_.try_emplace( layer, static_cast<std::uint16_t>( layers_.size() ) );

            if ( added )
            {
                put<std::uint8_t>( kRecordLayer );
                put<std::uint16_t>( entry->second );
                text( layer );
            }

            put<std::uint8_t>( kRecordRouting );
            put<std::uint8_t>( pass );
            put<std::uint16_t>( entry->second );
            put<std::uint16_t>( experts );
            put<std::uint8_t>( top_k );
            put<std::uint32_t>( static_cast<std::uint32_t>( ids.size() / top_k ) );
            put<std::uint8_t>( 0 );

            for ( const std::int32_t id : ids )
                put<std::uint16_t>( static_cast<std::uint16_t>( id ) );
        }

    private:
        template<typename T>
        void put( T value )
        {
            out_.write( reinterpret_cast<const char*>( &value ), sizeof( T ) );
        }

        void text( const std::string& value )
        {
            put<std::uint16_t>( static_cast<std::uint16_t>( value.size() ) );
            out_.write( value.data(), static_cast<std::streamsize>( value.size() ) );
        }

        std::ofstream out_;
        std::map<std::string, std::uint16_t> layers_;
    };

    /// One prompt a line: session, role and the token ids, tab separated, the ids space separated.
    std::vector<Prompt> readPrompts( const fs::path& path )
    {
        std::ifstream in( path );

        if ( !in )
            throw std::runtime_error( std::format( "cannot read '{}'", path.string() ) );

        std::vector<Prompt> prompts;
        std::string line;

        while ( std::getline( in, line ) )
        {
            if ( line.empty() )
                continue;

            const auto first = line.find( '\t' );
            const auto second = line.find( '\t', first + 1 );

            if ( first == std::string::npos || second == std::string::npos )
                throw std::runtime_error( std::format( "'{}': a line without session, role and ids", path.string() ) );

            Prompt prompt{ line.substr( 0, first ), line.substr( first + 1, second - first - 1 ), {} };
            std::istringstream ids( line.substr( second + 1 ) );
            std::int32_t id = 0;

            while ( ids >> id )
                prompt.tokens.push_back( id );

            prompts.push_back( std::move( prompt ) );
        }

        return prompts;
    }

    Options parse( int argc, char** argv )
    {
        Options options;

        for ( int i = 1; i < argc; ++i )
        {
            const std::string_view argument = argv[ i ];

            auto value = [&]() -> std::string
            {
                if ( i + 1 >= argc )
                    throw std::invalid_argument( std::format( "{} needs a value", argument ) );

                return argv[ ++i ];
            };

            if ( argument == "--weights" )
                options.weights = value();
            else if ( argument == "--head" )
                options.head = value();
            else if ( argument == "--prompts" )
                options.prompts = value();
            else if ( argument == "--output" )
                options.output = value();
            else if ( argument == "--context" )
                options.context = std::stoll( value() );
            else if ( argument == "--seed" )
                options.seed = std::stoull( value() );
            else
                throw std::invalid_argument( std::format( "unknown argument '{}'", argument ) );
        }

        if ( options.weights.empty() || options.prompts.empty() || options.output.empty() )
        {
            throw std::invalid_argument(
                "usage: mila-expert-routing --weights <Qwen 4 or Gemma 4 mixture-of-experts weights> --prompts <prompts.tsv> --output <dir> "
                "[--head <draft head>] [--context 2048] [--seed 1]" );
        }

        return options;
    }

    /// Load @p options' weights as TModel on the first card, saying how many experts it holds there.
    template<typename TModel, typename TModelConfig>
    std::unique_ptr<ModelType> loadModel( const Options& options )
    {
        TModelConfig config( options.context );
        config.withWeightQuantization( WeightQuantization::Q4_0 );

        auto request = Mila::Deployment::Request::fromModelConfig( config ).withAllowedDevices( Device::Cuda( 0 ) );

        if ( !options.head.empty() )
            request.withSpeculativeDecode( options.head, kDrafts );

        const auto plans = TModel::planDeployment( options.weights, request );

        if ( !plans.has_value() )
            throw std::runtime_error( "the plan was refused: " + plans.error().toString() );

        const auto load_start = Clock::now();
        std::unique_ptr<ModelType> model = TModel::load( options.weights, plans->best() );

        const auto on_device = plans->best().expertsOnDevice();

        std::cout << std::format( "loaded in {:.1f} s, {} experts a layer on the device\n",
            std::chrono::duration<double>( Clock::now() - load_start ).count(),
            on_device ? std::to_string( *on_device ) : "all" ) << std::flush;

        return model;
    }

    Recorded load( const Options& options )
    {
        const Serialization::WeightsReader reader( options.weights );
        const auto& metadata = reader.getWeightsMetadata();

        Recorded recorded;
        recorded.params.sampling.temperature = 1.0f;
        recorded.params.sampling.top_p = 0.95f;

        if ( metadata.architecture == "qwen4" )
        {
            recorded.experts = Qwen4Config::fromModelSettings( reader.getModelSettings() ).getNumExperts();
            recorded.params.sampling.top_k = 20;
            recorded.model = loadModel<Qwen4Model<DeviceType::Cuda, TensorDataType::BF16>, Qwen4ModelConfig>( options );
        } else if ( metadata.architecture == "gemma" && metadata.num_experts > 0 )
        {
            recorded.experts = static_cast<dim_t>( metadata.num_experts );
            recorded.params.sampling.top_k = 64;
            recorded.model = loadModel<GemmaModel<DeviceType::Cuda, TensorDataType::BF16>, GemmaModelConfig>( options );
        } else
        {
            throw std::invalid_argument( std::format( "'{}' has no experts this tool records", options.weights.string() ) );
        }

        return recorded;
    }

    /**
     * @brief Write one reply's routings, each labelled as reading the prompt or writing the reply.
     *
     * The publishing pass is Forward for both, so they are told apart by the rows each router has seen: the first
     * @p rows_read are the prompt's, and every routing after them is a decode step.
     */
    void writeTrace( const fs::path& path, const Prompt& prompt, const std::vector<Routing>& routings, dim_t experts,
        std::size_t rows_read )
    {
        TraceWriter trace( path, prompt.session, prompt.role );
        std::map<std::string, std::size_t> rows_seen;

        for ( const Routing& routing : routings )
        {
            // A prompt's rows go into the draft head's cache without its experts, so all it routes is drafting.
            const bool drafts = routing.layer.find( ".drafter." ) != std::string::npos;
            std::size_t& seen = rows_seen[ routing.layer ];
            const std::uint8_t pass = !drafts && seen < rows_read ? kPassPrefill : kPassDecode;

            seen += routing.ids.size() / routing.top_k;
            trace.routing( pass, routing.layer, static_cast<std::uint16_t>( experts ), routing.top_k, routing.ids );
        }
    }

    int run( const Options& options )
    {
        const auto prompts = readPrompts( options.prompts );
        fs::create_directories( options.output );

        const Recorded recorded = load( options );
        ModelType& model = *recorded.model;

        model.setDecodeReplay( false );
        model.seedSampler( options.seed );

        // Kept until the reply ends, since only then does the model say how much of the prompt it had already read.
        std::vector<Routing> routings;

        const std::size_t routers = model.observe( "*.router", ComputePassMask{ ComputePass::Forward },
            [&]( std::string_view path, ComputePass, std::string_view stage, const ITensor& value )
            {
                if ( stage != "indices" )
                    return;

                const auto* ids = dynamic_cast<const IndexTensor*>( &value );

                if ( ids == nullptr )
                    throw std::runtime_error( "a router's ids are not an INT32 device tensor" );

                cudaDeviceSynchronize();

                HostIndexTensor host( Device::Cpu(), ids->shape() );
                copy( *ids, host );

                routings.push_back( { std::string( path ), static_cast<std::uint8_t>( ids->shape().back() ),
                    std::vector<std::int32_t>( host.data(), host.data() + host.size() ) } );
            } );

        if ( routers == 0 )
            throw std::runtime_error( "no router matched '*.router'" );

        std::cout << std::format( "observing {} routers of {} experts; {} prompts\n", routers, recorded.experts, prompts.size() )
            << std::flush;

        for ( const auto& prompt : prompts )
        {
            if ( static_cast<dim_t>( prompt.tokens.size() ) + 1 >= options.context )
            {
                std::cout << std::format( "{}: {} tokens leave no room to reply at context {}; skipped\n",
                    prompt.session, prompt.tokens.size(), options.context );

                continue;
            }

            // The reply is bounded by the context alone.
            GenerateParams params = recorded.params;
            params.max_new_tokens = static_cast<int>( options.context - static_cast<dim_t>( prompt.tokens.size() ) - 1 );

            std::vector<std::int32_t> reply;
            const auto start = Clock::now();

            routings.clear();

            const GenerateResult result = model.generate( prompt.tokens,
                [&]( std::int32_t token ) { reply.push_back( token ); }, params );
            const double seconds = std::chrono::duration<double>( Clock::now() - start ).count();

            writeTrace( options.output / ( prompt.session + ".mert" ), prompt, routings, recorded.experts,
                prompt.tokens.size() - static_cast<std::size_t>( result.reused_prompt_tokens ) );

            std::string ids;

            for ( const auto token : reply )
                ids += std::format( "{} ", token );

            std::ofstream( options.output / ( prompt.session + ".reply.txt" ) ) << ids << '\n';

            std::cout << std::format( "{} ({}): {} prompt tokens, {} of them already read, {} reply tokens, {:.1f} s\n",
                prompt.session, prompt.role, prompt.tokens.size(), result.reused_prompt_tokens, reply.size(), seconds )
                << std::flush;
        }

        model.stopObserving();

        return 0;
    }
}

int main( int argc, char** argv )
{
    try
    {
        const Options options = parse( argc, argv );
        Mila::initialize( 0, std::make_shared<Mila::Logging::ConsoleSink>( Mila::Logging::LogLevel::Warning ) );

        return run( options );
    }
    catch ( const std::exception& error )
    {
        std::cerr << "mila-expert-routing: " << error.what() << '\n';

        return 1;
    }
}
