/**
 * @file Qwen4DraftRecorder.cpp
 * @brief Records what Qwen 4 35B-A3B's draft head reads, over real replies, for qwen4_draft_acceptance.py
 *        (Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md, decision 7).
 *
 * For each prompt: the token ids, the last layer's four-stream state and every layer's routed experts, a row a token.
 * All of it comes through the model's observer; nothing in the library records. Decode replay is off while recording,
 * since an observer needs every step called.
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
    using ModelType = Qwen4Model<DeviceType::Cuda, TensorDataType::BF16>;
    using StreamTensor = Tensor<TensorDataType::BF16, CudaDeviceMemoryResource>;
    using IndexTensor = Tensor<TensorDataType::INT32, CudaDeviceMemoryResource>;
    using HostIndexTensor = Tensor<TensorDataType::INT32, CpuMemoryResource>;

    struct Options
    {
        fs::path weights;
        fs::path prompts;
        fs::path output;
        dim_t context{ 4096 };
        int reply{ 512 };
        std::uint64_t seed{ 1 };
        bool greedy{ false };
    };

    struct Prompt
    {
        std::string session;
        std::string role;
        std::vector<std::int32_t> tokens;
    };

    /// One prompt a line: session, role and the token ids, tab separated, the ids space separated (make_prompts.py).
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
            else if ( argument == "--prompts" )
                options.prompts = value();
            else if ( argument == "--output" )
                options.output = value();
            else if ( argument == "--context" )
                options.context = std::stoll( value() );
            else if ( argument == "--reply" )
                options.reply = std::stoi( value() );
            else if ( argument == "--seed" )
                options.seed = std::stoull( value() );
            else if ( argument == "--greedy" )
                options.greedy = true;
            else
                throw std::invalid_argument( std::format( "unknown argument '{}'", argument ) );
        }

        if ( options.weights.empty() || options.prompts.empty() || options.output.empty() )
        {
            throw std::invalid_argument(
                "usage: mila-qwen4-draft-recorder --weights <qwen4 weights> --prompts <prompts.tsv> --output <dir> "
                "[--context 4096] [--reply 512] [--seed 1] [--greedy]" );
        }

        return options;
    }

    template<typename TValue>
    void append( std::ofstream& out, const TValue* values, std::size_t count )
    {
        out.write( reinterpret_cast<const char*>( values ), static_cast<std::streamsize>( count * sizeof( TValue ) ) );
    }

    int run( const Options& options )
    {
        const auto prompts = readPrompts( options.prompts );
        fs::create_directories( options.output );

        const Qwen4Config network = Qwen4Config::fromModelSettings(
            Serialization::WeightsReader( options.weights ).getModelSettings() );

        Qwen4ModelConfig config( options.context );
        config.withWeightQuantization( WeightQuantization::Q4_0 );

        const auto plans = ModelType::planDeployment( options.weights,
            Mila::Deployment::Request::fromModelConfig( config ).withAllowedDevices( Device::Cuda( 0 ) ) );

        if ( !plans.has_value() )
            throw std::runtime_error( "the plan was refused: " + plans.error().toString() );

        auto model = ModelType::load( options.weights, plans->best() );

        std::cout << std::format( "{} experts a layer on the device\n", plans->best().expertsOnDevice().value_or( -1 ) )
            << std::flush;

        model->setDecodeReplay( false );
        model->seedSampler( options.seed );

        // Open while a prompt runs; a row is appended a chunk or a step at a time, in token order.
        std::ofstream streams;
        std::vector<std::ofstream> routes( static_cast<std::size_t>( network.getNumLayers() ) );

        // Rows written since the prompt began: the last layer's, then each layer's routings.
        std::size_t stream_rows = 0;
        std::vector<std::size_t> route_rows( routes.size() );

        const auto layerOf = []( std::string_view path )
        {
            constexpr std::string_view kLayer = "tf_layer_";

            return static_cast<std::size_t>( std::stoul( std::string( path.substr( path.find( kLayer ) + kLayer.size() ) ) ) );
        };

        // One sink for both patterns, routed by path: an execution context holds one, and the latest wins.
        const ActivationObserver sink = [&]( std::string_view path, ComputePass, std::string_view stage, const ITensor& value )
        {
            if ( !streams.is_open() )
                return;

            if ( stage == "indices" )
            {
                const auto& ids = dynamic_cast<const IndexTensor&>( value );
                HostIndexTensor host( Device::Cpu(), ids.shape() );

                cudaDeviceSynchronize();
                copy( ids, host );

                const std::vector<std::uint16_t> narrow( host.data(), host.data() + host.size() );
                const std::size_t layer = layerOf( path );

                append( routes.at( layer ), narrow.data(), narrow.size() );
                route_rows.at( layer ) += narrow.size() / static_cast<std::size_t>( ids.shape().back() );
            }
            else if ( stage == "output" && path.ends_with( std::format( "tf_layer_{}", network.getNumLayers() - 1 ) ) )
            {
                const auto& state = dynamic_cast<const StreamTensor&>( value );

                // The bits as they are: the host has no BF16 tensor.
                std::vector<std::uint16_t> host( static_cast<std::size_t>( state.size() ) );

                cudaDeviceSynchronize();

                if ( cudaMemcpy( host.data(), state.rawData(), host.size() * sizeof( std::uint16_t ), cudaMemcpyDeviceToHost ) != cudaSuccess )
                    throw std::runtime_error( "the last layer's state could not be read back" );

                append( streams, host.data(), host.size() );
                stream_rows += host.size() / static_cast<std::size_t>( network.getStreamWidth() );
            }
        };

        const std::size_t last_layers = model->observe( std::format( "*.tf_layer_{}", network.getNumLayers() - 1 ),
            ComputePassMask::inference(), sink );
        const std::size_t routers = model->observe( "*.router", ComputePassMask::inference(), sink );

        if ( last_layers != 1 || routers != static_cast<std::size_t>( network.getNumLayers() ) )
        {
            throw std::runtime_error( std::format( "observing {} last layers and {} routers of {}", last_layers, routers,
                network.getNumLayers() ) );
        }

        for ( const auto& prompt : prompts )
        {
            const fs::path stem = options.output / prompt.session;

            const auto open = [&]( const std::string& suffix )
            {
                return std::ofstream( stem.string() + suffix, std::ios::binary );
            };

            streams = open( ".streams.bf16" );

            for ( dim_t layer = 0; layer < network.getNumLayers(); ++layer )
                routes[ static_cast<std::size_t>( layer ) ] = open( std::format( ".routes_{}.u16", layer ) );

            // The thinking mode's published sampling (Qwen4-MoE.md 2), or the target's argmax.
            GenerateParams params;
            params.max_new_tokens = options.reply;
            params.sampling.temperature = options.greedy ? 0.0f : 1.0f;
            params.sampling.top_p = options.greedy ? 1.0f : 0.95f;
            params.sampling.top_k = options.greedy ? 0 : 20;

            // A resumed prefix would leave its rows out of the record.
            params.reuse_kv_prefix = false;

            stream_rows = 0;
            std::ranges::fill( route_rows, std::size_t{ 0 } );

            std::vector<std::int32_t> tokens = prompt.tokens;
            const auto start = Clock::now();

            ( void )model->generate( prompt.tokens, [&]( std::int32_t token ) { tokens.push_back( token ); }, params );

            streams.close();

            for ( auto& out : routes )
                out.close();

            // Every token but the last ran through the network, and the last did too where the loop had decoded ahead.
            if ( stream_rows + 1 < tokens.size()
                 || std::ranges::any_of( route_rows, [&]( std::size_t rows ) { return rows != stream_rows; } ) )
            {
                throw std::runtime_error( std::format( "{}: {} state rows and {} routing rows for {} tokens", prompt.session,
                    stream_rows, route_rows.front(), tokens.size() ) );
            }

            auto ids = open( ".tokens.i32" );
            append( ids, tokens.data(), tokens.size() );

            std::ofstream( stem.string() + ".json" ) << std::format(
                "{{ \"session\": \"{}\", \"role\": \"{}\", \"prompt_tokens\": {}, \"tokens\": {}, \"stream_width\": {}, "
                "\"layers\": {}, \"greedy\": {}, \"seed\": {} }}\n",
                prompt.session, prompt.role, prompt.tokens.size(), tokens.size(), network.getStreamWidth(),
                network.getNumLayers(), options.greedy, options.seed );

            std::cout << std::format( "{} ({}): {} prompt tokens, {} reply tokens, {:.1f} s\n", prompt.session, prompt.role,
                prompt.tokens.size(), tokens.size() - prompt.tokens.size(),
                std::chrono::duration<double>( Clock::now() - start ).count() ) << std::flush;
        }

        model->stopObserving();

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
        std::cerr << "mila-qwen4-draft-recorder: " << error.what() << '\n';

        return 1;
    }
}
