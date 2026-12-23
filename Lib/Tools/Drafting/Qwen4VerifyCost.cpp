/**
 * @file Qwen4VerifyCost.cpp
 * @brief Times one pass over several Qwen 4 35B-A3B tokens against a decode of each, along a recorded reply
 *        (Specifications/Models/Qwen4-MoE.md, decision 7).
 *
 * The pass is LanguageModelNetwork::decodeTokens, called and replayed, its logits checked against ordinary decodes. The
 * records are Qwen4DraftRecorder's.
 */

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <ranges>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

import Mila;

namespace
{
    namespace fs = std::filesystem;

    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Deployment;

    using Clock = std::chrono::steady_clock;
    using Experts = Mila::Dnn::Quant::Weight::PerGroupInt4<32>;
    using KvCache = Mila::Dnn::Quant::KvCache::PerTokenKvFp8<>;
    using ModelType = Qwen4Model<DeviceType::Cuda, TensorDataType::BF16>;
    using NetworkType = Qwen4Transformer<DeviceType::Cuda, TensorDataType::BF16, Experts, EmbeddingTableResidency::File, KvCache>;
    using HostIndexTensor = Tensor<TensorDataType::INT32, CpuMemoryResource>;
    using HostTensor = Tensor<TensorDataType::FP32, CpuMemoryResource>;

    /// The most tokens a decodeTokens() call takes.
    constexpr dim_t kMostRows = 8;

    /// The network with what a measurement needs of its protected parts.
    class MeasuredNetwork : public NetworkType
    {
    public:
        using NetworkType::NetworkType;

        /// A component at any depth, by its full name.
        template<typename TComponent>
        std::shared_ptr<TComponent> find( const std::string& name )
        {
            auto typed = std::dynamic_pointer_cast<TComponent>( this->findComponent( name ) );

            if ( !typed )
                throw std::logic_error( std::format( "'{}' is not the component it was looked up as", name ) );

            return typed;
        }

        /// The self-check's copies of everything a decode advances in place: what an undo by copying costs.
        void holdState() { this->holdDecodeState(); }
        void putStateBack() { this->restoreDecodeState(); }
    };

    struct Options
    {
        fs::path weights;
        fs::path record;
        dim_t tokens{ 240 };
        dim_t check{ 32 };
        bool bank_only{ false };
        bool replayed_only{ false };
        std::vector<dim_t> rows{ 2, 3, 4, 5, 6, 8 };
    };

    Options parse( int argc, char** argv )
    {
        Options options;

        for ( int i = 1; i < argc; ++i )
        {
            const std::string_view argument = argv[ i ];

            if ( i + 1 >= argc )
                throw std::invalid_argument( std::format( "{} needs a value", argument ) );

            const std::string value = argv[ ++i ];

            if ( argument == "--weights" )
                options.weights = value;
            else if ( argument == "--record" )
                options.record = value;
            else if ( argument == "--tokens" )
                options.tokens = std::stoll( value );
            else if ( argument == "--check" )
                options.check = std::stoll( value );
            else if ( argument == "--bank-only" )
                options.bank_only = value == "yes";
            else if ( argument == "--replayed-only" )
                options.replayed_only = value == "yes";
            else if ( argument == "--rows" )
            {
                options.rows.clear();

                for ( const auto part : std::views::split( value, ',' ) )
                    options.rows.push_back( std::stoll( std::string( part.begin(), part.end() ) ) );
            }
            else
                throw std::invalid_argument( std::format( "unknown argument '{}'", argument ) );
        }

        if ( options.weights.empty() || options.record.empty() )
        {
            throw std::invalid_argument( "usage: mila-qwen4-verify-cost --weights <qwen4 q4_0 weights> --record <dir/session> "
                "[--tokens 240] [--check 32] [--rows 2,4,8] [--bank-only yes] [--replayed-only yes]" );
        }

        return options;
    }

    std::vector<std::int32_t> readTokens( const fs::path& path )
    {
        std::ifstream in( path, std::ios::binary );

        if ( !in )
            throw std::runtime_error( std::format( "cannot read '{}'", path.string() ) );

        std::vector<std::int32_t> tokens( fs::file_size( path ) / sizeof( std::int32_t ) );
        in.read( reinterpret_cast<char*>( tokens.data() ), static_cast<std::streamsize>( tokens.size() * sizeof( std::int32_t ) ) );

        return tokens;
    }

    /// The record's prompt length, from the line of JSON the recorder wrote.
    dim_t readPromptLength( const fs::path& path )
    {
        std::ifstream in( path );
        const std::string text( ( std::istreambuf_iterator<char>( in ) ), std::istreambuf_iterator<char>() );
        constexpr std::string_view kKey = "\"prompt_tokens\": ";
        const auto at = text.find( kKey );

        if ( at == std::string::npos )
            throw std::runtime_error( std::format( "'{}' names no prompt_tokens", path.string() ) );

        return std::stoll( text.substr( at + kKey.size() ) );
    }

    std::vector<std::int32_t> readRanking( const fs::path& weights, const Qwen4Config& network )
    {
        Serialization::WeightsReader reader( weights.parent_path() / NetworkType::kExpertRankingFileName );
        const auto blob = reader.template readTensorBlob<CpuMemoryResource>( "expert_ranking" );

        std::vector<std::int32_t> ranking( static_cast<std::size_t>( network.getNumLayers() * network.getNumExperts() ) );
        std::memcpy( ranking.data(), blob.data(), ranking.size() * sizeof( std::int32_t ) );

        return ranking;
    }

    double milliseconds( Clock::time_point start )
    {
        return std::chrono::duration<double, std::milli>( Clock::now() - start ).count();
    }

    /**
     * @brief One layer's routed experts over several tokens: the same experts for every token against different ones, on
     *        the device and in host memory. What a second token pays for an expert the first one chose.
     */
    void timeBank( MeasuredNetwork& network, const Qwen4Config& config, DeviceId device )
    {
        const dim_t top_k = config.getTopKExperts();
        auto bank = network.find<NetworkType::DeltaNetBlockType>( network.getName() + ".tf_layer_0" )->feedForward()->experts();

        std::vector<std::int32_t> on_device;
        std::vector<std::int32_t> in_host;

        for ( std::int32_t expert = 0; expert < config.getNumExperts(); ++expert )
            ( network.isExpertOnDevice( 0, expert ) ? on_device : in_host ).push_back( expert );

        const auto time = [&]( std::string_view where, const std::vector<std::int32_t>& experts, dim_t tokens, bool shared )
        {
            HostIndexTensor host( Device::Cpu(), shape_t{ 1, tokens, top_k } );

            for ( dim_t i = 0; i < tokens * top_k; ++i )
                host.data()[ i ] = experts.at( static_cast<std::size_t>( shared ? i % top_k : i ) );

            Tensor<TensorDataType::INT32, CudaDeviceMemoryResource> indices( device, host.shape() );
            Tensor<TensorDataType::BF16, CudaDeviceMemoryResource> weights( device, host.shape() );
            Tensor<TensorDataType::BF16, CudaDeviceMemoryResource> input( device, shape_t{ 1, tokens, config.getModelDim() } );
            copy( host, indices );
            zero( weights );
            zero( input );

            constexpr int kRepeats = 200;
            ( void )bank->decodeTokens( input, weights, indices );
            network.synchronize();
            const auto start = Clock::now();

            for ( int i = 0; i < kRepeats; ++i )
                ( void )bank->decodeTokens( input, weights, indices );

            network.synchronize();
            std::cout << std::format( "one bank, {:9} {} tokens, {:9} experts: {:7.3f} ms\n", where, tokens,
                shared ? "the same" : "different", milliseconds( start ) / kRepeats ) << std::flush;
        };

        for ( const auto& [where, experts] : { std::pair{ "device", &on_device }, std::pair{ "host", &in_host } } )
        {
            time( where, *experts, 1, true );

            for ( const dim_t tokens : { 2, 4, 8 } )
            {
                time( where, *experts, tokens, true );
                time( where, *experts, tokens, false );
            }
        }
    }

    /// How many experts of the recorded reply a pass reads from host memory at the placement the walks left: every
    /// choice, and each expert once.
    void countHostReads( const MeasuredNetwork& network, const Qwen4Config& config, const fs::path& record, dim_t prompt,
        dim_t walked )
    {
        const dim_t top_k = config.getTopKExperts();
        std::array<double, kMostRows + 1> choices{};
        std::array<double, kMostRows + 1> distinct{};

        for ( dim_t layer = 0; layer < config.getNumLayers(); ++layer )
        {
            std::vector<std::uint16_t> routes( static_cast<std::size_t>( ( prompt + walked ) * top_k ) );
            std::ifstream in( std::format( "{}.routes_{}.u16", record.string(), layer ), std::ios::binary );

            if ( !in.read( reinterpret_cast<char*>( routes.data() ), static_cast<std::streamsize>( routes.size() * sizeof( std::uint16_t ) ) ) )
                throw std::runtime_error( std::format( "'{}' has no routings of layer {} for these tokens", record.string(), layer ) );

            for ( const dim_t rows : { 1, 2, 3, 4, 5, 6, 8 } )
            {
                const dim_t passes = walked / rows;

                for ( dim_t pass = 0; pass < passes; ++pass )
                {
                    std::set<std::uint16_t> seen;

                    for ( dim_t i = 0; i < rows * top_k; ++i )
                    {
                        const std::uint16_t expert = routes[ static_cast<std::size_t>( ( prompt + pass * rows ) * top_k + i ) ];

                        if ( network.isExpertOnDevice( layer, expert ) )
                            continue;

                        choices[ static_cast<std::size_t>( rows ) ] += 1.0 / static_cast<double>( passes );
                        seen.insert( expert );
                    }

                    distinct[ static_cast<std::size_t>( rows ) ] += static_cast<double>( seen.size() ) / static_cast<double>( passes );
                }
            }
        }

        for ( const dim_t rows : { 1, 2, 3, 4, 5, 6, 8 } )
        {
            std::cout << std::format( "host experts a pass, {} rows: {:6.1f} choices, {:6.1f} distinct\n", rows,
                choices[ static_cast<std::size_t>( rows ) ], distinct[ static_cast<std::size_t>( rows ) ] ) << std::flush;
        }
    }

    int run( const Options& options )
    {
        const auto tokens = readTokens( options.record.string() + ".tokens.i32" );
        const dim_t prompt = readPromptLength( options.record.string() + ".json" );
        const dim_t walked = std::min<dim_t>( options.tokens, static_cast<dim_t>( tokens.size() ) - prompt );

        // The deployment a user gets: the automatic context, the FP8 cache, and the experts that leaves room for.
        Qwen4ModelConfig model_config( 262144 );
        model_config.withWeightQuantization( WeightQuantization::Q4_0 ).withKvCacheCompression( KvCacheCompression::FP8 );

        const auto plans = ModelType::planDeployment( options.weights,
            DeploymentRequest::fromModelConfig( model_config ).withAllowedDevices( Device::Cuda( 0 ) ) );

        if ( !plans.has_value() )
            throw std::runtime_error( "the plan was refused: " + plans.error().toString() );

        const DeploymentPlan& plan = plans->best();

        Serialization::WeightsReader reader( options.weights );
        const Qwen4Config config = Qwen4Config::fromModelSettings( reader.getModelSettings() ).withDecodeTokens( kMostRows );

        MeasuredNetwork network( reader.getWeightsMetadata().model_name, config, plan.device() );
        network.placeExpertsOnDevice( plan.expertsOnDevice().value(), readRanking( options.weights, config ) );
        network.build( plan.buildContext() );
        network.loadParameters( reader );
        network.mapNgramTables( Serialization::PackageFiles::besideWeights( options.weights ) );

        std::cout << std::format( "context {}, chunk {}, {} experts a layer on the device; {} prompt tokens, {} walked\n",
            plan.contextLength(), plan.prefillChunkRows(), *plan.expertsOnDevice(), prompt, walked ) << std::flush;

        if ( !options.replayed_only )
            timeBank( network, config, plan.device() );

        if ( options.bank_only )
            return 0;

        HostIndexTensor host_ids( Device::Cpu(), shape_t{ 1, prompt + walked } );
        std::copy_n( tokens.begin(), prompt + walked, host_ids.data() );
        Tensor<TensorDataType::INT32, CudaDeviceMemoryResource> ids( plan.device(), host_ids.shape() );
        copy( host_ids, ids );

        ( void )network.prefill( ids.view( shape_t{ 1, prompt } ) );
        network.savePosition();
        network.synchronize();

        const auto rewind = [&]
        {
            if ( !network.rewindKvCache( prompt ) )
                throw std::runtime_error( "the network refused a rewind to the prompt's end" );

            network.synchronize();
        };

        const auto tokensAt = [&]( dim_t offset, dim_t rows ) { return ids.view( shape_t{ 1, rows }, prompt + offset ); };

        const auto pass = [&]( dim_t offset, dim_t rows ) -> decltype( auto )
        {
            return network.decodeTokens( tokensAt( offset, rows ), prompt + offset );
        };

        // --- The several-token pass against a decode of each token -----------------------------------------------------
        const dim_t vocabulary = config.getVocabSize();
        const dim_t checked = std::min( options.check, walked );
        std::vector<float> expected( static_cast<std::size_t>( checked * vocabulary ) );

        for ( dim_t t = 0; t < checked; ++t )
        {
            HostTensor host( Device::Cpu(), shape_t{ 1, 1, vocabulary } );
            copy( network.decode( tokensAt( t, 1 ), prompt + t ), host );
            std::copy_n( host.data(), vocabulary, expected.begin() + t * vocabulary );
        }

        // Each token's distribution from @p logitsAt, called every @p rows tokens, against its decode's.
        const auto compare = [&]( std::string_view label, dim_t rows, const auto& logitsAt )
        {
            rewind();

            dim_t agree = 0;
            double divergence = 0.0;
            double worst = 0.0;
            const dim_t compared = checked - checked % rows;

            for ( dim_t t = 0; t < compared; t += rows )
            {
                HostTensor host( Device::Cpu(), shape_t{ 1, rows, vocabulary } );
                copy( logitsAt( t, rows ), host );

                for ( dim_t row = 0; row < rows; ++row )
                {
                    const std::span<const float> reference( expected.data() + ( t + row ) * vocabulary, static_cast<std::size_t>( vocabulary ) );
                    const std::span<const float> found( host.data() + row * vocabulary, static_cast<std::size_t>( vocabulary ) );

                    const auto logNormalizer = []( std::span<const float> logits )
                    {
                        const double top = std::ranges::max( logits );
                        double sum = 0.0;

                        for ( const float logit : logits )
                            sum += std::exp( logit - top );

                        return top + std::log( sum );
                    };

                    const double reference_normalizer = logNormalizer( reference );
                    const double found_normalizer = logNormalizer( found );
                    double kl = 0.0;

                    for ( std::size_t i = 0; i < reference.size(); ++i )
                    {
                        const double log_p = reference[ i ] - reference_normalizer;
                        kl += std::exp( log_p ) * ( log_p - ( found[ i ] - found_normalizer ) );
                    }

                    divergence += kl;
                    worst = std::max( worst, kl );
                    agree += std::ranges::max_element( reference ) - reference.begin() == std::ranges::max_element( found ) - found.begin();
                }
            }

            std::cout << std::format( "{:28} {} rows: top-1 {}/{}, KL mean {:.2e}, worst {:.2e}\n",
                label, rows, agree, compared, divergence / static_cast<double>( compared ), worst ) << std::flush;
        };

        // What the library's own two paths differ by: its decode again, then its prefill a token at a time.
        if ( !options.replayed_only )
        {
            compare( "decode, again", 1, [&]( dim_t t, dim_t ) -> decltype( auto ) { return network.decode( tokensAt( t, 1 ), prompt + t ); } );
            compare( "library prefill", 1, [&]( dim_t t, dim_t ) -> decltype( auto )
                { return network.prefillFrom( ids.view( shape_t{ 1, prompt + t + 1 } ), prompt + t ); } );

            for ( const dim_t rows : options.rows )
                compare( "several-token pass", rows, pass );

            // Both against the prefill's logits, a third path: how far apart rounding alone puts two of them.
            const std::vector<float> decoded = expected;
            rewind();

            for ( dim_t t = 0; t < checked; ++t )
            {
                HostTensor host( Device::Cpu(), shape_t{ 1, 1, vocabulary } );
                copy( network.prefillFrom( ids.view( shape_t{ 1, prompt + t + 1 } ), prompt + t ), host );
                std::copy_n( host.data(), vocabulary, expected.begin() + t * vocabulary );
            }

            compare( "prefill against decode", 1, [&]( dim_t t, dim_t ) -> decltype( auto ) { return network.decode( tokensAt( t, 1 ), prompt + t ); } );
            compare( "prefill against several", options.rows.back(), pass );
            expected = decoded;
        }

        // --- Rates --------------------------------------------------------------------------------------------------------
        const auto walk = [&]( std::string_view label, dim_t rows, const auto& step )
        {
            rewind();

            const dim_t passes = walked / rows;
            const auto start = Clock::now();
            dim_t since_refresh = 0;

            for ( dim_t i = 0; i < passes; ++i )
            {
                if ( ( since_refresh += rows ) >= kQwen4ExpertRefreshInterval )
                {
                    network.refreshExpertPlacement();
                    since_refresh = 0;
                }

                step( i * rows, rows );
            }

            network.synchronize();

            const double each = milliseconds( start ) / static_cast<double>( passes );
            std::cout << std::format( "{:28} {} rows: {:6.2f} ms a pass, {:6.2f} ms a token\n", label, rows, each,
                each / static_cast<double>( rows ) ) << std::flush;
        };

        const auto decode = [&]( dim_t offset, dim_t ) { ( void )network.decode( tokensAt( offset, 1 ), prompt + offset ); };
        const auto several = [&]( dim_t offset, dim_t rows ) { ( void )pass( offset, rows ); };

        // The first walk moves the reply's experts onto the device; every later one starts from there.
        walk( "decode, called, first walk", 1, decode );
        walk( "decode, called", 1, decode );

        if ( !options.replayed_only )
        {
            for ( const dim_t rows : options.rows )
                walk( "several-token pass", rows, several );

            countHostReads( network, config, options.record, prompt, walked );
        }

        // One input tensor, as a generation has: a recording is made for the tensor it is given.
        Tensor<TensorDataType::INT32, CudaDeviceMemoryResource> token( plan.device(), shape_t{ 1, 1 } );
        network.setDecodeReplay( true );
        walk( "decode, replayed", 1, [&]( dim_t offset, dim_t )
            {
                copy( host_ids.view( shape_t{ 1, 1 }, prompt + offset ), token );
                ( void )network.decode( token, prompt + offset );
            } );

        for ( const dim_t rows : options.rows )
        {
            Tensor<TensorDataType::INT32, CudaDeviceMemoryResource> input( plan.device(), shape_t{ 1, rows } );
            const auto replayed = [&]( dim_t offset, dim_t ) -> decltype( auto )
            {
                copy( host_ids.view( shape_t{ 1, rows }, prompt + offset ), input );

                return network.decodeTokens( input, prompt + offset );
            };

            walk( "several-token pass, replayed", rows, [&]( dim_t offset, dim_t ) { ( void )replayed( offset, rows ); } );

            // The rewind that ends a round whose last token was rejected, alone: the device is idle before and after it.
            rewind();

            double rewound = 0.0;
            dim_t rounds = 0;

            for ( dim_t offset = 0; offset + rows <= walked; offset += rows - 1 )
            {
                ( void )replayed( offset, rows );
                network.synchronize();

                const auto start = Clock::now();

                if ( !network.rewindKvCache( prompt + offset + rows - 1 ) )
                    throw std::runtime_error( "the network refused a rewind to the last token kept" );

                network.synchronize();
                rewound += milliseconds( start );
                ++rounds;
            }

            std::cout << std::format( "{:28} {} rows: {:6.2f} ms a rewind, {} tokens kept\n", "rewind to the tokens kept", rows,
                rewound / static_cast<double>( rounds ), rows - 1 ) << std::flush;

            // The prompt read again, its long chunks streaming experts into the slots the replayed passes just read, then
            // the same recording replayed after it.
            ( void )network.prefill( ids.view( shape_t{ 1, prompt } ) );
            network.savePosition();
            compare( "replayed after a prefill", rows, replayed );
        }

        if ( !network.isDecodeReplayed() )
            std::cout << "replay turned itself off\n";

        network.setDecodeReplay( false );

        // --- A draft step's parts, and an undo by copying ---------------------------------------------------------------
        const auto time = [&]( std::string_view label, const auto& work )
        {
            constexpr int kRepeats = 100;
            work();
            network.synchronize();

            const auto start = Clock::now();

            for ( int i = 0; i < kRepeats; ++i )
                work();

            network.synchronize();
            std::cout << std::format( "{:28} {:6.2f} ms\n", label, milliseconds( start ) / kRepeats ) << std::flush;
        };

        const std::string n = network.getName();
        const dim_t last = prompt + walked - 1;
        Tensor<TensorDataType::BF16, CudaDeviceMemoryResource> state( plan.device(), shape_t{ 1, 1, config.getStreamWidth() } );
        Tensor<TensorDataType::BF16, CudaDeviceMemoryResource> hidden( plan.device(), shape_t{ 1, 1, config.getModelDim() } );
        auto last_layer = network.find<NetworkType::AttentionBlockType>( std::format( "{}.tf_layer_{}", n, config.getNumLayers() - 1 ) );
        auto mixer = network.find<NetworkType::ResidualType>( n + ".final_mixer" );
        auto head = network.find<NetworkType::LmHeadLinearType>( n + ".lm_head" );

        zero( state );
        zero( hidden );

        network.getExecutionContext()->setDecodePosition( last );
        time( "one attention layer", [&] { ( void )last_layer->decode( state, last ); } );
        time( "final mixer", [&] { ( void )mixer->read( state ); } );
        time( "head", [&] { ( void )head->forward( hidden ); } );
        time( "copy the state out", [&] { network.holdState(); } );
        time( "copy the state back", [&] { network.putStateBack(); } );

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
        std::cerr << "mila-qwen4-verify-cost: " << error.what() << '\n';

        return 1;
    }
}
