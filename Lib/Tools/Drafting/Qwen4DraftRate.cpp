/**
 * @file Qwen4DraftRate.cpp
 * @brief Times Qwen 4 35B-A3B's replies with and without its draft head, through Qwen4Model::generate as a program runs it
 *        (Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md, decision 7).
 */

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <span>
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

    struct Options
    {
        fs::path weights;
        fs::path head;
        fs::path prompts;
        dim_t drafts{ 6 };
        dim_t context{ 262144 };
        int reply{ 256 };
        std::uint64_t seed{ 1 };
        bool greedy{ false };

        /// Q8_0 for the dense projections, in place of BF16.
        bool q8_0{ false };
        fs::path tokens;

        /// Two files written by --tokens; empty times replies.
        fs::path left;
        fs::path right;
    };

    struct Prompt
    {
        std::string session;
        std::string role;
        std::vector<std::int32_t> tokens;
    };

    /// Counts the pause points a reply passes, one a decode step or draft round, and never pauses.
    class RoundCounter : public GenerationPause
    {
    public:
        bool asked() const noexcept override
        {
            ++points_;

            return false;
        }

        void pause() override {}

        void reset() { points_ = 0; }
        int points() const { return points_; }

    private:
        mutable int points_{ 0 };
    };

    /// Qwen4DraftRecorder's prompts file: session, role and the token ids, tab separated, the ids space separated.
    std::vector<Prompt> readPrompts( const fs::path& path )
    {
        std::ifstream in( path );

        if ( !in )
            throw std::runtime_error( std::format( "cannot read '{}'", path.string() ) );

        std::vector<Prompt> prompts;
        std::string line;

        while ( std::getline( in, line ) )
        {
            std::istringstream fields( line );
            Prompt prompt;
            std::string ids;

            if ( !std::getline( fields, prompt.session, '\t' ) || !std::getline( fields, prompt.role, '\t' ) || !std::getline( fields, ids ) )
                continue;

            std::istringstream values( ids );

            for ( std::int32_t id = 0; values >> id; )
                prompt.tokens.push_back( id );

            prompts.push_back( std::move( prompt ) );
        }

        return prompts;
    }

    std::vector<std::vector<std::int32_t>> readReplies( const fs::path& path )
    {
        std::ifstream in( path );

        if ( !in )
            throw std::runtime_error( std::format( "cannot read '{}'", path.string() ) );

        std::vector<std::vector<std::int32_t>> replies;
        std::string line;

        while ( std::getline( in, line ) )
        {
            std::istringstream values( line );
            auto& reply = replies.emplace_back();

            for ( std::int32_t id = 0; values >> id; )
                reply.push_back( id );
        }

        return replies;
    }

    Options parse( int argc, char** argv )
    {
        Options options;

        for ( int i = 1; i < argc; ++i )
        {
            const std::string_view argument = argv[ i ];

            if ( argument == "--greedy" )
            {
                options.greedy = true;
                continue;
            }

            if ( argument == "--q8_0" )
            {
                options.q8_0 = true;
                continue;
            }

            if ( i + 1 >= argc )
                throw std::invalid_argument( std::format( "{} needs a value", argument ) );

            const std::string value = argv[ ++i ];

            if ( argument == "--weights" )
                options.weights = value;
            else if ( argument == "--head" )
                options.head = value;
            else if ( argument == "--prompts" )
                options.prompts = value;
            else if ( argument == "--drafts" )
                options.drafts = std::stoll( value );
            else if ( argument == "--context" )
                options.context = std::stoll( value );
            else if ( argument == "--reply" )
                options.reply = std::stoi( value );
            else if ( argument == "--seed" )
                options.seed = std::stoull( value );
            else if ( argument == "--tokens" )
                options.tokens = value;
            else if ( argument == "--partings" )
            {
                const std::size_t comma = value.find( ',' );

                if ( comma == std::string::npos )
                    throw std::invalid_argument( "--partings takes two files, a comma between them" );

                options.left = value.substr( 0, comma );
                options.right = value.substr( comma + 1 );
            }
            else
                throw std::invalid_argument( std::format( "unknown argument '{}'", argument ) );
        }

        if ( options.weights.empty() || options.prompts.empty() )
        {
            throw std::invalid_argument( "usage: mila-qwen4-draft-rate --weights <qwen4 weights> --prompts <prompts.tsv> "
                "[--head <draft head>] [--drafts 6] [--context 262144] [--reply 256] [--seed 1] [--greedy] [--q8_0] "
                "[--tokens <file for the replies' ids>] [--partings <replies' ids>,<replies' ids>]" );
        }

        return options;
    }

    /**
     * @brief Where two runs' greedy replies first differ, how far apart the model scores the two tokens there.
     *
     * The text up to the difference is read as a prompt, so its logits come from neither run's own pass. A gap no larger
     * than the passes' rounding is a choice the rounding made.
     */
    void comparePartings( ModelType& model, const std::vector<Prompt>& prompts, const Options& options )
    {
        const auto left = readReplies( options.left );
        const auto right = readReplies( options.right );

        if ( left.size() != prompts.size() || right.size() != prompts.size() )
            throw std::runtime_error( "the replies are not of these prompts" );

        Tensor<dtype_t::FP32, CpuMemoryResource> logits( Device::Cpu(), shape_t{ 1, 1, model.vocabSize() } );

        const std::size_t observed = model.observe( "*.lm_head", ComputePassMask::inference(),
            [&]( std::string_view path, ComputePass, std::string_view, const ITensor& value )
            {
                if ( path.find( ".drafter" ) == std::string_view::npos && value.size() == logits.size() )
                    copy( dynamic_cast<const Tensor<dtype_t::BF16, CudaDeviceMemoryResource>&>( value ), logits );
            } );

        if ( observed == 0 )
            throw std::runtime_error( "the output head could not be observed" );

        GenerateParams params;
        params.max_new_tokens = 1;
        params.sampling.temperature = 0.0f;
        params.reuse_kv_prefix = false;

        std::cout << "| prompt | parts at | one | other | the best's lead over each | tokens scored above the lower |\n|---|---|---|---|---|---|\n";

        for ( std::size_t i = 0; i < prompts.size(); ++i )
        {
            const auto [ one, other ] = std::ranges::mismatch( left[ i ], right[ i ] );

            if ( one == left[ i ].end() || other == right[ i ].end() )
            {
                std::cout << std::format( "| {} | never | | | | |\n", prompts[ i ].session );
                continue;
            }

            std::vector<std::int32_t> text = prompts[ i ].tokens;
            text.insert( text.end(), left[ i ].begin(), one );

            ( void )model.generate( text, []( std::int32_t ) {}, params );

            const std::span<const float> scores( logits.data(), static_cast<std::size_t>( logits.size() ) );
            const float best = std::ranges::max( scores );
            const float first = scores[ static_cast<std::size_t>( *one ) ];
            const float second = scores[ static_cast<std::size_t>( *other ) ];

            std::cout << std::format( "| {} | {} | {} | {} | {:.3f}, {:.3f} | {} |\n", prompts[ i ].session, one - left[ i ].begin(),
                *one, *other, best - first, best - second,
                std::ranges::count_if( scores, [&]( float score ) { return score > std::min( first, second ); } ) ) << std::flush;
        }
    }

    int run( const Options& options )
    {
        const auto prompts = readPrompts( options.prompts );

        Mila::Deployment::Request request = Mila::Deployment::Request()
            .withWeightQuantization( options.q8_0 ? WeightQuantization::Q4_0Q8_0 : WeightQuantization::Q4_0 )
            .withKvCacheCompression( KvCacheCompression::FP8 )
            .withContextLength( options.context )
            .withAllowedDevices( Device::Cuda( 0 ) );

        if ( !options.head.empty() )
            request.withSpeculativeDecode( options.head, options.drafts );

        const auto plans = ModelType::planDeployment( options.weights, request );

        if ( !plans.has_value() )
            throw std::runtime_error( "the plan was refused: " + plans.error().toString() );

        const Mila::Deployment::Plan& plan = plans->best();
        std::cout << plan.footprint().toString() << "\n\n";
        const auto loading = Clock::now();
        auto model = ModelType::load( options.weights, plan );

        std::cout << std::format( "context {}, prefill chunk {}, {} experts a layer on the device, {:.2f} GiB of device memory, "
            "loaded in {:.1f} s\n\n| prompt | role | prompt tokens | prefill s | reply tokens | rounds | tokens a round | tokens/s |\n"
            "|---|---|---|---|---|---|---|---|\n",
            plan.contextLength(), plan.prefillChunkRows(), plan.expertsOnDevice().value_or( -1 ),
            static_cast<double>( plan.footprint().totalDeviceBytes() ) / ( 1ull << 30 ),
            std::chrono::duration<double>( Clock::now() - loading ).count() ) << std::flush;

        if ( !options.left.empty() )
        {
            comparePartings( *model, prompts, options );

            return 0;
        }

        // The thinking mode's published sampling (Qwen4-MoE.md 2), or the target's argmax.
        RoundCounter rounds;
        GenerateParams params;
        params.max_new_tokens = options.reply;
        params.sampling.temperature = options.greedy ? 0.0f : 1.0f;
        params.sampling.top_p = options.greedy ? 1.0f : 0.95f;
        params.sampling.top_k = options.greedy ? 0 : 20;
        params.pause = &rounds;

        std::ofstream ids;

        if ( !options.tokens.empty() )
            ids.open( options.tokens );

        struct Total
        {
            double seconds{ 0.0 };
            int tokens{ 0 };
            int rounds{ 0 };
        };

        std::map<std::string, Total> totals;

        for ( const Prompt& prompt : prompts )
        {
            model->seedSampler( options.seed );

            int tokens = 0;
            const auto start = Clock::now();
            Clock::time_point first;
            Clock::time_point last;

            ( void )model->generate( prompt.tokens, [&]( std::int32_t token )
                {
                    last = Clock::now();

                    if ( tokens++ == 0 )
                    {
                        first = last;
                        rounds.reset();
                    }

                    if ( ids.is_open() )
                        ids << token << ' ';
                }, params );

            if ( ids.is_open() )
                ids << '\n';

            const Total reply{ std::chrono::duration<double>( last - first ).count(), tokens - 1, rounds.points() };

            std::cout << std::format( "| {} | {} | {} | {:.3f} | {} | {} | {:.2f} | {:.1f} |\n", prompt.session, prompt.role,
                prompt.tokens.size(), std::chrono::duration<double>( first - start ).count(), tokens, reply.rounds,
                static_cast<double>( reply.tokens ) / std::max( reply.rounds, 1 ), reply.tokens / reply.seconds ) << std::flush;

            for ( const std::string& name : { prompt.role, std::string( "all" ) } )
            {
                Total& total = totals[ name ];
                total.seconds += reply.seconds;
                total.tokens += reply.tokens;
                total.rounds += reply.rounds;
            }
        }

        for ( const auto& [ name, total ] : totals )
        {
            std::cout << std::format( "| {} | | | | {} | {} | {:.2f} | {:.1f} |\n", name, total.tokens, total.rounds,
                static_cast<double>( total.tokens ) / std::max( total.rounds, 1 ), total.tokens / total.seconds );
        }

        std::cout << std::format( "\nreplayed: {}\n", model->isDecodeReplayed() );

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
        std::cerr << "mila-qwen4-draft-rate: " << error.what() << '\n';

        return 1;
    }
}
