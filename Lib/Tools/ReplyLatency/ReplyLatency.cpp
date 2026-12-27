/**
 * @file ReplyLatency.cpp
 * @brief How long a reply takes to start when a short message is sent deep in a conversation, which components the
 *        wait goes to, and how fast a long reply is then written.
 *
 * Family-blind and device-blind: a model opened by its store name, on CUDA or on Metal.
 */

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if defined( MILA_HAS_CUDA )
#include <cuda_runtime.h>
#endif

import Mila;

namespace
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Deployment;

    using Clock = std::chrono::steady_clock;
    using Milliseconds = std::chrono::duration<double, std::milli>;

    /// Tokens the model writes between one message and the next, as a conversation has them.
    constexpr int kReplyTokens = 8;

    /// Replies timed for their rate at each depth, and the length of the message before each.
    constexpr int kReplies = 3;
    constexpr dim_t kReplyMessage = 64;

    struct Options
    {
        std::string model;
        std::string text;
        std::optional<int> device;
        std::optional<dim_t> context;
        std::string draft_model;
        dim_t draft_tokens{ 6 };

        /// Device memory left free, in MiB, the planner's own where unset. It takes experts off the device, so a run with
        /// as many as a drafted one tells the draft model's work from the memory it takes.
        std::optional<std::size_t> headroom_mebibytes;
        std::vector<dim_t> depths{ 3072, 65536 };
        std::vector<dim_t> messages{ 16, 64, 256 };
        int runs{ 5 };

        /// Tokens in each reply timed for its rate; zero times none.
        int reply_tokens{ 0 };
        bool fp8_cache{ false };
        bool breakdown{ true };
    };

    /// Waits for the device to finish what it was given, so that the time since the last wait is one component's.
    void finishDeviceWork()
    {
#if defined( MILA_HAS_CUDA )
        if ( cudaDeviceSynchronize() != cudaSuccess )
            throw std::runtime_error( "the device could not be synchronized" );
#endif
    }

    /**
     * @brief A path with its layer number taken out, so that a component's time is summed over the layers.
     */
    std::string withoutLayerNumbers( std::string_view path )
    {
        std::string kind;
        bool in_number = false;

        for ( const char character : path )
        {
            const bool digit = character >= '0' && character <= '9';
            const bool starts_number = digit && ( in_number || kind.empty() || kind.back() == '.' || kind.back() == '_' );

            if ( starts_number )
            {
                if ( !in_number )
                    kind += '*';

                in_number = true;
                continue;
            }

            in_number = false;
            kind += character;
        }

        return kind;
    }

    /**
     * @brief One conversation, its text cut from a file: each message is the text's next tokens, so a run repeats
     *        a message of the same length a little deeper.
     */
    class Conversation
    {
    public:

        Conversation( ILanguageModel& model, std::span<const std::int32_t> text )
            : model_( model ), text_( text )
        {
        }

        /// Read `tokens` more of the text and reply; the time until the reply's first token.
        Milliseconds send( dim_t tokens, int reply_tokens = kReplyTokens )
        {
            const auto count = static_cast<std::size_t>( tokens );

            if ( next_ + count > text_.size() )
                throw std::runtime_error( "the text is too short for these depths and runs" );

            history_.insert( history_.end(), text_.begin() + static_cast<std::ptrdiff_t>( next_ ),
                text_.begin() + static_cast<std::ptrdiff_t>( next_ + count ) );
            next_ += count;

            GenerateParams params;
            params.max_new_tokens = reply_tokens;
            params.sampling.temperature = 0.0f;

            std::vector<std::int32_t> reply;
            std::optional<Clock::time_point> first;
            Clock::time_point last;
            const std::vector<std::int32_t> prompt = history_;
            const auto sent = Clock::now();

            ( void )model_.generate( prompt, [&]( std::int32_t token )
                {
                    if ( !first )
                    {
                        first = Clock::now();
                        at_first_token_();
                    }

                    last = Clock::now();
                    reply.push_back( token );
                }, params );

            if ( !first )
                throw std::runtime_error( "the model ended its reply before a first token" );

            history_.insert( history_.end(), reply.begin(), reply.end() );
            rate_ = static_cast<double>( reply.size() - 1 ) / std::max( 1e-9, Milliseconds( last - *first ).count() / 1000.0 );
            written_ = reply.size();

            return *first - sent;
        }

        /// Tokens a second of the last reply, from its first token to its last.
        [[nodiscard]] double rate() const noexcept
        {
            return rate_;
        }

        /// Tokens in the last reply, fewer than asked for where the model ended it.
        [[nodiscard]] std::size_t written() const noexcept
        {
            return written_;
        }

        [[nodiscard]] dim_t length() const noexcept
        {
            return static_cast<dim_t>( history_.size() );
        }

        /// Called as a reply's first token arrives, once its time is taken.
        void whenFirstTokenArrives( std::function<void()> action )
        {
            at_first_token_ = std::move( action );
        }

    private:

        ILanguageModel& model_;
        std::span<const std::int32_t> text_;
        std::size_t next_{ 0 };
        std::vector<std::int32_t> history_;
        double rate_{ 0.0 };
        std::size_t written_{ 0 };
        std::function<void()> at_first_token_{ [] {} };
    };

    void printLargestFirst( const std::map<std::string, double>& milliseconds, double total )
    {
        std::vector<std::pair<std::string, double>> rows( milliseconds.begin(), milliseconds.end() );
        std::ranges::sort( rows, std::ranges::greater{}, &std::pair<std::string, double>::second );

        for ( const auto& [name, time] : rows )
        {
            if ( time >= 0.005 * total )
                std::printf( "    %8.2f ms  %5.1f%%  %s\n", time, 100.0 * time / total, name.c_str() );
        }
    }

    /**
     * @brief One message, its wait divided among the components.
     *
     * On CUDA every component's output is observed and the device made to finish at each, so work that overlaps in an
     * ordinary run does not here: the observed wait is longer than the measured one, and is printed beside it. On Metal
     * the device times its own kernels.
     */
    void breakDown( ILanguageModel& model, Conversation& conversation, dim_t tokens, double measured )
    {
        std::map<std::string, double> milliseconds;
        double total = 0.0;

#if defined( MILA_HAS_CUDA )
        // The prompt's pass ends with the head. What a family does between it and the token's return -- the position
        // kept for the next message, the first decode step begun ahead -- is one figure of its own.
        bool reading = true;
        Clock::time_point last;

        const std::size_t observed = model.observe( "*", ComputePassMask::inference(),
            [&]( std::string_view path, ComputePass, std::string_view, const ITensor& )
            {
                if ( !reading )
                    return;

                finishDeviceWork();

                const auto now = Clock::now();
                milliseconds[ withoutLayerNumbers( path ) ] += Milliseconds( now - last ).count();
                last = now;
                reading = !path.ends_with( ".lm_head" );
            } );

        if ( observed == 0 )
        {
            model.stopObserving();
            std::printf( "    this model publishes no component's output, so its wait cannot be divided\n" );

            return;
        }

        conversation.whenFirstTokenArrives( [&]
            {
                milliseconds[ "(after the head: sampling, the position kept, the next step begun, the token's return)" ]
                    += Milliseconds( Clock::now() - last ).count();
                reading = false;
            } );

        finishDeviceWork();
        last = Clock::now();
        total = conversation.send( tokens ).count();
        model.stopObserving();
#else
        model.setDispatchProfiling( true );

        conversation.whenFirstTokenArrives( [&]
            {
                for ( const DispatchTime& time : model.dispatchProfile() )
                    milliseconds[ time.kernel ] = time.gpu_seconds * 1000.0;
            } );

        total = conversation.send( tokens ).count();
        model.setDispatchProfiling( false );
#endif

        conversation.whenFirstTokenArrives( [] {} );

        std::printf( "  where %lld tokens went (%.1f ms while watched, %.1f ms unwatched; components under 0.5%% left out):\n",
            static_cast<long long>( tokens ), total, measured );
        printLargestFirst( milliseconds, total );
    }

    void measure( ILanguageModel& model, std::span<const std::int32_t> text, dim_t context, const Options& options )
    {
        for ( const dim_t depth : options.depths )
        {
            dim_t needed = depth;

            // One run warms up and one is watched, beside those timed.
            for ( const dim_t message : options.messages )
                needed += ( message + kReplyTokens ) * ( options.runs + 2 );

            if ( options.reply_tokens > 0 )
                needed += kReplies * ( kReplyMessage + options.reply_tokens );

            if ( needed > context )
            {
                std::printf( "depth %lld: left out, it needs %lld tokens of context\n", static_cast<long long>( depth ),
                    static_cast<long long>( needed ) );
                continue;
            }

            Conversation conversation( model, text );
            const Milliseconds read = conversation.send( depth );

            std::printf( "depth %lld: read in %.0f ms\n", static_cast<long long>( depth ), read.count() );

            for ( const dim_t message : options.messages )
            {
                ( void )conversation.send( message );

                std::vector<double> waits;

                for ( int run = 0; run < options.runs; ++run )
                    waits.push_back( conversation.send( message ).count() );

                std::ranges::sort( waits );

                const double median = waits[ waits.size() / 2 ];

                std::printf( "  %lld tokens: first token in %.1f ms, the median of %d (%.1f to %.1f), at %lld tokens\n",
                    static_cast<long long>( message ), median, options.runs, waits.front(), waits.back(),
                    static_cast<long long>( conversation.length() ) );
                std::fflush( stdout );

                if ( options.breakdown )
                    breakDown( model, conversation, message, median );
            }

            for ( int reply = 0; options.reply_tokens > 0 && reply < kReplies; ++reply )
            {
                ( void )conversation.send( kReplyMessage, options.reply_tokens );
                std::printf( "  a reply of %zu tokens: %.1f tokens/s\n", conversation.written(), conversation.rate() );
                std::fflush( stdout );
            }
        }
    }

    std::vector<dim_t> lengthsOf( const std::string& list )
    {
        std::vector<dim_t> lengths;
        std::size_t from = 0;

        while ( from <= list.size() )
        {
            const std::size_t comma = std::min( list.find( ',', from ), list.size() );
            lengths.push_back( std::stoll( list.substr( from, comma - from ) ) );
            from = comma + 1;
        }

        if ( std::ranges::any_of( lengths, []( dim_t length ) { return length <= 0; } ) )
            throw std::invalid_argument( "a length must be above zero" );

        return lengths;
    }

    Options parse( int argc, char** argv )
    {
        Options options;

        for ( int index = 1; index < argc; ++index )
        {
            const std::string argument = argv[ index ];
            const auto next = [&]() -> std::string
            {
                if ( index + 1 >= argc )
                    throw std::invalid_argument( argument + " needs a value" );

                return argv[ ++index ];
            };

            if ( argument == "--model" )
            {
                options.model = next();
            } else if ( argument == "--text" )
            {
                options.text = next();
            } else if ( argument == "--device" )
            {
                options.device = std::stoi( next() );
            } else if ( argument == "--context" )
            {
                options.context = std::stoll( next() );
            } else if ( argument == "--draft-model" )
            {
                options.draft_model = next();
            } else if ( argument == "--drafts" )
            {
                options.draft_tokens = std::stoll( next() );
            } else if ( argument == "--headroom" )
            {
                options.headroom_mebibytes = std::stoull( next() );
            } else if ( argument == "--depths" )
            {
                options.depths = lengthsOf( next() );
            } else if ( argument == "--messages" )
            {
                options.messages = lengthsOf( next() );
            } else if ( argument == "--runs" )
            {
                options.runs = std::max( 1, std::stoi( next() ) );
            } else if ( argument == "--kv-cache" )
            {
                const std::string format = next();

                if ( format != "bf16" && format != "fp8" )
                    throw std::invalid_argument( "--kv-cache is bf16 or fp8" );

                options.fp8_cache = format == "fp8";
            } else if ( argument == "--reply" )
            {
                options.reply_tokens = std::max( 0, std::stoi( next() ) );
            } else if ( argument == "--no-breakdown" )
            {
                options.breakdown = false;
            } else
            {
                throw std::invalid_argument( "unknown argument " + argument );
            }
        }

        if ( options.model.empty() || options.text.empty() )
        {
            throw std::invalid_argument( "usage: mila-reply-latency --model <store name> --text <file> [--device N] "
                "[--context N] [--draft-model <weights>] [--drafts 6] [--headroom <MiB>] "
                "[--depths 3072,65536] [--messages 16,64,256] [--runs 5] [--reply 256] [--kv-cache bf16|fp8] "
                "[--no-breakdown]" );
        }

        return options;
    }

    Mila::Deployment::Request requestFor( const Options& options )
    {
        Mila::Deployment::Request request;

        if ( options.device )
        {
#if defined( MILA_HAS_CUDA )
            request.withAllowedDevices( DeviceId{ DeviceType::Cuda, *options.device } );
#else
            request.withAllowedDevices( DeviceId{ DeviceType::Metal, *options.device } );
#endif
        }

        if ( options.context )
            request.withContextLength( *options.context );

        if ( !options.draft_model.empty() )
            request.withSpeculativeDecode( options.draft_model, options.draft_tokens );

        if ( options.headroom_mebibytes )
            request.withHeadroom( *options.headroom_mebibytes << 20 );

        if ( options.fp8_cache )
            request.withKvCacheCompression( KvCacheCompression::FP8 );

        return request;
    }

    std::string contentsOf( const std::string& path )
    {
        std::ifstream file( path, std::ios::binary );

        if ( !file )
            throw std::runtime_error( "cannot read " + path );

        return std::string( std::istreambuf_iterator<char>( file ), std::istreambuf_iterator<char>() );
    }
}

int main( int argc, char** argv )
{
    try
    {
        const Options options = parse( argc, argv );

        Mila::initialize( 0, std::make_shared<Mila::Logging::ConsoleSink>( Mila::Logging::LogLevel::Warning ) );

        // Read before the model is opened, so a wrong name costs nothing.
        const std::string contents = contentsOf( options.text );

        const auto opening = Clock::now();
        ModelHandle handle = ModelHandle::open( options.model, requestFor( options ) );
        const double opened = Milliseconds( Clock::now() - opening ).count();
        const Mila::Deployment::Plan& plan = handle.plan();

        std::printf( "%s: context %lld, %s KV cache, prefill chunk %lld, opened in %.0f ms\n", options.model.c_str(),
            static_cast<long long>( plan.contextLength() ), options.fp8_cache ? "FP8" : "BF16",
            static_cast<long long>( plan.prefillChunkRows() ), opened );

        if ( plan.expertsOnDevice() )
            std::printf( "%lld experts a layer on the device\n", static_cast<long long>( *plan.expertsOnDevice() ) );

        const auto ids = handle.tokenizer().encode( contents );
        const std::vector<std::int32_t> text( ids.begin(), ids.end() );

        measure( handle.model(), text, plan.contextLength(), options );

        return 0;
    } catch ( const std::exception& error )
    {
        std::fprintf( stderr, "mila-reply-latency: %s\n", error.what() );

        return 1;
    }
}
