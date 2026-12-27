/**
 * @file SavedStateTiming.cpp
 * @brief The measurements of Specifications/Apps/Assistant/AssistantMasterSession.md 8.4: a conversation's state saved and
 *        restored against the prefill it replaces, and the master's wait for its first token over a working agent.
 *
 * Family-blind and device-blind: a model opened by its store name, on CUDA or on Metal.
 */

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <format>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

import Mila;

namespace
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Deployment;
    using namespace Mila::Agents;

    using Clock = std::chrono::steady_clock;
    using Milliseconds = std::chrono::duration<double, std::milli>;

    struct Options
    {
        std::string model;
        std::optional<int> device;
        std::optional<dim_t> context;
        std::vector<std::string> depths{ "8192", "32768", "planned" };
        int runs{ 3 };
        bool state{ true };
        bool turns{ false };
        dim_t turn_depth{ 8192 };
    };

    double median( std::vector<double> values )
    {
        if ( values.empty() )
            return 0.0;

        std::sort( values.begin(), values.end() );

        return values[ values.size() / 2 ];
    }

    template<typename TWork>
    double timed( TWork&& work )
    {
        const auto start = Clock::now();
        work();

        return Milliseconds( Clock::now() - start ).count();
    }

    std::vector<std::int32_t> promptOf( dim_t length )
    {
        std::vector<std::int32_t> prompt( static_cast<std::size_t>( length ) );

        for ( std::size_t index = 0; index < prompt.size(); ++index )
            prompt[ index ] = static_cast<std::int32_t>( 1000 + ( 37 * index ) % 7000 );

        return prompt;
    }

    /// A prefill of each depth from empty, then the state it leaves saved and restored `runs` times.
    void measureState( ILanguageModel& model, dim_t context, const Options& options )
    {
        GenerateParams once;
        once.max_new_tokens = 1;
        once.reuse_kv_prefix = false;
        once.sampling.temperature = 0.0f;

        const auto prefill = [&]( dim_t depth )
        {
            const auto prompt = promptOf( depth );

            return timed( [&] { ( void )model.generate( prompt, []( std::int32_t ) {}, once ); } );
        };

        // The first pass builds what a model builds lazily; it is not the prefill a restore replaces.
        ( void )prefill( std::min<dim_t>( 512, context - 1 ) );

        std::printf( "%10s %12s %12s %12s %12s %12s %10s\n",
            "depth", "prefill ms", "1st save ms", "save ms", "restore ms", "state MB", "restore/prefill" );

        for ( const std::string& asked : options.depths )
        {
            const dim_t depth = asked == "planned" ? context - 16 : static_cast<dim_t>( std::stoll( asked ) );

            if ( depth <= 0 || depth >= context )
            {
                std::printf( "%10s  skipped: the context is %lld\n", asked.c_str(), static_cast<long long>( context ) );
                continue;
            }

            const double prefill_ms = prefill( depth );

            ModelState state;
            const double first_save = timed( [&] { model.saveState( state ); } );
            const double first_restore = timed( [&] { model.restoreState( state ); } );

            std::vector<double> saves;
            std::vector<double> restores{ first_restore };

            for ( int run = 1; run < options.runs; ++run )
            {
                saves.push_back( timed( [&] { model.saveState( state ); } ) );
                restores.push_back( timed( [&] { model.restoreState( state ); } ) );
            }

            const double save_ms = saves.empty() ? first_save : median( saves );
            const double restore_ms = median( restores );

            std::printf( "%10lld %12.1f %12.1f %12.1f %12.1f %12.1f %10.3f\n", static_cast<long long>( depth ), prefill_ms,
                first_save, save_ms, restore_ms, static_cast<double>( state.hostBytes() ) / ( 1024.0 * 1024.0 ),
                restore_ms / prefill_ms );
        }
    }

    Session sessionFor( dim_t reply_tokens )
    {
        return Session{}
            .withSystemPrompt( "You are a careful assistant. Answer in plain sentences." )
            .withSampling( SamplingOverride{ .top_k = 1 } )
            .withLimits( { .reply_tokens = reply_tokens } );
    }

    /// A message of about `tokens` tokens: a passage repeated, and a question about it.
    std::string longMessage( dim_t tokens )
    {
        const std::string passage =
            "The river runs past the old mill, where the miller keeps his accounts in a green ledger by the window. ";
        std::string text;

        // About 22 tokens a passage in each family's vocabulary; arithmetic, not a count.
        for ( dim_t written = 0; written < tokens; written += 22 )
            text += passage;

        return text + "\nRetell this passage at length, in your own words, and then describe at length what the miller "
            "might keep in his ledger and why.";
    }

    /// How long a response waited for its first token.
    Milliseconds firstTokenOf( Agent& agent, const std::string& message )
    {
        const auto sent = Clock::now();
        std::optional<Clock::time_point> first;

        ( void )agent.respond( message, [&]( const AgentEvent& event )
            {
                if ( event.kind == AgentEvent::Kind::Token && !first )
                    first = Clock::now();
            } );

        return first ? Milliseconds( *first - sent ) : Milliseconds( 0 );
    }

    /**
     * The master's wait for its first token: sending while a worker generates, with the worker parked, and with its
     * own conversation already on the device; and a cold worker's first token after the master.
     */
    void measureTurns( const std::shared_ptr<SharedModel>& shared, const Options& options )
    {
        Agent worker( shared, sessionFor( 512 ), TurnPriority::WhenIdle );
        Agent master( shared, sessionFor( 32 ), TurnPriority::First );

        // The master's conversation first, so it has a state to park and to come back to.
        ( void )master.respond( "Name three rivers in Europe." );

        std::atomic<int> worker_tokens{ 0 };
        std::mutex mutex;
        std::condition_variable reached;
        bool started = false;

        std::thread working( [&]
            {
                ( void )worker.respond( longMessage( options.turn_depth ), [&]( const AgentEvent& event )
                    {
                        if ( event.kind == AgentEvent::Kind::Token && ++worker_tokens == 64 )
                        {
                            const std::lock_guard lock( mutex );
                            started = true;
                            reached.notify_all();
                        }
                    } );

                const std::lock_guard lock( mutex );
                started = true;
                reached.notify_all();
            } );

        {
            std::unique_lock lock( mutex );
            reached.wait( lock, [&] { return started; } );
        }

        const int before = worker_tokens.load();
        const Milliseconds over_worker = firstTokenOf( master, "And which of them is the longest?" );
        const int after = worker_tokens.load();

        working.join();

        const int worker_total = worker_tokens.load();

        const Milliseconds worker_parked = firstTokenOf( master, "Which of them flows through Vienna?" );
        const Milliseconds master_on_device = firstTokenOf( master, "Name one more." );

        Agent cold( shared, sessionFor( 32 ), TurnPriority::WhenIdle );
        const Milliseconds cold_start = firstTokenOf( cold, "Name a mountain in Europe." );

        std::printf( "worker conversation ~%lld tokens; the worker at token %d when the master sent, %d when its first token "
            "came, %d at its end\n", static_cast<long long>( options.turn_depth ), before, after, worker_total );

        if ( after >= worker_total )
            std::printf( "NOT MEASURED: the worker had finished before the master's first token, so nothing was preempted\n" );
        std::printf( "master's first token: over a working agent %.1f ms, the worker parked %.1f ms, its own state on the device %.1f ms\n",
            over_worker.count(), worker_parked.count(), master_on_device.count() );
        std::printf( "a cold worker's first token after the master: %.1f ms\n", cold_start.count() );
    }

    Options parse( int argc, char** argv )
    {
        Options options;

        for ( int index = 1; index < argc; ++index )
        {
            const std::string arg = argv[ index ];
            const auto next = [&]() -> std::string
            {
                if ( index + 1 >= argc )
                    throw std::invalid_argument( arg + " needs a value" );

                return argv[ ++index ];
            };

            if ( arg == "--model" )
            {
                options.model = next();
            } else if ( arg == "--device" )
            {
                options.device = std::stoi( next() );
            } else if ( arg == "--context" )
            {
                options.context = std::stoll( next() );
            } else if ( arg == "--depths" )
            {
                options.depths.clear();
                const std::string list = next();
                std::size_t from = 0;

                while ( from <= list.size() )
                {
                    const std::size_t comma = std::min( list.find( ',', from ), list.size() );
                    options.depths.push_back( list.substr( from, comma - from ) );
                    from = comma + 1;
                }
            } else if ( arg == "--runs" )
            {
                options.runs = std::max( 1, std::stoi( next() ) );
            } else if ( arg == "--turns" )
            {
                options.turns = true;
            } else if ( arg == "--turns-only" )
            {
                options.turns = true;
                options.state = false;
            } else if ( arg == "--turn-depth" )
            {
                options.turn_depth = std::stoll( next() );
            } else
            {
                throw std::invalid_argument( "unknown argument " + arg );
            }
        }

        if ( options.model.empty() )
        {
            throw std::invalid_argument( "usage: mila-saved-state-timing --model <store name> [--device N] [--context N] "
                "[--depths 8192,32768,planned] [--runs 3] [--turns | --turns-only] [--turn-depth 8192]" );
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

        return request;
    }
}

int main( int argc, char** argv )
{
    try
    {
        const Options options = parse( argc, argv );

        Mila::initialize( 0, std::make_shared<Mila::Logging::ConsoleSink>( Mila::Logging::LogLevel::Warning ) );

        auto shared = std::make_shared<SharedModel>( Agent::Handle::open( options.model, requestFor( options ) ) );
        const dim_t context = shared->handle().plan().contextLength();

        std::printf( "%s: context %lld\n", options.model.c_str(), static_cast<long long>( context ) );

        if ( options.state )
            measureState( shared->handle().model(), context, options );

        if ( options.turns )
            measureTurns( shared, options );

        return 0;
    } catch ( const std::exception& error )
    {
        std::fprintf( stderr, "mila-saved-state-timing: %s\n", error.what() );

        return 1;
    }
}
