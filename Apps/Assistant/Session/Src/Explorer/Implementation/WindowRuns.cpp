/**
 * @file WindowRuns.cpp
 * @brief Programs with a window kept by run, said as they open and close, and ended on End, on stop or with Mila.
 */

module Assistant.WindowRuns;

import std;
import nlohmann.json;
import Mila;

namespace Mila::Assistant
{
    namespace
    {
        void requestStop( std::stop_source source )
        {
            source.request_stop();
        }
    }

    WindowRuns::WindowRuns( Send send )
        : send_( std::move( send ) )
    {
    }

    WindowRuns::~WindowRuns()
    {
        std::vector<Detached> detached;

        {
            std::lock_guard<std::mutex> lock( mutex_ );
            closing_ = true;

            for ( auto& [run, going] : going_ )
            {
                going.stop.request_stop();
            }

            detached = std::move( detached_ );
        }

        // Joined outside the lock, since each says its close, which takes it.
        detached.clear();
    }

    std::optional<std::pair<std::uint64_t, std::stop_source>> WindowRuns::open( const Named& named )
    {
        std::uint64_t run = 0;
        std::stop_source stop;

        {
            std::lock_guard<std::mutex> lock( mutex_ );

            if ( closing_ )
            {
                return std::nullopt;
            }

            run = next_++;
            Going going;
            going.named = named;
            going.stop = stop;
            going_.emplace( run, std::move( going ) );
        }

        send_( "program.window_opened", {
            { "run", run },
            { "project", named.project },
            { "chat", named.chat },
            { "path", named.path },
            { "name", named.name } } );

        return std::make_pair( run, stop );
    }

    void WindowRuns::close( std::uint64_t run, const Named& named, const Mila::Agents::ProgramResult* result, std::string_view problem )
    {
        {
            std::lock_guard<std::mutex> lock( mutex_ );
            going_.erase( run );
        }

        const nlohmann::ordered_json exit_code = result != nullptr && !result->stopped
            ? nlohmann::ordered_json( result->exit_code )
            : nlohmann::ordered_json( nullptr );
        const bool ended = result != nullptr && result->stopped;
        const nlohmann::ordered_json said_problem = problem.empty()
            ? nlohmann::ordered_json( nullptr )
            : nlohmann::ordered_json( std::string( problem ) );

        send_( "program.window_closed", {
            { "run", run },
            { "project", named.project },
            { "chat", named.chat },
            { "path", named.path },
            { "name", named.name },
            { "exit_code", exit_code },
            { "ended", ended },
            { "problem", said_problem } } );
    }

    Mila::Agents::ProgramResult WindowRuns::run( const Named& named, const Body& body, std::stop_token stop )
    {
        const std::optional<std::pair<std::uint64_t, std::stop_source>> opened = open( named );

        if ( !opened.has_value() )
        {
            throw std::runtime_error( "Mila is closing, so the program was not run" );
        }

        const std::uint64_t run_id = opened->first;
        const std::stop_source own = opened->second;

        // The caller's stop, a stopped reply or Mila closing, ends it as the person's End does.
        const std::stop_callback on_stop( stop, [own] { requestStop( own ); } );

        Mila::Agents::ProgramResult result;

        try
        {
            result = body( own.get_token() );
        } catch ( const std::exception& error ) {
            close( run_id, named, nullptr, error.what() );

            throw;
        }

        close( run_id, named, &result, {} );

        return result;
    }

    void WindowRuns::runDetached( const Named& named, const Body& body, const Closed& closed,
        const std::shared_ptr<std::atomic<bool>>& done, std::stop_token stop )
    {
        std::optional<Mila::Agents::ProgramResult> result;
        std::string problem;

        try
        {
            result = run( named, body, stop );
        } catch ( const std::exception& error ) {
            // Already said to the page, in the run's close.
            problem = error.what();
        }

        if ( closed && !closing() )
        {
            closed( named, result.has_value() ? &*result : nullptr, problem );
        }

        done->store( true );
    }

    bool WindowRuns::closing() const
    {
        std::lock_guard<std::mutex> lock( mutex_ );

        return closing_;
    }

    void WindowRuns::start( Named named, Body body, Closed closed )
    {
        std::lock_guard<std::mutex> lock( mutex_ );

        if ( closing_ )
        {
            return;
        }

        // Those that have ended are joined at once, since they have nothing left to do.
        std::erase_if( detached_, []( const Detached& detached ) { return detached.done->load(); } );

        Detached detached;
        detached.done = std::make_shared<std::atomic<bool>>( false );
        const std::shared_ptr<std::atomic<bool>> done = detached.done;
        detached.thread = std::jthread( [this, named = std::move( named ), body = std::move( body ), closed = std::move( closed ), done](
            std::stop_token stop )
            {
                runDetached( named, body, closed, done, stop );
            } );
        detached_.push_back( std::move( detached ) );
    }

    bool WindowRuns::handle( const nlohmann::json& request )
    {
        const auto type = request.find( "type" );

        if ( type == request.end() || !type->is_string() || type->get<std::string>() != "program.end" )
        {
            return false;
        }

        const auto run = request.find( "run" );

        if ( run != request.end() && run->is_number_unsigned() )
        {
            end( run->get<std::uint64_t>() );
        }

        return true;
    }

    bool WindowRuns::end( std::uint64_t run )
    {
        std::lock_guard<std::mutex> lock( mutex_ );
        const auto found = going_.find( run );

        if ( found == going_.end() )
        {
            return false;
        }

        found->second.stop.request_stop();

        return true;
    }

    std::size_t WindowRuns::running() const
    {
        std::lock_guard<std::mutex> lock( mutex_ );

        return going_.size();
    }

    bool WindowRuns::going( std::string_view chat, std::string_view path ) const
    {
        std::lock_guard<std::mutex> lock( mutex_ );

        return std::ranges::any_of( going_, [&]( const auto& entry )
            {
                return entry.second.named.chat == chat && entry.second.named.path == path;
            } );
    }
}
