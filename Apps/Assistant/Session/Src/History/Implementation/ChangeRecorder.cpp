/**
 * @file ChangeRecorder.cpp
 * @brief A tool's change to a project kept between two versions of it.
 */

module Assistant.ChangeRecorder;

import std;
import Assistant.ProjectHistory;
import Assistant.VersionOrigin;
import Mila;

namespace Mila::Assistant
{
    ChangeRecorder::ChangeRecorder( Say say )
        : say_( std::move( say ) )
    {
    }

    Mila::Agents::ToolResult ChangeRecorder::run( const std::filesystem::path& root, const VersionOrigin& origin,
        std::stop_token stop, const Change& change )
    {
        const bool saved = record( root, {}, stop, "Mila could not save this project as it was, so the change it is making cannot be undone" );

        if ( stop.stop_requested() )
        {
            throw std::runtime_error( "stopped before anything was changed" );
        }

        // Saved only when the person's changes were: one version would otherwise hold both, as Mila's. Not stopped with
        // the turn, whose change is made by then.
        const auto after = [ & ]
            {
                if ( saved )
                {
                    static_cast<void>( record( root, origin, {}, "Mila could not save a version of this project after changing it" ) );
                }
            };

        try
        {
            Mila::Agents::ToolResult result = change();
            after();

            return result;
        }
        catch ( ... )
        {
            after();

            throw;
        }
    }

    ProjectHistory& ChangeRecorder::historyOf( const std::filesystem::path& root )
    {
        const std::scoped_lock lock( mutex_ );
        std::unique_ptr<ProjectHistory>& history = histories_[ std::filesystem::absolute( root ).lexically_normal() ];

        if ( !history )
        {
            history = std::make_unique<ProjectHistory>( root );
        }

        return *history;
    }

    bool ChangeRecorder::record( const std::filesystem::path& root, const VersionOrigin& origin, std::stop_token stop, std::string_view problem )
    {
        try
        {
            static_cast<void>( historyOf( root ).record( origin, stop ) );

            const std::scoped_lock lock( mutex_ );
            told_.erase( root );

            return true;
        }
        catch ( const std::exception& error )
        {
            {
                const std::scoped_lock lock( mutex_ );

                if ( !told_.insert( root ).second )
                {
                    return false;
                }
            }

            say_( std::format( "{}: {}.", problem, error.what() ) );

            return false;
        }
    }
}
