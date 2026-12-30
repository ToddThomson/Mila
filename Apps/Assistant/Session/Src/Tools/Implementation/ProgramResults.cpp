/**
 * @file ProgramResults.cpp
 * @brief Programs' endings, kept by chat and path.
 */

module Assistant.ProgramResults;

import std;

namespace Mila::Assistant
{
    void ProgramResults::closed( std::string chat, std::string path, Ending ending )
    {
        std::lock_guard<std::mutex> lock( mutex_ );

        // One ending a program: the model is told how it ended last, not every time it ran.
        std::erase_if( kept_, [&]( const Kept& kept ) { return kept.chat == chat && kept.path == path; } );
        kept_.push_back( { std::move( chat ), std::move( path ), std::move( ending ), false } );
    }

    std::optional<ProgramResults::Ending> ProgramResults::read( std::string_view chat, std::string_view path )
    {
        std::lock_guard<std::mutex> lock( mutex_ );
        const auto found = std::ranges::find_if( kept_, [&]( const Kept& kept ) { return kept.chat == chat && kept.path == path; } );

        if ( found == kept_.end() )
        {
            return std::nullopt;
        }

        found->told = true;

        return found->ending;
    }

    std::vector<std::pair<std::string, ProgramResults::Ending>> ProgramResults::untold( std::string_view chat ) const
    {
        std::lock_guard<std::mutex> lock( mutex_ );
        std::vector<std::pair<std::string, Ending>> endings;

        for ( const Kept& kept : kept_ )
        {
            if ( kept.chat == chat && !kept.told )
            {
                endings.emplace_back( kept.path, kept.ending );
            }
        }

        return endings;
    }

    void ProgramResults::told( std::string_view chat, std::string_view path )
    {
        std::lock_guard<std::mutex> lock( mutex_ );
        const auto found = std::ranges::find_if( kept_, [&]( const Kept& kept ) { return kept.chat == chat && kept.path == path; } );

        if ( found != kept_.end() )
        {
            found->told = true;
        }
    }
}
