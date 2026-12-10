/**
 * @file ProjectPlacement.cpp
 * @brief The bodies of the placement functions; the interface is Assistant.ProjectPlacement.ixx.
 */

module Assistant.ProjectPlacement;

import std;
import nlohmann.json;

namespace Mila::Assistant
{
    namespace
    {
        const nlohmann::json* find( std::string_view id, const std::vector<nlohmann::json>& projects )
        {
            for ( const nlohmann::json& project : projects )
            {
                if ( project.value( "id", std::string{} ) == id )
                {
                    return &project;
                }
            }

            return nullptr;
        }
    }

    std::string holderOf( const nlohmann::json& project, const std::vector<nlohmann::json>& projects )
    {
        const nlohmann::json within = project.value( "within", nlohmann::json( nullptr ) );

        if ( !within.is_string() || find( within.get<std::string>(), projects ) == nullptr )
        {
            return {};
        }

        return within.get<std::string>();
    }

    std::vector<std::string> holdersOf( std::string_view id, const std::vector<nlohmann::json>& projects )
    {
        std::vector<std::string> holders;
        std::set<std::string, std::less<>> seen{ std::string( id ) };
        const nlohmann::json* at = find( id, projects );

        while ( at != nullptr )
        {
            const std::string holder = holderOf( *at, projects );

            if ( holder.empty() || !seen.insert( holder ).second )
            {
                break;
            }

            holders.push_back( holder );
            at = find( holder, projects );
        }

        return holders;
    }

    std::vector<std::string> heldBy( std::string_view id, const std::vector<nlohmann::json>& projects )
    {
        std::vector<std::string> held;

        for ( const nlohmann::json& project : projects )
        {
            if ( holderOf( project, projects ) == id )
            {
                held.push_back( project.value( "id", std::string{} ) );
            }
        }

        return held;
    }

    std::optional<std::string> placementProblem( std::string_view id, std::string_view within,
        const std::vector<nlohmann::json>& projects )
    {
        if ( find( id, projects ) == nullptr )
        {
            return "That project is no longer stored.";
        }

        if ( within.empty() )
        {
            return std::nullopt;
        }

        const nlohmann::json* holder = find( within, projects );

        if ( holder == nullptr )
        {
            return "The project to place it in is no longer stored.";
        }

        if ( within == id )
        {
            return "A project cannot be within itself.";
        }

        const std::vector<std::string> above = holdersOf( within, projects );

        if ( std::ranges::find( above, id ) != above.end() )
        {
            return std::format( "The project {} is within this one, so this one cannot be within it.",
                holder->value( "name", std::string{} ) );
        }

        return std::nullopt;
    }
}
