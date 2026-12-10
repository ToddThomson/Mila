/**
 * @file WorkspaceChanges.cpp
 * @brief Finding the one project or chat a workspace tool's words name.
 */

module Assistant.WorkspaceChanges;

import std;
import nlohmann.json;
import Assistant.Places;

namespace Mila::Assistant
{
    namespace
    {
        std::string text( const nlohmann::json& object, std::string_view key )
        {
            if ( !object.is_object() )
            {
                return {};
            }

            const auto value = object.find( key );

            return value != object.end() && value->is_string() ? value->get<std::string>() : std::string{};
        }

        std::string trimmed( std::string_view line )
        {
            const auto first = line.find_first_not_of( " \t\r\n\"'" );

            if ( first == std::string_view::npos )
            {
                return {};
            }

            const auto last = line.find_last_not_of( " \t\r\n\"'" );

            return std::string( line.substr( first, last - first + 1 ) );
        }

        std::string folded( std::string_view words )
        {
            std::string lower = trimmed( words );

            std::ranges::transform( lower, lower.begin(), []( unsigned char character )
                {
                    return static_cast<char>( std::tolower( character ) );
                } );

            return lower;
        }

        std::string joined( const nlohmann::json& fit, std::string_view field )
        {
            std::string names;

            for ( const nlohmann::json& place : fit )
            {
                names += names.empty() ? "" : "; ";
                names += text( place, field );
            }

            return names;
        }

        /// The places @p words name of one kind, `project` or `chat`.
        nlohmann::json placesOf( std::string_view view, std::string_view words, std::span<const nlohmann::json> projects,
            const nlohmann::json& chats, std::string_view open_chat )
        {
            nlohmann::json fit = nlohmann::json::array();

            for ( const nlohmann::json& place : findPlaces( words, projects, chats, open_chat ) )
            {
                if ( place.value( "view", std::string{} ) == view )
                {
                    fit.push_back( place );
                }
            }

            return fit;
        }

        nlohmann::json refusal( std::string_view kind, const nlohmann::json& fit, std::string_view nothing_done, bool names_allowed )
        {
            if ( fit.empty() )
            {
                return { { "result", std::format( "No {} is called that, and {}. Ask the user which they meant.", kind, nothing_done ) } };
            }

            if ( !names_allowed )
            {
                return { { "result", std::format( "{} {}s fit, and {}. Ask the user which they meant.", fit.size(), kind, nothing_done ) } };
            }

            return { { "result", std::format( "Several {}s fit, {}, and {}. Ask the user which they meant.", kind, joined( fit, "name" ),
                nothing_done ) } };
        }
    }

    nlohmann::json projectNamed( std::string_view words, std::span<const nlohmann::json> projects, std::string_view nothing_done,
        bool names_allowed )
    {
        const std::string named = trimmed( words );
        const nlohmann::json fit = named.empty() ? nlohmann::json::array()
            : placesOf( "project", named, projects, nlohmann::json::array(), {} );

        if ( fit.size() == 1 )
        {
            return { { "project", { { "id", fit[ 0 ][ "id" ] }, { "name", fit[ 0 ][ "name" ] } } } };
        }

        return refusal( "project", fit, nothing_done, names_allowed );
    }

    nlohmann::json chatNamedBy( std::string_view words, const nlohmann::json& chats, std::string_view open_chat,
        std::string_view nothing_done, bool names_allowed )
    {
        const std::string named = trimmed( words );
        const nlohmann::json fit = named.empty() ? nlohmann::json::array()
            : placesOf( "chat", named, {}, chats, open_chat );

        if ( fit.size() != 1 )
        {
            return refusal( "chat", fit, nothing_done, names_allowed );
        }

        const std::string id = text( fit[ 0 ], "id" );

        for ( const nlohmann::json& chat : chats )
        {
            if ( text( chat, "id" ) == id )
            {
                return { { "chat", { { "id", id }, { "title", text( chat, "title" ) }, { "project", text( chat, "project" ) } } } };
            }
        }

        return refusal( "chat", nlohmann::json::array(), nothing_done, names_allowed );
    }

    bool namesWorkspace( std::string_view words )
    {
        const std::string named = folded( words );

        return named.empty() || named == "workspace" || named == "the workspace" || named == "my workspace" || named == "none";
    }

    bool namesNoProject( std::string_view words )
    {
        const std::string named = folded( words );

        return named.empty() || named == "none" || named == "no project" || named == "workspace" || named == "the workspace";
    }
}
