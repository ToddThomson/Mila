/**
 * @file SuggestedInstructions.cpp
 * @brief Reading a project's journal and a chat's stored calls for whose instructions are whose.
 */

module Assistant.SuggestedInstructions;

import std;
import nlohmann.json;
import Assistant.WorkspaceTools;

namespace Mila::Assistant
{
    namespace
    {
        std::string text( const nlohmann::json& object, const char* key )
        {
            if ( !object.is_object() )
            {
                return {};
            }

            const auto value = object.find( key );

            return value != object.end() && value->is_string() ? value->get<std::string>() : std::string{};
        }

        /// The instructions an entry's @p part holds, its `changes` or its `record`, when it holds any.
        std::optional<std::string> instructionsIn( const nlohmann::json& entry, const char* part )
        {
            const auto held = entry.find( part );

            if ( held == entry.end() || !held->is_object() || !held->contains( "instructions" ) )
            {
                return std::nullopt;
            }

            return text( *held, "instructions" );
        }
    }

    bool instructionsAreThePersons( std::span<const nlohmann::json> entries, std::string_view instructions )
    {
        for ( const nlohmann::json& entry : entries | std::views::reverse )
        {
            if ( !entry.is_object() )
            {
                continue;
            }

            if ( const std::optional<std::string> changed = instructionsIn( entry, "changes" ) )
            {
                return *changed == instructions && text( entry, "who" ) == "you";
            }

            if ( const std::optional<std::string> recorded = instructionsIn( entry, "record" ); recorded && *recorded != instructions )
            {
                return false;
            }
        }

        return false;
    }

    bool suggestsUnagreedInstructions( const nlohmann::json& message )
    {
        if ( !message.is_object() || !message.contains( "tool_calls" ) || !message[ "tool_calls" ].is_array() )
        {
            return false;
        }

        return std::ranges::any_of( message[ "tool_calls" ], []( const nlohmann::json& call )
            {
                if ( text( call, "name" ) != WorkspaceTools::kChangeProjectName )
                {
                    return false;
                }

                const nlohmann::json asked = nlohmann::json::parse( text( call, "arguments" ), nullptr, false );

                // Arguments that cannot be read may hold them.
                const bool gives = asked.is_object() ? asked.contains( "instructions" ) : true;
                const nlohmann::json offer = call.value( "offer", nlohmann::json( nullptr ) );

                return gives && !( text( offer, "kind" ) == kInstructionsOffer && text( offer, "state" ) == "used" );
            } );
    }

    bool settleSuggestionOnCalls( nlohmann::json& calls, std::string_view id, std::string_view state )
    {
        if ( !calls.is_array() || id.empty() )
        {
            return false;
        }

        for ( nlohmann::json& call : calls )
        {
            if ( !call.is_object() || !call.contains( "offer" ) )
            {
                continue;
            }

            nlohmann::json& offer = call[ "offer" ];

            if ( text( offer, "kind" ) == kInstructionsOffer && text( offer, "id" ) == id )
            {
                offer[ "state" ] = state;

                return true;
            }
        }

        return false;
    }

    bool settleSuggestionInMessages( nlohmann::json& messages, std::string_view id, std::string_view state )
    {
        if ( !messages.is_array() )
        {
            return false;
        }

        return std::ranges::any_of( messages, [&]( nlohmann::json& message )
            {
                return message.is_object() && message.contains( "tool_calls" )
                    && settleSuggestionOnCalls( message[ "tool_calls" ], id, state );
            } );
    }

    bool onlySuggestsInstructions( std::string_view arguments )
    {
        const nlohmann::json asked = nlohmann::json::parse( arguments.begin(), arguments.end(), nullptr, false );

        if ( !asked.is_object() || !asked.contains( "instructions" ) )
        {
            return false;
        }

        for ( auto field = asked.begin(); field != asked.end(); ++field )
        {
            if ( field.key() != "project" && field.key() != "instructions" )
            {
                return false;
            }
        }

        return true;
    }
}
