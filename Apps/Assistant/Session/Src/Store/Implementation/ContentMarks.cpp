/**
 * @file ContentMarks.cpp
 * @brief Assistant.ContentMarks' bodies.
 */

module Assistant.ContentMarks;

import std;
import nlohmann.json;
import Assistant.StoredContent;

import Mila;

namespace Mila::Assistant
{
    using Mila::Dnn::Conversation::ContentSource;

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

        bool isTrue( const nlohmann::json& object, std::string_view key )
        {
            const auto value = object.find( key );

            return value != object.end() && value->is_boolean() && value->get<bool>();
        }

        /// Whether any part of a message of the person's satisfies @p brings, one that came from outside.
        bool anyBrought( const nlohmann::json& message, const std::function<bool( const nlohmann::json& )>& brings )
        {
            const nlohmann::json content = message.value( "content", nlohmann::json( nullptr ) );

            return content.is_array() && std::ranges::any_of( content, [&brings]( const nlohmann::json& part )
                {
                    const ContentSource source = sourceNamed( text( part, "source" ) );

                    return source != ContentSource::Typed && source != ContentSource::Program && brings( part );
                } );
        }

        bool anyCall( const nlohmann::json& message, const std::function<bool( const nlohmann::json& )>& is )
        {
            const nlohmann::json calls = message.value( "tool_calls", nlohmann::json( nullptr ) );

            return calls.is_array() && std::ranges::any_of( calls, [&is]( const nlohmann::json& call ) { return call.is_object() && is( call ); } );
        }

        /// Where in the chat's messages the source came in, or nothing where that cannot be told.
        std::optional<std::size_t> placeOf( const nlohmann::json& source, const nlohmann::json& conversation, const nlohmann::json& messages )
        {
            // To the second, since the two are written with and without a fraction. One from before the chat began came in
            // with the conversation that went on into it.
            const std::string when = text( source, "time" ).substr( 0, 19 );

            if ( when.empty() || when < text( conversation, "created" ).substr( 0, 19 ) )
            {
                return std::nullopt;
            }

            const std::string brought = text( source, "brought" );

            for ( std::size_t index = 0; index < messages.size(); ++index )
            {
                const nlohmann::json& message = messages[ index ];

                if ( !message.is_object() )
                {
                    continue;
                }

                const bool here = !brought.empty()
                    ? anyBrought( message, [&]( const nlohmann::json& part )
                        {
                            return text( part, "source" ) == brought && ( text( part, "type" ) == "image" ) == isTrue( source, "picture" );
                        } )
                    : anyCall( message, [&]( const nlohmann::json& call )
                        {
                            return !text( source, "tool" ).empty() && text( call, "name" ) == text( source, "tool" )
                                && text( call, "arguments" ) == text( source, "arguments" );
                        } );

                if ( here )
                {
                    return index;
                }
            }

            return std::nullopt;
        }
    }

    bool chatIsExposed( const nlohmann::json& conversation )
    {
        const auto exposure = conversation.find( "exposure" );

        if ( exposure != conversation.end() )
        {
            return !exposure->is_null() && !( exposure->is_array() && exposure->empty() );
        }

        // Stored before the mark was: every tool result counts, as Session::openConversation counts it.
        const auto turns = conversation.find( "turns" );

        if ( turns == conversation.end() || !turns->is_array() )
        {
            return false;
        }

        return std::ranges::any_of( *turns, []( const nlohmann::json& turn ) { return text( turn, "role" ) == "tool"; } );
    }

    bool saysWhatWasTyped( const nlohmann::json& conversation, const nlohmann::json& message )
    {
        return isTrue( conversation, "sources_kept" ) && message.is_object() && !isTrue( message, "unmarked" );
    }

    std::vector<bool> markedReplies( const nlohmann::json& conversation )
    {
        const auto stored = conversation.find( "messages" );
        const nlohmann::json none = nlohmann::json::array();
        const nlohmann::json& messages = stored != conversation.end() && stored->is_array() ? *stored : none;

        // From which message on a reply that does not say is taken for marked.
        std::size_t marked_from = messages.size();

        if ( chatIsExposed( conversation ) )
        {
            const auto exposure = conversation.find( "exposure" );
            const bool listed = exposure != conversation.end() && exposure->is_array() && !exposure->empty();

            marked_from = listed ? placeOf( exposure->front(), conversation, messages ).value_or( 0 ) : 0;
        }

        // Never later than what the messages themselves show.
        for ( std::size_t index = 0; index < marked_from; ++index )
        {
            const nlohmann::json& message = messages[ index ];

            if ( !message.is_object() )
            {
                continue;
            }

            const bool untold = text( message, "role" ) == "user" && !isTrue( message, "app" ) && !saysWhatWasTyped( conversation, message );

            if ( untold || anyBrought( message, []( const nlohmann::json& ) { return true; } )
                || anyCall( message, []( const nlohmann::json& call ) { return isTrue( call, "exposes" ); } ) )
            {
                marked_from = index;
            }
        }

        std::vector<bool> marked( messages.size(), false );

        for ( std::size_t index = 0; index < messages.size(); ++index )
        {
            const nlohmann::json& message = messages[ index ];

            if ( text( message, "role" ) != "assistant" )
            {
                continue;
            }

            const auto said = message.find( "marked" );
            marked[ index ] = said != message.end() && said->is_boolean() ? said->get<bool>() : index >= marked_from;
        }

        return marked;
    }

    bool nameIsMarked( const nlohmann::json& conversation )
    {
        if ( text( conversation, "named_by" ) == "person" )
        {
            return false;
        }

        const auto said = conversation.find( "title_marked" );

        if ( said != conversation.end() && said->is_boolean() )
        {
            return said->get<bool>();
        }

        // It does not say when it was given, so one from a chat that has read from outside, or that cannot say what was
        // typed, counts as marked.
        return chatIsExposed( conversation ) || !isTrue( conversation, "sources_kept" );
    }
}
