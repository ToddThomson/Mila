/**
 * @file StoredContent.cpp
 * @brief Assistant.StoredContent's bodies.
 */

module Assistant.StoredContent;

import std;
import nlohmann.json;
import Assistant.ChatPictures;

import Mila;

namespace Mila::Assistant
{
    using Mila::Dnn::Conversation::Content;
    using Mila::Dnn::Conversation::ContentSource;
    using Mila::Dnn::Conversation::Role;

    namespace
    {
        constexpr std::array<std::pair<ContentSource, std::string_view>, 7> kSources{ {
            { ContentSource::Typed, "typed" }, { ContentSource::Pasted, "pasted" }, { ContentSource::Dropped, "dropped" },
            { ContentSource::Attached, "attached" }, { ContentSource::Tool, "tool" }, { ContentSource::Model, "model" },
            { ContentSource::Program, "program" } } };

        std::string field( const nlohmann::json& part, const char* key )
        {
            return part.is_object() && part.contains( key ) && part[ key ].is_string() ? part[ key ].get<std::string>() : std::string{};
        }

        Mila::Dnn::dim_t length( const nlohmann::json& part, const char* key )
        {
            return part.contains( key ) && part[ key ].is_number_integer() ? part[ key ].get<Mila::Dnn::dim_t>() : 0;
        }
    }

    std::string_view sourceName( ContentSource source )
    {
        return std::ranges::find( kSources, source, &std::pair<ContentSource, std::string_view>::first )->second;
    }

    ContentSource sourceNamed( std::string_view name )
    {
        const auto known = std::ranges::find( kSources, name, &std::pair<ContentSource, std::string_view>::second );

        return known == kSources.end() ? ContentSource::Pasted : known->first;
    }

    ContentSource sourceOf( Role role )
    {
        switch ( role )
        {
            case Role::System:    return ContentSource::Program;
            case Role::Assistant: return ContentSource::Model;
            case Role::Tool:      return ContentSource::Tool;
            case Role::User:      break;
        }

        return ContentSource::Typed;
    }

    nlohmann::json contentToJson( const Content& content, Role role, const std::string& chat, ChatPictures& pictures )
    {
        const bool own = std::ranges::all_of( content.parts(), [role]( const Content::Part& part )
            {
                const auto* text = std::get_if<Content::Text>( &part );

                return text != nullptr && text->source == sourceOf( role );
            } );

        if ( own )
        {
            return content.text();
        }

        nlohmann::json parts = nlohmann::json::array();

        for ( const Content::Part& part : content.parts() )
        {
            if ( const auto* text = std::get_if<Content::Text>( &part ) )
            {
                parts.push_back( { { "type", "text" }, { "source", sourceName( text->source ) }, { "text", text->text } } );

                continue;
            }

            const auto& held = std::get<Content::Image>( part );

            parts.push_back( { { "type", "image" }, { "source", sourceName( held.source ) }, { "file", pictures.keep( chat, held.image ) },
                { "name", held.image.name }, { "width", held.image.width }, { "height", held.image.height } } );
        }

        return parts;
    }

    Content contentFromJson( const nlohmann::json& stored, Role role, const std::string& chat, const ChatPictures& pictures )
    {
        if ( stored.is_string() )
        {
            return Content( stored.get<std::string>(), sourceOf( role ) );
        }

        Content content;

        for ( const nlohmann::json& part : stored.is_array() ? stored : nlohmann::json::array() )
        {
            const ContentSource source = sourceNamed( field( part, "source" ) );

            if ( field( part, "type" ) == "text" )
            {
                content.add( Content::Text( field( part, "text" ), source ) );
            }
            else if ( field( part, "type" ) == "image" )
            {
                const std::string name = field( part, "name" );
                std::optional<Mila::Dnn::Conversation::ImageContent> image = pictures.load( chat, field( part, "file" ), name,
                    length( part, "width" ), length( part, "height" ) );

                if ( image.has_value() )
                {
                    content.add( Content::Image( std::move( *image ), source ) );
                }
                else
                {
                    content.add( Content::Text( std::format( "\n[A picture was here{}{}. You cannot see it.]\n", name.empty() ? "" : ": ", name ),
                        ContentSource::Program ) );
                }
            }
        }

        return content;
    }

    std::string storedText( const nlohmann::json& message )
    {
        const nlohmann::json content = message.is_object() ? message.value( "content", nlohmann::json( nullptr ) ) : nlohmann::json( nullptr );

        if ( content.is_string() )
        {
            return content.get<std::string>();
        }

        std::string text;

        for ( const nlohmann::json& part : content.is_array() ? content : nlohmann::json::array() )
        {
            text += field( part, "text" );
        }

        return text;
    }

    std::vector<std::string> typedPieces( const nlohmann::json& message )
    {
        std::vector<std::string> pieces;

        if ( !message.is_object() || message.value( "unmarked", false ) || !message.contains( "content" ) )
        {
            return pieces;
        }

        const nlohmann::json& content = message[ "content" ];

        if ( content.is_string() )
        {
            pieces.push_back( content.get<std::string>() );
        }

        for ( const nlohmann::json& part : content.is_array() ? content : nlohmann::json::array() )
        {
            if ( field( part, "source" ) == sourceName( ContentSource::Typed ) )
            {
                pieces.push_back( field( part, "text" ) );
            }
        }

        return pieces;
    }
}
