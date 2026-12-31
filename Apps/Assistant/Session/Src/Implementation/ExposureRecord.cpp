/**
 * @file ExposureRecord.cpp
 * @brief Assistant.ExposureRecord's bodies.
 */

module Assistant.ExposureRecord;

import std;
import nlohmann.json;

import Assistant.StoredContent;
import Assistant.StoredTime;

import Mila;

namespace Mila::Assistant
{
    using Mila::Dnn::Conversation::ContentSource;

    nlohmann::json exposureToJson( std::span<const Mila::Agents::ExposureSource> exposure )
    {
        nlohmann::json sources = nlohmann::json::array();

        for ( const Mila::Agents::ExposureSource& source : exposure )
        {
            nlohmann::json stored = {
                { "tool", source.tool },
                { "arguments", source.arguments },
                { "time", source.when
                    ? nlohmann::json( std::format( "{:%FT%TZ}", std::chrono::floor<std::chrono::milliseconds>( *source.when ) ) )
                    : nlohmann::json( nullptr ) } };

            if ( source.brought.has_value() )
            {
                stored[ "brought" ] = sourceName( *source.brought );
                stored[ "picture" ] = source.picture;
                stored[ "name" ] = source.name;
            }

            sources.push_back( std::move( stored ) );
        }

        return sources;
    }

    std::vector<Mila::Agents::ExposureSource> exposureFromJson( const nlohmann::json& stored )
    {
        std::vector<Mila::Agents::ExposureSource> exposure;

        if ( stored.is_null() )
        {
            return exposure;
        }

        if ( !stored.is_array() )
        {
            exposure.push_back( { "unknown", {}, std::nullopt } );

            return exposure;
        }

        for ( const nlohmann::json& entry : stored )
        {
            Mila::Agents::ExposureSource source{ "unknown", {}, std::nullopt };

            if ( entry.is_object() )
            {
                if ( entry.contains( "tool" ) && entry[ "tool" ].is_string() )
                {
                    source.tool = entry[ "tool" ].get<std::string>();
                }

                if ( entry.contains( "arguments" ) && entry[ "arguments" ].is_string() )
                {
                    source.arguments = entry[ "arguments" ].get<std::string>();
                }

                if ( entry.contains( "brought" ) && entry[ "brought" ].is_string() )
                {
                    source.brought = sourceNamed( entry[ "brought" ].get<std::string>() );
                    source.picture = entry.contains( "picture" ) && entry[ "picture" ] == true;
                    source.name = entry.contains( "name" ) && entry[ "name" ].is_string() ? entry[ "name" ].get<std::string>() : std::string{};
                }

                if ( entry.contains( "time" ) && entry[ "time" ].is_string() )
                {
                    if ( const auto when = parseStoredTime( entry[ "time" ].get<std::string>() ) )
                    {
                        source.when = *when;
                    }
                }
            }

            exposure.push_back( std::move( source ) );
        }

        return exposure;
    }

    std::string broughtWords( const Mila::Agents::ExposureSource& source )
    {
        const ContentSource how = source.brought.value_or( ContentSource::Pasted );
        const std::string_view did = how == ContentSource::Attached ? "attached" : how == ContentSource::Dropped ? "dropped" : "pasted";

        if ( !source.name.empty() )
        {
            return std::format( "{}, which you {}", source.name, did );
        }

        return std::format( "{} you {}", source.picture ? "a picture" : "text", did );
    }
}
