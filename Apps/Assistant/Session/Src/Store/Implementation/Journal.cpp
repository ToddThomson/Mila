/**
 * @file Journal.cpp
 * @brief The bodies of Journal's members; the interface is Assistant.Journal.ixx.
 */

module Assistant.Journal;

import std;
import nlohmann.json;
import Assistant.StoreFile;

namespace Mila::Assistant
{
    namespace
    {
        bool isStanding( const nlohmann::json& value )
        {
            return value.is_string() && ( value == "fact" || value == "belief" || value == "said" );
        }

        /// FNV-1a over the text: the same line gives the same id on every run and every platform.
        std::uint64_t textHash( std::string_view text )
        {
            std::uint64_t hash = 0xcbf29ce484222325ull;

            for ( const char character : text )
            {
                hash ^= static_cast<unsigned char>( character );
                hash *= 0x100000001b3ull;
            }

            return hash;
        }

        /// `entry-<its time to the second>-<six hex of its text>`, for a line written before entries had ids.
        std::string identifierFromText( const nlohmann::json& entry )
        {
            std::string digits;

            for ( const char character : entry.value( "time", std::string{} ).substr( 0, 19 ) )
            {
                if ( character >= '0' && character <= '9' )
                {
                    digits += character;
                }
            }

            if ( digits.size() != 14 )
            {
                digits = std::string( 14, '0' );
            }

            return std::format( "entry-{}-{:06x}", digits, textHash( entry.dump() ) & 0xFFFFFF );
        }

        bool names( const nlohmann::json& holder, const char* field, std::string_view id )
        {
            return holder.is_object() && holder.contains( field ) && holder[ field ].is_string() && holder[ field ].get<std::string>() == id;
        }
    }

    Journal::Journal( std::filesystem::path path )
        : path_( std::move( path ) )
    {
    }

    void Journal::append( const nlohmann::json& entry ) const
    {
        if ( const std::optional<std::string> problem = envelopeProblem( entry ) )
        {
            throw std::invalid_argument( std::format( "a journal entry {}", *problem ) );
        }

        appendStoreLine( path_, entry );
    }

    std::vector<nlohmann::json> Journal::read() const
    {
        return readStoreLines( path_ );
    }

    bool Journal::upgrade() const
    {
        std::vector<nlohmann::json> entries = read();
        bool changed = false;

        for ( nlohmann::json& entry : entries )
        {
            if ( !envelopeProblem( entry ).has_value() )
            {
                continue;
            }

            // The id is made from the line as it was, before the envelope's own fields are added.
            const std::string id = entry.contains( "id" ) && entry[ "id" ].is_string() ? entry[ "id" ].get<std::string>() : identifierFromText( entry );

            completeAsAppFact( entry );
            entry[ "id" ] = id;
            changed = true;
        }

        if ( changed )
        {
            writeStoreLines( path_, entries );
        }

        return changed;
    }

    void Journal::forget( std::string_view id ) const
    {
        std::vector<nlohmann::json> entries = read();
        bool changed = false;

        for ( nlohmann::json& entry : entries )
        {
            // A move names the chat it moved, so the chat's title goes with its id; the projects it moved between stay.
            if ( names( entry, "conversation", id ) )
            {
                entry.erase( "conversation" );
                entry.erase( "name" );
                changed = true;
            }

            if ( names( entry, "project", id ) )
            {
                entry.erase( "project" );
                entry.erase( "record" );
                entry.erase( "changes" );

                if ( !entry.contains( "conversation" ) )
                {
                    entry.erase( "name" );
                    entry.erase( "path" );
                }

                changed = true;
            }

            if ( names( entry, "from", id ) )
            {
                entry.erase( "from" );
                changed = true;
            }

            // A project that was placed within the deleted one, or moved out of it, no longer names it, by id or name.
            for ( nlohmann::json* holder : { &entry, entry.contains( "changes" ) ? &entry[ "changes" ] : nullptr,
                entry.contains( "record" ) ? &entry[ "record" ] : nullptr } )
            {
                for ( const char* field : { "within", "from_within" } )
                {
                    if ( holder != nullptr && names( *holder, field, id ) )
                    {
                        ( *holder )[ field ] = nullptr;
                        holder->erase( std::string( field ) + "_name" );
                        changed = true;
                    }
                }
            }
        }

        if ( changed )
        {
            writeStoreLines( path_, entries );
        }
    }

    std::optional<std::string> envelopeProblem( const nlohmann::json& entry )
    {
        if ( !entry.is_object() )
        {
            return "is not an object";
        }

        for ( const char* field : { "id", "time", "by", "kind" } )
        {
            if ( !entry.contains( field ) || !entry[ field ].is_string() || entry[ field ].get<std::string>().empty() )
            {
                return std::format( "has no {}", field );
            }
        }

        if ( !entry.contains( "standing" ) || !isStanding( entry[ "standing" ] ) )
        {
            return "says neither fact, belief nor said";
        }

        if ( !entry.contains( "exposed" ) || !entry[ "exposed" ].is_boolean() )
        {
            return "does not say whether it is exposed";
        }

        if ( !entry.contains( "rests_on" ) || !entry[ "rests_on" ].is_array() )
        {
            return "does not say what it rests on";
        }

        return std::nullopt;
    }

    void completeAsAppFact( nlohmann::json& entry )
    {
        if ( !entry.contains( "id" ) || !entry[ "id" ].is_string() )
        {
            entry[ "id" ] = newStoreIdentifier( "entry" );
        }

        if ( !entry.contains( "by" ) || !entry[ "by" ].is_string() )
        {
            entry[ "by" ] = "app";
        }

        if ( !entry.contains( "standing" ) || !isStanding( entry[ "standing" ] ) )
        {
            entry[ "standing" ] = "fact";
        }

        if ( !entry.contains( "exposed" ) || !entry[ "exposed" ].is_boolean() )
        {
            entry[ "exposed" ] = false;
        }

        if ( !entry.contains( "rests_on" ) || !entry[ "rests_on" ].is_array() )
        {
            entry[ "rests_on" ] = nlohmann::json::array();
        }
    }
}
