/**
 * @file PersonRecord.cpp
 * @brief The bodies of PersonRecord's members; the interface is Assistant.PersonRecord.ixx.
 */

module Assistant.PersonRecord;

import std;
import nlohmann.json;
import Assistant.StoreFile;

namespace Mila::Assistant
{
    namespace
    {
        /// The text on one line, trimmed: a statement, which every chat's prompt shows as a list item.
        std::string oneLine( std::string_view text )
        {
            std::string line;
            bool space = false;

            for ( const char character : text )
            {
                if ( static_cast<unsigned char>( character ) <= 0x20 )
                {
                    space = !line.empty();
                    continue;
                }

                if ( space )
                {
                    line += ' ';
                    space = false;
                }

                line += character;
            }

            return line;
        }

        std::string folded( std::string_view text )
        {
            std::string lower( text );

            for ( char& character : lower )
            {
                character = static_cast<char>( std::tolower( static_cast<unsigned char>( character ) ) );
            }

            while ( !lower.empty() && lower.back() == '.' )
            {
                lower.pop_back();
            }

            return lower;
        }
    }

    PersonRecord::PersonRecord( std::filesystem::path file )
        : file_( std::move( file ) )
    {
    }

    std::vector<nlohmann::json> PersonRecord::stored() const
    {
        std::vector<nlohmann::json> entries;
        const std::optional<nlohmann::json> record = readStoreObject( file_ );

        if ( !record || !record->contains( "entries" ) || !( *record )[ "entries" ].is_array() )
        {
            return entries;
        }

        // An entry the person could not see in full or delete is no entry, so one without its id or text is passed over.
        for ( const nlohmann::json& entry : ( *record )[ "entries" ] )
        {
            if ( entry.is_object() && entry.value( "id", std::string{} ).size() > 0 && entry.value( "text", std::string{} ).size() > 0 )
            {
                entries.push_back( entry );
            }
        }

        return entries;
    }

    void PersonRecord::save( const std::vector<nlohmann::json>& entries ) const
    {
        const nlohmann::json record = { { "v", 1 }, { "entries", entries } };

        writeStoreFile( file_, record.dump( 2 ) + "\n" );
    }

    std::vector<nlohmann::json> PersonRecord::entries() const
    {
        std::vector<nlohmann::json> entries = stored();
        std::ranges::reverse( entries );

        return entries;
    }

    nlohmann::json PersonRecord::add( std::string_view text, std::string_view kind, nlohmann::json from, std::string_view by )
    {
        const std::string line = oneLine( text );

        if ( line.empty() )
        {
            throw std::invalid_argument( "an entry needs its text" );
        }

        if ( line.size() > kMostEntryCharacters )
        {
            throw std::invalid_argument( std::format( "an entry is one statement of at most {} characters", kMostEntryCharacters ) );
        }

        if ( kind != "said" && kind != "inferred" )
        {
            throw std::invalid_argument( "an entry is said or inferred" );
        }

        std::vector<nlohmann::json> entries = stored();

        for ( const nlohmann::json& entry : entries )
        {
            if ( folded( entry.value( "text", std::string{} ) ) == folded( line ) )
            {
                return entry;
            }
        }

        const auto now = std::chrono::floor<std::chrono::seconds>( std::chrono::system_clock::now() );
        nlohmann::json entry = { { "id", newStoreIdentifier( "person" ) }, { "text", line }, { "kind", kind },
            { "from", std::move( from ) }, { "by", by }, { "time", std::format( "{:%FT%TZ}", now ) } };

        entries.push_back( entry );
        save( entries );

        return entry;
    }

    bool PersonRecord::remove( std::string_view id )
    {
        std::vector<nlohmann::json> entries = stored();
        const auto erased = std::erase_if( entries, [id]( const nlohmann::json& entry )
            {
                return entry.value( "id", std::string{} ) == id;
            } );

        if ( erased == 0 )
        {
            return false;
        }

        save( entries );

        return true;
    }

    std::string PersonRecord::promptView() const
    {
        const std::vector<nlohmann::json> newest_first = entries();

        if ( newest_first.empty() )
        {
            return {};
        }

        std::string view = "What you know of the user from earlier chats, each marked as something they said or something "
            "you concluded:";
        std::size_t used = 0;

        for ( const nlohmann::json& entry : newest_first )
        {
            std::string text = entry.value( "text", std::string{} );

            if ( !text.empty() && text.back() != '.' && text.back() != '!' && text.back() != '?' )
            {
                text += '.';
            }

            const std::string line = std::format( "\n- ({}) {}", entry.value( "kind", std::string{} ) == "inferred"
                ? "you concluded" : "they said", text );

            if ( used + line.size() > kViewCharacters )
            {
                break;
            }

            view += line;
            used += line.size();
        }

        return view;
    }
}
