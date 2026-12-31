/**
 * @file PersonRecord.cpp
 * @brief The bodies of PersonRecord's members; the interface is Assistant.PersonRecord.ixx.
 */

module Assistant.PersonRecord;

import std;
import nlohmann.json;
import Assistant.StoreFile;
import Assistant.WorkspaceTools;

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

        constexpr std::string_view kKept = "kept";
        constexpr std::string_view kWaiting = "waiting";

        bool waits( const nlohmann::json& entry )
        {
            return entry.value( "state", std::string( kKept ) ) != kKept;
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

    nlohmann::json PersonRecord::add( std::string_view text, std::string_view kind, nlohmann::json from, std::string_view by,
        const std::vector<std::string>& had_read, std::string_view name )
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

        for ( nlohmann::json& entry : entries )
        {
            if ( folded( entry.value( "text", std::string{} ) ) != folded( line ) )
            {
                continue;
            }

            if ( waits( entry ) && had_read.empty() )
            {
                entry[ "state" ] = kKept;
                entry[ "from" ] = std::move( from );
                entry.erase( "had_read" );
                save( entries );
            }

            return entry;
        }

        const auto now = std::chrono::floor<std::chrono::seconds>( std::chrono::system_clock::now() );
        nlohmann::json entry = { { "id", newStoreIdentifier( "person" ) }, { "text", line }, { "kind", kind },
            { "from", std::move( from ) }, { "by", by }, { "time", std::format( "{:%FT%TZ}", now ) },
            { "state", had_read.empty() ? kKept : kWaiting } };

        if ( !had_read.empty() )
        {
            entry[ "had_read" ] = had_read;
        }

        if ( !name.empty() )
        {
            entry[ "name" ] = name;
        }

        entries.push_back( entry );
        save( entries );

        return entry;
    }

    std::optional<nlohmann::json> PersonRecord::keep( std::string_view id )
    {
        std::vector<nlohmann::json> entries = stored();
        const auto found = std::ranges::find_if( entries, [id]( const nlohmann::json& entry )
            {
                return entry.value( "id", std::string{} ) == id && waits( entry );
            } );

        if ( found == entries.end() )
        {
            return std::nullopt;
        }

        ( *found )[ "state" ] = kKept;
        found->erase( "had_read" );
        std::optional<nlohmann::json> kept( std::in_place, *found );

        if ( kept->contains( "name" ) )
        {
            entries.erase( found );
        }

        save( entries );

        return kept;
    }

    std::size_t PersonRecord::sortEarlier( const std::function<bool( const nlohmann::json& )>& is_trusted )
    {
        std::vector<nlohmann::json> entries = stored();
        std::size_t waiting = 0;
        bool changed = false;

        for ( nlohmann::json& entry : entries )
        {
            if ( entry.contains( "state" ) )
            {
                continue;
            }

            const bool trusted = is_trusted( entry );
            entry[ "state" ] = trusted ? kKept : kWaiting;
            waiting += trusted ? 0 : 1;
            changed = true;
        }

        if ( changed )
        {
            save( entries );
        }

        return waiting;
    }

    bool isFromThePersonAlone( const nlohmann::json& entry, const std::optional<nlohmann::json>& chat )
    {
        if ( entry.value( "by", std::string{} ) == "person" )
        {
            return true;
        }

        if ( !chat || !chat->is_object() || !chat->value( "sources_kept", false ) )
        {
            return false;
        }

        const auto exposure = chat->find( "exposure" );

        return exposure != chat->end() && exposure->is_array() && exposure->empty();
    }

    bool rememberedWasRemoved( const nlohmann::json& call, const std::vector<nlohmann::json>& entries )
    {
        const auto text = []( const nlohmann::json& object, const char* key )
            {
                const auto value = object.is_object() ? object.find( key ) : object.end();

                return object.is_object() && value != object.end() && value->is_string() ? value->get<std::string>() : std::string{};
            };

        const std::string result = text( call, "result" );

        // One stopped before its result kept nothing.
        if ( text( call, "name" ) != WorkspaceTools::kRememberAboutUserName || result.empty() || result.starts_with( kNothingKept )
            || call.value( "is_error", false ) )
        {
            return false;
        }

        const std::string kept = folded( oneLine( text( nlohmann::json::parse( text( call, "arguments" ), nullptr, false ), "text" ) ) );
        const std::string when = text( call, "time" ).substr( 0, 19 );

        // To the second, since an entry's time has no fraction. A call is stored once it has run, so never before its entry.
        return std::ranges::none_of( entries, [&]( const nlohmann::json& entry )
            {
                return folded( text( entry, "text" ) ) == kept && ( when.empty() || text( entry, "time" ).substr( 0, 19 ) <= when );
            } );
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
        std::vector<nlohmann::json> newest_first = entries();
        std::erase_if( newest_first, waits );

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
