/**
 * @file AppLines.cpp
 * @brief Reading what the person did from a journal, and saying it in the app's own words.
 */

module Assistant.AppLines;

import std;
import nlohmann.json;
import Assistant.WorkspaceTools;

namespace Mila::Assistant
{
    namespace
    {
        std::string text( const nlohmann::json& object, const char* key )
        {
            const auto value = object.find( key );

            return value != object.end() && value->is_string() ? value->get<std::string>() : std::string{};
        }

        std::span<const nlohmann::json> entriesAfter( std::span<const nlohmann::json> entries, std::string_view told )
        {
            if ( told.empty() )
            {
                return entries;
            }

            const auto last = std::ranges::find_if( entries, [told]( const nlohmann::json& entry )
                {
                    return entry.is_object() && text( entry, "id" ) == told;
                } );

            return last == entries.end() ? std::span<const nlohmann::json>{} : std::span<const nlohmann::json>( std::next( last ), entries.end() );
        }

        std::string quotedNames( const std::vector<std::string>& names )
        {
            std::string line;

            for ( const std::string& name : names | std::views::take( kMostNamesTold ) )
            {
                line += std::format( "{}\"{}\"", line.empty() ? "" : ", ", quotable( name, kQuotedNameCharacters ) );
            }

            if ( names.size() > kMostNamesTold )
            {
                line += std::format( " and {} more", names.size() - kMostNamesTold );
            }

            return line;
        }

        void addLine( std::string& lines, std::string_view line )
        {
            lines += lines.empty() ? "" : "\n";
            lines += line;
        }
    }

    std::string quotable( std::string_view words, std::size_t most )
    {
        std::string line;

        for ( const char character : words )
        {
            line += static_cast<unsigned char>( character ) < 0x20 ? ' ' : character;
        }

        const std::size_t first = line.find_first_not_of( ' ' );

        if ( first == std::string::npos )
        {
            return {};
        }

        line = line.substr( first, line.find_last_not_of( ' ' ) - first + 1 );

        if ( line.size() <= most )
        {
            return line;
        }

        // Never cut inside a character.
        while ( most > 0 && ( static_cast<unsigned char>( line[ most ] ) & 0xC0 ) == 0x80 )
        {
            --most;
        }

        return line.substr( 0, most ) + "...";
    }

    std::string projectLines( std::span<const nlohmann::json> entries, std::string_view told, bool writable )
    {
        bool notes = false;
        bool folder = false;
        bool access = false;
        bool declined = false;
        std::optional<std::string> instructions;
        std::vector<std::string> made;
        std::vector<std::string> renamed;

        for ( const nlohmann::json& entry : entriesAfter( entries, told ) )
        {
            if ( !entry.is_object() || text( entry, "who" ) != "you" )
            {
                continue;
            }

            const std::string kind = text( entry, "kind" );
            notes = notes || kind == "understanding.edited" || kind == "understanding.cleared";
            folder = folder || kind == "project.folder_changed";
            access = access || kind == "project.folder_access";
            declined = declined || kind == "instructions.declined";

            if ( kind == "project.instructions" && entry.contains( "changes" ) && entry[ "changes" ].is_object() )
            {
                instructions = text( entry[ "changes" ], "instructions" );
            }

            if ( kind == "file.made" || kind == "file.renamed" )
            {
                ( kind == "file.made" ? made : renamed ).push_back( text( entry, "file" ) );
            }
        }

        std::string lines;

        // The new text alone does not end the old: models went on following what the user had replaced or removed.
        if ( instructions.has_value() )
        {
            addLine( lines, instructions->empty()
                ? "The user removed the instructions for this project. Do not follow the earlier ones any more, even if your replies here did."
                : "The user changed the instructions for this project. Follow only the newest, not the earlier ones, even if your replies here did." );
        }

        if ( notes )
        {
            addLine( lines, std::format( "The user changed the project's notes. Read them again with {} before you rely on them.",
                WorkspaceTools::kReadProjectNotesName ) );
        }

        if ( folder || access )
        {
            addLine( lines, std::format( "{}You may now {} the files in the project's folder.",
                folder ? "The user gave the project another folder. " : "", writable ? "read and change" : "read, and not change," ) );
        }

        if ( !made.empty() )
        {
            addLine( lines, std::format( "The user made {} in the project's folder: {}.", made.size() == 1 ? "a folder" : "folders", quotedNames( made ) ) );
        }

        if ( !renamed.empty() )
        {
            addLine( lines, std::format( "The user renamed files or folders in the project's folder. Their new names: {}.", quotedNames( renamed ) ) );
        }

        if ( declined )
        {
            addLine( lines, "The user declined the instructions you suggested for the project." );
        }

        return lines;
    }

    std::string rememberedLines( std::span<const nlohmann::json> entries, std::string_view told )
    {
        std::size_t kept = 0;
        std::size_t removed = 0;

        for ( const nlohmann::json& entry : entriesAfter( entries, told ) )
        {
            if ( entry.is_object() && text( entry, "who" ) == "you" )
            {
                kept += text( entry, "kind" ) == "person.kept" ? 1 : 0;
                removed += text( entry, "kind" ) == "person.removed" ? 1 : 0;
            }
        }

        const auto things = []( std::size_t count ) { return count == 1 ? std::string( "1 thing" ) : std::format( "{} things", count ); };
        std::string lines;

        if ( kept > 0 )
        {
            addLine( lines, std::format( "The user agreed to {} you offered to remember about them.", things( kept ) ) );
        }

        if ( removed > 0 )
        {
            addLine( lines, std::format( "The user removed {} you had remembered about them.", things( removed ) ) );
        }

        return lines;
    }
}
