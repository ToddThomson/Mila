/**
 * @file ProjectTree.cpp
 * @brief Listing a root's folders for the Project Explorer, and holding every path it names inside the root.
 */

module Assistant.ProjectTree;

import std;
import nlohmann.json;
import Assistant.IgnoreRules;
import Assistant.Creations;

namespace Mila::Assistant
{
    namespace
    {
        std::string utf8Of( const std::filesystem::path& path )
        {
            const std::u8string text = path.u8string();

            return std::string( text.begin(), text.end() );
        }

        std::filesystem::path fromUtf8( std::string_view text )
        {
            return std::filesystem::path( std::u8string( text.begin(), text.end() ) );
        }

        /// Whether @p inner is @p outer or inside it, part by part.
        bool within( const std::filesystem::path& outer, const std::filesystem::path& inner )
        {
            auto left = outer.begin();
            auto right = inner.begin();

            for ( ; left != outer.end(); ++left, ++right )
            {
                // A trailing separator reads as an empty last part.
                if ( left->empty() )
                {
                    continue;
                }

                if ( right == inner.end() || *left != *right )
                {
                    return false;
                }
            }

            return true;
        }

        /// A name that is not UTF-8, each byte that breaks it written \xNN, so it can be shown and is never sent wrong.
        std::string escapedName( std::string_view name )
        {
            std::string shown;

            for ( const char c : name )
            {
                const unsigned char byte = static_cast<unsigned char>( c );

                if ( byte < 0x80u )
                {
                    shown.push_back( c );
                }
                else
                {
                    shown += std::format( "\\x{:02X}", static_cast<unsigned int>( byte ) );
                }
            }

            return shown;
        }

        std::string lowered( std::string_view text )
        {
            std::string low( text );
            std::ranges::transform( low, low.begin(), []( unsigned char c ) { return static_cast<char>( std::tolower( c ) ); } );

            return low;
        }

        struct Entry
        {
            std::string name;
            std::string kind;
            bool ignored{ false };
            bool exact{ true };
        };
    }

    std::optional<std::filesystem::path> pathInRoot( const std::filesystem::path& root, std::string_view relative )
    {
        if ( relative.find( '\\' ) != std::string_view::npos || relative.find( ':' ) != std::string_view::npos
            || relative.starts_with( '/' ) || relative.find( '\0' ) != std::string_view::npos )
        {
            return std::nullopt;
        }

        std::filesystem::path path = root;

        for ( std::size_t start = 0; !relative.empty() && start <= relative.size(); )
        {
            std::size_t end = relative.find( '/', start );

            if ( end == std::string_view::npos )
            {
                end = relative.size();
            }

            const std::string_view part = relative.substr( start, end - start );

            if ( part.empty() || part == "." || part == ".." || IgnoreRules::alwaysHidden( part ) )
            {
                return std::nullopt;
            }

            path /= fromUtf8( part );
            start = end + 1;
        }

        std::error_code error;
        const std::filesystem::path real_root = std::filesystem::canonical( root, error );

        if ( error )
        {
            return std::nullopt;
        }

        // Links resolved, it must still be inside: a link in the root to elsewhere does not take the explorer there.
        const std::filesystem::path real = std::filesystem::weakly_canonical( path, error );

        if ( error || !within( real_root, real ) )
        {
            return std::nullopt;
        }

        return path;
    }

    nlohmann::json listFolder( const std::filesystem::path& root, std::string_view folder, bool with_ignored, std::size_t start )
    {
        nlohmann::json listed = { { "path", std::string( folder ) }, { "entries", nlohmann::json::array() }, { "start", start },
            { "total", 0 }, { "ignored", with_ignored }, { "problem", nullptr } };

        const std::optional<std::filesystem::path> directory = pathInRoot( root, folder );
        std::error_code error;

        if ( !directory.has_value() || !std::filesystem::is_directory( *directory, error ) )
        {
            listed[ "problem" ] = folder.empty() ? "This folder is not where it was. It may have been moved or renamed."
                : "This folder is no longer there.";

            return listed;
        }

        const IgnoreRules rules = IgnoreRules::forFolder( root, folder );
        const bool folder_ignored = !folder.empty() && rules.ignoresWithin( folder, true );
        std::vector<Entry> entries;
        std::filesystem::directory_iterator walk( *directory, std::filesystem::directory_options::skip_permission_denied, error );

        if ( error )
        {
            listed[ "problem" ] = "Mila cannot read this folder.";

            return listed;
        }

        for ( ; walk != std::filesystem::directory_iterator(); walk.increment( error ) )
        {
            if ( error )
            {
                break;
            }

            const std::string name = utf8Of( walk->path().filename() );

            if ( IgnoreRules::alwaysHidden( name ) )
            {
                continue;
            }

            std::error_code kind_error;
            const bool link = walk->is_symlink( kind_error );
            const bool is_folder = !link && walk->is_directory( kind_error );
            const std::string path = folder.empty() ? name : std::string( folder ) + "/" + name;
            const bool ignored = folder_ignored || rules.ignores( path, is_folder );

            if ( ignored && !with_ignored )
            {
                continue;
            }

            const bool exact = isUtf8( name );

            entries.push_back( { exact ? name : escapedName( name ), link ? "link" : is_folder ? "folder" : "file", ignored, exact } );
        }

        std::ranges::sort( entries, []( const Entry& left, const Entry& right )
            {
                const bool left_folder = left.kind == "folder";
                const bool right_folder = right.kind == "folder";

                if ( left_folder != right_folder )
                {
                    return left_folder;
                }

                const std::string left_low = lowered( left.name );
                const std::string right_low = lowered( right.name );

                return left_low != right_low ? left_low < right_low : left.name < right.name;
            } );

        listed[ "total" ] = entries.size();

        for ( std::size_t index = start; index < entries.size() && index < start + kTreePage; ++index )
        {
            const Entry& entry = entries[ index ];

            listed[ "entries" ].push_back( { { "name", entry.name }, { "kind", entry.kind }, { "ignored", entry.ignored },
                { "exact", entry.exact } } );
        }

        return listed;
    }

    std::optional<std::string> namingProblem( std::string_view name )
    {
        if ( name.empty() )
        {
            return "Give it a name.";
        }

        if ( name.find_first_of( "/\\" ) != std::string_view::npos )
        {
            return "A name cannot hold / or \\.";
        }

        if ( name == "." || name == ".." )
        {
            return "That name is taken by the folder itself.";
        }

        if ( IgnoreRules::alwaysHidden( name ) )
        {
            return "That name is kept for Mila and git.";
        }

        // Windows refuses these in a name, and a name it refuses would make the project unusable there.
        if ( name.find_first_of( "<>:\"|?*" ) != std::string_view::npos
            || std::ranges::any_of( name, []( unsigned char c ) { return c < 0x20u; } ) )
        {
            return "A name cannot hold < > : \" | ? * or a control character.";
        }

        if ( name.back() == '.' || name.back() == ' ' )
        {
            return "A name cannot end with a dot or a space.";
        }

        if ( !isUtf8( name ) )
        {
            return "That name cannot be read as text.";
        }

        return std::nullopt;
    }
}
