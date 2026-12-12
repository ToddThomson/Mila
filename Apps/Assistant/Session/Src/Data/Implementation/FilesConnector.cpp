/**
 * @file FilesConnector.cpp
 * @brief The project's own files, walked as the Project Explorer shows them, and read whole.
 */

module Assistant.FilesConnector;

import std;
import nlohmann.json;
import Assistant.Connector;
import Assistant.IgnoreRules;
import Assistant.ProjectTree;

namespace Mila::Assistant
{
    namespace
    {
        std::string utf8Of( const std::filesystem::path& path )
        {
            const std::u8string text = path.generic_u8string();

            return std::string( text.begin(), text.end() );
        }

        std::string lowercase( std::string text )
        {
            std::ranges::transform( text, text.begin(), []( unsigned char character ) { return static_cast<char>( std::tolower( character ) ); } );

            return text;
        }

        /// Mila's own folders at a project's root, which hold what Mila makes and never an original.
        bool isMilasFolder( std::string_view relative )
        {
            return relative == "Data" || relative == "App" || relative == "Sessions";
        }
    }

    FilesConnector::FilesConnector( std::filesystem::path root )
        : root_( std::move( root ) )
    {
    }

    std::string FilesConnector::name() const
    {
        return "files";
    }

    std::vector<Connector::Original> FilesConnector::originals( const std::set<std::string, std::less<>>& extensions ) const
    {
        std::vector<Original> found;
        std::error_code error;
        std::filesystem::recursive_directory_iterator entries( root_, std::filesystem::directory_options::skip_permission_denied, error );

        if ( error )
        {
            return found;
        }

        // The ignore rules of each folder, read once a walk.
        std::map<std::string, IgnoreRules, std::less<>> rules;
        const auto rulesFor = [ & ]( const std::string& folder ) -> const IgnoreRules&
            {
                const auto known = rules.find( folder );

                if ( known != rules.end() )
                {
                    return known->second;
                }

                return rules.emplace( folder, IgnoreRules::forFolder( root_, folder ) ).first->second;
            };

        std::size_t visited = 0;

        for ( const std::filesystem::recursive_directory_iterator end; entries != end; entries.increment( error ) )
        {
            if ( error || ++visited > kMostEntriesWalked )
            {
                break;
            }

            const std::string relative = utf8Of( entries->path().lexically_relative( root_ ) );
            const std::string name = utf8Of( entries->path().filename() );
            const bool is_link = entries->is_symlink( error );
            const bool is_folder = !is_link && entries->is_directory( error );
            const std::size_t slash = relative.rfind( '/' );
            const std::string folder = slash == std::string::npos ? std::string() : relative.substr( 0, slash );

            if ( is_link || IgnoreRules::alwaysHidden( name ) || ( entries.depth() == 0 && isMilasFolder( relative ) )
                || rulesFor( folder ).ignoresWithin( relative, is_folder ) )
            {
                if ( is_folder )
                {
                    entries.disable_recursion_pending();
                }

                continue;
            }

            if ( is_folder || !entries->is_regular_file( error ) )
            {
                continue;
            }

            const std::string extension = lowercase( utf8Of( entries->path().extension() ) );

            if ( extension.size() < 2 || !extensions.contains( std::string_view( extension ).substr( 1 ) ) )
            {
                continue;
            }

            const std::uintmax_t bytes = entries->file_size( error );
            const std::filesystem::file_time_type changed = entries->last_write_time( error );

            if ( error || bytes > kLargestOriginal )
            {
                error.clear();
                continue;
            }

            found.push_back( { relative, bytes,
                std::chrono::duration_cast<std::chrono::milliseconds>( changed.time_since_epoch() ).count() } );
        }

        std::ranges::sort( found, {}, &Original::path );

        return found;
    }

    std::optional<std::string> FilesConnector::bytesOf( std::string_view path ) const
    {
        const std::optional<std::filesystem::path> file = pathInRoot( root_, path );
        std::error_code error;

        if ( !file.has_value() || !std::filesystem::is_regular_file( *file, error ) || std::filesystem::file_size( *file, error ) > kLargestOriginal )
        {
            return std::nullopt;
        }

        std::ifstream stream( *file, std::ios::binary );

        if ( !stream )
        {
            return std::nullopt;
        }

        return std::string( std::istreambuf_iterator<char>( stream ), std::istreambuf_iterator<char>() );
    }

    nlohmann::ordered_json FilesConnector::labelsFor( std::string_view kind ) const
    {
        return { { "connector", name() }, { "from_outside", kind == "mail" }, { "may_direct", false } };
    }
}
