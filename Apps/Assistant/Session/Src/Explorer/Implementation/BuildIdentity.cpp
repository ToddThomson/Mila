/**
 * @file BuildIdentity.cpp
 * @brief A program's build identified by the SHA-256 of its files.
 */

module Assistant.BuildIdentity;

import std;
import Mila;

namespace Mila::Assistant
{
    namespace
    {
        std::string utf8Of( const std::filesystem::path& path )
        {
            const std::u8string text = path.generic_u8string();

            return std::string( text.begin(), text.end() );
        }

        bool isLibrary( const std::filesystem::path& file )
        {
#if defined( _WIN32 )
            const std::string_view kind = ".dll";
#elif defined( __APPLE__ )
            const std::string_view kind = ".dylib";
#else
            const std::string_view kind = ".so";
#endif
            const std::string extension = file.extension().string();

            return std::ranges::equal( extension, kind, []( unsigned char left, unsigned char right ) { return std::tolower( left ) == right; } );
        }
    }

    std::optional<BuildIdentity> identifyBuild( const std::filesystem::path& program )
    {
        std::error_code error;
        std::vector<std::pair<std::string, std::filesystem::path>> files;
        BuildIdentity build;

        if ( std::filesystem::is_directory( program, error ) )
        {
            // An application bundle: everything in it is the program.
            for ( const auto& entry : std::filesystem::recursive_directory_iterator( program, error ) )
            {
                if ( entry.is_regular_file( error ) )
                {
                    files.emplace_back( utf8Of( std::filesystem::relative( entry.path(), program, error ) ), entry.path() );
                }
            }
        } else {
            files.emplace_back( utf8Of( program.filename() ), program );

            for ( const auto& entry : std::filesystem::directory_iterator( program.parent_path(), error ) )
            {
                if ( entry.is_regular_file( error ) && isLibrary( entry.path() ) )
                {
                    files.emplace_back( utf8Of( entry.path().filename() ), entry.path() );
                    build.libraries.push_back( utf8Of( entry.path().filename() ) );
                }
            }
        }

        if ( error || files.empty() )
        {
            return std::nullopt;
        }

        std::ranges::sort( files );
        std::ranges::sort( build.libraries );
        std::string lines;

        try
        {
            for ( const auto& [name, file] : files )
            {
                lines += name + " " + Mila::Distribution::sha256OfFile( file ) + "\n";
            }
        } catch ( const std::exception& ) {
            return std::nullopt;
        }

        build.identity = Mila::Distribution::sha256Hex( lines.data(), lines.size() );

        return build;
    }
}
