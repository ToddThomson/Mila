/**
 * @file Assistant.ProjectsFolder.ixx
 * @brief Where Mila proposes a new project's folder: one named for it in `Mila` under the person's documents folder
 *        (AssistantProjects.md 2.1).
 */

module;

#ifdef _WIN32
#include <windows.h>
#include <shlobj.h>
#endif

export module Assistant.ProjectsFolder;

import std;

namespace Mila::Assistant
{
    namespace ProjectsFolderDetail
    {
        std::optional<std::filesystem::path> home()
        {
            const char* value = std::getenv( "HOME" );

            if ( value == nullptr || *value == '\0' )
            {
                return std::nullopt;
            }

            return std::filesystem::path( value );
        }

#if !defined( _WIN32 ) && !defined( __APPLE__ )
        /// The documents folder xdg-user-dirs keeps in `user-dirs.dirs`, as `XDG_DOCUMENTS_DIR="$HOME/..."`.
        std::optional<std::filesystem::path> xdgDocuments( const std::filesystem::path& home )
        {
            const char* config = std::getenv( "XDG_CONFIG_HOME" );
            const std::filesystem::path folder = config != nullptr && *config != '\0' ? std::filesystem::path( config ) : home / ".config";
            std::ifstream stream( folder / "user-dirs.dirs" );
            std::string line;

            while ( std::getline( stream, line ) )
            {
                constexpr std::string_view kKey = "XDG_DOCUMENTS_DIR=\"";

                if ( !line.starts_with( kKey ) || !line.ends_with( '"' ) )
                {
                    continue;
                }

                std::string value = line.substr( kKey.size(), line.size() - kKey.size() - 1 );

                if ( value.starts_with( "$HOME" ) )
                {
                    return home / std::filesystem::path( value.substr( 5 ) ).relative_path();
                }

                if ( value.starts_with( '/' ) )
                {
                    return std::filesystem::path( value );
                }
            }

            return std::nullopt;
        }
#endif

        /// A name kept to what every platform's file system takes: no separators, reserved characters or control
        /// characters, nor a trailing dot or space, which Windows drops.
        std::string folderName( std::string_view name )
        {
            std::string kept;

            for ( const char character : name )
            {
                const auto code = static_cast<unsigned char>( character );

                if ( code < 0x20 || std::string_view( "<>:\"/\\|?*" ).find( character ) != std::string_view::npos )
                {
                    kept += ' ';
                }
                else
                {
                    kept += character;
                }
            }

            while ( !kept.empty() && ( kept.back() == ' ' || kept.back() == '.' ) )
            {
                kept.pop_back();
            }

            while ( !kept.empty() && kept.front() == ' ' )
            {
                kept.erase( kept.begin() );
            }

            static constexpr std::array<std::string_view, 22> kReserved{ "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3",
                "COM4", "COM5", "COM6", "COM7", "COM8", "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8",
                "LPT9" };

            std::string upper = kept;
            std::ranges::transform( upper, upper.begin(), []( char character ) { return static_cast<char>( std::toupper( static_cast<unsigned char>( character ) ) ); } );

            if ( kept.empty() || std::ranges::find( kReserved, std::string_view( upper ) ) != kReserved.end() )
            {
                kept = kept.empty() ? std::string( "Project" ) : kept + " project";
            }

            return kept;
        }
    }

    /**
     * @brief The folder new projects are proposed in: `Documents\Mila` on Windows, `~/Documents/Mila` on macOS, the
     *        XDG documents folder's `Mila` on Linux, else `~/Documents/Mila`.
     *
     * @throws std::runtime_error when the platform names no documents folder.
     */
    export std::filesystem::path proposedProjectsFolder()
    {
        using namespace ProjectsFolderDetail;

#ifdef _WIN32
        PWSTR known = nullptr;
        std::filesystem::path documents;

        if ( SUCCEEDED( SHGetKnownFolderPath( FOLDERID_Documents, 0, nullptr, &known ) ) )
        {
            documents = std::filesystem::path( known );
        }

        CoTaskMemFree( known );

        if ( documents.empty() )
        {
            throw std::runtime_error( "Windows did not say where this person's documents folder is" );
        }

        return documents / "Mila";
#else
        const std::optional<std::filesystem::path> person = home();

        if ( !person )
        {
            throw std::runtime_error( "this person's home folder is not known, so neither is their documents folder" );
        }

#if !defined( __APPLE__ )
        if ( const std::optional<std::filesystem::path> documents = xdgDocuments( *person ) )
        {
            return *documents / "Mila";
        }
#endif

        return *person / "Documents" / "Mila";
#endif
    }

    namespace ProjectsFolderDetail
    {
        constexpr int kMostTried = 1000;

        std::filesystem::path candidate( const std::filesystem::path& parent, const std::string& base, int number )
        {
            const std::string named = number == 1 ? base : std::format( "{} {}", base, number );

            return parent / std::filesystem::path( std::u8string( named.begin(), named.end() ) );
        }
    }

    /**
     * @brief Makes a new, empty folder for a project in `parent`, named for it: `<name>`, else `<name> 2`, `<name> 3`
     *        and on, so a folder already there is never taken over.
     *
     * @throws std::filesystem::filesystem_error when the folder cannot be made.
     */
    export std::filesystem::path makeProjectFolder( const std::filesystem::path& parent, std::string_view name )
    {
        using namespace ProjectsFolderDetail;

        const std::string base = folderName( name );
        std::filesystem::create_directories( parent );

        for ( int number = 1; number <= kMostTried; ++number )
        {
            const std::filesystem::path made = candidate( parent, base, number );

            // create_directory reports whether it made the folder, so two at once never share one.
            if ( std::filesystem::create_directory( made ) )
            {
                return made;
            }
        }

        throw std::runtime_error( std::format( "{} folders named for the project are already in its place", kMostTried ) );
    }

    /**
     * @brief The folder makeProjectFolder would make for `name` in `parent` as things stand, for the person to see before
     *        it is made; nothing is made. A folder made meanwhile may move the one made to the next number.
     */
    export std::filesystem::path projectFolderFor( const std::filesystem::path& parent, std::string_view name )
    {
        using namespace ProjectsFolderDetail;

        const std::string base = folderName( name );

        for ( int number = 1; number <= kMostTried; ++number )
        {
            const std::filesystem::path next = candidate( parent, base, number );
            std::error_code unreadable;

            if ( !std::filesystem::exists( next, unreadable ) )
            {
                return next;
            }
        }

        return candidate( parent, base, kMostTried + 1 );
    }

    /**
     * @brief The name a project takes from the folder makeProjectFolder made for it: `name` with the folder's number,
     *        `<name> 2` for `<name> 2`, so the project and its folder are never told apart by a number only one of them
     *        shows (Todd, 2026-12-01); `name` itself when the folder needed none.
     */
    export std::string projectNameFor( std::string_view name, const std::filesystem::path& folder )
    {
        const std::string base = ProjectsFolderDetail::folderName( name ) + " ";
        const std::u8string filename = folder.filename().u8string();
        const std::string made( filename.begin(), filename.end() );

        if ( made.size() > base.size() && made.starts_with( base ) )
        {
            const std::string_view number = std::string_view( made ).substr( base.size() );

            if ( std::ranges::all_of( number, []( char character ) { return character >= '0' && character <= '9'; } ) )
            {
                return std::format( "{} {}", name, number );
            }
        }

        return std::string( name );
    }
}
