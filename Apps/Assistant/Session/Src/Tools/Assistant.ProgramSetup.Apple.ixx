/**
 * @file Assistant.ProgramSetup.Apple.ixx
 * @brief The folders and variables Mila Assistant gives a command's build tools on macOS: Xcode's or the Command Line
 *        Tools', and Git, CMake, Ninja, Node and .NET where this Mac has them (ContainedPrograms.md 11.5).
 *
 * One of three candidate files for Assistant.ProgramSetup; this one is compiled on macOS.
 */

module;

#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>

export module Assistant.ProgramSetup;

import std;

import Mila;

namespace Mila::Assistant
{
    // Of module linkage rather than internal, since the exported class's members use them.
    namespace ProgramSetupDetail
    {
        /// What a command printed on the host, without its last line end; nothing when it failed.
        inline std::optional<std::string> output( const std::string& command )
        {
            FILE* stream = popen( ( command + " 2>/dev/null" ).c_str(), "r" );

            if ( stream == nullptr )
                return std::nullopt;

            std::string text;
            std::array<char, 1024> buffer{};

            while ( const std::size_t count = fread( buffer.data(), 1, buffer.size(), stream ) )
                text.append( buffer.data(), count );

            const int status = pclose( stream );

            if ( !WIFEXITED( status ) || WEXITSTATUS( status ) != 0 )
                return std::nullopt;

            while ( !text.empty() && text.back() == '\n' )
                text.pop_back();

            return text;
        }

        /// The folder of the developer tools in use; nothing when none is installed, where `/usr/bin/git` and the other
        /// tools there would ask the person to install them.
        inline std::optional<std::filesystem::path> developerFolder()
        {
            const std::optional<std::string> folder = output( "/usr/bin/xcode-select -p" );
            std::error_code ignored;

            if ( !folder || !std::filesystem::is_directory( *folder, ignored ) )
                return std::nullopt;

            return std::filesystem::path( *folder );
        }

        /// The application bundle a path lies in; nothing when it lies in none.
        inline std::optional<std::filesystem::path> applicationOf( const std::filesystem::path& path )
        {
            for ( std::filesystem::path folder = path; folder.has_relative_path(); folder = folder.parent_path() )
            {
                if ( folder.extension() == ".app" )
                    return folder;
            }

            return std::nullopt;
        }
    }

    /**
     * @brief The build tools a command may use, found once on this Mac, Python among them.
     *
     * Only the folders of those tools are given, never the person's whole PATH. An application opened from the Finder is
     * given a PATH without Homebrew's, so Homebrew's folders are looked in as well as the PATH's.
     */
    export class ProgramSetup
    {
    public:

        /// MXC's library, beside the session, as mila-program-host is.
        static constexpr std::string_view kMxcLibrary = "libmxc_ffi.dylib";

        [[nodiscard]] static Mila::Agents::ProgramFolders find()
        {
            using namespace ProgramSetupDetail;

            Mila::Agents::ProgramFolders programs;

            const auto add = [&programs]( const std::filesystem::path& folder )
                {
                    std::error_code ignored;

                    if ( std::filesystem::is_directory( folder, ignored )
                        && std::ranges::find( programs.folders, folder ) == programs.folders.end() )
                        programs.folders.push_back( folder );
                };

            // Python as python3, which the Mac's /usr/bin offers only through the developer tools found below, so
            // there it is skipped as git is (Todd, 2026-12-19: "Do both steps, Python and run_program scripts").
            for ( const std::string_view tool : { "git", "cmake", "ninja", "node", "dotnet", "python3" } )
            {
                for ( const std::filesystem::path& folder : searched() )
                {
                    std::error_code ignored;

                    if ( !std::filesystem::exists( folder / tool, ignored ) || ( tool == "python3" && folder == "/usr/bin" ) )
                        continue;

                    add( folder );

                    // Homebrew's tools are links into its own folders, beside `bin`; an application's tool needs the
                    // application.
                    if ( isHomebrewBin( folder ) )
                        add( folder.parent_path() );
                    else if ( const auto application = applicationOf( std::filesystem::canonical( folder / tool, ignored ) ) )
                        add( *application );

                    // Python's library lies beside the bin its python3 is really in: a python.org framework's version,
                    // or Homebrew's own.
                    if ( tool == "python3" )
                    {
                        const std::filesystem::path real = std::filesystem::canonical( folder / tool, ignored );

                        if ( !ignored )
                            add( real.parent_path().parent_path() );
                    }

                    break;
                }
            }

            // MXC gives a run the developer tools only where a link names them, which a Mac whose Xcode was never chosen
            // has not (MxcConformance.md 7.2). Xcode's tools load libraries from the whole application.
            if ( const auto developer = developerFolder() )
                add( applicationOf( *developer ).value_or( *developer ) );

            programs.environment.push_back( "DOTNET_SKIP_FIRST_TIME_EXPERIENCE=1" );
            programs.environment.push_back( "DOTNET_NOLOGO=1" );
            programs.environment.push_back( "DOTNET_CLI_TELEMETRY_OPTOUT=1" );

            return programs;
        }

        /// The build tools of `find()`, said to the model by the name a person knows them by.
        [[nodiscard]] static std::string toolsLine( const Mila::Agents::ProgramFolders& programs )
        {
            using namespace ProgramSetupDetail;

            const bool developer = developerFolder().has_value();

            const auto has = [&programs]( std::string_view tool )
                {
                    return std::ranges::any_of( programs.folders, [tool]( const std::filesystem::path& folder )
                        {
                            std::error_code ignored;

                            return std::filesystem::exists( folder / tool, ignored );
                        } );
                };

            std::vector<std::string_view> found;

            if ( developer || has( "git" ) )
                found.push_back( "Git" );

            if ( has( "cmake" ) )
                found.push_back( "CMake" );

            if ( has( "ninja" ) )
                found.push_back( "Ninja" );

            if ( developer )
            {
                found.push_back( "Apple's C++ compiler (clang++)" );
                found.push_back( "make" );
            }

            if ( has( "node" ) )
                found.push_back( "Node" );

            if ( has( "dotnet" ) )
                found.push_back( ".NET" );

            // Apple's developer tools carry a python3 of their own.
            if ( developer || has( "python3" ) )
                found.push_back( "Python (python3)" );

            if ( found.empty() )
                return "\n\nThis Mac has no build tools a command can use: to build software, the user installs Apple's Command Line Tools.";

            std::string listed;

            for ( std::size_t index = 0; index < found.size(); ++index )
            {
                listed += index == 0 ? "" : index + 1 == found.size() ? " and " : ", ";
                listed += found[ index ];
            }

            return std::format( "\n\nA command here can use {}, and no other build tools.", listed );
        }

        /**
         * @brief The setup for commands whose home is this folder of Mila's: .NET's home there too, and the system's root
         *        certificates.
         *
         * Programs that check a certificate with a file are given Apple's static one, which lacks some roots the Mac
         * trusts, and the container does not reach the trust service that has them (MxcConformance.md 7.3).
         */
        [[nodiscard]] static Mila::Agents::ProgramFolders forHome( Mila::Agents::ProgramFolders programs, const std::filesystem::path& home )
        {
            programs.environment.push_back( "DOTNET_CLI_HOME=" + ( home / "Home" ).string() );
            programs.home = home;

            static const std::string roots = ProgramSetupDetail::output( "/usr/bin/security find-certificate -a -p "
                "/System/Library/Keychains/SystemRootCertificates.keychain" ).value_or( "" );

            if ( !roots.empty() )
            {
                const std::filesystem::path file = home / "Certificates.pem";
                std::ofstream( file, std::ios::binary | std::ios::trunc ) << roots << "\n";

                for ( const std::string_view name : { "SSL_CERT_FILE", "CURL_CA_BUNDLE", "GIT_SSL_CAINFO" } )
                    programs.environment.push_back( std::format( "{}={}", name, file.string() ) );
            }

            return programs;
        }

        /// The program that runs a script with a window of its own: none, since no program with a window runs on the
        /// Mac yet (Apps/AssistantWindowPrograms.md 8).
        [[nodiscard]] static std::optional<std::filesystem::path> windowInterpreter( const std::filesystem::path&,
            std::span<const std::filesystem::path> )
        {
            return std::nullopt;
        }

        /// The name and email of the person's own Git configuration, and nothing else of it, each empty where it has
        /// none (MilaAssistant.md 3.7).
        [[nodiscard]] static std::pair<std::string, std::string> gitIdentity()
        {
            using namespace ProgramSetupDetail;

            std::error_code error;
            std::string git;

            for ( const std::filesystem::path& folder : searched() )
            {
                if ( std::filesystem::exists( folder / "git", error ) && ( folder != "/usr/bin" || developerFolder() ) )
                {
                    git = "'" + ( folder / "git" ).string() + "'";

                    break;
                }
            }

            if ( git.empty() )
                return {};

            return { output( git + " config --global user.name" ).value_or( "" ),
                output( git + " config --global user.email" ).value_or( "" ) };
        }

    private:

        static bool isHomebrewBin( const std::filesystem::path& folder )
        {
            return folder == "/opt/homebrew/bin" || folder == "/usr/local/bin";
        }

        /// The PATH's folders, then Homebrew's two, without the system's own, which every run already reads.
        static std::vector<std::filesystem::path> searched()
        {
            const char* value = getenv( "PATH" );
            std::vector<std::filesystem::path> folders;

            const auto add = [&folders]( const std::filesystem::path& folder )
                {
                    if ( folder.is_absolute() && folder != "/bin" && folder != "/sbin" && folder != "/usr/sbin"
                        && std::ranges::find( folders, folder ) == folders.end() )
                        folders.push_back( folder );
                };

            for ( const auto part : std::views::split( std::string_view( value == nullptr ? "" : value ), ':' ) )
            {
                const std::string_view folder( part.begin(), part.end() );

                if ( folder != "/usr/bin" )
                    add( std::filesystem::path( folder ).lexically_normal() );
            }

            add( "/opt/homebrew/bin" );
            add( "/usr/local/bin" );
            add( "/usr/bin" );

            return folders;
        }
    };
}
