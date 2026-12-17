/**
 * @file ProjectPrograms.cpp
 * @brief Finding the programs a project's build made.
 */

module Assistant.ProjectPrograms;

import std;
import nlohmann.json;
import Assistant.ProgramKind;

namespace Mila::Assistant
{
    namespace
    {
        constexpr std::size_t kMostDepth = 8;
        constexpr std::size_t kMostEntries = 20000;
        constexpr std::size_t kMostPrograms = 50;

        std::string lowered( std::string text )
        {
            std::ranges::transform( text, text.begin(), []( unsigned char character ) { return static_cast<char>( std::tolower( character ) ); } );

            return text;
        }

        std::string utf8( const std::filesystem::path& path )
        {
            const std::u8string text = path.generic_u8string();

            return std::string( text.begin(), text.end() );
        }

        /// Folders a build system or a package manager works in, whose programs nobody asked for.
        bool skipped( const std::filesystem::path& folder )
        {
            static const std::set<std::string> names{ ".git", ".mila", "cmakefiles", "_deps", "node_modules", ".vs", ".vscode",
                ".idea", "__pycache__", ".venv", "venv", ".cache", ".gradle" };

            return names.contains( lowered( utf8( folder.filename() ) ) );
        }

        bool startsWith( const std::filesystem::path& file, std::span<const std::array<unsigned char, 4>> magics )
        {
            std::ifstream in( file, std::ios::binary );
            std::array<unsigned char, 4> head{};

            if ( !in.read( reinterpret_cast<char*>( head.data() ), head.size() ) )
            {
                return false;
            }

            return std::ranges::any_of( magics, [&head]( const std::array<unsigned char, 4>& magic ) { return magic == head; } );
        }

        bool executable( const std::filesystem::path& file )
        {
            std::error_code error;
            const std::filesystem::perms permissions = std::filesystem::status( file, error ).permissions();

            return !error && ( permissions & ( std::filesystem::perms::owner_exec | std::filesystem::perms::group_exec
                | std::filesystem::perms::others_exec ) ) != std::filesystem::perms::none;
        }

        std::string builtAt( const std::filesystem::path& file )
        {
            std::error_code error;
            const auto written = std::filesystem::last_write_time( file, error );

            if ( error )
            {
                return {};
            }

            // Measured from now on both clocks, which every standard library offers; clock_cast to the system clock is
            // not offered for the file clock by all of them.
            const auto system = std::chrono::system_clock::now()
                + std::chrono::duration_cast<std::chrono::system_clock::duration>( written - std::filesystem::file_time_type::clock::now() );

            return std::format( "{:%FT%TZ}", std::chrono::floor<std::chrono::seconds>( system ) );
        }
    }

    bool isProgram( const std::filesystem::path& file )
    {
        std::error_code error;

#if defined( _WIN32 )
        return std::filesystem::is_regular_file( file, error ) && lowered( utf8( file.extension() ) ) == ".exe";
#elif defined( __APPLE__ )
        if ( std::filesystem::is_directory( file, error ) )
        {
            return lowered( utf8( file.extension() ) ) == ".app";
        }

        static constexpr std::array<std::array<unsigned char, 4>, 4> kMachO{ {
            { 0xcf, 0xfa, 0xed, 0xfe }, { 0xce, 0xfa, 0xed, 0xfe }, { 0xca, 0xfe, 0xba, 0xbe }, { 0xfe, 0xed, 0xfa, 0xcf } } };

        return std::filesystem::is_regular_file( file, error ) && executable( file ) && startsWith( file, kMachO );
#else
        static constexpr std::array<std::array<unsigned char, 4>, 1> kElf{ { { 0x7f, 'E', 'L', 'F' } } };

        return std::filesystem::is_regular_file( file, error ) && executable( file ) && startsWith( file, kElf );
#endif
    }

    nlohmann::json findPrograms( const std::filesystem::path& root )
    {
        struct Found
        {
            std::string path;
            std::string name;
            std::string built;
            bool window{ false };
        };

        std::vector<Found> found;
        std::size_t seen = 0;
        std::error_code error;

        std::filesystem::recursive_directory_iterator entry( root, std::filesystem::directory_options::skip_permission_denied, error );

        for ( ; !error && entry != std::filesystem::recursive_directory_iterator(); entry.increment( error ) )
        {
            if ( ++seen > kMostEntries || found.size() >= kMostPrograms )
            {
                break;
            }

            const std::filesystem::path& path = entry->path();
            std::error_code kind;
            const bool folder = entry->is_directory( kind ) && !entry->is_symlink( kind );

            if ( folder && ( skipped( path ) || static_cast<std::size_t>( entry.depth() ) + 1 >= kMostDepth ) )
            {
                entry.disable_recursion_pending();

                continue;
            }

            if ( !isProgram( path ) )
            {
                continue;
            }

            // An application bundle is one program, whatever it holds.
            if ( folder )
            {
                entry.disable_recursion_pending();
            }

            const bool window = programKindOf( path ) == ProgramKind::Window;
            found.push_back( { utf8( std::filesystem::relative( path, root, kind ) ), utf8( path.filename() ), builtAt( path ), window } );
        }

        std::ranges::stable_sort( found, std::ranges::greater{}, &Found::built );

        nlohmann::json programs = nlohmann::json::array();

        for ( const Found& program : found )
        {
            programs.push_back( { { "path", program.path }, { "name", program.name }, { "built", program.built }, { "window", program.window } } );
        }

        return programs;
    }
}
