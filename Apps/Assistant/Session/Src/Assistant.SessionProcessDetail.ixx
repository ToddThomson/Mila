/**
 * @file Assistant.SessionProcessDetail.ixx
 * @brief Helpers SessionProcess's implementation units share; imported by them alone.
 */

export module Assistant.SessionProcessDetail;

import std;
import nlohmann.json;
import Assistant.Settings;
import Mila;

namespace Mila::Assistant::SessionProcessDetail
{
    // A call always gets a round after it, so a model that wrote its reply before noting wrote it twice (the
    // HelloWorld walk, 2026-11-27).
    export constexpr std::string_view kNotedReply = "Now write your reply, once; if you already wrote it this turn, end here.";

    // The most of the name Mila calls the person that every prompt carries.
    export constexpr std::size_t kMostNameCharacters = 80;

    // The most of a commit's name or email Mila keeps: far past any real one, short enough to show in Settings.
    export constexpr std::size_t kMostCommitCharacters = 200;

    // A chat's name as the list shows it whole at the sidebar's usual width (AssistantInterface.md 4.7).
    export constexpr std::size_t kMostChatNameCharacters = 60;

    /// The text without the white space around it.
    export std::string trimmed( std::string_view text )
    {
        const auto first = text.find_first_not_of( " \t\r\n" );

        if ( first == std::string_view::npos )
        {
            return {};
        }

        const auto last = text.find_last_not_of( " \t\r\n" );

        return std::string( text.substr( first, last - first + 1 ) );
    }

    /// A workspace tool's text argument, or empty when the call gave none.
    export std::string argumentText( const nlohmann::json& parsed, const char* key )
    {
        return parsed.is_object() && parsed.contains( key ) && parsed[ key ].is_string() ? parsed[ key ].get<std::string>() : std::string{};
    }

    /// Whether a workspace tool's words name the conversation the call is made in.
    export bool namesThisChat( std::string_view words )
    {
        std::string lower = trimmed( words );

        std::ranges::transform( lower, lower.begin(), []( unsigned char character ) { return static_cast<char>( std::tolower( character ) ); } );

        return lower == "this chat" || lower == "this conversation" || lower == "this session";
    }

    /// A value as a quoted Git configuration value, so a quote or backslash in a name stays the name's.
    export std::string gitConfigValue( std::string_view value )
    {
        std::string quoted = "\"";

        for ( const char character : value )
        {
            if ( character == '"' || character == '\\' )
            {
                quoted += '\\';
            }

            quoted += character;
        }

        return quoted + "\"";
    }

    /**
     * @brief The person's commit name and email, and nothing else of their Git settings, as the configuration of a
     *        command's home, so a commit made there is theirs (ContainedPrograms.md 5); none when they gave neither,
     *        and git then says it does not know who they are.
     */
    export void writeCommitIdentity( const std::filesystem::path& home, const Settings& settings )
    {
        const std::filesystem::path config = home / "Home" / ".gitconfig";
        std::error_code error;

        if ( settings.commit_name.empty() && settings.commit_email.empty() )
        {
            std::filesystem::remove( config, error );

            return;
        }

        std::filesystem::create_directories( config.parent_path(), error );
        std::ofstream stream( config, std::ios::binary | std::ios::trunc );
        stream << "[user]\n";

        if ( !settings.commit_name.empty() )
            stream << "\tname = " << gitConfigValue( settings.commit_name ) << "\n";

        if ( !settings.commit_email.empty() )
            stream << "\temail = " << gitConfigValue( settings.commit_email ) << "\n";
    }

    /// A name the model gave a chat: its first line, without the quotes or full stop a model may put around it.
    export std::string chatName( std::string_view text )
    {
        std::string name = trimmed( text.substr( 0, text.find( '\n' ) ) );

        while ( name.size() >= 2 && ( ( name.front() == '"' && name.back() == '"' ) || ( name.front() == '\'' && name.back() == '\'' ) ) )
        {
            name = trimmed( std::string_view( name ).substr( 1, name.size() - 2 ) );
        }

        while ( !name.empty() && name.back() == '.' )
        {
            name.pop_back();
        }

        return name;
    }

    /// A project's folder entry's access: `read_write` is *Read and change*, anything else reads.
    export Mila::Agents::FolderAccess folderAccessOf( const nlohmann::json& folder )
    {
        return folder.is_object() && folder.value( "access", std::string{} ) == "read_write"
            ? Mila::Agents::FolderAccess::ReadWrite : Mila::Agents::FolderAccess::Read;
    }

    export std::filesystem::path pathFromUtf8( const std::string& text )
    {
        return std::filesystem::path( std::u8string( text.begin(), text.end() ) );
    }

    export std::string utf8Of( const std::filesystem::path& path )
    {
        const std::u8string text = path.u8string();

        return std::string( text.begin(), text.end() );
    }

    /**
     * @brief A change to a project's root as the page sent it, applied to the record: `{access}` narrows or widens
     *        it; `{path}` moves it, only while the root is the folder Mila made and nothing is in it yet, which is
     *        then removed (AssistantProjects.md 2.1).
     *
     * @return The event the change records, or nothing, with why in `problem`.
     */
    export std::optional<nlohmann::json> changeRoot( nlohmann::json& project, const nlohmann::json& sent, std::string& problem )
    {
        nlohmann::json& root = project[ "root" ];

        if ( !sent.is_object() || !root.is_object() || !root.contains( "path" ) || !root[ "path" ].is_string() )
        {
            problem = "That project has no folder to change.";

            return std::nullopt;
        }

        const std::string was = root[ "path" ].get<std::string>();

        if ( sent.contains( "access" ) )
        {
            const nlohmann::json access = sent[ "access" ];

            if ( access != "read" && access != "read_write" )
            {
                problem = "A project's folder is kept to read, or to read and change.";

                return std::nullopt;
            }

            root[ "access" ] = access;

            return nlohmann::json{ { "kind", "project.folder_access" }, { "path", was }, { "access", access } };
        }

        const std::string path = sent.value( "path", std::string{} );
        std::error_code failed;

        if ( !root.value( "made", false ) || !std::filesystem::is_empty( pathFromUtf8( was ), failed ) )
        {
            problem = "Only the folder Mila made for a project, while it is still empty, can be changed. Move the "
                "project's folder on disk instead.";

            return std::nullopt;
        }

        if ( path.empty() || path == was || !std::filesystem::is_directory( pathFromUtf8( path ), failed ) )
        {
            problem = "A project's folder must be a folder on this computer.";

            return std::nullopt;
        }

        // Only an empty folder is removed, so nothing anyone put there since is lost.
        std::filesystem::remove( pathFromUtf8( was ), failed );
        root = { { "path", path }, { "access", "read_write" } };

        return nlohmann::json{ { "kind", "project.folder_changed" }, { "path", path }, { "from", was } };
    }
}
