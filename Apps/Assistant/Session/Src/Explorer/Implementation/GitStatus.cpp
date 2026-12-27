/**
 * @file GitStatus.cpp
 * @brief The person's git status of a project's root, read by their Git in the container and said to the page.
 */

module Assistant.GitStatus;

import std;
import nlohmann.json;
import Mila;
import Assistant.MilaFolder;
import Assistant.ProgramRunSetup;
import Assistant.WorkspaceFolder;

namespace Mila::Assistant
{
    namespace
    {
        std::string utf8Of( const std::filesystem::path& path )
        {
            const std::u8string text = path.u8string();

            return std::string( text.begin(), text.end() );
        }

        std::string genericUtf8Of( const std::filesystem::path& path )
        {
            const std::u8string text = path.generic_u8string();

            return std::string( text.begin(), text.end() );
        }

        std::string text( const nlohmann::json& request, const char* key )
        {
            const auto found = request.find( key );

            return found != request.end() && found->is_string() ? found->get<std::string>() : std::string();
        }

#if defined( _WIN32 )
        constexpr std::string_view kGitName = "git.exe";
#else
        constexpr std::string_view kGitName = "git";
#endif

        // Bounds the check of the root's folders and the status itself; a status this slow is not worth waiting on.
        constexpr std::chrono::minutes kStatusTime{ 1 };

        // Enough for some tens of thousands of changed paths; past it the status is what was read.
        constexpr std::size_t kStatusBytes = 4 * 1024 * 1024;

        /// The text after the @p fields space-separated fields of @p record, or nothing when it has fewer.
        std::optional<std::string_view> pathAfter( std::string_view record, std::size_t fields )
        {
            std::size_t at = 0;

            for ( std::size_t field = 0; field < fields; ++field )
            {
                at = record.find( ' ', at );

                if ( at == std::string_view::npos )
                {
                    return std::nullopt;
                }

                ++at;
            }

            if ( at >= record.size() )
            {
                return std::nullopt;
            }

            return record.substr( at );
        }

        /// Git's own folder and Mila's are never shown, so never marked.
        bool shown( std::string_view path )
        {
            for ( const std::string_view hidden : { std::string_view( ".git" ), std::string_view( ".mila" ) } )
            {
                if ( path == hidden || ( path.size() > hidden.size() && path.starts_with( hidden ) && path[ hidden.size() ] == '/' ) )
                {
                    return false;
                }
            }

            return true;
        }

        /// The person's Git among the program folders, or nothing when this machine has none.
        std::optional<std::filesystem::path> gitIn( const std::vector<std::filesystem::path>& folders )
        {
            for ( const std::filesystem::path& folder : folders )
            {
                std::error_code error;
                const std::filesystem::path candidate = folder / kGitName;

                if ( std::filesystem::is_regular_file( candidate, error ) )
                {
                    return candidate;
                }
            }

            return std::nullopt;
        }

        /// A path quoted for the command line is refused when quoting cannot hold it, on either platform's reading.
        bool quotable( std::string_view text )
        {
            return text.find_first_of( "\"$`" ) == std::string_view::npos;
        }

        /// The first line of what the run wrote to its standard error, for the problem said.
        std::string firstLine( std::string_view errors )
        {
            const std::size_t end = errors.find_first_of( "\r\n" );

            return std::string( errors.substr( 0, end ) );
        }
    }

    std::map<std::string, std::string, std::less<>> parseGitStatus( std::string_view output )
    {
        std::map<std::string, std::string, std::less<>> files;

        // Every record ends with a NUL; what follows the last one is a record cut short and is dropped.
        const std::size_t complete = output.rfind( '\0' );

        if ( complete == std::string_view::npos )
        {
            return files;
        }

        output = output.substr( 0, complete + 1 );

        std::size_t at = 0;

        while ( at < output.size() )
        {
            const std::size_t end = output.find( '\0', at );
            const std::string_view record = output.substr( at, end - at );

            at = end + 1;

            if ( record.size() < 3 )
            {
                continue;
            }

            const char kind = record[ 0 ];
            std::optional<std::string_view> path;
            std::string status;

            if ( kind == '?' )
            {
                path = pathAfter( record, 1 );
                status = "new";
            }
            else if ( kind == '1' || kind == '2' || kind == 'u' )
            {
                const char index = record[ 2 ];
                const char worktree = record.size() > 3 ? record[ 3 ] : '.';

                path = pathAfter( record, kind == '1' ? 8 : kind == '2' ? 9 : 10 );

                // A rename's record is followed by its old name, its own NUL-ended field.
                if ( kind == '2' && at < output.size() )
                {
                    at = output.find( '\0', at ) + 1;
                }

                if ( kind != 'u' && ( index == 'D' || worktree == 'D' ) )
                {
                    continue;
                }

                // Added to the index, or renamed or copied to this name: not in the last commit under it.
                status = ( kind == '2' || index == 'A' || index == 'C' ) ? "new" : "modified";
            }
            else
            {
                // Headers, and ignored entries, which the tree dims by its own rules.
                continue;
            }

            if ( !path.has_value() || !shown( *path ) )
            {
                continue;
            }

            std::string_view name = *path;

            // An untracked folder is named with its slash; listed with --untracked-files=all, only an empty one would be.
            if ( name.ends_with( '/' ) )
            {
                name.remove_suffix( 1 );
            }

            files.insert_or_assign( std::string( name ), std::move( status ) );
        }

        return files;
    }

    GitStatusReader::GitStatusReader( Send send, std::filesystem::path workspace, OpenSetup open )
        : send_( std::move( send ) ), workspace_( std::move( workspace ) ), open_( std::move( open ) ),
        worker_( [this]( std::stop_token stop ) { work( stop ); } )
    {
    }

    GitStatusReader::~GitStatusReader()
    {
        worker_.request_stop();
        wake_.notify_all();
    }

    void GitStatusReader::setRoots( Roots roots )
    {
        std::lock_guard<std::mutex> lock( mutex_ );
        roots_ = std::move( roots );
    }

    bool GitStatusReader::handle( const nlohmann::json& request )
    {
        if ( text( request, "type" ) != "project.git_status" )
        {
            return false;
        }

        const std::string project = text( request, "project" );

        if ( project.empty() )
        {
            return true;
        }

        {
            std::lock_guard<std::mutex> lock( mutex_ );

            if ( std::ranges::find( waiting_, project ) == waiting_.end() )
            {
                waiting_.push_back( project );
            }
        }

        wake_.notify_one();

        return true;
    }

    void GitStatusReader::work( std::stop_token stop )
    {
        while ( !stop.stop_requested() )
        {
            std::string project;
            std::filesystem::path root;

            {
                std::unique_lock<std::mutex> lock( mutex_ );

                if ( !wake_.wait( lock, stop, [this] { return !waiting_.empty(); } ) )
                {
                    return;
                }

                project = std::move( waiting_.front() );
                waiting_.erase( waiting_.begin() );

                const auto found = roots_.find( project );

                if ( found == roots_.end() )
                {
                    continue;
                }

                root = found->second.first;
            }

            read( project, root, stop );
        }
    }

    void GitStatusReader::read( const std::string& project, const std::filesystem::path& root, std::stop_token stop )
    {
        nlohmann::ordered_json fields{ { "project", project }, { "repository", false },
            { "files", nlohmann::ordered_json::object() }, { "problem", nullptr } };

        const auto say = [ & ]( std::optional<std::string> problem )
            {
                if ( problem.has_value() )
                {
                    fields[ "problem" ] = std::move( *problem );
                }

                send_( "project.git_status_listed", std::move( fields ) );
            };

        std::error_code error;
        const std::filesystem::path folder = std::filesystem::canonical( root, error );

        // Only a root that is itself the person's repository is marked: `.git` a folder, or a worktree's file.
        if ( error || !std::filesystem::exists( folder / ".git", error ) )
        {
            say( std::nullopt );

            return;
        }

        fields[ "repository" ] = true;

        ProgramRunSetup setup;

        {
            std::lock_guard<std::mutex> lock( mutex_ );

            if ( !setup_.has_value() )
            {
                setup_ = open_();
            }

            if ( !setup_->has_value() )
            {
                say( std::format( "Mila cannot run Git on this computer: {}", setup_->error() ) );

                return;
            }

            setup = **setup_;
        }

        const std::optional<std::filesystem::path> git = gitIn( setup.programs.folders );

        if ( !git.has_value() )
        {
            say( "Git is not installed on this computer." );

            return;
        }

        const std::string safe = genericUtf8Of( folder );

        if ( !quotable( utf8Of( *git ) ) || !quotable( safe ) )
        {
            say( "The project's folder has a name Git cannot be given here." );

            return;
        }

        const std::filesystem::path home = programsFolder( workspace_ ) / std::filesystem::path( std::u8string( project.begin(), project.end() ) );
        std::filesystem::create_directories( home, error );

        Mila::Agents::ContainedRun run;
        run.command_line = std::format( "\"{}\" --no-optional-locks -c core.fsmonitor=false -c \"safe.directory={}\" "
            "status --porcelain=v2 -z --untracked-files=all", utf8Of( *git ), safe );
        run.start_folder = folder;
        run.folders.push_back( { folder, Mila::Agents::FolderAccess::Read } );
        run.program_folders = setup.programs.folders;
        run.environment = setup.programs.environment;
        run.home = home;
        run.network = false;
        run.time = kStatusTime;
        run.output_bytes = kStatusBytes;

        Mila::Agents::ProgramResult result;

        try
        {
            run.off_limits = MilaFolder::offLimits( folder, false );
            result = setup.container->run( run, stop );
        }
        catch ( const std::runtime_error& failed )
        {
            say( std::format( "Git could not be run: {}", failed.what() ) );

            return;
        }

        if ( result.stopped )
        {
            return;
        }

        if ( result.timed_out )
        {
            say( "Git took too long to read the project's status." );

            return;
        }

        if ( result.exit_code != 0 )
        {
            say( std::format( "Git could not read the project's status: {}", firstLine( result.errors ) ) );

            return;
        }

        nlohmann::ordered_json files = nlohmann::ordered_json::object();

        for ( auto& [ path, status ] : parseGitStatus( result.output ) )
        {
            files[ path ] = status;
        }

        fields[ "files" ] = std::move( files );
        say( std::nullopt );
    }
}
