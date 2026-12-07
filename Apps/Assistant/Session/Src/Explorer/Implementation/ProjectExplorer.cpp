/**
 * @file ProjectExplorer.cpp
 * @brief The Project Explorer's requests: a folder's entries, the watch while it shows, the person's New folder and
 *        Rename, a file for the drawer, and a file shown in the system's file manager.
 */

module Assistant.ProjectExplorer;

import std;
import nlohmann.json;
import Assistant.Creations;
import Assistant.FolderWatcher;
import Assistant.ProjectPrograms;
import Assistant.ProjectTree;

namespace Mila::Assistant
{
    namespace
    {
        std::string utf8Of( const std::filesystem::path& path )
        {
            const std::u8string text = path.u8string();

            return std::string( text.begin(), text.end() );
        }

        std::string text( const nlohmann::json& request, const char* key )
        {
            const auto found = request.find( key );

            return found != request.end() && found->is_string() ? found->get<std::string>() : std::string();
        }

        bool sameIgnoringCase( std::string_view left, std::string_view right )
        {
            return std::ranges::equal( left, right, []( unsigned char a, unsigned char b ) { return std::tolower( a ) == std::tolower( b ); } );
        }
    }

    ProjectExplorer::ProjectExplorer( Send send )
        : send_( std::move( send ) )
    {
    }

    ProjectExplorer::~ProjectExplorer()
    {
        std::unique_ptr<FolderWatcher> stopping;

        {
            std::lock_guard<std::mutex> lock( mutex_ );
            stopping = std::move( watcher_ );
        }
    }

    void ProjectExplorer::setRoots( Roots roots )
    {
        std::unique_ptr<FolderWatcher> stopping;

        {
            std::lock_guard<std::mutex> lock( mutex_ );
            roots_ = std::move( roots );

            const auto watched = roots_.find( watched_key_ );

            if ( watcher_ != nullptr && ( watched == roots_.end() || watched->second.first != watched_path_ ) )
            {
                stopping = std::move( watcher_ );
                watched_key_.clear();
                watched_path_.clear();
            }
        }

        // Stopped outside the lock: its thread may be saying a change, which takes none of this.
    }

    bool ProjectExplorer::handle( const nlohmann::json& request )
    {
        const std::string type = text( request, "type" );

        if ( type == "project.watch" )
        {
            watch( request );

            return true;
        }

        if ( type != "project.tree" && type != "project.file_action" && type != "project.file_open" && type != "project.reveal"
            && type != "project.programs" && type != "project.run_program" )
        {
            return false;
        }

        const std::optional<Root> root = rootOf( request );

        if ( !root.has_value() )
        {
            if ( type == "project.file_open" )
            {
                send_( "error", { { "text", "That folder is not open here." }, { "during", nullptr } } );
            }

            return true;
        }

        if ( type == "project.tree" )
        {
            list( *root, request );
        }
        else if ( type == "project.file_action" )
        {
            act( *root, request );
        }
        else if ( type == "project.file_open" )
        {
            open( *root, request );
        }
        else if ( type == "project.programs" )
        {
            programs( *root );
        }
        else if ( type == "project.run_program" )
        {
            run( *root, request );
        }
        else
        {
            reveal( *root, request );
        }

        return true;
    }

    std::optional<ProjectExplorer::Root> ProjectExplorer::rootOf( const nlohmann::json& request ) const
    {
        const std::string project = text( request, "project" );

        if ( project.empty() )
        {
            return std::nullopt;
        }

        std::lock_guard<std::mutex> lock( mutex_ );
        const auto found = roots_.find( project );

        if ( found == roots_.end() )
        {
            return std::nullopt;
        }

        return Root{ project, nlohmann::ordered_json{ { "project", project } }, found->second.first, found->second.second };
    }

    void ProjectExplorer::list( const Root& root, const nlohmann::json& request )
    {
        const nlohmann::json start = request.value( "start", nlohmann::json( 0 ) );
        const nlohmann::json listed = listFolder( root.path, text( request, "path" ), request.value( "ignored", false ),
            start.is_number_unsigned() ? start.get<std::size_t>() : 0 );
        nlohmann::ordered_json fields = root.names;

        for ( auto field = listed.begin(); field != listed.end(); ++field )
        {
            fields[ field.key() ] = *field;
        }

        send_( "project.tree_listed", std::move( fields ) );
    }

    void ProjectExplorer::watch( const nlohmann::json& request )
    {
        const std::optional<Root> root = rootOf( request );
        std::vector<std::string> folders;

        if ( request.contains( "folders" ) && request[ "folders" ].is_array() )
        {
            for ( const nlohmann::json& folder : request[ "folders" ] )
            {
                if ( folder.is_string() && pathInRoot( root.has_value() ? root->path : std::filesystem::path(), folder.get<std::string>() ) )
                {
                    folders.push_back( folder.get<std::string>() );
                }
            }
        }

        std::unique_ptr<FolderWatcher> stopping;
        std::lock_guard<std::mutex> lock( mutex_ );

        // Nothing shown, or nothing open: the root is not watched (AssistantProjects.md 4.4).
        if ( !root.has_value() || folders.empty() )
        {
            stopping = std::move( watcher_ );
            watched_key_.clear();
            watched_path_.clear();

            return;
        }

        if ( watcher_ != nullptr && watched_key_ == root->key && watched_path_ == root->path )
        {
            watcher_->watch( std::move( folders ) );

            return;
        }

        stopping = std::move( watcher_ );

        try
        {
            // Said from the watcher's own thread, with nothing of the explorer's held, so it never waits on a request.
            auto watcher = std::make_unique<FolderWatcher>( root->path,
                [ send = send_, names = root->names ]( std::vector<std::string> changed )
                {
                    nlohmann::ordered_json fields = names;
                    fields[ "paths" ] = std::move( changed );
                    send( "project.tree_changed", std::move( fields ) );
                } );

            watcher->watch( std::move( folders ) );
            watcher_ = std::move( watcher );
            watched_key_ = root->key;
            watched_path_ = root->path;
        }
        catch ( const std::runtime_error& )
        {
            // Not watched: the tree is still right each time it is read, and is read again when next shown.
            watched_key_.clear();
            watched_path_.clear();
        }
    }

    void ProjectExplorer::act( const Root& root, const nlohmann::json& request )
    {
        const std::string action = text( request, "action" );
        const std::string path = text( request, "path" );
        const std::string name = text( request, "name" );
        nlohmann::ordered_json done = root.names;

        done[ "action" ] = action;
        done[ "path" ] = path;
        done[ "name" ] = name;
        done[ "problem" ] = nullptr;

        const auto refuse = [ & ]( std::string problem )
            {
                done[ "problem" ] = std::move( problem );
                send_( "project.file_done", std::move( done ) );
            };

        if ( action != "new_folder" && action != "rename" )
        {
            refuse( "That change is not one the explorer makes." );

            return;
        }

        if ( !root.writable )
        {
            refuse( "Mila holds this folder to read only. Change that on the project's page to make changes here." );

            return;
        }

        if ( const std::optional<std::string> problem = namingProblem( name ) )
        {
            refuse( *problem );

            return;
        }

        const std::optional<std::filesystem::path> named = pathInRoot( root.path, path );

        if ( !named.has_value() || ( action == "rename" && path.empty() ) )
        {
            refuse( "That is not in this folder." );

            return;
        }

        const std::filesystem::path target = ( action == "new_folder" ? *named : named->parent_path() )
            / std::filesystem::path( std::u8string( name.begin(), name.end() ) );
        std::error_code error;

        // A rename that changes only the case finds the file itself where the file system ignores case, and is allowed;
        // on Linux the other name is another file, which is never overwritten.
        const bool case_only = action == "rename" && sameIgnoringCase( utf8Of( named->filename() ), name )
            && std::filesystem::equivalent( *named, target, error );

        if ( std::filesystem::exists( std::filesystem::symlink_status( target, error ) ) && !case_only )
        {
            refuse( "There is already something called " + name + " there." );

            return;
        }

        if ( action == "new_folder" )
        {
            if ( !std::filesystem::is_directory( *named, error ) || !std::filesystem::create_directory( target, error ) || error )
            {
                refuse( "The folder could not be made." );

                return;
            }
        }
        else
        {
            std::filesystem::rename( *named, target, error );

            if ( error )
            {
                refuse( "It could not be renamed. A program may have it open." );

                return;
            }
        }

        send_( "project.file_done", std::move( done ) );

        nlohmann::ordered_json changed = root.names;
        const std::size_t slash = path.rfind( '/' );

        changed[ "paths" ] = { action == "new_folder" ? path : slash == std::string::npos ? std::string() : path.substr( 0, slash ) };
        send_( "project.tree_changed", std::move( changed ) );
    }

    void ProjectExplorer::open( const Root& root, const nlohmann::json& request )
    {
        const std::string path = text( request, "path" );
        const std::optional<std::filesystem::path> file = pathInRoot( root.path, path );
        std::error_code error;

        if ( !file.has_value() || path.empty() || !std::filesystem::is_regular_file( *file, error ) )
        {
            send_( "error", { { "text", "That file is no longer there." }, { "during", nullptr } } );

            return;
        }

        nlohmann::ordered_json creation = root.names;
        creation[ "kind" ] = "root_file";
        creation[ "path" ] = path;
        creation[ "location" ] = utf8Of( *file );

        const nlohmann::json content = showableContent( *file );

        send_( "creation.loaded", { { "creation", std::move( creation ) }, { "content", content[ "content" ] },
            { "content_kind", content[ "content_kind" ] }, { "disk", nullptr } } );
    }

    void ProjectExplorer::reveal( const Root& root, const nlohmann::json& request )
    {
        const std::optional<std::filesystem::path> named = pathInRoot( root.path, text( request, "path" ) );
        std::error_code error;

        if ( named.has_value() && std::filesystem::exists( *named, error ) )
        {
            send_( "path.reveal", { { "location", utf8Of( *named ) } } );
        }
    }

    void ProjectExplorer::programs( const Root& root )
    {
        nlohmann::ordered_json fields = root.names;
        fields[ "programs" ] = nlohmann::ordered_json::parse( findPrograms( root.path ).dump() );

        send_( "project.programs_listed", std::move( fields ) );
    }

    void ProjectExplorer::run( const Root& root, const nlohmann::json& request )
    {
        // Held inside the root and a program, whatever the page says: the window runs only what the session names.
        const std::optional<std::filesystem::path> named = pathInRoot( root.path, text( request, "path" ) );

        if ( !named.has_value() || !isProgram( *named ) )
        {
            send_( "error", { { "text", "That program is no longer there." }, { "during", nullptr } } );

            return;
        }

        send_( "program.run", { { "location", utf8Of( *named ) }, { "folder", utf8Of( root.path ) } } );
    }
}
