/**
 * @file ProgramRunner.cpp
 * @brief A project's program asked about, granted by build, and run in the container in a console window of its own
 *        or, with a window of its own, beside Mila.
 */

module Assistant.ProgramRunner;

import std;
import nlohmann.json;
import Mila;
import Assistant.BuildIdentity;
import Assistant.MilaFolder;
import Assistant.ProgramKind;
import Assistant.ProjectPrograms;
import Assistant.ProjectTree;
import Assistant.WindowRuns;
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

        std::filesystem::path pathOf( const std::string& text )
        {
            return std::filesystem::path( std::u8string( text.begin(), text.end() ) );
        }

        std::string text( const nlohmann::json& request, const char* key )
        {
            const auto found = request.find( key );

            return found != request.end() && found->is_string() ? found->get<std::string>() : std::string();
        }

        std::string isoTime( std::filesystem::file_time_type written )
        {
            // Measured from now on both clocks, as ProjectPrograms does: libc++ offers no clock_cast from the file clock.
            const auto system = std::chrono::system_clock::now()
                + std::chrono::duration_cast<std::chrono::system_clock::duration>( written - std::filesystem::file_time_type::clock::now() );

            return std::format( "{:%FT%TZ}", std::chrono::floor<std::chrono::seconds>( system ) );
        }

        // The folder that holds a project's record in the workspace: a grant beside it is reached by no run and travels
        // with no copy of the project.
        constexpr std::string_view kGrantsName = "granted-programs.json";

        // A run's folders are checked for files with a second name first; this bounds that check, not the program.
        constexpr std::chrono::minutes kCheckTime{ 2 };

        Mila::Agents::ProgramResult runBesideOrThrow( const Mila::Agents::ProgramContainer& container,
            const Mila::Agents::ContainedRun& run, const std::string& name, std::stop_token stop )
        {
            std::expected<Mila::Agents::ProgramResult, std::string> result = container.runBeside( run, name, stop );

            if ( !result.has_value() )
            {
                // Said as the run's problem; the page names the program before it.
                throw std::runtime_error( result.error() );
            }

            return std::move( *result );
        }
    }

    ProgramRunner::ProgramRunner( Send send, std::filesystem::path workspace, OpenSetup open, WindowRuns& windows )
        : send_( std::move( send ) ), workspace_( std::move( workspace ) ), open_( std::move( open ) ), windows_( windows )
    {
    }

    void ProgramRunner::setRoots( Roots roots )
    {
        std::lock_guard<std::mutex> lock( mutex_ );
        roots_ = std::move( roots );
    }

    bool ProgramRunner::handle( const nlohmann::json& request )
    {
        const std::string type = text( request, "type" );

        if ( type != "project.run_program" && type != "project.grant_program" )
        {
            return false;
        }

        const std::optional<Asked> asked = programOf( request );

        if ( !asked.has_value() )
        {
            return true;
        }

        if ( type == "project.run_program" )
        {
            runOrAsk( *asked );
        } else {
            grant( *asked, text( request, "identity" ) );
        }

        return true;
    }

    std::optional<ProgramRunner::Asked> ProgramRunner::programOf( const nlohmann::json& request )
    {
        Asked asked;
        asked.project = text( request, "project" );
        asked.path = text( request, "path" );

        {
            std::lock_guard<std::mutex> lock( mutex_ );
            const auto found = roots_.find( asked.project );

            if ( found == roots_.end() )
            {
                send_( "error", { { "text", "That project's folder is not open here." }, { "during", nullptr } } );

                return std::nullopt;
            }

            asked.root = found->second.first;
            asked.writable = found->second.second;
        }

        // Held inside the root and a program, whatever the page says.
        const std::optional<std::filesystem::path> named = pathInRoot( asked.root, asked.path );

        if ( !named.has_value() || !isProgram( *named ) )
        {
            send_( "error", { { "text", "That program is no longer there." }, { "during", nullptr } } );

            return std::nullopt;
        }

        // An application bundle has a window of its own, which runs only once R2 is built on the Mac
        // (AssistantWindowPrograms.md 8).
        std::error_code error;

        if ( std::filesystem::is_directory( *named, error ) )
        {
            send_( "error", { { "text", std::format( "{} has a window of its own, which Mila cannot run yet.", utf8Of( named->filename() ) ) },
                { "during", nullptr } } );

            return std::nullopt;
        }

        asked.program = *named;

        // A program whose kind cannot be told runs in a console, as every program did before R2.
        const bool window = programKindOf( *named ) == ProgramKind::Window;
        asked.kind = window ? ProgramKind::Window : ProgramKind::Console;

        return asked;
    }

    void ProgramRunner::runOrAsk( const Asked& asked )
    {
        const std::optional<BuildIdentity> build = identifyBuild( asked.program );

        if ( !build.has_value() )
        {
            send_( "error", { { "text", std::format( "{} could not be read.", utf8Of( asked.program.filename() ) ) }, { "during", nullptr } } );

            return;
        }

        const bool beside = asked.kind == ProgramKind::Window;

        if ( grantedIdentity( asked.project, asked.path, beside ) == build->identity )
        {
            start( asked );

            return;
        }

        std::error_code error;
        const auto written = std::filesystem::last_write_time( asked.program, error );
        nlohmann::ordered_json libraries = nlohmann::ordered_json::array();

        for ( const std::string& library : build->libraries )
        {
            libraries.push_back( library );
        }

        send_( "program.grant_asked", {
            { "project", asked.project },
            { "path", asked.path },
            { "name", utf8Of( asked.program.filename() ) },
            { "identity", build->identity },
            { "built", error ? nlohmann::ordered_json( nullptr ) : nlohmann::ordered_json( isoTime( written ) ) },
            { "libraries", std::move( libraries ) },
            { "writes_project", asked.writable && !beside },
            { "window", beside } } );
    }

    void ProgramRunner::grant( const Asked& asked, const std::string& identity )
    {
        const std::optional<BuildIdentity> build = identifyBuild( asked.program );

        // The person said yes to the build they were shown; one built since is asked about afresh.
        if ( !build.has_value() || identity.empty() || build->identity != identity )
        {
            send_( "error", { { "text", std::format( "{} has changed since you were asked, so it was not run. Run it again to see it as it is now.",
                utf8Of( asked.program.filename() ) ) }, { "during", nullptr } } );

            return;
        }

        const std::filesystem::path file = grantsFile( asked.project );
        nlohmann::json grants = nlohmann::json::object();

        {
            std::ifstream in( file );

            if ( in )
            {
                grants = nlohmann::json::parse( in, nullptr, false );
            }
        }

        if ( !grants.is_object() )
        {
            grants = nlohmann::json::object();
        }

        // One build a program: a grant for an older build is of no use once it is rebuilt.
        const std::string granted_at = std::format( "{:%FT%TZ}", std::chrono::floor<std::chrono::seconds>( std::chrono::system_clock::now() ) );
        const bool beside = asked.kind == ProgramKind::Window;
        grants[ asked.path ] = { { "identity", identity }, { "granted", granted_at }, { "beside", beside } };

        std::error_code error;
        std::filesystem::create_directories( file.parent_path(), error );

        {
            std::ofstream out( file, std::ios::trunc );
            out << grants.dump( 2 );

            if ( !out )
            {
                send_( "error", { { "text", "Your answer could not be kept, so the program was not run." }, { "during", nullptr } } );

                return;
            }
        }

        start( asked );
    }

    void ProgramRunner::start( const Asked& asked )
    {
        const std::string name = utf8Of( asked.program.filename() );
        Setup setup;

        {
            std::lock_guard<std::mutex> lock( mutex_ );

            if ( !setup_.has_value() )
            {
                setup_ = open_();
            }

            if ( !setup_->has_value() )
            {
                send_( "error", { { "text", std::format( "Mila cannot run programs on this computer: {}", setup_->error() ) }, { "during", nullptr } } );

                return;
            }

            setup = **setup_;
        }

        std::error_code error;
        const std::filesystem::path root = std::filesystem::canonical( asked.root, error );
        const std::filesystem::path home = programsFolder( workspace_ ) / asked.project;
        std::filesystem::create_directories( home, error );

        Mila::Agents::ContainedRun run;
        run.command_line = "\"" + utf8Of( asked.program ) + "\"";
        run.start_folder = root;
        run.folders.push_back( { root, asked.writable ? Mila::Agents::FolderAccess::ReadWrite : Mila::Agents::FolderAccess::Read } );
        run.program_folders = setup.programs.folders;
        run.environment = setup.programs.environment;
        run.home = home;

        try
        {
            run.off_limits = MilaFolder::offLimits( root, asked.writable && asked.kind != ProgramKind::Window );
        }
        catch ( const std::exception& refused )
        {
            send_( "error", { { "text", std::format( "{} could not be run: {}", name, refused.what() ) }, { "during", nullptr } } );

            return;
        }

        run.network = false;
        run.time = kCheckTime;

        if ( asked.kind == ProgramKind::Window )
        {
            startBeside( asked, setup, std::move( run ) );

            return;
        }

        const std::expected<void, std::string> started = setup.container->runInConsole( run, name );

        if ( !started.has_value() )
        {
            send_( "error", { { "text", std::format( "{} could not be run: {}", name, started.error() ) }, { "during", nullptr } } );

            return;
        }

        send_( "program.started", { { "project", asked.project }, { "path", asked.path }, { "name", name } } );
    }

    void ProgramRunner::startBeside( const Asked& asked, const Setup& setup, Mila::Agents::ContainedRun run )
    {
        const std::string name = utf8Of( asked.program.filename() );

        if ( !setup.container->runsWindowPrograms() )
        {
            send_( "error", { { "text", std::format( "{} has a window of its own, which Mila cannot run on this computer yet.", name ) },
                { "during", nullptr } } );

            return;
        }

        // Whatever the project is held to, the program reads it and writes none of it; the container holds the same.
        for ( Mila::Agents::GrantFolder& folder : run.folders )
        {
            folder.access = Mila::Agents::FolderAccess::Read;
        }

        WindowRuns::Named named;
        named.project = asked.project;
        named.path = asked.path;
        named.name = name;

        const std::shared_ptr<const Mila::Agents::ProgramContainer> container = setup.container;
        windows_.start( std::move( named ), [container, run = std::move( run ), name]( std::stop_token stop )
            {
                return runBesideOrThrow( *container, run, name, stop );
            } );
    }

    std::filesystem::path ProgramRunner::grantsFile( const std::string& project ) const
    {
        return projectsFolder( workspace_ ) / pathOf( project ) / std::string( kGrantsName );
    }

    std::optional<std::string> ProgramRunner::grantedIdentity( const std::string& project, const std::string& path, bool beside ) const
    {
        std::ifstream in( grantsFile( project ) );

        if ( !in )
        {
            return std::nullopt;
        }

        const nlohmann::json grants = nlohmann::json::parse( in, nullptr, false );

        if ( !grants.is_object() || !grants.contains( path ) || !grants[ path ].is_object() || !grants[ path ].contains( "identity" )
            || !grants[ path ][ "identity" ].is_string() )
        {
            return std::nullopt;
        }

        // A grant to run in a console is not one to run beside the person's windows; one kept before R2 has no mark.
        const bool granted_beside = grants[ path ].value( "beside", false );

        if ( granted_beside != beside )
        {
            return std::nullopt;
        }

        return grants[ path ][ "identity" ].get<std::string>();
    }
}
