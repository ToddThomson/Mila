/**
 * @file ProgramRunner.cpp
 * @brief A project's program run only once its build is granted, the grant kept in Mila's workspace and asked again
 *        for a new build, and the run given the project, the program folders, a home of its own and no network
 *        (AssistantProjects.md 4.6.1, R1); one with a window of its own run beside Mila, its project read-only
 *        (Apps/Assistant/AssistantWindowPrograms.md 5).
 */

#include <gtest/gtest.h>
#include <chrono>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

import nlohmann.json;
import Mila;
import Assistant.BuildIdentity;
import Assistant.ProgramRunner;
import Assistant.WindowRuns;
import Assistant.WorkspaceFolder;

namespace Mila::Tests::Apps::Assistant
{
    using namespace Mila::Assistant;

    namespace
    {
        /// Keeps what it is asked to run and runs nothing.
        class RecordingContainer final : public Mila::Agents::ProgramContainer
        {
        public:

            Mila::Agents::ProgramResult run( const Mila::Agents::ContainedRun&, std::stop_token ) const override
            {
                throw std::runtime_error( "a program is run in a console, never as a command" );
            }

            std::expected<void, std::string> runInConsole( const Mila::Agents::ContainedRun& run, std::string_view title ) const override
            {
                runs.push_back( run );
                titles.emplace_back( title );

                return {};
            }

            bool runsWindowPrograms() const noexcept override
            {
                return true;
            }

            std::expected<Mila::Agents::ProgramResult, std::string> runBeside( const Mila::Agents::ContainedRun& run, std::string_view title,
                std::stop_token ) const override
            {
                std::lock_guard lock( beside_mutex );
                besides.push_back( run );
                beside_titles.emplace_back( title );

                return Mila::Agents::ProgramResult{};
            }

            mutable std::vector<Mila::Agents::ContainedRun> runs;
            mutable std::vector<std::string> titles;

            /// Run beside the application, on a thread of the window runs' own.
            mutable std::mutex beside_mutex;
            mutable std::vector<Mila::Agents::ContainedRun> besides;
            mutable std::vector<std::string> beside_titles;
        };

#if defined( _WIN32 )
        /// A Windows program with a window of its own, its optional header naming the graphical subsystem; a
        /// different @p contents is a different build.
        std::string windowProgram( const char* contents )
        {
            constexpr std::size_t header = 0x80;
            std::string bytes( 512, '\0' );
            bytes[ 0 ] = 'M';
            bytes[ 1 ] = 'Z';
            bytes[ 0x3c ] = static_cast<char>( header );
            bytes.replace( header, 4, std::string_view( "PE\0\0", 4 ) );
            bytes[ header + 4 + 20 + 68 ] = 2;

            return bytes + contents;
        }
#endif

        std::string programName( std::string_view stem )
        {
#if defined( _WIN32 )
            return std::string( stem ) + ".exe";
#else
            return std::string( stem );
#endif
        }

        std::string libraryName( std::string_view stem )
        {
#if defined( _WIN32 )
            return std::string( stem ) + ".dll";
#elif defined( __APPLE__ )
            return std::string( stem ) + ".dylib";
#else
            return std::string( stem ) + ".so";
#endif
        }

        class ProgramRunnerTest : public ::testing::Test
        {
        protected:

            void SetUp() override
            {
                static int counter = 0;
                base_ = std::filesystem::temp_directory_path() / std::format( "mila_program_runner_test_{}", counter++ );
                std::filesystem::remove_all( base_ );
                root_ = base_ / "Project";
                workspace_ = base_ / "Workspace";
                std::filesystem::create_directories( root_ );
                std::filesystem::create_directories( workspace_ );
                makeProgram( "the first build" );
            }

            void TearDown() override
            {
                std::error_code ignored;
                std::filesystem::remove_all( base_, ignored );
            }

            /// A program in the project's build folder; a different @p contents is a different build.
            void makeProgram( const char* contents ) const
            {
                std::filesystem::create_directories( root_ / "build" );
                std::ofstream out( root_ / "build" / programName( "hello" ), std::ios::binary );
#if defined( __APPLE__ )
                out << "\xcf\xfa\xed\xfe" << contents << std::string( 60, '\0' );
#else
                out << "\x7f" "ELF" << contents << std::string( 60, '\0' );
#endif
                out.close();
#if !defined( _WIN32 )
                std::filesystem::permissions( root_ / "build" / programName( "hello" ), std::filesystem::perms::owner_all,
                    std::filesystem::perm_options::add );
#endif
            }

#if defined( _WIN32 )
            /// A program with a window of its own in the project's build folder.
            void makeWindowProgram( const char* contents ) const
            {
                std::filesystem::create_directories( root_ / "build" );
                std::ofstream( root_ / "build" / "calc.exe", std::ios::binary ) << windowProgram( contents );
            }
#endif

            void keep( std::string_view type, nlohmann::ordered_json fields )
            {
                std::lock_guard lock( sent_mutex_ );
                sent_.push_back( { std::string( type ), nlohmann::json::parse( fields.dump() ) } );
            }

            ProgramRunner& runner( bool writable = true )
            {
                container_ = std::make_shared<RecordingContainer>();
                windows_ = std::make_unique<WindowRuns>( [this]( std::string_view type, nlohmann::ordered_json fields )
                    {
                        keep( type, std::move( fields ) );
                    } );
                runner_ = std::make_unique<ProgramRunner>(
                    [this]( std::string_view type, nlohmann::ordered_json fields )
                    {
                        keep( type, std::move( fields ) );
                    },
                    workspace_,
                    [this]() -> std::expected<ProgramRunner::Setup, std::string>
                    {
                        Mila::Agents::ProgramFolders programs;
                        programs.folders = { base_ / "Tools" };
                        programs.environment = { "TOOL=1" };

                        return ProgramRunner::Setup{ container_, programs };
                    },
                    *windows_ );
                runner_->setRoots( { { "p", { root_, writable } } } );

                return *runner_;
            }

            void ask( const char* type, std::optional<std::string> identity = std::nullopt, std::string path = {} )
            {
                if ( path.empty() )
                {
                    path = "build/" + programName( "hello" );
                }

                nlohmann::json request = { { "type", type }, { "project", "p" }, { "path", path } };

                if ( identity.has_value() )
                {
                    request[ "identity" ] = *identity;
                }

                EXPECT_TRUE( runner_->handle( request ) );
            }

            nlohmann::json last( std::string_view type )
            {
                std::lock_guard lock( sent_mutex_ );

                for ( auto found = sent_.rbegin(); found != sent_.rend(); ++found )
                {
                    if ( found->first == type )
                    {
                        return found->second;
                    }
                }

                return nullptr;
            }

            /// The last message of @p type, waited for while a window run's thread says it.
            nlohmann::json waitFor( std::string_view type )
            {
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds( 5 );

                while ( std::chrono::steady_clock::now() < deadline )
                {
                    const nlohmann::json found = last( type );

                    if ( !found.is_null() )
                    {
                        return found;
                    }

                    std::this_thread::sleep_for( std::chrono::milliseconds( 10 ) );
                }

                return nullptr;
            }

            void clearSent()
            {
                std::lock_guard lock( sent_mutex_ );
                sent_.clear();
            }

            std::filesystem::path base_;
            std::filesystem::path root_;
            std::filesystem::path workspace_;
            // What was said outlives the window runs, which say a run's close as they go.
            std::mutex sent_mutex_;
            std::vector<std::pair<std::string, nlohmann::json>> sent_;
            std::shared_ptr<RecordingContainer> container_;
            std::unique_ptr<WindowRuns> windows_;
            std::unique_ptr<ProgramRunner> runner_;
        };
    }

    // 2026-12-07: running a program Mila built is a harness grant; the person is warned, and the grant given.
    TEST_F( ProgramRunnerTest, ABuildNotGrantedIsAskedAboutAndNotRun )
    {
        runner();
        ask( "project.run_program" );

        const nlohmann::json asked = last( "program.grant_asked" );

        ASSERT_FALSE( asked.is_null() );
        EXPECT_EQ( asked[ "name" ], programName( "hello" ) );
        EXPECT_EQ( asked[ "identity" ], identifyBuild( root_ / "build" / programName( "hello" ) )->identity );
        EXPECT_TRUE( asked[ "built" ].is_string() );
        EXPECT_TRUE( container_->runs.empty() );
    }

    TEST_F( ProgramRunnerTest, AGrantedBuildRunsContainedWithTheProjectTheProgramFoldersAHomeOfItsOwnAndNoNetwork )
    {
        runner();
        ask( "project.run_program" );
        ask( "project.grant_program", last( "program.grant_asked" )[ "identity" ].get<std::string>() );

        ASSERT_EQ( container_->runs.size(), 1u );

        const Mila::Agents::ContainedRun& run = container_->runs[ 0 ];
        const std::filesystem::path root = std::filesystem::canonical( root_ );

        EXPECT_EQ( run.command_line, "\"" + ( root_ / "build" / programName( "hello" ) ).string() + "\"" );
        ASSERT_EQ( run.folders.size(), 1u );
        EXPECT_EQ( run.folders[ 0 ].folder, root );
        EXPECT_EQ( run.folders[ 0 ].access, Mila::Agents::FolderAccess::ReadWrite );
        EXPECT_EQ( run.start_folder, root );
        EXPECT_FALSE( run.network );
        EXPECT_EQ( run.off_limits, std::vector<std::filesystem::path>{ root / ".mila" } );
        EXPECT_TRUE( std::filesystem::is_directory( root / ".mila" ) ) << "made before the program that could make it";
        EXPECT_EQ( run.program_folders, std::vector<std::filesystem::path>{ base_ / "Tools" } );
        EXPECT_EQ( run.environment, std::vector<std::string>{ "TOOL=1" } );
        EXPECT_FALSE( run.home.empty() );
        EXPECT_EQ( run.home, programsFolder( workspace_ ) / "p" ) << "apart from the commands' home";
        EXPECT_EQ( container_->titles[ 0 ], programName( "hello" ) );
        EXPECT_FALSE( last( "program.started" ).is_null() );
    }

    TEST_F( ProgramRunnerTest, TheGrantIsKeptInMilasWorkspaceAndNeverInTheProject )
    {
        runner();
        ask( "project.run_program" );
        ask( "project.grant_program", last( "program.grant_asked" )[ "identity" ].get<std::string>() );

        EXPECT_TRUE( std::filesystem::exists( projectsFolder( workspace_ ) / "p" / "granted-programs.json" ) );

        for ( const auto& entry : std::filesystem::recursive_directory_iterator( root_ ) )
        {
            EXPECT_EQ( entry.path().filename().string().find( "grant" ), std::string::npos ) << entry.path()
                << ": a grant in the project could arrive with a project from elsewhere";
        }
    }

    TEST_F( ProgramRunnerTest, TheSameBuildRunsAgainWithoutAsking )
    {
        runner();
        ask( "project.run_program" );
        ask( "project.grant_program", last( "program.grant_asked" )[ "identity" ].get<std::string>() );
        clearSent();

        ask( "project.run_program" );

        EXPECT_TRUE( last( "program.grant_asked" ).is_null() );
        EXPECT_EQ( container_->runs.size(), 2u );
    }

    // 2026-12-07: every build is a new program, warned of and granted again.
    TEST_F( ProgramRunnerTest, ARebuildIsAskedAboutAgain )
    {
        runner();
        ask( "project.run_program" );
        ask( "project.grant_program", last( "program.grant_asked" )[ "identity" ].get<std::string>() );
        makeProgram( "the second build" );
        clearSent();

        ask( "project.run_program" );

        EXPECT_FALSE( last( "program.grant_asked" ).is_null() );
        EXPECT_EQ( container_->runs.size(), 1u );
    }

    TEST_F( ProgramRunnerTest, ALibraryBesideTheProgramIsPartOfItsBuild )
    {
        const std::string before = identifyBuild( root_ / "build" / programName( "hello" ) )->identity;
        std::ofstream( root_ / "build" / libraryName( "helper" ), std::ios::binary ) << "a library";

        const std::optional<BuildIdentity> after = identifyBuild( root_ / "build" / programName( "hello" ) );

        ASSERT_TRUE( after.has_value() );
        EXPECT_NE( after->identity, before );
        EXPECT_EQ( after->libraries, std::vector<std::string>{ libraryName( "helper" ) } );
    }

    TEST_F( ProgramRunnerTest, AYesToABuildThatHasSinceChangedRunsNothing )
    {
        runner();
        ask( "project.run_program" );
        const std::string shown = last( "program.grant_asked" )[ "identity" ].get<std::string>();
        makeProgram( "built again while the card was open" );

        ask( "project.grant_program", shown );

        EXPECT_TRUE( container_->runs.empty() );
        EXPECT_FALSE( last( "error" ).is_null() );
        EXPECT_FALSE( std::filesystem::exists( projectsFolder( workspace_ ) / "p" / "granted-programs.json" ) );
    }

    TEST_F( ProgramRunnerTest, OnlyAProgramInsideTheProjectIsRunOrAskedAbout )
    {
        runner();
        std::ofstream( root_ / "notes.txt" ) << "not a program";

        for ( const char* path : { "notes.txt", "../outside.exe", "build/missing.exe", ".mila/x.exe" } )
        {
            clearSent();
            EXPECT_TRUE( runner_->handle( { { "type", "project.run_program" }, { "project", "p" }, { "path", path } } ) );
            EXPECT_TRUE( last( "program.grant_asked" ).is_null() ) << path;
            EXPECT_FALSE( last( "error" ).is_null() ) << path;
        }

        EXPECT_TRUE( container_->runs.empty() );
        EXPECT_FALSE( runner_->handle( { { "type", "project.tree" }, { "project", "p" } } ) );
    }

    TEST_F( ProgramRunnerTest, AProjectHeldToReadGivesTheProgramItsFolderToReadAlone )
    {
        runner( false );
        ask( "project.run_program" );
        ask( "project.grant_program", last( "program.grant_asked" )[ "identity" ].get<std::string>() );

        ASSERT_EQ( container_->runs.size(), 1u );
        EXPECT_EQ( container_->runs[ 0 ].folders[ 0 ].access, Mila::Agents::FolderAccess::Read );
        EXPECT_FALSE( std::filesystem::exists( root_ / ".mila" ) ) << "nothing is made in a project held to read";
    }

#if defined( __APPLE__ )
    // A bundle is a program with a window of its own, which a terminal cannot run (AssistantProjects.md 4.6.1, R2).
    TEST_F( ProgramRunnerTest, AnApplicationBundleIsRefusedInWordsAndNeverAskedAbout )
    {
        runner();
        std::filesystem::create_directories( root_ / "build" / "Hello.app" / "Contents" / "MacOS" );
        EXPECT_TRUE( runner_->handle( { { "type", "project.run_program" }, { "project", "p" }, { "path", "build/Hello.app" } } ) );

        EXPECT_TRUE( last( "program.grant_asked" ).is_null() );
        ASSERT_FALSE( last( "error" ).is_null() );
        EXPECT_NE( last( "error" )[ "text" ].get<std::string>().find( "Hello.app has a window of its own" ), std::string::npos );
        EXPECT_TRUE( container_->runs.empty() );
    }
#endif
#if defined( _WIN32 )
    // Windows alone tells a program with a window from a console one; elsewhere none runs beside Mila yet
    // (Apps/Assistant/AssistantWindowPrograms.md 8).

    // 2026-12-16: the grant per build names what a window program can do that a console one cannot.
    TEST_F( ProgramRunnerTest, AWindowProgramsSheetSaysItRunsBesideWithTheProjectReadOnlyBesideAConsoleProgramsSheet )
    {
        makeWindowProgram( "the first build" );
        runner();
        ask( "project.run_program", std::nullopt, "build/calc.exe" );

        const nlohmann::json window = last( "program.grant_asked" );

        ASSERT_FALSE( window.is_null() );
        EXPECT_EQ( window[ "window" ], true );
        EXPECT_EQ( window[ "writes_project" ], false ) << "whatever the project is held to";
        EXPECT_TRUE( last( "program.window_opened" ).is_null() );

        clearSent();
        ask( "project.run_program" );

        const nlohmann::json console = last( "program.grant_asked" );

        ASSERT_FALSE( console.is_null() );
        EXPECT_EQ( console[ "window" ], false );
        EXPECT_EQ( console[ "writes_project" ], true );
    }

    TEST_F( ProgramRunnerTest, AGrantedWindowProgramRunsBesideWithItsFoldersReadOnlyAndIsSaidAsItOpensAndCloses )
    {
        makeWindowProgram( "the first build" );
        runner();
        ask( "project.run_program", std::nullopt, "build/calc.exe" );
        ask( "project.grant_program", last( "program.grant_asked" )[ "identity" ].get<std::string>(), "build/calc.exe" );

        const nlohmann::json closed = waitFor( "program.window_closed" );

        ASSERT_FALSE( closed.is_null() );
        EXPECT_EQ( closed[ "project" ], "p" );
        EXPECT_EQ( closed[ "path" ], "build/calc.exe" );
        EXPECT_EQ( closed[ "name" ], "calc.exe" );
        EXPECT_FALSE( last( "program.window_opened" ).is_null() );
        EXPECT_TRUE( last( "program.started" ).is_null() ) << "said by the window runs, not as a console's start";
        EXPECT_TRUE( container_->runs.empty() ) << "never in a console";

        std::lock_guard lock( container_->beside_mutex );
        ASSERT_EQ( container_->besides.size(), 1u );
        EXPECT_EQ( container_->beside_titles[ 0 ], "calc.exe" );
        EXPECT_EQ( container_->besides[ 0 ].folders.at( 0 ).access, Mila::Agents::FolderAccess::Read );
        EXPECT_FALSE( container_->besides[ 0 ].network );
    }

    TEST_F( ProgramRunnerTest, AGrantKeptToRunInAConsoleDoesNotRunTheSameBuildBeside )
    {
        makeWindowProgram( "the first build" );
        runner();
        const std::string identity = identifyBuild( root_ / "build" / "calc.exe" )->identity;

        // As a grant kept before window programs ran: the same build, with no mark that it may run beside.
        std::filesystem::create_directories( projectsFolder( workspace_ ) / "p" );
        std::ofstream( projectsFolder( workspace_ ) / "p" / "granted-programs.json" )
            << nlohmann::json{ { "build/calc.exe", { { "identity", identity }, { "granted", "2026-12-01T00:00:00Z" } } } }.dump();

        ask( "project.run_program", std::nullopt, "build/calc.exe" );

        EXPECT_FALSE( last( "program.grant_asked" ).is_null() );
        EXPECT_TRUE( last( "program.window_opened" ).is_null() );

        ask( "project.grant_program", identity, "build/calc.exe" );
        ASSERT_FALSE( waitFor( "program.window_closed" ).is_null() );
        clearSent();

        ask( "project.run_program", std::nullopt, "build/calc.exe" );

        EXPECT_TRUE( last( "program.grant_asked" ).is_null() ) << "granted to run beside now";
        EXPECT_FALSE( waitFor( "program.window_closed" ).is_null() );
    }

    TEST_F( ProgramRunnerTest, ARebuiltWindowProgramIsAskedAboutAgain )
    {
        makeWindowProgram( "the first build" );
        runner();
        ask( "project.run_program", std::nullopt, "build/calc.exe" );
        ask( "project.grant_program", last( "program.grant_asked" )[ "identity" ].get<std::string>(), "build/calc.exe" );
        ASSERT_FALSE( waitFor( "program.window_closed" ).is_null() );
        makeWindowProgram( "the second build" );
        clearSent();

        ask( "project.run_program", std::nullopt, "build/calc.exe" );

        EXPECT_FALSE( last( "program.grant_asked" ).is_null() );
        EXPECT_TRUE( last( "program.window_opened" ).is_null() );
    }

    TEST_F( ProgramRunnerTest, AnEndIsAnsweredByTheWindowRunsAndNotByTheRunner )
    {
        makeWindowProgram( "the first build" );
        runner();

        EXPECT_TRUE( windows_->handle( { { "type", "program.end" }, { "run", 1 } } ) );
        EXPECT_FALSE( runner_->handle( { { "type", "program.end" }, { "run", 1 } } ) ) << "the window runs' to answer";
    }
#endif
}
