/**
 * @file ProgramRunner.cpp
 * @brief A project's program run only once its build is granted, the grant kept in Mila's workspace and asked again
 *        for a new build, and the run given the project, the program folders, a home of its own and no network
 *        (AssistantProjects.md 4.6.1, R1).
 */

#include <gtest/gtest.h>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

import nlohmann.json;
import Mila;
import Assistant.BuildIdentity;
import Assistant.ProgramRunner;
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

            mutable std::vector<Mila::Agents::ContainedRun> runs;
            mutable std::vector<std::string> titles;
        };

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

            ProgramRunner& runner( bool writable = true )
            {
                container_ = std::make_shared<RecordingContainer>();
                runner_ = std::make_unique<ProgramRunner>(
                    [this]( std::string_view type, nlohmann::ordered_json fields )
                    {
                        sent_.push_back( { std::string( type ), nlohmann::json::parse( fields.dump() ) } );
                    },
                    workspace_,
                    [this]() -> std::expected<ProgramRunner::Setup, std::string>
                    {
                        Mila::Agents::ProgramFolders programs;
                        programs.folders = { base_ / "Tools" };
                        programs.environment = { "TOOL=1" };

                        return ProgramRunner::Setup{ container_, programs };
                    } );
                runner_->setRoots( { { "p", { root_, writable } } } );

                return *runner_;
            }

            void ask( const char* type, std::optional<std::string> identity = std::nullopt )
            {
                nlohmann::json request = { { "type", type }, { "project", "p" }, { "path", "build/" + programName( "hello" ) } };

                if ( identity.has_value() )
                {
                    request[ "identity" ] = *identity;
                }

                EXPECT_TRUE( runner_->handle( request ) );
            }

            nlohmann::json last( std::string_view type ) const
            {
                for ( auto found = sent_.rbegin(); found != sent_.rend(); ++found )
                {
                    if ( found->first == type )
                    {
                        return found->second;
                    }
                }

                return nullptr;
            }

            std::filesystem::path base_;
            std::filesystem::path root_;
            std::filesystem::path workspace_;
            std::shared_ptr<RecordingContainer> container_;
            std::unique_ptr<ProgramRunner> runner_;
            std::vector<std::pair<std::string, nlohmann::json>> sent_;
        };
    }

    // Todd, 2026-12-07: "Running a Mila program is a harness grant. The user MUST be warned and a grant must be given."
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
        sent_.clear();

        ask( "project.run_program" );

        EXPECT_TRUE( last( "program.grant_asked" ).is_null() );
        EXPECT_EQ( container_->runs.size(), 2u );
    }

    // Todd, 2026-12-07: "Every built is a new app which retriggers the warnings and grants".
    TEST_F( ProgramRunnerTest, ARebuildIsAskedAboutAgain )
    {
        runner();
        ask( "project.run_program" );
        ask( "project.grant_program", last( "program.grant_asked" )[ "identity" ].get<std::string>() );
        makeProgram( "the second build" );
        sent_.clear();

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
            sent_.clear();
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
}
