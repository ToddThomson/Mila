/**
 * @file GitStatus.cpp
 * @brief The person's git status read from `git status --porcelain=v2 -z`, and the run that reads it held as a command
 *        is: the root to read only, no network, a home of Mila's (AssistantProjects.md 4.1).
 */

#include <gtest/gtest.h>
#include <chrono>
#include <condition_variable>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

import nlohmann.json;
import Mila;
import Assistant.GitStatus;
import Assistant.ProgramRunSetup;

namespace Mila::Tests::Apps::Assistant
{
    using namespace Mila::Assistant;
    using namespace std::string_literals;

    namespace
    {
        /// Answers every run with the output it was given, and keeps what it was asked to run.
        class CannedContainer final : public Mila::Agents::ProgramContainer
        {
        public:

            explicit CannedContainer( std::string output, std::int32_t exit_code = 0 )
                : output_( std::move( output ) ), exit_code_( exit_code )
            {
            }

            Mila::Agents::ProgramResult run( const Mila::Agents::ContainedRun& run, std::stop_token ) const override
            {
                runs.push_back( run );

                Mila::Agents::ProgramResult result;
                result.exit_code = exit_code_;
                result.output = output_;
                result.errors = exit_code_ == 0 ? "" : "fatal: something went wrong\nmore";

                return result;
            }

            mutable std::vector<Mila::Agents::ContainedRun> runs;

        private:

            std::string output_;
            std::int32_t exit_code_;
        };

        std::string gitName()
        {
#if defined( _WIN32 )
            return "git.exe";
#else
            return "git";
#endif
        }

        class GitStatusReaderTest : public ::testing::Test
        {
        protected:

            void SetUp() override
            {
                static int counter = 0;
                base_ = std::filesystem::temp_directory_path() / std::format( "mila_git_status_test_{}", counter++ );
                std::filesystem::remove_all( base_ );
                root_ = base_ / "Project";
                workspace_ = base_ / "Workspace";
                tools_ = base_ / "Tools";
                std::filesystem::create_directories( root_ / ".git" );
                std::filesystem::create_directories( workspace_ );
                std::filesystem::create_directories( tools_ );
                std::ofstream( tools_ / gitName() ) << "git";
            }

            void TearDown() override
            {
                reader_.reset();

                std::error_code ignored;
                std::filesystem::remove_all( base_, ignored );
            }

            GitStatusReader& reader( std::shared_ptr<CannedContainer> container )
            {
                container_ = std::move( container );
                reader_ = std::make_unique<GitStatusReader>(
                    [this]( std::string_view type, nlohmann::ordered_json fields )
                    {
                        std::lock_guard<std::mutex> lock( mutex_ );
                        sent_.push_back( { std::string( type ), nlohmann::json::parse( fields.dump() ) } );
                        said_.notify_all();
                    },
                    workspace_,
                    [this]() -> std::expected<ProgramRunSetup, std::string>
                    {
                        Mila::Agents::ProgramFolders programs;
                        programs.folders = { tools_ };
                        programs.environment = { "TOOL=1" };

                        return ProgramRunSetup{ container_, programs };
                    } );
                reader_->setRoots( { { "p", { root_, true } } } );

                return *reader_;
            }

            /// The status said for the project, waited for on the reader's thread.
            nlohmann::json listed()
            {
                std::unique_lock<std::mutex> lock( mutex_ );
                const bool arrived = said_.wait_for( lock, std::chrono::seconds( 10 ), [this] { return !sent_.empty(); } );

                EXPECT_TRUE( arrived );

                if ( !arrived )
                {
                    return nlohmann::json::object();
                }

                EXPECT_EQ( sent_.front().first, "project.git_status_listed" );

                return sent_.front().second;
            }

            std::filesystem::path base_;
            std::filesystem::path root_;
            std::filesystem::path workspace_;
            std::filesystem::path tools_;
            std::shared_ptr<CannedContainer> container_;
            std::unique_ptr<GitStatusReader> reader_;
            std::mutex mutex_;
            std::condition_variable said_;
            std::vector<std::pair<std::string, nlohmann::json>> sent_;
        };
    }

    TEST( GitStatusParseTest, OrdinaryChangesAreModifiedAndAdditionsNew )
    {
        const std::string output =
            "1 .M N... 100644 100644 100644 aaaa bbbb src/main.cpp\0"s
            "1 M. N... 100644 100644 100644 aaaa bbbb CMakeLists.txt\0"s
            "1 A. N... 000000 100644 100644 0000 bbbb src/new.cpp\0"s
            "? notes/todo.txt\0"s;

        const auto files = parseGitStatus( output );

        ASSERT_EQ( files.size(), 4u );
        EXPECT_EQ( files.at( "src/main.cpp" ), "modified" );
        EXPECT_EQ( files.at( "CMakeLists.txt" ), "modified" );
        EXPECT_EQ( files.at( "src/new.cpp" ), "new" );
        EXPECT_EQ( files.at( "notes/todo.txt" ), "new" );
    }

    TEST( GitStatusParseTest, ARenameMarksItsNewNameAndSkipsItsOldOne )
    {
        const std::string output =
            "2 R. N... 100644 100644 100644 aaaa aaaa R100 src/renamed.cpp\0src/old.cpp\0"s
            "? after.txt\0"s;

        const auto files = parseGitStatus( output );

        ASSERT_EQ( files.size(), 2u );
        EXPECT_EQ( files.at( "src/renamed.cpp" ), "new" );
        EXPECT_EQ( files.at( "after.txt" ), "new" );
        EXPECT_FALSE( files.contains( "src/old.cpp" ) );
    }

    TEST( GitStatusParseTest, DeletedFilesHaveNoRowToMark )
    {
        const std::string output =
            "1 .D N... 100644 100644 000000 aaaa aaaa gone.cpp\0"s
            "1 D. N... 100644 000000 000000 aaaa 0000 staged-gone.cpp\0"s;

        EXPECT_TRUE( parseGitStatus( output ).empty() );
    }

    TEST( GitStatusParseTest, AnUnmergedFileIsModified )
    {
        const std::string output = "u UU N... 100644 100644 100644 100644 aaaa bbbb cccc conflict.cpp\0"s;

        EXPECT_EQ( parseGitStatus( output ).at( "conflict.cpp" ), "modified" );
    }

    TEST( GitStatusParseTest, NamesWithSpacesAreWhole )
    {
        const std::string output =
            "1 .M N... 100644 100644 100644 aaaa bbbb My Documents/a b.txt\0"s
            "? Another folder/c d.txt\0"s;

        const auto files = parseGitStatus( output );

        EXPECT_EQ( files.at( "My Documents/a b.txt" ), "modified" );
        EXPECT_EQ( files.at( "Another folder/c d.txt" ), "new" );
    }

    TEST( GitStatusParseTest, HeadersIgnoredEntriesAndMilasFoldersAreNotMarked )
    {
        const std::string output =
            "# branch.oid abcdef\0"s
            "! build/\0"s
            "? .mila/History/HEAD\0"s
            "? .mila\0"s
            "? .milastone.txt\0"s;

        const auto files = parseGitStatus( output );

        ASSERT_EQ( files.size(), 1u );
        EXPECT_EQ( files.at( ".milastone.txt" ), "new" );
    }

    TEST( GitStatusParseTest, AnEntryCutShortIsDropped )
    {
        const std::string output =
            "? whole.txt\0"s
            "1 .M N... 100644 100644 100644 aaaa bbbb cut-sh"s;

        const auto files = parseGitStatus( output );

        ASSERT_EQ( files.size(), 1u );
        EXPECT_TRUE( files.contains( "whole.txt" ) );
    }

    TEST( GitStatusParseTest, ASubmoduleIsMarkedOnItsFolder )
    {
        const std::string output = "1 .M SC.. 160000 160000 160000 aaaa aaaa External/lib\0"s;

        EXPECT_EQ( parseGitStatus( output ).at( "External/lib" ), "modified" );
    }

    TEST_F( GitStatusReaderTest, ReadsTheRootReadOnlyWithNoNetworkAndSaysTheFiles )
    {
        std::filesystem::create_directories( root_ / ".mila" );
        GitStatusReader& status = reader( std::make_shared<CannedContainer>( "1 .M N... 100644 100644 100644 a b main.cpp\0? new.txt\0"s ) );

        EXPECT_TRUE( status.handle( { { "type", "project.git_status" }, { "project", "p" } } ) );

        const nlohmann::json message = listed();

        EXPECT_EQ( message[ "project" ], "p" );
        EXPECT_TRUE( message[ "repository" ].get<bool>() );
        EXPECT_TRUE( message[ "problem" ].is_null() );
        EXPECT_EQ( message[ "files" ][ "main.cpp" ], "modified" );
        EXPECT_EQ( message[ "files" ][ "new.txt" ], "new" );

        ASSERT_EQ( container_->runs.size(), 1u );
        const Mila::Agents::ContainedRun& run = container_->runs.front();

        // A writable project is still read only by git status, which changes nothing of the person's.
        ASSERT_EQ( run.folders.size(), 1u );
        EXPECT_EQ( run.folders.front().access, Mila::Agents::FolderAccess::Read );
        EXPECT_FALSE( run.network );
        EXPECT_EQ( run.off_limits, std::vector<std::filesystem::path>{ std::filesystem::canonical( root_ ) / ".mila" } );
        EXPECT_FALSE( run.home.empty() );
        EXPECT_EQ( run.program_folders, std::vector<std::filesystem::path>{ tools_ } );
        EXPECT_NE( run.command_line.find( "--no-optional-locks" ), std::string::npos );
        EXPECT_NE( run.command_line.find( "core.fsmonitor=false" ), std::string::npos );
        EXPECT_NE( run.command_line.find( "safe.directory=" ), std::string::npos );
        EXPECT_NE( run.command_line.find( "status --porcelain=v2 -z" ), std::string::npos );
    }

    TEST_F( GitStatusReaderTest, ARootThatIsNotARepositoryRunsNothing )
    {
        std::filesystem::remove_all( root_ / ".git" );
        GitStatusReader& status = reader( std::make_shared<CannedContainer>( "? x\0"s ) );

        status.handle( { { "type", "project.git_status" }, { "project", "p" } } );

        const nlohmann::json message = listed();

        EXPECT_FALSE( message[ "repository" ].get<bool>() );
        EXPECT_TRUE( message[ "files" ].empty() );
        EXPECT_TRUE( container_->runs.empty() );
    }

    TEST_F( GitStatusReaderTest, AFailedStatusSaysWhyAndMarksNothing )
    {
        GitStatusReader& status = reader( std::make_shared<CannedContainer>( "", 128 ) );

        status.handle( { { "type", "project.git_status" }, { "project", "p" } } );

        const nlohmann::json message = listed();

        EXPECT_TRUE( message[ "repository" ].get<bool>() );
        EXPECT_TRUE( message[ "files" ].empty() );
        EXPECT_EQ( message[ "problem" ], "Git could not read the project's status: fatal: something went wrong" );
    }

    TEST_F( GitStatusReaderTest, OtherRequestsAreNotItsOwn )
    {
        GitStatusReader& status = reader( std::make_shared<CannedContainer>( "" ) );

        EXPECT_FALSE( status.handle( { { "type", "project.tree" }, { "project", "p" } } ) );
    }
}
