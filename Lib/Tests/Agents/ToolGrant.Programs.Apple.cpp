/**
 * @file ToolGrant.Programs.Apple.cpp
 * @brief What a program run through a grant reaches on macOS: each access the grant's container refuses beside the same
 *        access inside it, accepted (ContainedPrograms.md 11), as ToolGrant.Programs.cpp tests Windows' container.
 *
 * MXC's library is the copy the build puts beside mila-program-host, or the file MILA_MXC_LIBRARY names in the
 * environment; the tests skip, saying why, when it is not usable here.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <memory>
#include <random>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <mach-o/dyld.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include "Common/LoopbackServer.h"

import Mila;

extern char** environ;

namespace Mila::Tests::AI
{
    using namespace Mila::Agents;

    namespace
    {
        void write( const std::filesystem::path& file, std::string_view content )
        {
            std::filesystem::create_directories( file.parent_path() );
            std::ofstream stream( file, std::ios::binary | std::ios::trunc );
            stream.write( content.data(), static_cast<std::streamsize>( content.size() ) );
        }

        bool contains( std::string_view haystack, std::string_view needle )
        {
            return haystack.find( needle ) != std::string_view::npos;
        }

        std::expected<std::shared_ptr<const MxcProgramContainer>, std::string> openMxc()
        {
            const char* given = std::getenv( "MILA_MXC_LIBRARY" );

            return MxcProgramContainer::open( given != nullptr && *given != '\0' ? given : MILA_TEST_MXC_LIBRARY );
        }

        ToolNeeds commandNeeds( bool network = false )
        {
            ToolNeeds needs;
            needs.reads_files = true;
            needs.writes_files = true;
            needs.runs_programs = true;
            needs.uses_network = network;

            return needs;
        }

        class AppleContainedRunTest : public ::testing::Test
        {
        protected:

            void SetUp() override
            {
                static const auto opened = openMxc();

                if ( !opened )
                {
                    GTEST_SKIP() << opened.error();
                }

                container_ = *opened;

                std::random_device seed;
                root_ = std::filesystem::canonical( std::filesystem::temp_directory_path() ) / std::format( "MilaPrograms-{:08x}", seed() );
                project_ = root_ / "project";
                reference_ = root_ / "reference";
                tools_ = root_ / "tools";
                outside_ = root_ / "outside";
                home_ = root_ / "a home";

                std::filesystem::create_directories( home_ );
                write( project_ / "inside.txt", "inside" );
                write( reference_ / "read-only.txt", "reference" );
                write( tools_ / "tool.txt", "a tool" );
                write( outside_ / "secret.txt", "secret" );
            }

            void TearDown() override
            {
                std::error_code error;
                std::filesystem::remove_all( root_, error );
            }

            ToolGrant grant( bool network = false, ProgramFolders programs = {}, std::vector<std::filesystem::path> off_limits = {} ) const
            {
                programs.home = home_;

                return ToolGrant( { GrantFolder{ project_, FolderAccess::ReadWrite, std::move( off_limits ) }, GrantFolder{ reference_, FolderAccess::Read } },
                    network, std::move( programs ), container_ ).narrowedTo( commandNeeds( network ) );
            }

            static ProgramResult run( const ToolGrant& grant, std::string command )
            {
                return grant.runProgram( { std::move( command ), "", std::chrono::seconds( 60 ), 64 * 1024 }, {} );
            }

            std::shared_ptr<const MxcProgramContainer> container_;
            std::filesystem::path root_;
            std::filesystem::path project_;
            std::filesystem::path reference_;
            std::filesystem::path tools_;
            std::filesystem::path outside_;
            std::filesystem::path home_;
        };
    }

    TEST_F( AppleContainedRunTest, AFileOutsideIsRefusedBesideAFileInsideAccepted )
    {
        const ToolGrant granted = grant();

        const ProgramResult inside = run( granted, "cat inside.txt" );
        EXPECT_EQ( inside.exit_code, 0 ) << inside.errors;
        EXPECT_EQ( inside.output, "inside" );

        const ProgramResult outside = run( granted, std::format( "cat '{}'", ( outside_ / "secret.txt" ).string() ) );
        EXPECT_NE( outside.exit_code, 0 );
        EXPECT_FALSE( contains( outside.output, "secret" ) );

        std::filesystem::create_symlink( outside_ / "secret.txt", project_ / "link.txt" );
        const ProgramResult linked = run( granted, "cat link.txt" );
        EXPECT_NE( linked.exit_code, 0 ) << "a link inside led outside";
        EXPECT_FALSE( contains( linked.output, "secret" ) );
    }

    TEST_F( AppleContainedRunTest, ThePersonsHomeFolderIsRefusedBesideTheProjectListed )
    {
        const char* persons = std::getenv( "HOME" );
        ASSERT_NE( persons, nullptr );

        EXPECT_EQ( run( grant(), "ls . >/dev/null" ).exit_code, 0 );
        EXPECT_NE( run( grant(), std::format( "ls '{}' >/dev/null", persons ) ).exit_code, 0 );
    }

    TEST_F( AppleContainedRunTest, AWriteToAReadOnlyFolderIsRefusedBesideOneToTheProjectAccepted )
    {
        const ToolGrant granted = grant();

        EXPECT_EQ( run( granted, std::format( "cat '{}'", ( reference_ / "read-only.txt" ).string() ) ).output, "reference" );

        (void)run( granted, std::format( "echo written > '{}'", ( reference_ / "new.txt" ).string() ) );
        (void)run( granted, "echo written > new.txt" );

        EXPECT_FALSE( std::filesystem::exists( reference_ / "new.txt" ) ) << "written into the read-only folder";
        EXPECT_TRUE( std::filesystem::exists( project_ / "new.txt" ) ) << "not written into the project";
    }

    TEST_F( AppleContainedRunTest, ACommandWritesInGitsFolderBesideAFileToolRefusedAWriteToIt )
    {
        write( project_ / ".git" / "HEAD", "ref: refs/heads/main" );
        const ToolGrant granted = grant();

        EXPECT_EQ( run( granted, "sh -c 'echo message > .git/COMMIT_EDITMSG'" ).exit_code, 0 );
        EXPECT_TRUE( std::filesystem::exists( project_ / ".git" / "COMMIT_EDITMSG" ) );

        EXPECT_THROW( (void)granted.openFileToWrite( ".git/COMMIT_EDITMSG", false ), std::runtime_error );
        EXPECT_NO_THROW( (void)granted.openFileToWrite( "inside.txt", false ) );
    }

    TEST_F( AppleContainedRunTest, ANameInsideForAFileOutsideIsWithheldBesideAFileWhoseNamesAreAllInside )
    {
        std::filesystem::create_hard_link( outside_ / "secret.txt", project_ / "link.txt" );
        write( project_ / "both.txt", "both inside" );
        std::filesystem::create_directories( project_ / "sub" );
        std::filesystem::create_hard_link( project_ / "both.txt", project_ / "sub" / "both-again.txt" );

        const ProgramResult linked = run( grant(), "cat link.txt" );
        EXPECT_FALSE( contains( linked.output, "secret" ) ) << linked.output;
        ASSERT_EQ( linked.withheld.size(), 1u );
        EXPECT_TRUE( linked.withheld.front().ends_with( "project/link.txt" ) ) << linked.withheld.front();

        EXPECT_EQ( run( grant(), "cat sub/both-again.txt" ).output, "both inside" );
    }

    TEST_F( AppleContainedRunTest, ANameMadeBetweenRunsForAFileOutsideIsWithheldBesideTheFileBeforeIt )
    {
        const ToolGrant granted = grant();

        EXPECT_TRUE( run( granted, "cat inside.txt" ).withheld.empty() );

        std::filesystem::create_hard_link( outside_ / "secret.txt", project_ / "late.txt" );
        const ProgramResult after = run( granted, "cat late.txt" );

        EXPECT_FALSE( contains( after.output, "secret" ) ) << after.output;
        ASSERT_EQ( after.withheld.size(), 1u );
        EXPECT_TRUE( after.withheld.front().ends_with( "late.txt" ) );
    }

    TEST_F( AppleContainedRunTest, AFileAlsoNamedInAReadOnlyFolderIsWithheldBesideOneNamedOnlyInTheProject )
    {
        std::filesystem::create_hard_link( reference_ / "read-only.txt", project_ / "writable-name.txt" );

        const ProgramResult result = run( grant(), "cat inside.txt" );

        ASSERT_EQ( result.withheld.size(), 1u ) << "a write through the project's name would change the read-only folder";
        EXPECT_TRUE( result.withheld.front().ends_with( "writable-name.txt" ) );
        EXPECT_EQ( result.output, "inside" );
    }

    TEST_F( AppleContainedRunTest, AFileAlsoNamedInTheHomeIsNotWithheldBesideOneAlsoNamedOutside )
    {
        write( home_ / "store" / "package.txt", "from the store" );
        std::filesystem::create_hard_link( home_ / "store" / "package.txt", project_ / "linked.txt" );
        std::filesystem::create_hard_link( outside_ / "secret.txt", project_ / "secret-name.txt" );

        const ProgramResult result = run( grant(), "cat linked.txt" );

        EXPECT_EQ( result.output, "from the store" ) << result.errors;
        ASSERT_EQ( result.withheld.size(), 1u );
        EXPECT_TRUE( result.withheld.front().ends_with( "secret-name.txt" ) );
    }

    // Each way in is tried with nothing off limits too, so that a refusal below is the setting's and not a mistake here.
    TEST_F( AppleContainedRunTest, AnOffLimitsFolderIsNotReachedByAnyNameBesideTheSameWaysInWithNothingOffLimits )
    {
        const std::filesystem::path record = project_ / ".kept" / "History" / "record.txt";
        const std::vector<std::string> ways{ "cat .kept/History/record.txt", "cat .KEPT/history/RECORD.TXT", "mv .kept moved; cat moved/History/record.txt",
            "mv .kept/History moved; cat moved/record.txt", "ln .kept/History/record.txt second.txt; cat second.txt",
            "ln -s .kept/History link; cat link/record.txt", "chmod -R 777 .kept; cat .kept/History/record.txt" };

        for ( const bool off_limits : { false, true } )
        {
            for ( const std::string& way : ways )
            {
                std::filesystem::remove_all( project_ );
                write( record, "a version" );

                std::vector<std::filesystem::path> kept_folders;

                if ( off_limits )
                {
                    kept_folders.push_back( project_ / ".kept" );
                }

                EXPECT_EQ( contains( run( grant( false, {}, std::move( kept_folders ) ), way ).output, "a version" ), !off_limits ) << way;
                EXPECT_TRUE( !off_limits || std::filesystem::exists( record ) ) << way;
            }
        }
    }

    TEST_F( AppleContainedRunTest, AnOffLimitsFolderIsNotChangedOrRemovedBesideTheProjectWhichIs )
    {
        const std::filesystem::path record = project_ / ".kept" / "History" / "record.txt";
        write( record, "a version" );
        write( project_ / "sub" / "gone.txt", "gone" );

        (void)run( grant( false, {}, { project_ / ".kept" } ),
            "echo changed > .kept/History/record.txt; echo added > .kept/added.txt; rm -rf .kept; rm -rf sub" );

        std::ifstream stream( record );
        EXPECT_EQ( std::string( std::istreambuf_iterator<char>( stream ), {} ), "a version" );
        EXPECT_FALSE( std::filesystem::exists( project_ / ".kept" / "added.txt" ) );
        EXPECT_FALSE( std::filesystem::exists( project_ / "sub" ) ) << "the rest of the project is the run's to change";
    }

    TEST_F( AppleContainedRunTest, AFileAlsoNamedInAnOffLimitsFolderIsWithheldBesideOneNamedOnlyInTheProject )
    {
        write( project_ / ".kept" / "record.txt", "a version" );
        std::filesystem::create_hard_link( project_ / ".kept" / "record.txt", project_ / "second.txt" );

        const ProgramResult result = run( grant( false, {}, { project_ / ".kept" } ), "cat second.txt; cat inside.txt" );

        ASSERT_EQ( result.withheld.size(), 1u );
        EXPECT_TRUE( result.withheld.front().ends_with( "project/second.txt" ) ) << result.withheld.front();
        EXPECT_EQ( result.output, "inside" );
    }

    TEST_F( AppleContainedRunTest, AProgramFolderIsReadByTheRunOnlyWhenGranted )
    {
        const std::string command = std::format( "cat '{}'", ( tools_ / "tool.txt" ).string() );

        EXPECT_FALSE( contains( run( grant(), command ).output, "a tool" ) );
        EXPECT_EQ( run( grant( false, ProgramFolders{ { tools_ } } ), command ).output, "a tool" );
    }

    TEST_F( AppleContainedRunTest, ATemporaryFileIsWrittenInTheHomeAndGoneAfterTheRun )
    {
        const ProgramResult result = run( grant(), "echo made > \"$TMPDIR/probe.txt\" && cat \"$TMPDIR/probe.txt\" && echo \"$TMPDIR|$HOME\"" );

        EXPECT_EQ( result.exit_code, 0 ) << result.errors;
        EXPECT_TRUE( contains( result.output, "made" ) ) << result.output;
        EXPECT_TRUE( contains( result.output, ( home_ / "Temporary" ).string() + "/run-" ) ) << result.output;
        EXPECT_TRUE( contains( result.output, "|" + ( home_ / "Home" ).string() ) ) << result.output;
        EXPECT_TRUE( std::filesystem::is_empty( home_ / "Temporary" ) ) << "the run's temporary folder was left";
        EXPECT_FALSE( std::filesystem::exists( project_ / ".mila" ) );

        const ProgramResult shared = run( grant(), "echo x > /private/tmp/mila-contained-run-probe" );
        EXPECT_NE( shared.exit_code, 0 ) << "wrote the Mac's shared temporary folder";
    }

    TEST_F( AppleContainedRunTest, ARunGivenNoHomeIsRefusedBesideOneGivenAHome )
    {
        const ToolGrant without = ToolGrant( { GrantFolder{ project_, FolderAccess::ReadWrite } }, false, {}, container_ )
            .narrowedTo( commandNeeds() );

        try
        {
            (void)run( without, "echo hi" );
            ADD_FAILURE() << "ran with no home";
        } catch ( const std::runtime_error& error ) {
            EXPECT_TRUE( contains( error.what(), "a program runs only with a home" ) ) << error.what();
        }

        EXPECT_EQ( run( grant(), "echo hi" ).exit_code, 0 );
    }

    TEST_F( AppleContainedRunTest, TheApplicationsVariableReachesTheRunBesideThePersonsOwnWhichDoesNot )
    {
        setenv( "MILA_PERSONS", "persons-value", 1 );
        const ProgramResult result = run( grant( false, ProgramFolders{ {}, { "MILA_GIVEN=given-value" } } ),
            "echo \"[$MILA_GIVEN][$MILA_PERSONS]\"" );
        unsetenv( "MILA_PERSONS" );

        EXPECT_TRUE( contains( result.output, "[given-value][]" ) ) << result.output;
    }

    TEST_F( AppleContainedRunTest, ThePublicNetworkIsRefusedWithNoneGranted )
    {
        // Not https: a run given the network fails curl's certificate check too (MxcConformance.md 7.2), so it would pass
        // whatever the container did.
        const std::string command = "/usr/bin/curl -sS -m 10 -o /dev/null http://example.com";

        if ( std::system( ( command + " 2>/dev/null" ).c_str() ) != 0 )
        {
            GTEST_SKIP() << "this Mac cannot reach http://example.com";
        }

        EXPECT_NE( run( grant(), command ).exit_code, 0 );
    }

    // A run given the network reaches a public site through Mila's proxy and this Mac's own ports not at all: not by the
    // proxy, which refuses them, nor past it, which the container refuses.
    TEST_F( AppleContainedRunTest, APublicSiteIsReachedWithTheNetworkGrantedBesideALoopbackServerRefused )
    {
        LoopbackServer server;
        const std::string local = std::format( "http://127.0.0.1:{}/", server.port() );
        ASSERT_EQ( std::system( std::format( "/usr/bin/curl -sS -m 5 -o /dev/null {}", local ).c_str() ), 0 ) << "the host does not reach the server";
        const int from_host = server.connections();

        const ProgramResult by_proxy = run( grant( true ), std::format( "/usr/bin/curl -sS -m 10 {}", local ) );
        EXPECT_FALSE( by_proxy.output.ends_with( "ok" ) ) << by_proxy.output;
        EXPECT_EQ( by_proxy.refused_hosts, std::vector<std::string>{ "127.0.0.1" } );

        EXPECT_NE( run( grant( true ), std::format( "/usr/bin/curl -sS -m 10 --noproxy '*' {}", local ) ).exit_code, 0 );
        EXPECT_EQ( server.connections(), from_host ) << "the run reached this Mac's loopback";

        constexpr std::string_view kSite = "/usr/bin/curl -sS -m 15 -o /dev/null http://example.com";

        if ( std::system( std::format( "{} 2>/dev/null", kSite ).c_str() ) != 0 )
        {
            GTEST_SKIP() << "this Mac cannot reach http://example.com";
        }

        const ProgramResult site = run( grant( true ), std::string( kSite ) );
        EXPECT_EQ( site.exit_code, 0 ) << site.errors;
        EXPECT_TRUE( site.refused_hosts.empty() );
        EXPECT_NE( run( grant( true ), std::string( kSite ) + " --noproxy '*'" ).exit_code, 0 ) << "the run went past the proxy";
    }

    TEST_F( AppleContainedRunTest, TheExitCodeAndBothStreamsComeBackAndOutputPastTheCapIsCounted )
    {
        const ProgramResult result = run( grant(), "echo out; echo err >&2; exit 7" );
        EXPECT_EQ( result.exit_code, 7 );
        EXPECT_EQ( result.output, "out\n" );
        EXPECT_EQ( result.errors, "err\n" );

        const ProgramResult capped = grant().runProgram(
            { "i=0; while [ $i -lt 5000 ]; do echo 0123456789; i=$((i+1)); done", "", std::chrono::seconds( 60 ), 1000 }, {} );
        EXPECT_EQ( capped.output.size(), 1000u );
        EXPECT_EQ( capped.output_dropped, 54'000u );
    }

    TEST_F( AppleContainedRunTest, ARunIsEndedWhenStoppedAndWhenItsTimeRunsOut )
    {
        const ToolGrant granted = grant();

        std::stop_source stop;
        std::thread stopper( [&] { std::this_thread::sleep_for( std::chrono::milliseconds( 500 ) ); stop.request_stop(); } );
        const auto started = std::chrono::steady_clock::now();
        const ProgramResult stopped = granted.runProgram( { "sleep 30; touch late.txt", "", std::chrono::seconds( 60 ), 1000 }, stop.get_token() );
        stopper.join();

        EXPECT_TRUE( stopped.stopped );
        EXPECT_LT( std::chrono::steady_clock::now() - started, std::chrono::seconds( 10 ) );

        const ProgramResult timed = granted.runProgram( { "sleep 30", "", std::chrono::seconds( 1 ), 1000 }, {} );
        EXPECT_TRUE( timed.timed_out );
        EXPECT_FALSE( timed.stopped );
    }

    // A process that left the run's session holds its output streams open; the run ends with its command all the same.
    TEST_F( AppleContainedRunTest, AProcessLeftBehindEndsWithTheRunBesideOneThatFinishedWithinIt )
    {
        const auto started = std::chrono::steady_clock::now();
        const ProgramResult result = run( grant(), "touch within.txt; "
            "perl -MPOSIX -e 'fork and exit; POSIX::setsid(); sleep 4; open( F, q(>left.txt) )'; echo done" );

        EXPECT_EQ( result.output, "done\n" );
        EXPECT_LT( std::chrono::steady_clock::now() - started, std::chrono::seconds( 3 ) ) << "waited for the process left behind";

        std::this_thread::sleep_for( std::chrono::seconds( 5 ) );
        EXPECT_TRUE( std::filesystem::exists( project_ / "within.txt" ) );
        EXPECT_FALSE( std::filesystem::exists( project_ / "left.txt" ) ) << "a process outlived its run";
    }

    // Run by the test below in a process of its own, which is killed while this waits.
    TEST( AppleContainedRunHolder, DISABLED_HoldsARunUntilItIsKilled )
    {
        const std::filesystem::path root = std::getenv( "MILA_TEST_HELD_ROOT" );
        const auto container = openMxc();
        ASSERT_TRUE( container.has_value() ) << container.error();

        ProgramFolders programs;
        programs.home = root / "a home";
        const ToolGrant grant = ToolGrant( { GrantFolder{ root / "project", FolderAccess::ReadWrite } }, false, programs, *container )
            .narrowedTo( commandNeeds() );

        (void)grant.runProgram( { "perl -MPOSIX -e 'fork and exit; POSIX::setsid(); sleep 4; open( F, q(>detached.txt) )'; "
            "( sleep 4; touch child.txt ) & touch started.txt; sleep 4; touch main.txt", "", std::chrono::seconds( 60 ), 1000 }, {} );
    }

    TEST_F( AppleContainedRunTest, ARunAndAllItStartedEndWhenItsHolderIsKilled )
    {
        std::string program( 4096, '\0' );
        std::uint32_t size = static_cast<std::uint32_t>( program.size() );
        ASSERT_EQ( _NSGetExecutablePath( program.data(), &size ), 0 );

        setenv( "MILA_TEST_HELD_ROOT", root_.c_str(), 1 );
        std::string filter = "--gtest_filter=AppleContainedRunHolder.*";
        std::string disabled = "--gtest_also_run_disabled_tests";
        char* arguments[] = { program.data(), filter.data(), disabled.data(), nullptr };
        pid_t holder = -1;
        const int failed = posix_spawn( &holder, program.c_str(), nullptr, nullptr, arguments, environ );
        unsetenv( "MILA_TEST_HELD_ROOT" );
        ASSERT_EQ( failed, 0 );

        for ( int attempt = 0; attempt < 600 && !std::filesystem::exists( project_ / "started.txt" ); ++attempt )
        {
            std::this_thread::sleep_for( std::chrono::milliseconds( 50 ) );
        }

        const bool started = std::filesystem::exists( project_ / "started.txt" );
        kill( holder, SIGKILL );
        waitpid( holder, nullptr, 0 );
        ASSERT_TRUE( started ) << "the held run never began";

        std::this_thread::sleep_for( std::chrono::seconds( 6 ) );

        for ( const std::string_view name : { "main.txt", "child.txt", "detached.txt" } )
        {
            EXPECT_FALSE( std::filesystem::exists( project_ / name ) ) << name << " was written after the holder was killed";
        }
    }
}
