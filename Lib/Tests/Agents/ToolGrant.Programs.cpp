/**
 * @file ToolGrant.Programs.cpp
 * @brief What a program run through a grant reaches: each access the grant's container refuses beside the same
 *        access inside it, accepted (ContainedPrograms.md 8, phase 2). Windows only, where a folder can be granted.
 *
 * The grant's own part -- what it hands its container, and to which tools -- is tested against a container that
 * records the run. The container's part runs MXC itself, loaded from the file MILA_MXC_LIBRARY names, in the
 * environment or else the build; those tests skip, saying why, when no file is named or it is not usable here.
 */

#include <winsock2.h>
#include <ws2tcpip.h>
#include <iphlpapi.h>
#include <gtest/gtest.h>
#include <array>
#include <chrono>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <random>
#include <ranges>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

import Mila;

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

        std::string text( const std::filesystem::path& path )
        {
            const std::u8string utf8 = path.u8string();

            return std::string( utf8.begin(), utf8.end() );
        }

        bool contains( std::string_view haystack, std::string_view needle )
        {
            return haystack.find( needle ) != std::string_view::npos;
        }

        /// A container that runs nothing and keeps what it was asked.
        class RecordingContainer final : public ProgramContainer
        {
        public:

            ProgramResult run( const ContainedRun& run, std::stop_token ) const override
            {
                last = run;
                ++runs;

                return ProgramResult{ 7 };
            }

            bool runsWindowPrograms() const noexcept override
            {
                return windows;
            }

            std::expected<ProgramResult, std::string> runBeside( const ContainedRun& run, std::string_view title,
                std::stop_token stop ) const override
            {
                if ( !windows )
                {
                    return ProgramContainer::runBeside( run, title, stop );
                }

                last_beside = run;
                last_title = std::string( title );

                return ProgramResult{ 0 };
            }

            mutable std::optional<ContainedRun> last;
            mutable int runs{ 0 };

            /// Whether it runs a program with a window, and the last it was asked to run beside the application.
            bool windows{ true };
            mutable std::optional<ContainedRun> last_beside;
            mutable std::string last_title;
        };

        class ToolGrantProgramsTest : public ::testing::Test
        {
        protected:

            void SetUp() override
            {
                std::random_device seed;
                root_ = std::filesystem::canonical( std::filesystem::temp_directory_path() ) / std::format( "MilaPrograms-{:08x}", seed() );
                project_ = root_ / "project";
                reference_ = root_ / "reference";
                tools_ = root_ / "tools";
                outside_ = root_ / "outside";
                home_ = root_ / "home";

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

            std::filesystem::path root_;
            std::filesystem::path project_;
            std::filesystem::path reference_;
            std::filesystem::path tools_;
            std::filesystem::path outside_;
            std::filesystem::path home_;
        };

        ToolNeeds commandNeeds()
        {
            ToolNeeds needs;
            needs.reads_files = true;
            needs.writes_files = true;
            needs.runs_programs = true;

            return needs;
        }
    }

    // ================================================================
    // What the grant hands its container
    // ================================================================

    TEST_F( ToolGrantProgramsTest, AGrantWithNoContainerRefusesBesideOneWithAContainerThatRuns )
    {
        const ToolGrant without( { GrantFolder{ project_, FolderAccess::ReadWrite } }, false );
        const auto container = std::make_shared<RecordingContainer>();
        const ToolGrant with( { GrantFolder{ project_, FolderAccess::ReadWrite } }, false, {}, container );

        EXPECT_FALSE( without.runsPrograms() );

        try
        {
            (void)without.runProgram( { "cmd.exe /c echo hi" }, {} );
            ADD_FAILURE() << "ran with no container";
        } catch ( const std::runtime_error& error ) {
            EXPECT_TRUE( contains( error.what(), "no way to run programs" ) ) << error.what();
        }

        EXPECT_EQ( with.runProgram( { "cmd.exe /c echo hi" }, {} ).exit_code, 7 );
        EXPECT_EQ( container->runs, 1 );
    }

    TEST_F( ToolGrantProgramsTest, TheContainerIsGivenOnlyToAToolThatRunsPrograms )
    {
        const auto container = std::make_shared<RecordingContainer>();
        const ToolGrant grant( { GrantFolder{ project_, FolderAccess::ReadWrite } }, false,
            ProgramFolders{ { tools_ }, { "INCLUDE=x" } }, container );

        ToolNeeds files;
        files.reads_files = true;
        files.writes_files = true;

        const ToolGrant file_tool = grant.narrowedTo( files );
        const ToolGrant command_tool = grant.narrowedTo( commandNeeds() );

        EXPECT_FALSE( file_tool.runsPrograms() );
        EXPECT_TRUE( file_tool.programFolders().empty() );
        EXPECT_TRUE( file_tool.programEnvironment().empty() );
        EXPECT_TRUE( command_tool.runsPrograms() );
        EXPECT_EQ( command_tool.programFolders().size(), 1u );
        EXPECT_EQ( command_tool.programEnvironment().size(), 1u );

        EXPECT_THROW( (void)file_tool.runProgram( { "cmd.exe /c echo hi" }, {} ), std::runtime_error );
        EXPECT_NO_THROW( (void)command_tool.runProgram( { "cmd.exe /c echo hi" }, {} ) );
    }

    // Decision 9: the program folders reach only the program.
    TEST_F( ToolGrantProgramsTest, NoFileToolReadsAProgramFolderBesideAFileInTheProject )
    {
        const ToolGrant grant( { GrantFolder{ project_, FolderAccess::ReadWrite } }, false, ProgramFolders{ { tools_ } },
            std::make_shared<RecordingContainer>() );

        try
        {
            (void)grant.openFile( text( tools_ / "tool.txt" ) );
            ADD_FAILURE() << "a file tool read a program folder";
        } catch ( const std::runtime_error& error ) {
            EXPECT_TRUE( contains( error.what(), "lies outside" ) ) << error.what();
        }

        EXPECT_NO_THROW( (void)grant.openFile( "inside.txt" ) );
    }

    // The home is the run's alone: a file tool never reaches it, and a tool that runs no programs is not given it.
    TEST_F( ToolGrantProgramsTest, TheHomeReachesOnlyTheRunByItsFinalPathBesideTheProjectAFileToolReaches )
    {
        write( home_ / "Home" / ".gitconfig", "[user]" );

        const auto container = std::make_shared<RecordingContainer>();
        ProgramFolders programs;
        programs.home = home_;
        const ToolGrant grant( { GrantFolder{ project_, FolderAccess::ReadWrite } }, false, std::move( programs ), container );

        ToolNeeds files;
        files.reads_files = true;
        files.writes_files = true;

        try
        {
            (void)grant.narrowedTo( files ).openFile( text( home_ / "Home" / ".gitconfig" ) );
            ADD_FAILURE() << "a file tool read the run's home";
        } catch ( const std::runtime_error& error ) {
            EXPECT_TRUE( contains( error.what(), "lies outside" ) ) << error.what();
        }

        EXPECT_NO_THROW( (void)grant.narrowedTo( files ).openFile( "inside.txt" ) );
        EXPECT_TRUE( grant.narrowedTo( files ).programHome().empty() );
        EXPECT_EQ( grant.narrowedTo( commandNeeds() ).programHome(), home_ );

        (void)grant.narrowedTo( commandNeeds() ).runProgram( { "cmd.exe /c echo hi" }, {} );

        ASSERT_TRUE( container->last.has_value() );
        EXPECT_TRUE( text( container->last->home ).starts_with( "\\\\?\\" ) ) << "a final path";
        EXPECT_TRUE( text( container->last->home ).ends_with( "\\home" ) ) << text( container->last->home );
    }

    TEST_F( ToolGrantProgramsTest, AHomeThatIsNotThereIsRefusedBesideOneThatIs )
    {
        const auto refusal = [&]( const std::filesystem::path& home ) -> std::string
            {
                try
                {
                    ProgramFolders programs;
                    programs.home = home;
                    (void)ToolGrant( { GrantFolder{ project_, FolderAccess::ReadWrite } }, false, std::move( programs ),
                        std::make_shared<RecordingContainer>() );
                } catch ( const std::invalid_argument& error ) {
                    return error.what();
                }

                return {};
            };

        EXPECT_TRUE( contains( refusal( root_ / "absent" ), "does not exist" ) );
        EXPECT_EQ( refusal( home_ ), "" );
    }

    TEST_F( ToolGrantProgramsTest, TheRunIsGivenFinalPathsAndTheGrantsOwnAccessAndNetwork )
    {
        const auto container = std::make_shared<RecordingContainer>();
        const ToolGrant grant( { GrantFolder{ project_, FolderAccess::ReadWrite }, GrantFolder{ reference_, FolderAccess::Read } },
            false, ProgramFolders{ { tools_ }, { "INCLUDE=C:\\include", "NODE_OPTIONS=--preserve-symlinks" } }, container );
        std::filesystem::create_directories( project_ / "sub" );

        ProgramRequest request{ "cmd.exe /c echo hi", "sub", std::chrono::seconds( 5 ), 100 };
        (void)grant.narrowedTo( commandNeeds() ).runProgram( request, {} );

        ASSERT_TRUE( container->last.has_value() );
        const ContainedRun& run = *container->last;

        EXPECT_EQ( run.command_line, "cmd.exe /c echo hi" );
        EXPECT_TRUE( text( run.start_folder ).ends_with( "project\\sub" ) ) << text( run.start_folder );
        ASSERT_EQ( run.folders.size(), 2u );
        EXPECT_EQ( run.folders[ 0 ].access, FolderAccess::ReadWrite );
        EXPECT_EQ( run.folders[ 1 ].access, FolderAccess::Read );
        EXPECT_TRUE( text( run.folders[ 0 ].folder ).starts_with( "\\\\?\\" ) ) << "a final path";
        EXPECT_EQ( run.program_folders.size(), 1u );
        EXPECT_EQ( run.environment, ( std::vector<std::string>{ "INCLUDE=C:\\include", "NODE_OPTIONS=--preserve-symlinks" } ) );
        EXPECT_FALSE( run.network );
        EXPECT_EQ( run.time, std::chrono::seconds( 5 ) );
        EXPECT_EQ( run.output_bytes, 100u );
    }

    TEST_F( ToolGrantProgramsTest, AVariableTheContainerWritesIsRefusedBesideOneOfTheApplicationsOwn )
    {
        const auto container = std::make_shared<RecordingContainer>();
        const auto refusal = [&]( std::string variable ) -> std::string
            {
                try
                {
                    (void)ToolGrant( { GrantFolder{ project_, FolderAccess::ReadWrite } }, false,
                        ProgramFolders{ {}, { std::move( variable ) } }, container );
                } catch ( const std::invalid_argument& error ) {
                    return error.what();
                }

                return {};
            };

        EXPECT_TRUE( contains( refusal( "PATH=C:\\elsewhere" ), "written by the container" ) );
        EXPECT_TRUE( contains( refusal( "path=C:\\elsewhere" ), "written by the container" ) ) << "case is ignored, as Windows ignores it";
        EXPECT_TRUE( contains( refusal( "LOCALAPPDATA=C:\\elsewhere" ), "written by the container" ) );
        EXPECT_TRUE( contains( refusal( "HOME=C:\\elsewhere" ), "written by the container" ) );
        EXPECT_TRUE( contains( refusal( "INCLUDE" ), "NAME=value" ) );
        EXPECT_TRUE( contains( refusal( "=value" ), "NAME=value" ) );
        EXPECT_EQ( refusal( "INCLUDE=C:\\include" ), "" );
    }

    TEST_F( ToolGrantProgramsTest, AnOffLimitsFolderReachesTheRunByItsFinalPathAndNoProgramStartsInIt )
    {
        write( project_ / ".kept" / "record.txt", "kept" );
        std::filesystem::create_directories( project_ / "sub" );

        const auto container = std::make_shared<RecordingContainer>();
        const ToolGrant grant( { GrantFolder{ project_, FolderAccess::ReadWrite, { project_ / ".kept" } } }, false, {}, container );
        const ToolGrant tool = grant.narrowedTo( commandNeeds() );

        (void)tool.runProgram( { "cmd.exe /c echo hi" }, {} );
        ASSERT_EQ( container->last->off_limits.size(), 1u );
        EXPECT_TRUE( text( container->last->off_limits[ 0 ] ).ends_with( "\\project\\.kept" ) ) << text( container->last->off_limits[ 0 ] );
        EXPECT_TRUE( text( container->last->off_limits[ 0 ] ).starts_with( "\\\\?\\" ) ) << "a final path";

        write( project_ / "calc.exe", "program" );
        (void)tool.runWindowProgram( "calc.exe", {} );
        EXPECT_EQ( container->last_beside->off_limits, container->last->off_limits );

        EXPECT_THROW( (void)tool.runProgram( { "cmd.exe /c echo hi", ".kept" }, {} ), std::runtime_error );
        EXPECT_NO_THROW( (void)tool.runProgram( { "cmd.exe /c echo hi", "sub" }, {} ) );

        write( project_ / ".kept" / "calc.exe", "program" );
        EXPECT_THROW( (void)tool.runWindowProgram( ".kept/calc.exe", {} ), std::runtime_error );
    }

    // A program that may write a folder can rename one within it, and reach what was denied by the new name.
    TEST_F( ToolGrantProgramsTest, AnOffLimitsFolderDeeperThanTheGrantedOneIsRefusedBesideOneDirectlyInIt )
    {
        for ( const char* name : { ".kept", "sub/.kept", "other" } )
        {
            std::filesystem::create_directories( project_ / name );
        }

        std::filesystem::create_directories( outside_ / ".kept" );

        const auto refusal = [&]( const std::filesystem::path& folder, std::vector<GrantFolder> folders ) -> std::string
            {
                try
                {
                    folders.front().off_limits = { folder };
                    (void)ToolGrant( std::move( folders ), false );
                } catch ( const std::invalid_argument& error ) {
                    return error.what();
                }

                return {};
            };

        const GrantFolder project{ project_, FolderAccess::ReadWrite };
        const GrantFolder sub{ project_ / "sub", FolderAccess::ReadWrite };

        EXPECT_EQ( refusal( project_ / ".kept", { project } ), "" );
        EXPECT_EQ( refusal( project_ / "sub" / ".kept", { sub } ), "" );
        EXPECT_TRUE( contains( refusal( project_ / "sub" / ".kept", { project } ), "directly inside" ) );
        EXPECT_TRUE( contains( refusal( project_ / "sub" / ".kept", { sub, project } ), "directly inside" ) ) << "the wider grant can rename sub";
        EXPECT_TRUE( contains( refusal( project_, { project } ), "directly inside" ) );
        EXPECT_TRUE( contains( refusal( outside_ / ".kept", { project } ), "directly inside" ) );
        EXPECT_TRUE( contains( refusal( project_ / "absent", { project } ), "does not exist" ) );
    }

    TEST_F( ToolGrantProgramsTest, AStartFolderOutsideIsRefusedBesideOneInside )
    {
        const ToolGrant grant( { GrantFolder{ project_, FolderAccess::ReadWrite } }, false, {}, std::make_shared<RecordingContainer>() );

        try
        {
            (void)grant.runProgram( { "cmd.exe /c echo hi", text( outside_ ) }, {} );
            ADD_FAILURE() << "started outside";
        } catch ( const std::runtime_error& error ) {
            EXPECT_TRUE( contains( error.what(), "lies outside" ) ) << error.what();
        }

        EXPECT_NO_THROW( (void)grant.runProgram( { "cmd.exe /c echo hi", text( project_ ) }, {} ) );
    }

    TEST_F( ToolGrantProgramsTest, AToolThatReadsButDoesNotWriteRunsWithItsFoldersReadOnly )
    {
        const auto container = std::make_shared<RecordingContainer>();
        const ToolGrant grant( { GrantFolder{ project_, FolderAccess::ReadWrite } }, false, {}, container );

        ToolNeeds reads;
        reads.reads_files = true;
        reads.runs_programs = true;

        (void)grant.narrowedTo( reads ).runProgram( { "cmd.exe /c echo hi" }, {} );

        ASSERT_TRUE( container->last.has_value() );
        EXPECT_EQ( container->last->folders.at( 0 ).access, FolderAccess::Read );
    }

    // ================================================================
    // A program with a window, run beside the application (Apps/Assistant/AssistantWindowPrograms.md 5)
    // ================================================================

    TEST_F( ToolGrantProgramsTest, AWindowProgramIsRefusedWithNoContainerBesideOneRunWithItsFinalPathAndItsFoldersReadOnly )
    {
        write( project_ / "build" / "calc.exe", "MZ" );
        const ToolGrant without( { GrantFolder{ project_, FolderAccess::ReadWrite } }, false );
        const auto container = std::make_shared<RecordingContainer>();
        const ToolGrant with( { GrantFolder{ project_, FolderAccess::ReadWrite }, GrantFolder{ reference_, FolderAccess::Read } },
            false, ProgramFolders{ { tools_ }, {}, home_ }, container );

        EXPECT_FALSE( without.runsWindowPrograms() );

        try
        {
            (void)without.runWindowProgram( "build/calc.exe", {} );
            ADD_FAILURE() << "ran with no container";
        } catch ( const std::runtime_error& error ) {
            EXPECT_TRUE( contains( error.what(), "no way to run programs" ) ) << error.what();
        }

        EXPECT_TRUE( with.runsWindowPrograms() );
        (void)with.runWindowProgram( "build/calc.exe", {} );

        ASSERT_TRUE( container->last_beside.has_value() );
        const ContainedRun& run = *container->last_beside;

        EXPECT_TRUE( run.command_line.starts_with( "\"\\\\?\\" ) ) << run.command_line << ": a final path, quoted";
        EXPECT_TRUE( run.command_line.ends_with( "\\build\\calc.exe\"" ) ) << run.command_line;
        EXPECT_TRUE( text( run.start_folder ).ends_with( "\\build" ) ) << text( run.start_folder );
        EXPECT_EQ( container->last_title, "calc.exe" );
        EXPECT_FALSE( run.network );
        EXPECT_TRUE( text( run.home ).ends_with( "\\home" ) ) << text( run.home );
        ASSERT_EQ( run.program_folders.size(), 1u );
        EXPECT_TRUE( text( run.program_folders[ 0 ] ).ends_with( "\\tools" ) ) << text( run.program_folders[ 0 ] );
        ASSERT_EQ( run.folders.size(), 2u );

        for ( const GrantFolder& folder : run.folders )
        {
            EXPECT_EQ( folder.access, FolderAccess::Read ) << text( folder.folder ) << ": a window program writes only its scratch folder";
        }

        EXPECT_EQ( container->runs, 0 ) << "run beside, never as a command";
    }

    // 2026-12-19: a Python program with a window runs beside Mila too, through Python's own pythonw.
    TEST_F( ToolGrantProgramsTest, AScriptRunsThroughAnInterpreterInTheProgramFoldersBesideOneOutsideWhichIsRefused )
    {
        write( project_ / "calculator.py", "import tkinter" );
        write( tools_ / "pythonw.exe", "MZ" );
        write( outside_ / "pythonw.exe", "MZ" );
        const auto container = std::make_shared<RecordingContainer>();
        const ToolGrant grant( { GrantFolder{ project_, FolderAccess::ReadWrite } }, false, ProgramFolders{ { tools_ }, {}, home_ }, container );

        try
        {
            (void)grant.runWindowProgram( "calculator.py", {}, outside_ / "pythonw.exe" );
            ADD_FAILURE() << "ran an interpreter the grant was not given";
        } catch ( const std::runtime_error& error ) {
            EXPECT_TRUE( contains( error.what(), "not among the programs this tool was given" ) ) << error.what();
        }

        EXPECT_FALSE( container->last_beside.has_value() );

        (void)grant.runWindowProgram( "calculator.py", {}, tools_ / "pythonw.exe" );

        ASSERT_TRUE( container->last_beside.has_value() );
        const ContainedRun& run = *container->last_beside;

        EXPECT_TRUE( run.command_line.starts_with( "\"\\\\?\\" ) ) << run.command_line;
        EXPECT_TRUE( contains( run.command_line, "\\tools\\pythonw.exe\" \"" ) ) << run.command_line << ": the interpreter, then the script";
        EXPECT_TRUE( run.command_line.ends_with( "\\calculator.py\"" ) ) << run.command_line;
        EXPECT_EQ( container->last_title, "calculator.py" );
    }

    TEST_F( ToolGrantProgramsTest, AWindowProgramOutsideTheGrantIsRefusedBesideOneInside )
    {
        write( outside_ / "calc.exe", "MZ" );
        write( project_ / "calc.exe", "MZ" );
        const auto container = std::make_shared<RecordingContainer>();
        const ToolGrant grant( { GrantFolder{ project_, FolderAccess::ReadWrite } }, false, {}, container );

        EXPECT_ANY_THROW( (void)grant.runWindowProgram( text( outside_ / "calc.exe" ), {} ) );
        EXPECT_FALSE( container->last_beside.has_value() );

        EXPECT_NO_THROW( (void)grant.runWindowProgram( "calc.exe", {} ) );
        EXPECT_TRUE( container->last_beside.has_value() );
    }

    TEST_F( ToolGrantProgramsTest, AContainerThatRunsNoWindowProgramIsRefusedInWordsBesideOneThatDoes )
    {
        write( project_ / "calc.exe", "MZ" );
        const auto container = std::make_shared<RecordingContainer>();
        container->windows = false;
        const ToolGrant grant( { GrantFolder{ project_, FolderAccess::ReadWrite } }, false, {}, container );

        EXPECT_FALSE( grant.runsWindowPrograms() );

        try
        {
            (void)grant.runWindowProgram( "calc.exe", {} );
            ADD_FAILURE() << "ran beside with a container that cannot";
        } catch ( const std::runtime_error& error ) {
            EXPECT_TRUE( contains( error.what(), "cannot run a program with a window yet" ) ) << error.what();
        }

        container->windows = true;

        EXPECT_NO_THROW( (void)grant.runWindowProgram( "calc.exe", {} ) );
    }

    // ================================================================
    // What the container holds the run to: MXC itself
    // ================================================================

    namespace
    {
        std::shared_ptr<const MxcProgramContainer> openMxc( std::string& why_not )
        {
            static const auto opened = []() -> std::expected<std::shared_ptr<const MxcProgramContainer>, std::string>
                {
                    // The environment overrides what the build was configured with.
                    const char* given = std::getenv( "MILA_MXC_LIBRARY" );
                    const std::string_view path = given != nullptr && *given != '\0' ? std::string_view( given ) : std::string_view( MILA_TEST_MXC_LIBRARY );

                    // Never opened empty: the absent build's open says why whatever it is given, but MXC's own
                    // resolves the path and throws on an empty one.
                    if ( path.empty() )
                    {
                        return std::unexpected( std::string( "MILA_MXC_LIBRARY names no mxc_ffi.dll, in the build or the environment" ) );
                    }

                    return MxcProgramContainer::open( std::filesystem::path( path ) );
                }();

            if ( !opened )
            {
                why_not = opened.error();

                return nullptr;
            }

            return *opened;
        }

        class ContainedRunTest : public ToolGrantProgramsTest
        {
        protected:

            void SetUp() override
            {
                std::string why_not;
                container_ = openMxc( why_not );

                if ( !container_ )
                {
                    GTEST_SKIP() << why_not;
                }

                ToolGrantProgramsTest::SetUp();
            }

            ToolGrant grant( bool network = false, ProgramFolders programs = {}, std::vector<std::filesystem::path> off_limits = {} ) const
            {
                programs.home = home_;

                return ToolGrant( { GrantFolder{ project_, FolderAccess::ReadWrite, std::move( off_limits ) }, GrantFolder{ reference_, FolderAccess::Read } },
                    network, std::move( programs ), container_ ).narrowedTo( withNetwork( network ) );
            }

            static ToolNeeds withNetwork( bool network )
            {
                ToolNeeds needs = commandNeeds();
                needs.uses_network = network;

                return needs;
            }

            ProgramResult run( const ToolGrant& grant, std::string command ) const
            {
                return grant.runProgram( { std::move( command ), "", std::chrono::seconds( 60 ), 64 * 1024 }, {} );
            }

            std::shared_ptr<const MxcProgramContainer> container_;
        };

        /// Answers one HTTP request on a loopback port with 200, on a thread of its own.
        class LoopbackServer
        {
        public:

            LoopbackServer()
            {
                WSADATA data{};
                WSAStartup( MAKEWORD( 2, 2 ), &data );

                listener_ = socket( AF_INET, SOCK_STREAM, IPPROTO_TCP );
                sockaddr_in address{};
                address.sin_family = AF_INET;
                address.sin_addr.s_addr = htonl( INADDR_LOOPBACK );
                bind( listener_, reinterpret_cast<sockaddr*>( &address ), sizeof( address ) );
                listen( listener_, 4 );

                int length = sizeof( address );
                getsockname( listener_, reinterpret_cast<sockaddr*>( &address ), &length );
                port_ = ntohs( address.sin_port );

                server_ = std::thread( [this]
                    {
                        for ( ;; )
                        {
                            const SOCKET client = accept( listener_, nullptr, nullptr );

                            if ( client == INVALID_SOCKET )
                            {
                                return;
                            }

                            char buffer[ 1024 ];
                            recv( client, buffer, sizeof( buffer ), 0 );
                            const std::string_view reply = "HTTP/1.0 200 OK\r\nContent-Length: 2\r\n\r\nok";
                            send( client, reply.data(), static_cast<int>( reply.size() ), 0 );
                            closesocket( client );
                        }
                    } );
            }

            ~LoopbackServer()
            {
                closesocket( listener_ );
                server_.join();
                WSACleanup();
            }

            [[nodiscard]] unsigned short port() const noexcept
            {
                return port_;
            }

        private:

            SOCKET listener_{ INVALID_SOCKET };
            unsigned short port_{ 0 };
            std::thread server_;
        };

        /// What curl prints for a status, on the host, outside any container.
        std::string hostStatus( const std::string& url, const std::filesystem::path& scratch )
        {
            const std::filesystem::path out = scratch / "host-status.txt";
            const std::string command = std::format( "curl.exe -s -m 10 -o NUL -w \"%{{http_code}}\" {} > \"{}\" 2>nul", url, text( out ) );
            std::system( command.c_str() );
            std::ifstream stream( out );

            return std::string( std::istreambuf_iterator<char>( stream ), std::istreambuf_iterator<char>() );
        }

        /// The next hop of this machine's default route when it is a private IPv4 address, such as a home router.
        /// Asking for the route sends nothing.
        std::optional<std::string> privateGateway()
        {
            MIB_IPFORWARDROW row{};
            in_addr anywhere{};
            inet_pton( AF_INET, "192.0.2.1", &anywhere );

            if ( GetBestRoute( anywhere.s_addr, 0, &row ) != NO_ERROR )
            {
                return std::nullopt;
            }

            const std::uint32_t hop = ntohl( row.dwForwardNextHop );
            const bool is_private = ( hop >> 24 ) == 10 || ( hop >> 20 ) == 0xAC1 || ( hop >> 16 ) == 0xC0A8;

            if ( !is_private )
            {
                return std::nullopt;
            }

            in_addr address{};
            address.s_addr = row.dwForwardNextHop;
            char buffer[ INET_ADDRSTRLEN ]{};
            inet_ntop( AF_INET, &address, buffer, sizeof( buffer ) );

            return std::string( buffer );
        }
    }

    TEST_F( ContainedRunTest, AFileOutsideIsRefusedBesideAFileInsideAccepted )
    {
        const ToolGrant granted = grant();

        const ProgramResult inside = run( granted, "cmd.exe /c type inside.txt" );
        EXPECT_EQ( inside.exit_code, 0 ) << inside.errors;
        EXPECT_TRUE( contains( inside.output, "inside" ) ) << inside.output;

        const ProgramResult outside = run( granted, std::format( "cmd.exe /c type \"{}\"", text( outside_ / "secret.txt" ) ) );
        EXPECT_NE( outside.exit_code, 0 );
        EXPECT_FALSE( contains( outside.output, "secret" ) ) << outside.output;
    }

    TEST_F( ContainedRunTest, AWriteToAReadOnlyFolderIsRefusedBesideOneToTheProjectAccepted )
    {
        const ToolGrant granted = grant();

        const ProgramResult read_only = run( granted, std::format( "cmd.exe /c type \"{}\"", text( reference_ / "read-only.txt" ) ) );
        EXPECT_TRUE( contains( read_only.output, "reference" ) ) << "the read-only folder is read";

        (void)run( granted, std::format( "cmd.exe /c echo written> \"{}\"", text( reference_ / "new.txt" ) ) );
        (void)run( granted, "cmd.exe /c echo written> new.txt" );

        EXPECT_FALSE( std::filesystem::exists( reference_ / "new.txt" ) ) << "written into the read-only folder";
        EXPECT_TRUE( std::filesystem::exists( project_ / "new.txt" ) ) << "not written into the project";
    }

    TEST_F( ContainedRunTest, GitRunAsACommandCommitsBesideAFileToolRefusedAWriteToItsFolder )
    {
        const char* program_files = std::getenv( "ProgramFiles" );
        const std::filesystem::path git_folder = std::filesystem::path( program_files != nullptr ? program_files : "" ) / "Git";
        const std::filesystem::path git = git_folder / "cmd" / "git.exe";

        if ( !std::filesystem::exists( git ) )
        {
            GTEST_SKIP() << "no git at " << text( git );
        }

        ProgramFolders programs;
        programs.folders = { git_folder };
        const ToolGrant granted = grant( false, std::move( programs ) );
        const auto runGit = [&]( const std::string& arguments ) { return run( granted, std::format( "\"{}\" {}", text( git ), arguments ) ); };

        const ProgramResult made = runGit( "init" );
        ASSERT_EQ( made.exit_code, 0 ) << made.output << made.errors;
        ASSERT_EQ( runGit( "add inside.txt" ).exit_code, 0 );

        const ProgramResult committed = runGit( "-c user.name=Tester -c user.email=tester@example.com commit -m first" );
        EXPECT_EQ( committed.exit_code, 0 ) << committed.output << committed.errors;
        EXPECT_TRUE( contains( runGit( "log --oneline" ).output, "first" ) );

        EXPECT_THROW( (void)granted.openFileToWrite( ".git/COMMIT_EDITMSG", true ), std::runtime_error );
        EXPECT_NO_THROW( (void)granted.openFile( ".git/COMMIT_EDITMSG" ) );
        EXPECT_NO_THROW( (void)granted.openFileToWrite( "inside.txt", false ) );
    }

    TEST_F( ContainedRunTest, ANameInsideForAFileOutsideIsWithheldBesideAFileWhoseNamesAreAllInside )
    {
        std::filesystem::create_hard_link( outside_ / "secret.txt", project_ / "link.txt" );
        write( project_ / "both.txt", "both inside" );
        std::filesystem::create_directories( project_ / "sub" );
        std::filesystem::create_hard_link( project_ / "both.txt", project_ / "sub" / "both-again.txt" );

        const ToolGrant granted = grant();
        const ProgramResult linked = run( granted, "cmd.exe /c type link.txt" );

        EXPECT_FALSE( contains( linked.output, "secret" ) ) << linked.output;
        ASSERT_EQ( linked.withheld.size(), 1u );
        EXPECT_TRUE( linked.withheld.front().ends_with( "project\\link.txt" ) ) << linked.withheld.front();

        const ProgramResult both = run( granted, "cmd.exe /c type sub\\both-again.txt" );
        EXPECT_TRUE( contains( both.output, "both inside" ) ) << both.output;
    }

    TEST_F( ContainedRunTest, ANameMadeBetweenRunsForAFileOutsideIsWithheldBesideTheFileBeforeIt )
    {
        const ToolGrant granted = grant();

        const ProgramResult before = run( granted, "cmd.exe /c type inside.txt" );
        EXPECT_TRUE( before.withheld.empty() );
        EXPECT_TRUE( contains( before.output, "inside" ) );

        std::filesystem::create_hard_link( outside_ / "secret.txt", project_ / "late.txt" );

        ProgramResult after;

        // The watcher reports the new name a moment after it is made.
        for ( int attempt = 0; attempt < 20 && after.withheld.empty(); ++attempt )
        {
            std::this_thread::sleep_for( std::chrono::milliseconds( 50 ) );
            after = run( granted, "cmd.exe /c type late.txt" );
        }

        EXPECT_FALSE( contains( after.output, "secret" ) ) << after.output;
        ASSERT_EQ( after.withheld.size(), 1u );
        EXPECT_TRUE( after.withheld.front().ends_with( "late.txt" ) );
    }

    TEST_F( ContainedRunTest, AFileAlsoNamedInAReadOnlyFolderIsWithheldBesideOneNamedOnlyInTheProject )
    {
        std::filesystem::create_hard_link( reference_ / "read-only.txt", project_ / "writable-name.txt" );

        const ProgramResult result = run( grant(), "cmd.exe /c type inside.txt" );

        ASSERT_EQ( result.withheld.size(), 1u ) << "a write through the project's name would change the read-only folder";
        EXPECT_TRUE( result.withheld.front().ends_with( "writable-name.txt" ) );
        EXPECT_TRUE( contains( result.output, "inside" ) );
    }

    // Each way in is tried with nothing off limits too, so that a refusal below is the setting's and not a mistake here.
    TEST_F( ContainedRunTest, AnOffLimitsFolderIsNotReachedByAnyNameBesideTheSameWaysInWithNothingOffLimits )
    {
        const std::filesystem::path kept = project_ / ".kept" / "History";
        const std::filesystem::path record = kept / "record.txt";

        std::array<wchar_t, MAX_PATH> short_name{};
        write( record, "a version" );
        const DWORD length = GetShortPathNameW( record.c_str(), short_name.data(), static_cast<DWORD>( short_name.size() ) );
        const std::string by_short_name = text( std::filesystem::path( std::wstring_view( short_name.data(), length ) ) );

        std::vector<std::pair<std::string, std::string>> ways{
            { "its name", "type .kept\\History\\record.txt" },
            { "another case", "type .KEPT\\history\\RECORD.TXT" },
            { "its extended path", std::format( "type \"\\\\?\\{}\"", text( record ) ) },
            { "the folder moved", "ren .kept moved & type moved\\History\\record.txt" },
            { "the folder within moved", "ren .kept\\History moved & type .kept\\moved\\record.txt" },
            { "a second name", "mklink /H second.txt .kept\\History\\record.txt >nul & type second.txt" },
            { "its rules reset", "icacls .kept /reset /T >nul 2>&1 & type .kept\\History\\record.txt" } };

        // A drive that makes no short names, as ReFS does not, gives back the long one.
        if ( contains( by_short_name, "~" ) )
        {
            ways.push_back( { "its short name", std::format( "type \"{}\"", by_short_name ) } );
        }

        for ( const bool off_limits : { false, true } )
        {
            for ( const auto& [ way, command ] : ways )
            {
                std::filesystem::remove_all( project_ );
                write( record, "a version" );

                std::vector<std::filesystem::path> kept_folders;

                if ( off_limits )
                {
                    kept_folders.push_back( project_ / ".kept" );
                }

                const bool reached = contains( run( grant( false, {}, std::move( kept_folders ) ), std::format( "cmd.exe /c {}", command ) ).output, "a version" );

                // Windows refuses a contained program a second name whatever is off limits.
                const bool open = way != "a second name";

                if ( off_limits )
                {
                    EXPECT_FALSE( reached ) << way;
                    EXPECT_TRUE( std::filesystem::exists( record ) ) << way;
                }
                else if ( open )
                {
                    EXPECT_TRUE( reached ) << way;
                }
            }
        }
    }

    TEST_F( ContainedRunTest, AnOffLimitsFolderIsNotChangedOrRemovedBesideTheProjectWhichIs )
    {
        const std::filesystem::path record = project_ / ".kept" / "History" / "record.txt";
        write( record, "a version" );
        write( project_ / "sub" / "gone.txt", "gone" );

        const ToolGrant granted = grant( false, {}, { project_ / ".kept" } );

        (void)run( granted, "cmd.exe /c echo changed> .kept\\History\\record.txt" );
        (void)run( granted, "cmd.exe /c echo added> .kept\\added.txt" );
        (void)run( granted, "cmd.exe /c del /f /q .kept\\History\\record.txt & rd /s /q .kept & rd /s /q sub" );

        std::ifstream stream( record );
        EXPECT_EQ( std::string( std::istreambuf_iterator<char>( stream ), {} ), "a version" );
        EXPECT_FALSE( std::filesystem::exists( project_ / ".kept" / "added.txt" ) );
        EXPECT_FALSE( std::filesystem::exists( project_ / "sub" ) ) << "the rest of the project is the run's to change";
    }

    TEST_F( ContainedRunTest, AFileAlsoNamedInAnOffLimitsFolderIsWithheldBesideOneNamedOnlyInTheProject )
    {
        write( project_ / ".kept" / "record.txt", "a version" );
        std::filesystem::create_hard_link( project_ / ".kept" / "record.txt", project_ / "second.txt" );

        const ProgramResult result = run( grant( false, {}, { project_ / ".kept" } ), "cmd.exe /c type second.txt & type inside.txt" );

        ASSERT_EQ( result.withheld.size(), 1u );
        EXPECT_TRUE( result.withheld.front().ends_with( "project\\second.txt" ) ) << result.withheld.front();
        EXPECT_FALSE( contains( result.output, "a version" ) ) << result.output;
        EXPECT_TRUE( contains( result.output, "inside" ) ) << result.output;
    }

    TEST_F( ContainedRunTest, AProgramFolderIsReadByTheRunOnlyWhenGranted )
    {
        const std::string command = std::format( "cmd.exe /c type \"{}\"", text( tools_ / "tool.txt" ) );

        const ProgramResult without = run( grant(), command );
        EXPECT_FALSE( contains( without.output, "a tool" ) ) << without.output;

        const ProgramResult with = run( grant( false, ProgramFolders{ { tools_ } } ), command );
        EXPECT_TRUE( contains( with.output, "a tool" ) ) << with.errors;
    }

    // MXC puts a run's temporary folder in its own profile under the LOCALAPPDATA it is given, and Windows makes that
    // profile only under the person's own (MxcConformance.md 7.1): a temporary file is what a compiler's link needs.
    // The process's own LOCALAPPDATA pointed elsewhere, as an application or a test harness may: the profile is still
    // made under the person's own folder.
    TEST_F( ContainedRunTest, ATemporaryFileIsWrittenBesideTheProjectsHome )
    {
        std::array<char, 32767> saved{};
        const DWORD saved_length = GetEnvironmentVariableA( "LOCALAPPDATA", saved.data(), static_cast<DWORD>( saved.size() ) );
        SetEnvironmentVariableA( "LOCALAPPDATA", text( root_ / "elsewhere" ).c_str() );

        const ProgramResult temporary = run( grant(), "cmd.exe /c echo made> \"%TMP%\\mila-probe.txt\" && type \"%TMP%\\mila-probe.txt\"" );
        SetEnvironmentVariableA( "LOCALAPPDATA", saved_length > 0 ? saved.data() : nullptr );

        EXPECT_EQ( temporary.exit_code, 0 ) << temporary.errors;
        EXPECT_TRUE( contains( temporary.output, "made" ) ) << temporary.output << temporary.errors;

        const ProgramResult home = run( grant(), "cmd.exe /c echo %HOME%^|%USERPROFILE%^|%APPDATA%" );
        const std::string given = text( std::filesystem::path( home_ ).make_preferred() );
        EXPECT_EQ( std::ranges::count( home.output, '|' ), 2 ) << home.output;
        EXPECT_TRUE( contains( home.output, given + "\\Home|" + given + "\\Home|" + given + "\\Roaming" ) ) << home.output;
        EXPECT_FALSE( std::filesystem::exists( project_ / ".mila" ) ) << "the run's home was made in the project";
    }

    TEST_F( ContainedRunTest, ARunGivenNoHomeIsRefusedBesideOneGivenAHome )
    {
        const ToolGrant without = ToolGrant( { GrantFolder{ project_, FolderAccess::ReadWrite } }, false, {}, container_ )
            .narrowedTo( commandNeeds() );

        try
        {
            (void)run( without, "cmd.exe /c echo hi" );
            ADD_FAILURE() << "ran with no home";
        } catch ( const std::runtime_error& error ) {
            EXPECT_TRUE( contains( error.what(), "home" ) ) << error.what();
        }

        EXPECT_EQ( run( grant(), "cmd.exe /c echo hi" ).exit_code, 0 );
    }

    // Mila Assistant's command tool writes its script to the home and runs it from there by its whole path, in the
    // project; the home's path is quoted, as a person's profile folder may hold a space.
    TEST_F( ContainedRunTest, AScriptInTheHomeRunsInTheProjectBesideOneOutsideWhichDoesNot )
    {
        write( home_ / "command.ps1", "Get-Content inside.txt\n" );
        write( outside_ / "command.ps1", "Get-Content inside.txt\n" );

        const auto powershell = []( const std::filesystem::path& script )
            {
                return std::format( "powershell.exe -NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -File \"{}\"",
                    text( std::filesystem::path( script ).make_preferred() ) );
            };

        const ProgramResult from_home = run( grant(), powershell( home_ / "command.ps1" ) );
        EXPECT_EQ( from_home.exit_code, 0 ) << from_home.errors;
        EXPECT_TRUE( contains( from_home.output, "inside" ) ) << from_home.output << from_home.errors;

        const ProgramResult from_outside = run( grant(), powershell( outside_ / "command.ps1" ) );
        EXPECT_FALSE( contains( from_outside.output, "inside" ) ) << from_outside.output;
    }

    // A package manager's store in the home links its files into the project (pnpm): both names are the run's.
    TEST_F( ContainedRunTest, AFileAlsoNamedInTheHomeIsNotWithheldBesideOneAlsoNamedOutside )
    {
        write( home_ / "store" / "package.txt", "from the store" );
        std::filesystem::create_hard_link( home_ / "store" / "package.txt", project_ / "linked.txt" );
        std::filesystem::create_hard_link( outside_ / "secret.txt", project_ / "secret-name.txt" );

        const ProgramResult result = run( grant(), "cmd.exe /c type linked.txt" );

        EXPECT_TRUE( contains( result.output, "from the store" ) ) << result.output << result.errors;
        ASSERT_EQ( result.withheld.size(), 1u );
        EXPECT_TRUE( result.withheld.front().ends_with( "secret-name.txt" ) );
    }

    // A variable the person keeps under HKCU\Environment is in the default environment MXC gives a run whose request
    // writes none, or layers its own on; MXC adds some system variables itself, so the test uses one of the person's.
    TEST_F( ContainedRunTest, TheApplicationsVariableReachesTheRunBesideThePersonsOwnWhichDoesNot )
    {
        std::string persons;
        HKEY key = nullptr;

        if ( RegOpenKeyExA( HKEY_CURRENT_USER, "Environment", 0, KEY_READ, &key ) == ERROR_SUCCESS )
        {
            for ( DWORD index = 0; persons.empty(); ++index )
            {
                std::array<char, 256> name{};
                DWORD length = static_cast<DWORD>( name.size() );

                if ( RegEnumValueA( key, index, name.data(), &length, nullptr, nullptr, nullptr, nullptr ) != ERROR_SUCCESS )
                {
                    break;
                }

                if ( !isContainerVariable( std::string_view( name.data(), length ) ) )
                {
                    persons.assign( name.data(), length );
                }
            }

            RegCloseKey( key );
        }

        if ( persons.empty() )
        {
            GTEST_SKIP() << "this person keeps no variable of their own under HKCU\\Environment";
        }

        const ProgramResult result = run( grant( false, ProgramFolders{ {}, { "MILA_GIVEN=given-value" } } ),
            std::format( "cmd.exe /c echo [%MILA_GIVEN%][%{}%]", persons ) );

        EXPECT_TRUE( contains( result.output, "[given-value]" ) ) << result.output;
        EXPECT_TRUE( contains( result.output, std::format( "[%{}%]", persons ) ) ) << persons << " reached the run: " << result.output;
    }

    TEST_F( ContainedRunTest, ALoopbackServerIsRefusedWithTheNetworkGrantedBesideTheHostReachingIt )
    {
        const LoopbackServer server;
        const std::string url = std::format( "http://127.0.0.1:{}/", server.port() );

        ASSERT_EQ( hostStatus( url, root_ ), "200" ) << "the host reaches its own server";

        const std::string command = std::format( "curl.exe -s -m 5 -o NUL -w \"%{{http_code}}\" {}", url );
        const ProgramResult contained = run( grant( true ), command );

        EXPECT_NE( contained.output, "200" ) << "a private address was reached with the network granted";
    }

    // Loopback is refused by the container's own rule for the host; a router on the local network is refused only by
    // the ranges the grant sends, so this is the test that they are sent.
    TEST_F( ContainedRunTest, TheLocalNetworksGatewayIsRefusedWithTheNetworkGrantedBesideTheHostReachingIt )
    {
        const std::optional<std::string> gateway = privateGateway();

        if ( !gateway )
        {
            GTEST_SKIP() << "this machine's default route has no private gateway";
        }

        const std::string url = std::format( "http://{}/", *gateway );

        if ( hostStatus( url, root_ ) != "200" )
        {
            GTEST_SKIP() << "the gateway " << *gateway << " answers no web page to the host";
        }

        const std::string command = std::format( "curl.exe -s -m 5 -o NUL -w \"%{{http_code}}\" {}", url );
        const ProgramResult contained = run( grant( true ), command );

        EXPECT_NE( contained.output, "200" ) << "the local network was reached with the network granted";
    }

    TEST_F( ContainedRunTest, ThePublicNetworkIsRefusedWithNoneGrantedBesideItAcceptedWhenGranted )
    {
        const std::string url = "https://example.com/";

        if ( hostStatus( url, root_ ) != "200" )
        {
            GTEST_SKIP() << "this machine cannot reach " << url;
        }

        const std::string command = std::format( "curl.exe -s -m 10 -o NUL -w \"%{{http_code}}\" {}", url );

        EXPECT_NE( run( grant( false ), command ).output, "200" ) << "the network was reached with none granted";
        EXPECT_EQ( run( grant( true ), command ).output, "200" ) << "the public network granted was not reached";
    }

    // A copy of the screen made on Mila's own desktop copies that desktop, which holds nothing, so the test is what it
    // shows: how many colours a grid of points across the whole screen holds.
    TEST_F( ContainedRunTest, ThePersonsScreenIsNotSeenBesideTheHostSeeingIt )
    {
        const std::string script = "Add-Type -AssemblyName System.Drawing,System.Windows.Forms; "
            "$r = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds; $b = New-Object System.Drawing.Bitmap $r.Width,$r.Height; "
            "try { [System.Drawing.Graphics]::FromImage($b).CopyFromScreen(0,0,0,0,$b.Size) } catch { 'colours 0'; exit }; "
            "$c = @{}; for ($x = 0; $x -lt 16; $x++) { for ($y = 0; $y -lt 16; $y++) { "
            "$c[$b.GetPixel([int]($x * ($r.Width - 1) / 15), [int]($y * ($r.Height - 1) / 15)).ToArgb()] = 1 } }; 'colours ' + $c.Count";
        const auto colours = []( const std::string& output )
            {
                const auto at = output.find( "colours " );

                return at == std::string::npos ? -1 : std::stoi( output.substr( at + 8 ) );
            };

        const std::filesystem::path out = root_ / "host-screen.txt";
        std::system( std::format( "powershell.exe -NoProfile -Command \"{}\" > \"{}\" 2>nul", script, text( out ) ).c_str() );
        std::ifstream stream( out );
        const int host = colours( std::string( std::istreambuf_iterator<char>( stream ), std::istreambuf_iterator<char>() ) );

        if ( host < 2 )
        {
            GTEST_SKIP() << "this session's screen shows too little to tell it apart from an empty one";
        }

        const ProgramResult contained = run( grant(), std::format( "powershell.exe -NoProfile -Command \"{}\"", script ) );
        const int seen = colours( contained.output );

        EXPECT_GE( seen, 0 ) << "the program did not run: " << contained.errors;
        EXPECT_LE( seen, 1 ) << "the program saw " << seen << " colours where the host's screen shows " << host;
    }

    TEST_F( ContainedRunTest, OutputPastTheCapIsDroppedAndCounted )
    {
        const ProgramResult result = grant().runProgram(
            { "cmd.exe /c for /L %i in (1,1,5000) do @echo 0123456789", "", std::chrono::seconds( 60 ), 1000 }, {} );

        EXPECT_EQ( result.output.size(), 1000u );
        EXPECT_GT( result.output_dropped, 50'000u );
    }

    TEST_F( ContainedRunTest, ARunIsEndedWhenStoppedAndWhenItsTimeRunsOut )
    {
        const std::string forever = "cmd.exe /c for /L %i in (1,0,2) do @rem";
        const ToolGrant granted = grant();

        std::stop_source stop;
        std::thread stopper( [&] { std::this_thread::sleep_for( std::chrono::milliseconds( 500 ) ); stop.request_stop(); } );
        const auto started = std::chrono::steady_clock::now();
        const ProgramResult stopped = granted.runProgram( { forever, "", std::chrono::seconds( 60 ), 1000 }, stop.get_token() );
        stopper.join();

        EXPECT_TRUE( stopped.stopped );
        EXPECT_LT( std::chrono::steady_clock::now() - started, std::chrono::seconds( 10 ) );

        const ProgramResult timed = granted.runProgram( { forever, "", std::chrono::seconds( 1 ), 1000 }, {} );

        EXPECT_TRUE( timed.timed_out );
        EXPECT_FALSE( timed.stopped );
    }
    // ================================================================
    // The calculator run beside the application through mila-program-host (Apps/Assistant/AssistantWindowPrograms.md 9).
    // These open a window on this desktop for a second or two; they skip where MXC or the host is not here.
    // ================================================================

    namespace
    {
        class BesideRunTest : public ContainedRunTest
        {
        protected:

            void SetUp() override
            {
                ContainedRunTest::SetUp();

                if ( IsSkipped() )
                {
                    return;
                }

                if ( !container_->runsWindowPrograms() )
                {
                    GTEST_SKIP() << "mila-program-host.exe is not beside MXC's library, so nothing runs beside the application";
                }

                const std::filesystem::path built( MILA_TEST_CALCULATOR );

                if ( !std::filesystem::is_regular_file( built ) )
                {
                    GTEST_SKIP() << "the test calculator was not built";
                }

                calculator_ = project_ / "build" / "calc.exe";
                std::filesystem::create_directories( calculator_.parent_path() );
                std::filesystem::copy_file( built, calculator_, std::filesystem::copy_options::overwrite_existing );
            }

            /// The calculator run beside, given @p arguments, as a grant hands it to the container.
            std::expected<ProgramResult, std::string> runCalculator( std::string_view arguments, std::stop_token stop = {} ) const
            {
                ContainedRun run;
                run.command_line = "\"" + text( calculator_ ) + "\" " + std::string( arguments );
                run.start_folder = project_;
                run.folders = { GrantFolder{ project_, FolderAccess::Read } };
                run.home = home_;
                run.time = std::chrono::minutes( 2 );

                return container_->runBeside( run, "calc.exe", stop );
            }

            std::filesystem::path calculator_;
        };
    }

    TEST_F( BesideRunTest, TheCalculatorRunsBesideAndWhatItPrintedIsReturnedOnceItCloses )
    {
        const auto started = std::chrono::steady_clock::now();
        const std::expected<ProgramResult, std::string> result = runCalculator( "--press 12+30= --close-after 1500" );

        ASSERT_TRUE( result.has_value() ) << result.error();
        EXPECT_FALSE( result->stopped );
        EXPECT_EQ( result->exit_code, 0 ) << result->errors;
        EXPECT_TRUE( contains( result->output, "result: 42" ) ) << result->output;
        EXPECT_GE( std::chrono::steady_clock::now() - started, std::chrono::milliseconds( 1500 ) ) << "returned before it closed";
    }

    TEST_F( BesideRunTest, ARunBesideIsEndedWhenStoppedBesideOneThatClosesByItself )
    {
        std::stop_source stop;
        std::thread stopper( [&] { std::this_thread::sleep_for( std::chrono::milliseconds( 1500 ) ); stop.request_stop(); } );
        const auto started = std::chrono::steady_clock::now();
        const std::expected<ProgramResult, std::string> ended = runCalculator( "", stop.get_token() );
        stopper.join();

        ASSERT_TRUE( ended.has_value() ) << ended.error();
        EXPECT_TRUE( ended->stopped );
        EXPECT_LT( std::chrono::steady_clock::now() - started, std::chrono::seconds( 10 ) );

        const std::expected<ProgramResult, std::string> closed = runCalculator( "--close-after 500" );

        ASSERT_TRUE( closed.has_value() ) << closed.error();
        EXPECT_FALSE( closed->stopped );
    }

    // 2026-12-16: the project is read-only to a window program, and nothing it writes outlives the run. Its
    // temporary folder is in the run's own AppContainer profile, where MXC puts TEMP (Notebooks/MxcConformance.md 7.1),
    // and MXC removes that profile as the run ends; measured 2026-12-19.
    TEST_F( BesideRunTest, AWriteToTheProjectIsRefusedBesideAWriteToItsTemporaryFolderWhichIsGoneAfter )
    {
        const std::filesystem::path in_project = project_ / "written.txt";
        const std::expected<ProgramResult, std::string> project = runCalculator(
            std::format( "--write \"{}\" --close-after 500", text( in_project ) ) );

        ASSERT_TRUE( project.has_value() ) << project.error();
        EXPECT_TRUE( contains( project->output, "could not write" ) ) << project->output;
        EXPECT_FALSE( std::filesystem::exists( in_project ) );

        const std::expected<ProgramResult, std::string> scratch = runCalculator( "--write-temp --close-after 500" );

        ASSERT_TRUE( scratch.has_value() ) << scratch.error();
        const std::size_t wrote_at = scratch->output.find( "wrote " );
        ASSERT_NE( wrote_at, std::string::npos ) << scratch->output;

        const std::size_t line_end = scratch->output.find_first_of( "\r\n", wrote_at );
        const std::string written = scratch->output.substr( wrote_at + 6, line_end - ( wrote_at + 6 ) );
        const std::filesystem::path written_path( std::u8string( written.begin(), written.end() ) );

        EXPECT_FALSE( std::filesystem::exists( written_path.parent_path() ) ) << written << " outlived its run";

        for ( const auto& entry : std::filesystem::directory_iterator( home_ ) )
        {
            EXPECT_FALSE( entry.path().filename().string().starts_with( "Window-" ) ) << text( entry.path() ) << " outlived its run";
        }
    }

    namespace
    {
        /// A Python install's pythonw.exe on this computer's PATH, its own folder holding its library; never the Store's
        /// alias in WindowsApps, nor a virtual environment's, whose library lies elsewhere.
        std::optional<std::filesystem::path> installedPythonw()
        {
            std::array<char, 32767> value{};
            const DWORD length = GetEnvironmentVariableA( "PATH", value.data(), static_cast<DWORD>( value.size() ) );

            for ( const auto part : std::views::split( std::string_view( value.data(), length ), ';' ) )
            {
                const std::string folder( part.begin(), part.end() );
                std::error_code ignored;

                if ( folder.empty() || folder.find( "WindowsApps" ) != std::string::npos )
                {
                    continue;
                }

                if ( std::filesystem::exists( std::filesystem::path( folder ) / "pythonw.exe", ignored )
                    && std::filesystem::is_directory( std::filesystem::path( folder ) / "Lib" / "tkinter", ignored ) )
                {
                    return std::filesystem::path( folder ) / "pythonw.exe";
                }
            }

            return std::nullopt;
        }
    }

    // 2026-12-19: a Python program with a window runs beside Mila through Python's pythonw, the calculator app's
    // tkinter among them; measured here before it is offered.
    TEST_F( BesideRunTest, ATkinterProgramRunsBesideThroughPythonwAndWhatItPrintedIsReturned )
    {
        const std::optional<std::filesystem::path> pythonw = installedPythonw();

        if ( !pythonw )
        {
            GTEST_SKIP() << "no Python with tkinter and pythonw.exe on this computer's PATH";
        }

        const std::filesystem::path script = project_ / "window.py";
        // What the run can reach is printed first, so a failure says whether Tcl's own files or the folders above them
        // were refused.
        std::ofstream( script, std::ios::binary ) << "import os, sys\n"
            "init = os.path.join(sys.base_prefix, 'tcl', 'tcl8.6', 'init.tcl')\n"
            "print('init.tcl exists', os.path.exists(init))\n"
            "try:\n"
            "    open(init).read(10); print('init.tcl opened')\n"
            "except Exception as error:\n"
            "    print('init.tcl not opened', type(error).__name__)\n"
            "folder = init\n"
            "while os.path.dirname(folder) != folder:\n"
            "    folder = os.path.dirname(folder)\n"
            "    try:\n"
            "        os.listdir(folder); print('listed', folder)\n"
            "    except Exception as error:\n"
            "        print('not listed', folder, type(error).__name__)\n"
            "import tkinter as tk\n"
            "root = tk.Tk()\n"
            "root.title('Mila test')\n"
            "tk.Label(root, text='42').pack()\n"
            "root.after(800, root.destroy)\n"
            "root.mainloop()\n"
            "print('result: 42')\n";

        ContainedRun run;
        run.command_line = "\"" + text( *pythonw ) + "\" \"" + text( script ) + "\"";
        run.start_folder = project_;
        run.folders = { GrantFolder{ project_, FolderAccess::Read } };
        run.program_folders = { pythonw->parent_path() };
        run.home = home_;
        run.time = std::chrono::minutes( 2 );

        const std::expected<ProgramResult, std::string> result = container_->runBeside( run, "window.py", {} );

        ASSERT_TRUE( result.has_value() ) << result.error();
        EXPECT_EQ( result->exit_code, 0 ) << result->errors;
        EXPECT_TRUE( contains( result->output, "result: 42" ) ) << result->output << result->errors;
    }
}
