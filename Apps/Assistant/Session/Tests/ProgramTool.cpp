/**
 * @file ProgramTool.cpp
 * @brief The run_program tool: a program with a window in the chat's folder run beside Mila through the call's grant
 *        and its result told, beside a console program, a file that is no program and a path outside, each refused in
 *        words before anything runs (Apps/AssistantWindowPrograms.md 3, 5).
 */

#include <gtest/gtest.h>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

import nlohmann.json;
import Mila;
import Assistant.ProgramTool;
import Assistant.WindowRuns;

namespace Mila::Tests::Apps::Assistant
{
    using namespace Mila::Assistant;

    namespace
    {
        /// Runs nothing; keeps what it was asked to run beside the application and answers as a calculator would.
        class BesideContainer final : public Mila::Agents::ProgramContainer
        {
        public:

            Mila::Agents::ProgramResult run( const Mila::Agents::ContainedRun&, std::stop_token ) const override
            {
                throw std::runtime_error( "a window program is never run as a command" );
            }

            bool runsWindowPrograms() const noexcept override
            {
                return windows;
            }

            std::expected<Mila::Agents::ProgramResult, std::string> runBeside( const Mila::Agents::ContainedRun& run, std::string_view title,
                std::stop_token ) const override
            {
                ran = run;
                titles.emplace_back( title );

                Mila::Agents::ProgramResult result;
                result.output = "result: 42\n";

                return result;
            }

            bool windows{ true };
            mutable std::optional<Mila::Agents::ContainedRun> ran;
            mutable std::vector<std::string> titles;
        };

        /// The first bytes of a Windows program whose optional header names @p subsystem: 2 a window, 3 a console.
        std::string portableExecutable( std::uint16_t subsystem )
        {
            constexpr std::size_t header = 0x80;
            std::string bytes( 512, '\0' );
            bytes[ 0 ] = 'M';
            bytes[ 1 ] = 'Z';
            bytes[ 0x3c ] = static_cast<char>( header );
            bytes.replace( header, 4, std::string_view( "PE\0\0", 4 ) );
            bytes[ header + 4 + 20 + 68 ] = static_cast<char>( subsystem );

            return bytes;
        }

        class ProgramToolTest : public ::testing::Test
        {
        protected:

            void SetUp() override
            {
                static int counter = 0;
                base_ = std::filesystem::temp_directory_path() / std::format( "mila_program_tool_test_{}", counter++ );
                std::filesystem::remove_all( base_ );
                folder_ = base_ / "Chat";
                std::filesystem::create_directories( folder_ / "build" );
                std::filesystem::create_directories( base_ / "Outside" );

                std::ofstream( folder_ / "build" / "calc.exe", std::ios::binary ) << portableExecutable( 2 );
                std::ofstream( folder_ / "build" / "tool.exe", std::ios::binary ) << portableExecutable( 3 );
                std::ofstream( folder_ / "notes.txt", std::ios::binary ) << "notes";
                std::ofstream( base_ / "Outside" / "calc.exe", std::ios::binary ) << portableExecutable( 2 );

                container_ = std::make_shared<BesideContainer>();
            }

            void TearDown() override
            {
                std::error_code ignored;
                std::filesystem::remove_all( base_, ignored );
            }

            Mila::Agents::ToolGrant grant() const
            {
                return Mila::Agents::ToolGrant( { Mila::Agents::GrantFolder{ folder_, Mila::Agents::FolderAccess::ReadWrite } }, false, {},
                    container_ );
            }

            /// The tool run on @p path; the refusal's words when it refuses.
            std::string run( const std::string& path )
            {
                const nlohmann::json arguments = { { "path", path } };
                const Mila::Agents::ToolGrant granted = grant();

                try
                {
                    return ProgramTool::run( arguments.dump(), granted, windows_, {} );
                } catch ( const std::exception& error ) {
                    return std::string( "refused: " ) + error.what();
                }
            }

            std::filesystem::path base_;
            std::filesystem::path folder_;
            std::shared_ptr<BesideContainer> container_;
            std::vector<std::string> said_;
            WindowRuns windows_{ [this]( std::string_view type, nlohmann::ordered_json )
                {
                    said_.emplace_back( type );
                } };
        };
    }

    TEST_F( ProgramToolTest, AWindowProgramRunsBesideMilaAndWhatItPrintedIsTold )
    {
        const std::string told = run( "build/calc.exe" );

        ASSERT_TRUE( container_->ran.has_value() ) << told;
        EXPECT_EQ( container_->titles, std::vector<std::string>{ "calc.exe" } );
        EXPECT_NE( told.find( "calc.exe ran beside Mila and was closed" ), std::string::npos ) << told;
        EXPECT_NE( told.find( "result: 42" ), std::string::npos ) << told;
        EXPECT_EQ( said_, ( std::vector<std::string>{ "program.window_opened", "program.window_closed" } ) );

        for ( const Mila::Agents::GrantFolder& folder : container_->ran->folders )
        {
            EXPECT_EQ( folder.access, Mila::Agents::FolderAccess::Read ) << "the chat's folder is read-only to it";
        }
    }

    TEST_F( ProgramToolTest, AConsoleProgramIsRefusedInWordsForRunCommandBesideAWindowProgram )
    {
        const std::string told = run( "build/tool.exe" );

        EXPECT_NE( told.find( "refused: tool.exe is a console program" ), std::string::npos ) << told;
        EXPECT_NE( told.find( "run_command" ), std::string::npos ) << told;
        EXPECT_FALSE( container_->ran.has_value() );
        EXPECT_TRUE( said_.empty() ) << "nothing opened";

        run( "build/calc.exe" );

        EXPECT_TRUE( container_->ran.has_value() );
    }

    TEST_F( ProgramToolTest, AFileThatIsNoProgramAndAPathOutsideAreRefusedBeforeAnythingRuns )
    {
        EXPECT_NE( run( "notes.txt" ).find( "refused: notes.txt is not a program Mila can run" ), std::string::npos );
        EXPECT_TRUE( run( "../Outside/calc.exe" ).starts_with( "refused: " ) );
        EXPECT_TRUE( run( "build/missing.exe" ).starts_with( "refused: " ) );

        EXPECT_FALSE( container_->ran.has_value() );
        EXPECT_TRUE( said_.empty() );
    }

    TEST_F( ProgramToolTest, AComputerThatRunsNoWindowProgramRefusesInWordsBesideOneThatDoes )
    {
        container_->windows = false;

        EXPECT_NE( run( "build/calc.exe" ).find( "cannot run a program with a window yet" ), std::string::npos );
        EXPECT_FALSE( container_->ran.has_value() );

        container_->windows = true;

        EXPECT_EQ( run( "build/calc.exe" ).find( "refused" ), std::string::npos );
    }

    TEST( ProgramToolResult, AnEndedRunIsToldAsEndedBesideAClosedOneWithItsExitCode )
    {
        Mila::Agents::ProgramResult closed;
        closed.exit_code = 0;
        closed.output = "result: 42";
        closed.errors = "a warning\n";

        const std::string told = ProgramTool::describe( closed, "calc.exe" );

        EXPECT_NE( told.find( "calc.exe ran beside Mila and was closed.\nExit code: 0" ), std::string::npos ) << told;
        EXPECT_NE( told.find( "Output:\nresult: 42\n" ), std::string::npos ) << told;
        EXPECT_NE( told.find( "Standard error:\na warning\n" ), std::string::npos ) << told;
        EXPECT_EQ( told.find( "ended before it closed" ), std::string::npos ) << told;

        Mila::Agents::ProgramResult ended;
        ended.stopped = true;

        const std::string ended_told = ProgramTool::describe( ended, "calc.exe" );

        EXPECT_NE( ended_told.find( "calc.exe was ended before it closed" ), std::string::npos ) << ended_told;
        EXPECT_EQ( ended_told.find( "Exit code" ), std::string::npos ) << "an ended program's exit code means nothing";
    }

    TEST( ProgramToolResult, ForegroundTakenAndOutputDroppedAreToldBesideARunWithNeither )
    {
        Mila::Agents::ProgramResult pushy;
        pushy.foreground_taken = 3;
        pushy.output = "x";
        pushy.output_dropped = 100;

        const std::string told = ProgramTool::describe( pushy, "calc.exe" );

        EXPECT_NE( told.find( "took the foreground from the user's other windows by itself 3 times" ), std::string::npos ) << told;
        EXPECT_NE( told.find( "(100 more bytes were not kept)" ), std::string::npos ) << told;

        const std::string quiet = ProgramTool::describe( Mila::Agents::ProgramResult{}, "calc.exe" );

        EXPECT_EQ( quiet.find( "foreground" ), std::string::npos ) << quiet;
        EXPECT_EQ( quiet.find( "Output" ), std::string::npos ) << quiet;
    }
}
