/**
 * @file CommandTool.cpp
 * @brief The command tool's script, run by the platform's shell, Windows PowerShell 5.1 or zsh: a step that fails stops
 *        the command with its exit code, and nothing else a command does is changed (ContainedPrograms.md section 5).
 */

#include <gtest/gtest.h>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <sstream>
#include <string>

#ifndef _WIN32
#include <sys/wait.h>
#endif

import Assistant.CommandShell;

namespace Mila::Tests::Apps::Assistant
{
    using namespace Mila::Assistant;

    namespace
    {
        struct Ran
        {
            int exit_code = -1;
            std::string output;
            std::string errors;
        };

        class CommandToolScript : public ::testing::Test
        {
        protected:

            void SetUp() override
            {
#ifndef _WIN32
                if ( !std::filesystem::exists( "/bin/zsh" ) )
                {
                    GTEST_SKIP() << "no zsh here";
                }
#endif
                static int counter = 0;
                folder_ = std::filesystem::temp_directory_path() / std::format( "mila_command_tool_test_{}", counter++ );
                std::filesystem::remove_all( folder_ );
                std::filesystem::create_directories( folder_ );
            }

            void TearDown() override
            {
                std::error_code ignored;
                std::filesystem::remove_all( folder_, ignored );
            }

            /// The command run as the tool runs it, outside the container: the same script, the same PowerShell.
            Ran run( const std::string& command ) const
            {
                const auto script = folder_ / CommandShell::kScriptName;
                const auto output = folder_ / "output.txt";
                const auto errors = folder_ / "errors.txt";

                std::ofstream( script, std::ios::binary ) << CommandShell::script( command );

#ifdef _WIN32
                // cmd /c drops the first and last quote of a line that starts with one, hence the outer pair.
                const std::string line = std::format( "\"powershell.exe -NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass "
                    "-File \"{}\" > \"{}\" 2> \"{}\"\"", script.string(), output.string(), errors.string() );

#else
                const std::string line = std::format( "cd '{}' && {} > '{}' 2> '{}'", folder_.string(), CommandShell::commandLine( script ),
                    output.string(), errors.string() );
#endif

                Ran ran;
                ran.exit_code = std::system( line.c_str() );
#ifndef _WIN32
                ran.exit_code = WEXITSTATUS( ran.exit_code );
#endif
                ran.output = contents( output );
                ran.errors = contents( errors );

                return ran;
            }

            static std::string contents( const std::filesystem::path& path )
            {
                std::ifstream file( path, std::ios::binary );
                std::ostringstream text;
                text << file.rdbuf();

                return text.str();
            }

            std::filesystem::path folder_;
        };
    }

#ifdef _WIN32
    TEST_F( CommandToolScript, AFailedProgramStopsTheCommandWithItsExitCode )
    {
        const Ran ran = run( "cmd /c exit 3; Write-Output after" );

        EXPECT_EQ( ran.exit_code, 3 );
        EXPECT_EQ( ran.output.find( "after" ), std::string::npos ) << ran.output;
        EXPECT_NE( ran.errors.find( "Stopped: `cmd /c exit 3` exited with code 3" ), std::string::npos ) << ran.errors;
    }

    TEST_F( CommandToolScript, AProgramFailingInsideABlockStopsTheCommand )
    {
        const Ran ran = run( "if ( $true )\n{\n    cmd /c exit 4\n}\nWrite-Output after" );

        EXPECT_EQ( ran.exit_code, 4 );
        EXPECT_EQ( ran.output.find( "after" ), std::string::npos ) << ran.output;
    }

    TEST_F( CommandToolScript, StatementsShareTheirVariablesAndFunctions )
    {
        const Ran ran = run( "$greeting = 'hello'; function Get-Name { 'Mila' }; Write-Output \"$greeting $(Get-Name)\"" );

        EXPECT_EQ( ran.exit_code, 0 ) << ran.errors;
        EXPECT_NE( ran.output.find( "hello Mila" ), std::string::npos ) << ran.output;
    }

    TEST_F( CommandToolScript, AProgramWritingToStandardErrorThatExitsZeroSucceeds )
    {
        const Ran ran = run( "cmd /c \"echo banner 1>&2\"; Write-Output after" );

        EXPECT_EQ( ran.exit_code, 0 ) << ran.errors;
        EXPECT_NE( ran.output.find( "after" ), std::string::npos ) << ran.output;
    }

    TEST_F( CommandToolScript, ASilencedCmdletErrorDoesNotStopTheCommand )
    {
        const Ran ran = run( "Remove-Item no-such-file -ErrorAction SilentlyContinue; Write-Output after" );

        EXPECT_EQ( ran.exit_code, 0 ) << ran.errors;
        EXPECT_NE( ran.output.find( "after" ), std::string::npos ) << ran.output;
    }

    TEST_F( CommandToolScript, ALastCmdletThatFailsReadsAsFailed )
    {
        const Ran ran = run( "Write-Output before; Get-Item no-such-file" );

        EXPECT_EQ( ran.exit_code, 1 );
        EXPECT_NE( ran.output.find( "before" ), std::string::npos ) << ran.output;
    }

    TEST_F( CommandToolScript, AnExitEndsTheCommandWithItsCode )
    {
        EXPECT_EQ( run( "Write-Output before; exit 7; Write-Output after" ).exit_code, 7 );
    }
#else
    TEST_F( CommandToolScript, AFailedStepStopsTheCommandWithItsExitCodeAndItsLine )
    {
        const Ran ran = run( "echo before\nzsh -c 'exit 3'\necho after" );

        EXPECT_EQ( ran.exit_code, 3 );
        EXPECT_EQ( ran.output, "before\n" );
        EXPECT_NE( ran.errors.find( "Stopped: line 2 exited with code 3" ), std::string::npos ) << ran.errors;
    }

    TEST_F( CommandToolScript, AFailureInsideABlockAFunctionOrAPipelineStopsTheCommand )
    {
        for ( const std::string command : { "if true; then zsh -c 'exit 4'; fi; echo after", "build() { zsh -c 'exit 4' }; build; echo after",
            "zsh -c 'echo building; exit 4' | tail -1; echo after" } )
        {
            const Ran ran = run( command );
            EXPECT_EQ( ran.exit_code, 4 ) << command;
            EXPECT_EQ( ran.output.find( "after" ), std::string::npos ) << command;
        }
    }

    TEST_F( CommandToolScript, AFailureTheCommandHandlesDoesNotStopIt )
    {
        for ( const std::string command : { "false || true; echo after", "if false; then echo no; fi; echo after", "! true; echo after",
            "rm -f no-such-*; echo after", "echo banner >&2; echo after" } )
        {
            const Ran ran = run( command );
            EXPECT_EQ( ran.exit_code, 0 ) << command << ": " << ran.errors;
            EXPECT_NE( ran.output.find( "after" ), std::string::npos ) << command;
            EXPECT_EQ( ran.errors.find( "Stopped" ), std::string::npos ) << command << ": " << ran.errors;
        }
    }

    TEST_F( CommandToolScript, StepsShareTheirVariablesAndAnExitEndsTheCommandWithItsCode )
    {
        EXPECT_EQ( run( "greeting=hello; echo \"$greeting Mila\"" ).output, "hello Mila\n" );
        EXPECT_EQ( run( "echo before; exit 7; echo after" ).exit_code, 7 );
    }
#endif
}
