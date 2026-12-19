/**
 * @file Assistant.CommandTool.ixx
 * @brief Mila Assistant's command tool: one command in the platform's shell, run in the project folder through the
 *        call's grant, held to it by the grant's container (ContainedPrograms.md section 5).
 */

export module Assistant.CommandTool;

import std;
import nlohmann.json;

import Mila;
import Assistant.CommandShell;

namespace Mila::Assistant
{
    using Mila::Agents::ProgramRequest;
    using Mila::Agents::ProgramResult;
    using Mila::Agents::ToolGrant;
    using Mila::Agents::ToolNeeds;

    /**
     * @brief Runs a command the model wrote and gives it the exit code and what the command printed.
     *
     * The command reaches the network only when its call asks for it, and then only as far as the grant allows:
     * the grant the tool is given holds the network, and a call that does not ask has it narrowed away (decision
     * 11). Every call is asked, so the person sees which.
     */
    export class CommandTool
    {
    public:

        static constexpr std::string_view kName = "run_command";

        /// What the person is shown the tool touches; a call without `network` is given less (run).
        static ToolNeeds needs() noexcept
        {
            ToolNeeds needs;
            needs.reads_files = true;
            needs.writes_files = true;
            needs.uses_network = true;
            needs.runs_programs = true;

            return needs;
        }

        /// Whether a call's arguments ask for the network: only `"network": true` does.
        [[nodiscard]] static bool asksForNetwork( std::string_view arguments_text )
        {
            const auto arguments = nlohmann::json::parse( arguments_text, nullptr, false );

            return arguments.is_object() && arguments.contains( "network" ) && arguments[ "network" ].is_boolean()
                && arguments[ "network" ].get<bool>();
        }

        /// `command`, and optionally `time_seconds` and `network`. A command that exited with an error or ran out of its
        /// time is a call that failed, so the person sees it as one (workFailed).
        [[nodiscard]] static Mila::Agents::ToolResult run( const std::string& arguments_text, const ToolGrant& grant, std::stop_token stop )
        {
            const auto arguments = nlohmann::json::parse( arguments_text );
            const std::string command = arguments.at( "command" ).get<std::string>();
            const bool network = asksForNetwork( arguments_text );
            int seconds = kDefaultSeconds;

            if ( arguments.contains( "time_seconds" ) && arguments[ "time_seconds" ].is_number_integer() )
                seconds = std::clamp( arguments[ "time_seconds" ].get<int>(), 1, kMostSeconds );

            if ( command.find_first_not_of( " \t\r\n" ) == std::string::npos )
                throw std::runtime_error( "the command is empty" );

            ToolNeeds given = needs();
            given.uses_network = network;

            // In the run's home, Mila's folder, so the person's folder never holds it.
            if ( grant.programHome().empty() )
                throw std::runtime_error( "this chat was given no home for its commands" );

            const std::filesystem::path script_file = grant.programHome() / CommandShell::kScriptName;
            std::ofstream( script_file, std::ios::binary | std::ios::trunc ) << CommandShell::script( command );

            ProgramRequest request;
            request.command_line = CommandShell::commandLine( script_file );
            request.time = std::chrono::seconds( seconds );
            request.output_bytes = kMostOutputBytes;

            const ProgramResult result = grant.narrowedTo( given ).runProgram( request, stop );
            Mila::Agents::ToolResult described( describe( result, seconds ) );
            described.failed = workFailed( result );

            return described;
        }

        /// Whether a command's work failed: it exited with an error or ran out of its time. One the person stopped did
        /// not fail; the stop is theirs (Todd, 2026-12-19: "The work failed Claude. The user has no indication").
        [[nodiscard]] static bool workFailed( const ProgramResult& result ) noexcept
        {
            return !result.stopped && ( result.timed_out || result.exit_code != 0 );
        }

        /// What the model reads of a command that ran: its exit code or how it ended, what it printed, and what the
        /// run kept from it.
        [[nodiscard]] static std::string describe( const ProgramResult& result, int seconds )
        {
            std::string text;

            if ( result.stopped )
                text = "The command was stopped before it finished.\n";
            else if ( result.timed_out )
                text = std::format( "The command ran out of its {} seconds and was ended; give a longer time_seconds if it needs one.\n", seconds );
            else
                text = std::format( "Exit code: {}\n", result.exit_code );

            appendStream( text, "Output", result.output, result.output_dropped );
            // Not "Errors": a compiler writes its banner there on a clean build, and the exit code says what failed.
            appendStream( text, "Standard error", result.errors, result.errors_dropped );

            if ( !result.withheld.empty() )
            {
                text += "\nNot readable by the command, since each has another name outside the folder:\n";

                for ( const std::string& name : result.withheld )
                    text += "  " + name + "\n";
            }

            if ( !result.refused_hosts.empty() )
            {
                text += "\nNot connected to, since a command reaches only public internet addresses:\n";

                for ( const std::string& host : result.refused_hosts )
                    text += "  " + host + "\n";
            }

            // Who a commit is by is the person's to give, in Settings, never the model's (ContainedPrograms.md 5).
            if ( gitLacksIdentity( result ) )
            {
                text += "\nThe user has given Mila no name and email for commits, so git cannot commit here. They can give "
                    "them in Mila Assistant's Settings, under Build & Code. Do not set a name or email of your own: say the "
                    "commit was not made, and why.\n";
            }

            return text;
        }

    private:

        static constexpr int kDefaultSeconds = 120;
        static constexpr int kMostSeconds = 600;
        static constexpr std::size_t kMostOutputBytes = 32u * 1024u;

        /// Whether git refused because it knows no name or email: its own words, on whichever stream it wrote them.
        static bool gitLacksIdentity( const ProgramResult& result )
        {
            if ( result.stopped || result.timed_out || result.exit_code == 0 )
                return false;

            for ( const std::string* stream : { &result.errors, &result.output } )
            {
                if ( stream->find( "Author identity unknown" ) != std::string::npos
                    || stream->find( "Committer identity unknown" ) != std::string::npos
                    || stream->find( "empty ident name" ) != std::string::npos )
                    return true;
            }

            return false;
        }

        static void appendStream( std::string& text, std::string_view label, const std::string& stream, std::uint64_t dropped )
        {
            if ( stream.empty() && dropped == 0 )
                return;

            text += std::format( "\n{}:\n{}", label, stream );

            if ( !stream.empty() && stream.back() != '\n' )
                text += "\n";

            if ( dropped > 0 )
                text += std::format( "({} more bytes were not kept)\n", dropped );
        }
    };
}
