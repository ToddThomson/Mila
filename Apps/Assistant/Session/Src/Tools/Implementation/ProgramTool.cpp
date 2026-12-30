/**
 * @file ProgramTool.cpp
 * @brief run_program: a window program checked by its header and opened beside Mila; program_result: how it ended.
 */

module Assistant.ProgramTool;

import std;
import nlohmann.json;
import Mila;
import Assistant.ProgramKind;
import Assistant.ProgramResults;
import Assistant.WindowRuns;

namespace Mila::Assistant
{
    namespace
    {
        void appendStream( std::string& text, std::string_view label, const std::string& stream, std::uint64_t dropped )
        {
            if ( stream.empty() && dropped == 0 )
            {
                return;
            }

            text += std::format( "\n{}:\n{}", label, stream );

            if ( !stream.empty() && stream.back() != '\n' )
            {
                text += "\n";
            }

            if ( dropped > 0 )
            {
                text += std::format( "({} more bytes were not kept)\n", dropped );
            }
        }

        std::string nameOf( const std::string& path )
        {
            const std::filesystem::path named( std::u8string( path.begin(), path.end() ) );
            const std::u8string text = named.filename().u8string();

            return std::string( text.begin(), text.end() );
        }
    }

    Mila::Agents::ToolNeeds ProgramTool::needs() noexcept
    {
        Mila::Agents::ToolNeeds needs;
        needs.reads_files = true;
        needs.runs_programs = true;

        return needs;
    }

    Mila::Agents::ToolResult ProgramTool::run( const std::string& arguments_text, const Mila::Agents::ToolGrant& grant,
        WindowRuns& windows, std::string chat, WindowRuns::Closed closed, const Interpreter& interpreter )
    {
        const auto arguments = nlohmann::json::parse( arguments_text );
        const std::string path = arguments.at( "path" ).get<std::string>();
        const std::string name = nameOf( path );

        if ( !grant.runsWindowPrograms() )
        {
            throw std::runtime_error( "this computer cannot run a program with a window yet" );
        }

        // Read through the grant, so a path outside the chat's folder is refused before anything runs.
        std::string head;

        {
            const Mila::Agents::GrantFile file = grant.openFile( path );
            head = file.read( kProgramHeadBytes );
        }

        // A Python program has no header to read: its interpreter runs it, and opens whatever window it makes.
        const std::filesystem::path named_path( std::u8string( path.begin(), path.end() ) );
        std::string extension = named_path.extension().string();
        std::ranges::transform( extension, extension.begin(), []( unsigned char character ) { return static_cast<char>( std::tolower( character ) ); } );
        const bool python = extension == ".py" || extension == ".pyw";
        std::optional<std::filesystem::path> runner;

        if ( python )
        {
            runner = interpreter ? interpreter( named_path ) : std::nullopt;

            if ( !runner.has_value() )
            {
                throw std::runtime_error( std::format( "{} is a Python program, and Python is not on this computer for Mila's programs", name ) );
            }
        } else {
            const ProgramKind kind = programKindOf( std::string_view( head ) );

            if ( kind == ProgramKind::Console )
            {
                throw std::runtime_error( std::format( "{} is a console program, with no window of its own: run it with run_command", name ) );
            }

            if ( kind != ProgramKind::Window )
            {
                throw std::runtime_error( std::format( "{} is not a program Mila can run", name ) );
            }
        }

        WindowRuns::Named named;
        named.path = path;
        named.name = name;
        named.chat = std::move( chat );

        // The run outlives this call, so it holds a grant of its own; the reply goes on while the program is open, and
        // the conversation with it (2026-12-19: the conversation with the master is
        // realtime). How it ends reaches the model with program_result.
        windows.start( std::move( named ), [held = grant, path, runner = runner.value_or( std::filesystem::path{} )]( std::stop_token token )
            {
                return held.runWindowProgram( path, token, runner );
            }, std::move( closed ) );

        return Mila::Agents::ToolResult( std::format( "{} is opening beside Mila. When the user closes it, you are told how it "
            "ended: its exit code and what it printed.", name ) );
    }

    Mila::Agents::ToolResult ProgramTool::result( const std::string& arguments_text, ProgramResults& results,
        const WindowRuns& windows, std::string_view chat )
    {
        const auto arguments = nlohmann::json::parse( arguments_text );
        const std::string path = arguments.at( "path" ).get<std::string>();
        const std::string name = nameOf( path );

        if ( const std::optional<ProgramResults::Ending> ended = results.read( chat, path ) )
        {
            Mila::Agents::ToolResult read( ended->text );
            read.failed = ended->failed;

            return read;
        }

        if ( windows.going( chat, path ) )
        {
            return Mila::Agents::ToolResult( std::format( "{} is still open beside Mila.", name ) );
        }

        throw std::runtime_error( std::format( "no program at {} has run beside Mila in this chat", path ) );
    }

    ProgramResults::Ending ProgramTool::ending( const Mila::Agents::ProgramResult* result, std::string_view problem,
        std::string_view name )
    {
        if ( result == nullptr )
        {
            return { std::format( "{} could not run beside Mila: {}\n", name, problem ), true,
                std::format( "The program \"{}\" could not run beside Mila.", name ), true };
        }

        const std::string line = result->stopped
            ? std::format( "The user ended the program \"{}\", which ran beside Mila.", name )
            : std::format( "The program \"{}\", which ran beside Mila, has closed with exit code {}.", name, result->exit_code );

        // A program that ended with an error crashed or reported one; End is the person's, not a failure.
        return { describe( *result, name ), !result->stopped && result->exit_code != 0, line,
            !result->output.empty() || !result->errors.empty() || !result->withheld.empty() || result->foreground_taken > 0 };
    }

    std::string ProgramTool::describe( const Mila::Agents::ProgramResult& result, std::string_view name )
    {
        std::string text;

        if ( result.stopped )
        {
            text = std::format( "{} was ended by the user with End before they closed it.\n", name );
        } else {
            text = std::format( "{} ran beside Mila and was closed.\nExit code: {}\n", name, result.exit_code );
        }

        appendStream( text, "Output", result.output, result.output_dropped );
        appendStream( text, "Standard error", result.errors, result.errors_dropped );

        if ( result.foreground_taken > 0 )
        {
            text += std::format( "\nIt took the foreground from the user's other windows by itself {} times. A program should "
                "not do that; fix it before running it again.\n", result.foreground_taken );
        }

        if ( !result.withheld.empty() )
        {
            text += "\nNot readable by the program, since each has another name outside the folder:\n";

            for ( const std::string& withheld : result.withheld )
            {
                text += "  " + withheld + "\n";
            }
        }

        return text;
    }
}
