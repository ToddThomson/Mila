/**
 * @file ProgramTool.cpp
 * @brief run_program: a window program checked by its header, run beside Mila, and described.
 */

module Assistant.ProgramTool;

import std;
import nlohmann.json;
import Mila;
import Assistant.ProgramKind;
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

        Mila::Agents::ProgramResult runInGrant( const Mila::Agents::ToolGrant& grant, const std::string& path, std::stop_token stop )
        {
            return grant.runWindowProgram( path, stop );
        }
    }

    Mila::Agents::ToolNeeds ProgramTool::needs() noexcept
    {
        Mila::Agents::ToolNeeds needs;
        needs.reads_files = true;
        needs.runs_programs = true;

        return needs;
    }

    std::string ProgramTool::run( const std::string& arguments_text, const Mila::Agents::ToolGrant& grant, WindowRuns& windows,
        std::stop_token stop )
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

        const ProgramKind kind = programKindOf( std::string_view( head ) );

        if ( kind == ProgramKind::Console )
        {
            throw std::runtime_error( std::format( "{} is a console program, with no window of its own: run it with run_command", name ) );
        }

        if ( kind != ProgramKind::Window )
        {
            throw std::runtime_error( std::format( "{} is not a program Mila can run", name ) );
        }

        WindowRuns::Named named;
        named.path = path;
        named.name = name;

        const Mila::Agents::ProgramResult result = windows.run( named, [&grant, &path]( std::stop_token token )
            {
                return runInGrant( grant, path, token );
            }, stop );

        return describe( result, name );
    }

    std::string ProgramTool::describe( const Mila::Agents::ProgramResult& result, std::string_view name )
    {
        std::string text;

        if ( result.stopped )
        {
            text = std::format( "{} was ended before it closed, by the user or because the reply was stopped.\n", name );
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
