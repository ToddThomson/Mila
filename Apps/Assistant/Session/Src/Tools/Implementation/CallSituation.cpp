/**
 * @file CallSituation.cpp
 * @brief Which calls run without asking the person (AssistantInterface.md 5.6).
 */

module Assistant.CallSituation;

import std;
import nlohmann.json;

import Mila;
import Assistant.CommandTool;
import Assistant.DataTools;
import Assistant.ProgramTool;
import Assistant.UnaskedRule;
import Assistant.SuggestedInstructions;
import Assistant.WorkspaceTools;

namespace Mila::Assistant
{
    using Mila::Agents::FolderAccess;

    bool CallSituation::isOfflineProjectCommand() const
    {
        return name == CommandTool::kName && has_folder && folder_is_projects && folder_access == FolderAccess::ReadWrite
            && !CommandTool::asksForNetwork( arguments );
    }

    std::optional<UnaskedRule> unaskedRule( const CallSituation& call )
    {
        if ( call.cannot_run_here )
        {
            return UnaskedRule::CannotRunHere;
        }

        if ( call.name == WorkspaceTools::kRequestFolderName )
        {
            if ( call.has_folder )
            {
                return UnaskedRule::FolderHeld;
            }

            if ( call.project_has_folder )
            {
                return UnaskedRule::ProjectFolder;
            }

            return std::nullopt;
        }

        if ( call.name == WorkspaceTools::kSearchChatsName && !call.exposed )
        {
            return UnaskedRule::SearchOfChats;
        }

        if ( call.name == WorkspaceTools::kWhereAndWhenName )
        {
            return UnaskedRule::WhereAndWhen;
        }

        // How a program the person ran ended is what run_program's own call, asked about, brought in.
        if ( call.name == ProgramTool::kResultName )
        {
            return UnaskedRule::ProgramResult;
        }

        // The person gave the project its folder to work in, and every write there is on record (rule 1's exception). A
        // command also writes, and is not a file write. The project's app is one of these files.
        const bool file_call = !call.needs.runs_programs && !call.needs.uses_network;

        if ( file_call && call.has_folder && call.folder_is_projects )
        {
            const bool reads = call.needs.reads_files && !call.needs.writes_files;
            const bool writes = call.needs.writes_files && call.folder_access == FolderAccess::ReadWrite;

            if ( reads || writes )
            {
                return UnaskedRule::ProjectFile;
            }
        }

        // A project's records are its files in another shape (AssistantProjectApps.md 5); a search of every project's is
        // asked as search_chats is.
        if ( DataTools::isDataTool( call.name ) && call.in_project )
        {
            const nlohmann::json given = nlohmann::json::parse( call.arguments.begin(), call.arguments.end(), nullptr, false );
            const bool across_workspace = call.name == DataTools::kSearchName && given.is_object()
                && given.value( "scope", nlohmann::json( nullptr ) ) == "workspace";

            if ( !across_workspace || !call.exposed )
            {
                return UnaskedRule::ProjectRecords;
            }
        }

        if ( call.commands_allowed && call.isOfflineProjectCommand() )
        {
            return UnaskedRule::CommandAllowedForChat;
        }

        // Done as the person does it in the window, once they agreed in words (5.4); in a chat that has read from outside,
        // what came in may have asked for it. A deletion cannot be undone, so it is always asked.
        const bool changes_workspace = call.name == WorkspaceTools::kMakeProjectName || call.name == WorkspaceTools::kChangeProjectName
            || call.name == WorkspaceTools::kRenameChatName;

        if ( changes_workspace && !call.exposed )
        {
            return UnaskedRule::WorkspaceChange;
        }

        if ( call.name == WorkspaceTools::kChangeProjectName && onlySuggestsInstructions( call.arguments ) )
        {
            return UnaskedRule::SuggestedInstructions;
        }

        if ( call.name == WorkspaceTools::kNoteUnderstandingName || call.name == WorkspaceTools::kReadProjectNotesName
            || call.name == WorkspaceTools::kReadMarkedNotesName )
        {
            return UnaskedRule::ProjectNote;
        }

        // Several places that fit are the person's to choose from, so their names never reach the model.
        if ( call.name == WorkspaceTools::kOpenPlaceName && call.places < 2 )
        {
            return UnaskedRule::OpenPlace;
        }

        if ( call.worksInFolder() && !call.has_folder )
        {
            return UnaskedRule::NoFolder;
        }

        return std::nullopt;
    }
}
