/**
 * @file Assistant.WorkspaceTools.ixx
 * @brief The names of the session's own tools, and the ones whose calls a rule allows in every chat.
 */

export module Assistant.WorkspaceTools;

import std;

import Mila;
import Assistant.TaskPlan;

namespace Mila::Assistant
{
    /// The tools the session itself provides, which act on the workspace rather than on files, pages or programs.
    export struct WorkspaceTools
    {
        /// Asks the person for a folder and widens the chat's grant by it (AssistantInterface.md 5.5).
        static constexpr std::string_view kRequestFolderName = "request_folder";

        /// Takes the pane somewhere in the workspace (AssistantInterface.md 5.2).
        static constexpr std::string_view kOpenPlaceName = "open_place";

        /// Searches the projects, notes, plans, conversations and records, and opens one result whole
        /// (AssistantWhatTheModelIsTold.md 5).
        static constexpr std::string_view kSearchWorkspaceName = "search_workspace";
        static constexpr std::string_view kReadFoundName = "read_found";

        /// Makes a project and turns the conversation to it, once the person has agreed in words
        /// (AssistantInterface.md 5.4 and 6, AssistantMasterSession.md 4.1).
        static constexpr std::string_view kMakeProjectName = "make_project";

        /// Mila changes the workspace as the person can in the window (AssistantWorkspaceNodes.md 5.2): a project's name,
        /// purpose, instructions and what holds it; any chat renamed; a project or chat deleted, asked every time.
        static constexpr std::string_view kChangeProjectName = "change_project";
        static constexpr std::string_view kRenameChatName = "rename_chat";
        static constexpr std::string_view kDeleteName = "delete_from_workspace";

        /// Rewrites what Mila understands of the project in focus (AssistantInterface.md 6).
        static constexpr std::string_view kNoteUnderstandingName = "note_understanding";

        /// Reads the project's clean note, and says when there is a marked one (AssistantWhatTheModelIsTold.md 5.1).
        static constexpr std::string_view kReadProjectNotesName = "read_project_notes";

        /// Reads the project's marked note, which rests on content from outside and so marks the chat.
        static constexpr std::string_view kReadMarkedNotesName = "read_marked_notes";

        /// Says the person's date, time and time zone now, and where they are. The app says the day and the place itself
        /// (SessionProcess::appSays); the time is the model's to look up.
        static constexpr std::string_view kWhereAndWhenName = "where_and_when";

        /// The interview's own tools (AssistantOnboarding.md 4.4): what the person asked to be called, and the name or the
        /// whole setup skipped. Offered only by the interview's prompt; the setup ends in code, once its step is answered.
        static constexpr std::string_view kRememberNameName = "remember_name";
        static constexpr std::string_view kSkipQuestionName = "skip_question";

        /// Keeps something about the person in the workspace's record, said or inferred, in every chat and the interview
        /// (AssistantPersonRecord.md 3).
        static constexpr std::string_view kRememberAboutUserName = "remember_about_user";

        /**
         * @brief The rules every chat has: the calls the gate allows without asking the session.
         *
         * A plan reaches nothing, and each file it changes and command it runs is asked about as any is
         * (AssistantInterface.md 7). The interview's tools keep what the person just said, so nothing is asked of them
         * twice. What is remembered of the person changes nothing outside Mila, shows in the chat, and is deleted in
         * Settings (AssistantPersonRecord.md 3).
         */
        [[nodiscard]] static Mila::Agents::ToolRules standingRules()
        {
            Mila::Agents::ToolRules rules;

            for ( const std::string_view name : { TaskPlan::kMakeName, TaskPlan::kUpdateName, TaskPlan::kChangeName, TaskPlan::kReadName,
                kRememberNameName, kSkipQuestionName, kRememberAboutUserName } )
            {
                rules.add( { std::string( name ), Mila::Agents::ToolPermission::Allow, {} } );
            }

            return rules;
        }
    };
}
