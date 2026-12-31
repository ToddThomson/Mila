/**
 * @file Assistant.UnaskedRule.ixx
 * @brief Why a tool call runs with no question to the person (AssistantInterface.md 5.6).
 */

export module Assistant.UnaskedRule;

namespace Mila::Assistant
{
    /// The rule that lets a call run unasked. A call none of these covers is asked about.
    export enum class UnaskedRule
    {
        /// It needs what the place in focus lacks, so it reaches nothing and its result says what is missing.
        CannotRunHere,

        /// A chat that has a folder asked for one: the call says which it has.
        FolderHeld,

        /// A project's work asked for the project's own folder, which the person agreed to with the project.
        ProjectFolder,

        /// The workspace searched, or something found in it opened, in a chat that has read nothing from outside, or in the
        /// place in focus alone (AssistantWhatTheModelIsTold.md 5.4).
        SearchOfWorkspace,

        /// The date, the time and where the person is.
        WhereAndWhen,

        /// How a program ended that the person was asked about when it was run.
        ProgramResult,

        /// A file read in the project's own folder, or written there at *Read and change*.
        ProjectFile,

        /// The records of the project in focus.
        ProjectRecords,

        /// A command with no network in the project's own folder, once the person allowed them for this chat.
        CommandAllowedForChat,

        /// A project made or changed or a chat renamed, in a chat that has read nothing from outside.
        WorkspaceChange,

        /// Instructions suggested for a project, which wait for the person and change nothing until they agree.
        SuggestedInstructions,

        /// One of the project's notes read or rewritten; one written after reading from outside never replaces the clean one.
        ProjectNote,

        /// A place opened that is not one of several the person has to choose between.
        OpenPlace,

        /// A tool that works in a folder, in a chat that has none, so its grant refuses it.
        NoFolder
    };
}
