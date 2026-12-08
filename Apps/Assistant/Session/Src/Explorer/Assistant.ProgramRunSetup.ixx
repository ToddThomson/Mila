/**
 * @file Assistant.ProgramRunSetup.ixx
 * @brief The container a run in a project's root goes through and the program folders it is given, opened once by
 *        each reader of the root that runs programs: the program runner and the git status reader.
 */

export module Assistant.ProgramRunSetup;

import std;
import Mila;

namespace Mila::Assistant
{
    /// The container and the program folders a run in a project's root is given (AssistantProjects.md 4.1, 4.6.1).
    export struct ProgramRunSetup
    {
        std::shared_ptr<const Mila::Agents::ProgramContainer> container;
        Mila::Agents::ProgramFolders programs;
    };
}
