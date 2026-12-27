/**
 * @file GrantFolder.ixx
 * @brief One folder a grant reaches, whether a tool may write in it, and what in it no tool reaches.
 */

export module Agents.GrantFolder;

import std;
import Agents.FolderAccess;

namespace Mila::Agents
{
    /**
     * @brief A folder in a grant, as the application names it (ToolCalling.md 3.4).
     *
     * Everything under the folder's own final path is in the grant: what a name leads to is decided when it is
     * opened, not by the name.
     *
     * An off-limits folder is one the application keeps for itself inside it. No tool, and no program a tool runs,
     * reads, lists, changes, removes or renames it or anything in it, by any name. It must be there, and lie directly
     * inside every granted folder that holds it: a program that may write a folder can rename one within it, and would
     * reach a deeper off-limits folder by that name (ContainedPrograms.md 4.6.1).
     */
    export struct GrantFolder
    {
        std::filesystem::path folder;

        FolderAccess access{ FolderAccess::Read };

        std::vector<std::filesystem::path> off_limits{};
    };
}
