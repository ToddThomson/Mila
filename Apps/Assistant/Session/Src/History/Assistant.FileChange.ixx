/**
 * @file Assistant.FileChange.ixx
 * @brief One file a version added, changed or removed (AssistantProjects.md 3.1).
 */

export module Assistant.FileChange;

import std;

namespace Mila::Assistant
{
    export struct FileChange
    {
        enum class Kind
        {
            Added,
            Changed,
            Removed
        };

        /// Relative to the project's folder, in UTF-8 with `/` between its parts.
        std::string path;

        Kind kind{ Kind::Changed };
    };
}
