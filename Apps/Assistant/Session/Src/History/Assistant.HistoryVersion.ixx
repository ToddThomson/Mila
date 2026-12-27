/**
 * @file Assistant.HistoryVersion.ixx
 * @brief One version in a project's history (AssistantProjects.md 3.1).
 */

export module Assistant.HistoryVersion;

import std;
import Assistant.VersionOrigin;

namespace Mila::Assistant
{
    /// The state of a project's files after one change. What it changed is ProjectHistory::changes().
    export struct HistoryVersion
    {
        std::string id;

        /// The version before it; empty for the first.
        std::string parent;

        std::chrono::sys_seconds time{};

        VersionOrigin origin;

        /// The version whose files a restore put back; empty for any other change.
        std::string restored_from;
    };
}
