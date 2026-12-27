/**
 * @file Assistant.VersionOrigin.ixx
 * @brief Who made the change a version of a project records, and for Mila's, during what (AssistantProjects.md 3.1).
 */

export module Assistant.VersionOrigin;

import std;

namespace Mila::Assistant
{
    /**
     * @brief Mila's change or the person's, and for Mila's where it came from, each empty when there is none.
     *
     * Ids alone: the history lies in the project's folder, which may be synced, and nothing said in a conversation is
     * written there.
     */
    export struct VersionOrigin
    {
        bool by_mila{ false };

        std::string chat;
        std::string call;
        std::string model;
        std::string step;
    };
}
