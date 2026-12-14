/**
 * @file Assistant.WorkspaceFolder.ixx
 * @brief Where the person's workspace is kept on each platform, and the folders and files inside it
 *        (AssistantInterface.md 8, *Where it is*).
 */

export module Assistant.WorkspaceFolder;

import std;

import Mila;

namespace Mila::Assistant
{
    /**
     * @brief The workspace when the window names none: the app's area of the person's Mila folder,
     *        `%LOCALAPPDATA%\Mila\Assistant` on Windows, `~/Library/Application Support/Mila/Assistant` on macOS,
     *        `~/.local/share/mila/assistant` on Linux. The model store is the folder's `Store`, beside it.
     */
    export std::filesystem::path defaultWorkspaceFolder()
    {
        return Mila::Distribution::resolveMilaArea( "Assistant" );
    }

    /**
     * @brief One JSON file per chat, each a stretch of the person's one conversation with Mila
     *        (AssistantMasterSession.md 3); Linux names its folders in lower case, as its own do.
     *
     * Not the `Conversations` folder chats were kept in before there was one conversation, which the session leaves
     * as it is and never reads (Todd, 2026-12-14: "There is no need to keep the old chats").
     */
    export std::filesystem::path chatsFolder( const std::filesystem::path& workspace )
    {
#if defined( _WIN32 ) || defined( __APPLE__ )
        return workspace / "Chats";
#else
        return workspace / "chats";
#endif
    }

    /// One folder per project, holding its record and its history.
    export std::filesystem::path projectsFolder( const std::filesystem::path& workspace )
    {
#if defined( _WIN32 ) || defined( __APPLE__ )
        return workspace / "Projects";
#else
        return workspace / "projects";
#endif
    }

    /**
     * @brief One folder per project, or per chat in no project, named by its id: where its commands' home, settings,
     *        caches and script lie (ContainedPrograms.md 4.7), so the person's folder keeps none of them.
     */
    export std::filesystem::path commandsFolder( const std::filesystem::path& workspace )
    {
#if defined( _WIN32 ) || defined( __APPLE__ )
        return workspace / "Commands";
#else
        return workspace / "commands";
#endif
    }

    /**
     * @brief One folder per project, named by its id: the home, settings and caches of the programs its builds made,
     *        apart from its commands' (AssistantProjects.md 4.6.1), so a program cannot leave settings a later command
     *        reads.
     */
    export std::filesystem::path programsFolder( const std::filesystem::path& workspace )
    {
#if defined( _WIN32 ) || defined( __APPLE__ )
        return workspace / "Programs";
#else
        return workspace / "programs";
#endif
    }

    /// The workspace's events that belong to no project.
    export std::filesystem::path activityFile( const std::filesystem::path& workspace )
    {
        return workspace / "activity.jsonl";
    }
}
