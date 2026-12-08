/**
 * @file Assistant.BuildIdentity.ixx
 * @brief What identifies one build of a program, so a grant holds for that build alone (AssistantProjects.md 4.6.1).
 */

export module Assistant.BuildIdentity;

import std;

namespace Mila::Assistant
{
    /**
     * @brief One build of a program: the program and every library beside it that it may load.
     *
     * `identity` is the SHA-256 of a line `name sha256` for each of those files, sorted by name, so a change to the
     * program or to any of them is a new build; `libraries` names the libraries. On Windows the libraries are the `.dll`
     * files in the program's folder, on Linux the `.so` files, on macOS the `.dylib` files, and an application bundle is
     * every file it holds.
     */
    export struct BuildIdentity
    {
        std::string identity;
        std::vector<std::string> libraries;
    };

    /// The build @p program is now, or nothing when a file of it cannot be read.
    export std::optional<BuildIdentity> identifyBuild( const std::filesystem::path& program );
}
