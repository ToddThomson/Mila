/**
 * @file Assistant.ProjectTree.ixx
 * @brief The Project Explorer's reading of a root (AssistantProjects.md 4.1 and 4.4): one folder's entries at a time,
 *        and the one way a path the page names becomes a path on disk, which never leaves the root.
 */

export module Assistant.ProjectTree;

import std;
import nlohmann.json;

namespace Mila::Assistant
{
    /// A folder of more entries than this is sent in pages (AssistantProjects.md 4.4).
    export constexpr std::size_t kTreePage = 500;

    /**
     * @brief The file or folder @p relative names under @p root, or nothing when it would leave the root.
     *
     * @p relative is UTF-8 with `/` between its parts, `""` for the root itself. Refused: an absolute path, a drive, a
     * backslash, an empty part, `.` or `..`, any part named `.git` or `.mila`, and a path whose links lead outside the
     * root. A path that does not exist yet is checked through the folder above it.
     */
    export std::optional<std::filesystem::path> pathInRoot( const std::filesystem::path& root, std::string_view relative );

    /**
     * @brief A folder's entries, folders first and then files, each by name whatever its case: `{path, entries:
     *        [{name, kind, ignored, exact}], start, total, ignored, problem}`.
     *
     * `kind` is `folder`, `file`, or `link` for a link, which is shown and never followed. `exact` is false for a name
     * that is not UTF-8, shown with its bytes escaped and not to be opened or renamed. Entries the ignore rules leave out
     * are listed only when @p with_ignored, marked `ignored`; `.git` and `.mila` never are. At most kTreePage entries
     * from @p start; `total` counts them all. `problem` says why a folder could not be read, or is null.
     */
    export nlohmann::json listFolder( const std::filesystem::path& root, std::string_view folder, bool with_ignored, std::size_t start );

    /**
     * @brief Why @p name cannot be a new name for a file or folder, or nothing when it can: one name and not a path, and
     *        one every platform's file system takes (AssistantProjects.md 9).
     */
    export std::optional<std::string> namingProblem( std::string_view name );
}
