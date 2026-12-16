/**
 * @file Assistant.ProjectApp.ixx
 * @brief A project's app as it is on disk, in its visible `App/` (AssistantProjectApps.md 4.2): `app.html` and
 *        `app.json`.
 */

export module Assistant.ProjectApp;

import std;
import nlohmann.json;

namespace Mila::Assistant
{
    /// An app's document larger than this is not shown: an app is a page Mila wrote, its data the project's.
    export constexpr std::uintmax_t kLargestAppDocument = 4ull * 1024 * 1024;

    /**
     * @brief The app in @p root's `App/`, as `app.loaded` gives it to the page: `{name, html, kit}`, or null when the
     *        project has none.
     *
     * `name` and `kit` are `app.json`'s, the name the project's folder's when it names none, and `kit` null for an app
     * drawn without the kit. An `app.html` too large or not readable is no app.
     */
    export nlohmann::json readProjectApp( const std::filesystem::path& root );

    /**
     * @brief The name of the app in @p root's `App/`, as readProjectApp would give it, or null when the project has
     *        none: what the Workspace lists for each project's app, its document not read.
     */
    export nlohmann::json projectAppName( const std::filesystem::path& root );

    /// The icons an app may name in `app.json`, each drawn by the window in the mark's colours: the Workspace's launcher
    /// shows every project's app by its name and one of these (Todd, 2026-12-16: "Apps would need a name and icon").
    export inline constexpr std::array<std::string_view, 16> kAppIcons{ "book", "chart", "calendar", "heart", "leaf", "coin", "map",
        "music", "camera", "star", "bug", "home", "flask", "globe", "list", "pulse" };

    /// The icon `app.json` in @p root's `App/` names, when it is one of kAppIcons, or null.
    export nlohmann::json projectAppIcon( const std::filesystem::path& root );
}
