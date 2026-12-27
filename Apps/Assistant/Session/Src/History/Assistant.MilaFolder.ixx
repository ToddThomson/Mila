/**
 * @file Assistant.MilaFolder.ixx
 * @brief A project's `.mila`, the folder of Mila's own that holds the project's history and plan (AssistantProjects.md 3.6).
 */

export module Assistant.MilaFolder;

import std;

namespace Mila::Assistant
{
    /**
     * @brief Where a project's `.mila` lies, its making, and its keeping from every program Mila runs.
     *
     * The container denies a folder by its path, so `.mila` is made before the first program that may write the project
     * runs: one made later would not be denied to a program already running, and a program could make it itself.
     */
    export struct MilaFolder
    {
        static constexpr std::string_view kName = ".mila";

        /// The project's plan in it (Assistant.ProjectPlan).
        static constexpr std::string_view kPlanName = "Plan.json";

        /**
         * @brief The project's `.mila`, made when it is not there, with a `.gitignore` that keeps it out of the person's
         *        own repository.
         *
         * @throws std::invalid_argument when @p root is not a folder.
         * @throws std::runtime_error when `.mila` cannot be made, or is a file or a link.
         */
        static std::filesystem::path make( const std::filesystem::path& root );

        /**
         * @brief What a program run in @p root is kept from: its `.mila`, when there is one.
         *
         * @param may_change Whether the program may write the folder: `.mila` is then made first.
         * @throws As make() does. A program is not run where its `.mila` cannot be kept from it.
         */
        [[nodiscard]] static std::vector<std::filesystem::path> offLimits( const std::filesystem::path& root, bool may_change );

        /// Whether @p folder holds nothing but, at most, a `.mila` with no history in it. A plan does not count: it is the
        /// project's, and goes with the project to another folder.
        [[nodiscard]] static bool isUnused( const std::filesystem::path& folder );

        /// Removes a folder that isUnused() and holds no plan, and says whether it went; any other is left as it is.
        static bool removeUnused( const std::filesystem::path& folder );
    };
}
