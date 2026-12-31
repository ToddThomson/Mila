/**
 * @file Assistant.ProjectPlan.ixx
 * @brief A project's one plan, kept in its `.mila` as `Plan.json` (AssistantMasterSession.md 4.4).
 */

export module Assistant.ProjectPlan;

import std;
import Assistant.TaskPlan;

namespace Mila::Assistant
{
    /**
     * @brief The plan of a project: its steps, and what is known of where they came from.
     *
     * A project has one plan, and no chat keeps a copy, so any chat in the project reads the same one and Mila closed in the
     * middle of a step finds it as it stood. It is written whole at every change.
     */
    export struct ProjectPlan
    {
        std::string id;             ///< Empty for no plan. The project's record names the plan Mila made for it.
        std::string made;           ///< When, in UTC.
        std::string updated;        ///< When it last changed.
        std::string conversation;   ///< The chat that last made, changed or marked it.
        bool exposed = false;       ///< Whether its words were written by a chat that had read from outside.
        TaskPlan steps;

        /**
         * @brief The plan kept in the project at @p root, or nothing when it holds none, or none that can be read.
         *
         * Only a file and a `.mila` that are the project's own are read, never what a link names.
         */
        [[nodiscard]] static std::optional<ProjectPlan> read( const std::filesystem::path& root );

        /**
         * @brief Keep this plan in the project at @p root in place of the one there; a plan with no steps leaves none.
         *
         * @throws std::invalid_argument when @p root is not a folder.
         * @throws std::runtime_error when it cannot be written.
         */
        void write( const std::filesystem::path& root ) const;

        /// Whether its words may be from outside: written by a chat that had read from there, or not the plan @p plan_id, which
        /// is the one Mila made for the project.
        [[nodiscard]] bool isFromOutside( std::string_view plan_id ) const;

        /**
         * @brief What a chat is given of the plan: when it was made, how far it came, and its steps.
         *
         * @param in_focus Whether the project is the one in focus, where the chat may go on with it.
         */
        [[nodiscard]] std::string described( std::string_view project_name, bool in_focus ) const;

        /// Takes the plan out of the project at @p root, and says whether there was one.
        static bool remove( const std::filesystem::path& root );

        /// Moves the plan kept in the folder at @p from, when there is one, to the project's new folder at @p to.
        /// @throws As write() does, the plan then left where it was.
        static void move( const std::filesystem::path& from, const std::filesystem::path& to );
    };
}
