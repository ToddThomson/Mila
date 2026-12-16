/**
 * @file Assistant.AppChanges.ixx
 * @brief How Mila reads and changes a project's app (AssistantProjectApps.md 4.6, step 4): `read_app` and `write_app`,
 *        a new version checked by the window in a hidden frame before it replaces the one in `App/`.
 */

export module Assistant.AppChanges;

import std;
import nlohmann.json;

namespace Mila::Assistant
{
    /**
     * @brief Reads a project's `App/` for the model, and writes a new version of it only once the window has loaded it and
     *        reported no problem.
     *
     * The kit is the page's, so the page tells the session which version it has and the description written for the
     * model, as `app.kit` `{version, description}`, when it starts. A change is checked by a round trip to the page:
     * `app.check` `{id, project, app: {name, html, kit}, tools}` out, `app.checked` `{id, problems}` back, where
     * `problems` lists what went wrong in words and is empty for a version that loaded. With no window there is nothing
     * to check in, so nothing is changed.
     *
     * `handle` runs on the thread that reads requests and `change` on the reply's, which waits on the answer.
     */
    export class AppChanges
    {
    public:

        using Send = std::function<void( std::string_view type, nlohmann::ordered_json fields )>;

        static constexpr std::string_view kReadName = "read_app";
        /// Named change_app until 2026-12-12: it makes the first version as well (Todd: "it is creating").
        static constexpr std::string_view kChangeName = "write_app";

        /// How long a change waits for the window's check.
        static constexpr std::chrono::seconds kCheckWait{ 30 };

        /// What a change came to: whether the new version was kept, the words for the model, and the app as `app.loaded`
        /// gives it when it was kept.
        struct Outcome
        {
            bool kept{ false };
            std::string text;
            nlohmann::json app;
        };

        /// @param wait How long a change waits for the window's check; kCheckWait but in a test.
        explicit AppChanges( Send send, std::chrono::milliseconds wait = kCheckWait );

        /// Takes `app.kit` and `app.checked`; false for a request of any other type.
        bool handle( const nlohmann::json& request );

        /**
         * @brief `read_app`'s answer for the project in @p root: the app's `app.html` and `app.json`, and the kit's version
         *        and description, or what is missing.
         */
        [[nodiscard]] nlohmann::ordered_json read( const std::filesystem::path& root ) const;

        /**
         * @brief `write_app`: the new version made from @p arguments (`html` whole or `edits` to the one there,
         *        `name`, `tools`), checked by the window, and written to @p root's `App/` only when it loaded.
         *
         * @param project The project's id, which names the check's frame.
         * @param stop A stop of the reply, which ends the wait with nothing changed.
         * @throws std::invalid_argument with words for the model when the arguments cannot make a version.
         */
        Outcome change( std::string_view project, const std::filesystem::path& root, const nlohmann::json& arguments, std::stop_token stop );

        /**
         * @brief `write_app`'s arguments for a `write_file` or `edit_file` call @p arguments that writes @p root's
         *        `App/app.html`, or nothing for any other call.
         *
         * The app is a file in the project, so the file tools reach it, and a version written by them was neither checked
         * nor shown (Todd's Ants app, 2026-12-16): such a write is made as `write_app` makes it (Todd, the same day).
         */
        [[nodiscard]] static std::optional<nlohmann::json> fromFileTool( std::string_view tool, const nlohmann::json& arguments,
            const std::filesystem::path& root );

    private:

        Send send_;
        std::chrono::milliseconds wait_;
        mutable std::mutex mutex_;
        std::condition_variable_any answered_;

        // The page's kit, once it has said: its version, and its description for the model.
        int kit_version_{ 0 };
        std::string kit_description_;

        // The check waited on, and its answer once it came.
        std::string waiting_;
        std::optional<std::vector<std::string>> problems_;
        std::uint64_t next_check_{ 1 };
    };
}
