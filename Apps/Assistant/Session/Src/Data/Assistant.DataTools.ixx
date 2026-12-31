/**
 * @file Assistant.DataTools.ixx
 * @brief The project's data tools (AssistantProjectApps.md 5, step 3b): list, describe, read and search the records in
 *        a project's `Data/`, answering a project's app and the model in its sessions alike.
 */

export module Assistant.DataTools;

import std;
import nlohmann.json;

namespace Mila::Assistant
{
    /**
     * @brief Answers `list_records`, `describe_record`, `read_record` and `search_records` from the records on disk.
     *
     * Code, not a model: every answer is read from the records `RecordMaker` wrote, newest first. A project's app asks
     * through `app.call` `{id, project, tool, arguments}`, answered with `app.result` `{id, result}` or `{id, problem}`,
     * and only for a tool its `App/app.json` names in `tools`, or, for a version the window is checking before it is
     * written, the `tools` the call carries; the model asks through the session's tools, for the
     * project its chat is in. A call that cannot be answered is refused in words, for whichever asked.
     *
     * The page's calls are answered on the thread that reads requests, as the explorer's are, since each reads a few
     * small files; the model's on the reply's thread. The projects are held under a lock for both.
     */
    export class DataTools
    {
    public:

        /// Who asks: the app is given a record's content whole, the model in parts it can read.
        enum class Caller
        {
            App,
            Model
        };

        /// A project the tools reach: its name, as results name it, and its folder.
        struct Project
        {
            std::string name;
            std::filesystem::path root;
        };

        /// A record as a search of the workspace looks through it (AssistantWhatTheModelIsTold.md 5).
        struct Searched
        {
            std::string id;

            /// When what it holds happened, as its reader wrote it, or empty.
            std::string when;

            /// Every word it holds, its file's name with them.
            std::string text;

            /// Whether its content is among them: one past what a search reads is not.
            bool whole{ true };
        };

        /// Each project by its id.
        using Projects = std::map<std::string, Project, std::less<>>;

        using Send = std::function<void( std::string_view type, nlohmann::ordered_json fields )>;

        static constexpr std::string_view kListName = "list_records";
        static constexpr std::string_view kDescribeName = "describe_record";
        static constexpr std::string_view kReadName = "read_record";
        static constexpr std::string_view kSearchName = "search_records";

        /// The most of a record's content given to the model in one part, in characters of its JSON.
        static constexpr std::size_t kModelPart = 16000;

        explicit DataTools( Send send );

        void setProjects( Projects projects );

        /// True when @p name is one of the four tools.
        [[nodiscard]] static bool isDataTool( std::string_view name );

        /// Takes `app.call`; false for a request of any other type.
        bool handle( const nlohmann::json& request );

        /**
         * @brief The answer to @p tool with @p arguments, asked in the project @p project.
         *
         * @throws std::invalid_argument with words for the caller when it cannot be answered: an unknown project, record
         *         or tool, or arguments that are not what the tool takes.
         */
        [[nodiscard]] nlohmann::ordered_json answer( std::string_view project, std::string_view tool, const nlohmann::json& arguments,
            Caller caller ) const;

        /// Give each record of the project @p project to @p look, newest first; none where it has no folder.
        void lookThrough( std::string_view project, const std::function<void( const Searched& )>& look ) const;

    private:

        [[nodiscard]] Project projectOf( std::string_view id ) const;

        [[nodiscard]] Projects projects() const;

        Send send_;
        mutable std::mutex mutex_;
        Projects projects_;
    };
}
