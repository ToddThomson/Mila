/**
 * @file Assistant.RecordMaker.ixx
 * @brief Keeps a project's records up to date with its originals (AssistantProjectApps.md 5, step 3): what is new or
 *        changed is sent to the page to be read, what comes back is written to `Data/`, and what is gone is removed.
 */

export module Assistant.RecordMaker;

import std;
import nlohmann.json;
import Assistant.ProjectData;

namespace Mila::Assistant
{
    /// The base64 of @p bytes, as `data.read` carries an original's bytes to the page.
    export std::string base64Of( std::string_view bytes );

    /**
     * @brief The session's side of making records, answered on a thread of its own so neither the reading thread nor a
     *        reply waits on a walk of a project's folder or a file's hash.
     *
     * Takes `data.readers` (the readers the page runs, `{readers: [{name, version, extensions}]}`), `data.scan`
     * `{project}`, `data.read_result` `{id, record}` or `{id, problem}`, and `app.open` `{project}`, which is answered
     * with `app.loaded` from the project's `App/` and brings its records up to date, as opening a project does. Sends
     * `data.read` `{id, project, path, reader, bytes}` for each original to read, and `data.changed` `{project}` when a
     * project's records changed.
     *
     * A project held to read only is not written to, so it has no records. Nothing is read until the page has said which
     * readers it runs, since with no window there is none.
     */
    export class RecordMaker
    {
    public:

        using Send = std::function<void( std::string_view type, nlohmann::ordered_json fields )>;

        /// Each project's root by the project's id: its folder, and whether it is held to read and change.
        using Roots = std::map<std::string, std::pair<std::filesystem::path, bool>, std::less<>>;

        explicit RecordMaker( Send send );

        ~RecordMaker();

        RecordMaker( const RecordMaker& ) = delete;
        RecordMaker& operator=( const RecordMaker& ) = delete;

        void setRoots( Roots roots );

        /// Takes one of its requests; false for a request of any other type.
        bool handle( const nlohmann::json& request );

    private:

        struct Reader
        {
            std::string name;
            int version{ 0 };
        };

        /// An original sent to the page to be read, until its result comes back.
        struct Pending
        {
            std::string project;
            std::filesystem::path root;
            ProjectData::Source source;
        };

        void work( std::stop_token stop );

        void scan( const std::string& project );

        void finish( const nlohmann::json& result );

        Send send_;

        std::mutex mutex_;
        std::condition_variable_any wake_;
        Roots roots_;
        std::map<std::string, Reader, std::less<>> readers_;
        bool readers_known_{ false };
        std::set<std::string, std::less<>> waiting_for_readers_;
        std::deque<nlohmann::json> jobs_;

        // The worker's alone.
        std::map<std::string, Pending, std::less<>> pending_;
        std::uint64_t next_read_{ 1 };

        // Last, so it is joined before anything it uses is destroyed.
        std::jthread worker_;
    };
}
