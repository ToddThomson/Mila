/**
 * @file Assistant.WindowRuns.ixx
 * @brief The programs with a window running beside Mila: each said to the window and the page as it opens and closes,
 *        ended on the person's End, and ended with Mila (Apps/Assistant/AssistantWindowPrograms.md 5, 6).
 */

export module Assistant.WindowRuns;

import std;
import nlohmann.json;
import Mila;

namespace Mila::Assistant
{
    /**
     * @brief Every program with a window running beside Mila, whether a chat's `run_program` or the Programs list ran it.
     *
     * A run is said with `program.window_opened` {run, project, chat, path, name} as it starts and
     * `program.window_closed` {run, project, chat, path, name, exit_code, ended, problem} once it ends; the window keeps
     * Mila's own window from screen capture between the two. `program.end` {run} is the person's End. Every run still
     * going when this goes is ended and waited for, so a program never outlives Mila (the default, 2026-12-16).
     */
    export class WindowRuns
    {
    public:

        using Send = std::function<void( std::string_view type, nlohmann::ordered_json fields )>;

        /// The run itself, given the token that ends it: a grant's or a container's runBeside.
        using Body = std::function<Mila::Agents::ProgramResult( std::stop_token )>;

        /// What the page knows a run by: a project's id and the program's path in it, empty for a chat's run; the chat
        /// whose call ran it, empty for the Programs list's; and the program's name.
        struct Named
        {
            std::string project;
            std::string path;
            std::string name;
            std::string chat;
        };

        /// Told once a run started by start() has ended, with its result, or with nothing and why it could not run.
        /// Never told for a run ended as this goes, since Mila is closing.
        using Closed = std::function<void( const Named& named, const Mila::Agents::ProgramResult* result, std::string_view problem )>;

        explicit WindowRuns( Send send );

        WindowRuns( const WindowRuns& ) = delete;
        WindowRuns& operator=( const WindowRuns& ) = delete;

        /// Ends every run still going and waits for each started by start().
        ~WindowRuns();

        /**
         * @brief Runs one and waits for it, said as it opens and closes; ended by `stop`, by the person's End or as this
         *        goes.
         *
         * @throws whatever the body throws, once its close has been said.
         */
        Mila::Agents::ProgramResult run( const Named& named, const Body& body, std::stop_token stop );

        /// Runs one on a thread of its own, for a request answered on the reading thread or a call that does not wait for
        /// the window to close; its end is said as run()'s is, and told to @p closed.
        void start( Named named, Body body, Closed closed = {} );

        /// Answers `program.end`; false for a request of any other type.
        bool handle( const nlohmann::json& request );

        /// Ends the run, if it is still going. @return False when no such run is going.
        bool end( std::uint64_t run );

        /// How many are going.
        std::size_t running() const;

        /// Whether @p chat's run of the program at @p path is still going.
        bool going( std::string_view chat, std::string_view path ) const;

    private:

        struct Going
        {
            Named named;
            std::stop_source stop;
        };

        struct Detached
        {
            std::jthread thread;
            std::shared_ptr<std::atomic<bool>> done;
        };

        /// Keeps a run and says it opened; nothing when this is going.
        std::optional<std::pair<std::uint64_t, std::stop_source>> open( const Named& named );

        void close( std::uint64_t run, const Named& named, const Mila::Agents::ProgramResult* result, std::string_view problem );

        void runDetached( const Named& named, const Body& body, const Closed& closed, const std::shared_ptr<std::atomic<bool>>& done,
            std::stop_token stop );

        bool closing() const;

        Send send_;

        mutable std::mutex mutex_;
        std::map<std::uint64_t, Going> going_;
        std::uint64_t next_{ 1 };
        bool closing_{ false };
        std::vector<Detached> detached_;
    };
}
