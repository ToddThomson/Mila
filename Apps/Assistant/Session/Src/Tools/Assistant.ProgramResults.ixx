/**
 * @file Assistant.ProgramResults.ixx
 * @brief How each program with a window that a chat ran beside Mila ended, kept until the model has read it
 *        (Apps/Assistant/AssistantWindowPrograms.md 3).
 */

export module Assistant.ProgramResults;

import std;

namespace Mila::Assistant
{
    /**
     * @brief The endings of programs with a window that chats ran. The app tells the model that one ended, in a reply of
     *        Mila's own as the program closes or with the person's next message, and the model reads how with
     *        `program_result`.
     *
     * Written by the thread a run ends on and read by the session's; every member is safe from either.
     */
    export class ProgramResults
    {
    public:

        /// One program's ending as the model reads it, whether its work failed, the app's own line that it ended, which
        /// holds nothing the program printed, and whether the text says more than the line: what it printed, a file kept from it, or why it did not run.
        struct Ending
        {
            std::string text;
            bool failed{ false };
            std::string line;
            bool says_more{ false };
        };

        /// Keeps how the program at @p path that @p chat ran ended, in place of an earlier ending there.
        void closed( std::string chat, std::string path, Ending ending );

        /// How the latest run of @p path in @p chat ended, now known to the model; nothing when none has ended.
        std::optional<Ending> read( std::string_view chat, std::string_view path );

        /// The endings in @p chat the model has neither read nor been told of, each with its path, the first ended first.
        std::vector<std::pair<std::string, Ending>> untold( std::string_view chat ) const;

        /// The model was told that @p path in @p chat ended.
        void told( std::string_view chat, std::string_view path );

    private:

        struct Kept
        {
            std::string chat;
            std::string path;
            Ending ending;
            bool told{ false };
        };

        mutable std::mutex mutex_;
        std::vector<Kept> kept_;
    };
}
