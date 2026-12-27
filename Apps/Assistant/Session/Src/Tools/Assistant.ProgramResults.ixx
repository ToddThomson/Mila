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
     * @brief The endings of programs with a window that chats ran, each kept until the model reads it with
     *        `program_result`: placed in a reply of Mila's own as the program closes, or in the chat's next one.
     *
     * Written by the thread a run ends on and read by the session's; every member is safe from either.
     */
    export class ProgramResults
    {
    public:

        /// One program's ending as the model reads it, and whether its work failed.
        struct Ending
        {
            std::string text;
            bool failed{ false };
        };

        /// Keeps how the program at @p path that @p chat ran ended, in place of an earlier ending there.
        void closed( std::string chat, std::string path, Ending ending );

        /// How the latest run of @p path in @p chat ended, now read; nothing when none has ended.
        std::optional<Ending> read( std::string_view chat, std::string_view path );

        /// The paths in @p chat whose ending the model has not read, the first ended first.
        std::vector<std::string> unread( std::string_view chat ) const;

    private:

        struct Kept
        {
            std::string chat;
            std::string path;
            Ending ending;
            bool read{ false };
        };

        mutable std::mutex mutex_;
        std::vector<Kept> kept_;
    };
}
