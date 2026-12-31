/**
 * @file Assistant.ContentMarks.ixx
 * @brief Which of a stored chat's words rest on content from outside (AssistantWhatTheModelIsTold.md 5.2).
 */

export module Assistant.ContentMarks;

import std;
import nlohmann.json;

namespace Mila::Assistant
{
    /**
     * @brief Whether a stored chat has read from outside (AssistantInterface.md 5.6): its stored exposure holds a
     *        source, or, stored before exposure was, any tool result is in its turns.
     */
    export bool chatIsExposed( const nlohmann::json& conversation );

    /// Whether a stored chat can say which words of the message the person typed: one stored before that cannot.
    export bool saysWhatWasTyped( const nlohmann::json& conversation, const nlohmann::json& message );

    /**
     * @brief For each message of a stored chat, whether it is a reply Mila wrote with something from outside in the
     *        conversation. False for the person's, whose parts say themselves where they came from.
     *
     * A reply says so itself (`marked`). One stored before replies did is marked from the first thing the chat read from
     * outside on, where that can be matched to its place by the paste, the attachment or the call that brought it, and
     * otherwise wherever it stands.
     */
    export std::vector<bool> markedReplies( const nlohmann::json& conversation );

    /// Whether a chat's name may hold words from outside. The person's own never does.
    export bool nameIsMarked( const nlohmann::json& conversation );
}
