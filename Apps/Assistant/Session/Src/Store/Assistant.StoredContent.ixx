/**
 * @file Assistant.StoredContent.ixx
 * @brief What a message holds, as a stored chat and the page read it (Specifications/Agents/Messages.md 8.3).
 */

export module Assistant.StoredContent;

import std;
import nlohmann.json;
import Assistant.ChatPictures;

import Mila;

namespace Mila::Assistant
{
    using Mila::Dnn::Conversation::Content;
    using Mila::Dnn::Conversation::ContentSource;
    using Mila::Dnn::Conversation::Role;

    /// A source as it is stored: `typed`, `pasted`, `dropped`, `attached`, `tool`, `model` or `program`.
    export std::string_view sourceName( ContentSource source );

    /// The source a name says. One nobody knows is pasted: a part never counts as the person's words by mistake.
    export ContentSource sourceNamed( std::string_view name );

    /// Whose words a message's own text is, by its role: the person's, the model's or a tool's.
    export ContentSource sourceOf( Role role );

    /**
     * @brief A message's content to store: a string when all of it is its role's own text, as every message was before it could
     *        hold more, and otherwise a list of parts, each with its source.
     *
     * Its pictures are kept with the chat first, so no message ever names a file that is not there.
     *
     * @throws std::runtime_error when a picture cannot be kept.
     */
    export nlohmann::json contentToJson( const Content& content, Role role, const std::string& chat, ChatPictures& pictures );

    /// The content a stored message holds. A picture whose file has gone is a line that says so.
    export Content contentFromJson( const nlohmann::json& stored, Role role, const std::string& chat, const ChatPictures& pictures );

    /// All the text a stored message holds, whoever wrote it.
    export std::string storedText( const nlohmann::json& message );

    /**
     * @brief The pieces of a stored message the person typed, each on its own, so words of two pieces never read as one.
     *
     * None of a chat stored before a message said where its parts came from: such a chat cannot tell a paste from typing, and
     * is marked `unmarked` as it opens.
     */
    export std::vector<std::string> typedPieces( const nlohmann::json& message );
}
