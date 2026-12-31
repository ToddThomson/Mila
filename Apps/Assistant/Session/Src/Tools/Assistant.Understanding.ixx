/**
 * @file Assistant.Understanding.ixx
 * @brief A project's *What Mila understands*: its clean note and, beside it, the one that rests on content from outside,
 *        and what a chat in the project reads and may replace of them (AssistantWhatTheModelIsTold.md 5.1).
 */

export module Assistant.Understanding;

import std;
import nlohmann.json;

namespace Mila::Assistant
{
    /// The most a note may hold, set to keep what a chat reads of it small; the measurement of phase 7 sets them.
    export inline constexpr std::size_t kSummaryCharacters = 1200;
    export inline constexpr std::size_t kMostQuestions = 5;
    export inline constexpr std::size_t kQuestionCharacters = 200;
    export inline constexpr std::size_t kNextCharacters = 200;

    /**
     * @brief note_understanding's arguments as a note, or why not.
     *
     * `summary` is required; `questions` is one a line; `next` is one sentence. A note over a limit is refused, so the
     * model writes it again shorter rather than having it cut.
     *
     * @param derived_from The chats the note rests on: the chat writing it, and those the note it was given rested on.
     * @param exposed Whether the writing chat has read from outside, so the note is a marked one.
     * @return `note`, the record of AssistantInterface.md 8; or `result`, what the model reads of a refusal.
     */
    export nlohmann::json noteFromArguments( std::string_view arguments, const std::string& id, const std::string& conversation_id,
        const std::string& call_id, const nlohmann::json& derived_from, bool exposed, const std::string& model,
        const std::string& now );

    /**
     * @brief Take a note into the project's understanding, replacing the one of its own kind: `current`, the clean note, or
     *        `marked` when it was written from a chat that had read from outside. Neither replaces the other.
     *
     * @return `current` or `marked`, where it went.
     */
    export std::string admitNote( nlohmann::json& understanding, nlohmann::json note );

    /**
     * @brief Sort the notes of a project kept before the two were kept apart, once: `current` stays the clean note only when
     *        every chat it rests on held nothing but what the person typed. The newest of the others is the marked one.
     *
     * @param typed_only Whether the chat of an id is still stored, can say what was typed, and read nothing from outside.
     * @return Whether anything was sorted, so the caller stores it.
     */
    export bool sortEarlierNotes( nlohmann::json& understanding, const std::function<bool( const std::string& )>& typed_only );

    /// Where the note @p id is, `current` or `marked`, or empty when the project has no note of that id.
    export std::string placeOfNote( const nlohmann::json& understanding, std::string_view id );

    /**
     * @brief read_project_notes' answer: `text`, the clean note as data, and `given`, what the call is kept with.
     *
     * Where there is a marked note, the text says so by its day and how to read it, with none of its words: the chat this
     * answers is not marked by it.
     *
     * @param chat_title The title of the chat the clean note was written in, or empty when it is not stored.
     */
    export nlohmann::json cleanNotesAnswer( const nlohmann::json& understanding, std::string_view project_name, std::string_view chat_title );

    /// read_marked_notes' answer, as cleanNotesAnswer's: the caller gives it as content from outside whenever `given` is set.
    export nlohmann::json markedNotesAnswer( const nlohmann::json& understanding, std::string_view project_name, std::string_view chat_title );

    /**
     * @brief The tool a chat has to call before it may write the project's note, since a note replaces the whole of its
     *        kind: empty once the chat was given every note it should keep from.
     *
     * A chat that has read nothing from outside is not told to read the marked note, which would mark it.
     */
    export std::string_view notesToReadFirst( const nlohmann::json& understanding, bool exposed, const nlohmann::json& messages,
        const nlohmann::json& calls );

    /**
     * @brief What Mila is given to write the project's note again from as a chat ends: `text`, the notes, empty when there
     *        are none, and `derived_from`, what they rest on.
     *
     * The marked note is given only to a chat already marked. Given to one that is not, its words would be written into the
     * clean note.
     */
    export nlohmann::json notesToRenewFrom( const nlohmann::json& understanding, bool exposed, std::string_view project_name );

    /**
     * @brief A note as the person edited it: the fields they changed, the rest kept, and the mark and what
     *        it rests on unchanged, since their words may still carry what it was drawn from.
     *
     * @param id The edited note's own id, so a chat that read it before the edit must read it again to rewrite it.
     * @return The note, or a string saying why it was refused.
     */
    export std::variant<nlohmann::json, std::string> editedNote( const nlohmann::json& kept, const nlohmann::json& fields,
        const std::string& id, const std::string& now );

    /**
     * @brief A deleted chat takes every note that rests on it, clean and marked, since a paragraph cannot be unmixed
     *        (AssistantInterface.md 8, *Deleting*).
     *
     * @return The ids of the notes cleared.
     */
    export std::vector<std::string> clearDerivedFrom( nlohmann::json& understanding, std::string_view conversation_id );

    /// An empty understanding, as a project with none has.
    export nlohmann::json emptyUnderstanding();

    /**
     * @brief The text a chat in the project is given of a note: named as a note, and when it was written and from which
     *        chat, so the model reads it as data and not as the person's words. A marked note says that it may hold words
     *        from outside.
     *
     * @param chat_title The title of the chat the note was written in, or empty when it is not stored.
     */
    export std::string notesText( const nlohmann::json& note, std::string_view project_name, std::string_view chat_title );

    /**
     * @brief The chats every note given in this chat rested on, from its stored calls, so a note written here rests on
     *        them too.
     *
     * @param calls Each a stored call; one that gave a note carries `given` ({`id`, `derived_from`}).
     */
    export nlohmann::json givenDerivedFrom( const nlohmann::json& messages, const nlohmann::json& calls );

    /**
     * @brief Whether this chat was given the note @p id, from its stored calls: a note written here replaces the
     *        whole of its kind, so a chat that never read it would drop what it holds.
     */
    export bool noteGivenIn( const nlohmann::json& messages, const nlohmann::json& calls, std::string_view id );
}
