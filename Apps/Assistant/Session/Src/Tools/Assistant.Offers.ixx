/**
 * @file Assistant.Offers.ixx
 * @brief What `make_project` and `move_to_project` would do, checked before they do it, and the record each keeps on
 *        the call that did it (AssistantInterface.md 5.4 and 6).
 */

export module Assistant.Offers;

import std;
import nlohmann.json;

namespace Mila::Assistant
{
    /**
     * @brief make_project's project: the one named, gathering the asking chat and the chats the model named.
     *
     * Each line of `chats` names one chat by its title or words from it, matched as open_place matches; a chat in a
     * project is never gathered, nor one that several fit. Nothing is made for a name a project already has, or from a
     * chat in a project that would gather it.
     *
     * @param chats `conversations.list`'s items.
     * @param open_chat The asking chat, which is gathered first unless @p gathers_asking is false.
     * @param names_allowed False in a chat that has read from outside: the model is told no title it did not write.
     * @param gathers_asking False for a project made to hold other work, which leaves the asking chat where it is.
     * @return `offer` (`kind`, `name`, `purpose`, `chats` [{`id`, `title`}]), `gathers` (the chats in words, for the
     *         model) and `not_gathered` (empty, or why a named chat was left out); or `offer` null and `result`, what
     *         the model reads, when nothing can be made.
     */
    export nlohmann::json projectToMake( std::string_view arguments, const nlohmann::json& chats,
        std::span<const nlohmann::json> projects, std::string_view open_chat, bool names_allowed, bool gathers_asking = true );

    /**
     * @brief What make_project's card shows the person in a chat that has read from outside, where it is asked before
     *        it runs: the project's name and purpose, the folder it would be made in, and whether its sessions work on
     *        files there (AssistantProjects.md 7.4, 10.1).
     *
     * @param folder The folder makeProjectFolder would make for the name now, in UTF-8; empty when there is none to
     *        show.
     * @return `name`, `purpose`, `folder` and `files`; `name` empty when the call names none, which the call refuses.
     */
    export nlohmann::json projectProposal( std::string_view arguments, std::string_view folder );

    /**
     * @brief The project move_to_project's words name, exactly one, as open_place matches a project.
     *
     * @return `project` ({`id`, `name`}), or `result`, what the model reads when none or several fit.
     */
    export nlohmann::json projectForMove( std::string_view arguments, std::span<const nlohmann::json> projects, bool names_allowed );

    /// Every record in a stored chat's messages, each with the `message` and `call_id` it is kept on, oldest first.
    export nlohmann::json offersIn( const nlohmann::json& messages );

    /// The record kept on the call @p call_id, in place, or null when no call there has one.
    export nlohmann::json* offerOnCall( nlohmann::json& messages, std::string_view call_id );

    /**
     * @brief Whether a project Mila made can still be undone: nothing has happened in it since but the moves that made
     *        it, and no project has been made after it.
     */
    export bool projectUndoable( const nlohmann::json& project, std::span<const nlohmann::json> history,
        std::span<const nlohmann::json> projects );
}
