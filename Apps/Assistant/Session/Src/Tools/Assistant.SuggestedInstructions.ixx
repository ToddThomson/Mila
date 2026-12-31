/**
 * @file Assistant.SuggestedInstructions.ixx
 * @brief The instructions Mila suggests for a project: whose a project's instructions are, and what is left out of a search
 *        until the person agrees (AssistantWhatTheModelIsTold.md 6).
 */

export module Assistant.SuggestedInstructions;

import std;
import nlohmann.json;

namespace Mila::Assistant
{
    /// The `kind` of the record kept on the change_project call that suggested instructions. Its `state` is `waiting`, `used`,
    /// `declined` or `replaced`.
    export constexpr std::string_view kInstructionsOffer = "instructions";

    /**
     * @brief Whether the project's journal shows that the person wrote exactly these instructions, or agreed to them.
     *
     * The last entry that changed them decides. A project's starting record says what they were and not who wrote them, so
     * one that holds others means they changed unseen.
     */
    export bool instructionsAreThePersons( std::span<const nlohmann::json> entries, std::string_view instructions );

    /**
     * @brief Whether a reply of Mila's, as stored, suggested instructions the person has not agreed to.
     *
     * A call stored before suggestions waited says nothing of the person's agreement, so it counts as not agreed to.
     */
    export bool suggestsUnagreedInstructions( const nlohmann::json& message );

    /**
     * @brief Set what became of the suggestion @p id on the call that made it.
     *
     * @param calls A reply's stored calls, or anything else, which holds none.
     * @return False when no call there made it.
     */
    export bool settleSuggestionOnCalls( nlohmann::json& calls, std::string_view id, std::string_view state );

    /// The same in a chat's stored messages.
    export bool settleSuggestionInMessages( nlohmann::json& messages, std::string_view id, std::string_view state );

    /// Whether a change_project call asks for nothing but instructions, which only wait for the person.
    export bool onlySuggestsInstructions( std::string_view arguments );
}
