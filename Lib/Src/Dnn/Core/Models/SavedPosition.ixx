/**
 * @file SavedPosition.ixx
 * @brief The positions a network keeps for a later return, for prompt-prefix reuse.
 */

export module Dnn.SavedPosition;

import std;

namespace Mila::Dnn
{
    /**
     * @brief Which of the positions a network keeps (LanguageModelNetwork::savePosition). One of each is held at a time.
     */
    export enum class SavedPosition
    {
        /// The end of the last prompt: where the conversation's next prompt resumes when it parts from the reply.
        PromptEnd,

        /// The end of what other prompts begin with too, a system prompt and its tools: where another conversation
        /// resumes (GenerateParams::shared_prefix).
        SharedPrefix
    };

    /// Every saved position, for a loop over them and for the arrays indexed by one.
    export inline constexpr std::array kSavedPositions{ SavedPosition::PromptEnd, SavedPosition::SharedPrefix };

    export constexpr std::size_t indexOf( SavedPosition which ) noexcept
    {
        return static_cast<std::size_t>( which );
    }
}
