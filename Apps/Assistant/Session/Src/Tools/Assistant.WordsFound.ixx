/**
 * @file Assistant.WordsFound.ixx
 * @brief Which of the words looked for a text holds, and how (AssistantWhatTheModelIsTold.md 5.3).
 */

export module Assistant.WordsFound;

import std;

namespace Mila::Assistant
{
    /// What SoughtWords found in one text. A bit of a mask is a word, by its place among those looked for.
    export struct WordsFound
    {
        /// The words the text holds as typed, but for case and accents.
        std::uint32_t as_typed{ 0 };

        /// Those it holds in another form alone.
        std::uint32_t as_form{ 0 };

        /// Where the first word it holds stands, in bytes, one as typed before any other form; npos when it holds none.
        std::size_t first{ std::string::npos };

        /// For each word, the first other form of it the text holds, as it is written there, or empty.
        std::vector<std::string> forms;

        [[nodiscard]] std::uint32_t held() const noexcept
        {
            return as_typed | as_form;
        }
    };
}
