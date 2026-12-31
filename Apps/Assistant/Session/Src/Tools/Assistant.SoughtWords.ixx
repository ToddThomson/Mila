/**
 * @file Assistant.SoughtWords.ixx
 * @brief The words a search looks for, and finding them in a text (AssistantWhatTheModelIsTold.md 5.3).
 */

export module Assistant.SoughtWords;

import std;
import Assistant.WordsFound;

namespace Mila::Assistant
{
    /**
     * @brief The words of a search, matched with no difference of case or accents.
     *
     * A word of three letters or more finds each word that begins with it, and the shorter word it begins with itself, where
     * the ending it has more is at most three letters and at least four are left, or one letter and three are left. That is a
     * rule about letters and knows no language. A number, or a word of one or two letters, is found only as typed. A run of
     * writing that puts no spaces between words is found wherever it stands.
     */
    export class SoughtWords
    {
    public:

        /// The most words one search looks for; the rest are passed over.
        static constexpr std::size_t kMost = 32;

        /// @param words As the model wrote them. Words any text may hold, such as *the*, are left out unless there are no others.
        explicit SoughtWords( std::string_view words );

        /// Each word as it was typed.
        [[nodiscard]] const std::vector<std::string>& typed() const noexcept { return typed_; }

        [[nodiscard]] WordsFound in( std::string_view text ) const;

    private:

        std::vector<std::string> typed_;

        // A word's letters, folded; for writing with no spaces, the run of its characters.
        std::vector<std::u32string> folded_;
    };
}
