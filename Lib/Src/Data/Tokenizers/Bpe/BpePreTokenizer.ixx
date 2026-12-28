/**
 * @file BpePreTokenizer.ixx
 * @brief Splits text into pre-tokens as the GPT-2, Llama 3 and Qwen split patterns do.
 */

export module Data.BpePreTokenizer;

import std;
import Data.BpePreTokenizationMode;

namespace Mila::Data
{
    /**
     * @brief The split patterns of the byte-level BPE families, as a scanner.
     *
     * The patterns name Unicode classes (letters, numbers, marks), which no standard std::regex has, so each alternative
     * is written out here instead, in the pattern's order. BpePreTokenizationMode.ixx holds the patterns.
     */
    export class BpePreTokenizer
    {
    public:

        /**
         * @throws std::invalid_argument for a mode with no split pattern: None, Whitespace and SentencePiece.
         */
        explicit BpePreTokenizer( PreTokenizationMode mode );

        /**
         * @brief The pre-tokens of @p text, in order; together they are the whole of it.
         *
         * @param text UTF-8. A byte that is not part of a valid character is one of its own, neither letter nor space.
         */
        [[nodiscard]] std::vector<std::string> split( std::string_view text ) const;

        /// The pattern a mode splits by, or an empty string for a mode with none.
        [[nodiscard]] static std::string_view patternOf( PreTokenizationMode mode ) noexcept;

    private:

        PreTokenizationMode mode_;
    };
}
