/**
 * @file UnicodeClass.ixx
 * @brief The classes of character the BPE families' split patterns name: letters, numbers, marks and white space.
 */

export module Data.UnicodeClass;

import std;

namespace Mila::Data
{
    /**
     * @brief What a split pattern can ask of a character. No character is in two of them.
     */
    export enum class UnicodeClass : std::uint8_t
    {
        Other,   ///< Everything else: punctuation, symbols, controls and code points not assigned.
        Letter,  ///< Categories L
        Number,  ///< Categories N
        Mark,    ///< Categories M, the combining marks
        Space    ///< Unicode's White_Space
    };

    /**
     * @brief The class of a code point, by Unicode 16.0, the version HuggingFace's `tokenizers` 0.22 splits by.
     */
    export UnicodeClass unicodeClass( char32_t code_point ) noexcept;
}
