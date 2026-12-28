/**
 * @file TextSegment.ixx
 * @brief How a tokenizer reads one stretch of a text.
 */

export module Data.TextSegment;

import std;

namespace Mila::Data
{
    /**
     * @brief A stretch of a text, following the one before it, and what a tokenizer may read in it.
     *
     * A text that mixes a template's own markers with words from elsewhere is given as segments, so that a marker
     * spelled out in the words is encoded as the characters it is written with and never as the marker's token.
     */
    export struct TextSegment
    {
        std::size_t length{ 0 };        ///< Bytes of the text.
        bool special_tokens{ false };   ///< A special token spelled out here is that token.
        bool joined{ true };            ///< Its first bytes may share a token with the end of the segment before it.
    };
}
