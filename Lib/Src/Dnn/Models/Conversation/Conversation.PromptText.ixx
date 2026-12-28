/**
 * @file Conversation.PromptText.ixx
 * @brief Text written from a chat template's own markers and a conversation's words, which it keeps apart.
 */

export module Dnn.Models.Conversation.PromptText;

import std;
export import Data.TextSegment;

namespace Mila::Dnn::Conversation
{
    /**
     * @brief A template's rendering, with which of its text is the template's and which the conversation's.
     *
     * The two are written with the same characters, so once they are one string a page, a file or a message that spells
     * out `<|im_end|>` ends its turn as the template would. Kept apart, the tokenizer reads a marker only where the
     * template wrote one (Data::Tokenizer::encodeSegments).
     */
    export struct PromptText
    {
        std::string text;

        /// The text's segments in order, covering it exactly.
        std::vector<Data::TextSegment> segments;

        /// Whether a token may span two segments: true for a model trained on its template as one string, false for one
        /// trained on each segment's own tokens.
        bool joins_segments{ true };

        /// Add text the template itself writes, whose markers are markers.
        void markup( std::string_view added )
        {
            add( added, true );
        }

        /// Add text the conversation brings: a message, a tool's result or schema, a call's name or arguments.
        void data( std::string_view added )
        {
            add( added, false );
        }

        /// Add what @p other holds from @p begin on, each part as what it is there.
        void append( const PromptText& other, std::size_t begin = 0 )
        {
            std::size_t position = 0;

            for ( const Data::TextSegment& segment : other.segments )
            {
                const std::size_t end = position + segment.length;

                if ( end > begin )
                {
                    const std::size_t from = std::max( position, begin );
                    add( std::string_view( other.text ).substr( from, end - from ), segment.special_tokens );
                }

                position = end;
            }
        }

    private:

        void add( std::string_view added, bool special_tokens )
        {
            if ( added.empty() )
            {
                return;
            }

            text += added;

            if ( joins_segments && !segments.empty() && segments.back().special_tokens == special_tokens )
            {
                segments.back().length += added.size();
            } else {
                segments.push_back( { added.size(), special_tokens, joins_segments } );
            }
        }
    };
}
