/**
 * @file Conversation.Repetition.ixx
 * @brief Where a reply fell into saying the same lines over, as RepetitionWatch found it.
 */

export module Dnn.Models.Conversation.Repetition;

import std;
import Dnn.Models.Conversation.ReplyEvent;

namespace Mila::Dnn::Conversation
{
    /**
     * @brief A block of lines said again and again in a row, on one channel of a reply.
     */
    export struct Repetition
    {
        /// ReplyEvent::Kind::Reasoning or ReplyEvent::Kind::Answer.
        ReplyEvent::Kind channel{ ReplyEvent::Kind::Reasoning };

        /// How many lines the repeated block holds, 1 to 16.
        std::size_t block_lines{ 0 };

        /// How many times in a row the block had been said when it was found.
        std::size_t repeats{ 0 };

        /// The block's last line, trimmed.
        std::string line;

        /// Where it was found: the bytes of the channel's text read by then.
        std::size_t channel_bytes{ 0 };

        /// Where the block's first time in the run ends: the bytes of the channel's text through its last line, the
        /// newline after it not counted. What follows is the block said again.
        std::size_t first_time_bytes{ 0 };
    };
}
