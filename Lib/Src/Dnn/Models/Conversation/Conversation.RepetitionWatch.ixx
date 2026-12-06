/**
 * @file Conversation.RepetitionWatch.ixx
 * @brief Watches a reply's reasoning and answer, as a ReplyReader routes them, for the same lines said over and over.
 */

export module Dnn.Models.Conversation.RepetitionWatch;

import std;
export import Dnn.Models.Conversation.Repetition;
export import Dnn.Models.Conversation.ReplyEvent;

namespace Mila::Dnn::Conversation
{
    /**
     * @brief Finds a block of 1 to 16 lines said three times in a row (RepetitionGuard.md 4.1).
     *
     * A line is the text between newlines, trimmed; blank lines are skipped. A block whose lines hold fewer than
     * 16 characters that are not whitespace must be said 16 times, so a run of closing braces never counts and a
     * short line said over and over does. Reasoning and answer are watched apart, and each is found once; a call's
     * arguments are never read, since file contents rightly repeat lines. The thresholds were set against every
     * recorded conversation (Notebooks/AgentLoops.md 7), where they found every loop and nothing else.
     */
    export class RepetitionWatch
    {
    public:

        // 16, not the 8 first measured: a loop alternating two wordings of one line repeats every 10 lines
        // (phase 1, run 48), and 16 found nothing else across every saved conversation.
        static constexpr std::size_t kMaxBlockLines = 16;
        static constexpr std::size_t kRepeats = 3;
        static constexpr std::size_t kShortBlockRepeats = 16;
        static constexpr std::size_t kShortBlockCharacters = 16;

        /**
         * @brief Read the next event of the reply.
         *
         * @return The repetition the event completed, once for each channel; empty otherwise.
         */
        std::optional<Repetition> feed( const ReplyEvent& event )
        {
            if ( event.kind == ReplyEvent::Kind::Reasoning )
            {
                return read( reasoning_, event.text, event.kind );
            }

            if ( event.kind == ReplyEvent::Kind::Answer )
            {
                return read( answer_, event.text, event.kind );
            }

            return std::nullopt;
        }

    private:

        static constexpr std::size_t kLinesKept = kMaxBlockLines * kShortBlockRepeats;

        struct Channel
        {
            std::string partial;
            std::deque<std::string> lines;

            // Each kept line's end: the channel's bytes through it, its newline not counted.
            std::deque<std::size_t> ends;
            std::size_t bytes{ 0 };
            bool found{ false };
        };

        Channel reasoning_;
        Channel answer_;

        static std::optional<Repetition> read( Channel& channel, std::string_view text, ReplyEvent::Kind kind )
        {
            std::optional<Repetition> result;

            for ( char character : text )
            {
                ++channel.bytes;

                if ( character != '\n' )
                {
                    channel.partial += character;
                    continue;
                }

                std::string line = trimmed( channel.partial );
                channel.partial.clear();

                if ( line.empty() || channel.found )
                {
                    continue;
                }

                channel.lines.push_back( std::move( line ) );
                channel.ends.push_back( channel.bytes - 1 );

                if ( channel.lines.size() > kLinesKept )
                {
                    channel.lines.pop_front();
                    channel.ends.pop_front();
                }

                if ( auto found = repeated( channel.lines ) )
                {
                    const std::size_t first_time_last_line =
                        channel.lines.size() - found->block_lines * found->repeats + found->block_lines - 1;

                    channel.found = true;
                    found->channel = kind;
                    found->channel_bytes = channel.bytes;
                    found->first_time_bytes = channel.ends[ first_time_last_line ];
                    result = std::move( found );
                }
            }

            return result;
        }

        /// The block the last lines repeat, when they repeat it often enough.
        static std::optional<Repetition> repeated( const std::deque<std::string>& lines )
        {
            const std::size_t count = lines.size();

            for ( std::size_t block = 1; block <= kMaxBlockLines && block <= count; ++block )
            {
                if ( repeatsAShorterBlock( lines, block ) )
                {
                    // Judged as the shorter block, so a short line said nine times is not a long block said three.
                    continue;
                }

                std::size_t characters = 0;

                for ( std::size_t index = 0; index < block; ++index )
                {
                    characters += visibleCharacters( lines[ count - 1 - index ] );
                }

                const std::size_t needed = characters >= kShortBlockCharacters ? kRepeats : kShortBlockRepeats;

                if ( count < block * needed )
                {
                    continue;
                }

                bool same = true;

                for ( std::size_t time = 1; same && time < needed; ++time )
                {
                    for ( std::size_t index = 0; index < block; ++index )
                    {
                        if ( lines[ count - 1 - index ] != lines[ count - 1 - index - block * time ] )
                        {
                            same = false;
                            break;
                        }
                    }
                }

                if ( same )
                {
                    return Repetition{ ReplyEvent::Kind::Reasoning, block, needed, lines.back(), 0, 0 };
                }
            }

            return std::nullopt;
        }

        /// The last `block` lines are a shorter block said over.
        static bool repeatsAShorterBlock( const std::deque<std::string>& lines, std::size_t block )
        {
            const std::size_t count = lines.size();

            for ( std::size_t shorter = 1; shorter < block; ++shorter )
            {
                if ( block % shorter != 0 )
                {
                    continue;
                }

                bool periodic = true;

                for ( std::size_t index = 0; periodic && index + shorter < block; ++index )
                {
                    periodic = lines[ count - 1 - index ] == lines[ count - 1 - index - shorter ];
                }

                if ( periodic )
                {
                    return true;
                }
            }

            return false;
        }

        static std::string trimmed( std::string_view text )
        {
            constexpr std::string_view kWhitespace = " \t\r\v\f";
            const auto first = text.find_first_not_of( kWhitespace );

            if ( first == std::string_view::npos )
            {
                return {};
            }

            const auto last = text.find_last_not_of( kWhitespace );

            return std::string( text.substr( first, last - first + 1 ) );
        }

        /// Characters that are not whitespace, a multi-byte UTF-8 character counted once.
        static std::size_t visibleCharacters( std::string_view line )
        {
            std::size_t characters = 0;

            for ( char character : line )
            {
                const auto byte = static_cast<unsigned char>( character );

                if ( ( byte & 0xC0 ) != 0x80 && byte != ' ' && byte != '\t' )
                {
                    ++characters;
                }
            }

            return characters;
        }
    };
}
