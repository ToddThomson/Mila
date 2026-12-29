/**
 * @file Conversation.CallCycle.ixx
 * @brief The same calls made round after round with nothing changing, found in a response's turns.
 */

export module Dnn.Models.Conversation.CallCycle;

import std;
import nlohmann.json;
export import Dnn.Models.Conversation.Turn;

namespace Mila::Dnn::Conversation
{
    /**
     * @brief A cycle of rounds a response made three times in a row (RepetitionGuard.md 4.2).
     */
    export struct CallCycle
    {
        /// How many rounds one cycle holds, 1 to 4.
        std::size_t rounds{ 0 };

        /// How many times in a row the cycle was made.
        std::size_t repeats{ 0 };

        /// The first call of the cycle's last round.
        std::string tool;
    };

    namespace Detail
    {
        struct Round
        {
            std::vector<std::pair<std::string, std::string>> calls;
            std::vector<const Content*> results;
        };

        /// Arguments as parsed JSON with its keys sorted, so the order the model wrote them in is not a difference.
        inline std::string canonicalArguments( std::string_view arguments )
        {
            try
            {
                return nlohmann::json::parse( arguments ).dump();
            } catch ( const nlohmann::json::exception& ) {
                return std::string( arguments );
            }
        }

        /// The rounds of the response the turns end in: each assistant turn with calls, and the results after it.
        inline std::vector<Round> responseRounds( std::span<const Turn> turns )
        {
            std::size_t first = turns.size();

            while ( first > 0 && turns[ first - 1 ].role != Role::User )
            {
                --first;
            }

            std::vector<Round> rounds;

            for ( std::size_t index = first; index < turns.size(); ++index )
            {
                const Turn& turn = turns[ index ];

                if ( turn.role == Role::Assistant && !turn.tool_calls.empty() )
                {
                    Round round;

                    for ( const ToolCall& call : turn.tool_calls )
                    {
                        round.calls.emplace_back( call.name, canonicalArguments( call.arguments ) );
                    }

                    rounds.push_back( std::move( round ) );
                } else if ( turn.role == Role::Tool && !rounds.empty() ) {
                    rounds.back().results.push_back( &turn.content );
                }
            }

            return rounds;
        }
    }

    /**
     * @brief The cycle the response's last rounds repeat, when they repeat one.
     *
     * A cycle of 1 to 4 rounds made three times in a row with the same calls -- names, and arguments compared as
     * parsed JSON -- in which at least one call got the same result, character for character, every time. One
     * unchanged result is enough because a cycle may hold a call whose result always differs, as a commit's hash
     * does; a single call whose result changes is progress or polling, and is not a cycle. Reads only the turns after
     * the last User turn, and only cycles that end at the last round.
     */
    export inline std::optional<CallCycle> repeatedCallRun( std::span<const Turn> turns )
    {
        constexpr std::size_t kMaxCycleRounds = 4;
        constexpr std::size_t kRepeats = 3;

        const std::vector<Detail::Round> rounds = Detail::responseRounds( turns );
        const std::size_t count = rounds.size();

        for ( std::size_t period = 1; period <= kMaxCycleRounds; ++period )
        {
            if ( count < period * kRepeats )
            {
                continue;
            }

            const std::size_t start = count - period * kRepeats;
            const auto at = [&]( std::size_t cycle, std::size_t position ) -> const Detail::Round&
                {
                    return rounds[ start + cycle * period + position ];
                };

            bool same_calls = true;

            for ( std::size_t cycle = 1; same_calls && cycle < kRepeats; ++cycle )
            {
                for ( std::size_t position = 0; same_calls && position < period; ++position )
                {
                    same_calls = at( cycle, position ).calls == at( 0, position ).calls;
                }
            }

            if ( !same_calls )
            {
                continue;
            }

            bool unchanged = false;

            for ( std::size_t position = 0; !unchanged && position < period; ++position )
            {
                std::size_t slots = at( 0, position ).results.size();

                for ( std::size_t cycle = 1; cycle < kRepeats; ++cycle )
                {
                    slots = std::min( slots, at( cycle, position ).results.size() );
                }

                for ( std::size_t slot = 0; !unchanged && slot < slots; ++slot )
                {
                    unchanged = true;

                    for ( std::size_t cycle = 1; unchanged && cycle < kRepeats; ++cycle )
                    {
                        unchanged = *at( cycle, position ).results[ slot ] == *at( 0, position ).results[ slot ];
                    }
                }
            }

            if ( unchanged )
            {
                return CallCycle{ period, kRepeats, rounds.back().calls.front().first };
            }
        }

        return std::nullopt;
    }
}
