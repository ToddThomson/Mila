/**
 * @file RepetitionGuard.ixx
 * @brief Whether a session's agent gets its model out of saying the same lines over and over.
 */

export module Agents.RepetitionGuard;

import std;

namespace Mila::Agents
{
    /**
     * @brief The guard against a model looping inside a response (RepetitionGuard.md).
     *
     * On by default, as handling a malformed call is: a loop is the model failing, not work a limit should bound.
     * When the model repeats lines in its thinking the guard closes the thought, and the model answers or calls;
     * when it makes the same calls round after round with nothing changing, the next round must think before it may
     * close its thought; when it repeats lines in its answer, or loops a third time of a kind in one response, the
     * response ends. A reply that does not loop is untouched, token for token.
     */
    export struct RepetitionGuard
    {
        bool on{ true };

        /// Whether closing a thought also cuts its repeats from what the model reads next, keeping the repeated
        /// block's first time (RepetitionGuard.md 5.1, decision 2): on by default, its benefit not yet shown.
        bool cut{ true };

        /// How many times one response may have its thought closed before a further loop ends it.
        static constexpr int kClosesPerResponse = 2;

        /// How many times one response may have a round's close held back before a further call loop ends it.
        static constexpr int kHoldsPerResponse = 2;

        /// How many tokens the round after a call loop must generate before it may close its thought: measured to
        /// end the loop in 40 of 40 samples (Notebooks/AgentLoops.md 5).
        static constexpr int kHeldCloseTokens = 64;

        /// No guard: a loop runs until a limit, the context or the caller's stop ends it.
        static RepetitionGuard off() noexcept
        {
            return { false };
        }
    };
}
