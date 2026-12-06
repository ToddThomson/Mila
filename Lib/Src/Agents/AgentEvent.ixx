/**
 * @file AgentEvent.ixx
 * @brief One thing a response did as it ran: a token, text on a channel, a call opening or answered, a round ending.
 */

export module Agents.AgentEvent;

import std;
import Dnn.GenerateStatus;
import Dnn.SamplingParams;
import Dnn.TensorTypes;
import Dnn.Models.Conversation.ToolCall;
import Dnn.Models.Conversation.Reply;
import Dnn.Models.Conversation.Turn;
import Dnn.Models.Conversation.Repetition;
import Dnn.Models.Conversation.CallCycle;
import Agents.ToolDecision;

namespace Mila::Agents
{
    /**
     * @brief What an agent reports while it responds, in the order it happened.
     *
     * The text of every Answer event, in order, is the response's text, and of every Reasoning event its reasoning.
     */
    export struct AgentEvent
    {
        enum class Kind
        {
            /// The model starts generating: once per round, and a turn has a round per set of calls it makes.
            RoundBegan,

            /// The model generated a token, reported before the text it settles. The text is the token decoded,
            /// the template's own markers included, so every Token event of a round is its output verbatim.
            Token,

            /// A reasoning span starts, or the round starts inside one.
            ReasoningOpened,
            Reasoning,
            ReasoningClosed,
            Answer,

            /// The model began writing a call.
            ToolCallOpened,

            /// A call was answered: run, declined, denied, refused for a tool not offered or arguments that do not
            /// match, or not run because the response reached its limit of rounds.
            ToolCalled,

            /// A call span the template's grammar could not read, as the model wrote it. Nothing ran.
            MalformedToolCall,

            /// The round's generation stopped, for the reason in status.
            RoundEnded,

            /// A compaction starts: a long wait, with nothing streaming. tokens_before is what the prompt holds.
            CompactionBegan,

            /// The conversation was compacted: replaced_turns is what the session no longer holds, kept by the
            /// application if it wants them.
            Compacted,

            /// A compaction failed and the conversation is unchanged; the text says why.
            CompactionFailed,

            /// The model was saying the same lines over and over, and the repetition guard stopped it: in its thinking,
            /// the thought is closed and the round goes on to its answer or calls; in its answer, or a third time in
            /// one response, the response ends (ends_response). Reported before the guard acts. The text is the
            /// repeated block's last line.
            LoopInterrupted,
        };

        Kind kind;

        /// Token: the decoded token. Reasoning and Answer: the text. ToolCalled: the result the model reads.
        /// MalformedToolCall: the span. Compacted: the summary, empty when only reasoning was cleared.
        /// CompactionFailed: why. Valid for the duration of the event only.
        std::string_view text;

        /// ToolCalled: the call answered. Null for every other kind.
        const Mila::Dnn::Conversation::ToolCall* call{ nullptr };

        /// ToolCalled: whether the result is an error -- the call did not run, the tool threw, or it ran out of time.
        bool is_error{ false };

        /// ToolCalled: how the call was answered, and who decided. The record of the call (ToolCalling.md 3.3)
        /// is this event; where it is kept is the application's.
        std::optional<ToolDecision> decision;

        /// ToolCalled: how long the tool ran; zero when it did not.
        std::chrono::nanoseconds duration{};

        /// ToolCalled: the size of what the tool returned, before anything cut it; empty when it did not return.
        std::optional<std::size_t> returned_bytes;

        /// ToolCalled: the result came from outside, so the conversation is exposed from this call on
        /// (ToolCalling.md 3.3).
        bool exposes{ false };

        /// RoundBegan: the most tokens the round may generate, the response's reply tokens and the context left
        /// both counted; empty when neither bounds it below the context.
        std::optional<Mila::Dnn::dim_t> budget;

        /// RoundBegan: the tokens the round's prompt holds, which is the context the conversation takes before the
        /// round generates. Empty for every other kind.
        std::optional<Mila::Dnn::dim_t> prompt_tokens;

        /// RoundBegan: the prompt the round generates from, as text and whole: the conversation rendered, or within a
        /// response the last round's prompt, its reply as generated and the results after it (ToolCalling.md 4.1).
        /// Valid for the duration of the event only.
        std::string_view prompt;

        /// RoundBegan: the sampling the round runs at. Empty for every other kind.
        std::optional<Mila::Dnn::SamplingParams> sampling;

        /// Token: the token's id, since its text alone is not always text -- a character split across tokens
        /// decodes to a fragment of it. Empty for every other kind.
        std::optional<std::int32_t> token;

        /// RoundEnded: why the round's generation stopped.
        Mila::Dnn::GenerateStatus status{ Mila::Dnn::GenerateStatus::Success };

        /// RoundEnded: the round's reply as the template read it. Null for every other kind.
        const Mila::Dnn::Conversation::Reply* reply{ nullptr };

        /// Compacted: the turns as they stood before it. Valid for the duration of the event only.
        std::span<const Mila::Dnn::Conversation::Turn> replaced_turns;

        /// Compacted: how many of replaced_turns the summary never read, for want of room. With an empty text, no
        /// summary was written: all of replaced_turns were dropped, the last resort when one failed before a response.
        std::size_t dropped_turns{ 0 };

        /// CompactionBegan and Compacted: the prompt's tokens before. Compacted: and after.
        std::optional<Mila::Dnn::dim_t> tokens_before;
        std::optional<Mila::Dnn::dim_t> tokens_after;

        /// LoopInterrupted: what was repeated, on which channel, and where, for lines said over. Empty for every other
        /// kind, and for a call loop.
        std::optional<Mila::Dnn::Conversation::Repetition> repetition;

        /// LoopInterrupted: the cycle of calls made over, for a call loop; the next round must think before it may
        /// close its thought. Empty for every other kind, and for lines said over.
        std::optional<Mila::Dnn::Conversation::CallCycle> call_cycle;

        /// LoopInterrupted: the guard ends the response, rather than closing the thought.
        bool ends_response{ false };
    };
}
