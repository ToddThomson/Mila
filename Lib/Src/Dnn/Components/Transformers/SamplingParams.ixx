/**
 * @file SamplingParams.ixx
 * @brief Per-call sampling parameters -- the "sampling shape".
 *
 * The knobs that turn a logits row into a token: temperature, top-k, top-p, presence penalty.
 * Carried on GenerateParams::sampling and forwarded to the TokenSampler; the
 * sampler never sees generation-loop control. Model-fixed sampler setup
 * (vocabulary size, final-logit softcap) lives in SamplingConfig, not here.
 */

export module Dnn.SamplingParams;

namespace Mila::Dnn
{
    /**
     * @brief Per-call sampling knobs consumed by the TokenSampler.
     *
     * Deliberately free of loop control (max_new_tokens) and lifetime state (seed):
     * loop bounds belong to GenerateParams, and reproducibility is a stream property
     * seeded once via LanguageModel::seedSampler, not a per-call value.
     */
    export struct SamplingParams
    {
        float temperature = 1.0f;
        int top_k = 0;      // 0 disables top-k truncation; 1 == greedy
        float top_p = 1.0f; // 1.0 disables nucleus (top-p) truncation

        /**
         * Subtracted once from the logit of every token the current reply has produced, the prompt not
         * counted, after the softcap and before temperature. 0 disables it. Greedy decoding takes it too.
         */
        float presence_penalty = 0.0f;

        /**
         * A token this call never draws in its first held_rows rows -- one row for an ordinary step, a verify's rows
         * counted from its first. -1 holds nothing. The model sets it for each step from GenerateParams' hold, which
         * is what a caller sets (RepetitionGuard.md 5.2).
         */
        int held_token = -1;
        int held_rows = 0;
    };
}
