/**
 * @file BpePreTokenizationMode.ixx
 * @brief The ways a BPE tokenizer splits text before it merges, and the split pattern of each family that has one.
 *
 * No standard std::regex compiles these patterns; BpePreTokenizer splits as they do.
 */

module;

export module Data.BpePreTokenizationMode;

namespace Mila::Data
{
    /**
     * @brief Pre-tokenization strategies for GPT-4 style BPE tokenizers.
     */
    export enum class PreTokenizationMode
    {
        None,           // No pre-tokenization (byte level only)
        Whitespace,     // Simple whitespace splitting
        Gpt2Regex,      // GPT-2 style regex pattern
        Llama3Regex,    // GPT-4 / TikToken pattern used by Llama 3.x
        Qwen3Regex,     // Qwen 3.x pattern: single-digit numbers, marks join the letter run
        SentencePiece   // SentencePiece Metaspace: space -> U+2581, split at marks (Gemma)
    };

    // =========================================================================
    // GPT-2 pattern (Gpt2Regex mode)
    // =========================================================================

    export constexpr const char* GPT2_PRETOKENIZATION_PATTERN =
        R"('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+)";

    // =========================================================================
    // Llama 3.x / GPT-4 patterns (Llama3Regex mode)
    //
    // Key differences from GPT-2:
    //  - Case-insensitive contractions: (?i:'[sdmt]|'ll|'ve|'re)
    //  - Newlines handled as a separate split category
    //  - Numbers chunked to max 3 digits: \p{N}{1,3}
    //    (prevents very long number strings from becoming single tokens)
    //  - Trailing whitespace before newlines is split out separately
    // =========================================================================

    export constexpr const char* LLAMA3_PRETOKENIZATION_PATTERN =
        R"((?i:'[sdmt]|'ll|'ve|'re)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

    // =========================================================================
    // Qwen 3.x patterns (Qwen3Regex mode)
    //
    // Verbatim from the Qwen 3.8 checkpoint's tokenizer.json. Two differences
    // from Llama 3, of which only the second changes any output:
    //  - \p{N} matches ONE digit, where Llama 3 chunks up to three. Inert for
    //    this vocabulary: it holds no multi-digit piece and no digit-digit merge
    //    rule, so the merge loop cannot join digits however they were grouped.
    //  - [\p{L}\p{M}]+ admits combining marks into the letter run (and the
    //    punctuation class excludes them to match). The vocabulary contains
    //    base+mark pieces for Devanagari, Thai and Arabic that only this form
    //    can produce, so Llama's pattern shortens those scripts to roughly half
    //    the pieces per token -- silently, since both decode back to the input.
    //
    // Note: `transformers` 5.12.1 rebuilds Qwen2/3 tokenizers from a hardcoded
    // Qwen2-era pattern lacking \p{M} (tokenization_qwen2.py:33), so ids taken
    // from AutoTokenizer disagree with the checkpoint on those scripts. The
    // checkpoint is the reference here; see Specifications/Dnn/Models/Qwen/Qwen3.8.md.
    // =========================================================================

    export constexpr const char* QWEN3_PRETOKENIZATION_PATTERN =
        R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
}
