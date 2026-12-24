/**
 * @file GenerateResult.ixx
 * @brief What a generation reports once it ends: why it stopped, and how much of its prompt it did not have to read.
 */

export module Dnn.GenerateResult;

import std;
import Dnn.GenerateStatus;
import Dnn.TensorTypes;

namespace Mila::Dnn
{
    /**
     * @brief The outcome of LanguageModel::generate that its token stream does not show.
     */
    export struct [[nodiscard]] GenerateResult
    {
        GenerateStatus status{ GenerateStatus::Success };

        /// The prompt's first tokens that were already in the model's caches from an earlier generation, and so were
        /// not read again (PromptCaching.md). 0 when the whole prompt was read; always less than the prompt's length.
        dim_t reused_prompt_tokens{ 0 };
    };
}
