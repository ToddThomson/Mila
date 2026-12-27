/**
 * @file LentCacheRows.ixx
 * @brief One run of a KV cache's rows, lent for other data until a conversation reaches them.
 */

export module Compute.LentCacheRows;

import std;
import Dnn.TensorTypes;

namespace Mila::Dnn::Compute
{
    /**
     * @brief One KV head's rows of keys or of values in one layer, row p being position p's, in device memory.
     *
     * An attention operation lends them when no pass of its own reads or writes a row that no pass has written: whoever
     * knows how many rows a conversation has claimed may then keep anything in the rest (Dnn/Models/Qwen4/Qwen4-MoE.md 6.1).
     *
     * Non-owning: the operation that owns the cache outlives every use.
     */
    export struct LentCacheRows
    {
        std::byte* first_row{ nullptr };
        dim_t rows{ 0 };
        std::size_t row_bytes{ 0 };
    };
}
