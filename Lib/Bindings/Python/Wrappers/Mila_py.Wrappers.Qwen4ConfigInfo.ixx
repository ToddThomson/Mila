/**
 * @file Mila_py.Wrappers.Qwen4ConfigInfo.ixx
 * @brief Qwen 4's shape, as a session reports it.
 */

export module Mila.Bindings:Qwen4ConfigInfo;

import std;

namespace Mila::Bindings
{
    /**
     * @brief Qwen 4's shape: which layers attend, the recurrent mixer in the others, and the experts every layer has.
     */
    export struct Qwen4ConfigInfo
    {
        std::int64_t vocab_size;
        std::int64_t max_sequence_length;
        std::int64_t model_dim;
        std::int64_t num_layers;
        std::int64_t num_heads;
        std::int64_t num_kv_heads;
        std::int64_t head_dim;
        double rope_theta;
        double partial_rotary_factor;
        std::vector<std::int64_t> full_attention_layers;
        std::int64_t linear_num_key_heads;
        std::int64_t linear_num_value_heads;
        std::int64_t linear_head_dim;
        std::int64_t linear_conv_kernel_dim;
        std::int64_t num_experts;
        std::int64_t experts_per_token;
        std::int64_t expert_hidden_dim;
        std::int64_t shared_expert_hidden_dim;
    };
}
