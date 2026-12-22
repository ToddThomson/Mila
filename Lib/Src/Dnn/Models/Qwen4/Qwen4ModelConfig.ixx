/**
 * @file Qwen4ModelConfig.ixx
 * @brief Deployment configuration for Qwen 4 language models: the base's concerns, and no architecture.
 */

export module Dnn.Models.Qwen4ModelConfig;

import std;

// Re-exported: this config's setters take WeightQuantization and KvCacheCompression.
export import Dnn.LanguageModelConfig;
import Dnn.TensorTypes;

namespace Mila::Dnn
{
    /**
     * @brief Deployment configuration for Qwen 4 language models.
     *
     * Context length, weight quantization and KV-cache compression, from LanguageModelConfig. Every architectural
     * parameter is read from the weights' settings at load (Qwen4Config::fromModelSettings).
     */
    export struct Qwen4ModelConfig : LanguageModelConfig<Qwen4ModelConfig>
    {
        Qwen4ModelConfig() = default;

        /**
         * @param context_length Maximum sequence length in tokens. Must be > 0.
         * @throws std::invalid_argument if context_length is zero.
         */
        explicit Qwen4ModelConfig( dim_t context_length )
            : LanguageModelConfig<Qwen4ModelConfig>( context_length )
        {
        }

        std::string toString() const
        {
            std::string result = "Qwen4ModelConfig:\n";
            result += baseToString();

            return result;
        }
    };
}
