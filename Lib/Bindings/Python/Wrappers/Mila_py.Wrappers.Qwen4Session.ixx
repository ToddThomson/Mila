/**
 * @file Mila_py.Wrappers.Qwen4Session.ixx
 * @brief Qwen 4 inference session (CUDA, BF16).
 */

export module Mila.Bindings:Qwen4Session;

import std;
import :Qwen4ConfigInfo;
import :GenerateResultInfo;

namespace Mila::Bindings
{
    /**
     * @brief Qwen 4 inference session (CUDA, BF16).
     *
     * Mirrors QwenSession. Experts that do not fit the device are held in pinned host memory.
     */
    export class Qwen4Session
    {
    public:
        /**
         * @param path The weights, with the package's n-gram table and expert ranking beside them.
         * @param quantization "q4_0", "q4_0-q8_0" or "bf16".
         */
        static std::unique_ptr<Qwen4Session> load(
            const std::string& path, std::optional<std::int64_t> context_length, std::optional<std::int64_t> min_context_length,
            std::optional<int> device_index, const std::string& quantization, const std::string& kv_cache );

        /// As GemmaSession::fromStore -- the record decides the quantization.
        static std::unique_ptr<Qwen4Session> fromStore(
            const std::string& name, std::optional<std::int64_t> context_length, std::optional<std::int64_t> min_context_length,
            std::optional<int> device_index, const std::string& kv_cache, bool draft_model );

        /// As LlamaSession::generate -- tokens through the callback, why it stopped returned.
        GenerateResultInfo generate(
            const std::vector<std::int32_t>& prompt_tokens,
            const std::function<void( std::int32_t )>& on_token,
            std::size_t max_new_tokens,
            std::optional<float> temperature, std::optional<int> top_k, std::optional<float> top_p,
            std::optional<float> presence_penalty, std::optional<bool> thinking,
            std::optional<std::uint64_t> seed,
            std::stop_token stop );

        Qwen4ConfigInfo getConfig() const;

        /// As LlamaSession::contextLength.
        std::int64_t contextLength() const;

        /// As LlamaSession::kvCache.
        std::string kvCache() const;

        /// Experts of each layer held on the device; nothing when every one is.
        std::optional<std::int64_t> expertsOnDevice() const;

        std::string repr() const;

        ~Qwen4Session();

    private:
        struct Impl;
        explicit Qwen4Session( std::unique_ptr<Impl> impl );

        std::unique_ptr<Impl> impl_;
    };
}
