/**
 * @file ModelReplies.h
 * @brief Replies as a program that loads a model gets them, for measurements that judge what a model writes.
 *
 * Include after `import Mila;` and SampledContinuation.h.
 */

#pragma once

import std;

namespace Mila::Measurement
{
    /**
     * @brief Replies through a loaded model's own generate: its sampler, its draft model, its replay and its expert trades.
     *
     * SampledDecoder writes a reply one token at a time on a bare network, which a measurement of logits needs and which runs
     * none of these.
     */
    template<typename TModel>
    class ModelReplies
    {
    public:

        explicit ModelReplies( std::unique_ptr<TModel> model )
            : model_( std::move( model ) )
        {
        }

        /**
         * @brief The reply to `prompt`.
         *
         * @param prompt         The prompt's tokens.
         * @param shared         How many of its first tokens the next prompts begin with too. The model reads them once.
         * @param max_new_tokens The most tokens the reply may hold.
         * @param stops          Tokens that end the reply; the one that does is not part of it.
         * @param settings       The sampling. A final logit softcap is the model's own to apply, and is not read.
         * @param seed           The draw's seed.
         */
        SampledContinuation reply( const std::vector<std::int32_t>& prompt, Mila::Dnn::dim_t shared, int max_new_tokens,
            const std::unordered_set<std::int32_t>& stops, const SamplingSettings& settings, std::uint64_t seed )
        {
            Mila::Dnn::GenerateParams params;
            params.max_new_tokens = max_new_tokens;
            params.sampling.temperature = settings.temperature;
            params.sampling.top_k = settings.top_k;
            params.sampling.top_p = settings.top_p;
            params.sampling.presence_penalty = settings.presence_penalty;
            params.stop_tokens.assign( stops.begin(), stops.end() );
            params.shared_prefix = shared;

            model_->seedSampler( seed );

            SampledContinuation result;
            const auto ended = model_->generate( prompt, [ & ]( std::int32_t token ) { result.tokens.push_back( token ); }, params );

            result.reached_limit = ended.status != Mila::Dnn::GenerateStatus::Success;
            prompts_read_whole_ += ended.reused_prompt_tokens == 0 ? 1 : 0;

            return result;
        }

        /// The replies whose prompt was read from its first token. One a conversation, unless the shared tokens were lost.
        [[nodiscard]] std::size_t promptsReadWhole() const noexcept
        {
            return prompts_read_whole_;
        }

    private:

        std::unique_ptr<TModel> model_;
        std::size_t prompts_read_whole_{ 0 };
    };
}
