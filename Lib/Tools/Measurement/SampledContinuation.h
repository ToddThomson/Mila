/**
 * @file SampledContinuation.h
 * @brief Generation at the network layer with a publisher's sampling: temperature, top-k, top-p and a presence
 *        penalty, seeded, so a measurement runs a model at its defaults rather than greedy.
 *
 * Include after `import Mila;` and LogLikelihoodHarness.h.
 */

#pragma once

import std;

namespace Mila::Measurement
{
    /// A publisher's recommended sampling, as its model card gives it.
    struct SamplingSettings
    {
        float temperature{ 1.0f };

        /// 0 keeps every token.
        int top_k{ 0 };

        /// 1 keeps the whole distribution.
        float top_p{ 1.0f };

        /// Subtracted once from the logit of every token the reply has produced, the prompt not counted.
        float presence_penalty{ 0.0f };

        /// A model's final logit softcap, applied before everything else; 0 when it has none. A network's decode
        /// returns logits before the cap a Gemma's sampler applies.
        float final_logit_softcap{ 0.0f };
    };

    /// One reply and how it ended.
    struct SampledContinuation
    {
        std::vector<std::int32_t> tokens;

        /// Ended by `max_new_tokens` or the context, not by a stop token.
        bool reached_limit{ false };
    };

    /**
     * @brief Sampled generation through one persistent token tensor, so a decode step replays from its recording.
     *
     * Draws on the host from the full logits: the reference implementation of the sampling, not a fast one. A token
     * past the nucleus or the top k is never drawn; ties at the top-k boundary keep the lower index.
     */
    template<typename TNetwork>
    class SampledDecoder
    {
    public:

        SampledDecoder( TNetwork& network, SamplingSettings settings )
            : network_( network ),
              settings_( settings ),
              host_( Mila::Dnn::Compute::Device::Cpu(), Mila::Dnn::shape_t{ 1, 1 } ),
              device_( network.getDeviceId(), Mila::Dnn::shape_t{ 1, 1 } )
        {
        }

        /**
         * @brief The reply to `prompt`, prefilled from position 0.
         *
         * @param prompt         The prompt's tokens.
         * @param max_new_tokens The most tokens the reply may hold.
         * @param stops          Tokens that end the reply; the one that does is not part of it.
         * @param context_length The network's context.
         * @param seed           The draw's seed, so a run repeats exactly.
         */
        SampledContinuation reply( const std::vector<std::int32_t>& prompt, int max_new_tokens,
            const std::unordered_set<std::int32_t>& stops, Mila::Dnn::dim_t context_length, std::uint64_t seed )
        {
            return replyAfter( hostLogits( network_, network_.prefill( deviceTokens( network_, prompt ) ) ),
                static_cast<Mila::Dnn::dim_t>( prompt.size() ), max_new_tokens, stops, context_length, seed );
        }

        /**
         * @brief The reply after `logits`, the last row of a prefill that ended at `position`.
         *
         * @param logits         The prefill's last row.
         * @param position       Where the first generated token goes.
         * @param max_new_tokens The most tokens the reply may hold.
         * @param stops          Tokens that end the reply; the one that does is not part of it.
         * @param context_length The network's context.
         * @param seed           The draw's seed, so a run repeats exactly.
         */
        SampledContinuation replyAfter( std::vector<float> logits, Mila::Dnn::dim_t position, int max_new_tokens,
            const std::unordered_set<std::int32_t>& stops, Mila::Dnn::dim_t context_length, std::uint64_t seed )
        {
            std::mt19937_64 random( seed );
            std::unordered_set<std::int32_t> produced;
            SampledContinuation result;

            std::int32_t token = draw( logits, produced, random );

            while ( !stops.contains( token ) )
            {
                result.tokens.push_back( token );
                produced.insert( token );

                if ( static_cast<int>( result.tokens.size() ) >= max_new_tokens || position >= context_length )
                {
                    result.reached_limit = true;
                    break;
                }

                host_.data()[ 0 ] = token;
                copy( host_, device_ );

                logits = hostLogits( network_, network_.decode( device_, position ) );
                ++position;

                token = draw( logits, produced, random );
            }

            return result;
        }

    private:

        std::int32_t draw( std::vector<float>& logits, const std::unordered_set<std::int32_t>& produced,
            std::mt19937_64& random ) const
        {
            const float cap = settings_.final_logit_softcap;

            if ( cap > 0.0f )
            {
                for ( float& logit : logits )
                    logit = cap * std::tanh( logit / cap );
            }

            if ( settings_.presence_penalty != 0.0f )
            {
                for ( const std::int32_t token : produced )
                    logits[ static_cast<std::size_t>( token ) ] -= settings_.presence_penalty;
            }

            if ( settings_.temperature <= 0.0f || settings_.top_k == 1 )
                return argMax( logits );

            std::vector<std::int32_t> order( logits.size() );
            std::iota( order.begin(), order.end(), 0 );

            const std::size_t kept = settings_.top_k > 0
                ? std::min( order.size(), static_cast<std::size_t>( settings_.top_k ) )
                : order.size();

            const auto higher = [&]( std::int32_t left, std::int32_t right )
            {
                const float a = logits[ static_cast<std::size_t>( left ) ];
                const float b = logits[ static_cast<std::size_t>( right ) ];

                return a > b || ( a == b && left < right );
            };

            std::partial_sort( order.begin(), order.begin() + static_cast<std::ptrdiff_t>( kept ), order.end(), higher );
            order.resize( kept );

            const double top = logits[ static_cast<std::size_t>( order.front() ) ];
            std::vector<double> weights( kept );
            double total = 0.0;

            for ( std::size_t index = 0; index < kept; ++index )
            {
                weights[ index ] = std::exp( ( logits[ static_cast<std::size_t>( order[ index ] ) ] - top )
                    / settings_.temperature );
                total += weights[ index ];
            }

            // The nucleus: the fewest tokens, highest first, whose probability reaches top_p.
            std::size_t nucleus = kept;

            if ( settings_.top_p < 1.0f )
            {
                double cumulative = 0.0;

                for ( std::size_t index = 0; index < kept; ++index )
                {
                    cumulative += weights[ index ] / total;

                    if ( cumulative >= settings_.top_p )
                    {
                        nucleus = index + 1;
                        break;
                    }
                }
            }

            double nucleus_total = 0.0;

            for ( std::size_t index = 0; index < nucleus; ++index )
                nucleus_total += weights[ index ];

            const double target = std::uniform_real_distribution<double>( 0.0, nucleus_total )( random );
            double cumulative = 0.0;

            for ( std::size_t index = 0; index < nucleus; ++index )
            {
                cumulative += weights[ index ];

                if ( target < cumulative )
                    return order[ index ];
            }

            return order[ nucleus - 1 ];
        }

        TNetwork& network_;
        SamplingSettings settings_;
        Mila::Dnn::Tensor<Mila::Dnn::TensorDataType::INT32, Mila::Dnn::Compute::CpuMemoryResource> host_;
        typename TNetwork::TokenIndexType device_;
    };
}
