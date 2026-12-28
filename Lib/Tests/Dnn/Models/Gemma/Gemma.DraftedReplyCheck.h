/**
 * @file Gemma.DraftedReplyCheck.h
 * @brief What a drafted greedy reply is held to on every device: each token is the plain model's own first choice, or
 *        within a near-tie of it (Gemma4Mtp.md 5.2).
 *
 * A check of several tokens rounds apart from a decode of one, so a drafted reply may part from the plain model's at a
 * near-tie, and two replies can be compared only until they part. Read back through the plain model a token at a time, a
 * reply is checked whole, on any device. Included after `import Mila;`.
 */

#pragma once

#include <gtest/gtest.h>
#include <algorithm>
#include <cstdint>
#include <format>
#include <iostream>
#include <limits>
#include <span>
#include <vector>

#include "Measurement/LogLikelihoodHarness.h"

namespace Mila::Tests::Dnn::Models
{
    /// The widest gap between the plain model's top two logits where a drafted greedy reply was measured to part from it
    /// (Gemma4Mtp.md 4.7).
    inline constexpr float kNearTie = 0.5f;

    template<Mila::Dnn::Compute::DeviceType TDeviceType, Mila::Dnn::TensorDataType TPrecision>
    void expectDraftedReplyIsThePlainModelsChoice( Mila::Dnn::GemmaModel<TDeviceType, TPrecision>& plain,
        const std::vector<std::int32_t>& prompt, const std::vector<std::int32_t>& drafted )
    {
        using PlainModel = Mila::Dnn::GemmaModel<TDeviceType, TPrecision>;
        using PlainNetwork = Mila::Dnn::LanguageModelNetwork<TDeviceType, TPrecision>;

        /// Reaches a loaded model's network, to decode tokens the test chooses.
        struct NetworkOf : PlainModel
        {
            static PlainNetwork& in( PlainModel& model )
            {
                PlainNetwork& ( PlainModel::* network )() noexcept = &NetworkOf::getNetwork;

                return ( model.*network )();
            }
        };

        PlainNetwork& network = NetworkOf::in( plain );
        const std::size_t vocabulary = static_cast<std::size_t>( plain.getNetworkConfig().getVocabSize() );
        std::vector<float> logits = Measurement::hostLogits( network, network.prefill( Measurement::deviceTokens( network, prompt ) ) );
        int second_choices = 0;
        int decided = 0;

        for ( std::size_t i = 0; i < drafted.size(); ++i )
        {
            ASSERT_GE( logits.size(), vocabulary );

            // The last row; its first choice and the runner-up.
            const std::span<const float> row( logits.data() + logits.size() - vocabulary, vocabulary );
            const std::size_t first = static_cast<std::size_t>( std::ranges::max_element( row ) - row.begin() );
            float runner_up = -std::numeric_limits<float>::infinity();

            for ( std::size_t token = 0; token < vocabulary; ++token )
            {
                if ( token != first )
                    runner_up = std::max( runner_up, row[ token ] );
            }

            const float gap = row[ first ] - row[ static_cast<std::size_t>( drafted[ i ] ) ];

            decided += row[ first ] - runner_up > kNearTie ? 1 : 0;

            if ( gap > 0.0f )
            {
                ++second_choices;
                std::cout << std::format( "[drafted] token {}: {} at {:.4f}, where the plain model's choice is {} at {:.4f}\n",
                    i, drafted[ i ], row[ static_cast<std::size_t>( drafted[ i ] ) ], first, row[ first ] );
            }

            EXPECT_LE( gap, kNearTie ) << "token " << i << " is no choice of the plain model's";

            logits = Measurement::hostLogits( network, network.decode(
                Measurement::deviceTokens( network, { drafted[ i ] } ), static_cast<Mila::Dnn::dim_t>( prompt.size() + i ) ) );
        }

        std::cout << std::format( "[drafted] {} of {} tokens are not the plain model's first choice; it decides {} by more than a near-tie\n",
            second_choices, drafted.size(), decided );

        // What gives the check its force: most tokens are decided by more than a near-tie, so a wrong one is seen.
        EXPECT_GT( decided, static_cast<int>( drafted.size() ) * 3 / 4 );
    }
}
