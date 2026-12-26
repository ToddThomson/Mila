/**
 * @file BatchPrefillChecks.h
 * @brief Several sequences prefilled together against each prefilled alone, for any family's CUDA network at FP32.
 *
 * Include after `import Mila;`.
 */

#pragma once

#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <vector>

namespace Mila::Tests::Dnn::Components::Transformers
{
    /**
     * @brief A prompt of three sequences in chunks, and a decode step after it: each sequence's logits are its own network's.
     *
     * The prompt ends in a short chunk, so a chunk is read at the prompt's own spacing and the last rows are taken from a
     * chunk that does not fill the buffer. The decode step reads every row the prefill left in the caches.
     */
    template<typename TNetwork, typename TConfig>
    void expectBatchPrefillsEachSequenceAsAlone( const TConfig& config, Mila::Dnn::dim_t vocabulary )
    {
        using namespace Mila::Dnn;
        using namespace Mila::Dnn::Compute;
        using HostTokens = Tensor<TensorDataType::INT32, CpuMemoryResource>;
        using HostLogits = Tensor<TensorDataType::FP32, CpuMemoryResource>;

        constexpr dim_t kSequences = 3;
        constexpr dim_t kPrompt = 24;
        constexpr dim_t kChunk = 10;

        const auto build = [&]( TNetwork& network, dim_t sequences )
        {
            network.build( BuildContext( shape_t{ sequences, kPrompt + 1 }, RuntimeMode::Inference, true ).withPrefillSize( kChunk ) );
            network.synchronize();
        };

        const auto tokens = [&]( dim_t first, dim_t sequences, dim_t from, dim_t count )
        {
            HostTokens host( Device::Cpu(), shape_t{ sequences, count } );

            for ( dim_t s = 0; s < sequences; ++s )
            {
                for ( dim_t i = 0; i < count; ++i )
                    host.data()[ s * count + i ] = static_cast<std::int32_t>( ( 7 * ( from + i ) * ( from + i ) + 31 * ( first + s ) + 3 ) % vocabulary );
            }

            typename TNetwork::TokenIndexType device( Device::Cuda( 0 ), host.shape() );
            copy( host, device );

            return device;
        };

        // The prompt's last logits, then the next token's.
        const auto logits = [&]( TNetwork& network, dim_t first, dim_t sequences )
        {
            std::vector<float> values;

            const auto keep = [&]( const auto& tensor )
            {
                HostLogits host( Device::Cpu(), tensor.shape() );
                copy( tensor, host );
                network.synchronize();
                EXPECT_EQ( host.size(), sequences * vocabulary );
                values.insert( values.end(), host.data(), host.data() + host.size() );
            };

            keep( network.prefill( tokens( first, sequences, 0, kPrompt ) ) );
            const auto next = tokens( first, sequences, kPrompt, 1 );
            keep( network.decode( next, kPrompt ) );

            return values;
        };

        TNetwork together( "network", config, Device::Cuda( 0 ) );
        TNetwork alone( "network", config, Device::Cuda( 0 ) );
        build( together, kSequences );
        build( alone, 1 );

        const auto from = together.getParameters();
        const auto to = alone.getParameters();
        ASSERT_EQ( from.size(), to.size() );

        for ( std::size_t i = 0; i < from.size(); ++i )
        {
            ASSERT_EQ( from[ i ]->getStorageSize(), to[ i ]->getStorageSize() );
            ASSERT_EQ( cudaMemcpy( to[ i ]->rawData(), from[ i ]->rawData(), from[ i ]->getStorageSize(), cudaMemcpyDefault ), cudaSuccess );
        }

        const std::vector<float> batch = logits( together, 0, kSequences );

        for ( dim_t s = 0; s < kSequences; ++s )
        {
            const std::vector<float> expected = logits( alone, s, 1 );
            double worst = 0.0;
            double largest = 0.0;

            for ( dim_t step = 0; step < 2; ++step )
            {
                for ( dim_t i = 0; i < vocabulary; ++i )
                {
                    const double value = expected[ static_cast<std::size_t>( step * vocabulary + i ) ];
                    worst = std::max( worst, std::abs( batch[ static_cast<std::size_t>( ( step * kSequences + s ) * vocabulary + i ) ] - value ) );
                    largest = std::max( largest, std::abs( value ) );
                }
            }

            EXPECT_GT( largest, 0.0 ) << "logits of zero compare nothing";
            EXPECT_LE( worst, 1e-4 + 1e-3 * largest ) << "sequence " << s << ", largest logit " << largest;
        }
    }
}
