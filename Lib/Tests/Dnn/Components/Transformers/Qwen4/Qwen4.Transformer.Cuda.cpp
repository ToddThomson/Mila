/**
 * @file Qwen4.Transformer.Cuda.cpp
 * @brief Qwen4Transformer on CUDA, FP32 and BF16, against the tiny reference. The checks are Qwen4TransformerChecks.h.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

import Mila;

namespace Mila::Tests::Dnn::Components::Transformers::Qwen4
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;

    namespace
    {
        constexpr DeviceType kDeviceType = DeviceType::Cuda;
        using DeviceMemoryResource = CudaDeviceMemoryResource;

        DeviceId testDevice()
        {
            return Device::Cuda( 0 );
        }

        constexpr bool kReplays = true;

        struct Fp32Precision
        {
            static constexpr TensorDataType value = TensorDataType::FP32;
            static constexpr const char* name = "CudaFp32";
            using KvCache = Quant::KvCache::NoKvCompression;
        };

        struct Bf16Precision
        {
            static constexpr TensorDataType value = TensorDataType::BF16;
            static constexpr const char* name = "CudaBf16";
            using KvCache = Quant::KvCache::NoKvCompression;
        };

        // BF16 over the FP8 KV cache, the indexer's keys at BF16 (Dnn/Models/Qwen4/Qwen4-MoE.md 9.9).
        struct Fp8KvCachePrecision
        {
            static constexpr TensorDataType value = TensorDataType::BF16;
            static constexpr const char* name = "CudaFp8KvCache";
            using KvCache = Quant::KvCache::PerTokenKvFp8<>;
        };

        using NetworkPrecisions = ::testing::Types<Fp32Precision, Bf16Precision, Fp8KvCachePrecision>;
    }
}

#include "Dnn/Components/Transformers/Qwen4/Qwen4TransformerChecks.h"

// Several sequences in one pass, one token of each a step (Specifications/Direction/DynamicDeployment.md 14.6).
namespace Mila::Tests::Dnn::Components::Transformers::Qwen4
{
    template<typename TPrecisionTag>
    class Qwen4BatchTests : public Qwen4TransformerTests<TPrecisionTag>
    {
    protected:
        using Base = Qwen4TransformerTests<TPrecisionTag>;
        using Base::P;
        using Rows = std::vector<std::vector<float>>;

        /// Sequence @p s at @p position: the capture's for 0, another in every token for the others.
        std::int32_t tokenOf( dim_t s, dim_t position ) const
        {
            return static_cast<std::int32_t>( ( this->tokens_[ static_cast<std::size_t>( position ) ] + 37 * s ) % kVocabulary );
        }

        /// Sequences [first, first + sequences) over positions [from, from + count), as [sequences, count].
        DeviceTokens batchTokens( dim_t first, dim_t sequences, dim_t from, dim_t count )
        {
            HostTokens host( Device::Cpu(), shape_t{ sequences, count } );

            for ( dim_t s = 0; s < sequences; ++s )
            {
                for ( dim_t i = 0; i < count; ++i )
                    host.data()[ s * count + i ] = tokenOf( first + s, from + i );
            }

            DeviceTokens device( testDevice(), host.shape() );
            copy( host, device );

            return device;
        }

        template<typename TNetwork>
        void load( TNetwork& network, dim_t sequences, dim_t chunk, bool replay )
        {
            network.build( BuildContext( shape_t{ sequences, kContext }, RuntimeMode::Inference ).withPrefillSize( chunk ) );

            constexpr bool kFiles = std::is_same_v<TNetwork, typename Base::FileTablesNetworkType>;
            Serialization::WeightsReader weights( kFiles ? tableFilesWeightsPath( P ) : weightsPath( P ) );
            network.loadParameters( weights );

            if constexpr ( kFiles )
                network.mapNgramTables( Serialization::PackageFiles::inDirectory( captureDirectory() ) );

            network.setDecodeReplay( replay );
        }

        /// The prompt's last logits, then each decode step's: [step][sequence x vocabulary], every token given.
        template<typename TNetwork>
        Rows steps( dim_t first, dim_t sequences, dim_t chunk, bool replay = false )
        {
            TNetwork network( "qwen4", tinyConfig(), testDevice() );
            load( network, sequences, chunk, replay );

            Rows logits;
            logits.push_back( this->hostLogits( network, network.prefill( batchTokens( first, sequences, 0, kFirstDecode ) ) ) );

            DeviceTokens input( testDevice(), shape_t{ sequences, 1 } );

            for ( dim_t position = kFirstDecode; position < kContext; ++position )
            {
                copy( batchTokens( first, sequences, position, 1 ), input, this->context_.get() );
                this->context_->synchronize();
                logits.push_back( this->hostLogits( network, network.decode( input, position ) ) );
            }

            replayed_ = network.isDecodeReplayed();

            return logits;
        }

        /// Every row of a batch, the prompt's last and each decoded one, against its sequence alone. A tie the rounding tips the
        /// other way (the indexer's choice of a block) moves one row by up to 0.25 at reduced precision, so there each
        /// sequence's median row is bounded; at FP32 every row is.
        template<typename TNetwork>
        void expectEachAlone( dim_t sequences, dim_t chunk, const char* path )
        {
            const Rows batch = steps<TNetwork>( 0, sequences, chunk );
            double worst = 0.0;

            for ( dim_t s = 0; s < sequences; ++s )
            {
                const Rows alone = steps<TNetwork>( s, 1, chunk );
                ASSERT_EQ( alone.size(), batch.size() );
                std::vector<double> errors;

                for ( std::size_t step = 0; step < alone.size(); ++step )
                {
                    ASSERT_EQ( static_cast<dim_t>( batch[ step ].size() ), sequences * kVocabulary );
                    errors.push_back( compare( batch[ step ].data() + s * kVocabulary, alone[ step ].data() ).worst_absolute );
                }

                std::ranges::sort( errors );
                worst = std::max( worst, errors.back() );

                if constexpr ( P == TensorDataType::FP32 )
                    EXPECT_LE( errors.back(), kFp32Absolute ) << path << ", sequence " << s << " of " << sequences;
                else
                    EXPECT_LE( errors[ errors.size() / 2 ], kBf16Absolute ) << path << ", sequence " << s << " of " << sequences;
            }

            std::cout << std::format( "[ {} {}, {} sequences ] worst row against its sequence alone {:.2e}\n", TPrecisionTag::name, path, sequences, worst );
        }

        bool replayed_{ false };
    };

    TYPED_TEST_SUITE( Qwen4BatchTests, NetworkPrecisions, PrecisionNames );

    TYPED_TEST( Qwen4BatchTests, WholePrefill_EachSequenceAsAlone )
    {
        for ( const dim_t sequences : { 2, 4, 8 } )
            this->template expectEachAlone<typename TestFixture::NetworkType>( sequences, kContext, "prompt in one chunk" );
    }

    TYPED_TEST( Qwen4BatchTests, ChunkedPrefill_EachSequenceAsAlone )
    {
        for ( const dim_t sequences : { 2, 4, 8 } )
            this->template expectEachAlone<typename TestFixture::NetworkType>( sequences, 10, "prompt in three chunks" );
    }

    TYPED_TEST( Qwen4BatchTests, FileTables_EachSequenceAsAlone )
    {
        if ( !fs::exists( tableFilesWeightsPath( TestFixture::P ) ) || !fs::exists( tableFilePath() ) )
            GTEST_SKIP() << "Qwen 4 tiny table files not present";

        for ( const dim_t sequences : { 2, 4, 8 } )
            this->template expectEachAlone<typename TestFixture::FileTablesNetworkType>( sequences, 10, "prompt in three chunks, table in its file" );
    }

    TYPED_TEST( Qwen4BatchTests, Decode_ReplayedEqualsCalled )
    {
        for ( const dim_t sequences : { 2, 4, 8 } )
        {
            const auto called = this->template steps<typename TestFixture::NetworkType>( 0, sequences, kContext );
            const auto replayed = this->template steps<typename TestFixture::NetworkType>( 0, sequences, kContext, true );

            EXPECT_TRUE( this->replayed_ ) << sequences << " sequences";
            this->expectBitIdentical( replayed, called, std::format( "{} sequences", sequences ) );
        }
    }
}
