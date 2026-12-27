/**
 * @file CudaGqaOp.SavedState.Cuda.cpp
 * @brief A cache's state copied out, overwritten by another sequence and copied back in continues as the run that was
 *        never parked, bit for bit (Apps/Assistant/AssistantMasterSession.md 8.2 and 8.4).
 *
 * Every cache the BF16 models run: positional and the sliding window's ring, of BF16 and of FP8 codes with their scales,
 * through the flash prefill and fused decode they run in production.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <cstddef>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

import Mila;
import Compute.CudaGqaOp;

namespace Mila::Tests::Dnn::Components::Attention::GQA::SavedState
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;

    namespace
    {
        using HostFp32 = Tensor<TensorDataType::FP32, CpuMemoryResource>;
        using DeviceBf16 = Tensor<TensorDataType::BF16, CudaDeviceMemoryResource>;

        // Two sequences, so a plane is one KV head of one sequence; heads of 128, which the fused kernels serve.
        constexpr int kBatch = 2;
        constexpr int kHeads = 8;
        constexpr int kKvHeads = 2;
        constexpr int kHeadSize = 128;
        constexpr int kModelDim = kHeads * kHeadSize;
        constexpr int kKvWidth = kKvHeads * kHeadSize;
        constexpr int kPacked = ( kHeads + 2 * kKvHeads ) * kHeadSize;

        constexpr int kContext = 96;
        constexpr int kChunk = 32;

        // A ring of 16 + 32 - 1 = 47 rows, which the saved state below has wrapped.
        constexpr int kWindow = 16;
        constexpr int kRingRows = kWindow + kChunk - 1;

        // The parked sequence: two chunks of prefill and six decode steps, 70 positions.
        constexpr int kPrefillTokens = 2 * kChunk;
        constexpr int kDecodeBeforeSave = 6;
        constexpr int kSavedLength = kPrefillTokens + kDecodeBeforeSave;
        constexpr int kContinuation = 8;

        struct Unbounded
        {
            using Op = Compute::Cuda::Gqa::CudaGqaOp<TensorDataType::BF16, false>;
            static constexpr int window = 0;
            static constexpr std::size_t row_bytes = kHeadSize * 2;
        };

        struct Ring
        {
            using Op = Compute::Cuda::Gqa::CudaGqaOp<TensorDataType::BF16, true>;
            static constexpr int window = kWindow;
            static constexpr std::size_t row_bytes = kHeadSize * 2;
        };

        struct Fp8
        {
            using Op = Compute::Cuda::Gqa::CudaGqaOp<TensorDataType::BF16, false, true>;
            static constexpr int window = 0;
            static constexpr std::size_t row_bytes = kHeadSize + sizeof( float );
        };

        struct Fp8Ring
        {
            using Op = Compute::Cuda::Gqa::CudaGqaOp<TensorDataType::BF16, true, true>;
            static constexpr int window = kWindow;
            static constexpr std::size_t row_bytes = kHeadSize + sizeof( float );
        };

        /// One token's or one chunk's Q, K and V.
        struct Step
        {
            HostFp32 q;
            HostFp32 k;
            HostFp32 v;
        };
    }

    template<typename TCache>
    class CudaGqaSavedStateTests : public ::testing::Test
    {
    protected:
        using Op = typename TCache::Op;

        void SetUp() override
        {
            if ( getDeviceCount( DeviceType::Cuda ) == 0 )
            {
                GTEST_SKIP() << "CUDA device not available";
            }

            context_ = createExecutionContext( Device::Cuda( 0 ) );
        }

        std::unique_ptr<Op> makeOp()
        {
            auto op = std::make_unique<Op>( context_.get(),
                GqaConfig( kModelDim, kHeads, kKvHeads ).withWindow( TCache::window ) );
            op->build( BuildContext( shape_t{ kBatch, kContext, kPacked }, RuntimeMode::Inference, false )
                .withPrefillSize( kChunk ) );
            op->initializeKvCache( kBatch, kContext );
            op->setUseFlashPrefill( true );
            op->setUseFlashDecode( true );

            return op;
        }

        HostFp32 random( int tokens, int width, std::mt19937& rng )
        {
            std::normal_distribution<float> normal( 0.0f, 1.0f );
            HostFp32 host( Device::Cpu(), shape_t{ kBatch, tokens, width } );

            for ( std::size_t i = 0; i < host.size(); ++i )
                host.data()[ i ] = normal( rng );

            return host;
        }

        Step randomStep( int tokens, std::mt19937& rng )
        {
            HostFp32 q = random( tokens, kModelDim, rng );
            HostFp32 k = random( tokens, kKvWidth, rng );
            HostFp32 v = random( tokens, kKvWidth, rng );

            return Step{ std::move( q ), std::move( k ), std::move( v ) };
        }

        DeviceBf16 toDevice( const HostFp32& host )
        {
            DeviceBf16 device( Device::Cuda( 0 ), host.shape() );
            copy( host, device, context_.get() );
            context_->synchronize();

            return device;
        }

        void prefill( Op& op, const std::vector<Step>& chunks )
        {
            dim_t position = 0;

            for ( const Step& chunk : chunks )
            {
                const int tokens = static_cast<int>( chunk.q.shape()[ 1 ] );
                DeviceBf16 out( Device::Cuda( 0 ), shape_t{ kBatch, tokens, kModelDim } );

                op.prefill( toDevice( chunk.q ), toDevice( chunk.k ), toDevice( chunk.v ), out, position );
                position += tokens;
            }

            context_->synchronize();
        }

        /// Each step's output, as the host reads it.
        std::vector<std::vector<float>> decode( Op& op, const std::vector<Step>& steps, dim_t first )
        {
            std::vector<std::vector<float>> outputs;

            for ( std::size_t s = 0; s < steps.size(); ++s )
            {
                const dim_t position = first + static_cast<dim_t>( s );
                DeviceBf16 out( Device::Cuda( 0 ), shape_t{ kBatch, 1, kModelDim } );

                context_->setDecodePosition( position );
                op.decode( toDevice( steps[ s ].q ), toDevice( steps[ s ].k ), toDevice( steps[ s ].v ), out, position );

                auto host = toHost<TensorDataType::FP32>( out, context_.get() );
                context_->synchronize();
                outputs.emplace_back( host.data(), host.data() + host.size() );
            }

            return outputs;
        }

        std::vector<Step> randomSteps( int count, int tokens, std::mt19937& rng )
        {
            std::vector<Step> steps;

            for ( int i = 0; i < count; ++i )
                steps.push_back( randomStep( tokens, rng ) );

            return steps;
        }

        std::unique_ptr<IExecutionContext> context_;
    };

    using CacheKinds = ::testing::Types<Unbounded, Ring, Fp8, Fp8Ring>;

    class CacheKindNames
    {
    public:
        template<typename TCache>
        static std::string GetName( int )
        {
            if constexpr ( std::is_same_v<TCache, Unbounded> )
                return "Unbounded";
            else if constexpr ( std::is_same_v<TCache, Ring> )
                return "Ring";
            else if constexpr ( std::is_same_v<TCache, Fp8> )
                return "Fp8";
            else
                return "Fp8Ring";
        }
    };

    TYPED_TEST_SUITE( CudaGqaSavedStateTests, CacheKinds, CacheKindNames );

    TYPED_TEST( CudaGqaSavedStateTests, RestoredAfterAnotherSequence_ContinuesAsTheRunNeverParked )
    {
        std::mt19937 rng( 2026u );

        const auto parked_prefill = this->randomSteps( kPrefillTokens / kChunk, kChunk, rng );
        const auto parked_decode = this->randomSteps( kDecodeBeforeSave, 1, rng );
        const auto continuation = this->randomSteps( kContinuation, 1, rng );
        const auto other_prefill = this->randomSteps( kContext / kChunk, kChunk, rng );

        auto op = this->makeOp();

        this->prefill( *op, parked_prefill );
        this->decode( *op, parked_decode, kPrefillTokens );

        std::vector<std::byte> state( op->kvCacheStateBytes( kSavedLength ) );
        op->copyKvCacheOut( kSavedLength, state );
        this->context_->synchronize();

        // The run that never stopped.
        const auto never_parked = this->decode( *op, continuation, kSavedLength );

        // Another sequence over every row, then the parked one put back.
        this->prefill( *op, other_prefill );
        op->copyKvCacheIn( kSavedLength, state );

        const auto restored = this->decode( *op, continuation, kSavedLength );

        ASSERT_EQ( restored.size(), never_parked.size() );

        for ( std::size_t s = 0; s < restored.size(); ++s )
            EXPECT_EQ( restored[ s ], never_parked[ s ] ) << "decode step " << s << " after the restore differs";
    }

    TYPED_TEST( CudaGqaSavedStateTests, WithoutTheRestore_TheContinuationDiffers )
    {
        // The test above passes only through the copy: without it, the other sequence's cache gives other outputs.
        std::mt19937 rng( 2026u );

        const auto parked_prefill = this->randomSteps( kPrefillTokens / kChunk, kChunk, rng );
        const auto parked_decode = this->randomSteps( kDecodeBeforeSave, 1, rng );
        const auto continuation = this->randomSteps( kContinuation, 1, rng );
        const auto other_prefill = this->randomSteps( kContext / kChunk, kChunk, rng );

        auto op = this->makeOp();

        this->prefill( *op, parked_prefill );
        this->decode( *op, parked_decode, kPrefillTokens );

        const auto never_parked = this->decode( *op, continuation, kSavedLength );

        this->prefill( *op, other_prefill );

        EXPECT_NE( this->decode( *op, continuation, kSavedLength ), never_parked );
    }

    TYPED_TEST( CudaGqaSavedStateTests, StateBytes_AreTheRowsTheCacheHolds )
    {
        auto op = this->makeOp();

        const std::size_t planes = kBatch * kKvHeads;
        const bool ring = TypeParam::window > 0;

        // Keys and values, each with its scale on an FP8 cache.
        const auto expected = [&]( std::size_t rows ) { return 2 * planes * rows * TypeParam::row_bytes; };

        EXPECT_EQ( op->kvCacheStateBytes( 0 ), 0u );
        EXPECT_EQ( op->kvCacheStateBytes( 10 ), expected( 10 ) );
        EXPECT_EQ( op->kvCacheStateBytes( kSavedLength ), expected( ring ? kRingRows : kSavedLength ) );
        EXPECT_EQ( op->kvCacheStateBytes( kContext ), expected( ring ? kRingRows : kContext ) );
    }

    TYPED_TEST( CudaGqaSavedStateTests, Refuses_ALengthPastTheCacheOrABufferOfAnotherSize )
    {
        auto op = this->makeOp();

        EXPECT_THROW( ( void )op->kvCacheStateBytes( kContext + 1 ), std::invalid_argument );
        EXPECT_THROW( ( void )op->kvCacheStateBytes( -1 ), std::invalid_argument );

        std::vector<std::byte> short_state( op->kvCacheStateBytes( 10 ) - 1 );

        EXPECT_THROW( op->copyKvCacheOut( 10, short_state ), std::invalid_argument );
        EXPECT_THROW( op->copyKvCacheIn( 10, short_state ), std::invalid_argument );
    }

    TYPED_TEST( CudaGqaSavedStateTests, Refuses_BeforeTheCacheIsInitialized )
    {
        typename TestFixture::Op op( this->context_.get(), GqaConfig( kModelDim, kHeads, kKvHeads ).withWindow( TypeParam::window ) );
        op.build( BuildContext( shape_t{ kBatch, kContext, kPacked }, RuntimeMode::Inference, false ).withPrefillSize( kChunk ) );

        EXPECT_ANY_THROW( ( void )op.kvCacheStateBytes( 0 ) );
    }
}
