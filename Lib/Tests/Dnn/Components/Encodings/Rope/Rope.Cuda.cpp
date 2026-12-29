/**
 * @file Rope.Cuda.cpp
 * @brief Concrete-component tests for Rope<DeviceType::Cuda, {FP32, BF16}>.
 *
 * Rope is CUDA-only (no CPU RopeOp), a stateless PAIRED leaf that rotates Q and K
 * in-place. This is the whole concrete surface, a TYPED_TEST sweep over FP32 and
 * BF16. Three dispatch modes are covered: forward (positions 0..T-1), prefill
 * (explicit position offset), and decode (single token at an explicit position).
 *
 * Convention (matches the kernel, Rope.Fp32.cu, half-split / Llama style): for
 * frequency pair i in [0, head_dim/2),
 *   theta_i = base^(-2i/head_dim),  angle = pos * theta_i
 *   x0 = q[i], x1 = q[i + head_dim/2]
 *   q'[i]            = x0*cos - x1*sin
 *   q'[i+head_dim/2] = x0*sin + x1*cos
 * Heads are laid out [B, T, n_heads, head_dim] row-major.
 *
 * Backward is the exact inverse rotation (RoPE is orthogonal), so the backward
 * test is a convention-independent round-trip: forward then backward recovers the
 * input.
 *
 * Compiled only under MILA_ENABLE_CUDA; SetUp() skips if no device at runtime.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

import Mila;

namespace Mila::Tests::Dnn::Components::Encodings::Rope
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;

    namespace
    {
        constexpr int64_t kHeadDim = 8;
        constexpr int64_t kHeads = 2;
        constexpr int64_t kKvHeads = 1;
        constexpr int64_t kChannels = kHeads * kHeadDim;      // Q width
        constexpr int64_t kKvChannels = kKvHeads * kHeadDim;  // K width
        constexpr int64_t kMaxSeq = 16;
        constexpr float kBase = 10000.0f;

        // Rotate a flat [B, T, n_heads, head_dim] host buffer in place.
        // inverse = true applies the transpose (backward) rotation.
        // rope_pairs < 0 rotates all head_dim/2 pairs (full RoPE); a smaller value
        // rotates only the first rope_pairs pairs and passes the rest through
        // unchanged (proportional partial-rotary).
        void ropeRotate(
            float* d, int64_t B, int64_t T, int64_t n_heads, int64_t head_dim,
            float base, int position_offset, bool inverse, int rope_pairs = -1 )
        {
            const int64_t half = head_dim / 2;
            const int64_t pairs = ( rope_pairs < 0 || rope_pairs > half ) ? half : rope_pairs;

            for ( int64_t b = 0; b < B; ++b )
            {
                for ( int64_t t = 0; t < T; ++t )
                {
                    const int64_t abs_pos = t + position_offset;

                    for ( int64_t h = 0; h < n_heads; ++h )
                    {
                        const int64_t base_idx = ( ( b * T + t ) * n_heads + h ) * head_dim;

                        for ( int64_t i = 0; i < pairs; ++i )
                        {
                            const double theta = std::pow( static_cast<double>( base ),
                                -2.0 * static_cast<double>( i ) / static_cast<double>( head_dim ) );
                            const double angle = static_cast<double>( abs_pos ) * theta;
                            const float c = static_cast<float>( std::cos( angle ) );
                            const float s = static_cast<float>( std::sin( angle ) );

                            const float x0 = d[ base_idx + i ];
                            const float x1 = d[ base_idx + i + half ];

                            if ( !inverse )
                            {
                                d[ base_idx + i ] = x0 * c - x1 * s;
                                d[ base_idx + i + half ] = x0 * s + x1 * c;
                            }
                            else
                            {
                                d[ base_idx + i ] = x0 * c + x1 * s;
                                d[ base_idx + i + half ] = -x0 * s + x1 * c;
                            }
                        }
                    }
                }
            }
        }

        struct Fp32Precision
        {
            static constexpr TensorDataType value = TensorDataType::FP32;
            static constexpr float atol = 1e-3f;
            static constexpr float rtol = 1e-3f;
            static constexpr const char* name = "Fp32";
        };

        struct Bf16Precision
        {
            static constexpr TensorDataType value = TensorDataType::BF16;
            static constexpr float atol = 5e-2f;
            static constexpr float rtol = 5e-2f;
            static constexpr const char* name = "Bf16";
        };

        using RopePrecisions = ::testing::Types<Fp32Precision, Bf16Precision>;

        class PrecisionNames
        {
        public:
            template<typename TPrecisionTag>
            static std::string GetName( int )
            {
                return TPrecisionTag::name;
            }
        };
    }

    template<typename TPrecisionTag>
    class RopeCudaTests : public ::testing::Test
    {
    protected:
        static constexpr TensorDataType P = TPrecisionTag::value;

        using RopeType = Mila::Dnn::Rope<DeviceType::Cuda, P>;
        using DeviceTensor = Tensor<P, CudaDeviceMemoryResource>;
        using HostFp32 = Tensor<TensorDataType::FP32, CpuMemoryResource>;

        static_assert( RopeType::getDeviceType() == DeviceType::Cuda );
        static_assert( RopeType::getPrecision() == P );

        void SetUp() override
        {
            try
            {
                cuda_context_ = createExecutionContext( Device::Cuda( 0 ) );
            }
            catch ( const std::exception& )
            {
                cuda_context_ = nullptr;
            }

            if ( !cuda_context_ )
            {
                GTEST_SKIP() << "CUDA device not available";
            }
        }

        RopeConfig config()
        {
            return RopeConfig( kChannels, kHeads, kKvHeads, kMaxSeq );
        }

        std::unique_ptr<RopeType> builtRope( const shape_t& leading_shape, RuntimeMode mode )
        {
            auto rope = std::make_unique<RopeType>( "rope", config(), Device::Cuda( 0 ) );
            rope->build( BuildContext( leading_shape, mode, false ) );

            return rope;
        }

        HostFp32 spreadHost( const shape_t& shape, float phase )
        {
            HostFp32 host( Device::Cpu(), shape );
            for ( dim_t i = 0; i < host.size(); ++i )
            {
                host.data()[ i ] = std::sin( 0.3f * static_cast<float>( i ) + phase );
            }

            return host;
        }

        DeviceTensor toDevice( const HostFp32& host )
        {
            DeviceTensor device( Device::Cuda( 0 ), host.shape() );
            copy( host, device, cuda_context_.get() );
            cuda_context_->synchronize();

            return device;
        }

        HostFp32 toFloat( const DeviceTensor& device )
        {
            auto host = toHost<TensorDataType::FP32>( device, cuda_context_.get() );
            cuda_context_->synchronize();

            return host;
        }

        void expectClose( const HostFp32& actual, const std::vector<float>& expected, const char* label )
        {
            ASSERT_EQ( actual.size(), expected.size() );

            for ( dim_t i = 0; i < actual.size(); ++i )
            {
                const float tolerance = TPrecisionTag::atol + TPrecisionTag::rtol * std::fabs( expected[ i ] );
                EXPECT_NEAR( actual.data()[ i ], expected[ i ], tolerance )
                    << label << " mismatch at index " << i;
            }
        }

        std::unique_ptr<IExecutionContext> cuda_context_;
    };

    TYPED_TEST_SUITE( RopeCudaTests, RopePrecisions, PrecisionNames );

    // ====================================================================
    // A. Construction
    // ====================================================================

    TYPED_TEST( RopeCudaTests, Construct_StandaloneSucceeds )
    {
        typename TestFixture::RopeType rope( "rope", this->config(), Device::Cuda( 0 ) );

        EXPECT_EQ( rope.getDeviceId().type, DeviceType::Cuda );
    }

    TYPED_TEST( RopeCudaTests, Construct_DeviceTypeMismatchThrows )
    {
        EXPECT_THROW(
            typename TestFixture::RopeType( "rope", this->config(), Device::Cpu() ),
            std::invalid_argument );
    }

    // ====================================================================
    // B. Build Lifecycle (preconditions)
    // ====================================================================

    TYPED_TEST( RopeCudaTests, Forward_ThrowsBeforeBuild )
    {
        typename TestFixture::RopeType rope( "rope", this->config(), Device::Cuda( 0 ) );
        typename TestFixture::DeviceTensor Q( Device::Cuda( 0 ), shape_t{ 2, 4, kChannels } );
        typename TestFixture::DeviceTensor K( Device::Cuda( 0 ), shape_t{ 2, 4, kKvChannels } );

        EXPECT_THROW( rope.forward( Q, K ), std::runtime_error );
    }

    TYPED_TEST( RopeCudaTests, Build_ThrowsOnRank1LeadingShape )
    {
        typename TestFixture::RopeType rope( "rope", this->config(), Device::Cuda( 0 ) );

        EXPECT_THROW(
            rope.build( BuildContext( shape_t{ 4 }, RuntimeMode::Inference, false ) ),
            std::invalid_argument );
    }

    // ====================================================================
    // E. Forward (numeric vs reference)
    // ====================================================================

    TYPED_TEST( RopeCudaTests, Forward_RotatesQAndK )
    {
        const int64_t B = 2;
        const int64_t T = 4;

        auto rope = this->builtRope( shape_t{ B, T }, RuntimeMode::Inference );

        auto device_q = this->toDevice( this->spreadHost( shape_t{ B, T, kChannels }, 0.0f ) );
        auto device_k = this->toDevice( this->spreadHost( shape_t{ B, T, kKvChannels }, 1.7f ) );

        // Capture the precision-rounded inputs the kernel actually consumes.
        auto q_in = this->toFloat( device_q );
        auto k_in = this->toFloat( device_k );

        rope->forward( device_q, device_k );
        rope->synchronize();

        std::vector<float> expected_q( q_in.data(), q_in.data() + q_in.size() );
        std::vector<float> expected_k( k_in.data(), k_in.data() + k_in.size() );
        ropeRotate( expected_q.data(), B, T, kHeads, kHeadDim, kBase, 0, false );
        ropeRotate( expected_k.data(), B, T, kKvHeads, kHeadDim, kBase, 0, false );

        this->expectClose( this->toFloat( device_q ), expected_q, "forward Q" );
        this->expectClose( this->toFloat( device_k ), expected_k, "forward K" );
    }

    // Proportional partial-rotary (Gemma global layers): with rotary_dim < head_dim,
    // only the first rotary_dim dimensions are rotated; the rest pass through
    // unchanged because their cos/sin cache entries are 1/0 (zero frequency).
    TYPED_TEST( RopeCudaTests, Forward_PartialRotary_PassesThroughUpperDims )
    {
        const int64_t B = 2;
        const int64_t T = 4;
        const int64_t rotary_dim = 4;   // of kHeadDim=8 -> rotate first 2 pairs, pass through 2

        auto cfg = RopeConfig( kChannels, kHeads, kKvHeads, kMaxSeq ).withRotaryDim( rotary_dim );
        auto rope = std::make_unique<typename TestFixture::RopeType>( "rope", cfg, Device::Cuda( 0 ) );
        rope->build( BuildContext( shape_t{ B, T }, RuntimeMode::Inference, false ) );

        auto device_q = this->toDevice( this->spreadHost( shape_t{ B, T, kChannels }, 0.0f ) );
        auto device_k = this->toDevice( this->spreadHost( shape_t{ B, T, kKvChannels }, 1.7f ) );

        auto q_in = this->toFloat( device_q );
        auto k_in = this->toFloat( device_k );

        rope->forward( device_q, device_k );
        rope->synchronize();

        std::vector<float> expected_q( q_in.data(), q_in.data() + q_in.size() );
        std::vector<float> expected_k( k_in.data(), k_in.data() + k_in.size() );
        const int rope_pairs = static_cast<int>( rotary_dim / 2 );
        ropeRotate( expected_q.data(), B, T, kHeads, kHeadDim, kBase, 0, false, rope_pairs );
        ropeRotate( expected_k.data(), B, T, kKvHeads, kHeadDim, kBase, 0, false, rope_pairs );

        this->expectClose( this->toFloat( device_q ), expected_q, "partial-rotary Q" );
        this->expectClose( this->toFloat( device_k ), expected_k, "partial-rotary K" );
    }

    TYPED_TEST( RopeCudaTests, Prefill_AppliesPositionOffset )
    {
        const int64_t B = 2;
        const int64_t T = 4;
        const int offset = 2;

        // Built for every position the chunk reaches: a build covers positions [0, T_built).
        auto rope = this->builtRope( shape_t{ B, T + offset }, RuntimeMode::Inference );

        auto device_q = this->toDevice( this->spreadHost( shape_t{ B, T, kChannels }, 0.0f ) );
        auto device_k = this->toDevice( this->spreadHost( shape_t{ B, T, kKvChannels }, 1.7f ) );

        auto q_in = this->toFloat( device_q );
        auto k_in = this->toFloat( device_k );

        rope->prefill( device_q, device_k, offset );
        rope->synchronize();

        std::vector<float> expected_q( q_in.data(), q_in.data() + q_in.size() );
        std::vector<float> expected_k( k_in.data(), k_in.data() + k_in.size() );
        ropeRotate( expected_q.data(), B, T, kHeads, kHeadDim, kBase, offset, false );
        ropeRotate( expected_k.data(), B, T, kKvHeads, kHeadDim, kBase, offset, false );

        this->expectClose( this->toFloat( device_q ), expected_q, "prefill Q" );
        this->expectClose( this->toFloat( device_k ), expected_k, "prefill K" );
    }

    // Rows 3 to 8 are an image of 2 rows by 3 columns, so the text after them stands 3 places before its row. Of the four
    // pairs, the first and the last turn by time, the second by the row and the third by the column.
    TYPED_TEST( RopeCudaTests, RotaryPositions_TurnEachPairByItsOwnAxis )
    {
        constexpr dim_t kTokens = 12;
        constexpr dim_t kShift = -3;
        std::vector<RotaryPosition> positions{ { 0, 0, 0 }, { 1, 1, 1 }, { 2, 2, 2 } };

        for ( dim_t i = 0; i < 6; ++i )
            positions.push_back( { 3, 3 + i / 3, 3 + i % 3 } );

        // Each row rotated by a component that knows no such positions, once at each axis's own.
        const auto rotatedAt = [&]( auto axis )
        {
            auto rope = this->builtRope( shape_t{ 1, kMaxSeq }, RuntimeMode::Inference );
            std::vector<float> q;
            std::vector<float> k;
            auto whole_q = this->spreadHost( shape_t{ 1, kTokens, kChannels }, 0.0f );
            auto whole_k = this->spreadHost( shape_t{ 1, kTokens, kKvChannels }, 1.7f );

            for ( dim_t row = 0; row < kTokens; ++row )
            {
                typename TestFixture::HostFp32 row_q( Device::Cpu(), shape_t{ 1, 1, kChannels } );
                typename TestFixture::HostFp32 row_k( Device::Cpu(), shape_t{ 1, 1, kKvChannels } );
                std::copy_n( whole_q.data() + row * kChannels, kChannels, row_q.data() );
                std::copy_n( whole_k.data() + row * kKvChannels, kKvChannels, row_k.data() );
                auto device_q = this->toDevice( row_q );
                auto device_k = this->toDevice( row_k );

                rope->prefill( device_q, device_k, row < std::ssize( positions ) ? positions[ row ].*axis : row + kShift );
                rope->synchronize();

                const auto out_q = this->toFloat( device_q );
                const auto out_k = this->toFloat( device_k );
                q.insert( q.end(), out_q.data(), out_q.data() + out_q.size() );
                k.insert( k.end(), out_k.data(), out_k.data() + out_k.size() );
            }

            return std::pair{ q, k };
        };

        const std::array by_axis{ rotatedAt( &RotaryPosition::time ), rotatedAt( &RotaryPosition::row ), rotatedAt( &RotaryPosition::column ) };
        constexpr std::array<std::size_t, 4> kAxisOfPair{ 0, 1, 2, 0 };

        auto rope = this->builtRope( shape_t{ 1, kMaxSeq }, RuntimeMode::Inference );
        auto* context = rope->getExecutionContext();
        context->reserveRotaryPositions( kMaxSeq, 1, 1 );
        context->setRotaryPositions( positions, kShift );

        const auto expectRows = [&]( dim_t first, dim_t count, bool decode )
        {
            auto whole_q = this->toDevice( this->spreadHost( shape_t{ 1, kTokens, kChannels }, 0.0f ) );
            auto whole_k = this->toDevice( this->spreadHost( shape_t{ 1, kTokens, kKvChannels }, 1.7f ) );
            auto q = whole_q.view( shape_t{ 1, count, kChannels }, first * kChannels );
            auto k = whole_k.view( shape_t{ 1, count, kKvChannels }, first * kKvChannels );

            if ( decode )
            {
                context->setDecodePosition( first );
                rope->decode( q, k, first );
            }
            else
            {
                rope->prefill( q, k, first );
            }

            rope->synchronize();

            const auto out_q = this->toFloat( whole_q );
            const auto out_k = this->toFloat( whole_k );

            for ( dim_t row = first; row < first + count; ++row )
            {
                for ( dim_t i = 0; i < kChannels; ++i )
                    EXPECT_EQ( out_q.data()[ row * kChannels + i ], by_axis[ kAxisOfPair[ i % 4 ] ].first[ row * kChannels + i ] )
                        << ( decode ? "decode" : "prefill" ) << " from " << first << ", q row " << row << " channel " << i;

                for ( dim_t i = 0; i < kKvChannels; ++i )
                    EXPECT_EQ( out_k.data()[ row * kKvChannels + i ], by_axis[ kAxisOfPair[ i % 4 ] ].second[ row * kKvChannels + i ] )
                        << ( decode ? "decode" : "prefill" ) << " from " << first << ", k row " << row << " channel " << i;
            }
        };

        expectRows( 0, kTokens, false );
        expectRows( 5, 6, false );
        expectRows( 10, 1, true );
        expectRows( 7, 4, true );

        // None set is every row at its own index again.
        context->setRotaryPositions( {}, 0 );
        auto plain = this->builtRope( shape_t{ 1, kMaxSeq }, RuntimeMode::Inference );
        auto q = this->toDevice( this->spreadHost( shape_t{ 1, kTokens, kChannels }, 0.0f ) );
        auto k = this->toDevice( this->spreadHost( shape_t{ 1, kTokens, kKvChannels }, 1.7f ) );
        auto plain_q = this->toDevice( this->spreadHost( shape_t{ 1, kTokens, kChannels }, 0.0f ) );
        auto plain_k = this->toDevice( this->spreadHost( shape_t{ 1, kTokens, kKvChannels }, 1.7f ) );
        rope->prefill( q, k, 0 );
        rope->synchronize();
        plain->prefill( plain_q, plain_k, 0 );
        plain->synchronize();

        const auto out = this->toFloat( q );
        const auto expected = this->toFloat( plain_q );
        EXPECT_EQ( std::memcmp( out.data(), expected.data(), static_cast<std::size_t>( out.size() ) * sizeof( float ) ), 0 );
    }

    TYPED_TEST( RopeCudaTests, RotaryPositions_AreRefusedPastTheRowsReserved )
    {
        auto context = createExecutionContext( Device::Cuda( 0 ) );
        const std::vector<RotaryPosition> three( 3, RotaryPosition{ 0, 0, 0 } );

        EXPECT_THROW( context->setRotaryPositions( three, 0 ), std::logic_error );
        EXPECT_NO_THROW( context->setRotaryPositions( {}, 0 ) );

        context->reserveRotaryPositions( 2, 1, 1 );
        EXPECT_THROW( context->setRotaryPositions( three, 0 ), std::invalid_argument );
        EXPECT_THROW( context->setRotaryPositions( std::span( three ).first( 2 ), -3 ), std::invalid_argument );
        EXPECT_NO_THROW( context->setRotaryPositions( std::span( three ).first( 2 ), -1 ) );
    }

    TYPED_TEST( RopeCudaTests, Decode_RotatesAtExplicitPosition )
    {
        const int64_t B = 2;
        const int position = 3;

        auto rope = this->builtRope( shape_t{ B, 4 }, RuntimeMode::Inference );

        auto device_q = this->toDevice( this->spreadHost( shape_t{ B, 1, kChannels }, 0.0f ) );
        auto device_k = this->toDevice( this->spreadHost( shape_t{ B, 1, kKvChannels }, 1.7f ) );

        auto q_in = this->toFloat( device_q );
        auto k_in = this->toFloat( device_k );

        // A network writes the position at the start of each decode step; a component decoded on its own is given it.
        rope->getExecutionContext()->setDecodePosition( position );
        rope->decode( device_q, device_k, position );
        rope->synchronize();

        std::vector<float> expected_q( q_in.data(), q_in.data() + q_in.size() );
        std::vector<float> expected_k( k_in.data(), k_in.data() + k_in.size() );
        ropeRotate( expected_q.data(), B, 1, kHeads, kHeadDim, kBase, position, false );
        ropeRotate( expected_k.data(), B, 1, kKvHeads, kHeadDim, kBase, position, false );

        this->expectClose( this->toFloat( device_q ), expected_q, "decode Q" );
        this->expectClose( this->toFloat( device_k ), expected_k, "decode K" );
    }

    // A decode of several tokens (Gemma4Mtp.md 4.7) rotates token t at the decode position plus t: bit for bit what a
    // one-token decode at each position does, and what a prefill at that offset does.
    TYPED_TEST( RopeCudaTests, Decode_SeveralTokensRotateAsOneTokenDecodesAndAPrefill )
    {
        const int64_t B = 2;
        const int64_t tokens = 3;
        const int position = 5;

        auto rope = this->builtRope( shape_t{ B, kMaxSeq }, RuntimeMode::Inference );
        auto host_q = this->spreadHost( shape_t{ B, tokens, kChannels }, 0.0f );
        auto host_k = this->spreadHost( shape_t{ B, tokens, kKvChannels }, 1.7f );

        const auto values = [&]( auto& device_q, auto& device_k )
        {
            rope->synchronize();
            auto q = this->toFloat( device_q );
            auto k = this->toFloat( device_k );
            std::vector<float> all( q.data(), q.data() + q.size() );
            all.insert( all.end(), k.data(), k.data() + k.size() );

            return all;
        };

        auto decoded_q = this->toDevice( host_q );
        auto decoded_k = this->toDevice( host_k );
        rope->getExecutionContext()->setDecodePosition( position );
        rope->decode( decoded_q, decoded_k, position );
        const std::vector<float> decoded = values( decoded_q, decoded_k );

        auto prefilled_q = this->toDevice( host_q );
        auto prefilled_k = this->toDevice( host_k );
        rope->prefill( prefilled_q, prefilled_k, position );
        const std::vector<float> prefilled = values( prefilled_q, prefilled_k );

        // One token at a time: each batch row's token t, rotated alone at position + t.
        std::vector<float> one_at_a_time( decoded.size() );
        const std::size_t q_size = static_cast<std::size_t>( B * tokens * kChannels );

        for ( int64_t t = 0; t < tokens; ++t )
        {
            auto single_q_host = this->spreadHost( shape_t{ B, 1, kChannels }, 0.0f );
            auto single_k_host = this->spreadHost( shape_t{ B, 1, kKvChannels }, 1.7f );

            for ( int64_t b = 0; b < B; ++b )
            {
                std::memcpy( single_q_host.data() + b * kChannels, host_q.data() + ( b * tokens + t ) * kChannels,
                    kChannels * sizeof( float ) );
                std::memcpy( single_k_host.data() + b * kKvChannels, host_k.data() + ( b * tokens + t ) * kKvChannels,
                    kKvChannels * sizeof( float ) );
            }

            auto single_q = this->toDevice( single_q_host );
            auto single_k = this->toDevice( single_k_host );
            rope->getExecutionContext()->setDecodePosition( position + static_cast<int>( t ) );
            rope->decode( single_q, single_k, position + t );
            const std::vector<float> single = values( single_q, single_k );

            for ( int64_t b = 0; b < B; ++b )
            {
                std::memcpy( one_at_a_time.data() + ( b * tokens + t ) * kChannels, single.data() + b * kChannels,
                    kChannels * sizeof( float ) );
                std::memcpy( one_at_a_time.data() + q_size + ( b * tokens + t ) * kKvChannels,
                    single.data() + B * kChannels + b * kKvChannels, kKvChannels * sizeof( float ) );
            }
        }

        ASSERT_EQ( decoded.size(), prefilled.size() );

        std::size_t from_prefill = 0;
        std::size_t from_single = 0;

        for ( std::size_t i = 0; i < decoded.size(); ++i )
        {
            from_prefill += std::memcmp( &decoded[ i ], &prefilled[ i ], sizeof( float ) ) != 0;
            from_single += std::memcmp( &decoded[ i ], &one_at_a_time[ i ], sizeof( float ) ) != 0;
        }

        EXPECT_EQ( from_prefill, 0u ) << "against a prefill at the decode position";
        EXPECT_EQ( from_single, 0u ) << "against one-token decodes";
    }

    TYPED_TEST( RopeCudaTests, Decode_RefusesTokensPastTheBuiltLength )
    {
        const int64_t B = 2;
        const int64_t T = 6;
        const int64_t tokens = 3;

        auto rope = this->builtRope( shape_t{ B, T }, RuntimeMode::Inference );

        auto device_q = this->toDevice( this->spreadHost( shape_t{ B, tokens, kChannels }, 0.0f ) );
        auto device_k = this->toDevice( this->spreadHost( shape_t{ B, tokens, kKvChannels }, 1.7f ) );

        rope->getExecutionContext()->setDecodePosition( static_cast<int>( T - tokens ) );

        EXPECT_NO_THROW( rope->decode( device_q, device_k, T - tokens ) );
        EXPECT_THROW( rope->decode( device_q, device_k, T - tokens + 1 ), std::invalid_argument );
    }

    // ====================================================================
    // G. Built length -- it bounds every position, and costs no memory
    // ====================================================================

    // The angles are calculated where they are used, so the context length costs nothing here.
    TYPED_TEST( RopeCudaTests, Memory_HoldsNoStateAtAnyLength )
    {
        typename TestFixture::RopeType rope( "rope", this->config(), Device::Cuda( 0 ) );
        const BuildContext context = BuildContext( shape_t{ 1, kMaxSeq }, RuntimeMode::Inference, false )
            .withAllocationGranularity( allocationGranularity( Device::Cuda( 0 ) ) );

        EXPECT_EQ( rope.getRequiredMemory( context ).device_state_bytes, 0u );

        rope.build( context );

        EXPECT_EQ( rope.getMemoryStats().device_state_bytes, 0u );
    }

    // A rotation must not depend on the length the op was built for, or sizing by the context
    // would change every model's output.
    TYPED_TEST( RopeCudaTests, LastBuiltRow_IsBitIdenticalToTheTrainedMaximumBuild )
    {
        const int64_t B = 2;
        const int64_t T = 6;
        const int64_t chunk = 4;

        auto short_rope = this->builtRope( shape_t{ B, T }, RuntimeMode::Inference );
        auto full_rope = this->builtRope( shape_t{ B, kMaxSeq }, RuntimeMode::Inference );

        auto rotated = [&]( typename TestFixture::RopeType& rope, bool decode )
        {
            const int64_t rows = decode ? 1 : chunk;
            auto device_q = this->toDevice( this->spreadHost( shape_t{ B, rows, kChannels }, 0.0f ) );
            auto device_k = this->toDevice( this->spreadHost( shape_t{ B, rows, kKvChannels }, 1.7f ) );

            if ( decode )
            {
                rope.getExecutionContext()->setDecodePosition( T - 1 );
                rope.decode( device_q, device_k, T - 1 );
            }
            else
            {
                rope.prefill( device_q, device_k, T - chunk );
            }

            rope.synchronize();

            auto host_q = this->toFloat( device_q );
            auto host_k = this->toFloat( device_k );

            std::vector<float> values( host_q.data(), host_q.data() + host_q.size() );
            values.insert( values.end(), host_k.data(), host_k.data() + host_k.size() );

            return values;
        };

        for ( const bool decode : { false, true } )
        {
            const std::vector<float> from_short = rotated( *short_rope, decode );
            const std::vector<float> from_full = rotated( *full_rope, decode );

            ASSERT_EQ( from_short.size(), from_full.size() );

            std::size_t differing = 0;

            for ( std::size_t i = 0; i < from_short.size(); ++i )
            {
                if ( std::memcmp( &from_short[ i ], &from_full[ i ], sizeof( float ) ) != 0 )
                    ++differing;
            }

            EXPECT_EQ( differing, 0u ) << ( decode ? "decode" : "prefill" ) << " through the last built row";
        }
    }

    TYPED_TEST( RopeCudaTests, Prefill_RefusesPositionsPastTheBuiltLength )
    {
        const int64_t B = 2;
        const int64_t T = 6;
        const int64_t chunk = 4;

        auto rope = this->builtRope( shape_t{ B, T }, RuntimeMode::Inference );

        auto device_q = this->toDevice( this->spreadHost( shape_t{ B, chunk, kChannels }, 0.0f ) );
        auto device_k = this->toDevice( this->spreadHost( shape_t{ B, chunk, kKvChannels }, 1.7f ) );

        EXPECT_NO_THROW( rope->prefill( device_q, device_k, T - chunk ) );
        EXPECT_THROW( rope->prefill( device_q, device_k, T - chunk + 1 ), std::invalid_argument );
    }

    TYPED_TEST( RopeCudaTests, Decode_RefusesThePositionAtTheBuiltLength )
    {
        const int64_t B = 2;
        const int64_t T = 6;

        auto rope = this->builtRope( shape_t{ B, T }, RuntimeMode::Inference );

        auto device_q = this->toDevice( this->spreadHost( shape_t{ B, 1, kChannels }, 0.0f ) );
        auto device_k = this->toDevice( this->spreadHost( shape_t{ B, 1, kKvChannels }, 1.7f ) );

        rope->getExecutionContext()->setDecodePosition( T - 1 );

        EXPECT_NO_THROW( rope->decode( device_q, device_k, T - 1 ) );
        EXPECT_THROW( rope->decode( device_q, device_k, T ), std::invalid_argument );
    }

    TYPED_TEST( RopeCudaTests, Build_RefusesLengthPastTheTrainedMaximum )
    {
        typename TestFixture::RopeType rope( "rope", this->config(), Device::Cuda( 0 ) );

        EXPECT_THROW(
            rope.build( BuildContext( shape_t{ 1, kMaxSeq + 1 }, RuntimeMode::Inference, false ) ),
            std::invalid_argument );
    }

    // ====================================================================
    // D/F. Backward (training mode + inverse-rotation round-trip)
    // ====================================================================

    TYPED_TEST( RopeCudaTests, Backward_ThrowsWhenNotTraining )
    {
        const int64_t B = 2;
        const int64_t T = 4;
        auto rope = this->builtRope( shape_t{ B, T }, RuntimeMode::Inference );

        auto device_q = this->toDevice( this->spreadHost( shape_t{ B, T, kChannels }, 0.0f ) );
        auto device_k = this->toDevice( this->spreadHost( shape_t{ B, T, kKvChannels }, 1.7f ) );

        EXPECT_THROW( rope->backward( device_q, device_k ), std::runtime_error );
    }

    TYPED_TEST( RopeCudaTests, Backward_InverseRotationRecoversInput )
    {
        const int64_t B = 2;
        const int64_t T = 4;

        auto rope = this->builtRope( shape_t{ B, T }, RuntimeMode::Training );

        auto device_q = this->toDevice( this->spreadHost( shape_t{ B, T, kChannels }, 0.0f ) );
        auto device_k = this->toDevice( this->spreadHost( shape_t{ B, T, kKvChannels }, 1.7f ) );

        // Original (precision-rounded) values, before any rotation.
        auto q0 = this->toFloat( device_q );
        auto k0 = this->toFloat( device_k );

        // Forward rotates Q, K in place; backward inverse-rotates them back.
        rope->forward( device_q, device_k );
        rope->synchronize();

        auto [dq, dk] = rope->backward( device_q, device_k );
        rope->synchronize();

        std::vector<float> expected_q( q0.data(), q0.data() + q0.size() );
        std::vector<float> expected_k( k0.data(), k0.data() + k0.size() );

        this->expectClose( this->toFloat( dq ), expected_q, "round-trip Q" );
        this->expectClose( this->toFloat( dk ), expected_k, "round-trip K" );
    }

    // ====================================================================
    // G. Parameters (Rope is stateless)
    // ====================================================================

    TYPED_TEST( RopeCudaTests, Parameters_AreEmpty )
    {
        auto rope = this->builtRope( shape_t{ 2, 4 }, RuntimeMode::Inference );

        EXPECT_EQ( rope->parameterCount(), 0 );
        EXPECT_TRUE( rope->getParameters().empty() );
        EXPECT_TRUE( rope->getGradients().empty() );
    }

    // ====================================================================
    // J. Type identity
    // ====================================================================

    TYPED_TEST( RopeCudaTests, GetType_IsRope )
    {
        typename TestFixture::RopeType rope( "rope", this->config(), Device::Cuda( 0 ) );

        EXPECT_EQ( rope.getType(), ComponentType::Rope );
    }
}
