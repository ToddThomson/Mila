/**
 * @file CudaGqaOp.Selected.Cuda.cpp
 * @brief The selected decode and prefill (Qwen4.md 3.3): attention over only the cache positions an indexer chose.
 *
 * The gate is a host attention over exactly the selected rows of the keys and values the op cached, at FP32 and at
 * BF16 through both the cuBLASLt pipeline and the fused decode kernel; a selection of every position must equal the
 * ordinary decode; and a recorded step replayed with new positions and selections must equal the step called. The
 * prefill is held to the same host attention at each shape its two kernels serve, and past one pass of the merge.
 */

#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

import Mila;
import Compute.CudaGqaOp;
import Compute.GqaState;
import Compute.CudaExecutionContext;

namespace Mila::Tests::Dnn::Components::Attention::GQA::Selected
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;

    namespace
    {
        constexpr int kBatch = 2;
        constexpr int kNumHeads = 8;
        constexpr int kNumKvHeads = 2;
        constexpr int kHeadDim = 128;
        constexpr int kGroup = kNumHeads / kNumKvHeads;
        constexpr int kModelDim = kNumHeads * kHeadDim;
        constexpr int kKvDim = kNumKvHeads * kHeadDim;
        constexpr int kPackedQkv = kModelDim + 2 * kKvDim;
        constexpr int kContext = 64;
        constexpr int kChunk = 16;

        // Qwen 4's tiny indexer: a budget of 8 in blocks of 4, so 8 + 4 - 1 keys.
        constexpr int kSelectedKeys = 11;

        struct Fp32Case
        {
            static constexpr TensorDataType value = TensorDataType::FP32;
            static constexpr bool fused = false;
            static constexpr float atol = 1e-4f;
        };

        struct Bf16Case
        {
            static constexpr TensorDataType value = TensorDataType::BF16;
            static constexpr bool fused = false;
            static constexpr float atol = 2e-2f;
        };

        struct Bf16FusedCase
        {
            static constexpr TensorDataType value = TensorDataType::BF16;
            static constexpr bool fused = true;
            static constexpr float atol = 2e-2f;
        };

        using Cases = ::testing::Types<Fp32Case, Bf16Case, Bf16FusedCase>;

        class CaseNames
        {
        public:
            template<typename T>
            static std::string GetName( int )
            {
                if constexpr ( std::is_same_v<T, Fp32Case> )
                    return "Fp32";
                else if constexpr ( std::is_same_v<T, Bf16Case> )
                    return "Bf16";
                else
                    return "Bf16Fused";
            }
        };
    }

    template<typename TCase>
    class CudaGqaSelectedDecodeTests : public ::testing::Test
    {
    protected:
        static constexpr TensorDataType P = TCase::value;

        using HostFp32 = Tensor<TensorDataType::FP32, CpuMemoryResource>;
        using HostIds = Tensor<TensorDataType::INT32, CpuMemoryResource>;
        using DeviceTensor = Tensor<P, CudaDeviceMemoryResource>;
        using DeviceIds = Tensor<TensorDataType::INT32, CudaDeviceMemoryResource>;
        using Op = Compute::Cuda::Gqa::CudaGqaOp<P, false>;

        void SetUp() override
        {
            try
            {
                context_ = createExecutionContext( Device::Cuda( 0 ) );
            }
            catch ( const std::exception& )
            {
                context_ = nullptr;
            }

            if ( !context_ )
            {
                GTEST_SKIP() << "CUDA device not available";
            }

            q_permute_ = std::make_unique<DeviceTensor>( Device::Cuda( 0 ), shape_t{ kBatch, kNumHeads, kChunk, kHeadDim } );
            preatt_ = std::make_unique<DeviceTensor>( Device::Cuda( 0 ), shape_t{ kBatch, kNumHeads, kChunk, kContext } );
            att_ = std::make_unique<DeviceTensor>( Device::Cuda( 0 ), shape_t{ kBatch, kNumHeads, kChunk, kContext } );
            v_out_ = std::make_unique<DeviceTensor>( Device::Cuda( 0 ), shape_t{ kBatch, kNumHeads, kChunk, kHeadDim } );
            preatt_decode_ = std::make_unique<DeviceTensor>( Device::Cuda( 0 ), shape_t{ kBatch, kNumHeads, 1, kContext } );
            att_decode_ = std::make_unique<DeviceTensor>( Device::Cuda( 0 ), shape_t{ kBatch, kNumHeads, 1, kContext } );
            v_out_decode_ = std::make_unique<DeviceTensor>( Device::Cuda( 0 ), shape_t{ kBatch, kNumHeads, 1, kHeadDim } );
        }

        std::unique_ptr<Op> makeOp( dim_t selected_keys )
        {
            auto op = std::make_unique<Op>( context_.get(),
                GqaConfig( kModelDim, kNumHeads, kNumKvHeads ).withSelectedKeys( selected_keys ) );

            op->setUseFlashDecode( TCase::fused );
            op->build( BuildContext( shape_t{ kBatch, kContext, kPackedQkv }, RuntimeMode::Inference, false )
                .withPrefillSize( kChunk ) );
            op->initializeKvCache( kBatch, kContext );

            GqaState state;
            state.q_permute = q_permute_.get();
            state.preatt = preatt_.get();
            state.att = att_.get();
            state.v_out = v_out_.get();
            state.preatt_decode = preatt_decode_.get();
            state.att_decode = att_decode_.get();
            state.v_out_decode = v_out_decode_.get();
            op->setState( state );

            return op;
        }

        // Random values as the op's precision holds them: rounded through the device and read back.
        HostFp32 random( dim_t tokens, dim_t width, std::mt19937& rng )
        {
            std::uniform_real_distribution<float> dist( -1.0f, 1.0f );
            HostFp32 host( Device::Cpu(), shape_t{ kBatch, tokens, width } );

            for ( dim_t i = 0; i < host.size(); ++i )
                host.data()[ i ] = dist( rng );

            return toFloat( toDevice( host ) );
        }

        DeviceTensor toDevice( const HostFp32& host )
        {
            DeviceTensor device( Device::Cuda( 0 ), host.shape() );
            copy( host, device, context_.get() );
            context_->synchronize();

            return device;
        }

        HostFp32 toFloat( const DeviceTensor& device )
        {
            auto host = toHost<TensorDataType::FP32>( device, context_.get() );
            context_->synchronize();

            return host;
        }

        // Every token's keys and values, by position: [B, positions, NKV * HS].
        struct Sequence
        {
            HostFp32 keys;
            HostFp32 values;
        };

        // Prefill `prefill` random tokens in chunks, so the cache holds them at positions [0, prefill).
        Sequence prefill( Op& op, int prefill, std::mt19937& rng )
        {
            Sequence sequence{ HostFp32( Device::Cpu(), shape_t{ kBatch, kContext, kKvDim } ),
                HostFp32( Device::Cpu(), shape_t{ kBatch, kContext, kKvDim } ) };

            for ( int offset = 0; offset < prefill; offset += kChunk )
            {
                const int tokens = std::min( kChunk, prefill - offset );
                const HostFp32 q = random( tokens, kModelDim, rng );
                const HostFp32 k = random( tokens, kKvDim, rng );
                const HostFp32 v = random( tokens, kKvDim, rng );

                record( sequence, k, v, offset, tokens );

                DeviceTensor q_device = toDevice( q );
                DeviceTensor k_device = toDevice( k );
                DeviceTensor v_device = toDevice( v );
                DeviceTensor out( Device::Cuda( 0 ), shape_t{ kBatch, tokens, kModelDim } );

                op.prefill( q_device, k_device, v_device, out, offset );
            }

            context_->synchronize();

            return sequence;
        }

        static void record( Sequence& sequence, const HostFp32& k, const HostFp32& v, int offset, int tokens )
        {
            for ( int b = 0; b < kBatch; ++b )
            {
                for ( int t = 0; t < tokens; ++t )
                {
                    std::memcpy( sequence.keys.data() + ( b * kContext + offset + t ) * kKvDim,
                        k.data() + ( b * tokens + t ) * kKvDim, kKvDim * sizeof( float ) );
                    std::memcpy( sequence.values.data() + ( b * kContext + offset + t ) * kKvDim,
                        v.data() + ( b * tokens + t ) * kKvDim, kKvDim * sizeof( float ) );
                }
            }
        }

        // `count` ascending positions per batch row ending at `position`, then -1; rows differ in which they name.
        static HostIds selection( int position, int count, std::mt19937& rng )
        {
            HostIds ids( Device::Cpu(), shape_t{ kBatch, 1, kSelectedKeys } );

            for ( int b = 0; b < kBatch; ++b )
            {
                std::vector<int> earlier( position );
                std::iota( earlier.begin(), earlier.end(), 0 );
                std::shuffle( earlier.begin(), earlier.end(), rng );
                earlier.resize( count - 1 );
                earlier.push_back( position );
                std::sort( earlier.begin(), earlier.end() );

                for ( int j = 0; j < kSelectedKeys; ++j )
                    ids.data()[ b * kSelectedKeys + j ] = j < count ? earlier[ j ] : -1;
            }

            return ids;
        }

        DeviceIds toDevice( const HostIds& host )
        {
            DeviceIds device( Device::Cuda( 0 ), host.shape() );
            copy( host, device, context_.get() );
            context_->synchronize();

            return device;
        }

        // Softmax attention of q [B, 1, NH * HS] over exactly the rows `ids` names, in double.
        static std::vector<double> reference( const HostFp32& q, const Sequence& sequence, const HostIds& ids )
        {
            const double scale = 1.0 / std::sqrt( static_cast<double>( kHeadDim ) );
            std::vector<double> out( static_cast<size_t>( kBatch ) * kModelDim, 0.0 );

            for ( int b = 0; b < kBatch; ++b )
            {
                std::vector<int> rows;

                for ( int j = 0; j < kSelectedKeys; ++j )
                {
                    if ( ids.data()[ b * kSelectedKeys + j ] >= 0 )
                        rows.push_back( ids.data()[ b * kSelectedKeys + j ] );
                }

                for ( int h = 0; h < kNumHeads; ++h )
                {
                    const int kv = h / kGroup;
                    const float* query = q.data() + b * kModelDim + h * kHeadDim;
                    std::vector<double> scores;

                    for ( int row : rows )
                    {
                        const float* key = sequence.keys.data() + ( b * kContext + row ) * kKvDim + kv * kHeadDim;
                        double dot = 0.0;

                        for ( int d = 0; d < kHeadDim; ++d )
                            dot += static_cast<double>( query[ d ] ) * key[ d ];

                        scores.push_back( dot * scale );
                    }

                    const double top = *std::max_element( scores.begin(), scores.end() );
                    double sum = 0.0;

                    for ( double& s : scores )
                    {
                        s = std::exp( s - top );
                        sum += s;
                    }

                    for ( size_t r = 0; r < rows.size(); ++r )
                    {
                        const float* value = sequence.values.data() + ( b * kContext + rows[ r ] ) * kKvDim + kv * kHeadDim;

                        for ( int d = 0; d < kHeadDim; ++d )
                            out[ b * kModelDim + h * kHeadDim + d ] += scores[ r ] / sum * value[ d ];
                    }
                }
            }

            return out;
        }

        // One selected decode at `position` with fresh random q/k/v; returns its output and records the token.
        HostFp32 decodeSelected( Op& op, Sequence& sequence, int position, const HostIds& ids, HostFp32& q,
            std::mt19937& rng )
        {
            q = random( 1, kModelDim, rng );
            const HostFp32 k = random( 1, kKvDim, rng );
            const HostFp32 v = random( 1, kKvDim, rng );
            record( sequence, k, v, position, 1 );

            DeviceTensor q_device = toDevice( q );
            DeviceTensor k_device = toDevice( k );
            DeviceTensor v_device = toDevice( v );
            DeviceIds ids_device = toDevice( ids );
            DeviceTensor out( Device::Cuda( 0 ), shape_t{ kBatch, 1, kModelDim } );

            context_->setDecodePosition( position );
            op.decodeSelected( q_device, k_device, v_device, out, position, ids_device );

            return toFloat( out );
        }

        // A non-finite output is the largest difference: std::max would drop a NaN.
        static float maxDifference( const float* actual, const auto& expected, size_t count )
        {
            float worst = 0.0f;

            for ( size_t i = 0; i < count; ++i )
            {
                const float difference = static_cast<float>( std::fabs( actual[ i ] - expected[ i ] ) );

                if ( !std::isfinite( difference ) )
                    return std::numeric_limits<float>::infinity();

                worst = std::max( worst, difference );
            }

            return worst;
        }

        static float maxDifference( const HostFp32& actual, const std::vector<double>& expected )
        {
            return maxDifference( actual.data(), expected, expected.size() );
        }

        std::unique_ptr<IExecutionContext> context_;
        std::unique_ptr<DeviceTensor> q_permute_, preatt_, att_, v_out_, preatt_decode_, att_decode_, v_out_decode_;
    };

    TYPED_TEST_SUITE( CudaGqaSelectedDecodeTests, Cases, CaseNames );

    TYPED_TEST( CudaGqaSelectedDecodeTests, Config_RefusesASelectionOverASlidingWindow )
    {
        EXPECT_THROW( GqaConfig( kModelDim, kNumHeads, kNumKvHeads ).withWindow( 8 ).withSelectedKeys( 11 ).validate(),
            std::invalid_argument );
    }

    TYPED_TEST( CudaGqaSelectedDecodeTests, WithoutSelectedKeys_Refuses )
    {
        auto op = this->makeOp( 0 );
        std::mt19937 rng( 7u );
        auto sequence = this->prefill( *op, 8, rng );
        const auto ids = this->toDevice( TestFixture::selection( 8, 4, rng ) );

        typename TestFixture::DeviceTensor q( Device::Cuda( 0 ), shape_t{ kBatch, 1, kModelDim } );
        typename TestFixture::DeviceTensor kv( Device::Cuda( 0 ), shape_t{ kBatch, 1, kKvDim } );
        typename TestFixture::DeviceTensor out( Device::Cuda( 0 ), shape_t{ kBatch, 1, kModelDim } );

        EXPECT_THROW( op->decodeSelected( q, kv, kv, out, 8, ids ), std::logic_error );
    }

    // The gate: past the selection width, a selected decode equals attention over exactly the rows it names, for a
    // full selection and for one that ends early, at several positions.
    TYPED_TEST( CudaGqaSelectedDecodeTests, AttendsExactlyTheSelectedRows )
    {
        auto op = this->makeOp( kSelectedKeys );
        std::mt19937 rng( 2026u );
        auto sequence = this->prefill( *op, 40, rng );

        for ( int position = 40; position < 46; ++position )
        {
            const int count = ( position % 2 == 0 ) ? kSelectedKeys : 6;
            const auto ids = TestFixture::selection( position, count, rng );
            typename TestFixture::HostFp32 q( Device::Cpu(), shape_t{ kBatch, 1, kModelDim } );

            const auto actual = this->decodeSelected( *op, sequence, position, ids, q, rng );
            const auto expected = TestFixture::reference( q, sequence, ids );

            EXPECT_LT( TestFixture::maxDifference( actual, expected ), TypeParam::atol )
                << "position " << position << ", " << count << " rows";
        }
    }

    // A selection of every position is the ordinary decode.
    TYPED_TEST( CudaGqaSelectedDecodeTests, SelectingEveryPosition_EqualsDecode )
    {
        auto selected = this->makeOp( kSelectedKeys );
        auto dense = this->makeOp( 0 );
        std::mt19937 rng_selected( 99u );
        std::mt19937 rng_dense( 99u );
        auto sequence_selected = this->prefill( *selected, 6, rng_selected );
        auto sequence_dense = this->prefill( *dense, 6, rng_dense );

        for ( int position = 6; position < kSelectedKeys; ++position )
        {
            typename TestFixture::HostIds ids( Device::Cpu(), shape_t{ kBatch, 1, kSelectedKeys } );

            for ( int b = 0; b < kBatch; ++b )
                for ( int j = 0; j < kSelectedKeys; ++j )
                    ids.data()[ b * kSelectedKeys + j ] = j <= position ? j : -1;

            typename TestFixture::HostFp32 q( Device::Cpu(), shape_t{ kBatch, 1, kModelDim } );
            const auto actual = this->decodeSelected( *selected, sequence_selected, position, ids, q, rng_selected );

            const auto q_dense = this->random( 1, kModelDim, rng_dense );
            const auto k_dense = this->random( 1, kKvDim, rng_dense );
            const auto v_dense = this->random( 1, kKvDim, rng_dense );
            auto q_device = this->toDevice( q_dense );
            auto k_device = this->toDevice( k_dense );
            auto v_device = this->toDevice( v_dense );
            typename TestFixture::DeviceTensor out( Device::Cuda( 0 ), shape_t{ kBatch, 1, kModelDim } );

            this->context_->setDecodePosition( position );
            dense->decode( q_device, k_device, v_device, out, position );
            const auto expected = this->toFloat( out );

            EXPECT_LT( TestFixture::maxDifference( actual.data(), expected.data(), static_cast<size_t>( expected.size() ) ),
                TypeParam::atol ) << "position " << position;
        }
    }

    // A recorded selected decode, replayed with each step's position and selection written into device memory,
    // equals the step called.
    TYPED_TEST( CudaGqaSelectedDecodeTests, ReplayedEqualsCalled )
    {
        auto called = this->makeOp( kSelectedKeys );
        auto replayed = this->makeOp( kSelectedKeys );
        std::mt19937 rng_called( 5u );
        std::mt19937 rng_replayed( 5u );
        auto sequence_called = this->prefill( *called, 32, rng_called );
        auto sequence_replayed = this->prefill( *replayed, 32, rng_replayed );

        auto* cuda_context = dynamic_cast<CudaExecutionContext*>( this->context_.get() );
        ASSERT_NE( cuda_context, nullptr );
        cudaStream_t stream = cuda_context->getStream();

        typename TestFixture::DeviceTensor q( Device::Cuda( 0 ), shape_t{ kBatch, 1, kModelDim } );
        typename TestFixture::DeviceTensor k( Device::Cuda( 0 ), shape_t{ kBatch, 1, kKvDim } );
        typename TestFixture::DeviceTensor v( Device::Cuda( 0 ), shape_t{ kBatch, 1, kKvDim } );
        typename TestFixture::DeviceIds ids( Device::Cuda( 0 ), shape_t{ kBatch, 1, kSelectedKeys } );
        typename TestFixture::DeviceTensor out( Device::Cuda( 0 ), shape_t{ kBatch, 1, kModelDim } );

        // The step's inputs, drawn from the replayed stream so both ops see the same values.
        auto writeStep = [&]( int position ) {
            const auto host_q = this->random( 1, kModelDim, rng_replayed );
            const auto host_k = this->random( 1, kKvDim, rng_replayed );
            const auto host_v = this->random( 1, kKvDim, rng_replayed );
            const auto host_ids = TestFixture::selection( position, ( position % 3 == 0 ) ? 7 : kSelectedKeys, rng_replayed );

            copy( host_q, q, this->context_.get() );
            copy( host_k, k, this->context_.get() );
            copy( host_v, v, this->context_.get() );
            copy( host_ids, ids, this->context_.get() );
            this->context_->setDecodePosition( position );
            this->context_->synchronize();
        };

        auto callStep = [&]( int position ) {
            called->decodeSelected( q, k, v, out, position, ids );
            const auto host = this->toFloat( out );

            return std::vector<float>( host.data(), host.data() + host.size() );
        };

        // The first step is called on both, so the replayed op's first call is not the one recorded.
        writeStep( 32 );
        (void)callStep( 32 );
        replayed->decodeSelected( q, k, v, out, 32, ids );
        this->context_->synchronize();

        writeStep( 33 );
        const auto expected_first = callStep( 33 );

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graph_exec = nullptr;
        typename TestFixture::DeviceTensor replayed_out( Device::Cuda( 0 ), shape_t{ kBatch, 1, kModelDim } );

        ASSERT_EQ( cudaStreamBeginCapture( stream, cudaStreamCaptureModeThreadLocal ), cudaSuccess );
        replayed->decodeSelected( q, k, v, replayed_out, 33, ids );
        ASSERT_EQ( cudaStreamEndCapture( stream, &graph ), cudaSuccess );
        ASSERT_EQ( cudaGraphInstantiate( &graph_exec, graph, 0 ), cudaSuccess );

        for ( int position = 33; position < 40; ++position )
        {
            std::vector<float> expected = expected_first;

            if ( position > 33 )
            {
                writeStep( position );
                expected = callStep( position );
            }

            ASSERT_EQ( cudaGraphLaunch( graph_exec, stream ), cudaSuccess );
            const auto actual = this->toFloat( replayed_out );

            EXPECT_EQ( std::memcmp( actual.data(), expected.data(), expected.size() * sizeof( float ) ), 0 )
                << "position " << position;
        }

        cudaGraphExecDestroy( graph_exec );
        cudaGraphDestroy( graph );
    }

    // The prefill of a chunk in which every query attends its own selection. A chunk longer than the selection width
    // never takes the ordinary prefill, so the op needs no shared state and fills its own cache.
    template<typename TCase>
    class CudaGqaSelectedPrefillTests : public ::testing::Test
    {
    protected:
        static constexpr TensorDataType P = TCase::value;
        using DeviceTensor = Tensor<P, CudaDeviceMemoryResource>;
        using DeviceIds = Tensor<TensorDataType::INT32, CudaDeviceMemoryResource>;
        using HostFp32 = Tensor<TensorDataType::FP32, CpuMemoryResource>;
        using HostIds = Tensor<TensorDataType::INT32, CpuMemoryResource>;
        using Op = Compute::Cuda::Gqa::CudaGqaOp<P, false>;

        struct Shape
        {
            int batch;
            int heads;
            int kv_heads;
            int head_dim;
            int width;      ///< Positions a selection holds.
            int chunk;      ///< Tokens of a full chunk, more than width.
            int tokens;     ///< Tokens prefilled; the last chunk holds the remainder.
        };

        void SetUp() override
        {
            try
            {
                context_ = createExecutionContext( Device::Cuda( 0 ) );
            }
            catch ( const std::exception& )
            {
                context_ = nullptr;
            }

            if ( !context_ )
            {
                GTEST_SKIP() << "CUDA device not available";
            }
        }

        DeviceTensor toDevice( const HostFp32& host )
        {
            DeviceTensor device( Device::Cuda( 0 ), host.shape() );
            copy( host, device, context_.get() );
            context_->synchronize();

            return device;
        }

        HostFp32 toFloat( const DeviceTensor& device )
        {
            auto host = toHost<TensorDataType::FP32>( device, context_.get() );
            context_->synchronize();

            return host;
        }

        // Random values as the op's precision holds them.
        HostFp32 random( int batch, int tokens, int width, std::mt19937& rng )
        {
            std::uniform_real_distribution<float> dist( -1.0f, 1.0f );
            HostFp32 host( Device::Cpu(), shape_t{ batch, tokens, width } );

            for ( dim_t i = 0; i < host.size(); ++i )
                host.data()[ i ] = dist( rng );

            return toFloat( toDevice( host ) );
        }

        // Each query names itself and earlier positions drawn from a pool its neighbours share, as an indexer's
        // selections overlap: some queries full, some ending early, and query 5 naming nothing.
        static HostIds selections( const Shape& shape, int offset, int tokens, std::mt19937& rng )
        {
            HostIds ids( Device::Cpu(), shape_t{ shape.batch, tokens, shape.width } );
            std::fill( ids.data(), ids.data() + ids.size(), -1 );

            for ( int b = 0; b < shape.batch; ++b )
            {
                std::vector<int> pool;

                for ( int t = 0; t < tokens; ++t )
                {
                    const int position = offset + t;

                    if ( t == 5 )
                        continue;

                    if ( t % 7 == 0 )
                    {
                        pool.clear();

                        for ( int i = 0; i < 2 * shape.width && position > 0; ++i )
                            pool.push_back( static_cast<int>( rng() % static_cast<unsigned>( position ) ) );
                    }

                    std::vector<int> rows( pool );
                    std::shuffle( rows.begin(), rows.end(), rng );
                    rows.push_back( position );
                    std::reverse( rows.begin(), rows.end() );
                    rows.resize( std::min<std::size_t>( rows.size(), t % 3 == 0 ? shape.width / 2 : shape.width ) );
                    std::sort( rows.begin(), rows.end() );
                    rows.erase( std::unique( rows.begin(), rows.end() ), rows.end() );
                    std::copy( rows.begin(), rows.end(), ids.data() + ( b * tokens + t ) * shape.width );
                }
            }

            return ids;
        }

        // Prefills shape.tokens positions and holds the last chunk to a host attention over exactly the selected rows.
        void expectHostAttention( const Shape& shape )
        {
            const int model_dim = shape.heads * shape.head_dim;
            const int kv_dim = shape.kv_heads * shape.head_dim;

            Op op( context_.get(), GqaConfig( model_dim, shape.heads, shape.kv_heads ).withSelectedKeys( shape.width ) );
            const auto build = BuildContext( shape_t{ shape.batch, shape.tokens, model_dim + 2 * kv_dim },
                RuntimeMode::Inference, false ).withPrefillSize( shape.chunk );
            const std::size_t required_scratch = op.getRequiredScratchBytes( build );
            op.build( build );
            op.initializeKvCache( shape.batch, shape.tokens );

            EXPECT_EQ( op.getScratchBytes(), required_scratch );

            std::mt19937 rng( 2026u );
            HostFp32 keys( Device::Cpu(), shape_t{ shape.batch, shape.tokens, kv_dim } );
            HostFp32 values( Device::Cpu(), shape_t{ shape.batch, shape.tokens, kv_dim } );

            for ( int offset = 0; offset < shape.tokens; offset += shape.chunk )
            {
                const int tokens = std::min( shape.chunk, shape.tokens - offset );
                ASSERT_GT( offset + tokens, shape.width );

                const HostFp32 q = random( shape.batch, tokens, model_dim, rng );
                const HostFp32 k = random( shape.batch, tokens, kv_dim, rng );
                const HostFp32 v = random( shape.batch, tokens, kv_dim, rng );
                const HostIds ids = selections( shape, offset, tokens, rng );

                for ( int b = 0; b < shape.batch; ++b )
                {
                    const std::size_t to = static_cast<std::size_t>( b * shape.tokens + offset ) * kv_dim;
                    const std::size_t from = static_cast<std::size_t>( b ) * tokens * kv_dim;
                    std::memcpy( keys.data() + to, k.data() + from, sizeof( float ) * tokens * kv_dim );
                    std::memcpy( values.data() + to, v.data() + from, sizeof( float ) * tokens * kv_dim );
                }

                DeviceTensor q_device = toDevice( q );
                DeviceTensor k_device = toDevice( k );
                DeviceTensor v_device = toDevice( v );
                DeviceIds ids_device( Device::Cuda( 0 ), ids.shape() );
                copy( ids, ids_device, context_.get() );
                DeviceTensor out( Device::Cuda( 0 ), shape_t{ shape.batch, tokens, model_dim } );

                op.prefillSelected( q_device, k_device, v_device, out, offset, ids_device );
                context_->synchronize();

                if ( offset + tokens == shape.tokens )
                    EXPECT_LT( worstDifference( shape, q, keys, values, ids, toFloat( out ) ), TCase::atol );
            }
        }

        static float worstDifference( const Shape& shape, const HostFp32& q, const HostFp32& keys, const HostFp32& values,
            const HostIds& ids, const HostFp32& actual )
        {
            const int tokens = static_cast<int>( q.shape()[ 1 ] );
            const int group = shape.heads / shape.kv_heads;
            const int model_dim = shape.heads * shape.head_dim;
            const int kv_dim = shape.kv_heads * shape.head_dim;
            const double scale = 1.0 / std::sqrt( static_cast<double>( shape.head_dim ) );
            float worst = 0.0f;

            for ( int query = 0; query < shape.batch * tokens; ++query )
            {
                const int b = query / tokens;
                std::vector<int> rows;

                for ( int j = 0; j < shape.width; ++j )
                {
                    if ( ids.data()[ query * shape.width + j ] >= 0 )
                        rows.push_back( ids.data()[ query * shape.width + j ] );
                }

                for ( int h = 0; h < shape.heads; ++h )
                {
                    const std::size_t head = static_cast<std::size_t>( query ) * model_dim + h * shape.head_dim;
                    std::vector<double> scores;
                    std::vector<double> expected( shape.head_dim, 0.0 );
                    double top = -std::numeric_limits<double>::infinity();
                    double sum = 0.0;

                    const auto cached = [&]( const HostFp32& cache, int row )
                    {
                        return cache.data() + static_cast<std::size_t>( b * shape.tokens + row ) * kv_dim
                            + ( h / group ) * shape.head_dim;
                    };

                    for ( const int row : rows )
                    {
                        double dot = 0.0;

                        for ( int d = 0; d < shape.head_dim; ++d )
                            dot += static_cast<double>( q.data()[ head + d ] ) * cached( keys, row )[ d ];

                        scores.push_back( dot * scale );
                        top = std::max( top, scores.back() );
                    }

                    for ( double& score : scores )
                    {
                        score = std::exp( score - top );
                        sum += score;
                    }

                    for ( std::size_t r = 0; r < rows.size(); ++r )
                    {
                        for ( int d = 0; d < shape.head_dim; ++d )
                            expected[ d ] += scores[ r ] / sum * cached( values, rows[ r ] )[ d ];
                    }

                    for ( int d = 0; d < shape.head_dim; ++d )
                    {
                        const float difference = static_cast<float>( std::fabs( actual.data()[ head + d ] - expected[ d ] ) );

                        // A non-finite output is the largest difference: std::max would drop a NaN.
                        if ( !std::isfinite( difference ) )
                            return std::numeric_limits<float>::infinity();

                        worst = std::max( worst, difference );
                    }
                }
            }

            return worst;
        }

        std::unique_ptr<IExecutionContext> context_;
    };

    using PrefillCases = ::testing::Types<Fp32Case, Bf16Case>;
    TYPED_TEST_SUITE( CudaGqaSelectedPrefillTests, PrefillCases, CaseNames );

    // Eight queries of eight heads fill a block of the packed kernel at Qwen 4's shape; the last chunk's 45 do not.
    TYPED_TEST( CudaGqaSelectedPrefillTests, Qwen4Heads_AttendsExactlyTheSelectedRows )
    {
        this->expectHostAttention( { 2, 16, 2, 256, 35, 64, 173 } );
    }

    TYPED_TEST( CudaGqaSelectedPrefillTests, HeadDim128_AttendsExactlyTheSelectedRows )
    {
        this->expectHostAttention( { 2, 8, 2, 128, 35, 64, 173 } );
    }

    TYPED_TEST( CudaGqaSelectedPrefillTests, HeadDim512_AttendsExactlyTheSelectedRows )
    {
        this->expectHostAttention( { 1, 8, 1, 512, 35, 64, 173 } );
    }

    // Five heads a group leave rows of the packed kernel's block unused.
    TYPED_TEST( CudaGqaSelectedPrefillTests, GroupThatDoesNotFillABlock_AttendsExactlyTheSelectedRows )
    {
        this->expectHostAttention( { 1, 10, 2, 256, 35, 64, 173 } );
    }

    // A head size the packed kernel does not serve: each query walks its own selection.
    TYPED_TEST( CudaGqaSelectedPrefillTests, HeadDim64_AttendsExactlyTheSelectedRows )
    {
        this->expectHostAttention( { 2, 8, 2, 64, 35, 64, 173 } );
    }

    // Selections reach past the 32768 positions one pass of the merge covers.
    TYPED_TEST( CudaGqaSelectedPrefillTests, LongCache_AttendsExactlyTheSelectedRows )
    {
        this->expectHostAttention( { 1, 4, 2, 128, 131, 2048, 67633 } );
    }
}
