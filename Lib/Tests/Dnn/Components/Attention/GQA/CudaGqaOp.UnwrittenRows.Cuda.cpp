/**
 * @file CudaGqaOp.UnwrittenRows.Cuda.cpp
 * @brief No fused attention pass depends on a KV cache row nothing has written, and none writes past its own rows
 *        (Qwen4-MoE.md 6.1), at Qwen 4's attention shape over both cache formats.
 */

#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

import Mila;
import Compute.CudaGqaOp;
import Compute.KvCacheView;

namespace Mila::Tests::Dnn::Components::Attention::GQA::UnwrittenRows
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;

    namespace
    {
        // Qwen 4's full-attention layers.
        constexpr int kNumHeads = 24;
        constexpr int kNumKvHeads = 2;
        constexpr int kHeadDim = 256;
        constexpr int kModelDim = kNumHeads * kHeadDim;
        constexpr int kKvDim = kNumKvHeads * kHeadDim;

        constexpr int kChunk = 128;

        // Seven tokens is the most a round with the draft head checks.
        constexpr int kDecodeTokens = 7;

        struct Shape
        {
            int capacity;           ///< Rows of the cache.
            int selected_keys;      ///< Rows a selection holds.
            std::vector<int> held;  ///< Rows written before each pass.
        };

        /// What the rows nothing has written hold when a pass starts.
        enum class Fill
        {
            Zero,
            NaN,

            /// Finite and large: a comparison or a maximum can drop a NaN, and these would win it.
            Large
        };

        enum class Pass
        {
            Prefill,
            SelectedPrefill,
            Decode,
            SelectedDecode,
            WriteKeysValues
        };

        struct Call
        {
            Pass pass;
            int tokens;
        };

        const char* nameOf( Pass pass )
        {
            switch ( pass )
            {
                case Pass::Prefill:
                    return "prefill";

                case Pass::SelectedPrefill:
                    return "selected prefill";

                case Pass::Decode:
                    return "decode";

                case Pass::SelectedDecode:
                    return "selected decode";

                case Pass::WriteKeysValues:
                    return "keys and values alone";
            }

            return "";
        }

        struct Bf16Cache
        {
            static constexpr bool fp8 = false;
        };

        struct Fp8Cache
        {
            static constexpr bool fp8 = true;
        };

        class CacheNames
        {
        public:
            template<typename T>
            static std::string GetName( int )
            {
                return T::fp8 ? "Fp8Cache" : "Bf16Cache";
            }
        };
    }

    template<typename TCache>
    class CudaGqaUnwrittenRowsTests : public ::testing::Test
    {
    protected:
        using HostFp32 = Tensor<TensorDataType::FP32, CpuMemoryResource>;
        using HostIds = Tensor<TensorDataType::INT32, CpuMemoryResource>;
        using DeviceBf16 = Tensor<TensorDataType::BF16, CudaDeviceMemoryResource>;
        using DeviceIds = Tensor<TensorDataType::INT32, CudaDeviceMemoryResource>;
        using Op = Compute::Cuda::Gqa::CudaGqaOp<TensorDataType::BF16, false, TCache::fp8>;

        /// One tensor of the cache, [NKV, capacity, row_bytes]: K, V, and for an FP8 cache the scales of each.
        struct CacheTensor
        {
            const char* name;
            std::byte* device;
            std::size_t row_bytes;
            bool scales;
        };

        /// The bytes of every cache tensor, in cacheTensors() order.
        using CacheBytes = std::vector<std::vector<std::byte>>;

        struct Inputs
        {
            DeviceBf16 q;
            DeviceBf16 k;
            DeviceBf16 v;
            DeviceIds selected;
        };

        struct Result
        {
            std::vector<std::uint16_t> output;  ///< BF16 bits, [tokens, model_dim].
            CacheBytes cache;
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

        /// The op with every row of its cache written, and the bytes those rows hold.
        void build( const Shape& shape )
        {
            capacity_ = shape.capacity;
            selected_keys_ = shape.selected_keys;

            op_ = std::make_unique<Op>( context_.get(),
                GqaConfig( kModelDim, kNumHeads, kNumKvHeads ).withSelectedKeys( selected_keys_ ) );
            op_->setUseFlashPrefill( true );
            op_->setUseFlashDecode( true );
            op_->build( BuildContext( shape_t{ 1, capacity_, kModelDim + 2 * kKvDim }, RuntimeMode::Inference, false )
                .withPrefillSize( kChunk ).withDecodeTokens( kDecodeTokens ) );
            op_->initializeKvCache( 1, capacity_ );

            const DeviceBf16 k = random( capacity_, kKvDim );
            const DeviceBf16 v = random( capacity_, kKvDim );
            op_->writeKeysValues( k, v, 0 );
            written_ = readCache();
        }

        DeviceBf16 random( int tokens, int width )
        {
            std::uniform_real_distribution<float> distribution( -1.0f, 1.0f );
            HostFp32 host( Device::Cpu(), shape_t{ 1, tokens, width } );

            for ( dim_t i = 0; i < host.size(); ++i )
                host.data()[ i ] = distribution( generator_ );

            DeviceBf16 device( Device::Cuda( 0 ), host.shape() );
            copy( host, device, context_.get() );
            context_->synchronize();

            return device;
        }

        /// Ascending positions then -1 for each token: its own, the last row held before the call, and others drawn
        /// from every row up to its own. One token in three leaves half its selection unused.
        DeviceIds selections( int held, int tokens )
        {
            HostIds ids( Device::Cpu(), shape_t{ 1, tokens, selected_keys_ } );
            std::fill( ids.data(), ids.data() + ids.size(), -1 );

            for ( int t = 0; t < tokens; ++t )
            {
                const int position = held + t;
                const int count = std::min( position + 1, t % 3 == 2 ? selected_keys_ / 2 : selected_keys_ );
                std::vector<bool> chosen( static_cast<std::size_t>( position ) + 1, false );
                int named = 0;

                const auto choose = [&]( int row )
                {
                    if ( !chosen[ row ] )
                    {
                        chosen[ row ] = true;
                        ++named;
                    }
                };

                choose( position );

                if ( held > 0 )
                    choose( held - 1 );

                while ( named < count )
                    choose( static_cast<int>( generator_() % static_cast<unsigned>( position + 1 ) ) );

                std::int32_t* row = ids.data() + static_cast<std::ptrdiff_t>( t ) * selected_keys_;

                for ( int p = 0; p <= position; ++p )
                {
                    if ( chosen[ p ] )
                        *row++ = p;
                }
            }

            DeviceIds device( Device::Cuda( 0 ), ids.shape() );
            copy( ids, device, context_.get() );
            context_->synchronize();

            return device;
        }

        std::vector<CacheTensor> cacheTensors() const
        {
            const KvCacheView view = op_->getKvCacheView();

            // The view is read-only for a reader of the cache; the test stands in for whatever fills its empty rows.
            const auto bytes = []( const void* pointer )
            {
                return static_cast<std::byte*>( const_cast<void*>( pointer ) );
            };

            const std::size_t row_bytes = kHeadDim * ( view.fp8 ? sizeof( std::uint8_t ) : sizeof( std::uint16_t ) );
            std::vector<CacheTensor> tensors{
                { "K", bytes( view.keys ), row_bytes, false },
                { "V", bytes( view.values ), row_bytes, false } };

            if ( view.fp8 )
            {
                tensors.push_back( { "K scales", bytes( view.key_scales ), sizeof( float ), true } );
                tensors.push_back( { "V scales", bytes( view.value_scales ), sizeof( float ), true } );
            }

            return tensors;
        }

        CacheBytes readCache()
        {
            context_->synchronize();
            CacheBytes bytes;

            for ( const CacheTensor& tensor : cacheTensors() )
            {
                std::vector<std::byte>& host = bytes.emplace_back( kNumKvHeads * capacity_ * tensor.row_bytes );
                EXPECT_EQ( cudaMemcpy( host.data(), tensor.device, host.size(), cudaMemcpyDeviceToHost ), cudaSuccess );
            }

            return bytes;
        }

        void writeCache( const CacheBytes& bytes )
        {
            context_->synchronize();
            const std::vector<CacheTensor> tensors = cacheTensors();

            for ( std::size_t i = 0; i < tensors.size(); ++i )
            {
                ASSERT_EQ( cudaMemcpy( tensors[ i ].device, bytes[ i ].data(), bytes[ i ].size(), cudaMemcpyHostToDevice ),
                    cudaSuccess );
            }
        }

        static std::vector<std::byte> filledRow( const CacheTensor& tensor, Fill fill )
        {
            std::vector<std::byte> row( tensor.row_bytes, std::byte{ 0 } );

            const auto repeat = [&]( auto value )
            {
                for ( std::size_t at = 0; at < row.size(); at += sizeof( value ) )
                    std::memcpy( row.data() + at, &value, sizeof( value ) );
            };

            if ( fill == Fill::Zero )
                return row;

            const bool nan = fill == Fill::NaN;

            if ( tensor.scales )
                repeat( nan ? std::numeric_limits<float>::quiet_NaN() : 1000.0f );
            else if constexpr ( TCache::fp8 )
                repeat( static_cast<std::uint8_t>( nan ? 0x7F : 0x7E ) );       // 448, E4M3's largest
            else
                repeat( static_cast<std::uint16_t>( nan ? 0x7FC0 : 0x4640 ) );  // 12288

            return row;
        }

        /// Rows [first, end) of every KV head of cache tensor `index`, set to `fill`.
        void fillRows( CacheBytes& bytes, std::size_t index, int first, int end, Fill fill ) const
        {
            const CacheTensor tensor = cacheTensors()[ index ];
            const std::vector<std::byte> row = filledRow( tensor, fill );

            for ( int kv = 0; kv < kNumKvHeads; ++kv )
            {
                for ( int r = first; r < end; ++r )
                    std::copy( row.begin(), row.end(), bytes[ index ].begin() + rowOffset( tensor, kv, r ) );
            }
        }

        std::ptrdiff_t rowOffset( const CacheTensor& tensor, int kv, int row ) const
        {
            return ( static_cast<std::ptrdiff_t>( kv ) * capacity_ + row ) * static_cast<std::ptrdiff_t>( tensor.row_bytes );
        }

        /// The cache as written up to `held`, and `fill` in every row past it.
        CacheBytes heldRows( int held, Fill fill ) const
        {
            CacheBytes bytes = written_;

            for ( std::size_t i = 0; i < bytes.size(); ++i )
                fillRows( bytes, i, held, capacity_, fill );

            return bytes;
        }

        Inputs inputsFor( const Call& call, int held )
        {
            return Inputs{ random( call.tokens, kModelDim ), random( call.tokens, kKvDim ), random( call.tokens, kKvDim ),
                selections( held, call.tokens ) };
        }

        Result run( const Call& call, int held, const Inputs& inputs, const CacheBytes& cache )
        {
            writeCache( cache );
            DeviceBf16 output( Device::Cuda( 0 ), shape_t{ 1, call.tokens, kModelDim } );
            context_->setDecodePosition( held );

            switch ( call.pass )
            {
                case Pass::Prefill:
                    op_->prefill( inputs.q, inputs.k, inputs.v, output, held );
                    break;

                case Pass::SelectedPrefill:
                    op_->prefillSelected( inputs.q, inputs.k, inputs.v, output, held, inputs.selected );
                    break;

                case Pass::Decode:
                    op_->decode( inputs.q, inputs.k, inputs.v, output, held );
                    break;

                case Pass::SelectedDecode:
                    op_->decodeSelected( inputs.q, inputs.k, inputs.v, output, held, inputs.selected );
                    break;

                case Pass::WriteKeysValues:
                    op_->writeKeysValues( inputs.k, inputs.v, held );
                    break;
            }

            Result result;
            result.cache = readCache();

            if ( call.pass != Pass::WriteKeysValues )
            {
                result.output.resize( static_cast<std::size_t>( call.tokens ) * kModelDim );
                EXPECT_EQ( cudaMemcpy( result.output.data(), output.rawData(), result.output.size() * sizeof( std::uint16_t ),
                    cudaMemcpyDeviceToHost ), cudaSuccess );
            }

            return result;
        }

        static bool allFinite( const std::vector<std::uint16_t>& output )
        {
            return std::all_of( output.begin(), output.end(),
                []( std::uint16_t bits ) { return ( bits & 0x7F80 ) != 0x7F80; } );
        }

        /// The rows up to the call's end are the clean run's, whatever lay in them before; those past it still hold `fill`.
        void expectCache( const CacheBytes& actual, const CacheBytes& clean, int end, Fill fill ) const
        {
            CacheBytes expected = clean;

            for ( std::size_t i = 0; i < expected.size(); ++i )
                fillRows( expected, i, end, capacity_, fill );

            const std::vector<CacheTensor> tensors = cacheTensors();

            for ( std::size_t i = 0; i < tensors.size(); ++i )
            {
                const auto [ first, other ] = std::mismatch( actual[ i ].begin(), actual[ i ].end(), expected[ i ].begin() );

                if ( first != actual[ i ].end() )
                {
                    const std::ptrdiff_t row = ( first - actual[ i ].begin() ) / static_cast<std::ptrdiff_t>( tensors[ i ].row_bytes );
                    ADD_FAILURE() << tensors[ i ].name << " of KV head " << row / capacity_ << " differs at row "
                        << row % capacity_ << "; the call's rows end at " << end;
                }
            }
        }

        void expectIndependentOfUnwrittenRows( const Call& call, int held )
        {
            SCOPED_TRACE( std::string( nameOf( call.pass ) ) + ", " + std::to_string( call.tokens ) + " tokens after "
                + std::to_string( held ) + " of " + std::to_string( capacity_ ) + " rows" );

            const int end = held + call.tokens;
            const Inputs inputs = inputsFor( call, held );
            const Result clean = run( call, held, inputs, heldRows( held, Fill::Zero ) );

            EXPECT_TRUE( allFinite( clean.output ) );
            expectCache( clean.cache, clean.cache, end, Fill::Zero );

            for ( const Fill fill : { Fill::NaN, Fill::Large } )
            {
                SCOPED_TRACE( fill == Fill::NaN ? "unwritten rows NaN" : "unwritten rows large" );
                const Result result = run( call, held, inputs, heldRows( held, fill ) );

                EXPECT_TRUE( result.output == clean.output ) << "the output depends on a row nothing has written";
                expectCache( result.cache, clean.cache, end, fill );
            }

            if ( held == 0 || call.pass == Pass::WriteKeysValues )
                return;

            // The same NaN one row earlier, where every token attends it, reaches every token's output: from each cache
            // tensor alone, so the comparison above would have shown a read of any of them.
            const std::vector<CacheTensor> tensors = cacheTensors();

            for ( std::size_t i = 0; i < tensors.size(); ++i )
            {
                CacheBytes cache = heldRows( held, Fill::Zero );
                fillRows( cache, i, held - 1, held, Fill::NaN );
                const Result result = run( call, held, inputs, cache );

                for ( int t = 0; t < call.tokens; ++t )
                {
                    const std::size_t token = static_cast<std::size_t>( t ) * kModelDim;

                    EXPECT_FALSE( std::equal( clean.output.begin() + token, clean.output.begin() + token + kModelDim,
                        result.output.begin() + token ) )
                        << "a NaN in " << tensors[ i ].name << " of the last row held does not reach token " << t;
                }
            }
        }

        void expectEveryPass( const Shape& shape )
        {
            static constexpr std::array<Call, 14> kCalls{ {
                { Pass::Prefill, 1 }, { Pass::Prefill, 45 }, { Pass::Prefill, kChunk },
                { Pass::SelectedPrefill, 1 }, { Pass::SelectedPrefill, 45 }, { Pass::SelectedPrefill, kChunk },
                { Pass::Decode, 1 }, { Pass::Decode, 2 }, { Pass::Decode, kDecodeTokens },
                { Pass::SelectedDecode, 1 }, { Pass::SelectedDecode, 2 }, { Pass::SelectedDecode, kDecodeTokens },
                { Pass::WriteKeysValues, 1 }, { Pass::WriteKeysValues, 45 } } };

            build( shape );

            for ( const Call& call : kCalls )
            {
                for ( const int held : shape.held )
                    expectIndependentOfUnwrittenRows( call, held );

                // The call whose last token takes the cache's last row.
                expectIndependentOfUnwrittenRows( call, capacity_ - call.tokens );
            }
        }

        std::unique_ptr<IExecutionContext> context_;
        std::unique_ptr<Op> op_;
        std::mt19937 generator_{ 2026u };
        CacheBytes written_;
        int capacity_{ 0 };
        int selected_keys_{ 0 };
    };

    using Caches = ::testing::Types<Bf16Cache, Fp8Cache>;
    TYPED_TEST_SUITE( CudaGqaUnwrittenRowsTests, Caches, CacheNames );

    // The kernels stage 32 keys at a time and split a decode's band at 64 keys or more: lengths to either side of both,
    // where a pass's last tile runs past the rows written.
    TYPED_TEST( CudaGqaUnwrittenRowsTests, AroundTheKernelsTiles )
    {
        this->expectEveryPass( { 1024, 35, { 0, 1, 31, 32, 33, 63, 64, 65, 127, 128, 129, 500 } } );
    }

    // Qwen 4's own selection of 2,051 rows, with fewer rows held than it names, about as many, and more.
    TYPED_TEST( CudaGqaUnwrittenRowsTests, AtQwen4sSelection )
    {
        this->expectEveryPass( { 8192, 2051, { 1000, 2050, 2051, 3000 } } );
    }

    // A conversation saved and restored moves the rows it holds and no other.
    TYPED_TEST( CudaGqaUnwrittenRowsTests, SavedStateHoldsAndRestoresOnlyWrittenRows )
    {
        constexpr int kHeld = 333;
        this->build( { 1024, 35, {} } );

        const auto save = [&]( Fill fill )
        {
            this->writeCache( this->heldRows( kHeld, fill ) );
            std::vector<std::byte> state( this->op_->kvCacheStateBytes( kHeld ) );
            this->op_->copyKvCacheOut( kHeld, state );
            this->context_->synchronize();

            return state;
        };

        const std::vector<std::byte> state = save( Fill::Zero );
        EXPECT_TRUE( save( Fill::NaN ) == state );

        this->writeCache( this->heldRows( 0, Fill::NaN ) );
        this->op_->copyKvCacheIn( kHeld, state );
        this->expectCache( this->readCache(), this->written_, kHeld, Fill::NaN );
    }
}
