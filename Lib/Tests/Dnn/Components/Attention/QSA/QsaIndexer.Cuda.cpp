/**
 * @file QsaIndexer.Cuda.cpp
 * @brief QsaIndexer<DeviceType::Cuda, {FP32, BF16}>: its Qwen 4 reference gate, its choice between equal scores, and its
 * decode under replay.
 *
 * The gate (Specifications/Dnn/Models/Qwen4/Qwen4.md section 9, Phase 2.4) reads the tiny reference produced by
 * Lib/Tools/Converters/Qwen4/hf_qwen4_tiny_reference.py --variant moe: the attention input of layer index 3 and the
 * indexer's selected tokens, at both prefill chunks and every decode step. Its budget of 8 tokens at a compress ratio of
 * 4 keeps 2 blocks, so from position 11 the selection binds. Each test skips when the reference is absent.
 */

#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <vector>

import Mila;
import Compute.CudaExecutionContext;

namespace Mila::Tests::Dnn::Components::Attention
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;

    namespace
    {
        namespace fs = std::filesystem;

        using HostFp32 = Tensor<TensorDataType::FP32, CpuMemoryResource>;
        using HostInt32 = Tensor<TensorDataType::INT32, CpuMemoryResource>;

        // The tiny reference: hidden 256, 4 indexer heads of 64 under the attention's 32 rotated channels at theta 1e7,
        // budget 8, compress ratio 4, 64 positions; its one full-attention layer is index 3.
        constexpr dim_t kModelDim = 256;
        constexpr dim_t kHeads = 4;
        constexpr dim_t kHeadDim = 64;
        constexpr dim_t kBudget = 8;
        constexpr dim_t kRatio = 4;
        constexpr dim_t kMaxSequence = 64;
        constexpr dim_t kRotaryDim = 32;
        constexpr float kTheta = 1.0e7f;
        constexpr dim_t kWidestStep = 13;
        constexpr dim_t kWidth = kBudget + kRatio - 1;

        struct Step
        {
            std::string name;
            dim_t first;
            dim_t length;
        };

        std::vector<Step> captureSteps()
        {
            std::vector<Step> steps{ { "prefill0", 0, 13 }, { "prefill1", 13, 11 } };

            for ( dim_t t = 24; t < 32; ++t )
            {
                steps.push_back( { "decode" + std::to_string( t - 24 ), t, 1 } );
            }

            return steps;
        }

        struct Fp32Precision
        {
            static constexpr TensorDataType value = TensorDataType::FP32;
            static constexpr const char* name = "Fp32";
        };

        struct Bf16Precision
        {
            static constexpr TensorDataType value = TensorDataType::BF16;
            static constexpr const char* name = "Bf16";
        };

        using QsaIndexerPrecisions = ::testing::Types<Fp32Precision, Bf16Precision>;

        class PrecisionNames
        {
        public:
            template<typename TPrecisionTag>
            static std::string GetName( int )
            {
                return TPrecisionTag::name;
            }
        };

        fs::path captureDirectory()
        {
            return fs::path( TEST_DATA_DIR ) / "Models" / "Qwen4" / "qwen4_tiny_moe";
        }

        fs::path capturePath()
        {
            return captureDirectory() / "qwen4_tiny_moe_reference.safetensors";
        }

        QsaIndexerConfig captureConfig()
        {
            return QsaIndexerConfig( kModelDim, kHeads, kHeadDim, kBudget, kRatio, kMaxSequence )
                .withRotation( kRotaryDim, kTheta )
                .withEpsilon( 1e-6f );
        }

        /// The tokens a selection row names, checking it lists them ascending, once each, then only -1.
        std::set<int> selectedTokens( const HostInt32& selected, dim_t row, std::string& fault )
        {
            std::set<int> tokens;
            int previous = -1;
            bool ended = false;

            for ( dim_t i = 0; i < kWidth; ++i )
            {
                const int token = selected.data()[ row * kWidth + i ];

                if ( token < 0 )
                {
                    ended = true;
                    continue;
                }

                if ( ended || token <= previous )
                {
                    fault = std::format( "row {} is not ascending and packed at slot {}", row, i );
                }

                tokens.insert( token );
                previous = token;
            }

            return tokens;
        }
    }

    template<typename TPrecisionTag>
    class QsaIndexerCudaTests : public ::testing::Test
    {
    protected:
        static constexpr TensorDataType P = TPrecisionTag::value;

        using IndexerType = QsaIndexer<DeviceType::Cuda, P>;
        using DeviceTensor = Tensor<P, CudaDeviceMemoryResource>;
        using DeviceInt32 = Tensor<TensorDataType::INT32, CudaDeviceMemoryResource>;

        void SetUp() override
        {
            if ( getDeviceCount( DeviceType::Cuda ) == 0 )
            {
                GTEST_SKIP() << "No CUDA device available";
            }

            if ( !fs::exists( capturePath() ) || !fs::exists( captureDirectory() / "weights_fp32.safetensors" ) )
            {
                GTEST_SKIP() << "Qwen 4 tiny reference not present at: " << capturePath().string();
            }

            context_ = createExecutionContext( Device::Cuda( 0 ) );
            capture_ = std::make_unique<Serialization::WeightsReader>( capturePath() );
            weights_ = std::make_unique<Serialization::WeightsReader>( captureDirectory() / "weights_fp32.safetensors" );
        }

        HostFp32 readFp32( Serialization::WeightsReader& reader, const std::string& name )
        {
            const auto blob = reader.readTensorBlob<CpuMemoryResource>( name );
            HostFp32 tensor( Device::Cpu(), blob.getMetadata().shape );
            std::memcpy( tensor.data(), blob.data(), blob.sizeBytes() );

            return tensor;
        }

        HostInt32 capturedSelection( const Step& step )
        {
            const auto blob = capture_->readTensorBlob<CpuMemoryResource>( step.name + ".layer3.indexer.selected" );
            HostInt32 tensor( Device::Cpu(), blob.getMetadata().shape );
            std::memcpy( tensor.data(), blob.data(), blob.sizeBytes() );

            return tensor;
        }

        void loadInto( Component<DeviceType::Cuda, P>& child, const HostFp32& values )
        {
            auto* parameter = static_cast<DeviceTensor*>( child.getParameters().at( 0 ) );

            ASSERT_EQ( parameter->size(), values.size() ) << child.getName();

            HostFp32 shaped( Device::Cpu(), parameter->shape() );
            std::memcpy( shaped.data(), values.data(), static_cast<size_t>( values.size() ) * sizeof( float ) );

            copy( shaped, *parameter, context_.get() );
            context_->synchronize();
        }

        /// Built for the widest capture step, its weights loaded from the reference; with @p zero_projection every
        /// query and key is zero, so every block scores the same.
        std::unique_ptr<IndexerType> loaded( bool zero_projection = false, dim_t decode_tokens = 1, dim_t context_length = kMaxSequence )
        {
            auto indexer = std::make_unique<IndexerType>( "indexer", captureConfig(), Device::Cuda( 0 ) );
            indexer->build( BuildContext( shape_t{ 1, context_length, kModelDim }, RuntimeMode::Inference, false )
                .withPrefillSize( kWidestStep ).withDecodeTokens( decode_tokens ) );

            const std::string source = "model.layers.3.self_attn.indexer.";
            auto projection = readFp32( *weights_, source + "index_qk_proj.weight" );

            if ( zero_projection )
            {
                std::fill( projection.data(), projection.data() + projection.size(), 0.0f );
            }

            loadInto( *indexer->findComponent( "indexer.fc_qk_proj" ), projection );
            loadInto( *indexer->findComponent( "indexer.q_norm" ), readFp32( *weights_, source + "q_layernorm.weight" ) );
            loadInto( *indexer->findComponent( "indexer.k_norm" ), readFp32( *weights_, source + "k_layernorm.weight" ) );

            return indexer;
        }

        DeviceTensor toDevice( const HostFp32& host )
        {
            DeviceTensor device( Device::Cuda( 0 ), host.shape() );
            copy( host, device, context_.get() );
            context_->synchronize();

            return device;
        }

        /// The step's attention input at layer index 3, as [1, T, H].
        DeviceTensor inputOf( const Step& step )
        {
            auto input = readFp32( *capture_, step.name + ".layer3.attn_residual.mixed" );

            return toDevice( input.view( shape_t{ 1, step.length, kModelDim } ) );
        }

        // The indexer computes on its own stream, so the device is drained before the copy reads its output.
        HostInt32 toHostIds( const DeviceInt32& device )
        {
            cudaDeviceSynchronize();

            HostInt32 host( Device::Cpu(), device.shape() );
            copy( device, host, context_.get() );
            context_->synchronize();

            return host;
        }

        HostInt32 runStep( IndexerType& indexer, const Step& step )
        {
            auto input = inputOf( step );

            if ( step.length > 1 )
            {
                return toHostIds( indexer.prefill( input, step.first ) );
            }

            indexer.getExecutionContext()->setDecodePosition( step.first );

            return toHostIds( indexer.decode( input, step.first ) );
        }

        std::unique_ptr<IExecutionContext> context_;
        std::unique_ptr<Serialization::WeightsReader> capture_;
        std::unique_ptr<Serialization::WeightsReader> weights_;
    };

    TYPED_TEST_SUITE( QsaIndexerCudaTests, QsaIndexerPrecisions, PrecisionNames );

    // ====================================================================
    // A. Construction
    // ====================================================================

    TYPED_TEST( QsaIndexerCudaTests, Construct_HasTheConvertersChildren )
    {
        typename TestFixture::IndexerType indexer( "indexer", captureConfig(), Device::Cuda( 0 ) );

        EXPECT_EQ( indexer.getType(), ComponentType::QsaIndexer );

        for ( const char* child : { "indexer.fc_qk_proj", "indexer.q_norm", "indexer.k_norm" } )
        {
            EXPECT_NE( indexer.findComponent( child ), nullptr ) << child;
        }
    }

    TYPED_TEST( QsaIndexerCudaTests, Config_RefusesABudgetThatIsNotWholeBlocks )
    {
        EXPECT_THROW( QsaIndexerConfig( kModelDim, kHeads, kHeadDim, 10, kRatio, kMaxSequence )
            .withRotation( kRotaryDim, kTheta ).validate(), std::invalid_argument );
    }

    // The compressed keys are the context's, whatever length the model was trained to: a quarter of its positions.
    TYPED_TEST( QsaIndexerCudaTests, Build_SizesTheCompressedKeysByTheContext )
    {
        const std::size_t granularity = allocationGranularity( Device::Cuda( 0 ) );
        constexpr dim_t trained = dim_t{ 1 } << 20;
        const auto config = QsaIndexerConfig( kModelDim, kHeads, kHeadDim, kBudget, kRatio, trained ).withRotation( kRotaryDim, kTheta );

        const auto footprint = [&]( dim_t context_length )
        {
            const auto context = BuildContext( shape_t{ 1, context_length, kModelDim }, RuntimeMode::Inference, false )
                .withPrefillSize( kWidestStep ).withAllocationGranularity( granularity );
            typename TestFixture::IndexerType indexer( "indexer", config, Device::Cuda( 0 ) );
            const std::size_t predicted = indexer.getRequiredMemory( context ).device_state_bytes;

            indexer.build( context );
            EXPECT_EQ( indexer.getMemoryStats().device_state_bytes, predicted ) << context_length;

            return predicted;
        };

        const std::size_t longer = footprint( trained / 2 );
        const std::size_t shorter = footprint( trained / 4 );
        const std::size_t keys = static_cast<std::size_t>( trained / 4 / kRatio * kHeadDim ) * TensorDataTypeTraits<TestFixture::P>::size_in_bytes;

        EXPECT_GE( longer - shorter, keys );
        EXPECT_EQ( footprint( 2 * trained ), footprint( trained ) ) << "never past the trained length";
    }

    // ====================================================================
    // B. The Qwen 4 reference gate
    // ====================================================================

    // Every query of both prefill chunks and every decode step selects exactly the reference's tokens: its tail and the
    // blocks whose compressed keys score highest, the compressed keys carried across the chunk boundary and every step.
    TYPED_TEST( QsaIndexerCudaTests, EveryQuerySelectsTheCapturesTokens )
    {
        auto indexer = this->loaded();
        int binding = 0;
        int differing = 0;

        for ( const auto& step : captureSteps() )
        {
            const auto actual = this->runStep( *indexer, step );
            const auto expected = this->capturedSelection( step );
            const dim_t keys = expected.shape().back();

            for ( dim_t t = 0; t < step.length; ++t )
            {
                std::string fault;
                const auto mine = selectedTokens( actual, t, fault );

                EXPECT_TRUE( fault.empty() ) << step.name << ": " << fault;

                std::set<int> reference;

                for ( dim_t k = 0; k < keys; ++k )
                {
                    if ( expected.data()[ t * keys + k ] != 0 )
                    {
                        reference.insert( static_cast<int>( k ) );
                    }
                }

                binding += ( step.first + t + 1 ) / kRatio > kBudget / kRatio ? 1 : 0;

                if ( mine != reference )
                {
                    ++differing;
                    ADD_FAILURE() << step.name << " query " << t << " (position " << step.first + t << "): "
                        << mine.size() << " tokens selected, the reference " << reference.size();
                }
            }
        }

        std::cout << "[ QsaIndexer CUDA " << TypeParam::name << " gate ] " << binding << " queries past the budget, "
            << differing << " differ from the reference" << std::endl;
    }

    // Eight tokens that may be rejected, over blocks that complete inside the call: they select what a decode of them
    // selects and leave the open block as it was, and after the first of them are taken in the state is, byte for byte,
    // the one a decode of those alone leaves.
    TYPED_TEST( QsaIndexerCudaTests, DecodeTokens_TakesInOnlyTheTokensThatStay )
    {
        constexpr std::size_t kTokens = 8;
        const auto steps = captureSteps();
        const dim_t position = steps[ 2 ].first;

        HostFp32 input( Device::Cpu(), shape_t{ 1, static_cast<dim_t>( kTokens ), kModelDim } );

        for ( std::size_t t = 0; t < kTokens; ++t )
        {
            const auto row = this->readFp32( *this->capture_, steps[ 2 + t ].name + ".layer3.attn_residual.mixed" );
            std::copy( row.data(), row.data() + kModelDim, input.data() + t * kModelDim );
        }

        const auto stateOf = [&]( auto& indexer, dim_t length )
        {
            std::vector<std::byte> state( indexer.stateBytes( length ) );
            indexer.copyStateOut( length, state );
            indexer.getExecutionContext()->synchronize();

            return state;
        };

        const auto device_input = this->toDevice( input );

        for ( dim_t accepted = 0; accepted <= static_cast<dim_t>( kTokens ); ++accepted )
        {
            auto undecided = this->loaded( false, static_cast<dim_t>( kTokens ) );
            auto expected = this->loaded();

            for ( std::size_t i = 0; i < 2; ++i )
            {
                ( void )this->runStep( *undecided, steps[ i ] );
                ( void )this->runStep( *expected, steps[ i ] );
            }

            const auto before = stateOf( *undecided, position );

            for ( auto* indexer : { undecided.get(), expected.get() } )
                indexer->getExecutionContext()->setDecodePosition( position );

            const auto selected = this->toHostIds( undecided->decodeTokens( device_input, position ) );
            EXPECT_EQ( stateOf( *undecided, position ), before );

            if ( accepted > 0 )
            {
                undecided->advanceState( accepted, position );

                const auto decoded = this->toHostIds( expected->decode( device_input.view( shape_t{ 1, accepted, kModelDim } ), position ) );
                EXPECT_EQ( std::memcmp( selected.data(), decoded.data(), static_cast<std::size_t>( decoded.size() ) * sizeof( std::int32_t ) ), 0 ) << accepted;
            }

            EXPECT_EQ( stateOf( *undecided, position + accepted ), stateOf( *expected, position + accepted ) )
                << accepted << " of " << kTokens << " tokens stay";
        }

        EXPECT_THROW( this->loaded()->advanceState( 1, position ), std::invalid_argument );
    }

    // An open block put back after later writes goes on as the sequence did, kept in host memory or on the device.
    TYPED_TEST( QsaIndexerCudaTests, OpenBlock_PutBackGoesOnAsTheSequenceDid )
    {
        const auto steps = captureSteps();
        const auto indexer = this->loaded();

        for ( std::size_t i = 0; i < 4; ++i )
            ( void )this->runStep( *indexer, steps[ i ] );

        auto snapshot = indexer->makeOpenBlockSnapshot();
        auto device_copy = indexer->makeOpenBlockCopy();
        indexer->snapshotOpenBlock( snapshot );
        indexer->snapshotOpenBlock( device_copy );

        const auto stateOf = [&]( dim_t length )
        {
            std::vector<std::byte> state( indexer->stateBytes( length ) );
            indexer->copyStateOut( length, state );
            indexer->getExecutionContext()->synchronize();

            return state;
        };

        const auto finish = [&]
        {
            for ( std::size_t i = 4; i < steps.size(); ++i )
                ( void )this->runStep( *indexer, steps[ i ] );

            return stateOf( steps.back().first + steps.back().length );
        };

        const auto before = stateOf( steps[ 4 ].first );
        const auto expected = finish();

        indexer->restoreOpenBlock( snapshot );
        EXPECT_EQ( stateOf( steps[ 4 ].first ), before );
        EXPECT_EQ( finish(), expected );

        indexer->restoreOpenBlock( device_copy );
        EXPECT_EQ( stateOf( steps[ 4 ].first ), before );
        EXPECT_EQ( finish(), expected );
    }

    // The capture's decode steps, several in one call: every query still selects the reference's tokens, a block that
    // completes inside the call included, whatever the runs the eight steps are cut into.
    TYPED_TEST( QsaIndexerCudaTests, ADecodeOfSeveralTokens_SelectsTheCapturesTokens )
    {
        const auto steps = captureSteps();

        for ( const std::vector<std::size_t>& runs : { std::vector<std::size_t>{ 8 }, { 3, 5 }, { 1, 2, 4, 1 }, { 6, 2 } } )
        {
            auto indexer = this->loaded();

            for ( std::size_t i = 0; i < 2; ++i )
                ( void )this->runStep( *indexer, steps[ i ] );

            std::size_t next = 2;

            for ( const std::size_t tokens : runs )
            {
                HostFp32 input( Device::Cpu(), shape_t{ 1, static_cast<dim_t>( tokens ), kModelDim } );

                for ( std::size_t t = 0; t < tokens; ++t )
                {
                    const auto row = this->readFp32( *this->capture_, steps[ next + t ].name + ".layer3.attn_residual.mixed" );
                    std::copy( row.data(), row.data() + kModelDim, input.data() + t * kModelDim );
                }

                const dim_t position = steps[ next ].first;
                const auto device_input = this->toDevice( input );
                indexer->getExecutionContext()->setDecodePosition( position );
                const auto actual = this->toHostIds( indexer->decode( device_input, position ) );

                for ( std::size_t t = 0; t < tokens; ++t )
                {
                    const auto expected = this->capturedSelection( steps[ next + t ] );
                    std::set<int> reference;

                    for ( dim_t k = 0; k < expected.shape().back(); ++k )
                    {
                        if ( expected.data()[ k ] != 0 )
                            reference.insert( static_cast<int>( k ) );
                    }

                    std::string fault;
                    const auto mine = selectedTokens( actual, static_cast<dim_t>( t ), fault );

                    EXPECT_TRUE( fault.empty() ) << fault;
                    EXPECT_EQ( mine, reference ) << "position " << position + static_cast<dim_t>( t ) << ", " << tokens << " tokens in the call";
                }

                next += tokens;
            }
        }
    }

    // ====================================================================
    // C. Equal scores
    // ====================================================================

    // With the projection zero every block scores 0, so the cut falls among equal scores everywhere: the lowest blocks
    // are kept, then the tail.
    TYPED_TEST( QsaIndexerCudaTests, EqualScores_KeepTheLowestBlocksAndTheTail )
    {
        auto indexer = this->loaded( true );

        for ( const auto& step : captureSteps() )
        {
            const auto actual = this->runStep( *indexer, step );

            for ( dim_t t = 0; t < step.length; ++t )
            {
                const int at = static_cast<int>( step.first + t );
                const int visible = ( at + 1 ) / static_cast<int>( kRatio );
                std::set<int> expected;

                for ( int token = 0; token <= at; ++token )
                {
                    if ( visible <= kBudget / kRatio || token < kBudget || token >= visible * kRatio )
                    {
                        expected.insert( token );
                    }
                }

                std::string fault;
                EXPECT_EQ( selectedTokens( actual, t, fault ), expected ) << step.name << " query " << t;
                EXPECT_TRUE( fault.empty() ) << fault;
            }
        }
    }

    // At the 35B-A3B's own indexer (4 heads of 128, a budget of 2,048 in blocks of 4) a prefill scores its queries against
    // over a thousand blocks a tile at a time, and a decode step scores one query against them all: both choose the same
    // keys. Random keys score close together, so rounding moves a few at the budget's edge.
    TYPED_TEST( QsaIndexerCudaTests, PublishedGeometry_ALongPrefillSelectsAsDecodeDoes )
    {
        using IndexerType = typename TestFixture::IndexerType;

        constexpr dim_t kBefore = 4099;
        constexpr dim_t kCompared = 37;
        constexpr dim_t kChunk = 2048;

        const auto config = QsaIndexerConfig( kModelDim, 4, 128, 2048, kRatio, 8192 ).withRotation( 32, kTheta ).withEpsilon( 1e-6f );
        const dim_t width = config.getSelectionWidth();

        std::mt19937 generator( 7 );
        std::normal_distribution<float> normal( 0.0f, 1.0f );

        const auto random = [&]( const shape_t& shape, float scale )
        {
            HostFp32 values( Device::Cpu(), shape );

            for ( dim_t i = 0; i < values.size(); ++i )
                values.data()[ i ] = scale * normal( generator );

            return values;
        };

        const HostFp32 projection = random( shape_t{ 5 * 128, kModelDim }, 0.06f );
        HostFp32 norm_weight( Device::Cpu(), shape_t{ 128 } );
        std::fill_n( norm_weight.data(), norm_weight.size(), 0.0f );

        const HostFp32 input = random( shape_t{ 1, kBefore + kCompared, kModelDim }, 1.0f );

        const auto build = [&]()
        {
            auto indexer = std::make_unique<IndexerType>( "indexer", config, Device::Cuda( 0 ) );
            indexer->build( BuildContext( shape_t{ 1, config.getMaxSequenceLength(), kModelDim }, RuntimeMode::Inference, false ).withPrefillSize( kChunk ) );
            this->loadInto( *indexer->findComponent( "indexer.fc_qk_proj" ), projection );
            this->loadInto( *indexer->findComponent( "indexer.q_norm" ), norm_weight );
            this->loadInto( *indexer->findComponent( "indexer.k_norm" ), norm_weight );

            return indexer;
        };

        const auto rows = [&]( dim_t first, dim_t length )
        {
            return this->toDevice( input.view( shape_t{ 1, length, kModelDim }, first * kModelDim ) );
        };

        const auto prefillTo = [&]( IndexerType& indexer, dim_t first, dim_t end )
        {
            for ( dim_t at = first; at < end; at += kChunk )
                ( void )indexer.prefill( rows( at, std::min( kChunk, end - at ) ), at );
        };

        auto prefilled = build();
        auto decoded = build();

        prefillTo( *prefilled, 0, kBefore );
        prefillTo( *decoded, 0, kBefore );

        const auto together = this->toHostIds( prefilled->prefill( rows( kBefore, kCompared ), kBefore ) );
        dim_t fewest_shared = width;

        for ( dim_t t = 0; t < kCompared; ++t )
        {
            const dim_t position = kBefore + t;
            decoded->getExecutionContext()->setDecodePosition( position );

            const auto alone = this->toHostIds( decoded->decode( rows( position, 1 ), position ) );
            const auto named = [&]( const HostInt32& ids, dim_t row )
            {
                std::set<int> tokens( ids.data() + row * width, ids.data() + ( row + 1 ) * width );
                tokens.erase( -1 );

                return tokens;
            };

            const auto mine = named( together, t );
            const auto reference = named( alone, 0 );

            ASSERT_EQ( mine.size(), reference.size() ) << "position " << position;
            ASSERT_GE( static_cast<dim_t>( mine.size() ), config.getBudget() );

            // A block still open is the tail, which every query keeps.
            if ( ( position + 1 ) % kRatio != 0 )
            {
                EXPECT_EQ( *mine.rbegin(), position );
            }

            const auto shared = std::ranges::count_if( mine, [&]( int token ) { return reference.contains( token ); } );
            fewest_shared = std::min<dim_t>( fewest_shared, shared + width - static_cast<dim_t>( mine.size() ) );
        }

        std::cout << std::format( "[ QSA prefill against decode ] at least {} of {} keys shared\n", fewest_shared, width );
        EXPECT_GE( fewest_shared, width * 98 / 100 );
    }

    // ====================================================================
    // D. Decode under replay (DecodeGraph.md)
    // ====================================================================

    // One decode step is recorded and replayed for every later capture token, the position set on the device before
    // each launch. The block that completes every fourth token, the blocks scored and the tail all follow the device's
    // position, so the replay equals a twin that calls decode every time.
    TYPED_TEST( QsaIndexerCudaTests, ReplayedDecodeEqualsCalledDecode )
    {
        auto called = this->loaded();
        auto replayed = this->loaded();
        const auto steps = captureSteps();

        // Both prefill chunks and the first decode step are called on both; the first decode settles the views.
        for ( size_t i = 0; i < 3; ++i )
        {
            (void)this->runStep( *called, steps[ i ] );
            (void)this->runStep( *replayed, steps[ i ] );
        }

        auto* cuda_context = dynamic_cast<CudaExecutionContext*>( replayed->getExecutionContext() );
        ASSERT_NE( cuda_context, nullptr );
        cudaStream_t stream = cuda_context->getStream();

        typename TestFixture::DeviceTensor input( Device::Cuda( 0 ), shape_t{ 1, 1, kModelDim } );

        auto writeInput = [&]( const Step& step ) {
            copy( this->readFp32( *this->capture_, step.name + ".layer3.attn_residual.mixed" ).view( shape_t{ 1, 1, kModelDim } ),
                input, replayed->getExecutionContext() );
            replayed->getExecutionContext()->setDecodePosition( step.first );
            replayed->getExecutionContext()->synchronize();
        };

        writeInput( steps[ 3 ] );

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graph_exec = nullptr;

        ASSERT_EQ( cudaStreamBeginCapture( stream, cudaStreamCaptureModeThreadLocal ), cudaSuccess );
        const auto* replayed_output = &replayed->decode( input, steps[ 3 ].first );
        ASSERT_EQ( cudaStreamEndCapture( stream, &graph ), cudaSuccess );
        ASSERT_EQ( cudaGraphInstantiate( &graph_exec, graph, 0 ), cudaSuccess );

        for ( size_t i = 3; i < steps.size(); ++i )
        {
            if ( i > 3 )
            {
                writeInput( steps[ i ] );
            }

            ASSERT_EQ( cudaGraphLaunch( graph_exec, stream ), cudaSuccess );

            const auto expected = this->runStep( *called, steps[ i ] );
            const auto actual = this->toHostIds( *replayed_output );

            EXPECT_EQ( std::memcmp( actual.data(), expected.data(), static_cast<size_t>( expected.size() ) * sizeof( int32_t ) ), 0 )
                << steps[ i ].name;
        }

        cudaGraphExecDestroy( graph_exec );
        cudaGraphDestroy( graph );
    }
}
