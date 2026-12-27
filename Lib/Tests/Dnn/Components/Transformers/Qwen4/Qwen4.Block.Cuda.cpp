/**
 * @file Qwen4.Block.Cuda.cpp
 * @brief Qwen4DeltaNetBlock and Qwen4AttentionBlock on CUDA, FP32 and BF16: the Qwen 4 reference gate, the carried
 * state, decode under replay and the memory prediction.
 *
 * The gate (Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md phase C, step 5) reads the tiny reference produced by
 * Lib/Tools/Converters/Qwen4/hf_qwen4_tiny_reference.py --variant moe: each layer's stream in and out at both prefill
 * chunks and every decode step, with the weights the converter wrote from the same checkpoint. The capture ran Qwen's
 * sparse attention, and so does the attention block: every row of every layer is gated, layer 3's included, the rows
 * whose query kept only part of what it sees among them. Each test skips when its input is absent.
 */

#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <vector>

import Mila;
import Compute.CudaExecutionContext;

namespace Mila::Tests::Dnn::Components::Transformers::Qwen4
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;

    namespace
    {
        namespace fs = std::filesystem;

        using HostFp32 = Tensor<TensorDataType::FP32, CpuMemoryResource>;

        // The tiny reference: H 256, 4 streams, layers 0 to 2 DeltaNet and 3 attention, 32 tokens.
        constexpr dim_t kModelDim = 256;
        constexpr dim_t kStreams = 4;
        constexpr dim_t kStreamWidth = kModelDim * kStreams;
        constexpr dim_t kLayers = 4;
        constexpr dim_t kAttentionLayer = 3;
        constexpr dim_t kContext = 32;
        constexpr dim_t kWidestStep = 13;

        struct Step
        {
            std::string name;
            dim_t first;
            dim_t length;
        };

        std::vector<Step> captureSteps()
        {
            std::vector<Step> steps{ { "prefill0", 0, 13 }, { "prefill1", 13, 11 } };

            for ( dim_t t = 24; t < kContext; ++t )
            {
                steps.push_back( { "decode" + std::to_string( t - 24 ), t, 1 } );
            }

            return steps;
        }

        struct Tolerance
        {
            float absolute;
            float relative;
        };

        // FP32 against FP32: summation order, exp() and the chunked delta rule's order differ. BF16 rounds the stream,
        // the weights and every intermediate to 8 bits of mantissa. Each BF16 pair puts the correct block near half its
        // tolerance; the smallest wiring fault found fails at 1.4x (attention) and 2x (DeltaNet), measured 2026-12-20.
        // The DeltaNet's error is about twice the attention's at BF16, so one pair cannot do both.
        struct Fp32Precision
        {
            static constexpr TensorDataType value = TensorDataType::FP32;
            static constexpr Tolerance deltanet{ 1e-5f, 1e-5f };
            static constexpr Tolerance attention{ 1e-5f, 1e-5f };
            static constexpr const char* name = "Fp32";
        };

        struct Bf16Precision
        {
            static constexpr TensorDataType value = TensorDataType::BF16;
            static constexpr Tolerance deltanet{ 2e-2f, 2e-2f };
            static constexpr Tolerance attention{ 8e-3f, 8e-3f };
            static constexpr const char* name = "Bf16";
        };

        using BlockPrecisions = ::testing::Types<Fp32Precision, Bf16Precision>;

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

        fs::path weightsPath( TensorDataType precision )
        {
            return captureDirectory() / ( precision == TensorDataType::BF16 ? "qwen4_tiny_moe_bf16.bin" : "qwen4_tiny_moe_fp32.bin" );
        }

        /// The tiny reference's geometry, as the converter's metadata gives it; the blocks read no per-layer embedding.
        Qwen4Config tinyConfig()
        {
            return Qwen4Config( kModelDim, kLayers )
                .withVocabularyLength( 256 )
                .withMaxSequenceLength( 64 )
                .withRMSNormEpsilon( 1e-6f )
                .withEosTokenId( 5 )
                .withAttention( 4, 2, 128 )
                .withRoPE( 1e7f, 0.25f )
                .withFullAttentionLayers( { kAttentionLayer } )
                .withIndexer( 4, 64, 8, 4 )
                .withDeltaNet( 2, 4, 128, 4 )
                .withStreams( kStreams, 32 )
                .withMixtureOfExperts( 8, 2, 64, 64 );
        }

        BuildContext blockContext( dim_t chunk )
        {
            return BuildContext( shape_t{ 1, kContext, kStreamWidth }, RuntimeMode::Inference, false ).withPrefillSize( chunk );
        }
    }

    template<typename TPrecisionTag>
    class Qwen4BlockCudaTests : public ::testing::Test
    {
    protected:
        static constexpr TensorDataType P = TPrecisionTag::value;

        using DeltaNetBlockType = Qwen4DeltaNetBlock<DeviceType::Cuda, P>;
        using AttentionBlockType = Qwen4AttentionBlock<DeviceType::Cuda, P>;
        using BlockType = ITransformerBlock<DeviceType::Cuda, P>;
        using DeviceTensor = Tensor<P, CudaDeviceMemoryResource>;
        using WorkspaceType = GqaWorkspace<DeviceType::Cuda, P>;

        void SetUp() override
        {
            if ( getDeviceCount( DeviceType::Cuda ) == 0 )
            {
                GTEST_SKIP() << "No CUDA device available";
            }

            if ( !fs::exists( capturePath() ) || !fs::exists( weightsPath( P ) ) )
            {
                GTEST_SKIP() << "Qwen 4 tiny reference not present at: " << capturePath().string();
            }

            context_ = createExecutionContext( Device::Cuda( 0 ) );
            capture_ = std::make_unique<Serialization::WeightsReader>( capturePath() );
        }

        HostFp32 captured( const std::string& name )
        {
            const auto blob = capture_->readTensorBlob<CpuMemoryResource>( name );
            HostFp32 tensor( Device::Cpu(), blob.getMetadata().shape );
            std::memcpy( tensor.data(), blob.data(), blob.sizeBytes() );

            return tensor;
        }

        /// Every tensor the converter wrote under the block's name except the per-layer embedding's, which the network
        /// runs before the block.
        template<typename TBlock>
        void loadWeights( TBlock& block )
        {
            Serialization::WeightsReader reader( weightsPath( P ) );
            const std::string prefix = block.getName() + ".";

            auto consume = [&]( const std::string& full_name, const Serialization::ITensorBlob& blob )
            {
                if ( !full_name.starts_with( prefix ) || full_name.starts_with( prefix + "ple." ) )
                    return;

                const auto dot = full_name.rfind( '.' );
                block.findComponent( full_name.substr( 0, dot ) )->loadParameter( full_name.substr( dot + 1 ), blob );
                block.getExecutionContext()->synchronize();
            };

            reader.streamTensorBlobs<typename DeviceTypeTraits<DeviceType::Cuda>::host_staging_memory_resource>( consume, 0 );
        }

        std::unique_ptr<DeltaNetBlockType> deltaNetBlock( dim_t layer, dim_t chunk = kWidestStep )
        {
            auto block = std::make_unique<DeltaNetBlockType>( std::format( "tf_layer_{}", layer ), tinyConfig(), layer, Device::Cuda( 0 ) );
            block->build( blockContext( chunk ) );
            loadWeights( *block );

            return block;
        }

        /// The attention block with its own attention workspace, which the network would otherwise share across layers.
        std::unique_ptr<AttentionBlockType> attentionBlock( dim_t chunk = kWidestStep )
        {
            auto block = std::make_unique<AttentionBlockType>( std::format( "tf_layer_{}", kAttentionLayer ), tinyConfig(), kAttentionLayer, Device::Cuda( 0 ) );
            block->build( blockContext( chunk ) );
            loadWeights( *block );

            const auto config = tinyConfig();
            workspaces_.push_back( std::make_unique<WorkspaceType>( makeGqaWorkspace<DeviceType::Cuda, P>( Device::Cuda( 0 ), 1,
                config.getNumHeads(), config.getHeadDim(), kContext, chunk, chunk, kContext, block->getName() + ".gqa_ws." ) ) );
            block->setState( workspaces_.back()->state() );

            return block;
        }

        /// The stream entering layer @p layer at @p step: the per-layer embedding, outside the block, already added.
        HostFp32 blockInput( dim_t layer, const Step& step )
        {
            auto input = captured( std::format( "{}.layer{}.input", step.name, layer ) );
            const std::string ple = std::format( "{}.layer{}.ple.output", step.name, layer );

            if ( capture_->hasTensor( ple ) )
            {
                const auto added = captured( ple );

                for ( dim_t i = 0; i < input.size(); ++i )
                    input.data()[ i ] += added.data()[ i ];
            }

            return input;
        }

        DeviceTensor toDevice( const HostFp32& host, dim_t rows )
        {
            DeviceTensor device( Device::Cuda( 0 ), shape_t{ 1, rows, kStreamWidth } );
            copy( host.view( shape_t{ 1, rows, kStreamWidth } ), device, context_.get() );
            context_->synchronize();

            return device;
        }

        // The block computes on its own stream, so the device is drained before the copy reads its output.
        HostFp32 toFloat( const DeviceTensor& device )
        {
            cudaDeviceSynchronize();

            auto host = toHost<TensorDataType::FP32>( device, context_.get() );
            context_->synchronize();

            return host;
        }

        HostFp32 runStep( BlockType& block, IExecutionContext* block_context, const DeviceTensor& input, const Step& step )
        {
            if ( step.length > 1 )
                return toFloat( block.prefill( input, step.first ) );

            block_context->setDecodePosition( step.first );

            return toFloat( block.decode( input, step.first ) );
        }

        /// Every capture step through @p block, each output collected.
        template<typename TBlock>
        std::vector<HostFp32> runCaptureSteps( TBlock& block, dim_t layer )
        {
            std::vector<HostFp32> outputs;

            for ( const auto& step : captureSteps() )
            {
                const auto input = toDevice( blockInput( layer, step ), step.length );
                outputs.push_back( runStep( block, block.getExecutionContext(), input, step ) );
            }

            return outputs;
        }

        /// The error of row @p row of @p actual against row @p expected_row of @p expected, as a multiple of the tolerance.
        static double rowToleranceMultiple(
            const HostFp32& actual, dim_t row, const HostFp32& expected, dim_t expected_row, Tolerance tolerance )
        {
            double worst = 0.0;

            for ( dim_t i = 0; i < kStreamWidth; ++i )
            {
                const float e = expected.data()[ expected_row * kStreamWidth + i ];
                const double allowed = tolerance.absolute + tolerance.relative * std::fabs( e );
                worst = std::max( worst, std::fabs( actual.data()[ row * kStreamWidth + i ] - e ) / allowed );
            }

            return worst;
        }

        static double toleranceMultiple( const HostFp32& actual, const HostFp32& expected, Tolerance tolerance )
        {
            double worst = 0.0;

            for ( dim_t row = 0; row < expected.size() / kStreamWidth; ++row )
                worst = std::max( worst, rowToleranceMultiple( actual, row, expected, row, tolerance ) );

            return worst;
        }

        /// Whether query row @p row of @p step selected every key it sees, where dense attention equals Qwen's.
        bool selectsEveryKey( const Step& step, dim_t row )
        {
            const auto blob = capture_->readTensorBlob<CpuMemoryResource>(
                std::format( "{}.layer{}.indexer.selected", step.name, kAttentionLayer ) );
            const auto* selected = static_cast<const std::int32_t*>( static_cast<const void*>( blob.data() ) );
            const dim_t keys = static_cast<dim_t>( blob.getMetadata().shape[ 1 ] );
            const dim_t seen = step.first + row + 1;

            return std::all_of( selected + row * keys, selected + row * keys + seen, []( std::int32_t s ) { return s != 0; } );
        }

        std::unique_ptr<IExecutionContext> context_;
        std::unique_ptr<Serialization::WeightsReader> capture_;
        std::vector<std::unique_ptr<WorkspaceType>> workspaces_;
    };

    TYPED_TEST_SUITE( Qwen4BlockCudaTests, BlockPrecisions, PrecisionNames );

    // ====================================================================
    // A. Construction
    // ====================================================================

    TYPED_TEST( Qwen4BlockCudaTests, Construct_HaveTheConvertersChildren )
    {
        typename TestFixture::DeltaNetBlockType deltanet( "tf_layer_0", tinyConfig(), 0, Device::Cuda( 0 ) );
        typename TestFixture::AttentionBlockType attention( "tf_layer_3", tinyConfig(), kAttentionLayer, Device::Cuda( 0 ) );

        for ( const char* child : { "fc_in_proj_qk", "fc_in_proj_v", "fc_in_proj_z", "fc_in_proj_a", "fc_in_proj_b", "conv_qk",
                                    "conv_v", "delta_rule", "norm_gate", "fc_out_proj", "attn_residual", "mlp_residual", "ffn",
                                    "ffn.router.proj", "ffn.shared_gate" } )
        {
            EXPECT_NE( deltanet.findComponent( std::string( "tf_layer_0." ) + child ), nullptr ) << child;
        }

        for ( const char* child : { "fc_qkv_proj", "q_norm", "k_norm", "fc_o_proj", "attn_residual", "mlp_residual", "ffn",
                                    "ffn.experts", "indexer", "indexer.fc_qk_proj", "indexer.q_norm", "indexer.k_norm" } )
        {
            EXPECT_NE( attention.findComponent( std::string( "tf_layer_3." ) + child ), nullptr ) << child;
        }

        EXPECT_EQ( deltanet.getType(), ComponentType::Transformer );
        EXPECT_FALSE( deltanet.supportsKvCache() );
    }

    TYPED_TEST( Qwen4BlockCudaTests, Build_RefusesAStateOfOneStream )
    {
        typename TestFixture::DeltaNetBlockType deltanet( "tf_layer_0", tinyConfig(), 0, Device::Cuda( 0 ) );
        typename TestFixture::AttentionBlockType attention( "tf_layer_3", tinyConfig(), kAttentionLayer, Device::Cuda( 0 ) );

        const auto one_stream = BuildContext( shape_t{ 1, kContext, kModelDim }, RuntimeMode::Inference, false ).withPrefillSize( 8 );

        EXPECT_THROW( deltanet.build( one_stream ), std::invalid_argument );
        EXPECT_THROW( attention.build( one_stream ), std::invalid_argument );
    }

    // ====================================================================
    // B. The Qwen 4 reference gate
    // ====================================================================

    // Every row of layers 0 to 2 at both prefill chunks and every decode step: the recurrent state and the convolution
    // windows carry across all of them.
    TYPED_TEST( Qwen4BlockCudaTests, DeltaNetLayers_EveryStepMatchesTheCapture )
    {
        double worst = 0.0;
        std::string worst_at;

        for ( dim_t layer = 0; layer < kAttentionLayer; ++layer )
        {
            auto block = this->deltaNetBlock( layer );
            const auto outputs = this->runCaptureSteps( *block, layer );
            const auto steps = captureSteps();

            for ( std::size_t i = 0; i < steps.size(); ++i )
            {
                const double error = this->toleranceMultiple(
                    outputs[ i ], this->captured( std::format( "{}.layer{}.output", steps[ i ].name, layer ) ), TypeParam::deltanet );

                if ( error > worst )
                {
                    worst = error;
                    worst_at = std::format( "{}.layer{}", steps[ i ].name, layer );
                }
            }
        }

        std::cout << std::format( "[ {} DeltaNet ] worst error {:.3f} x tolerance at {}\n", TypeParam::name, worst, worst_at );

        EXPECT_LE( worst, 1.0 ) << worst_at;
    }

    // Every row of every step, those where Qwen's indexer kept only part of what the query sees among them: the
    // selected prefill on the second chunk and the selected decode on every decode step.
    TYPED_TEST( Qwen4BlockCudaTests, AttentionLayer_EveryRowMatchesTheCapture )
    {
        auto block = this->attentionBlock();
        const auto outputs = this->runCaptureSteps( *block, kAttentionLayer );
        const auto steps = captureSteps();

        double worst = 0.0;
        std::string worst_at;
        dim_t sparse_rows = 0;

        for ( std::size_t i = 0; i < steps.size(); ++i )
        {
            const auto expected = this->captured( std::format( "{}.layer{}.output", steps[ i ].name, kAttentionLayer ) );

            for ( dim_t row = 0; row < steps[ i ].length; ++row )
            {
                if ( !this->selectsEveryKey( steps[ i ], row ) )
                    ++sparse_rows;

                const double error = this->rowToleranceMultiple( outputs[ i ], row, expected, row, TypeParam::attention );

                if ( error > worst )
                {
                    worst = error;
                    worst_at = std::format( "{} row {}", steps[ i ].name, row );
                }
            }
        }

        std::cout << std::format( "[ {} attention ] {} rows kept part of what they see, worst error {:.3f} x tolerance at {}\n",
            TypeParam::name, sparse_rows, worst, worst_at );

        // Positions 11 to 31 see three blocks or more, and the budget keeps two.
        EXPECT_EQ( sparse_rows, 21 );
        EXPECT_LE( worst, 1.0 ) << worst_at;
    }

    // The rows Qwen's selection changed: the chunked prefill and the decode steps against one prefill of the whole
    // sequence, which shares no KV-cache append, chunk boundary or decode path with them.
    TYPED_TEST( Qwen4BlockCudaTests, AttentionLayer_ChunksAndDecodeEqualOnePrefill )
    {
        auto chunked = this->attentionBlock();
        const auto outputs = this->runCaptureSteps( *chunked, kAttentionLayer );

        auto whole = this->attentionBlock( kContext );
        HostFp32 sequence( Device::Cpu(), shape_t{ kContext, kStreamWidth } );

        for ( const auto& step : captureSteps() )
        {
            const auto input = this->blockInput( kAttentionLayer, step );
            std::memcpy( sequence.data() + step.first * kStreamWidth, input.data(),
                static_cast<std::size_t>( input.size() ) * sizeof( float ) );
        }

        const auto expected = this->toFloat( whole->prefill( this->toDevice( sequence, kContext ), 0 ) );

        double worst = 0.0;
        std::string worst_at;

        for ( std::size_t i = 0; const auto& step : captureSteps() )
        {
            for ( dim_t row = 0; row < step.length; ++row )
            {
                const double error = this->rowToleranceMultiple( outputs[ i ], row, expected, step.first + row, TypeParam::attention );

                if ( error > worst )
                {
                    worst = error;
                    worst_at = std::format( "{} row {}", step.name, row );
                }
            }

            ++i;
        }

        std::cout << std::format( "[ {} attention ] chunked against one prefill, worst error {:.3f} x tolerance at {}\n",
            TypeParam::name, worst, worst_at );

        EXPECT_LE( worst, 1.0 ) << worst_at;
    }

    // ====================================================================
    // C. The carried state
    // ====================================================================

    // The state copied out after the first chunk and copied back in gives the second chunk's output again, bit for bit.
    TYPED_TEST( Qwen4BlockCudaTests, DeltaNetState_CopiedOutAndInRepeatsTheNextChunk )
    {
        auto block = this->deltaNetBlock( 0 );
        const auto steps = captureSteps();

        const auto first = this->toDevice( this->blockInput( 0, steps[ 0 ] ), steps[ 0 ].length );
        const auto second = this->toDevice( this->blockInput( 0, steps[ 1 ] ), steps[ 1 ].length );

        (void)block->prefill( first, 0 );
        block->synchronize();

        std::vector<std::byte> state( block->stateBytes( steps[ 1 ].first ) );
        ASSERT_GT( state.size(), 0u );
        block->copyStateOut( steps[ 1 ].first, state );

        const auto once = this->toFloat( block->prefill( second, steps[ 1 ].first ) );

        block->copyStateIn( steps[ 1 ].first, state );
        const auto again = this->toFloat( block->prefill( second, steps[ 1 ].first ) );

        EXPECT_EQ( std::memcmp( once.data(), again.data(), static_cast<std::size_t>( once.size() ) * sizeof( float ) ), 0 );
    }

    // The attention block's state after the first chunk, copied into a fresh block, carries it through the rest of the
    // capture bit for bit like the block it came from: the cache rows, and the indexer's compressed keys and open block.
    // The chunk ends at 13 tokens, inside a block, so the block completing in the second chunk needs the open row moved.
    TYPED_TEST( Qwen4BlockCudaTests, AttentionState_CopiedIntoAFreshBlockCarriesTheRest )
    {
        auto source = this->attentionBlock();
        auto target = this->attentionBlock();
        const auto steps = captureSteps();

        std::vector<HostFp32> expected;
        std::vector<std::byte> state;

        for ( std::size_t i = 0; i < steps.size(); ++i )
        {
            if ( i == 1 )
            {
                source->synchronize();

                state.resize( source->stateBytes( steps[ 1 ].first ) );
                source->copyStateOut( steps[ 1 ].first, state );
                source->synchronize();
            }

            const auto input = this->toDevice( this->blockInput( kAttentionLayer, steps[ i ] ), steps[ i ].length );
            expected.push_back( this->runStep( *source, source->getExecutionContext(), input, steps[ i ] ) );
        }

        // More than the cache's rows: the indexer's state rides with them.
        EXPECT_GT( state.size(), source->stateBytes( 0 ) );

        target->copyStateIn( steps[ 1 ].first, state );
        target->synchronize();

        // Every byte arrived: a piece the copy dropped may move no selection on this capture.
        std::vector<std::byte> round_trip( state.size() );
        target->copyStateOut( steps[ 1 ].first, round_trip );
        target->synchronize();

        EXPECT_EQ( std::memcmp( round_trip.data(), state.data(), state.size() ), 0 );

        for ( std::size_t i = 1; i < steps.size(); ++i )
        {
            const auto input = this->toDevice( this->blockInput( kAttentionLayer, steps[ i ] ), steps[ i ].length );
            const auto actual = this->runStep( *target, target->getExecutionContext(), input, steps[ i ] );

            EXPECT_EQ( std::memcmp( actual.data(), expected[ i ].data(), static_cast<std::size_t>( actual.size() ) * sizeof( float ) ), 0 )
                << steps[ i ].name;
        }
    }

    // The indexer keeps raw keys for the open block only: a rewind lands on a block's start or inside the block open.
    TYPED_TEST( Qwen4BlockCudaTests, AttentionRewind_RefusesAPositionInsideAClosedBlock )
    {
        auto block = this->attentionBlock();

        ( void )this->runCaptureSteps( *block, kAttentionLayer );

        EXPECT_TRUE( block->rewindKvCache( 28, 32 ) );
        EXPECT_FALSE( block->rewindKvCache( 26, 31 ) );
        EXPECT_TRUE( block->rewindKvCache( 29, 30 ) );
    }

    // ====================================================================
    // D. Decode under replay
    // ====================================================================

    // One decode step of each block kind is recorded as a graph and replayed for every later capture token, each
    // written into the same input buffer with its position set first, as a network's decode sets it. A step that read a
    // host value or froze a per-token launch argument would diverge from a twin that is called every time.
    TYPED_TEST( Qwen4BlockCudaTests, ReplayedDecodeEqualsCalledDecode )
    {
        for ( const dim_t layer : { dim_t{ 0 }, kAttentionLayer } )
        {
            std::unique_ptr<typename TestFixture::BlockType> called;
            std::unique_ptr<typename TestFixture::BlockType> replayed;
            IExecutionContext* called_context = nullptr;
            IExecutionContext* replayed_context = nullptr;

            if ( layer == kAttentionLayer )
            {
                auto a = this->attentionBlock();
                auto b = this->attentionBlock();
                called_context = a->getExecutionContext();
                replayed_context = b->getExecutionContext();
                called = std::move( a );
                replayed = std::move( b );
            }
            else
            {
                auto a = this->deltaNetBlock( layer );
                auto b = this->deltaNetBlock( layer );
                called_context = a->getExecutionContext();
                replayed_context = b->getExecutionContext();
                called = std::move( a );
                replayed = std::move( b );
            }

            const auto steps = captureSteps();

            // Both prefill chunks and the first decode step on both settle the views, which are host work.
            for ( std::size_t i = 0; i < 3; ++i )
            {
                const auto input = this->toDevice( this->blockInput( layer, steps[ i ] ), steps[ i ].length );

                (void)this->runStep( *called, called_context, input, steps[ i ] );
                (void)this->runStep( *replayed, replayed_context, input, steps[ i ] );
            }

            auto* cuda_context = dynamic_cast<CudaExecutionContext*>( replayed_context );
            ASSERT_NE( cuda_context, nullptr );
            cudaStream_t stream = cuda_context->getStream();

            typename TestFixture::DeviceTensor input( Device::Cuda( 0 ), shape_t{ 1, 1, kStreamWidth } );

            auto writeInput = [&]( const Step& step ) {
                copy( this->blockInput( layer, step ).view( shape_t{ 1, 1, kStreamWidth } ), input, replayed_context );
                replayed_context->setDecodePosition( step.first );
                replayed_context->synchronize();
            };

            writeInput( steps[ 3 ] );

            cudaGraph_t graph = nullptr;
            cudaGraphExec_t graph_exec = nullptr;

            ASSERT_EQ( cudaStreamBeginCapture( stream, cudaStreamCaptureModeThreadLocal ), cudaSuccess );
            const auto* replayed_output = &replayed->decode( input, steps[ 3 ].first );
            ASSERT_EQ( cudaStreamEndCapture( stream, &graph ), cudaSuccess );
            ASSERT_EQ( cudaGraphInstantiate( &graph_exec, graph, 0 ), cudaSuccess );

            for ( std::size_t i = 3; i < steps.size(); ++i )
            {
                const auto& step = steps[ i ];

                if ( i > 3 )
                {
                    writeInput( step );
                }

                ASSERT_EQ( cudaGraphLaunch( graph_exec, stream ), cudaSuccess );
                ASSERT_EQ( cudaStreamSynchronize( stream ), cudaSuccess );

                const auto called_input = this->toDevice( this->blockInput( layer, step ), 1 );
                const auto expected = this->runStep( *called, called_context, called_input, step );
                const auto actual = this->toFloat( *replayed_output );

                EXPECT_EQ( std::memcmp( actual.data(), expected.data(), static_cast<std::size_t>( expected.size() ) * sizeof( float ) ), 0 )
                    << "layer " << layer << " " << step.name;
            }

            cudaGraphExecDestroy( graph_exec );
            cudaGraphDestroy( graph );
        }
    }

    // ====================================================================
    // E. Memory prediction agrees with the allocation
    // ====================================================================

    TYPED_TEST( Qwen4BlockCudaTests, GetRequiredMemory_CoversWhatBuildAllocates )
    {
        const BuildContext context = blockContext( kWidestStep ).withAllocationGranularity( allocationGranularity( Device::Cuda( 0 ) ) );

        typename TestFixture::DeltaNetBlockType deltanet( "tf_layer_0", tinyConfig(), 0, Device::Cuda( 0 ) );
        typename TestFixture::AttentionBlockType attention( "tf_layer_3", tinyConfig(), kAttentionLayer, Device::Cuda( 0 ) );

        const MemoryStats deltanet_predicted = deltanet.getRequiredMemory( context );
        const MemoryStats attention_predicted = attention.getRequiredMemory( context );

        deltanet.build( context );
        attention.build( context );

        EXPECT_EQ( deltanet_predicted.device_parameter_bytes, deltanet.getMemoryStats().device_parameter_bytes );
        EXPECT_EQ( deltanet_predicted.device_state_bytes, deltanet.getMemoryStats().device_state_bytes );
        EXPECT_EQ( attention_predicted.device_parameter_bytes, attention.getMemoryStats().device_parameter_bytes );
        EXPECT_EQ( attention_predicted.device_state_bytes, attention.getMemoryStats().device_state_bytes );
    }
}
