/**
 * @file Qwen4Model.Parity.Cuda.cpp
 * @brief HuggingFace parity for Qwen 4 35B-A3B: layer-streamed at FP32 and BF16 (Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md 8, step 7),
 * and whole on one card with Q4_0 experts split between it and pinned host memory (phase F, step 1), first to its top
 * token, then generating, replayed and called, and returning to a saved prompt and a saved conversation (Qwen4.md
 * phase 5).
 *
 * The weights are Qwen's FP8 build converted to BF16, 72.7 GB against a 16 GB card, with the n-gram table at FP8 in its
 * own file. One layer is resident at a time, against the reference Tools/Converters/Qwen4/hf_qwen4_layer_stream.py
 * writes from the same checkpoint: the last token's four streams after every layer, the final mixer's output and the
 * last position's logits. A second reference, of a 4,825-token prompt and made from Mila's own weights file, holds the
 * same at 16 positions past the length where the indexer begins to choose, and the keys it chose. Requires the weights,
 * the table and the references, and skips without them.
 */

#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

import Mila;

namespace Mila::Tests::Dnn::Models::Qwen4
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Dnn::Serialization;
    using namespace Mila::Deployment;

    namespace
    {
        namespace fs = std::filesystem;

        constexpr auto P = TensorDataType::BF16;

        template<TensorDataType TPrecision>
        using NetworkOf = Qwen4Transformer<DeviceType::Cuda, TPrecision, Quant::Weight::NoWeightQuant, EmbeddingTableResidency::File>;

        using NetworkType = NetworkOf<P>;
        using HostFp32 = Tensor<TensorDataType::FP32, CpuMemoryResource>;
        using TokenTensor = Tensor<TensorDataType::INT32, CudaDeviceMemoryResource>;
        using HostTokenTensor = Tensor<TensorDataType::INT32, CpuMemoryResource>;

        // Mila's FP32 error against HuggingFace's FP32 run. What is left is the weights file's rounding to BF16, which
        // HuggingFace's run does not have; at layer 36 it decides a near tie, so the last four layers have a bound of their
        // own. 4.4e-3 and 1.6e-2 at worst, the same on the 5060 Ti and the 4070, measured 2026-12-23.
        constexpr std::size_t kNearTieLayer = 36;
        constexpr double kFp32Error = 5e-3;
        constexpr double kFp32ErrorPastTie = 2e-2;

        // Mila's BF16 error against HuggingFace's FP32 run, as a multiple of HuggingFace's own BF16 run's.
        constexpr double kBf16ErrorRatio = 1.25;

        fs::path modelDirectory()
        {
            return fs::path( TEST_DATA_DIR ) / "Models" / "Qwen4" / "qwen4_35b_a3b";
        }

        template<typename TValue>
        std::vector<TValue> readValues( WeightsReader& reader, const std::string& name )
        {
            const auto blob = reader.readTensorBlob<CpuMemoryResource>( name );
            std::vector<TValue> values( blob.sizeBytes() / sizeof( TValue ) );
            std::memcpy( values.data(), blob.data(), blob.sizeBytes() );

            return values;
        }

        std::vector<float> readVector( WeightsReader& reader, const std::string& name )
        {
            return readValues<float>( reader, name );
        }

        /// HuggingFace's two runs of one prompt, and the chunk Mila reads that prompt in: 0 for the whole of it at once.
        struct ReferencePair
        {
            fs::path bf16;
            fs::path fp32;
            dim_t chunk = 0;

            [[nodiscard]] bool hasPositions() const { return chunk > 0; }
        };

        /// What a layer runs on: what the layers before it left, or the state the FP32 reference recorded going into it, for
        /// the layers it recorded, which carries nothing in from the others.
        enum class LayerInput { LayerBefore, Reference };

        std::string logitsName( const ReferencePair& reference )
        {
            return reference.hasPositions() ? "logits" : "logits_last";
        }

        /// The share of each query's keys in @p want that @p got does not hold, over rows of @p width ascending positions
        /// then -1.
        double shareNotSelected( const std::vector<std::int32_t>& got, const std::vector<std::int32_t>& want, std::size_t width )
        {
            std::size_t keys = 0;
            std::size_t missing = 0;

            for ( std::size_t row = 0; row < want.size(); row += width )
            {
                for ( std::size_t i = row; i < row + width && want[ i ] >= 0; ++i )
                {
                    const auto first = got.begin() + static_cast<std::ptrdiff_t>( row );
                    const auto last = std::find( first, first + static_cast<std::ptrdiff_t>( width ), -1 );
                    ++keys;
                    missing += std::binary_search( first, last, want[ i ] ) ? 0 : 1;
                }
            }

            return static_cast<double>( missing ) / static_cast<double>( keys );
        }

        double relativeError( const float* got, const std::vector<float>& want )
        {
            double difference = 0.0;
            double norm = 0.0;

            for ( std::size_t i = 0; i < want.size(); ++i )
            {
                const double d = static_cast<double>( got[ i ] ) - static_cast<double>( want[ i ] );
                difference += d * d;
                norm += static_cast<double>( want[ i ] ) * static_cast<double>( want[ i ] );
            }

            return std::sqrt( difference ) / std::sqrt( norm );
        }

        std::int64_t argmax( const float* values, std::size_t count )
        {
            return std::max_element( values, values + count ) - values;
        }

        /// Every weight under @p prefix into @p component, a BF16 one widened where it computes in FP32; returns how many.
        template<TensorDataType TPrecision>
        std::size_t loadParameters( WeightsReader& reader, Component<DeviceType::Cuda, TPrecision>& component, const std::string& prefix )
        {
            std::size_t loaded = 0;

            for ( const auto& name : reader.getTensorNames() )
            {
                if ( !name.starts_with( prefix ) )
                    continue;

                const auto dot = name.rfind( '.' );
                const std::string path = name.substr( 0, dot );
                const auto blob = reader.readTensorBlob<CpuMemoryResource>( name );
                Component<DeviceType::Cuda, TPrecision>* target = &component;

                if ( path != component.getName() )
                {
                    auto* composite = dynamic_cast<CompositeComponent<DeviceType::Cuda, TPrecision>*>( &component );

                    if ( composite == nullptr )
                        throw std::runtime_error( "a nested weight on a leaf component: " + name );

                    target = composite->findComponent( path ).get();
                }

                if ( TPrecision == TensorDataType::FP32 && blob.getMetadata().dtype == TensorDataType::BF16 )
                {
                    std::vector<std::uint16_t> bits( blob.sizeBytes() / sizeof( std::uint16_t ) );
                    std::memcpy( bits.data(), blob.data(), blob.sizeBytes() );

                    std::vector<float> values( bits.size() );
                    std::ranges::transform( bits, values.begin(),
                        []( std::uint16_t b ) { return std::bit_cast<float>( static_cast<std::uint32_t>( b ) << 16 ); } );

                    const std::size_t bytes = values.size() * sizeof( float );
                    const TensorMetadata metadata{ TensorDataType::FP32, blob.getMetadata().shape, bytes };
                    const TensorBlobView widened( metadata, values.data(), bytes );
                    target->loadParameter( name.substr( dot + 1 ), widened );
                    component.getExecutionContext()->synchronize();
                }
                else
                {
                    target->loadParameter( name.substr( dot + 1 ), blob );
                }

                ++loaded;
            }

            component.getExecutionContext()->synchronize();

            return loaded;
        }

        // Each component computes on its own stream, so the device is drained before a copy reads an output.
        template<TensorDataType TPrecision>
        HostFp32 toFloat( const Tensor<TPrecision, CudaDeviceMemoryResource>& device, IExecutionContext* context )
        {
            cudaDeviceSynchronize();

            auto host = toHost<TensorDataType::FP32>( device, context );
            context->synchronize();

            return host;
        }
    }

    class Qwen4ParityCudaTests : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            if ( getDeviceCount( DeviceType::Cuda ) == 0 )
                GTEST_SKIP() << "No CUDA device available";

            weights_ = modelDirectory() / "qwen4_35b_a3b_bf16.bin";
            reference_ = modelDirectory() / "qwen4_35b_a3b_fp8_ref.bin";
            truth_ = modelDirectory() / "qwen4_35b_a3b_fp8_ref_fp32.bin";

            for ( const auto& path : { weights_, reference_, truth_, modelDirectory() / "ngram_table.tf_layer_1.safetensors" } )
            {
                if ( !fs::exists( path ) )
                    GTEST_SKIP() << "Not present: " << path.string() << " -- see Tools/Converters/Qwen4";
            }

            context_ = createExecutionContext( Device::Cuda( 0 ) );
        }

        /// What a run through the 40 layers left: its error against HuggingFace's FP32 run after each, and its top token.
        struct StreamedRun
        {
            std::vector<double> layer_errors;

            /// The layers run, where not every one was.
            std::vector<dim_t> layers;
            double mixer_error = 0.0;
            double logits_error = 0.0;

            /// One a position compared.
            std::vector<std::int64_t> top_tokens;

            /// The share of HuggingFace's keys Mila's indexer did not choose, one a full-attention layer; the long prompt's.
            std::vector<double> selection_errors;
        };

        template<TensorDataType TPrecision>
        void streamLayers( const ReferencePair& reference, int run_count, std::vector<StreamedRun>& runs,
            LayerInput layer_input = LayerInput::LayerBefore );

        template<TensorDataType TPrecision>
        void eachLayerMatchesFromItsOwnInput( std::string_view precision, double most_error, double most_missing );

        /// The same errors of HuggingFace's own BF16 run.
        StreamedRun huggingFaceBf16( const ReferencePair& reference );

        static void reportLongPrompt( std::string_view precision, const StreamedRun& run, const StreamedRun& hugging_face )
        {
            std::size_t agreeing = 0;

            for ( std::size_t i = 0; i < run.top_tokens.size(); ++i )
                agreeing += run.top_tokens[ i ] == hugging_face.top_tokens[ i ] ? 1 : 0;

            std::cout << std::format( "[ Qwen 4 long {} ] final mixer {:.3e}, HuggingFace BF16 {:.3e}; logits {:.3e}, HuggingFace "
                "BF16 {:.3e}; top token at {} of {} positions\n", precision, run.mixer_error, hugging_face.mixer_error,
                run.logits_error, hugging_face.logits_error, agreeing, run.top_tokens.size() );
        }

        ReferencePair shortPrompt() const { return { reference_, truth_ }; }

        /// Read in chunks the indexer's budget falls inside of, as a plan's would: the first dense, the others by selection.
        ReferencePair longPrompt() const
        {
            return { modelDirectory() / "qwen4_35b_a3b_long_ref.bin", modelDirectory() / "qwen4_35b_a3b_long_ref_fp32.bin", 2048 };
        }

        void keepsGenerating( KvCacheCompression kv_cache );
        void returnsToASavedPromptAndASavedConversation( KvCacheCompression kv_cache );

        fs::path weights_;
        fs::path reference_;
        fs::path truth_;
        std::unique_ptr<IExecutionContext> context_;
    };

    // Each layer is built, loaded, run over the whole prompt and destroyed in turn; its four streams cross the host to the
    // next. Both references read the same FP8 values, and Mila's state is never replaced by theirs.
    // From its own input only the layers the reference recorded run, and nothing after them.
    // The first run is the prompt's; each other starts from its embedding with one value in 64 moved by one BF16 step.
    template<TensorDataType TPrecision>
    void Qwen4ParityCudaTests::streamLayers( const ReferencePair& reference, int run_count, std::vector<StreamedRun>& runs,
        LayerInput layer_input )
    {
        using Network = NetworkOf<TPrecision>;
        using LoadableComponent = Component<DeviceType::Cuda, TPrecision>;
        using DeviceTensor = Tensor<TPrecision, CudaDeviceMemoryResource>;

        WeightsReader weights( weights_ );
        WeightsReader truth( reference.fp32 );

        const Qwen4Config config = Qwen4Config::fromModelSettings( weights.getModelSettings() );

        const auto prompt_blob = truth.readTensorBlob<CpuMemoryResource>( "prompt_ids" );
        const dim_t T = static_cast<dim_t>( prompt_blob.sizeBytes() / sizeof( std::int32_t ) );
        const dim_t H = config.getModelDim();
        const dim_t W = config.getStreamWidth();
        const dim_t V = config.getVocabSize();
        const DeviceId device = Device::Cuda( 0 );

        const dim_t chunk = reference.hasPositions() ? reference.chunk : T;

        // The network's own choice at BF16 is the fused prefill; the short prompt's dense pass takes the unfused one.
        const bool flash = reference.hasPositions() && TPrecision == TensorDataType::BF16;

        std::vector<std::int32_t> positions{ static_cast<std::int32_t>( T - 1 ) };

        if ( reference.hasPositions() )
            positions = readValues<std::int32_t>( truth, "positions" );

        const dim_t R = static_cast<dim_t>( positions.size() );

        ASSERT_GT( T, 1 );
        ASSERT_EQ( T > config.getSelectedKeys(), reference.hasPositions() ) << "the prompt is not the length its reference is for";

        HostTokenTensor host_tokens( Device::Cpu(), shape_t{ 1, T } );
        std::memcpy( host_tokens.data(), prompt_blob.data(), prompt_blob.sizeBytes() );

        TokenTensor tokens( device, shape_t{ 1, T } );
        copy( host_tokens, tokens, context_.get() );
        context_->synchronize();

        const BuildContext block_context = BuildContext( shape_t{ 1, T, W }, RuntimeMode::Inference, false ).withPrefillSize( chunk );

        // The rows compared, one after another.
        const auto atPositions = [&]( const HostFp32& values, dim_t width )
        {
            std::vector<float> rows( static_cast<std::size_t>( R * width ) );

            for ( dim_t r = 0; r < R; ++r )
                std::memcpy( rows.data() + r * width, values.data() + positions[ r ] * width, static_cast<std::size_t>( width ) * sizeof( float ) );

            return rows;
        };

        // ---- The token embedding, repeated into the streams -----------------
        runs.assign( static_cast<std::size_t>( run_count ), StreamedRun{} );
        std::vector<HostFp32> streams;
        {
            TokenEmbeddingConfig embedding_config;
            embedding_config.withVocabSize( V ).withEmbeddingDim( static_cast<std::size_t>( H ) );

            typename Network::TokenEmbeddingType embedding( "temb", embedding_config, device );
            embedding.build( BuildContext( shape_t{ 1, T }, RuntimeMode::Inference, false ) );
            ASSERT_GT( loadParameters<TPrecision>( weights, embedding, "temb." ), 0u );

            const auto embedded = toFloat( embedding.forward( tokens ), context_.get() );

            for ( int run = 0; run < run_count; ++run )
            {
                HostFp32 stream( Device::Cpu(), shape_t{ 1, T, W } );

                for ( dim_t t = 0; t < T; ++t )
                {
                    for ( dim_t s = 0; s < W / H; ++s )
                        std::memcpy( stream.data() + t * W + s * H, embedded.data() + t * H, static_cast<std::size_t>( H ) * sizeof( float ) );
                }

                std::mt19937 generator( static_cast<std::uint32_t>( run ) );

                for ( dim_t i = 0; run > 0 && i < T * W; ++i )
                {
                    if ( generator() % 64 == 0 )
                        stream.data()[ i ] *= generator() % 2 == 0 ? 1.0f + 0x1p-7f : 1.0f - 0x1p-7f;
                }

                streams.push_back( std::move( stream ) );
            }
        }

        // ---- Layers, one resident at a time ---------------------------------
        const auto recorded = truth.getTensorNames();

        for ( dim_t i = 0; i < config.getNumLayers(); ++i )
        {
            const std::string name = std::format( "tf_layer_{}", i );

            if ( layer_input == LayerInput::Reference )
            {
                const std::string input_name = std::format( "input_layer_{}", i );

                if ( std::ranges::find( recorded, input_name ) == recorded.end() )
                    continue;

                const auto input = truth.readTensorBlob<CpuMemoryResource>( input_name );
                ASSERT_EQ( input.sizeBytes(), static_cast<std::size_t>( T * W ) * sizeof( float ) ) << input_name;

                for ( auto& stream : streams )
                    std::memcpy( stream.data(), input.data(), input.sizeBytes() );
            }

            std::unique_ptr<ITransformerBlock<DeviceType::Cuda, TPrecision>> block;
            LoadableComponent* loadable = nullptr;
            typename Network::PerLayerEmbeddingType* per_layer = nullptr;
            std::unique_ptr<GqaWorkspace<DeviceType::Cuda, TPrecision>> workspace;

            const std::size_t selected_width = static_cast<std::size_t>( config.getSelectedKeys() );
            std::vector<std::int32_t> selected( reference.hasPositions() ? positions.size() * selected_width : 0, -1 );
            dim_t chunk_start = 0;

            if ( config.isFullAttentionLayer( i ) )
            {
                auto made = std::make_unique<typename Network::AttentionBlockType>( name, config, i, device );
                made->build( block_context );
                made->setUseFlashPrefill( flash );

                workspace = std::make_unique<GqaWorkspace<DeviceType::Cuda, TPrecision>>( makeGqaWorkspace<DeviceType::Cuda, TPrecision>(
                    device, 1, config.getNumHeads(), config.getHeadDim(), T, chunk, chunk, flash ? 0 : T, name + ".gqa_ws." ) );
                made->setState( workspace->state() );

                if ( reference.hasPositions() )
                {
                    const std::size_t observed = made->observe( "*.indexer", ComputePassMask::inference(),
                        [&]( std::string_view, ComputePass, std::string_view stage, const ITensor& value )
                        {
                            if ( stage != "selected" )
                                return;

                            cudaDeviceSynchronize();
                            const auto* rows = static_cast<const std::int32_t*>( value.rawData() );

                            for ( std::size_t r = 0; r < positions.size(); ++r )
                            {
                                const dim_t row = positions[ r ] - chunk_start;

                                if ( row >= 0 && row < value.shape()[ 1 ] )
                                {
                                    cudaMemcpy( selected.data() + r * selected_width, rows + row * static_cast<dim_t>( selected_width ),
                                        selected_width * sizeof( std::int32_t ), cudaMemcpyDeviceToHost );
                                }
                            }
                        } );

                    ASSERT_EQ( observed, 1u ) << name;
                }

                per_layer = made->perLayerEmbedding().get();
                loadable = made.get();
                block = std::move( made );
            }
            else
            {
                auto made = std::make_unique<typename Network::DeltaNetBlockType>( name, config, i, device );
                made->build( block_context );

                per_layer = made->perLayerEmbedding().get();
                loadable = made.get();
                block = std::move( made );
            }

            ASSERT_GT( loadParameters<TPrecision>( weights, *loadable, name + "." ), 0u ) << name;

            if ( per_layer )
                per_layer->mapTable( modelDirectory() / Network::ngramTableFileName( i ) );

            const auto exact = readVector( truth, std::format( "streams_layer_{}", i ) );
            ASSERT_EQ( static_cast<dim_t>( exact.size() ), R * W ) << name;

            for ( int run = 0; run < run_count; ++run )
            {
                for ( chunk_start = 0; chunk_start < T; chunk_start += chunk )
                {
                    const dim_t rows = std::min( chunk, T - chunk_start );
                    auto host = streams[ run ].view( shape_t{ 1, rows, W }, chunk_start * W );

                    DeviceTensor input( device, shape_t{ 1, rows, W } );
                    copy( host, input, context_.get() );
                    context_->synchronize();

                    const DeviceTensor* stream = &input;

                    if ( per_layer )
                        stream = &per_layer->prefill( *stream, tokens.view( shape_t{ 1, rows }, chunk_start ), chunk_start );

                    const auto output = toFloat( block->prefill( *stream, chunk_start ), context_.get() );
                    std::memcpy( host.data(), output.data(), static_cast<std::size_t>( rows * W ) * sizeof( float ) );
                }

                runs[ run ].layers.push_back( i );
                runs[ run ].layer_errors.push_back( relativeError( atPositions( streams[ run ], W ).data(), exact ) );

                if ( !selected.empty() && config.isFullAttentionLayer( i ) )
                {
                    const auto want = readValues<std::int32_t>( truth, std::format( "selected_layer_{}", i ) );
                    ASSERT_EQ( want.size(), selected.size() ) << name;
                    runs[ run ].selection_errors.push_back( shareNotSelected( selected, want, selected_width ) );
                }
            }
        }

        if ( layer_input == LayerInput::Reference )
            return;

        // ---- The final mixer and the head -----------------------------------
        const BuildContext final_context = BuildContext( shape_t{ 1, R, H }, RuntimeMode::Inference, false );

        typename Network::ResidualType mixer( "final_mixer", config.getFinalMixerConfig(), device );
        mixer.build( final_context.withShape( shape_t{ 1, R, W } ) );
        ASSERT_GT( loadParameters<TPrecision>( weights, mixer, "final_mixer." ), 0u );

        typename Network::LmHeadLinearType head( "lm_head", LinearConfig( H, V ).withBias( false ), device );
        head.build( final_context );
        ASSERT_GT( loadParameters<TPrecision>( weights, head, "lm_head." ), 0u );

        const auto exact_hidden = readVector( truth, "hidden_final" );
        const auto exact_logits = readVector( truth, logitsName( reference ) );

        for ( int run = 0; run < run_count; ++run )
        {
            const std::vector<float> compared = atPositions( streams[ run ], W );
            HostFp32 host_rows( Device::Cpu(), shape_t{ 1, R, W } );
            std::memcpy( host_rows.data(), compared.data(), compared.size() * sizeof( float ) );

            DeviceTensor rows( device, shape_t{ 1, R, W } );
            copy( host_rows, rows, context_.get() );
            context_->synchronize();

            const auto mixed = toFloat( mixer.read( rows ), context_.get() );
            runs[ run ].mixer_error = relativeError( mixed.data(), exact_hidden );

            DeviceTensor mixed_device( device, shape_t{ 1, R, H } );
            copy( mixed, mixed_device, context_.get() );
            context_->synchronize();

            const auto logits = toFloat( head.forward( mixed_device ), context_.get() );
            runs[ run ].logits_error = relativeError( logits.data(), exact_logits );

            for ( dim_t r = 0; r < R; ++r )
                runs[ run ].top_tokens.push_back( argmax( logits.data() + r * V, static_cast<std::size_t>( V ) ) );
        }
    }

    Qwen4ParityCudaTests::StreamedRun Qwen4ParityCudaTests::huggingFaceBf16( const ReferencePair& pair )
    {
        WeightsReader reference( pair.bf16 );
        WeightsReader truth( pair.fp32 );

        if ( readVector( truth, "prompt_ids" ) != readVector( reference, "prompt_ids" ) )
            throw std::runtime_error( "the two references ran different prompts" );

        const auto error = [&]( const std::string& name )
        {
            return relativeError( readVector( reference, name ).data(), readVector( truth, name ) );
        };

        StreamedRun run;

        for ( const auto& name : truth.getTensorNames() )
        {
            if ( name.starts_with( "streams_layer_" ) )
                run.layer_errors.push_back( error( std::format( "streams_layer_{}", run.layer_errors.size() ) ) );
        }

        const std::string name = logitsName( pair );
        const auto logits = readVector( truth, name );
        const std::size_t vocabulary = truth.readTensorBlob<CpuMemoryResource>( name ).getMetadata().shape.back();
        run.mixer_error = error( "hidden_final" );
        run.logits_error = error( name );

        for ( std::size_t row = 0; row < logits.size(); row += vocabulary )
            run.top_tokens.push_back( argmax( logits.data() + row, vocabulary ) );

        return run;
    }

    // Every layer's arithmetic at the published size, with little rounding to hide a fault behind.
    TEST_F( Qwen4ParityCudaTests, LayerStream_Fp32_MatchesHuggingFacesFp32 )
    {
        const auto hugging_face = huggingFaceBf16( shortPrompt() );
        std::vector<StreamedRun> runs;
        ASSERT_NO_FATAL_FAILURE( streamLayers<TensorDataType::FP32>( shortPrompt(), 1, runs ) );

        const auto& run = runs[ 0 ];
        ASSERT_EQ( run.layer_errors.size(), hugging_face.layer_errors.size() );

        for ( std::size_t i = 0; i < run.layer_errors.size(); ++i )
        {
            std::cout << std::format( "[ Qwen 4 FP32 ] layer {:02d} {:.3e}\n", i, run.layer_errors[ i ] );
            EXPECT_LE( run.layer_errors[ i ], i < kNearTieLayer ? kFp32Error : kFp32ErrorPastTie ) << "layer " << i;
        }

        std::cout << std::format( "[ Qwen 4 FP32 ] final mixer {:.3e}, logits {:.3e}\n", run.mixer_error, run.logits_error );
        EXPECT_LE( run.mixer_error, kFp32ErrorPastTie );
        EXPECT_LE( run.logits_error, kFp32ErrorPastTie );
        EXPECT_EQ( run.top_tokens, hugging_face.top_tokens );
    }

    // In BF16 the 40 layers carry rounding forward, and at some of them (11 for this prompt) it decides between two
    // outcomes far apart, whichever correct kernel rounded: one run's error there says little. The median of several runs,
    // each moved by less than BF16's own rounding, is held to HuggingFace's BF16 error where the 40 layers end.
    TEST_F( Qwen4ParityCudaTests, LayerStream_Bf16_EndsAsCloseToFp32AsHuggingFacesBf16 )
    {
        constexpr int kRuns = 8;

        const auto hugging_face = huggingFaceBf16( shortPrompt() );
        std::vector<StreamedRun> runs;
        ASSERT_NO_FATAL_FAILURE( streamLayers<P>( shortPrompt(), kRuns, runs ) );
        ASSERT_EQ( runs[ 0 ].layer_errors.size(), hugging_face.layer_errors.size() );

        const auto median = [&]( auto&& error )
        {
            std::vector<double> errors;

            for ( const auto& run : runs )
                errors.push_back( error( run ) );

            std::ranges::sort( errors );

            return ( errors[ kRuns / 2 - 1 ] + errors[ kRuns / 2 ] ) / 2.0;
        };

        for ( std::size_t i = 0; i < hugging_face.layer_errors.size(); ++i )
        {
            const double error = median( [&]( const StreamedRun& run ) { return run.layer_errors[ i ]; } );
            std::cout << std::format( "[ Qwen 4 BF16 ] layer {:02d} median {:.3e}, HuggingFace {:.3e}\n", i, error, hugging_face.layer_errors[ i ] );
        }

        const double last = median( []( const StreamedRun& run ) { return run.layer_errors.back(); } );
        const double mixer = median( []( const StreamedRun& run ) { return run.mixer_error; } );
        const double logits = median( []( const StreamedRun& run ) { return run.logits_error; } );

        std::cout << std::format( "[ Qwen 4 BF16 ] final mixer {:.3e}, HuggingFace {:.3e}; logits {:.3e}, HuggingFace {:.3e}\n",
            mixer, hugging_face.mixer_error, logits, hugging_face.logits_error );

        EXPECT_LE( last, kBf16ErrorRatio * hugging_face.layer_errors.back() );
        EXPECT_LE( mixer, kBf16ErrorRatio * hugging_face.mixer_error );
        EXPECT_LE( logits, kBf16ErrorRatio * hugging_face.logits_error );

        for ( const auto& run : runs )
            EXPECT_EQ( run.top_tokens, hugging_face.top_tokens );
    }

    // Past the indexer's budget each query attends only the keys chosen for it, over chunks that continue one another.
    // HuggingFace's runs read Mila's weights file, so the values are the same and only the arithmetic differs. Over this
    // prompt the 40 layers grow one FP32 rounding step at the embedding into a tenth of the logits, HuggingFace's own run
    // against itself (qwen4_35b_a3b_long_ref_fp32_nudged.bin), so each attention layer is held to its own input instead,
    // and the whole stack to HuggingFace's BF16 (Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md 8, phase D).
    template<TensorDataType TPrecision>
    void Qwen4ParityCudaTests::eachLayerMatchesFromItsOwnInput( std::string_view precision, double most_error, double most_missing )
    {
        const ReferencePair reference = longPrompt();

        if ( !fs::exists( reference.fp32 ) )
            GTEST_SKIP() << "Not present: " << reference.fp32.string() << " -- see Tools/Converters/Qwen4";

        std::vector<StreamedRun> runs;
        ASSERT_NO_FATAL_FAILURE( streamLayers<TPrecision>( reference, 1, runs, LayerInput::Reference ) );

        const auto& run = runs[ 0 ];
        ASSERT_GE( run.selection_errors.size(), 10u ) << "the reference holds no input for some attention layer";

        for ( std::size_t i = 0; i < run.layers.size(); ++i )
        {
            std::cout << std::format( "[ Qwen 4 long {} ] layer {:02d} from its own input {:.3e}\n", precision, run.layers[ i ],
                run.layer_errors[ i ] );
            EXPECT_LE( run.layer_errors[ i ], most_error ) << "layer " << run.layers[ i ];
        }

        for ( std::size_t i = 0; i < run.selection_errors.size(); ++i )
        {
            std::cout << std::format( "[ Qwen 4 long {} ] attention layer {}: {:.3e} of HuggingFace's keys not chosen\n", precision, i,
                run.selection_errors[ i ] );
            EXPECT_LE( run.selection_errors[ i ], most_missing ) << "attention layer " << i;
        }
    }

    // 2.2e-6 at worst and every key HuggingFace's; the room in the keys is for a tie at the last block chosen.
    TEST_F( Qwen4ParityCudaTests, LongPrompt_Fp32_EachAttentionLayerMatchesFromItsOwnInput )
    {
        eachLayerMatchesFromItsOwnInput<TensorDataType::FP32>( "FP32", 1e-5, 5e-4 );
    }

    // The production kernels, fused and merged, over BF16's rounding of one layer: 2.8e-2 at worst, 0.3% of the keys.
    TEST_F( Qwen4ParityCudaTests, LongPrompt_Bf16_EachAttentionLayerMatchesFromItsOwnInput )
    {
        eachLayerMatchesFromItsOwnInput<P>( "BF16", 5e-2, 1e-2 );
    }

    // One run: three, each perturbed as the short prompt's are, ended within 2% of one another.
    TEST_F( Qwen4ParityCudaTests, LongPrompt_Bf16_EndsAsCloseToFp32AsHuggingFacesBf16 )
    {
        const ReferencePair reference = longPrompt();

        if ( !fs::exists( reference.fp32 ) || !fs::exists( reference.bf16 ) )
            GTEST_SKIP() << "Not present: " << reference.fp32.string() << " -- see Tools/Converters/Qwen4";

        const auto hugging_face = huggingFaceBf16( reference );
        std::vector<StreamedRun> runs;
        ASSERT_NO_FATAL_FAILURE( streamLayers<P>( reference, 1, runs ) );

        reportLongPrompt( "BF16", runs[ 0 ], hugging_face );

        EXPECT_LE( runs[ 0 ].mixer_error, kBf16ErrorRatio * hugging_face.mixer_error );
        EXPECT_LE( runs[ 0 ].logits_error, kBf16ErrorRatio * hugging_face.logits_error );
    }

    // The whole model on one card, planned and loaded by Qwen4Model with Q4_0 experts: those the card has room for on it,
    // the rest in pinned host memory (Dnn/Models/Qwen4/Qwen4-MoE.md 8, phase F step 1). Its top token on the reference prompt is
    // FP32's; its logit error against FP32 is reported, not bounded, since Q4_0's rounding is not HuggingFace's.
    // Whatever this machine's memory, a plan never pins more than the system says is left, counting its host memory and the
    // load's staging beside it: a long automatic context is shortened, and a long fixed one is either pinned or refused
    // for host memory.
    TEST_F( Qwen4ParityCudaTests, SplitExperts_Q4_0_PlanPinsNoMoreThanTheSystemSaysIsLeft )
    {
        using ModelType = Qwen4Model<DeviceType::Cuda, P>;

        constexpr dim_t kLong = 262144;

        Qwen4ModelConfig fixed_config( kLong );
        fixed_config.withWeightQuantization( WeightQuantization::Q4_0 );

        const std::size_t load_staging = WeightsReader( weights_ ).getStreamStagingBytes();

        // In the allocations the plan's load makes, which are the ones its footprint and the staging count.
        const auto pinnable = [&]( const Deployment::Plan& plan )
        {
            EXPECT_EQ( plan.pinnedHostBytes(), plan.footprint().totalHostBytes() + load_staging );

            return plan.reading().pinnable_host.fits( plan.pinnedHostBlocks() );
        };

        auto automatic = Deployment::Request::fromModelConfig( fixed_config ).withAllowedDevices( Device::Cuda( 0 ) );
        automatic.withAutomaticContextLength( Deployment::Request::kContextStep, kLong );

        const auto planned = ModelType::planDeployment( weights_, automatic );

        ASSERT_TRUE( planned.has_value() ) << "the automatic plan was refused";

        const auto& plan = planned->best();

        std::cout << std::format( "[ Qwen 4 Q4_0 split ] automatic context up to {}: {} ({}), {} experts a layer on the "
            "device, {:.2f} GiB pinned\n", kLong, plan.contextLength(),
            plan.contextLimitedBy() == Deployment::Plan::ContextLimit::HostMemory ? "held to host memory" : "not held",
            *plan.expertsOnDevice(), plan.pinnedHostBytes() / double( 1ull << 30 ) );

        EXPECT_TRUE( pinnable( plan ) );

        if ( plan.contextLimitedBy() == Deployment::Plan::ContextLimit::HostMemory )
            EXPECT_LT( plan.contextLength(), kLong );

        const auto fixed = ModelType::planDeployment( weights_,
            Deployment::Request::fromModelConfig( fixed_config ).withAllowedDevices( Device::Cuda( 0 ) ) );

        if ( fixed.has_value() )
        {
            EXPECT_EQ( fixed->best().contextLength(), kLong );
            EXPECT_TRUE( pinnable( fixed->best() ) );
        }
        else
        {
            ASSERT_FALSE( fixed.error().shortfalls().empty() );
            const DeviceShortfall& shortfall = fixed.error().shortfalls().front();

            std::cout << "[ Qwen 4 Q4_0 split ] fixed context " << kLong << ": " << shortfall.toString() << "\n";

            // A smaller card, as the 12 GB one, has no room for this context even with every expert in host memory.
            if ( shortfall.reason() == DeviceShortfall::Reason::FixedContextDoesNotFit )
            {
                EXPECT_GT( shortfall.footprint().totalDeviceBytes(), shortfall.reading().free_bytes );
            }
            else
            {
                EXPECT_EQ( shortfall.reason(), DeviceShortfall::Reason::HostMemoryDoesNotFit );
                EXPECT_GE( shortfall.hostBytesNeeded(), shortfall.footprint().totalHostBytes() + load_staging );
                EXPECT_EQ( shortfall.hostBytesAvailable(), shortfall.reading().pinnable_host.available_bytes );
                EXPECT_GT( shortfall.hostBytesNeeded(), shortfall.hostBytesAvailable() );
            }
        }
    }

    // A plan against the whole device asks what an empty computer holds, so host memory a model holds now does not shorten
    // it, and it stays within all the system allows. A plan for now has what is left.
    TEST_F( Qwen4ParityCudaTests, SplitExperts_Q4_0_AWholeDevicePlanIsWithinAllTheHostMemoryThereIs )
    {
        const auto planOf = [&]( bool whole_device )
        {
            Qwen4ModelConfig config( 65536 );
            config.withWeightQuantization( WeightQuantization::Q4_0 );

            auto request = Deployment::Request::fromModelConfig( config ).withAllowedDevices( Device::Cuda( 0 ) );
            request.withAutomaticContextLength();

            if ( whole_device )
                request.withWholeDeviceMemory();

            return Qwen4Model<DeviceType::Cuda, P>::planDeployment( weights_, request );
        };

        const auto empty = planOf( true );
        ASSERT_TRUE( empty.has_value() ) << empty.error().toString();
        EXPECT_LE( PinnableHostMemoryInfo::required( empty->best().pinnedHostBlocks() ),
            empty->best().reading().pinnable_host.total_bytes );

        constexpr std::size_t kHeld = std::size_t{ 2 } << 30;

        if ( !empty->best().reading().pinnable_host.fits( std::array{ kHeld } ) )
            GTEST_SKIP() << "less than 4 GiB can be pinned now";

        void* held = nullptr;
        ASSERT_EQ( cudaMallocHost( &held, kHeld ), cudaSuccess );

        const auto beside = planOf( true );
        const auto now = planOf( false );

        EXPECT_EQ( cudaFreeHost( held ), cudaSuccess );

        ASSERT_TRUE( beside.has_value() ) << beside.error().toString();
        EXPECT_EQ( beside->best().contextLength(), empty->best().contextLength() );
        EXPECT_EQ( beside->best().expertsOnDevice(), empty->best().expertsOnDevice() );

        if ( now )
        {
            EXPECT_TRUE( now->best().reading().pinnable_host.fits( now->best().pinnedHostBlocks() ) );
            EXPECT_LE( now->best().contextLength(), empty->best().contextLength() );
        }
        else
        {
            EXPECT_EQ( now.error().shortfalls().front().reason(), DeviceShortfall::Reason::HostMemoryDoesNotFit );
        }
    }

    // A context with room to spare is prefilled 4,096 rows at a time, its experts still pinned within what the system
    // allows; an automatic context is as long as at 1,024 rows, which it falls back to where the longer chunk would pin
    // too much.
    TEST_F( Qwen4ParityCudaTests, SplitExperts_Q4_0_TheLongerChunkCostsNoContext )
    {
        using ModelType = Qwen4Model<DeviceType::Cuda, P>;

        const auto planOf = [&]( std::optional<dim_t> context ) -> std::optional<Deployment::Plan>
        {
            constexpr dim_t kLong = 262144;

            Qwen4ModelConfig config( context.value_or( kLong ) );
            config.withWeightQuantization( WeightQuantization::Q4_0 );

            auto request = Deployment::Request::fromModelConfig( config ).withAllowedDevices( Device::Cuda( 0 ) );

            if ( !context )
                request.withAutomaticContextLength( Deployment::Request::kContextStep, kLong );

            const auto planned = ModelType::planDeployment( weights_, request );

            if ( !planned )
                return std::nullopt;

            const Deployment::Plan plan = planned->best();

            std::cout << std::format( "[ Qwen 4 Q4_0 split ] {}: context {}, chunk {}, {} experts a layer\n",
                context ? "fixed" : "automatic", plan.contextLength(), plan.prefillChunkRows(), *plan.expertsOnDevice() );

            return plan;
        };

        const auto automatic = planOf( std::nullopt );
        ASSERT_TRUE( automatic.has_value() );
        EXPECT_NE( automatic->contextLimitedBy(), Deployment::Plan::ContextLimit::FixedByCaller );

        // A 12 GB card plans less than this at any chunk, and has only the automatic plan to check.
        constexpr dim_t kShort = 32768;

        if ( automatic->contextLength() > kShort )
        {
            const auto short_context = planOf( kShort );
            ASSERT_TRUE( short_context.has_value() );
            EXPECT_GE( short_context->prefillChunkRows(), automatic->prefillChunkRows() );

            // A 12 GB card has no room for the longer chunk's working memory beside its experts.
            if ( DeviceReading::take( Device::Cuda( 0 ) ).total_bytes > 15ull << 30 )
                EXPECT_EQ( short_context->prefillChunkRows(), 4096 );

            EXPECT_EQ( short_context->contextLimitedBy(), Deployment::Plan::ContextLimit::FixedByCaller );
        }

        // Held to host memory, no longer context is to be had at any chunk. Two steps on, since other programs use the same
        // memory and what is left moves a little between two plans.
        if ( automatic->contextLimitedBy() == Deployment::Plan::ContextLimit::HostMemory )
        {
            EXPECT_EQ( automatic->prefillChunkRows(), 1024 );
            EXPECT_FALSE( planOf( automatic->contextLength() + 2 * Deployment::Request::kContextStep ).has_value() );
        }
    }

    // The FP8 cache takes half the bytes a token, so a plan with it is never shorter, and at one context it leaves room
    // for more experts on the card or a longer prefill chunk.
    TEST_F( Qwen4ParityCudaTests, SplitExperts_Q4_0_Fp8KvCache_PlansALongerContextOrUsesTheRoom )
    {
        using ModelType = Qwen4Model<DeviceType::Cuda, P>;

        constexpr dim_t kLong = 262144;

        const auto planOf = [&]( KvCacheCompression kv_cache, std::optional<dim_t> context )
        {
            Qwen4ModelConfig config( context.value_or( kLong ) );
            config.withWeightQuantization( WeightQuantization::Q4_0 );
            config.withKvCacheCompression( kv_cache );

            auto request = Deployment::Request::fromModelConfig( config ).withAllowedDevices( Device::Cuda( 0 ) );

            if ( !context )
                request.withAutomaticContextLength( Deployment::Request::kContextStep, kLong );

            const auto planned = ModelType::planDeployment( weights_, request );

            if ( !planned )
                throw std::runtime_error( std::format( "the plan was refused: {}", planned.error().toString() ) );

            const Deployment::Plan plan = planned->best();

            std::cout << std::format( "[ Qwen 4 Q4_0 split ] {} KV cache, {}: context {}, chunk {}, {} experts a layer, "
                "{:.2f} GiB pinned\n", kv_cache == KvCacheCompression::FP8 ? "FP8" : "BF16", context ? "fixed" : "automatic",
                plan.contextLength(), plan.prefillChunkRows(), *plan.expertsOnDevice(),
                plan.footprint().totalHostBytes() / double( 1ull << 30 ) ) << std::flush;

            return plan;
        };

        const auto bf16 = planOf( KvCacheCompression::None, std::nullopt );
        const auto fp8 = planOf( KvCacheCompression::FP8, std::nullopt );

        // With no ceiling named, the model's own, the same one: the memory past it goes to experts and the chunk.
        Qwen4ModelConfig unbounded_config( kLong );
        unbounded_config.withWeightQuantization( WeightQuantization::Q4_0 );
        unbounded_config.withKvCacheCompression( KvCacheCompression::FP8 );

        auto unbounded = Deployment::Request::fromModelConfig( unbounded_config ).withAllowedDevices( Device::Cuda( 0 ) );
        unbounded.withAutomaticContextLength();

        const auto planned = ModelType::planDeployment( weights_, unbounded );

        ASSERT_TRUE( planned.has_value() ) << planned.error().toString();
        EXPECT_EQ( planned->best().contextLength(), fp8.contextLength() );
        EXPECT_EQ( planned->best().prefillChunkRows(), fp8.prefillChunkRows() );
        EXPECT_EQ( *planned->best().expertsOnDevice(), *fp8.expertsOnDevice() );

        EXPECT_GE( fp8.contextLength(), bf16.contextLength() );

        const auto fp8_at_the_same_context = planOf( KvCacheCompression::FP8, bf16.contextLength() );

        EXPECT_TRUE( *fp8_at_the_same_context.expertsOnDevice() > *bf16.expertsOnDevice()
            || fp8_at_the_same_context.prefillChunkRows() > bf16.prefillChunkRows() );
    }

    // Planning asks the system and takes nothing: this program holds as much pinned memory after as before, so models can be
    // listed beside one that is loading, and the same request is the same plan each time.
    TEST_F( Qwen4ParityCudaTests, SplitExperts_Q4_0_PlanningPinsNothing )
    {
        using ModelType = Qwen4Model<DeviceType::Cuda, P>;
        using Clock = std::chrono::steady_clock;

        const auto planned = [&]( KvCacheCompression kv_cache )
        {
            Qwen4ModelConfig config( 65536 );
            config.withWeightQuantization( WeightQuantization::Q4_0 );
            config.withKvCacheCompression( kv_cache );

            const auto start = Clock::now();
            const auto plans = ModelType::planDeployment( weights_,
                Deployment::Request::fromModelConfig( config ).withAllowedDevices( Device::Cuda( 0 ) ).withAutomaticContextLength() );
            const double seconds = std::chrono::duration<double>( Clock::now() - start ).count();

            if ( !plans )
                throw std::runtime_error( std::format( "the plan was refused: {}", plans.error().toString() ) );

            const Deployment::Plan plan = plans->best();

            std::cout << std::format( "[ Qwen 4 Q4_0 split ] {} KV cache: planned in {:.3f} s, {} with {} experts a layer, needs "
                "{:.2f} GiB left to pin of {:.2f}\n", kv_cache == KvCacheCompression::FP8 ? "FP8" : "BF16", seconds,
                plan.contextLength(), *plan.expertsOnDevice(),
                PinnableHostMemoryInfo::required( plan.pinnedHostBlocks() ) / double( 1ull << 30 ),
                plan.reading().pinnable_host.available_bytes / double( 1ull << 30 ) ) << std::flush;

            return plan;
        };

        const Deployment::Plan first = planned( KvCacheCompression::FP8 );
        planned( KvCacheCompression::None );
        const Deployment::Plan again = planned( KvCacheCompression::FP8 );

        // Other programs use this memory too, a window opening among them.
        EXPECT_NEAR( static_cast<double>( again.reading().pinnable_host.available_bytes ),
            static_cast<double>( first.reading().pinnable_host.available_bytes ), 128.0 * ( 1 << 20 ) );
        EXPECT_NEAR( static_cast<double>( again.contextLength() ), static_cast<double>( first.contextLength() ),
            2.0 * Deployment::Request::kContextStep );
        EXPECT_EQ( again.prefillChunkRows(), first.prefillChunkRows() );
    }

    TEST_F( Qwen4ParityCudaTests, SplitExperts_Q4_0_WholeModelTopTokenIsFp32s )
    {
        using ModelType = Qwen4Model<DeviceType::Cuda, P>;
        using Clock = std::chrono::steady_clock;

        constexpr dim_t kContext = 2048;

        WeightsReader reference( reference_ );
        WeightsReader truth( truth_ );

        const auto prompt_values = reference.readTensorBlob<CpuMemoryResource>( "prompt_ids" );
        std::vector<std::int32_t> prompt( prompt_values.sizeBytes() / sizeof( std::int32_t ) );
        std::memcpy( prompt.data(), prompt_values.data(), prompt_values.sizeBytes() );

        ASSERT_LT( static_cast<dim_t>( prompt.size() ), kContext );

        Qwen4ModelConfig config( kContext );
        config.withWeightQuantization( WeightQuantization::Q4_0 );

        const auto plan_start = Clock::now();
        const auto plans = ModelType::planDeployment( weights_,
            Deployment::Request::fromModelConfig( config ).withAllowedDevices( Device::Cuda( 0 ) ) );

        ASSERT_TRUE( plans.has_value() ) << "the plan was refused";
        ASSERT_TRUE( plans->best().expertsOnDevice().has_value() );

        const auto& plan = plans->best();
        const dim_t on_device = *plan.expertsOnDevice();
        const double plan_seconds = std::chrono::duration<double>( Clock::now() - plan_start ).count();

        // Before the load, so a load that fails still says what was planned.
        std::cout << std::format( "[ Qwen 4 Q4_0 split ] {} of 256 experts a layer on the device; planned device {:.2f} GiB "
            "(activations {:.2f} GiB), host {:.2f} GiB; plan {:.1f} s\n",
            on_device, plan.footprint().totalDeviceBytes() / 1073741824.0, plan.footprint().device_state_bytes / 1073741824.0,
            plan.footprint().host_parameter_bytes / 1073741824.0, plan_seconds ) << std::flush;

        const auto load_start = Clock::now();
        auto model = ModelType::load( weights_, plan );
        const double load_seconds = std::chrono::duration<double>( Clock::now() - load_start ).count();

        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        cudaMemGetInfo( &free_bytes, &total_bytes );

        std::cout << std::format( "[ Qwen 4 Q4_0 split ] device free after load {:.2f} of {:.2f} GiB; load {:.1f} s\n",
            free_bytes / 1073741824.0, total_bytes / 1073741824.0, load_seconds ) << std::flush;

        EXPECT_GT( on_device, 0 ) << "the card holds none of the experts";
        EXPECT_LT( on_device, 256 ) << "the bank is not split";

        const dim_t V = static_cast<dim_t>( readVector( truth, "logits_last" ).size() );

        using Fp32Logits = Tensor<TensorDataType::FP32, CudaDeviceMemoryResource>;
        using Bf16Logits = Tensor<TensorDataType::BF16, CudaDeviceMemoryResource>;

        std::vector<float> last_row;

        const std::size_t observed = model->observe( "*.lm_head", ComputePassMask::inference(),
            [&]( std::string_view, ComputePass, std::string_view stage, const ITensor& value )
            {
                if ( stage != "output" || !last_row.empty() )
                    return;

                cudaDeviceSynchronize();

                std::vector<float> values;

                if ( const auto* fp32 = dynamic_cast<const Fp32Logits*>( &value ) )
                {
                    auto host = toHost<TensorDataType::FP32>( *fp32 );
                    values.assign( host.data(), host.data() + host.size() );
                }
                else if ( const auto* bf16 = dynamic_cast<const Bf16Logits*>( &value ) )
                {
                    auto host = toHost<TensorDataType::FP32>( *bf16 );
                    values.assign( host.data(), host.data() + host.size() );
                }

                if ( values.size() >= static_cast<std::size_t>( V ) )
                    last_row.assign( values.end() - V, values.end() );
            } );

        ASSERT_EQ( observed, 1u ) << "the head was not selected";

        GenerateParams params;
        params.max_new_tokens = 1;
        params.sampling.temperature = 0.0f;

        std::vector<std::int32_t> reply;
        const auto prefill_start = Clock::now();
        ( void )model->generate( prompt, [&]( std::int32_t token ) { reply.push_back( token ); }, params );
        const double prefill_seconds = std::chrono::duration<double>( Clock::now() - prefill_start ).count();

        model->stopObserving();

        ASSERT_EQ( reply.size(), 1u );
        ASSERT_EQ( last_row.size(), static_cast<std::size_t>( V ) ) << "no logits row was observed";

        const auto exact_logits = readVector( truth, "logits_last" );
        const auto exact_top = argmax( exact_logits.data(), exact_logits.size() );
        const double logits_error = relativeError( last_row.data(), exact_logits );
        const double hf_logits_error = relativeError( readVector( reference, "logits_last" ).data(), exact_logits );

        std::cout << std::format( "[ Qwen 4 Q4_0 split ] {} prompt tokens in {:.2f} s; logits against FP32: mila Q4_0 {:.3e}, "
            "hf BF16 {:.3e}; top token {} (FP32 {})\n",
            prompt.size(), prefill_seconds, logits_error, hf_logits_error, reply[ 0 ], exact_top ) << std::flush;

        EXPECT_EQ( reply[ 0 ], exact_top );
        EXPECT_EQ( argmax( last_row.data(), last_row.size() ), exact_top );
    }

    // The same plan, generating: a greedy reply of kReplyTokens, its decode replayed, then the same reply with every step
    // called. Replay must survive its self-check on the 35B (DecodeGraph.md) and change no token. The reply's ids are
    // printed for reading with the checkpoint's tokenizer; its decode rate is reported, not bounded.
    void Qwen4ParityCudaTests::keepsGenerating( KvCacheCompression kv_cache )
    {
        using ModelType = Qwen4Model<DeviceType::Cuda, P>;
        using Clock = std::chrono::steady_clock;

        constexpr dim_t kContext = 2048;
        constexpr int kReplyTokens = 64;

        WeightsReader reference( reference_ );

        const auto prompt_values = reference.readTensorBlob<CpuMemoryResource>( "prompt_ids" );
        std::vector<std::int32_t> prompt( prompt_values.sizeBytes() / sizeof( std::int32_t ) );
        std::memcpy( prompt.data(), prompt_values.data(), prompt_values.sizeBytes() );

        Qwen4ModelConfig config( kContext );
        config.withWeightQuantization( WeightQuantization::Q4_0 );
        config.withKvCacheCompression( kv_cache );

        const auto plans = ModelType::planDeployment( weights_,
            Deployment::Request::fromModelConfig( config ).withAllowedDevices( Device::Cuda( 0 ) ) );

        ASSERT_TRUE( plans.has_value() ) << "the plan was refused";

        auto model = ModelType::load( weights_, plans->best() );

        ASSERT_TRUE( model->isDecodeReplayed() ) << "replay is not on after load";

        GenerateParams params;
        params.max_new_tokens = kReplyTokens;
        params.sampling.temperature = 0.0f;

        struct Run
        {
            std::vector<std::int32_t> tokens;
            double first_token_seconds{ 0.0 };
            double decode_seconds{ 0.0 };
        };

        auto run = [&]
        {
            Run result;
            Clock::time_point first;

            const auto start = Clock::now();
            ( void )model->generate( prompt, [&]( std::int32_t token )
                {
                    if ( result.tokens.empty() )
                        first = Clock::now();

                    result.tokens.push_back( token );
                }, params );
            const auto end = Clock::now();

            result.first_token_seconds = std::chrono::duration<double>( first - start ).count();
            result.decode_seconds = std::chrono::duration<double>( end - first ).count();

            return result;
        };

        auto rate = [&]( const Run& r )
        {
            return r.tokens.size() > 1 ? static_cast<double>( r.tokens.size() - 1 ) / r.decode_seconds : 0.0;
        };

        const Run replayed = run();
        const bool replay_survived = model->isDecodeReplayed();

        model->setDecodeReplay( false );
        const Run called = run();

        std::string ids;

        for ( const auto token : replayed.tokens )
            ids += std::format( "{} ", token );

        std::cout << std::format( "[ Qwen 4 Q4_0 split ] reply ids: {}\n", ids );
        std::cout << std::format( "[ Qwen 4 Q4_0 split ] replayed: {} tokens, first after {:.2f} s, decode {:.2f} tokens/s; "
            "called: {} tokens, decode {:.2f} tokens/s; replay {}\n",
            replayed.tokens.size(), replayed.first_token_seconds, rate( replayed ), called.tokens.size(), rate( called ),
            replay_survived ? "kept" : "TURNED OFF" ) << std::flush;

        EXPECT_TRUE( replay_survived ) << "the replay self-check turned replay off";
        EXPECT_GT( replayed.tokens.size(), 1u ) << "the reply stopped at its first token";
        EXPECT_EQ( replayed.tokens, called.tokens ) << "replay changed the reply";
    }

    TEST_F( Qwen4ParityCudaTests, SplitExperts_Q4_0_KeepsGenerating )
    {
        keepsGenerating( KvCacheCompression::None );
    }

    TEST_F( Qwen4ParityCudaTests, SplitExperts_Q4_0_Fp8KvCache_KeepsGenerating )
    {
        keepsGenerating( KvCacheCompression::FP8 );
    }

    // The same plan reusing a prompt prefix past the indexer's budget, so every full-attention layer selects, and ending
    // inside one of its blocks. Each path is compared with a reference that prefills the same chunks without the detour,
    // so the replies are equal token for token:
    //   - a reply decoded past the prefix, the conversation saved, another prefilled in its place and the first restored,
    //     then a prompt that extends the prefix but not the reply: the return to the saved position, carried in the state;
    //   - the conversation saved after a reply and restored after another, then a prompt extending every token it held.
    // A path that fell back to prefilling the whole prompt would also be equal, so each must take its first token in
    // under half the time the whole prefix takes.
    void Qwen4ParityCudaTests::returnsToASavedPromptAndASavedConversation( KvCacheCompression kv_cache )
    {
        using ModelType = Qwen4Model<DeviceType::Cuda, P>;
        using Clock = std::chrono::steady_clock;

        constexpr dim_t kContext = 3072;
        constexpr std::size_t kPrefix = 2134;
        constexpr std::size_t kOther = 300;
        constexpr int kReplyTokens = 24;

        WeightsReader reference( reference_ );

        const auto prompt_values = reference.readTensorBlob<CpuMemoryResource>( "prompt_ids" );
        std::vector<std::int32_t> base( prompt_values.sizeBytes() / sizeof( std::int32_t ) );
        std::memcpy( base.data(), prompt_values.data(), prompt_values.sizeBytes() );

        const auto repeated = [&]( std::size_t length, std::size_t shift )
        {
            std::vector<std::int32_t> tokens;

            for ( std::size_t i = 0; i < length; ++i )
                tokens.push_back( base[ ( i + shift ) % base.size() ] );

            return tokens;
        };

        const auto extended = [&]( std::vector<std::int32_t> head )
        {
            head.insert( head.end(), base.rbegin(), base.rend() );

            return head;
        };

        const auto prefix = repeated( kPrefix, 0 );
        const auto prompt = extended( prefix );
        const auto other = repeated( kOther, 7 );

        Qwen4ModelConfig config( kContext );
        config.withWeightQuantization( WeightQuantization::Q4_0 );
        config.withKvCacheCompression( kv_cache );

        const auto plans = ModelType::planDeployment( weights_,
            Deployment::Request::fromModelConfig( config ).withAllowedDevices( Device::Cuda( 0 ) ) );

        ASSERT_TRUE( plans.has_value() ) << "the plan was refused";

        const dim_t budget = Qwen4Config::fromModelSettings( WeightsReader( weights_ ).getModelSettings() ).getIndexerBudget();
        ASSERT_GT( static_cast<dim_t>( kPrefix ), budget + 3 ) << "the prefix does not reach the indexer's selection";
        ASSERT_NE( kPrefix % 4, 0u ) << "the prefix ends on a block boundary";

        auto model = ModelType::load( weights_, plans->best() );

        GenerateParams params;
        params.max_new_tokens = kReplyTokens;
        params.sampling.temperature = 0.0f;

        GenerateParams prefill_only = params;
        prefill_only.max_new_tokens = 1;

        GenerateParams another_conversation = params;
        another_conversation.max_new_tokens = 4;
        another_conversation.reuse_kv_prefix = false;

        struct Reply
        {
            std::vector<std::int32_t> tokens;
            double first_token_seconds{ 0.0 };
        };

        const auto generate = [&]( const std::vector<std::int32_t>& tokens, const GenerateParams& with )
        {
            Reply reply;
            const auto start = Clock::now();

            ( void )model->generate( tokens, [&]( std::int32_t token )
                {
                    if ( reply.tokens.empty() )
                        reply.first_token_seconds = std::chrono::duration<double>( Clock::now() - start ).count();

                    reply.tokens.push_back( token );
                }, with );

            return reply;
        };

        // ---- The return to the saved prompt, through a saved conversation -------
        const Reply prefix_alone = generate( prefix, prefill_only );
        const Reply expected = generate( prompt, params );

        ( void )generate( prefix, params );

        ModelState saved_prompt;
        model->saveState( saved_prompt );
        ( void )generate( other, another_conversation );
        model->restoreState( saved_prompt );

        const Reply returned = generate( prompt, params );

        // ---- The continuation of a restored conversation ------------------------
        ModelState held;
        model->saveState( held );

        const auto continued_prompt = extended( held.cached_tokens );

        ( void )generate( other, another_conversation );
        model->restoreState( held );

        const Reply continued = generate( continued_prompt, params );

        // The held state rebuilt through the same chunks: the prefix, then the prompt from it.
        ( void )generate( prefix, prefill_only );
        const Reply returned_again = generate( prompt, params );
        const Reply continued_expected = generate( continued_prompt, params );

        std::cout << std::format( "[ Qwen 4 Q4_0 split ] prefix {} tokens, first token after {:.2f} s; return to it {:.2f} s; "
            "continued conversation {:.2f} s (held {} tokens); replay {}\n",
            prefix.size(), prefix_alone.first_token_seconds, returned.first_token_seconds, continued.first_token_seconds,
            held.cached_tokens.size(), model->isDecodeReplayed() ? "kept" : "TURNED OFF" ) << std::flush;

        EXPECT_GT( held.cached_tokens.size(), prompt.size() );
        EXPECT_EQ( returned_again.tokens, returned.tokens ) << "a greedy reply to the same prompt changed";

        EXPECT_EQ( returned.tokens, expected.tokens ) << "the return to the saved prompt changed the reply";
        EXPECT_LT( returned.first_token_seconds, prefix_alone.first_token_seconds / 2 ) << "the prompt was prefilled whole";

        EXPECT_EQ( continued.tokens, continued_expected.tokens ) << "the restored conversation changed the reply";
        EXPECT_LT( continued.first_token_seconds, prefix_alone.first_token_seconds / 2 ) << "the prompt was prefilled whole";

        EXPECT_TRUE( model->isDecodeReplayed() ) << "the replay self-check turned replay off";
    }

    TEST_F( Qwen4ParityCudaTests, SplitExperts_Q4_0_ReturnsToASavedPromptAndASavedConversation )
    {
        returnsToASavedPromptAndASavedConversation( KvCacheCompression::None );
    }

    TEST_F( Qwen4ParityCudaTests, SplitExperts_Q4_0_Fp8KvCache_ReturnsToASavedPromptAndASavedConversation )
    {
        returnsToASavedPromptAndASavedConversation( KvCacheCompression::FP8 );
    }
}
