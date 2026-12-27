/**
 * @file PerLayerEmbedding.Cuda.cpp
 * @brief PerLayerEmbedding<DeviceType::Cuda, {FP32, BF16}>: its Qwen 4 reference gate, its n-gram table read from an FP8
 * file, and its decode under replay.
 *
 * The gate (Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md phase B; Specifications/Dnn/Models/Qwen4/Qwen4.md section 9, Phase 2) reads the tiny
 * reference produced by Lib/Tools/Converters/Qwen4/hf_qwen4_tiny_reference.py --variant moe: the stream entering
 * layer index 1 and the per-layer embedding's output, at both prefill chunks and every decode step. The file-table
 * tests read the table file Lib/Tools/Converters/Qwen4/convert_weights.py writes from the same checkpoint. Each skips
 * when its input is absent.
 */

#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

import Mila;
import Compute.CudaExecutionContext;

namespace Mila::Tests::Dnn::Components::Embeddings
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;

    namespace
    {
        namespace fs = std::filesystem;

        using HostFp32 = Tensor<TensorDataType::FP32, CpuMemoryResource>;
        using HostInt32 = Tensor<TensorDataType::INT32, CpuMemoryResource>;
        using DeviceInt32 = Tensor<TensorDataType::INT32, CudaDeviceMemoryResource>;

        // The tiny reference: hidden 256, 4 streams, n-gram size 3 with 8 heads per order into 256 features, a
        // kernel-4 convolution, EOS id 5, the per-layer embedding before layer index 1.
        constexpr dim_t kModelDim = 256;
        constexpr dim_t kStreams = 4;
        constexpr dim_t kStreamWidth = kModelDim * kStreams;
        constexpr dim_t kNgramSize = 3;
        constexpr dim_t kHeadsPerNgram = 8;
        constexpr dim_t kEmbeddingDim = 256;
        constexpr dim_t kConvKernel = 4;
        constexpr int64_t kEos = 5;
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

            for ( dim_t t = 24; t < 32; ++t )
            {
                steps.push_back( { "decode" + std::to_string( t - 24 ), t, 1 } );
            }

            return steps;
        }

        // FP32 against FP32: summation order, exp() and the order of the residual sum differ. BF16 rounds the stream,
        // the weights and every intermediate to 8 bits of mantissa.
        struct Fp32Precision
        {
            static constexpr TensorDataType value = TensorDataType::FP32;
            static constexpr float absolute = 1e-5f;
            static constexpr float relative = 1e-5f;
            static constexpr const char* name = "Fp32";
        };

        struct Bf16Precision
        {
            static constexpr TensorDataType value = TensorDataType::BF16;
            static constexpr float absolute = 3e-2f;
            static constexpr float relative = 3e-2f;
            static constexpr const char* name = "Bf16";
        };

        using PerLayerEmbeddingPrecisions = ::testing::Types<Fp32Precision, Bf16Precision>;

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

        fs::path tableFilePath()
        {
            return captureDirectory() / "ngram_table.tf_layer_1.safetensors";
        }

        std::map<std::string, std::string> readConstants( const fs::path& path )
        {
            std::map<std::string, std::string> values;
            std::ifstream file( path );
            std::string line;

            while ( std::getline( file, line ) )
            {
                const auto equals = line.find( '=' );

                if ( equals != std::string::npos )
                {
                    values[ line.substr( 0, equals ) ] = line.substr( equals + 1 );
                }
            }

            return values;
        }

        PerLayerEmbeddingConfig captureConfig()
        {
            auto constants = readConstants( captureDirectory() / "qwen4_tiny_moe_ngram_constants.txt" );

            auto ngram = NgramEmbeddingConfig( kNgramSize, kHeadsPerNgram, kEmbeddingDim, kEos )
                .withHashConstants(
                    NgramEmbeddingConfig::splitIntegers( constants.at( "layer1.multipliers" ) ),
                    NgramEmbeddingConfig::splitIntegers( constants.at( "layer1.head_vocab_sizes" ) ),
                    NgramEmbeddingConfig::splitIntegers( constants.at( "layer1.head_offsets" ) ),
                    static_cast<dim_t>( std::stoll( constants.at( "layer1.table_rows" ) ) ) );

            return PerLayerEmbeddingConfig( kModelDim, kStreams, ngram, kConvKernel ).withEpsilon( 1e-6f );
        }

        /// FP8 E4M3 (the fn variant: no infinities, one NaN pattern) to float, exactly.
        float decodeE4M3( std::uint8_t byte )
        {
            const int sign = byte >> 7;
            const int exponent = ( byte >> 3 ) & 0xF;
            const int mantissa = byte & 0x7;

            if ( exponent == 0xF && mantissa == 0x7 )
            {
                return std::nanf( "" );
            }

            const float magnitude = exponent == 0
                ? std::ldexp( static_cast<float>( mantissa ) / 8.0f, -6 )
                : std::ldexp( 1.0f + static_cast<float>( mantissa ) / 8.0f, exponent - 7 );

            return sign ? -magnitude : magnitude;
        }

        /// The table file's rows, dequantized on the host: what the device computes from them, in FP32.
        HostFp32 dequantizedTable( const fs::path& file )
        {
            Serialization::WeightsReader reader( file );

            const auto weight = reader.readTensorBlob<CpuMemoryResource>( "weight" );
            const auto scale_blob = reader.readTensorBlob<CpuMemoryResource>( "weight_scale" );

            float scale = 0.0f;
            std::memcpy( &scale, scale_blob.data(), sizeof( float ) );

            HostFp32 table( Device::Cpu(), weight.getMetadata().shape );
            const auto* bytes = static_cast<const std::uint8_t*>( static_cast<const void*>( weight.data() ) );

            for ( dim_t i = 0; i < table.size(); ++i )
            {
                table.data()[ i ] = decodeE4M3( bytes[ i ] ) * scale;
            }

            return table;
        }
    }

    template<typename TPrecisionTag>
    class PerLayerEmbeddingCudaTests : public ::testing::Test
    {
    protected:
        static constexpr TensorDataType P = TPrecisionTag::value;

        using DeviceEmbeddingType = PerLayerEmbedding<DeviceType::Cuda, P>;
        using FileEmbeddingType = PerLayerEmbedding<DeviceType::Cuda, P, EmbeddingTableResidency::File>;
        using DeviceTensor = Tensor<P, CudaDeviceMemoryResource>;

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

        HostFp32 captured( const std::string& name )
        {
            const auto blob = capture_->readTensorBlob<CpuMemoryResource>( name );
            HostFp32 tensor( Device::Cpu(), blob.getMetadata().shape );
            std::memcpy( tensor.data(), blob.data(), blob.sizeBytes() );

            return tensor;
        }

        /// The capture's FP32 values into a parameter of any shape holding as many, converted to the precision.
        void loadInto( Component<DeviceType::Cuda, P>& child, const HostFp32& values )
        {
            auto* parameter = static_cast<DeviceTensor*>( child.getParameters().at( 0 ) );

            ASSERT_EQ( parameter->size(), values.size() ) << child.getName();

            HostFp32 shaped( Device::Cpu(), parameter->shape() );
            std::memcpy( shaped.data(), values.data(), static_cast<size_t>( values.size() ) * sizeof( float ) );

            copy( shaped, *parameter, context_.get() );
            context_->synchronize();
        }

        HostFp32 weight( const std::string& source )
        {
            const auto blob = weights_->readTensorBlob<CpuMemoryResource>( "model.layers.1.ple." + source );
            HostFp32 tensor( Device::Cpu(), blob.getMetadata().shape );
            std::memcpy( tensor.data(), blob.data(), blob.sizeBytes() );

            return tensor;
        }

        /// Built for the widest capture step, every weight but the table loaded from the capture.
        template<typename TEmbedding>
        std::unique_ptr<TEmbedding> loaded()
        {
            auto embedding = std::make_unique<TEmbedding>( "ple", captureConfig(), Device::Cuda( 0 ) );
            embedding->build( BuildContext( shape_t{ 1, kWidestStep, kStreamWidth }, RuntimeMode::Inference, false ) );

            const std::pair<const char*, const char*> children[] = {
                { "ple.fc_key_proj", "key_proj.weight" }, { "ple.fc_value_proj", "value_proj.weight" },
                { "ple.norm_key", "norm_key.weight" }, { "ple.norm_query", "norm_query.weight" },
                { "ple.norm_conv", "norm_conv.weight" }, { "ple.conv", "conv1d.weight" } };

            for ( const auto& [child, source] : children )
            {
                loadInto( *embedding->findComponent( child ), weight( source ) );
            }

            return embedding;
        }

        void loadTable( DeviceEmbeddingType& embedding, const HostFp32& table )
        {
            loadInto( embedding.ngram(), table );
        }

        DeviceTensor toDevice( const HostFp32& host )
        {
            DeviceTensor device( Device::Cuda( 0 ), host.shape() );
            copy( host, device, context_.get() );
            context_->synchronize();

            return device;
        }

        DeviceInt32 idTensor( const int32_t* ids, dim_t count )
        {
            HostInt32 host( Device::Cpu(), shape_t{ 1, count } );
            std::memcpy( host.data(), ids, static_cast<size_t>( count ) * sizeof( int32_t ) );

            DeviceInt32 device( Device::Cuda( 0 ), host.shape() );
            copy( host, device, context_.get() );
            context_->synchronize();

            return device;
        }

        /// The step's stream entering layer index 1, as [1, T, n * H].
        DeviceTensor streamOf( const Step& step )
        {
            auto stream = captured( step.name + ".layer1.input" );

            return toDevice( stream.view( shape_t{ 1, step.length, kStreamWidth } ) );
        }

        // The component computes on its own stream, so the device is drained before the copy reads its output.
        HostFp32 toFloat( const DeviceTensor& device )
        {
            cudaDeviceSynchronize();

            auto host = toHost<TensorDataType::FP32>( device, context_.get() );
            context_->synchronize();

            return host;
        }

        /// Run every capture step through @p embedding, collecting the outputs.
        template<typename TEmbedding>
        std::vector<HostFp32> runCaptureSteps( TEmbedding& embedding )
        {
            const auto token_blob = capture_->readTensorBlob<CpuMemoryResource>( "tokens" );
            const auto* tokens = static_cast<const int32_t*>( static_cast<const void*>( token_blob.data() ) );

            std::vector<HostFp32> outputs;

            for ( const auto& step : captureSteps() )
            {
                auto ids = idTensor( tokens + step.first, step.length );
                auto stream = streamOf( step );

                if ( step.length > 1 )
                {
                    outputs.push_back( toFloat( embedding.prefill( stream, ids, step.first ) ) );
                }
                else
                {
                    embedding.prepareDecode( ids );
                    outputs.push_back( toFloat( embedding.decode( stream, ids, step.first ) ) );
                }
            }

            return outputs;
        }

        // One decode step is recorded as a graph and replayed for every later capture token, each written into the same
        // input buffers. prepareDecode() runs outside the recording, as a network's decode prepares it. A step that read a
        // host value, or froze a per-token launch argument, would diverge from a twin that calls decode every time.
        template<typename TEmbedding>
        void replayedDecodeEqualsCalledDecode( std::unique_ptr<TEmbedding> called, std::unique_ptr<TEmbedding> replayed )
        {
            const auto token_blob = capture_->readTensorBlob<CpuMemoryResource>( "tokens" );
            const auto* tokens = static_cast<const int32_t*>( static_cast<const void*>( token_blob.data() ) );
            const auto steps = captureSteps();

            // Both prefill chunks and the first decode step are called on both: the first decode primes the state and
            // settles the views, which are host work.
            for ( size_t i = 0; i < 3; ++i )
            {
                const auto& step = steps[ i ];
                auto ids = idTensor( tokens + step.first, step.length );
                auto stream = streamOf( step );

                for ( auto* embedding : { called.get(), replayed.get() } )
                {
                    if ( step.length > 1 )
                    {
                        (void)embedding->prefill( stream, ids, step.first );
                    }
                    else
                    {
                        embedding->prepareDecode( ids );
                        (void)embedding->decode( stream, ids, step.first );
                    }
                }
            }

            auto* cuda_context = dynamic_cast<CudaExecutionContext*>( replayed->getExecutionContext() );
            ASSERT_NE( cuda_context, nullptr );
            cudaStream_t stream = cuda_context->getStream();

            DeviceInt32 input_ids( Device::Cuda( 0 ), shape_t{ 1, 1 } );
            DeviceTensor input_stream( Device::Cuda( 0 ), shape_t{ 1, 1, kStreamWidth } );

            auto writeInputs = [&]( const Step& step ) {
                HostInt32 host_token( Device::Cpu(), shape_t{ 1, 1 } );
                host_token.data()[ 0 ] = tokens[ step.first ];

                copy( host_token, input_ids, replayed->getExecutionContext() );
                copy( captured( step.name + ".layer1.input" ).view( shape_t{ 1, 1, kStreamWidth } ), input_stream,
                    replayed->getExecutionContext() );
                replayed->getExecutionContext()->synchronize();
            };

            writeInputs( steps[ 3 ] );
            replayed->prepareDecode( input_ids );
            replayed->synchronize();

            cudaGraph_t graph = nullptr;
            cudaGraphExec_t graph_exec = nullptr;

            ASSERT_EQ( cudaStreamBeginCapture( stream, cudaStreamCaptureModeThreadLocal ), cudaSuccess );
            const DeviceTensor* replayed_output = &replayed->decode( input_stream, input_ids, steps[ 3 ].first );
            ASSERT_EQ( cudaStreamEndCapture( stream, &graph ), cudaSuccess );
            ASSERT_EQ( cudaGraphInstantiate( &graph_exec, graph, 0 ), cudaSuccess );

            for ( size_t i = 3; i < steps.size(); ++i )
            {
                const auto& step = steps[ i ];

                if ( i > 3 )
                {
                    writeInputs( step );
                    replayed->prepareDecode( input_ids );
                }

                ASSERT_EQ( cudaGraphLaunch( graph_exec, stream ), cudaSuccess );

                auto ids = idTensor( tokens + step.first, step.length );
                auto called_stream = streamOf( step );

                called->prepareDecode( ids );
                const auto expected = toFloat( called->decode( called_stream, ids, step.first ) );
                const auto actual = toFloat( *replayed_output );

                EXPECT_EQ( std::memcmp( actual.data(), expected.data(), static_cast<size_t>( expected.size() ) * sizeof( float ) ), 0 )
                    << step.name;
            }

            cudaGraphExecDestroy( graph_exec );
            cudaGraphDestroy( graph );
        }

        /// Largest error beyond tolerance, as a multiple of the tolerance; at most 1 passes.
        static double worstToleranceMultiple( const HostFp32& actual, const HostFp32& expected )
        {
            double worst = 0.0;

            for ( dim_t i = 0; i < expected.size(); ++i )
            {
                const double allowed = TPrecisionTag::absolute + TPrecisionTag::relative * std::fabs( expected.data()[ i ] );
                worst = std::max( worst, std::fabs( actual.data()[ i ] - expected.data()[ i ] ) / allowed );
            }

            return worst;
        }

        std::unique_ptr<IExecutionContext> context_;
        std::unique_ptr<Serialization::WeightsReader> capture_;
        std::unique_ptr<Serialization::WeightsReader> weights_;
    };

    TYPED_TEST_SUITE( PerLayerEmbeddingCudaTests, PerLayerEmbeddingPrecisions, PrecisionNames );

    // ====================================================================
    // A. Construction
    // ====================================================================

    TYPED_TEST( PerLayerEmbeddingCudaTests, Construct_HasTheConvertersChildren )
    {
        typename TestFixture::DeviceEmbeddingType embedding( "ple", captureConfig(), Device::Cuda( 0 ) );

        EXPECT_EQ( embedding.getType(), ComponentType::PerLayerEmbedding );

        for ( const char* child : { "ple.ngram", "ple.fc_key_proj", "ple.fc_value_proj", "ple.norm_key", "ple.norm_query",
                                    "ple.norm_conv", "ple.conv" } )
        {
            EXPECT_NE( embedding.findComponent( child ), nullptr ) << child;
        }
    }

    TYPED_TEST( PerLayerEmbeddingCudaTests, Build_RefusesAStreamOfTheWrongWidth )
    {
        typename TestFixture::DeviceEmbeddingType embedding( "ple", captureConfig(), Device::Cuda( 0 ) );

        EXPECT_THROW( embedding.build( BuildContext( shape_t{ 1, 4, kModelDim }, RuntimeMode::Inference, false ) ),
            std::invalid_argument );
    }

    TYPED_TEST( PerLayerEmbeddingCudaTests, FileTable_PrefillBeforeMapTableIsRefused )
    {
        auto embedding = this->template loaded<typename TestFixture::FileEmbeddingType>();
        const int32_t tokens[] = { 2, 3 };
        auto ids = this->idTensor( tokens, 2 );
        typename TestFixture::DeviceTensor stream( Device::Cuda( 0 ), shape_t{ 1, 2, kStreamWidth } );

        EXPECT_THROW( (void)embedding->prefill( stream, ids, 0 ), std::logic_error );
    }

    // ====================================================================
    // B. The Qwen 4 reference gate
    // ====================================================================

    // The stream leaving the embedding is the stream entering it plus the captured output, at both prefill chunks and
    // every decode step: the n-gram history and the convolution's rows carry across all of them.
    TYPED_TEST( PerLayerEmbeddingCudaTests, EveryStepMatchesTheCapture )
    {
        auto embedding = this->template loaded<typename TestFixture::DeviceEmbeddingType>();
        this->loadTable( *embedding, this->captured( "weights.layer1.ple.ngram_table" ) );

        const auto outputs = this->runCaptureSteps( *embedding );
        const auto steps = captureSteps();

        double worst = 0.0;
        std::string worst_at;

        for ( size_t i = 0; i < steps.size(); ++i )
        {
            auto expected = this->captured( steps[ i ].name + ".layer1.input" );
            const auto added = this->captured( steps[ i ].name + ".layer1.ple.output" );

            for ( dim_t j = 0; j < expected.size(); ++j )
            {
                expected.data()[ j ] += added.data()[ j ];
            }

            const double error = this->worstToleranceMultiple( outputs[ i ], expected );

            EXPECT_LE( error, 1.0 ) << steps[ i ].name;

            if ( error > worst )
            {
                worst = error;
                worst_at = steps[ i ].name;
            }
        }

        std::cout << "[ PerLayerEmbedding CUDA " << TypeParam::name << " gate ] worst error " << worst << " x tolerance, at "
            << worst_at << std::endl;
    }

    // ====================================================================
    // C. The n-gram table read from its FP8 file
    // ====================================================================

    // The file's rows dequantized on the device equal the same values held on the device as a table: every step, bit
    // for bit. What the file changes is where the rows are read from, not what is computed.
    TYPED_TEST( PerLayerEmbeddingCudaTests, FileTable_EqualsTheSameTableOnTheDevice )
    {
        if ( !fs::exists( tableFilePath() ) )
        {
            GTEST_SKIP() << "the converter's n-gram table file is not present at: " << tableFilePath().string();
        }

        auto on_device = this->template loaded<typename TestFixture::DeviceEmbeddingType>();
        this->loadTable( *on_device, dequantizedTable( tableFilePath() ) );

        auto from_file = this->template loaded<typename TestFixture::FileEmbeddingType>();
        from_file->mapTable( tableFilePath() );

        const auto expected = this->runCaptureSteps( *on_device );
        const auto actual = this->runCaptureSteps( *from_file );
        const auto steps = captureSteps();

        for ( size_t i = 0; i < steps.size(); ++i )
        {
            ASSERT_EQ( actual[ i ].size(), expected[ i ].size() );
            EXPECT_EQ( std::memcmp( actual[ i ].data(), expected[ i ].data(), static_cast<size_t>( expected[ i ].size() ) * sizeof( float ) ), 0 )
                << steps[ i ].name;
        }
    }

    // ====================================================================
    // D. Decode under replay (DecodeGraph.md)
    // ====================================================================

    TYPED_TEST( PerLayerEmbeddingCudaTests, ReplayedDecodeEqualsCalledDecode )
    {
        const auto table = this->captured( "weights.layer1.ple.ngram_table" );

        auto called = this->template loaded<typename TestFixture::DeviceEmbeddingType>();
        auto replayed = this->template loaded<typename TestFixture::DeviceEmbeddingType>();
        this->loadTable( *called, table );
        this->loadTable( *replayed, table );

        this->replayedDecodeEqualsCalledDecode( std::move( called ), std::move( replayed ) );
    }

    TYPED_TEST( PerLayerEmbeddingCudaTests, FileTable_ReplayedDecodeEqualsCalledDecode )
    {
        if ( !fs::exists( tableFilePath() ) )
        {
            GTEST_SKIP() << "the converter's n-gram table file is not present at: " << tableFilePath().string();
        }

        auto called = this->template loaded<typename TestFixture::FileEmbeddingType>();
        auto replayed = this->template loaded<typename TestFixture::FileEmbeddingType>();
        called->mapTable( tableFilePath() );
        replayed->mapTable( tableFilePath() );

        this->replayedDecodeEqualsCalledDecode( std::move( called ), std::move( replayed ) );
    }
}
