/**
 * @file Qwen4.FeedForward.Cuda.cpp
 * @brief Qwen4FeedForward<DeviceType::Cuda, {FP32, BF16}>: its Qwen 4 reference gate at every layer, and one decode step
 * under replay.
 *
 * The gate (Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md phase C, step 4) reads the tiny reference produced by
 * Lib/Tools/Converters/Qwen4/hf_qwen4_tiny_reference.py --variant moe: what each layer's feed-forward read (the gated
 * residual's `mlp_residual.mixed`) and what it returned (`mlp`), at both prefill chunks and every decode step, with the
 * weights from the checkpoint the reference wrote. Each test skips when its input is absent.
 */

#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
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

        // The tiny reference: hidden 256, 4 layers, 8 experts of width 64 with 2 chosen, a shared expert of width 64.
        constexpr dim_t kModelDim = 256;
        constexpr dim_t kLayers = 4;
        constexpr dim_t kWidestStep = 13;

        struct Step
        {
            std::string name;
            dim_t length;
        };

        std::vector<Step> captureSteps()
        {
            std::vector<Step> steps{ { "prefill0", 13 }, { "prefill1", 11 } };

            for ( int t = 0; t < 8; ++t )
            {
                steps.push_back( { "decode" + std::to_string( t ), 1 } );
            }

            return steps;
        }

        // FP32 against FP32: summation order and exp() differ. BF16 rounds the input, the weights, the routing weights
        // and every intermediate to 8 bits of mantissa. The outputs are small (largest 0.12, mean about 0.02), so BF16's
        // absolute term is 3e-3, not the 3e-2 of the stream-sized tests: measured 2026-12-20, the worst BF16 error is
        // 6.8e-4 and the mildest mutant (the shared gate stuck at one half) 2.9e-2.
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
            static constexpr float absolute = 3e-3f;
            static constexpr float relative = 3e-2f;
            static constexpr const char* name = "Bf16";
        };

        using FeedForwardPrecisions = ::testing::Types<Fp32Precision, Bf16Precision>;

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

        fs::path weightsPath()
        {
            return captureDirectory() / "weights_fp32.safetensors";
        }

        /// The feed-forward's geometry; nothing else of the network is read by it.
        Qwen4Config tinyFeedForwardConfig()
        {
            return Qwen4Config( kModelDim, kLayers ).withMixtureOfExperts( 8, 2, 64, 64 );
        }

        // Round to nearest even, as torch's .to( bfloat16 ) does.
        std::uint16_t toBf16( float value )
        {
            const std::uint32_t bits = std::bit_cast<std::uint32_t>( value );
            const std::uint32_t rounding = 0x7FFFu + ( ( bits >> 16 ) & 1u );

            return static_cast<std::uint16_t>( ( bits + rounding ) >> 16 );
        }
    }

    template<typename TPrecisionTag>
    class Qwen4FeedForwardCudaTests : public ::testing::Test
    {
    protected:
        static constexpr TensorDataType P = TPrecisionTag::value;

        using FeedForwardType = Qwen4FeedForward<DeviceType::Cuda, P>;
        using DeviceTensor = Tensor<P, CudaDeviceMemoryResource>;

        void SetUp() override
        {
            if ( getDeviceCount( DeviceType::Cuda ) == 0 )
            {
                GTEST_SKIP() << "No CUDA device available";
            }

            if ( !fs::exists( capturePath() ) || !fs::exists( weightsPath() ) )
            {
                GTEST_SKIP() << "Qwen 4 tiny reference not present at: " << capturePath().string();
            }

            context_ = createExecutionContext( Device::Cuda( 0 ) );
            capture_ = std::make_unique<Serialization::WeightsReader>( capturePath() );
            weights_ = std::make_unique<Serialization::WeightsReader>( weightsPath() );
        }

        HostFp32 captured( const std::string& name )
        {
            const auto blob = capture_->readTensorBlob<CpuMemoryResource>( name );
            HostFp32 tensor( Device::Cpu(), blob.getMetadata().shape );
            std::memcpy( tensor.data(), blob.data(), blob.sizeBytes() );

            return tensor;
        }

        std::vector<float> checkpointValues( const std::string& name )
        {
            const auto blob = weights_->readTensorBlob<CpuMemoryResource>( name );
            const auto* values = static_cast<const float*>( static_cast<const void*>( blob.data() ) );

            return std::vector<float>( values, values + blob.sizeBytes() / sizeof( float ) );
        }

        /// FP32 values into a named parameter at the component's precision.
        void loadValues( Component<DeviceType::Cuda, P>& target, const std::string& parameter,
            const std::vector<float>& values, const shape_t& shape )
        {
            if constexpr ( P == TensorDataType::BF16 )
            {
                std::vector<std::uint16_t> bits( values.size() );
                std::ranges::transform( values, bits.begin(), toBf16 );

                const std::size_t bytes = bits.size() * sizeof( std::uint16_t );
                Serialization::TensorMetadata meta{ TensorDataType::BF16, shape, bytes };
                Serialization::TensorBlobView blob( meta, bits.data(), bytes );

                target.loadParameter( parameter, blob );
            }
            else
            {
                const std::size_t bytes = values.size() * sizeof( float );
                Serialization::TensorMetadata meta{ TensorDataType::FP32, shape, bytes };
                Serialization::TensorBlobView blob( meta, values.data(), bytes );

                target.loadParameter( parameter, blob );
            }

            target.synchronize();
        }

        /// Layer @p layer's feed-forward, built for the widest capture step, every weight from the checkpoint.
        std::unique_ptr<FeedForwardType> loaded( dim_t layer )
        {
            auto ffn = std::make_unique<FeedForwardType>( "ffn", tinyFeedForwardConfig(), Device::Cuda( 0 ) );
            ffn->build( BuildContext( shape_t{ 1, kWidestStep, kModelDim }, RuntimeMode::Inference, false ) );

            const std::string source = std::format( "model.layers.{}.mlp.", layer );

            loadValues( *ffn->findComponent( "ffn.router.proj" ), "weight",
                checkpointValues( source + "gate.weight" ), shape_t{ 8, kModelDim } );
            loadValues( *ffn->findComponent( "ffn.experts" ), "gate_up_proj",
                checkpointValues( source + "experts.gate_up_proj" ), shape_t{ 8, 128, kModelDim } );
            loadValues( *ffn->findComponent( "ffn.experts" ), "down_proj",
                checkpointValues( source + "experts.down_proj" ), shape_t{ 8, kModelDim, 64 } );

            // The converter's fc_gate_up: gate_proj's rows, then up_proj's.
            auto gate_up = checkpointValues( source + "shared_expert.gate_proj.weight" );
            const auto up = checkpointValues( source + "shared_expert.up_proj.weight" );
            gate_up.insert( gate_up.end(), up.begin(), up.end() );

            loadValues( *ffn->findComponent( "ffn.shared.fc_gate_up" ), "weight", gate_up, shape_t{ 128, kModelDim } );
            loadValues( *ffn->findComponent( "ffn.shared.fc_down" ), "weight",
                checkpointValues( source + "shared_expert.down_proj.weight" ), shape_t{ kModelDim, 64 } );
            loadValues( *ffn->findComponent( "ffn.shared_gate" ), "weight",
                checkpointValues( source + "shared_expert_gate.weight" ), shape_t{ 1, kModelDim } );

            return ffn;
        }

        DeviceTensor toDevice( const HostFp32& host, dim_t length )
        {
            DeviceTensor device( Device::Cuda( 0 ), shape_t{ 1, length, kModelDim } );
            copy( host.view( shape_t{ 1, length, kModelDim } ), device, context_.get() );
            context_->synchronize();

            return device;
        }

        // The component computes on its own stream, so the device is drained before the copy reads its output.
        HostFp32 toFloat( const DeviceTensor& device )
        {
            cudaDeviceSynchronize();

            auto host = toHost<TensorDataType::FP32>( device, context_.get() );
            context_->synchronize();

            return host;
        }

        /// Largest error as a multiple of the tolerance; at most 1 passes.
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

    TYPED_TEST_SUITE( Qwen4FeedForwardCudaTests, FeedForwardPrecisions, PrecisionNames );

    // ====================================================================
    // A. Construction
    // ====================================================================

    TYPED_TEST( Qwen4FeedForwardCudaTests, Construct_HasTheConvertersChildren )
    {
        typename TestFixture::FeedForwardType ffn( "ffn", tinyFeedForwardConfig(), Device::Cuda( 0 ) );

        EXPECT_EQ( ffn.getType(), ComponentType::MixtureOfExperts );

        for ( const char* child : { "ffn.router", "ffn.router.proj", "ffn.experts", "ffn.shared", "ffn.shared.fc_gate_up",
                                    "ffn.shared.fc_down", "ffn.shared_gate" } )
        {
            EXPECT_NE( ffn.findComponent( child ), nullptr ) << child;
        }
    }

    // Qwen's router is the bare chain: a norm or learned scale there would be a weight the checkpoint does not have.
    TYPED_TEST( Qwen4FeedForwardCudaTests, Construct_RouterIsTheBareChain )
    {
        typename TestFixture::FeedForwardType ffn( "ffn", tinyFeedForwardConfig(), Device::Cuda( 0 ) );

        EXPECT_THROW( (void)ffn.findComponent( "ffn.router.norm" ), std::out_of_range );
    }

    // ====================================================================
    // B. The Qwen 4 reference gate
    // ====================================================================

    // Every layer's output against the capture at both prefill chunks and every decode step. The feed-forward holds no
    // state across steps, so each step stands alone.
    TYPED_TEST( Qwen4FeedForwardCudaTests, EveryLayerAndStepMatchesTheCapture )
    {
        double worst = 0.0;
        std::string worst_at;

        for ( dim_t layer = 0; layer < kLayers; ++layer )
        {
            auto ffn = this->loaded( layer );

            for ( const auto& step : captureSteps() )
            {
                const std::string prefix = std::format( "{}.layer{}.", step.name, layer );
                const auto input = this->toDevice( this->captured( prefix + "mlp_residual.mixed" ), step.length );
                const auto expected = this->captured( prefix + "mlp" );

                const auto actual = this->toFloat( ffn->forward( input ) );
                const double error = this->worstToleranceMultiple( actual, expected );

                if ( error > worst )
                {
                    worst = error;
                    worst_at = prefix;
                }
            }
        }

        std::cout << std::format( "[ {} ] worst error {:.3f} x tolerance at {}\n", TypeParam::name, worst, worst_at );
        EXPECT_LE( worst, 1.0 ) << worst_at;
    }

    // ====================================================================
    // C. Decode under replay
    // ====================================================================

    // One decode step is recorded as a graph and replayed for every later capture token, each written into the same
    // input buffer. A step that read a host value, or froze a per-token launch argument, would diverge from a twin
    // that is called every time.
    TYPED_TEST( Qwen4FeedForwardCudaTests, ReplayedDecodeEqualsCalledDecode )
    {
        const dim_t layer = 3;
        auto called = this->loaded( layer );
        auto replayed = this->loaded( layer );
        const auto steps = captureSteps();

        // The prefill chunks and the first decode step on both settle the views, which are host work.
        for ( size_t i = 0; i < 3; ++i )
        {
            const auto input = this->toDevice(
                this->captured( std::format( "{}.layer{}.mlp_residual.mixed", steps[ i ].name, layer ) ), steps[ i ].length );

            (void)called->forward( input );
            (void)replayed->forward( input );
        }

        auto* cuda_context = dynamic_cast<CudaExecutionContext*>( replayed->getExecutionContext() );
        ASSERT_NE( cuda_context, nullptr );
        cudaStream_t stream = cuda_context->getStream();

        typename TestFixture::DeviceTensor input( Device::Cuda( 0 ), shape_t{ 1, 1, kModelDim } );

        auto writeInput = [&]( const Step& step ) {
            copy( this->captured( std::format( "{}.layer{}.mlp_residual.mixed", step.name, layer ) )
                      .view( shape_t{ 1, 1, kModelDim } ),
                input, replayed->getExecutionContext() );
            replayed->getExecutionContext()->synchronize();
        };

        writeInput( steps[ 3 ] );
        replayed->synchronize();

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graph_exec = nullptr;

        ASSERT_EQ( cudaStreamBeginCapture( stream, cudaStreamCaptureModeThreadLocal ), cudaSuccess );
        const auto* replayed_output = &replayed->forward( input );
        ASSERT_EQ( cudaStreamEndCapture( stream, &graph ), cudaSuccess );
        ASSERT_EQ( cudaGraphInstantiate( &graph_exec, graph, 0 ), cudaSuccess );

        for ( size_t i = 3; i < steps.size(); ++i )
        {
            const auto& step = steps[ i ];

            if ( i > 3 )
            {
                writeInput( step );
            }

            ASSERT_EQ( cudaGraphLaunch( graph_exec, stream ), cudaSuccess );
            ASSERT_EQ( cudaStreamSynchronize( stream ), cudaSuccess );

            const auto called_input = this->toDevice(
                this->captured( std::format( "{}.layer{}.mlp_residual.mixed", step.name, layer ) ), 1 );
            const auto expected = this->toFloat( called->forward( called_input ) );
            const auto actual = this->toFloat( *replayed_output );

            EXPECT_EQ( std::memcmp( actual.data(), expected.data(), static_cast<size_t>( expected.size() ) * sizeof( float ) ), 0 )
                << step.name;
        }

        cudaGraphExecDestroy( graph_exec );
        cudaGraphDestroy( graph );
    }
}
