/**
 * @file Linear.Cuda.cpp
 * @brief Concrete-component tests for Linear<DeviceType::Cuda, {FP32, BF16}>.
 *
 * See Specifications/Tests/Testing.md. Unlike
 * Gelu (single CUDA precision), the CUDA LinearOp supports BOTH FP32 and BF16 in
 * the unquantized path, so this is the reference instance of the precision-sweep
 * mechanism the methodology describes: a TYPED_TEST runs the same bodies over
 * each supported precision via ::testing::Types, with the only per-precision
 * variation -- tolerance and the read-as-float accessor -- isolated in a small
 * traits tag. The supported-precision list (LinearPrecisions) is the single point
 * of change: add a CUDA precision to the OperationTraits and to that list, and the
 * suite re-runs for it.
 *
 * Compiled only under MILA_ENABLE_CUDA (the Lib/Tests/CMakeLists.txt CUDA block), so
 * no #ifdef. CUDA may still be absent at runtime; SetUp() skips if no device.
 *
 * Dimensions are realistic (not toy): the batch GEMM path goes through cuBLASLt,
 * whose heuristic finds no algorithm for tiny dimensions, so the forward/backward
 * tests use feature sizes a real layer would. The decode path (outer_size == 1)
 * uses the matvec kernel and needs no cuBLASLt -- it is covered separately as the
 * prefill->decode build-context regime.
 *
 * Numeric strategy: deterministic weights/bias/input are uploaded with element
 * conversion to the device precision, then read back to float so the host
 * reference sees exactly the (precision-rounded) values the kernel consumed. Only
 * the GEMM accumulation precision then differs, which the per-precision tolerance
 * accommodates. Base-contract behavior is covered once in Core/Component.cpp.
 */

#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <format>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

import Mila;
// The serialization blob types (TensorMetadata / TensorBlobView) are not re-exported
// through the Mila umbrella, so import that module directly (clang requires it; MSVC
// did not). The weight-quant policies used to need this too and no longer do --
// Mila.ixx exports them.
import Serialization.Tensor;

namespace Mila::Tests::Dnn::Components::Linear
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;

    namespace
    {
        // Realistic feature sizes — cuBLASLt has no algorithm for toy GEMM dims.
        constexpr int64_t kInFeatures = 64;
        constexpr int64_t kOutFeatures = 32;

        // Deterministic, bounded parameter values (kept small so BF16 rounding of a
        // 64-wide dot product stays well within the per-precision tolerance).
        float weightValue( int64_t out_index, int64_t in_index )
        {
            const int64_t h = ( out_index * 13 + in_index * 7 ) % 17;

            return 0.1f * ( static_cast<float>( h ) - 8.0f ) / 17.0f;
        }

        float biasValue( int64_t out_index )
        {
            return 0.1f * ( static_cast<float>( out_index % 5 ) - 2.0f ) / 5.0f;
        }

        // Host reference: Y = X * W^T + B. W is [out, in], X is [batch, in].
        void referenceForward(
            const float* X, const float* W, const float* B,
            int64_t batch, int64_t in_features, int64_t out_features,
            std::vector<float>& Y )
        {
            Y.assign( static_cast<size_t>( batch * out_features ), 0.0f );

            for ( int64_t b = 0; b < batch; ++b )
            {
                for ( int64_t o = 0; o < out_features; ++o )
                {
                    double acc = B ? static_cast<double>( B[ o ] ) : 0.0;

                    for ( int64_t i = 0; i < in_features; ++i )
                    {
                        acc += static_cast<double>( X[ b * in_features + i ] ) *
                            static_cast<double>( W[ o * in_features + i ] );
                    }

                    Y[ b * out_features + o ] = static_cast<float>( acc );
                }
            }
        }

        // -- Per-precision traits tags -------------------------------------
        // value: the device precision. atol/rtol: the comparison budget. name:
        // the TYPED_TEST instance suffix (LinearCudaTests/Bf16 rather than /1).

        struct Fp32Precision
        {
            static constexpr TensorDataType value = TensorDataType::FP32;
            static constexpr float forward_atol = 1e-3f;
            static constexpr float forward_rtol = 1e-4f;
            static constexpr float backward_atol = 1e-2f;
            static constexpr float backward_rtol = 1e-3f;
            static constexpr const char* name = "Fp32";
        };

        struct Bf16Precision
        {
            static constexpr TensorDataType value = TensorDataType::BF16;
            static constexpr float forward_atol = 5e-2f;
            static constexpr float forward_rtol = 5e-2f;
            static constexpr float backward_atol = 1.5e-1f;
            static constexpr float backward_rtol = 1e-1f;
            static constexpr const char* name = "Bf16";
        };

        using LinearPrecisions = ::testing::Types<Fp32Precision, Bf16Precision>;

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
    class LinearCudaTests : public ::testing::Test
    {
    protected:
        static constexpr TensorDataType P = TPrecisionTag::value;

        using LinearType = Mila::Dnn::Linear<DeviceType::Cuda, P>;
        using DeviceTensor = Tensor<P, CudaDeviceMemoryResource>;
        using HostFp32 = Tensor<TensorDataType::FP32, CpuMemoryResource>;

        static_assert( LinearType::getDeviceType() == DeviceType::Cuda );
        static_assert( LinearType::getPrecision() == P );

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

        std::unique_ptr<LinearType> builtLinear(
            const shape_t& shape, bool has_bias, RuntimeMode mode )
        {
            LinearConfig config( kInFeatures, kOutFeatures );
            config.withBias( has_bias );

            auto linear = std::make_unique<LinearType>( "linear", config, Device::Cuda( 0 ) );
            linear->build( BuildContext( shape, mode, false ) );

            return linear;
        }

        // Upload deterministic known weights/bias (FP32 host -> device precision).
        void setKnownParameters( LinearType& linear, bool has_bias )
        {
            auto params = linear.getParameters();

            HostFp32 host_weight( Device::Cpu(), shape_t{ kOutFeatures, kInFeatures } );
            for ( int64_t o = 0; o < kOutFeatures; ++o )
            {
                for ( int64_t i = 0; i < kInFeatures; ++i )
                {
                    host_weight.data()[ o * kInFeatures + i ] = weightValue( o, i );
                }
            }
            copy( host_weight, *static_cast<DeviceTensor*>( params[ 0 ] ), cuda_context_.get() );

            if ( has_bias )
            {
                HostFp32 host_bias( Device::Cpu(), shape_t{ kOutFeatures } );
                for ( int64_t o = 0; o < kOutFeatures; ++o )
                {
                    host_bias.data()[ o ] = biasValue( o );
                }
                copy( host_bias, *static_cast<DeviceTensor*>( params[ 1 ] ), cuda_context_.get() );
            }

            cuda_context_->synchronize();
        }

        HostFp32 spreadHost( const shape_t& shape )
        {
            HostFp32 host( Device::Cpu(), shape );

            for ( dim_t i = 0; i < host.size(); ++i )
            {
                host.data()[ i ] = static_cast<float>( i ) / host.size() * 2.0f - 1.0f;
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

        std::unique_ptr<IExecutionContext> cuda_context_;
    };

    TYPED_TEST_SUITE( LinearCudaTests, LinearPrecisions, PrecisionNames );

    // ====================================================================
    // A. Construction
    // ====================================================================

    TYPED_TEST( LinearCudaTests, Construct_StandaloneSucceeds )
    {
        LinearConfig config( kInFeatures, kOutFeatures );
        typename TestFixture::LinearType linear( "linear", config, Device::Cuda( 0 ) );

        EXPECT_EQ( linear.getDeviceId().type, DeviceType::Cuda );
        EXPECT_TRUE( linear.hasBias() );
    }

    // ====================================================================
    // E. Forward (numeric vs reference) — prefill (batch GEMM via cuBLASLt)
    // ====================================================================

    TYPED_TEST( LinearCudaTests, Forward_MatchesReference )
    {
        // Re-enabled 2026-06-17: the non-quantized cuBLASLt batch GEMM
        // CUBLAS_STATUS_NOT_SUPPORTED was root-caused to the bias epilogue (not the
        // NT row-major layout) and fixed 2026-06-16 by adding bias post-GEMM. The
        // decode (matvec) oracle is covered by Forward_DecodeMatchesReference.
        const shape_t shape{ 2, 4, kInFeatures };

        auto linear = this->builtLinear( shape, true, RuntimeMode::Inference );
        this->setKnownParameters( *linear, true );

        auto host_in = this->spreadHost( shape );
        auto device_in = this->toDevice( host_in );

        auto& device_out = linear->forward( device_in );
        linear->synchronize();

        auto out = this->toFloat( device_out );

        // Read back the precision-rounded values the kernel actually consumed.
        auto params = linear->getParameters();
        auto weight = this->toFloat( *static_cast<typename TestFixture::DeviceTensor*>( params[ 0 ] ) );
        auto bias = this->toFloat( *static_cast<typename TestFixture::DeviceTensor*>( params[ 1 ] ) );
        auto in = this->toFloat( device_in );

        const int64_t batch = 2 * 4;
        std::vector<float> expected;
        referenceForward( in.data(), weight.data(), bias.data(), batch, kInFeatures, kOutFeatures, expected );

        ASSERT_EQ( out.size(), expected.size() );

        for ( dim_t i = 0; i < out.size(); ++i )
        {
            const float tolerance = TypeParam::forward_atol + TypeParam::forward_rtol * std::fabs( expected[ i ] );

            EXPECT_NEAR( out.data()[ i ], expected[ i ], tolerance )
                << "forward mismatch at index " << i;
        }
    }

    TYPED_TEST( LinearCudaTests, Forward_AddsEachFeaturesBiasToEveryRow )
    {
        // Wider than the bias kernel's block of 256 and no multiple of it.
        constexpr dim_t kWideFeatures = 700;
        const shape_t shape{ 2, 37, kInFeatures };

        using LinearType = typename TestFixture::LinearType;
        using DeviceTensor = typename TestFixture::DeviceTensor;
        using HostFp32 = typename TestFixture::HostFp32;

        HostFp32 host_weight( Device::Cpu(), shape_t{ kWideFeatures, kInFeatures } );
        HostFp32 host_bias( Device::Cpu(), shape_t{ kWideFeatures } );

        for ( dim_t o = 0; o < kWideFeatures; ++o )
        {
            for ( dim_t i = 0; i < kInFeatures; ++i )
            {
                host_weight.data()[ o * kInFeatures + i ] = weightValue( o % kOutFeatures, i );
            }

            // Integers below 256 are exact in BF16, and no two neighbours are alike.
            host_bias.data()[ o ] = static_cast<float>( o * 37 % 251 - 125 );
        }

        auto device_in = this->toDevice( this->spreadHost( shape ) );

        const auto outputOf = [&]( bool has_bias )
        {
            LinearConfig config( kInFeatures, kWideFeatures );
            config.withBias( has_bias );

            LinearType linear( "linear", config, Device::Cuda( 0 ) );
            linear.build( BuildContext( shape, RuntimeMode::Inference, false ) );
            copy( host_weight, *static_cast<DeviceTensor*>( linear.getParameters()[ 0 ] ), this->cuda_context_.get() );

            if ( has_bias )
            {
                copy( host_bias, *static_cast<DeviceTensor*>( linear.getParameters()[ 1 ] ), this->cuda_context_.get() );
            }

            this->cuda_context_->synchronize();

            const auto& output = linear.forward( device_in );
            linear.synchronize();

            return this->toFloat( output );
        };

        const auto without = outputOf( false );
        const auto with = outputOf( true );

        ASSERT_EQ( with.size(), 2 * 37 * kWideFeatures );

        // One rounding to the output's precision, and nothing else, separates the two.
        const float rounding = TestFixture::LinearType::getPrecision() == TensorDataType::BF16 ? 0x1p-8f : 0x1p-23f;

        for ( dim_t i = 0; i < with.size(); ++i )
        {
            const float expected = without.data()[ i ] + host_bias.data()[ i % kWideFeatures ];

            ASSERT_NEAR( with.data()[ i ], expected, rounding * std::fabs( expected ) )
                << "row " << i / kWideFeatures << ", feature " << i % kWideFeatures;
        }
    }

    // ====================================================================
    // E/D. Forward decode regime — build prefill shape, forward outer_size == 1
    //      (matvec path, no cuBLASLt). The build-context prefill->decode axis.
    // ====================================================================

    TYPED_TEST( LinearCudaTests, Forward_DecodeMatchesReference )
    {
        // Built for a multi-token prefill shape...
        const shape_t prefill_shape{ 1, 4, kInFeatures };
        auto linear = this->builtLinear( prefill_shape, true, RuntimeMode::Inference );
        this->setKnownParameters( *linear, true );

        // ...then driven with a single-token decode shape.
        const shape_t decode_shape{ 1, 1, kInFeatures };
        auto host_in = this->spreadHost( decode_shape );
        auto device_in = this->toDevice( host_in );

        auto& device_out = linear->forward( device_in );
        linear->synchronize();

        auto out = this->toFloat( device_out );

        ASSERT_EQ( out.shape(), ( shape_t{ 1, 1, kOutFeatures } ) );

        auto params = linear->getParameters();
        auto weight = this->toFloat( *static_cast<typename TestFixture::DeviceTensor*>( params[ 0 ] ) );
        auto bias = this->toFloat( *static_cast<typename TestFixture::DeviceTensor*>( params[ 1 ] ) );
        auto in = this->toFloat( device_in );

        std::vector<float> expected;
        referenceForward( in.data(), weight.data(), bias.data(), 1, kInFeatures, kOutFeatures, expected );

        ASSERT_EQ( out.size(), expected.size() );

        for ( dim_t i = 0; i < out.size(); ++i )
        {
            const float tolerance = TypeParam::forward_atol + TypeParam::forward_rtol * std::fabs( expected[ i ] );

            EXPECT_NEAR( out.data()[ i ], expected[ i ], tolerance )
                << "decode mismatch at index " << i;
        }
    }

    // ====================================================================
    // F. Backward (numeric vs analytic gradient)
    // ====================================================================

    TYPED_TEST( LinearCudaTests, Backward_MatchesReferenceGradients )
    {
        // Re-enabled 2026-06-17: backward shares the non-quantized cuBLASLt plans with
        // the batch forward; the CUBLAS_STATUS_NOT_SUPPORTED was the bias epilogue,
        // fixed 2026-06-16 (backward plans carry no bias epilogue, so once forward
        // builds, use_cublaslt_ stays true).
        const shape_t input_shape{ 2, 4, kInFeatures };
        const shape_t output_shape{ 2, 4, kOutFeatures };

        auto linear = this->builtLinear( input_shape, true, RuntimeMode::Training );
        this->setKnownParameters( *linear, true );

        auto host_in = this->spreadHost( input_shape );
        auto device_in = this->toDevice( host_in );

        typename TestFixture::HostFp32 host_grad( Device::Cpu(), output_shape );
        for ( dim_t i = 0; i < host_grad.size(); ++i )
        {
            host_grad.data()[ i ] = 0.01f * static_cast<float>( ( i % 13 ) + 1 );
        }
        auto device_grad = this->toDevice( host_grad );

        linear->forward( device_in );
        auto& device_in_grad = linear->backward( device_in, device_grad );
        linear->synchronize();

        auto input_grad = this->toFloat( device_in_grad );

        // Read back precision-rounded inputs the kernels actually consumed.
        auto params = linear->getParameters();
        auto weight = this->toFloat( *static_cast<typename TestFixture::DeviceTensor*>( params[ 0 ] ) );
        auto in = this->toFloat( device_in );
        auto grad = this->toFloat( device_grad );

        const int64_t batch = 2 * 4;

        // dX[b,i] = sum_o dY[b,o] * W[o,i]
        std::vector<float> expected_dx( static_cast<size_t>( batch * kInFeatures ), 0.0f );
        for ( int64_t b = 0; b < batch; ++b )
        {
            for ( int64_t i = 0; i < kInFeatures; ++i )
            {
                double acc = 0.0;
                for ( int64_t o = 0; o < kOutFeatures; ++o )
                {
                    acc += static_cast<double>( grad.data()[ b * kOutFeatures + o ] ) *
                        static_cast<double>( weight.data()[ o * kInFeatures + i ] );
                }
                expected_dx[ b * kInFeatures + i ] = static_cast<float>( acc );
            }
        }

        ASSERT_EQ( input_grad.size(), expected_dx.size() );

        for ( dim_t i = 0; i < input_grad.size(); ++i )
        {
            const float tolerance = TypeParam::backward_atol + TypeParam::backward_rtol * std::fabs( expected_dx[ i ] );

            EXPECT_NEAR( input_grad.data()[ i ], expected_dx[ i ], tolerance )
                << "input-gradient mismatch at index " << i;
        }

        // dW[o,i] = sum_b dY[b,o] * X[b,i] ; dB[o] = sum_b dY[b,o]
        auto grads = linear->getGradients();
        ASSERT_EQ( grads.size(), 2u );
        auto weight_grad = this->toFloat( *static_cast<typename TestFixture::DeviceTensor*>( grads[ 0 ] ) );
        auto bias_grad = this->toFloat( *static_cast<typename TestFixture::DeviceTensor*>( grads[ 1 ] ) );

        for ( int64_t o = 0; o < kOutFeatures; ++o )
        {
            double db = 0.0;
            for ( int64_t b = 0; b < batch; ++b )
            {
                db += static_cast<double>( grad.data()[ b * kOutFeatures + o ] );
            }
            const float bias_tol = TypeParam::backward_atol + TypeParam::backward_rtol * std::fabs( static_cast<float>( db ) );
            EXPECT_NEAR( bias_grad.data()[ o ], static_cast<float>( db ), bias_tol )
                << "bias-gradient mismatch at o=" << o;

            for ( int64_t i = 0; i < kInFeatures; ++i )
            {
                double dw = 0.0;
                for ( int64_t b = 0; b < batch; ++b )
                {
                    dw += static_cast<double>( grad.data()[ b * kOutFeatures + o ] ) *
                        static_cast<double>( in.data()[ b * kInFeatures + i ] );
                }
                const float weight_tol = TypeParam::backward_atol + TypeParam::backward_rtol * std::fabs( static_cast<float>( dw ) );
                EXPECT_NEAR( weight_grad.data()[ o * kInFeatures + i ], static_cast<float>( dw ), weight_tol )
                    << "weight-gradient mismatch at o=" << o << " i=" << i;
            }
        }
    }

    // ====================================================================
    // G. Parameters & Gradients
    // ====================================================================

    TYPED_TEST( LinearCudaTests, Parameters_CountReflectsBias )
    {
        auto with_bias = this->builtLinear( shape_t{ 2, kInFeatures }, true, RuntimeMode::Inference );
        EXPECT_EQ( with_bias->getParameters().size(), 2u );

        auto without_bias = this->builtLinear( shape_t{ 2, kInFeatures }, false, RuntimeMode::Inference );
        EXPECT_EQ( without_bias->getParameters().size(), 1u );
    }

    TYPED_TEST( LinearCudaTests, Gradients_PresentOnlyForTrainingBuild )
    {
        auto inference = this->builtLinear( shape_t{ 2, kInFeatures }, true, RuntimeMode::Inference );
        EXPECT_TRUE( inference->getGradients().empty() );

        auto training = this->builtLinear( shape_t{ 2, kInFeatures }, true, RuntimeMode::Training );
        EXPECT_EQ( training->getGradients().size(), 2u );
    }

    // ====================================================================
    // G2. Required-memory contract (MemoryFootprint.md section 7, Gate A)
    // ====================================================================

    // The premise the whole footprint mechanism rests on: construction commits no
    // device memory, so a constructed-but-unbuilt graph can be asked what building
    // would cost. Asserted directly so it cannot regress silently -- the lifecycle
    // comment claiming otherwise survived in two files until 2026-08-04.
    TYPED_TEST( LinearCudaTests, Construct_AllocatesNoDeviceMemory )
    {
        LinearConfig config( kInFeatures, kOutFeatures );
        config.withBias( true );

        typename TestFixture::LinearType unbuilt( "linear", config, Device::Cuda( 0 ) );

        const MemoryStats stats = unbuilt.getMemoryStats();

        EXPECT_EQ( stats.totalBytes(), 0u );
    }

    // Gate A: what an unbuilt component predicts must equal what a built one reports.
    // Category-by-category, so a disagreement names parameters, state or gradients
    // rather than handing back a total that is merely wrong.
    TYPED_TEST( LinearCudaTests, RequiredMemory_MatchesBuiltFootprint )
    {
        for ( bool has_bias : { false, true } )
        {
            for ( RuntimeMode mode : { RuntimeMode::Inference, RuntimeMode::Training } )
            {
                LinearConfig config( kInFeatures, kOutFeatures );
                config.withBias( has_bias );

                const shape_t shape{ 2, kInFeatures };
                const BuildContext context = BuildContext( shape, mode, false )
                    .withAllocationGranularity( allocationGranularity( Device::Cuda( 0 ) ) );

                typename TestFixture::LinearType predictor( "linear", config, Device::Cuda( 0 ) );
                const MemoryStats predicted = predictor.getRequiredMemory( context );

                typename TestFixture::LinearType built( "linear", config, Device::Cuda( 0 ) );
                built.build( context );
                const MemoryStats actual = built.getMemoryStats();

                EXPECT_EQ( predicted.device_parameter_bytes, actual.device_parameter_bytes )
                    << "parameters, bias=" << has_bias;
                EXPECT_EQ( predicted.device_state_bytes, actual.device_state_bytes )
                    << "state, bias=" << has_bias;
                EXPECT_EQ( predicted.device_gradient_bytes, actual.device_gradient_bytes )
                    << "gradients, bias=" << has_bias;
                EXPECT_EQ( predicted.device_scratch_bytes, actual.device_scratch_bytes )
                    << "scratch, bias=" << has_bias;
            }
        }
    }

    // A tied lm_head adopting the embedding table. getRequiredMemory must follow
    // getMemoryStats's convention exactly -- both REPORT the installed weight, and the
    // tying composite subtracts it once -- or the two disagree precisely on the largest
    // tensor in the model.
    TYPED_TEST( LinearCudaTests, RequiredMemory_MatchesBuiltFootprintWithInstalledWeight )
    {
        LinearConfig config( kInFeatures, kOutFeatures );
        config.withBias( false );

        const shape_t shape{ 2, kInFeatures };
        const BuildContext context = BuildContext( shape, RuntimeMode::Inference, false )
            .withAllocationGranularity( allocationGranularity( Device::Cuda( 0 ) ) );

        auto shared_weight = std::make_shared<typename TestFixture::DeviceTensor>(
            Device::Cuda( 0 ), shape_t{ kOutFeatures, kInFeatures }, "shared.weight" );

        typename TestFixture::LinearType predictor( "linear", config, Device::Cuda( 0 ) );
        predictor.installSharedWeight( shared_weight );
        const MemoryStats predicted = predictor.getRequiredMemory( context );

        typename TestFixture::LinearType built( "linear", config, Device::Cuda( 0 ) );
        built.installSharedWeight( shared_weight );
        built.build( context );
        const MemoryStats actual = built.getMemoryStats();

        EXPECT_EQ( predicted.device_parameter_bytes, actual.device_parameter_bytes );
        EXPECT_EQ( predicted.device_state_bytes, actual.device_state_bytes );
    }

    // ====================================================================
    // H. Shared weight installation (weight tying — WeightTying.md)
    // ====================================================================

    // installSharedWeight replaces the owned weight with a caller-owned tensor (the
    // tied lm_head sharing the token embedding table). Assert the component exposes the
    // shared tensor as its parameter (pointer identity), reports its bytes (so the
    // owning transformer's tie-aware getMemoryStats can subtract them once), and that
    // forward actually consumes the installed weight.
    TYPED_TEST( LinearCudaTests, InstallSharedWeight_SetsParameterAndMatchesDirectLoad )
    {
        const shape_t shape{ 2, 4, kInFeatures };

        // No bias — the lm_head that motivates this path is unbiased.
        auto linear = this->builtLinear( shape, false, RuntimeMode::Inference );

        auto shared = std::make_shared<typename TestFixture::DeviceTensor>(
            Device::Cuda( 0 ), shape_t{ kOutFeatures, kInFeatures }, "shared.weight" );

        typename TestFixture::HostFp32 host_weight( Device::Cpu(), shape_t{ kOutFeatures, kInFeatures } );
        for ( int64_t o = 0; o < kOutFeatures; ++o )
        {
            for ( int64_t i = 0; i < kInFeatures; ++i )
            {
                host_weight.data()[ o * kInFeatures + i ] = weightValue( o, i );
            }
        }
        copy( host_weight, *shared, this->cuda_context_.get() );
        this->cuda_context_->synchronize();

        linear->installSharedWeight( shared );

        auto params = linear->getParameters();
        ASSERT_EQ( params.size(), 1u );
        EXPECT_EQ( static_cast<typename TestFixture::DeviceTensor*>( params[ 0 ] ), shared.get() );
        EXPECT_EQ( linear->getMemoryStats().device_parameter_bytes, shared->getStorageSize() );

        auto host_in = this->spreadHost( shape );
        auto device_in = this->toDevice( host_in );

        auto& device_out = linear->forward( device_in );
        linear->synchronize();

        auto out = this->toFloat( device_out );

        // Read back the precision-rounded weight the kernel actually consumed.
        auto weight = this->toFloat( *shared );
        auto in = this->toFloat( device_in );

        std::vector<float> expected;
        referenceForward( in.data(), weight.data(), nullptr, 2 * 4, kInFeatures, kOutFeatures, expected );

        ASSERT_EQ( out.size(), expected.size() );

        for ( dim_t i = 0; i < out.size(); ++i )
        {
            const float tolerance = TypeParam::forward_atol + TypeParam::forward_rtol * std::fabs( expected[ i ] );

            EXPECT_NEAR( out.data()[ i ], expected[ i ], tolerance )
                << "shared-weight forward mismatch at index " << i;
        }
    }

    // Tying contract on quantized instantiations (D4 Design B): a quantized weight
    // without scales is always rejected, and so is a codebook policy, whose table and
    // high-bit plane the (weight, scales) overload cannot carry. Per-channel and
    // per-group scales both follow the output rows a tied embedding gathers, so both
    // install (INT6: TokenEmbedding.Int6.Cuda.cpp). Deferred construction (no device)
    // keeps the throw tests GPU-independent: the throw precedes any op or context
    // use, and the arguments are never dereferenced.
    TEST( LinearCudaQuantizedTests, InstallSharedWeight_PerGroupWithoutScales_Throws )
    {
        using QuantizedLinear =
            Mila::Dnn::Linear<DeviceType::Cuda, TensorDataType::BF16, Mila::Dnn::Quant::Weight::PerGroupFp4<128>>;

        LinearConfig config( kInFeatures, kOutFeatures );
        config.withBias( false );
        QuantizedLinear linear( "linear_quantized", config );

        EXPECT_THROW( linear.installSharedWeight( nullptr ), std::logic_error );
    }

    TEST( LinearCudaQuantizedTests, InstallSharedWeight_Codebook_Throws )
    {
        using QuantizedLinear =
            Mila::Dnn::Linear<DeviceType::Cuda, TensorDataType::BF16, Mila::Dnn::Quant::Weight::PerGroupCodebook2<32>>;

        LinearConfig config( kInFeatures, kOutFeatures );
        config.withBias( false );
        QuantizedLinear linear( "linear_quantized", config );

        EXPECT_THROW( linear.installSharedWeight( nullptr, nullptr ), std::logic_error );
    }

    TEST( LinearCudaQuantizedTests, InstallSharedWeight_PerChannelWithoutScales_Throws )
    {
        using QuantizedLinear =
            Mila::Dnn::Linear<DeviceType::Cuda, TensorDataType::BF16, Mila::Dnn::Quant::Weight::PerChannelFp8<>>;

        LinearConfig config( kInFeatures, kOutFeatures );
        config.withBias( false );
        QuantizedLinear linear( "linear_quantized", config );

        EXPECT_THROW( linear.installSharedWeight( nullptr ), std::logic_error );
    }

    // The real D4 wiring end to end: a quantized TokenEmbedding donor produces the
    // FP8 table + per-vocab-row scales via quantize-on-load; a per-channel FP8
    // lm_head that adopts both handles must compute exactly what a head that
    // quantized the same BF16 blob through its own loadParameter computes -- the
    // two paths run the same quantization kernel on the same data, so the outputs
    // are identical, not merely close.
    TEST( LinearCudaQuantizedTests, InstallSharedWeight_PerChannelFp8_MatchesDirectQuantizedLoad )
    {
        using QuantizedLinear =
            Mila::Dnn::Linear<DeviceType::Cuda, TensorDataType::BF16, Mila::Dnn::Quant::Weight::PerChannelFp8<>>;
        using QuantizedEmbedding = Mila::Dnn::TokenEmbedding<
            DeviceType::Cuda, TensorDataType::INT32, TensorDataType::BF16, Mila::Dnn::Quant::Weight::PerChannelFp8<>>;
        using HostFp32 = Tensor<TensorDataType::FP32, CpuMemoryResource>;
        using DeviceBf16 = Tensor<TensorDataType::BF16, CudaDeviceMemoryResource>;

        std::unique_ptr<IExecutionContext> context;
        try
        {
            context = createExecutionContext( Device::Cuda( 0 ) );
        }
        catch ( const std::exception& )
        {
            GTEST_SKIP() << "CUDA device not available";
        }

        // BF16 weight blob shared by all three consumers.
        std::vector<uint16_t> weight_bits( static_cast<size_t>( kOutFeatures * kInFeatures ) );
        for ( int64_t o = 0; o < kOutFeatures; ++o )
        {
            for ( int64_t i = 0; i < kInFeatures; ++i )
            {
                const uint32_t bits = std::bit_cast<uint32_t>( weightValue( o, i ) );
                const uint32_t rounding = 0x7FFF + ( ( bits >> 16 ) & 1 );
                weight_bits[ o * kInFeatures + i ] = static_cast<uint16_t>( ( bits + rounding ) >> 16 );
            }
        }

        const size_t blob_bytes = weight_bits.size() * sizeof( uint16_t );

        // Decode-shaped build (outer_size == 1): the FP8 matvec path the tied
        // lm_head actually runs.
        const shape_t input_shape{ 1, kInFeatures };
        LinearConfig config( kInFeatures, kOutFeatures );
        config.withBias( false );

        // Head A: direct quantize-on-load through its own loadParameter.
        QuantizedLinear direct( "lm_head_direct", config, Device::Cuda( 0 ) );
        direct.build( BuildContext( input_shape, RuntimeMode::Inference, false ) );

        Serialization::TensorMetadata weight_meta{
            TensorDataType::BF16, shape_t{ kOutFeatures, kInFeatures }, blob_bytes };
        Serialization::TensorBlobView weight_blob( weight_meta, weight_bits.data(), blob_bytes );
        direct.loadParameter( "weight", weight_blob );
        context->synchronize();

        // Donor: quantized TokenEmbedding over the same table ([vocab=out, d=in]).
        auto embedding_config = TokenEmbeddingConfig()
            .withVocabSize( static_cast<size_t>( kOutFeatures ) )
            .withEmbeddingDim( static_cast<size_t>( kInFeatures ) );
        QuantizedEmbedding embedding( "token_embedding_fp8", embedding_config, Device::Cuda( 0 ) );
        embedding.build( BuildContext( shape_t{ 1, 2 }, RuntimeMode::Inference, false ) );

        Serialization::TensorBlobView wte_blob( weight_meta, weight_bits.data(), blob_bytes );
        embedding.loadParameter( "wte", wte_blob );
        context->synchronize();

        // Head B: adopts the donor's FP8 table and row scales.
        QuantizedLinear tied( "lm_head_tied", config, Device::Cuda( 0 ) );
        tied.build( BuildContext( input_shape, RuntimeMode::Inference, false ) );
        tied.installSharedWeight( embedding.getWeightTensorShared(), embedding.getWeightScalesTensorShared() );

        // Pointer identity: the tied head exposes the shared table as its parameter.
        auto tied_params = tied.getParameters();
        ASSERT_EQ( tied_params.size(), 1u );
        EXPECT_EQ( tied_params[ 0 ], static_cast<ITensor*>( embedding.getWeightTensorShared().get() ) );

        // Same input through both heads.
        HostFp32 host_input( Device::Cpu(), input_shape );
        for ( int64_t i = 0; i < kInFeatures; ++i )
        {
            host_input.data()[ i ] = 0.5f * weightValue( i % kOutFeatures, i );
        }

        DeviceBf16 device_input( Device::Cuda( 0 ), input_shape );
        copy( host_input, device_input, context.get() );
        context->synchronize();

        auto& direct_out = direct.forward( device_input );
        direct.synchronize();
        auto direct_host = toHost<TensorDataType::FP32>( direct_out, context.get() );
        context->synchronize();

        auto& tied_out = tied.forward( device_input );
        tied.synchronize();
        auto tied_host = toHost<TensorDataType::FP32>( tied_out, context.get() );
        context->synchronize();

        ASSERT_EQ( direct_host.size(), tied_host.size() );

        for ( dim_t i = 0; i < direct_host.size(); ++i )
        {
            EXPECT_EQ( tied_host.data()[ i ], direct_host.data()[ i ] )
                << "tied FP8 head diverged from direct quantized load at index " << i;
        }
    }

    // W4A8-FP8 prefill numerics oracle (Fp8ActivationPrefill.md section 6): the
    // batched prefill forward must match the decode matvec -- an independent, proven
    // FP4 path over the SAME loaded weights -- row for row. Input rows span fifteen
    // decades of magnitude: under this fixture per-TENSOR activation scaling fails
    // (the +98 incoherence -- one outlier row crushes every other row's FP8
    // resolution) while per-TOKEN scaling passes. The comparison budget is per-row,
    // proportional to the row's reference absmax, because FP8 activation error is
    // relative to each token's own scale. The test stays valid with
    // kUseFp8ActivationPrefill=false (BF16 staging GEMM vs matvec, passes with
    // margin), so it does not depend on the toggle state.
    //
    // Budget: 1e-1 * row_absmax. Derived, not guessed -- a bit-faithful CPU model of
    // both paths on this exact fixture (FP4 group quantize, FP4->FP8 upcast with the
    // per-tensor sB, per-token BF16->FP8 activation quantize, FP32 accumulate, BF16
    // epilogue) puts the worst correct-path deviation at 0.061 * row_absmax, spread
    // 2.5x across rows. The original 5e-2 was calibrated against the BF16 staging path
    // (worst 0.0073, a 7x margin) and was never re-derived when W4A8-FP8 shipped ON,
    // where FP8 weights and FP8 activations contribute error in roughly equal shares
    // and neither dominates. 1e-1 keeps ~1.6x headroom over the modelled worst while
    // staying far tighter than any real regression: per-tensor activation scaling,
    // a stale/degenerate sB, and a swapped nibble packing order overshoot it by
    // 10x, 10x and 32x respectively. Anchoring the budget on the row's L1 reference
    // mass instead of its absmax was measured and rejected -- same 2.6x row spread,
    // so it buys nothing for a less obvious quantity.
    TEST( LinearCudaQuantizedTests, Forward_Fp4PrefillMatchesDecodeAcrossTokenMagnitudes )
    {
        using QuantizedLinear =
            Mila::Dnn::Linear<DeviceType::Cuda, TensorDataType::BF16, Mila::Dnn::Quant::Weight::PerGroupFp4<128>>;
        using HostFp32 = Tensor<TensorDataType::FP32, CpuMemoryResource>;
        using DeviceBf16 = Tensor<TensorDataType::BF16, CudaDeviceMemoryResource>;

        // Realistic layer-ish dims: in_features spans four FP4 groups of 128, and
        // both GEMM dims are large enough for the cuBLASLt FP8 heuristic.
        constexpr int64_t kFp8Rows = 16;
        constexpr int64_t kFp8InFeatures = 512;
        constexpr int64_t kFp8OutFeatures = 256;

        std::unique_ptr<IExecutionContext> context;
        try
        {
            context = createExecutionContext( Device::Cuda( 0 ) );
        }
        catch ( const std::exception& )
        {
            GTEST_SKIP() << "CUDA device not available";
        }

        // BF16 weight blob, quantized to FP4 by loadParameter.
        std::vector<uint16_t> weight_bits( static_cast<size_t>( kFp8OutFeatures * kFp8InFeatures ) );
        for ( int64_t o = 0; o < kFp8OutFeatures; ++o )
        {
            for ( int64_t i = 0; i < kFp8InFeatures; ++i )
            {
                const uint32_t bits = std::bit_cast<uint32_t>( weightValue( o, i ) );
                const uint32_t rounding = 0x7FFF + ( ( bits >> 16 ) & 1 );
                weight_bits[ o * kFp8InFeatures + i ] = static_cast<uint16_t>( ( bits + rounding ) >> 16 );
            }
        }

        const size_t blob_bytes = weight_bits.size() * sizeof( uint16_t );

        LinearConfig config( kFp8InFeatures, kFp8OutFeatures );
        config.withBias( false );

        QuantizedLinear linear( "linear_fp4_prefill", config, Device::Cuda( 0 ) );
        linear.build( BuildContext( shape_t{ kFp8Rows, kFp8InFeatures }, RuntimeMode::Inference, false ) );

        Serialization::TensorMetadata weight_meta{
            TensorDataType::BF16, shape_t{ kFp8OutFeatures, kFp8InFeatures }, blob_bytes };
        Serialization::TensorBlobView weight_blob( weight_meta, weight_bits.data(), blob_bytes );
        linear.loadParameter( "weight", weight_blob );
        context->synchronize();

        // Row m carries magnitude 10^(m-8): 1e-8 .. 1e+7 across the batch.
        HostFp32 host_input( Device::Cpu(), shape_t{ kFp8Rows, kFp8InFeatures } );
        for ( int64_t m = 0; m < kFp8Rows; ++m )
        {
            const float row_scale = std::pow( 10.0f, static_cast<float>( m ) - 8.0f );

            for ( int64_t k = 0; k < kFp8InFeatures; ++k )
            {
                const float spread = static_cast<float>( ( m * 31 + k * 17 ) % 257 ) / 128.0f - 1.0f;
                host_input.data()[ m * kFp8InFeatures + k ] = row_scale * spread;
            }
        }

        DeviceBf16 device_input( Device::Cuda( 0 ), shape_t{ kFp8Rows, kFp8InFeatures } );
        copy( host_input, device_input, context.get() );
        context->synchronize();

        // Prefill leg: batched forward (the W4A8-FP8 GEMM when the toggle is on).
        auto& prefill_out = linear.forward( device_input );
        linear.synchronize();
        auto prefill_host = toHost<TensorDataType::FP32>( prefill_out, context.get() );
        context->synchronize();

        // The op reuses its output tensor across forwards -- keep a copy before the
        // decode legs overwrite it.
        std::vector<float> prefill(
            prefill_host.data(), prefill_host.data() + kFp8Rows * kFp8OutFeatures );

        // Decode legs: one matvec forward per row, same op instance, same weights.
        for ( int64_t m = 0; m < kFp8Rows; ++m )
        {
            HostFp32 host_row( Device::Cpu(), shape_t{ 1, kFp8InFeatures } );
            for ( int64_t k = 0; k < kFp8InFeatures; ++k )
            {
                host_row.data()[ k ] = host_input.data()[ m * kFp8InFeatures + k ];
            }

            DeviceBf16 device_row( Device::Cuda( 0 ), shape_t{ 1, kFp8InFeatures } );
            copy( host_row, device_row, context.get() );
            context->synchronize();

            auto& decode_out = linear.forward( device_row );
            linear.synchronize();
            auto decode_host = toHost<TensorDataType::FP32>( decode_out, context.get() );
            context->synchronize();

            float row_absmax = 0.0f;
            for ( int64_t n = 0; n < kFp8OutFeatures; ++n )
            {
                row_absmax = std::max( row_absmax, std::fabs( decode_host.data()[ n ] ) );
            }

            const float tolerance = 1e-1f * row_absmax;

            for ( int64_t n = 0; n < kFp8OutFeatures; ++n )
            {
                EXPECT_NEAR( prefill[ m * kFp8OutFeatures + n ], decode_host.data()[ n ], tolerance )
                    << "prefill/decode mismatch at row " << m << " (magnitude 1e"
                    << ( m - 8 ) << "), column " << n;
            }
        }
    }

    // ====================================================================
    // J. Type identity
    // ====================================================================

    TYPED_TEST( LinearCudaTests, GetType_IsLinear )
    {
        LinearConfig config( kInFeatures, kOutFeatures );
        typename TestFixture::LinearType linear( "linear", config, Device::Cuda( 0 ) );

        EXPECT_EQ( linear.getType(), ComponentType::Linear );
    }

    /**
     * @brief A row count that is not itself a plan bucket must not read past its staging buffer.
     *
     * The W4A8-FP8 prefill path stages its activations into the shared scratch, and the cuBLASLt
     * plan comes from a cache that rounds the row count UP to a bucket. Sizing that staging by the
     * actual row count therefore hands the kernel a buffer shorter than the M it was built for.
     * Measured 2026-08-15: a 300-token prompt at prefill chunk 512 took bucket 512 and read
     * 212 * 3072 bytes past the allocation, surfacing as cudaErrorIllegalAddress at the next
     * deallocate -- a whole model load away from the kernel that caused it.
     *
     * 300 rows against a 512-row build is the measured reproducer, and it is the FIRST forward on
     * a fresh context deliberately: the scratch is grow-only, so a later call inherits slack from
     * an earlier larger one and the overrun lands inside the allocation instead of past it. That
     * slack is why the defect presented as prompt-dependent rather than as a plain shape bug, and
     * it is also this test's limit -- it asserts the fault is gone, where compute-sanitizer
     * asserts the read is gone. Run it under the sanitizer when touching this path.
     */
    TEST( LinearCudaQuantizedTests, Forward_Fp4PrefillRowsBetweenPlanBucketsStayInBounds )
    {
        using QuantizedLinear =
            Mila::Dnn::Linear<DeviceType::Cuda, TensorDataType::BF16, Mila::Dnn::Quant::Weight::PerGroupFp4<128>>;
        using HostFp32 = Tensor<TensorDataType::FP32, CpuMemoryResource>;
        using DeviceBf16 = Tensor<TensorDataType::BF16, CudaDeviceMemoryResource>;

        // The measured geometry. 512 builds the plan cache whose buckets jump 256 -> 512 on Ada
        // (grain 16), and 300 falls in that gap.
        constexpr int64_t kBuiltRows = 512;
        constexpr int64_t kForwardRows = 300;
        constexpr int64_t kInFeatures = 3072;
        constexpr int64_t kOutFeatures = 3072;

        std::unique_ptr<IExecutionContext> context;
        try
        {
            context = createExecutionContext( Device::Cuda( 0 ) );
        }
        catch ( const std::exception& )
        {
            GTEST_SKIP() << "CUDA device not available";
        }

        std::vector<uint16_t> weight_bits( static_cast<size_t>( kOutFeatures * kInFeatures ) );

        for ( int64_t o = 0; o < kOutFeatures; ++o )
        {
            for ( int64_t i = 0; i < kInFeatures; ++i )
            {
                const uint32_t bits = std::bit_cast<uint32_t>( weightValue( o, i ) );
                const uint32_t rounding = 0x7FFF + ( ( bits >> 16 ) & 1 );
                weight_bits[ o * kInFeatures + i ] = static_cast<uint16_t>( ( bits + rounding ) >> 16 );
            }
        }

        const size_t blob_bytes = weight_bits.size() * sizeof( uint16_t );

        LinearConfig config( kInFeatures, kOutFeatures );
        config.withBias( false );

        QuantizedLinear linear( "linear_fp4_bucket_gap", config, Device::Cuda( 0 ) );
        linear.build( BuildContext( shape_t{ kBuiltRows, kInFeatures }, RuntimeMode::Inference, false ) );

        Serialization::TensorMetadata weight_meta{
            TensorDataType::BF16, shape_t{ kOutFeatures, kInFeatures }, blob_bytes };
        Serialization::TensorBlobView weight_blob( weight_meta, weight_bits.data(), blob_bytes );
        linear.loadParameter( "weight", weight_blob );
        context->synchronize();

        HostFp32 host_input( Device::Cpu(), shape_t{ kForwardRows, kInFeatures } );

        for ( int64_t m = 0; m < kForwardRows; ++m )
        {
            for ( int64_t k = 0; k < kInFeatures; ++k )
            {
                host_input.data()[ m * kInFeatures + k ] =
                    static_cast<float>( ( m * 31 + k * 17 ) % 257 ) / 128.0f - 1.0f;
            }
        }

        DeviceBf16 device_input( Device::Cuda( 0 ), shape_t{ kForwardRows, kInFeatures } );
        copy( host_input, device_input, context.get() );
        context->synchronize();

        auto& output = linear.forward( device_input );
        linear.synchronize();

        ASSERT_EQ( cudaGetLastError(), cudaSuccess )
            << "a row count between plan buckets faulted the FP4 prefill GEMM";

        auto host_output = toHost<TensorDataType::FP32>( output, context.get() );
        context->synchronize();

        // The rows the caller asked for must still be real numbers: the padding rows the plan
        // computes are garbage by design, and must not bleed into these.
        int64_t nonfinite = 0;

        for ( int64_t index = 0; index < kForwardRows * kOutFeatures; ++index )
        {
            if ( !std::isfinite( host_output.data()[ index ] ) )
                ++nonfinite;
        }

        EXPECT_EQ( nonfinite, 0 ) << "requested rows must be unaffected by the plan's padding rows";
    }

    // ================================================================
    // Flat safetensors save -- the path the archive cannot serve
    // ================================================================
    //
    // save_() refuses a quantized weight outright: it is packed storage plus a scale
    // companion and ModelArchive has no representation for the pairing. The flat
    // artifact expresses it as two sibling tensors. These tests assert that the pairing
    // survives the trip, because a weight whose scales went missing or landed against
    // the wrong tensor still loads, still runs, and produces garbage.

    namespace
    {
        std::filesystem::path makeScratchPath( const std::string& stem )
        {
            static int counter = 0;

            return std::filesystem::temp_directory_path()
                / std::format( "mila_linear_flat_{}_{}.safetensors", stem, counter++ );
        }

        // C stdio, not fstream: MSVC C++23 raises C2079 on basic_istream::sentry when
        // stream I/O meets `import Mila;` in a .cpp.
        using FilePointer = std::unique_ptr<std::FILE, int( * )( std::FILE* )>;

        FilePointer openFile( const std::filesystem::path& path, const char* mode )
        {
            return FilePointer( std::fopen( path.string().c_str(), mode ), &std::fclose );
        }

        /**
         * @brief Decode one FP8 E4M3 byte to float. Bias 7, 3 mantissa bits, no infinities.
         */
        float decodeFp8E4M3( uint8_t byte )
        {
            const uint32_t sign = ( byte >> 7 ) & 0x1;
            const uint32_t exponent = ( byte >> 3 ) & 0xF;
            const uint32_t mantissa = byte & 0x7;

            float magnitude;

            if ( exponent == 0 )
            {
                magnitude = std::ldexp( static_cast<float>( mantissa ), -9 );
            }
            else
            {
                magnitude = std::ldexp(
                    1.0f + static_cast<float>( mantissa ) / 8.0f,
                    static_cast<int>( exponent ) - 7 );
            }

            return sign ? -magnitude : magnitude;
        }
    }

    TEST( LinearCudaFlatSaveTests, PerChannelFp8_EmitsWeightAndScalesThatReconstructTheWeight )
    {
        using QuantizedLinear =
            Mila::Dnn::Linear<DeviceType::Cuda, TensorDataType::BF16, Mila::Dnn::Quant::Weight::PerChannelFp8<>>;

        std::unique_ptr<IExecutionContext> context;
        try
        {
            context = createExecutionContext( Device::Cuda( 0 ) );
        }
        catch ( const std::exception& )
        {
            GTEST_SKIP() << "CUDA device not available";
        }

        std::vector<uint16_t> weight_bits( static_cast<size_t>( kOutFeatures * kInFeatures ) );
        for ( int64_t o = 0; o < kOutFeatures; ++o )
        {
            for ( int64_t i = 0; i < kInFeatures; ++i )
            {
                const uint32_t bits = std::bit_cast<uint32_t>( weightValue( o, i ) );
                const uint32_t rounding = 0x7FFF + ( ( bits >> 16 ) & 1 );
                weight_bits[ o * kInFeatures + i ] = static_cast<uint16_t>( ( bits + rounding ) >> 16 );
            }
        }

        const size_t blob_bytes = weight_bits.size() * sizeof( uint16_t );

        LinearConfig config( kInFeatures, kOutFeatures );
        config.withBias( false );

        QuantizedLinear linear( "qkv_proj", config, Device::Cuda( 0 ) );
        linear.build( BuildContext( shape_t{ 1, kInFeatures }, RuntimeMode::Inference, false ) );

        Serialization::TensorMetadata weight_meta{
            TensorDataType::BF16, shape_t{ kOutFeatures, kInFeatures }, blob_bytes };
        Serialization::TensorBlobView weight_blob( weight_meta, weight_bits.data(), blob_bytes );
        linear.loadParameter( "weight", weight_blob );
        context->synchronize();

        const auto path = makeScratchPath( "fp8" );

        {
            Serialization::SafeTensorsWriter writer( path );
            linear.saveFlatTensors( writer, "tf_layer_0.qkv_proj",
                Serialization::TensorSavePass::Declare );
            writer.beginData();
            linear.saveFlatTensors( writer, "tf_layer_0.qkv_proj",
                Serialization::TensorSavePass::Write );
            writer.close();
        }

        Serialization::WeightsReader reader( path );

        ASSERT_TRUE( reader.hasTensor( "tf_layer_0.qkv_proj.weight" ) );
        ASSERT_TRUE( reader.hasTensor( "tf_layer_0.qkv_proj.weight_scale" ) );
        EXPECT_FALSE( reader.hasTensor( "tf_layer_0.qkv_proj.bias" ) );

        auto packed = reader.readTensorBlob<CpuMemoryResource>( "tf_layer_0.qkv_proj.weight" );
        auto scales = reader.readTensorBlob<CpuMemoryResource>( "tf_layer_0.qkv_proj.weight_scale" );

        // FP8 stores one element per byte, so the logical shape survives intact.
        EXPECT_EQ( packed.getMetadata().dtype, TensorDataType::FP8_E4M3 );
        ASSERT_EQ( packed.getMetadata().shape.ndim, 2 );
        EXPECT_EQ( packed.getMetadata().shape[ 0 ], kOutFeatures );
        EXPECT_EQ( packed.getMetadata().shape[ 1 ], kInFeatures );
        ASSERT_EQ( packed.sizeBytes(), static_cast<size_t>( kOutFeatures * kInFeatures ) );

        // Per-channel: exactly one scale per output row.
        EXPECT_EQ( scales.getMetadata().dtype, TensorDataType::FP32 );
        ASSERT_EQ( scales.getMetadata().shape.ndim, 1 );
        EXPECT_EQ( scales.getMetadata().shape[ 0 ], kOutFeatures );
        ASSERT_EQ( scales.sizeBytes(), static_cast<size_t>( kOutFeatures ) * sizeof( float ) );

        const auto* quantized = static_cast<const uint8_t*>( packed.data() );
        const auto* scale_values = static_cast<const float*>( scales.data() );

        // The dequantization contract is w ~= float(fp8) * scale[row], matching the
        // inline dequant the FP8 GEMM and the embedding gather both perform. Checking it
        // here is what proves the scales landed against the right rows rather than merely
        // being present -- a transposed or off-by-one scale vector passes every structural
        // assertion above and fails this one.
        for ( int64_t o = 0; o < kOutFeatures; ++o )
        {
            EXPECT_GT( scale_values[ o ], 0.0f ) << "row " << o;

            for ( int64_t i = 0; i < kInFeatures; ++i )
            {
                const float expected = weightValue( o, i );
                const float actual =
                    decodeFp8E4M3( quantized[ o * kInFeatures + i ] ) * scale_values[ o ];

                // E4M3 carries 3 mantissa bits, so relative error runs to ~6%; the
                // absolute floor covers rows whose absmax is small.
                EXPECT_NEAR( actual, expected, 0.08f * std::abs( expected ) + 1e-3f )
                    << "at [" << o << ", " << i << "]";
            }
        }

        std::error_code ignored;
        std::filesystem::remove( path, ignored );
    }

    // A batch goes through a GEMM over widened codes and one row through a matvec. Both apply an output's scale to its
    // dot product, so a batched output is off the exact one only by the roundings of the output itself: the GEMM's,
    // and the scaled result's. Rounding each scaled weight to BF16 instead puts the error of the whole sum of
    // products into every output, which an output smaller than its terms cannot hide.
    TEST( LinearCudaFlatSaveTests, PerChannelFp8_ABatchIsExactToTheRoundingOfItsOutputs )
    {
        using QuantizedLinear =
            Mila::Dnn::Linear<DeviceType::Cuda, TensorDataType::BF16, Mila::Dnn::Quant::Weight::PerChannelFp8<>>;
        using DeviceBf16 = Tensor<TensorDataType::BF16, CudaDeviceMemoryResource>;

        constexpr int64_t kIn = 1024;
        constexpr int64_t kOut = 256;
        constexpr int64_t kRows = 64;

        std::unique_ptr<IExecutionContext> context;
        try
        {
            context = createExecutionContext( Device::Cuda( 0 ) );
        }
        catch ( const std::exception& )
        {
            GTEST_SKIP() << "CUDA device not available";
        }

        std::mt19937 generator( 20261227 );
        std::uniform_real_distribution<float> distribution( -1.0f, 1.0f );

        const auto toBf16Bits = []( float value )
            {
                const uint32_t bits = std::bit_cast<uint32_t>( value );
                return static_cast<uint16_t>( ( bits + 0x7FFF + ( ( bits >> 16 ) & 1 ) ) >> 16 );
            };

        const auto fromBf16Bits = []( uint16_t bits )
            {
                return std::bit_cast<float>( static_cast<uint32_t>( bits ) << 16 );
            };

        std::vector<uint16_t> weight_bits( static_cast<size_t>( kOut * kIn ) );
        for ( uint16_t& bits : weight_bits )
        {
            bits = toBf16Bits( 0.1f * distribution( generator ) );
        }

        std::vector<uint16_t> bias_bits( static_cast<size_t>( kOut ) );
        for ( uint16_t& bits : bias_bits )
        {
            bits = toBf16Bits( distribution( generator ) );
        }

        const shape_t input_shape{ kRows, kIn };
        Tensor<TensorDataType::FP32, CpuMemoryResource> host_input( Device::Cpu(), input_shape );
        for ( dim_t i = 0; i < host_input.size(); ++i )
        {
            host_input.data()[ i ] = fromBf16Bits( toBf16Bits( distribution( generator ) ) );
        }

        DeviceBf16 device_input( Device::Cuda( 0 ), input_shape );
        copy( host_input, device_input, context.get() );
        context->synchronize();

        for ( const bool has_bias : { false, true } )
        {
            SCOPED_TRACE( has_bias ? "with a bias" : "without a bias" );

            LinearConfig config( kIn, kOut );
            config.withBias( has_bias );

            QuantizedLinear linear( "proj", config, Device::Cuda( 0 ) );
            linear.build( BuildContext( input_shape, RuntimeMode::Inference, false ) );

            const size_t weight_bytes = weight_bits.size() * sizeof( uint16_t );
            linear.loadParameter( "weight", Serialization::TensorBlobView(
                Serialization::TensorMetadata{ TensorDataType::BF16, shape_t{ kOut, kIn }, weight_bytes },
                weight_bits.data(), weight_bytes ) );

            if ( has_bias )
            {
                const size_t bias_bytes = bias_bits.size() * sizeof( uint16_t );
                linear.loadParameter( "bias", Serialization::TensorBlobView(
                    Serialization::TensorMetadata{ TensorDataType::BF16, shape_t{ kOut }, bias_bytes },
                    bias_bits.data(), bias_bytes ) );
            }

            context->synchronize();

            const auto path = makeScratchPath( "fp8_batch" );

            {
                Serialization::SafeTensorsWriter writer( path );
                linear.saveFlatTensors( writer, "proj", Serialization::TensorSavePass::Declare );
                writer.beginData();
                linear.saveFlatTensors( writer, "proj", Serialization::TensorSavePass::Write );
                writer.close();
            }

            std::vector<double> weights( static_cast<size_t>( kOut * kIn ) );
            std::vector<double> scales( static_cast<size_t>( kOut ) );

            {
                Serialization::WeightsReader reader( path );
                auto codes = reader.readTensorBlob<CpuMemoryResource>( "proj.weight" );
                auto stored_scales = reader.readTensorBlob<CpuMemoryResource>( "proj.weight_scale" );

                for ( size_t i = 0; i < weights.size(); ++i )
                {
                    weights[ i ] = decodeFp8E4M3( static_cast<const uint8_t*>( codes.data() )[ i ] );
                }

                for ( size_t o = 0; o < scales.size(); ++o )
                {
                    scales[ o ] = static_cast<const float*>( stored_scales.data() )[ o ];
                }
            }

            std::error_code ignored;
            std::filesystem::remove( path, ignored );

            auto& output = linear.forward( device_input );
            linear.synchronize();
            auto actual = toHost<TensorDataType::FP32>( output, context.get() );
            context->synchronize();

            // BF16 keeps 8 significant bits, so rounding to it moves a value by at most this part of itself.
            constexpr double kBf16Rounding = 1.0 / 256.0;

            double worst = 0.0;
            int64_t over = 0;
            int64_t over_with_rounded_weights = 0;

            for ( int64_t row = 0; row < kRows; ++row )
            {
                for ( int64_t o = 0; o < kOut; ++o )
                {
                    double product = 0.0;
                    double product_of_rounded_weights = 0.0;
                    double magnitude = 0.0;

                    for ( int64_t i = 0; i < kIn; ++i )
                    {
                        const double term = weights[ o * kIn + i ] * host_input.data()[ row * kIn + i ];
                        product += term;
                        magnitude += std::abs( term );
                        product_of_rounded_weights += host_input.data()[ row * kIn + i ]
                            * static_cast<double>( fromBf16Bits( toBf16Bits(
                                static_cast<float>( weights[ o * kIn + i ] * scales[ o ] ) ) ) );
                    }

                    product *= scales[ o ];
                    magnitude *= scales[ o ];

                    const double exact = product + ( has_bias ? fromBf16Bits( bias_bits[ o ] ) : 0.0 );
                    const double error = std::abs( actual.data()[ row * kOut + o ] - exact );

                    // The two roundings, the second on a value the first has already moved, and what FP32 loses in the sum.
                    const double first = kBf16Rounding * std::abs( product );
                    const double allowed = first + kBf16Rounding * ( std::abs( exact ) + first ) + 1e-6 * magnitude;

                    worst = std::max( worst, error / allowed );
                    over += error > allowed;
                    over_with_rounded_weights += std::abs( product_of_rounded_weights - product ) > allowed;
                }
            }

            EXPECT_EQ( over, 0 ) << "of " << kRows * kOut << " outputs; the worst is " << worst << " times what rounding allows";
            EXPECT_GT( over_with_rounded_weights, 0 ) << "the bound must refuse weights that were rounded after scaling";
        }
    }

    TEST( LinearCudaFlatSaveTests, PerGroupFp4_EmitsNibblePackedWeightAndPerGroupScales )
    {
        using QuantizedLinear =
            Mila::Dnn::Linear<DeviceType::Cuda, TensorDataType::BF16, Mila::Dnn::Quant::Weight::PerGroupFp4<128>>;

        constexpr int64_t kFp4InFeatures = 512;
        constexpr int64_t kFp4OutFeatures = 256;
        constexpr int64_t kGroupSize = 128;

        std::unique_ptr<IExecutionContext> context;
        try
        {
            context = createExecutionContext( Device::Cuda( 0 ) );
        }
        catch ( const std::exception& )
        {
            GTEST_SKIP() << "CUDA device not available";
        }

        std::vector<uint16_t> weight_bits( static_cast<size_t>( kFp4OutFeatures * kFp4InFeatures ) );
        for ( int64_t o = 0; o < kFp4OutFeatures; ++o )
        {
            for ( int64_t i = 0; i < kFp4InFeatures; ++i )
            {
                const uint32_t bits = std::bit_cast<uint32_t>( weightValue( o, i ) );
                const uint32_t rounding = 0x7FFF + ( ( bits >> 16 ) & 1 );
                weight_bits[ o * kFp4InFeatures + i ] = static_cast<uint16_t>( ( bits + rounding ) >> 16 );
            }
        }

        const size_t blob_bytes = weight_bits.size() * sizeof( uint16_t );

        LinearConfig config( kFp4InFeatures, kFp4OutFeatures );
        config.withBias( false );

        QuantizedLinear linear( "down_proj", config, Device::Cuda( 0 ) );
        linear.build( BuildContext( shape_t{ 1, kFp4InFeatures }, RuntimeMode::Inference, false ) );

        Serialization::TensorMetadata weight_meta{
            TensorDataType::BF16, shape_t{ kFp4OutFeatures, kFp4InFeatures }, blob_bytes };
        Serialization::TensorBlobView weight_blob( weight_meta, weight_bits.data(), blob_bytes );
        linear.loadParameter( "weight", weight_blob );
        context->synchronize();

        const auto path = makeScratchPath( "fp4" );

        {
            Serialization::SafeTensorsWriter writer( path );
            linear.saveFlatTensors( writer, "tf_layer_3.down_proj",
                Serialization::TensorSavePass::Declare );
            writer.beginData();
            linear.saveFlatTensors( writer, "tf_layer_3.down_proj",
                Serialization::TensorSavePass::Write );
            writer.close();
        }

        Serialization::WeightsReader reader( path );

        auto packed = reader.readTensorBlob<CpuMemoryResource>( "tf_layer_3.down_proj.weight" );
        auto scales = reader.readTensorBlob<CpuMemoryResource>( "tf_layer_3.down_proj.weight_scale" );

        // Two nibbles per byte: the recorded shape is PHYSICAL, so the column count is
        // halved. A reader that assumed logical columns would allocate twice the bytes.
        EXPECT_EQ( packed.getMetadata().dtype, TensorDataType::UINT8 );
        ASSERT_EQ( packed.getMetadata().shape.ndim, 2 );
        EXPECT_EQ( packed.getMetadata().shape[ 0 ], kFp4OutFeatures );
        EXPECT_EQ( packed.getMetadata().shape[ 1 ], kFp4InFeatures / 2 );
        ASSERT_EQ( packed.sizeBytes(),
            static_cast<size_t>( kFp4OutFeatures * kFp4InFeatures / 2 ) );

        // Per-group: one scale per (output row, K-group).
        EXPECT_EQ( scales.getMetadata().dtype, TensorDataType::FP32 );
        ASSERT_EQ( scales.getMetadata().shape.ndim, 2 );
        EXPECT_EQ( scales.getMetadata().shape[ 0 ], kFp4OutFeatures );
        EXPECT_EQ( scales.getMetadata().shape[ 1 ], kFp4InFeatures / kGroupSize );

        const auto* scale_values = static_cast<const float*>( scales.data() );
        const size_t scale_count =
            static_cast<size_t>( kFp4OutFeatures * ( kFp4InFeatures / kGroupSize ) );

        for ( size_t s = 0; s < scale_count; ++s )
        {
            EXPECT_TRUE( std::isfinite( scale_values[ s ] ) ) << "scale " << s;
            EXPECT_GT( scale_values[ s ], 0.0f ) << "scale " << s;
        }

        std::error_code ignored;
        std::filesystem::remove( path, ignored );
    }

    TEST( LinearCudaFlatSaveTests, PreQuantizedArtifactLoadsBackWithoutRequantizing )
    {
        using QuantizedLinear =
            Mila::Dnn::Linear<DeviceType::Cuda, TensorDataType::BF16, Mila::Dnn::Quant::Weight::PerChannelFp8<>>;
        using HostFp32 = Tensor<TensorDataType::FP32, CpuMemoryResource>;
        using DeviceBf16 = Tensor<TensorDataType::BF16, CudaDeviceMemoryResource>;

        std::unique_ptr<IExecutionContext> context;
        try
        {
            context = createExecutionContext( Device::Cuda( 0 ) );
        }
        catch ( const std::exception& )
        {
            GTEST_SKIP() << "CUDA device not available";
        }

        std::vector<uint16_t> weight_bits( static_cast<size_t>( kOutFeatures * kInFeatures ) );
        for ( int64_t o = 0; o < kOutFeatures; ++o )
        {
            for ( int64_t i = 0; i < kInFeatures; ++i )
            {
                const uint32_t bits = std::bit_cast<uint32_t>( weightValue( o, i ) );
                const uint32_t rounding = 0x7FFF + ( ( bits >> 16 ) & 1 );
                weight_bits[ o * kInFeatures + i ] = static_cast<uint16_t>( ( bits + rounding ) >> 16 );
            }
        }

        const size_t blob_bytes = weight_bits.size() * sizeof( uint16_t );

        LinearConfig config( kInFeatures, kOutFeatures );
        config.withBias( false );

        const shape_t decode_shape{ 1, kInFeatures };
        Serialization::TensorMetadata weight_meta{
            TensorDataType::BF16, shape_t{ kOutFeatures, kInFeatures }, blob_bytes };

        // First leg: quantize on load from BF16, then export.
        const auto first_path = makeScratchPath( "prequant_a" );

        QuantizedLinear quantize_on_load( "proj", config, Device::Cuda( 0 ) );
        quantize_on_load.build( BuildContext( decode_shape, RuntimeMode::Inference, false ) );

        Serialization::TensorBlobView source_blob( weight_meta, weight_bits.data(), blob_bytes );
        quantize_on_load.loadParameter( "weight", source_blob );
        context->synchronize();

        {
            Serialization::SafeTensorsWriter writer( first_path );
            quantize_on_load.saveFlatTensors( writer, "proj", Serialization::TensorSavePass::Declare );
            writer.beginData();
            quantize_on_load.saveFlatTensors( writer, "proj", Serialization::TensorSavePass::Write );
            writer.close();
        }

        // Second leg: load those packed bytes and scales into a fresh component. The
        // dtype on the blob is what tells loadParameter not to quantize again; feeding
        // packed nibbles through quantize() would read them as BF16 and silently produce a
        // model that runs and is wrong.
        QuantizedLinear from_artifact( "proj", config, Device::Cuda( 0 ) );
        from_artifact.build( BuildContext( decode_shape, RuntimeMode::Inference, false ) );

        {
            Serialization::WeightsReader reader( first_path );

            auto packed = reader.readTensorBlob<CpuMemoryResource>( "proj.weight" );
            auto scales = reader.readTensorBlob<CpuMemoryResource>( "proj.weight_scale" );

            from_artifact.loadParameter( "weight", packed );
            from_artifact.loadParameter( "weight_scale", scales );
            context->synchronize();
        }

        // Re-export and require the two artifacts to agree byte for byte. Comparing files
        // rather than tensors keeps the assertion on the public API and covers both legs.
        const auto second_path = makeScratchPath( "prequant_b" );

        {
            Serialization::SafeTensorsWriter writer( second_path );
            from_artifact.saveFlatTensors( writer, "proj", Serialization::TensorSavePass::Declare );
            writer.beginData();
            from_artifact.saveFlatTensors( writer, "proj", Serialization::TensorSavePass::Write );
            writer.close();
        }

        const auto first_size = std::filesystem::file_size( first_path );
        const auto second_size = std::filesystem::file_size( second_path );

        ASSERT_EQ( first_size, second_size );

        std::vector<char> first_bytes( static_cast<size_t>( first_size ) );
        std::vector<char> second_bytes( static_cast<size_t>( second_size ) );

        {
            auto first_file = openFile( first_path, "rb" );
            auto second_file = openFile( second_path, "rb" );
            ASSERT_NE( first_file.get(), nullptr );
            ASSERT_NE( second_file.get(), nullptr );

            ASSERT_EQ( std::fread( first_bytes.data(), 1, first_bytes.size(), first_file.get() ),
                first_bytes.size() );
            ASSERT_EQ( std::fread( second_bytes.data(), 1, second_bytes.size(), second_file.get() ),
                second_bytes.size() );
        }

        EXPECT_EQ( first_bytes, second_bytes );

        // Byte equality only says the storage survived a copy. Whether the reloaded
        // component COMPUTES the same thing is a separate question, and the one that
        // matters -- see PreQuantizedReload_ForwardMatchesQuantizeOnLoad below.
        const shape_t input_shape{ 1, kInFeatures };

        HostFp32 host_input( Device::Cpu(), input_shape );
        for ( int64_t i = 0; i < kInFeatures; ++i )
        {
            host_input.data()[ i ] = 0.25f * weightValue( i % kOutFeatures, i );
        }

        DeviceBf16 device_input( Device::Cuda( 0 ), input_shape );
        copy( host_input, device_input, context.get() );
        context->synchronize();

        auto& expected_device = quantize_on_load.forward( device_input );
        quantize_on_load.synchronize();
        HostFp32 expected( Device::Cpu(), expected_device.shape() );
        copy( expected_device, expected, context.get() );
        context->synchronize();

        auto& actual_device = from_artifact.forward( device_input );
        from_artifact.synchronize();
        HostFp32 actual( Device::Cpu(), actual_device.shape() );
        copy( actual_device, actual, context.get() );
        context->synchronize();

        ASSERT_EQ( expected.size(), actual.size() );

        for ( dim_t i = 0; i < expected.size(); ++i )
        {
            EXPECT_EQ( expected.data()[ i ], actual.data()[ i ] )
                << "pre-quantized reload diverges at output " << i;
        }

        std::error_code ignored;
        std::filesystem::remove( first_path, ignored );
        std::filesystem::remove( second_path, ignored );
    }

    /**
     * @brief The FP4 reload must compute identically, not merely store identically.
     *
     * The FP8 sibling of this test passed while a 12B FP4 model loaded from an artifact
     * produced NaN at the first block: quantize() derives an FP8 sB scalar from the
     * per-group scales, and a pre-quantized load skipped it, leaving the dequant dividing by
     * uninitialized memory. Nothing byte-level could see that -- the weights and scales were
     * bit-identical.
     *
     * A PREFILL shape (outer_size > 1) on purpose: the decode matvec does not go through the
     * FP8 activation path, so a decode-shaped test would pass with the scalar still garbage.
     */
    TEST( LinearCudaFlatSaveTests, PreQuantizedFp4Reload_ForwardMatchesQuantizeOnLoad )
    {
        using QuantizedLinear =
            Mila::Dnn::Linear<DeviceType::Cuda, TensorDataType::BF16, Mila::Dnn::Quant::Weight::PerGroupFp4<128>>;
        using HostFp32 = Tensor<TensorDataType::FP32, CpuMemoryResource>;
        using DeviceBf16 = Tensor<TensorDataType::BF16, CudaDeviceMemoryResource>;

        constexpr int64_t kRows = 16;
        constexpr int64_t kIn = 512;
        constexpr int64_t kOut = 256;

        std::unique_ptr<IExecutionContext> context;
        try
        {
            context = createExecutionContext( Device::Cuda( 0 ) );
        }
        catch ( const std::exception& )
        {
            GTEST_SKIP() << "CUDA device not available";
        }

        std::vector<uint16_t> weight_bits( static_cast<size_t>( kOut * kIn ) );
        for ( int64_t o = 0; o < kOut; ++o )
        {
            for ( int64_t i = 0; i < kIn; ++i )
            {
                const uint32_t bits = std::bit_cast<uint32_t>( weightValue( o, i ) );
                const uint32_t rounding = 0x7FFF + ( ( bits >> 16 ) & 1 );
                weight_bits[ o * kIn + i ] = static_cast<uint16_t>( ( bits + rounding ) >> 16 );
            }
        }

        const size_t blob_bytes = weight_bits.size() * sizeof( uint16_t );
        const shape_t prefill_shape{ kRows, kIn };

        LinearConfig config( kIn, kOut );
        config.withBias( false );

        Serialization::TensorMetadata weight_meta{
            TensorDataType::BF16, shape_t{ kOut, kIn }, blob_bytes };

        QuantizedLinear quantize_on_load( "proj", config, Device::Cuda( 0 ) );
        quantize_on_load.build( BuildContext( prefill_shape, RuntimeMode::Inference, false ) );

        Serialization::TensorBlobView source_blob( weight_meta, weight_bits.data(), blob_bytes );
        quantize_on_load.loadParameter( "weight", source_blob );
        context->synchronize();

        const auto artifact = makeScratchPath( "fp4_forward" );

        {
            Serialization::SafeTensorsWriter writer( artifact );
            quantize_on_load.saveFlatTensors( writer, "proj", Serialization::TensorSavePass::Declare );
            writer.beginData();
            quantize_on_load.saveFlatTensors( writer, "proj", Serialization::TensorSavePass::Write );
            writer.close();
        }

        QuantizedLinear from_artifact( "proj", config, Device::Cuda( 0 ) );
        from_artifact.build( BuildContext( prefill_shape, RuntimeMode::Inference, false ) );

        {
            Serialization::WeightsReader reader( artifact );

            auto packed = reader.readTensorBlob<CpuMemoryResource>( "proj.weight" );
            auto scales = reader.readTensorBlob<CpuMemoryResource>( "proj.weight_scale" );

            from_artifact.loadParameter( "weight", packed );
            from_artifact.loadParameter( "weight_scale", scales );
            context->synchronize();
        }

        HostFp32 host_input( Device::Cpu(), prefill_shape );
        for ( int64_t r = 0; r < kRows; ++r )
        {
            for ( int64_t i = 0; i < kIn; ++i )
            {
                host_input.data()[ r * kIn + i ] = 0.25f * weightValue( r, i );
            }
        }

        DeviceBf16 device_input( Device::Cuda( 0 ), prefill_shape );
        copy( host_input, device_input, context.get() );
        context->synchronize();

        auto& expected_device = quantize_on_load.forward( device_input );
        quantize_on_load.synchronize();
        HostFp32 expected( Device::Cpu(), expected_device.shape() );
        copy( expected_device, expected, context.get() );
        context->synchronize();

        auto& actual_device = from_artifact.forward( device_input );
        from_artifact.synchronize();
        HostFp32 actual( Device::Cpu(), actual_device.shape() );
        copy( actual_device, actual, context.get() );
        context->synchronize();

        ASSERT_EQ( expected.size(), actual.size() );

        int64_t nan_count = 0;

        for ( dim_t i = 0; i < actual.size(); ++i )
        {
            if ( std::isnan( actual.data()[ i ] ) )
            {
                ++nan_count;
            }
        }

        // Called out separately: NaN is the shape this defect took, and "0 NaN" is a
        // clearer failure message than a value mismatch on element 0.
        EXPECT_EQ( nan_count, 0 ) << "pre-quantized FP4 reload produced NaN activations";

        for ( dim_t i = 0; i < expected.size(); ++i )
        {
            EXPECT_EQ( expected.data()[ i ], actual.data()[ i ] )
                << "pre-quantized FP4 reload diverges at output " << i;
        }

        std::error_code ignored;
        std::filesystem::remove( artifact, ignored );
    }

    TEST( LinearCudaFlatSaveTests, RejectsScalesOnAnUnquantizedBuild )
    {
        using PlainLinear = Mila::Dnn::Linear<DeviceType::Cuda, TensorDataType::BF16>;

        std::unique_ptr<IExecutionContext> context;
        try
        {
            context = createExecutionContext( Device::Cuda( 0 ) );
        }
        catch ( const std::exception& )
        {
            GTEST_SKIP() << "CUDA device not available";
        }

        LinearConfig config( kInFeatures, kOutFeatures );
        config.withBias( false );

        PlainLinear linear( "fc", config, Device::Cuda( 0 ) );
        linear.build( BuildContext( shape_t{ 1, kInFeatures }, RuntimeMode::Inference, true ) );

        std::vector<float> scales( static_cast<size_t>( kOutFeatures ), 1.0f );
        Serialization::TensorMetadata scale_meta{
            TensorDataType::FP32, shape_t{ kOutFeatures }, scales.size() * sizeof( float ) };
        Serialization::TensorBlobView scale_blob(
            scale_meta, scales.data(), scales.size() * sizeof( float ) );

        // A quantized artifact reaching an unquantized build must fail loudly rather than
        // drop the scales and leave the weights silently unscaled.
        EXPECT_THROW( linear.loadParameter( "weight_scale", scale_blob ), std::invalid_argument );
    }

    TEST( LinearCudaFlatSaveTests, UnquantizedPathEmitsWeightAndBiasAndNoScales )
    {
        using PlainLinear = Mila::Dnn::Linear<DeviceType::Cuda, TensorDataType::BF16>;

        std::unique_ptr<IExecutionContext> context;
        try
        {
            context = createExecutionContext( Device::Cuda( 0 ) );
        }
        catch ( const std::exception& )
        {
            GTEST_SKIP() << "CUDA device not available";
        }

        LinearConfig config( kInFeatures, kOutFeatures );
        config.withBias( true );

        PlainLinear linear( "fc", config, Device::Cuda( 0 ) );
        linear.build( BuildContext( shape_t{ 1, kInFeatures }, RuntimeMode::Inference, true ) );
        context->synchronize();

        const auto path = makeScratchPath( "plain" );

        {
            Serialization::SafeTensorsWriter writer( path );
            linear.saveFlatTensors( writer, "fc", Serialization::TensorSavePass::Declare );

            // Weight and bias, and nothing else -- a scales tensor on the unquantized
            // path would mean the policy branch leaked.
            EXPECT_EQ( writer.getTensorCount(), 2u );

            writer.beginData();
            linear.saveFlatTensors( writer, "fc", Serialization::TensorSavePass::Write );
            writer.close();
        }

        Serialization::WeightsReader reader( path );

        EXPECT_TRUE( reader.hasTensor( "fc.weight" ) );
        EXPECT_TRUE( reader.hasTensor( "fc.bias" ) );
        EXPECT_FALSE( reader.hasTensor( "fc.weight_scale" ) );

        auto weight = reader.readTensorBlob<CpuMemoryResource>( "fc.weight" );

        EXPECT_EQ( weight.getMetadata().dtype, TensorDataType::BF16 );
        ASSERT_EQ( weight.sizeBytes(),
            static_cast<size_t>( kOutFeatures * kInFeatures ) * sizeof( uint16_t ) );

        std::error_code ignored;
        std::filesystem::remove( path, ignored );
    }

    // ====================================================================
    // H. Refusals a caller can reach
    // ====================================================================

    class LinearCudaRefusalTests : public ::testing::Test
    {
    protected:
        using PlainLinear = Mila::Dnn::Linear<DeviceType::Cuda, TensorDataType::FP32>;

        void SetUp() override
        {
            if ( getDeviceCount( DeviceType::Cuda ) == 0 )
            {
                GTEST_SKIP() << "No CUDA device available";
            }
        }

        static std::unique_ptr<PlainLinear> built()
        {
            auto linear = std::make_unique<PlainLinear>( "fc", LinearConfig( kInFeatures, kOutFeatures ), Device::Cuda( 0 ) );
            linear->build( BuildContext( shape_t{ 2, kInFeatures }, RuntimeMode::Inference, false ) );

            return linear;
        }
    };

    TEST_F( LinearCudaRefusalTests, Forward_ThrowsOnInputFeatureMismatch )
    {
        auto linear = built();
        Tensor<TensorDataType::FP32, CudaDeviceMemoryResource> wrong_input( Device::Cuda( 0 ), shape_t{ 2, 2 * kInFeatures } );

        EXPECT_THROW( linear->forward( wrong_input ), std::invalid_argument );
    }

    // A blob declared INT32 is neither the weight's own dtype nor one quantize-on-load converts.
    TEST_F( LinearCudaRefusalTests, LoadParameter_ThrowsOnDtypeMismatch )
    {
        auto linear = built();

        std::vector<std::int32_t> weight( static_cast<size_t>( kOutFeatures * kInFeatures ), 0 );
        Serialization::TensorMetadata metadata{ TensorDataType::INT32, shape_t{ kOutFeatures, kInFeatures }, weight.size() * sizeof( std::int32_t ) };
        Serialization::TensorBlobView blob( metadata, weight.data(), weight.size() * sizeof( std::int32_t ) );

        EXPECT_THROW( linear->loadParameter( "weight", blob ), std::invalid_argument );
    }

    TEST_F( LinearCudaRefusalTests, LoadParameter_ThrowsOnShapeMismatch )
    {
        auto linear = built();

        std::vector<float> weight( static_cast<size_t>( ( kOutFeatures + 1 ) * kInFeatures ), 0.0f );
        Serialization::TensorMetadata metadata{ TensorDataType::FP32, shape_t{ kOutFeatures + 1, kInFeatures }, weight.size() * sizeof( float ) };
        Serialization::TensorBlobView blob( metadata, weight.data(), weight.size() * sizeof( float ) );

        EXPECT_THROW( linear->loadParameter( "weight", blob ), std::invalid_argument );
    }

    TEST_F( LinearCudaRefusalTests, LoadParameter_ThrowsOnUnknownName )
    {
        auto linear = built();

        std::vector<float> weight( static_cast<size_t>( kOutFeatures * kInFeatures ), 0.0f );
        Serialization::TensorMetadata metadata{ TensorDataType::FP32, shape_t{ kOutFeatures, kInFeatures }, weight.size() * sizeof( float ) };
        Serialization::TensorBlobView blob( metadata, weight.data(), weight.size() * sizeof( float ) );

        EXPECT_THROW( linear->loadParameter( "bogus", blob ), std::invalid_argument );
    }
}
