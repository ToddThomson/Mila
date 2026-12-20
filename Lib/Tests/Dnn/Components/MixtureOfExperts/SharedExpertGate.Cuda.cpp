/**
 * @file SharedExpertGate.Cuda.cpp
 * @brief Concrete-component tests for SharedExpertGate<DeviceType::Cuda, {FP32, BF16}>.
 *
 * The gate is checked against its definition computed on the host in double, from values every precision holds
 * exactly, so FP32 is held to float rounding and BF16 to one bfloat16 step of the output.
 *
 * Compiled only under MILA_ENABLE_CUDA; SetUp() skips if no device is present.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

import Mila;

namespace Mila::Tests::Dnn::Components::MixtureOfExperts
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;

    namespace
    {
        namespace fs = std::filesystem;

        using HostFp32 = Tensor<TensorDataType::FP32, CpuMemoryResource>;

        // Wider than one block of 256 threads, and not a multiple of it, so the strided loops run a partial pass.
        constexpr int64_t kHidden = 300;
        constexpr int64_t kRows = 5;

        constexpr double kBf16Relative = 1.0 / 128.0;

        // Multiples of 1/64 within [-2, 2]: exact in bfloat16.
        float exactValue( int64_t seed )
        {
            return static_cast<float>( ( ( seed * 37 + 11 ) % 257 ) - 128 ) / 64.0f;
        }

        // Loads FP32 values into a parameter of either precision; the values are exact in bfloat16.
        void loadValues( auto& target, const std::string& parameter, TensorDataType precision,
            const std::vector<float>& values, const shape_t& shape )
        {
            if ( precision == TensorDataType::BF16 )
            {
                std::vector<std::uint16_t> bits( values.size() );

                for ( std::size_t i = 0; i < values.size(); ++i )
                {
                    bits[ i ] = static_cast<std::uint16_t>( std::bit_cast<std::uint32_t>( values[ i ] ) >> 16 );
                }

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
    }

    class SharedExpertGateCudaTests : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            if ( getDeviceCount( DeviceType::Cuda ) == 0 )
            {
                GTEST_SKIP() << "No CUDA device available";
            }

            context_ = createExecutionContext( Device::Cuda( 0 ) );
        }

        template<TensorDataType TPrecision>
        Tensor<TPrecision, CudaDeviceMemoryResource> toDevice( const std::vector<float>& values, const shape_t& shape )
        {
            HostFp32 host( Device::Cpu(), shape );
            std::memcpy( host.data(), values.data(), values.size() * sizeof( float ) );

            Tensor<TPrecision, CudaDeviceMemoryResource> device( Device::Cuda( 0 ), shape );
            copy( host, device, context_.get() );
            context_->synchronize();

            return device;
        }

        template<TensorDataType TPrecision>
        void expectMatchesDefinition( double relative, double absolute )
        {
            const shape_t shape{ kRows, kHidden };

            SharedExpertGate<DeviceType::Cuda, TPrecision> gate( "shared_gate", SharedExpertGateConfig( kHidden ), Device::Cuda( 0 ) );
            gate.build( BuildContext( shape, RuntimeMode::Inference, false ) );

            std::vector<float> weight( kHidden );
            std::vector<float> input( kRows * kHidden );
            std::vector<float> routed( kRows * kHidden );
            std::vector<float> shared( kRows * kHidden );

            // Small weights keep the logits within the sigmoid's sloped range, where an error in the gate shows.
            for ( int64_t h = 0; h < kHidden; ++h )
            {
                weight[ h ] = exactValue( h + 1000 ) / 64.0f;
            }

            for ( int64_t i = 0; i < kRows * kHidden; ++i )
            {
                input[ i ] = exactValue( i );
                routed[ i ] = exactValue( i + 5000 );
                shared[ i ] = exactValue( i + 9000 );
            }

            loadValues( gate, "weight", TPrecision, weight, shape_t{ 1, kHidden } );

            auto device_input = toDevice<TPrecision>( input, shape );
            auto device_routed = toDevice<TPrecision>( routed, shape );
            auto device_shared = toDevice<TPrecision>( shared, shape );

            auto& output = gate.forward( device_input, device_routed, device_shared );
            gate.synchronize();

            auto host_output = toHost<TensorDataType::FP32>( output, context_.get() );

            int64_t gates_away_from_the_ends = 0;

            for ( int64_t row = 0; row < kRows; ++row )
            {
                double logit = 0.0;

                for ( int64_t h = 0; h < kHidden; ++h )
                {
                    logit += static_cast<double>( input[ row * kHidden + h ] ) * weight[ h ];
                }

                const double sigmoid = 1.0 / ( 1.0 + std::exp( -logit ) );

                if ( sigmoid > 0.05 && sigmoid < 0.95 )
                {
                    ++gates_away_from_the_ends;
                }

                for ( int64_t h = 0; h < kHidden; ++h )
                {
                    const int64_t at = row * kHidden + h;
                    const double want = routed[ at ] + sigmoid * shared[ at ];

                    EXPECT_NEAR( host_output.data()[ at ], want, absolute + relative * std::fabs( want ) )
                        << "row " << row << ", h " << h;
                }
            }

            EXPECT_GE( gates_away_from_the_ends, kRows - 1 ) << "the data never tests the sigmoid's slope";
        }

        std::unique_ptr<IExecutionContext> context_;
    };

    TEST_F( SharedExpertGateCudaTests, Fp32_OutputIsRoutedPlusSigmoidGatedShared )
    {
        expectMatchesDefinition<TensorDataType::FP32>( 1e-6, 1e-6 );
    }

    TEST_F( SharedExpertGateCudaTests, Bf16_OutputIsRoutedPlusSigmoidGatedSharedWithinOneStep )
    {
        expectMatchesDefinition<TensorDataType::BF16>( kBf16Relative, 1e-6 );
    }

    TEST_F( SharedExpertGateCudaTests, Bf16_GetRequiredMemory_MatchesBuiltFootprint )
    {
        const BuildContext context = BuildContext( shape_t{ kRows, kHidden }, RuntimeMode::Inference, false )
            .withAllocationGranularity( allocationGranularity( Device::Cuda( 0 ) ) );

        SharedExpertGate<DeviceType::Cuda, TensorDataType::BF16> predictor( "shared_gate", SharedExpertGateConfig( kHidden ), Device::Cuda( 0 ) );
        const MemoryStats predicted = predictor.getRequiredMemory( context );

        SharedExpertGate<DeviceType::Cuda, TensorDataType::BF16> built( "shared_gate", SharedExpertGateConfig( kHidden ), Device::Cuda( 0 ) );
        built.build( context );
        const MemoryStats actual = built.getMemoryStats();

        EXPECT_EQ( predicted.device_parameter_bytes, actual.device_parameter_bytes ) << "parameters";
        EXPECT_EQ( predicted.device_state_bytes, actual.device_state_bytes ) << "state";
    }

    TEST_F( SharedExpertGateCudaTests, Fp32_Build_ThrowsOnHiddenSizeMismatch )
    {
        SharedExpertGate<DeviceType::Cuda, TensorDataType::FP32> gate( "shared_gate", SharedExpertGateConfig( kHidden ), Device::Cuda( 0 ) );

        EXPECT_THROW( gate.build( BuildContext( shape_t{ kRows, kHidden + 1 }, RuntimeMode::Inference, false ) ),
            std::invalid_argument );
    }

    TEST_F( SharedExpertGateCudaTests, Fp32_Forward_ThrowsOnMismatchedShapes )
    {
        SharedExpertGate<DeviceType::Cuda, TensorDataType::FP32> gate( "shared_gate", SharedExpertGateConfig( kHidden ), Device::Cuda( 0 ) );
        gate.build( BuildContext( shape_t{ kRows, kHidden }, RuntimeMode::Inference, false ) );

        Tensor<TensorDataType::FP32, CudaDeviceMemoryResource> input( Device::Cuda( 0 ), shape_t{ kRows, kHidden } );
        Tensor<TensorDataType::FP32, CudaDeviceMemoryResource> fewer( Device::Cuda( 0 ), shape_t{ kRows - 1, kHidden } );

        EXPECT_THROW( (void)gate.forward( input, fewer, input ), std::invalid_argument );
    }

    TEST_F( SharedExpertGateCudaTests, Fp32_FlatNames_AreTheCheckpointVocabulary )
    {
        SharedExpertGate<DeviceType::Cuda, TensorDataType::FP32> gate( "shared_gate", SharedExpertGateConfig( kHidden ), Device::Cuda( 0 ) );
        gate.build( BuildContext( shape_t{ kRows, kHidden }, RuntimeMode::Inference, false ) );

        EXPECT_EQ( gate.parameterCount(), kHidden );

        const fs::path path = fs::temp_directory_path() / "mila_shared_expert_gate_flat_names.safetensors";

        {
            Serialization::SafeTensorsWriter writer( path );
            gate.saveFlatTensors( writer, "shared_gate", Serialization::TensorSavePass::Declare );
            writer.beginData();
            gate.saveFlatTensors( writer, "shared_gate", Serialization::TensorSavePass::Write );
            writer.close();
        }

        std::vector<std::string> names;
        {
            Serialization::WeightsReader reader( path );
            names = reader.getTensorNames();
        }

        std::error_code ignored;
        fs::remove( path, ignored );

        EXPECT_EQ( names, ( std::vector<std::string>{ "shared_gate.weight" } ) );
    }
}
