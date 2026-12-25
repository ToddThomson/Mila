/**
 * @file SharedExpertGate.Metal.cpp
 * @brief SharedExpertGate on Metal, against its definition computed in double on what the kernel read.
 */

#include <gtest/gtest.h>

import Mila;
import std;
import Serialization.Tensor;

#include "../MetalReference.h"

namespace Mila::Tests::Dnn::Components
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Tests::Dnn::MetalReference;

    namespace
    {
        // Not a multiple of a SIMD-group's 32 lanes, so the strided loops run a partial pass.
        constexpr dim_t kHidden = 300;

        template<typename TPrecisionConstant>
        class SharedExpertGateMetal : public ::testing::Test
        {
        protected:
            static constexpr TensorDataType P = TPrecisionConstant::value;

            using GateType = SharedExpertGate<DeviceType::Metal, P>;

            static std::unique_ptr<GateType> builtGate( dim_t rows, std::span<const std::uint16_t> weight )
            {
                auto gate = std::make_unique<GateType>( "shared_gate", SharedExpertGateConfig( kHidden ), Device::Metal( 0 ) );
                gate->build( BuildContext( shape_t{ rows, kHidden }, RuntimeMode::Inference, false ) );
                gate->loadParameter( "weight", blobOver( weight, shape_t{ 1, kHidden } ) );

                return gate;
            }
        };

        TYPED_TEST_SUITE( SharedExpertGateMetal, Precisions, PrecisionNames );
    }

    TYPED_TEST( SharedExpertGateMetal, OutputIsRoutedPlusSigmoidGatedShared )
    {
        constexpr TensorDataType kPrecision = TypeParam::value;
        constexpr dim_t kRows = 70;

        const std::vector<std::uint16_t> weight = randomBf16( kHidden, 71, 0.06f );
        auto gate = TestFixture::builtGate( kRows, weight );

        double smallest = 1.0;
        double largest = 0.0;

        // A prompt's rows, then one token's.
        for ( const dim_t rows : { kRows, dim_t{ 1 } } )
        {
            const shape_t shape{ rows, kHidden };
            const auto count = static_cast<std::size_t>( rows * kHidden );
            const std::vector<float> input = randomValues( count, 72, 1.0f );
            const std::vector<float> routed = randomValues( count, 73, 1.0f );
            const std::vector<float> shared = randomValues( count, 74, 1.0f );

            auto device_input = metalTensor<kPrecision>( input, shape );
            auto device_routed = metalTensor<kPrecision>( routed, shape );
            auto device_shared = metalTensor<kPrecision>( shared, shape );

            const auto& output = gate->forward( device_input, device_routed, device_shared );
            gate->synchronize();

            const auto stored_input = asStored<kPrecision>( std::span<const float>( input ) );
            const auto stored_routed = asStored<kPrecision>( std::span<const float>( routed ) );
            const auto stored_shared = asStored<kPrecision>( std::span<const float>( shared ) );

            std::vector<double> reference( count );

            for ( std::size_t row = 0; row < static_cast<std::size_t>( rows ); ++row )
            {
                double logit = 0.0;

                for ( std::size_t h = 0; h < kHidden; ++h )
                {
                    logit += stored_input[row * kHidden + h] * asStored<kPrecision>( fromBf16Bits( weight[h] ) );
                }

                const double sigmoid = 1.0 / ( 1.0 + std::exp( -logit ) );
                smallest = std::min( smallest, sigmoid );
                largest = std::max( largest, sigmoid );

                for ( std::size_t h = 0; h < kHidden; ++h )
                {
                    reference[row * kHidden + h] = stored_routed[row * kHidden + h] + sigmoid * stored_shared[row * kHidden + h];
                }
            }

            EXPECT_LE( relativeError( readFloats<kPrecision>( output ), reference ), kBar<kPrecision> ) << rows << " rows";
        }

        EXPECT_LT( smallest, 0.3 ) << "the rows never close the gate";
        EXPECT_GT( largest, 0.7 ) << "the rows never open it";
    }

    // exp overflows 32 bits past 88: a gate that far closed adds nothing, and one that far open adds the whole.
    TYPED_TEST( SharedExpertGateMetal, AGateFarPastTheSigmoidsEndsIsZeroOrOne )
    {
        constexpr TensorDataType kPrecision = TypeParam::value;

        const std::vector<std::uint16_t> weight( kHidden, toBf16Bits( 1.0f ) );
        auto gate = TestFixture::builtGate( 2, weight );

        std::vector<float> input( 2 * kHidden, -1.0f );
        std::fill( input.begin() + kHidden, input.end(), 1.0f );

        const shape_t shape{ 2, kHidden };
        auto device_input = metalTensor<kPrecision>( input, shape );
        auto device_routed = metalTensor<kPrecision>( std::vector<float>( 2 * kHidden, 2.0f ), shape );
        auto device_shared = metalTensor<kPrecision>( std::vector<float>( 2 * kHidden, 3.0f ), shape );

        const auto& output = gate->forward( device_input, device_routed, device_shared );
        gate->synchronize();

        std::vector<float> expected( 2 * kHidden, 2.0f );
        std::fill( expected.begin() + kHidden, expected.end(), 5.0f );

        EXPECT_EQ( readFloats<kPrecision>( output ), expected );
    }

    TYPED_TEST( SharedExpertGateMetal, GetRequiredMemoryIsWhatItBuilds )
    {
        const std::vector<std::uint16_t> weight( kHidden, 0 );
        const BuildContext context = BuildContext( shape_t{ 5, kHidden }, RuntimeMode::Inference, false )
            .withAllocationGranularity( allocationGranularity( Device::Metal( 0 ) ) );

        typename TestFixture::GateType predictor( "shared_gate", SharedExpertGateConfig( kHidden ), Device::Metal( 0 ) );
        const MemoryStats predicted = predictor.getRequiredMemory( context );
        const MemoryStats actual = TestFixture::builtGate( 5, weight )->getMemoryStats();

        EXPECT_EQ( predicted.device_parameter_bytes, actual.device_parameter_bytes ) << "parameters";
        EXPECT_EQ( predicted.device_state_bytes, actual.device_state_bytes ) << "state";
    }

    TYPED_TEST( SharedExpertGateMetal, RefusesMismatchedShapes )
    {
        const std::vector<std::uint16_t> weight( kHidden, 0 );
        auto gate = TestFixture::builtGate( 5, weight );

        Tensor<TypeParam::value, MetalMemoryResource> input( Device::Metal( 0 ), shape_t{ 5, kHidden } );
        Tensor<TypeParam::value, MetalMemoryResource> fewer( Device::Metal( 0 ), shape_t{ 4, kHidden } );

        EXPECT_THROW( ( void )gate->forward( input, fewer, input ), std::invalid_argument );
    }
}
