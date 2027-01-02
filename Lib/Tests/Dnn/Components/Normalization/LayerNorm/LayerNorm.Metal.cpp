/**
 * @file LayerNorm.Metal.cpp
 * @brief LayerNorm on Metal, against a double-precision reference, at the widths Gemma 4's image embedder normalizes.
 */

#include <gtest/gtest.h>

import Mila;
import std;
import Serialization.Tensor;

#include "../../MetalReference.h"

namespace Mila::Tests::Dnn::Components
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Tests::Dnn::MetalReference;

    namespace
    {
        template<typename TPrecisionConstant>
        class LayerNormMetal : public ::testing::Test
        {
        };

        TYPED_TEST_SUITE( LayerNormMetal, Precisions, PrecisionNames );

        struct Case
        {
            dim_t width;
            dim_t rows;
            bool with_bias{ true };
            float epsilon{ 1e-5f };
            float sigma{ 1.0f };

            // What every value is moved by: a mean far from zero is where a variance taken from a mean of squares is lost.
            float mean{ 0.0f };
        };

        template<TensorDataType TPrecision>
        double errorOf( const Case& test )
        {
            LayerNormConfig config( shape_t{ test.width } );
            config.withEpsilon( test.epsilon ).withBias( test.with_bias );

            LayerNorm<DeviceType::Metal, TPrecision> norm( "norm", config, Device::Metal( 0 ) );
            norm.build( BuildContext( shape_t{ test.rows, test.width }, RuntimeMode::Inference, false ) );

            const std::vector<std::uint16_t> weight = randomBf16( static_cast<std::size_t>( test.width ), 31, 0.5f );
            norm.loadParameter( "weight", blobOver( weight, shape_t{ test.width } ) );

            std::vector<std::uint16_t> bias;

            if ( test.with_bias )
            {
                bias = randomBf16( static_cast<std::size_t>( test.width ), 32, 0.2f );
                norm.loadParameter( "bias", blobOver( bias, shape_t{ test.width } ) );
            }

            std::vector<float> values = randomValues( static_cast<std::size_t>( test.rows * test.width ), 33, test.sigma );

            for ( float& value : values )
            {
                value += test.mean;
            }

            auto input = metalTensor<TPrecision>( values, shape_t{ test.rows, test.width } );

            const auto& output = norm.forward( input );
            norm.synchronize();

            const std::vector<float> actual = readFloats<TPrecision>( output );
            const std::vector<double> x = asStored<TPrecision>( std::span<const float>( values ) );

            std::vector<double> reference( x.size() );

            for ( dim_t r = 0; r < test.rows; ++r )
            {
                const std::span<const double> row = std::span( x ).subspan(
                    static_cast<std::size_t>( r * test.width ), static_cast<std::size_t>( test.width ) );
                const double mean = std::accumulate( row.begin(), row.end(), 0.0 ) / static_cast<double>( test.width );

                double squares = 0.0;

                for ( const double value : row )
                {
                    squares += ( value - mean ) * ( value - mean );
                }

                const double inverse_deviation = 1.0 / std::sqrt( squares / static_cast<double>( test.width ) + static_cast<double>( test.epsilon ) );

                for ( std::size_t k = 0; k < row.size(); ++k )
                {
                    const double scaled = ( row[k] - mean ) * inverse_deviation * asStored<TPrecision>( fromBf16Bits( weight[k] ) );

                    reference[static_cast<std::size_t>( r * test.width ) + k] =
                        bias.empty() ? scaled : scaled + asStored<TPrecision>( fromBf16Bits( bias[k] ) );
                }
            }

            return relativeError( actual, reference );
        }
    }

    TYPED_TEST( LayerNormMetal, MatchesTheReferenceAtEveryWidthAndRowCount )
    {
        for ( const dim_t width : { dim_t{ 1 }, dim_t{ 31 }, dim_t{ 32 }, dim_t{ 33 }, dim_t{ 3840 }, dim_t{ 6912 } } )
        {
            for ( const dim_t rows : { dim_t{ 1 }, dim_t{ 7 } } )
            {
                EXPECT_LE( errorOf<TypeParam::value>( { .width = width, .rows = rows } ), kBar<TypeParam::value> )
                    << width << " wide, " << rows << " rows";
            }
        }
    }

    TYPED_TEST( LayerNormMetal, MatchesTheReferenceWithoutABias )
    {
        EXPECT_LE( errorOf<TypeParam::value>( { .width = 3840, .rows = 3, .with_bias = false } ), kBar<TypeParam::value> );
    }

    // A nearly flat patch of an image: its variance is of epsilon's size, so a fixed epsilon gives another answer, and a variance taken
    // from a mean of squares gives none.
    TYPED_TEST( LayerNormMetal, WeighsAFlatRowAgainstTheConfiguredEpsilon )
    {
        for ( const float epsilon : { 1e-5f, 1e-3f } )
        {
            EXPECT_LE( errorOf<TypeParam::value>( { .width = 6912, .rows = 2, .epsilon = epsilon, .sigma = 0.01f, .mean = 1.0f } ),
                kBar<TypeParam::value> ) << "epsilon " << epsilon;
        }
    }

    TYPED_TEST( LayerNormMetal, ARowWhoseSumsFp16CouldNotHold )
    {
        EXPECT_LE( errorOf<TypeParam::value>( { .width = 6912, .rows = 2, .sigma = 50.0f, .mean = 100.0f } ), kBar<TypeParam::value> );
    }

    TYPED_TEST( LayerNormMetal, RefusesTrainingAndAnAxisThatIsNotTheLast )
    {
        using Norm = LayerNorm<DeviceType::Metal, TypeParam::value>;

        Norm training( "training", LayerNormConfig( shape_t{ 8 } ), Device::Metal( 0 ) );
        EXPECT_THROW( training.build( BuildContext( shape_t{ 1, 3, 8 }, RuntimeMode::Training ) ), std::invalid_argument );

        Norm middle( "middle", LayerNormConfig( std::int64_t{ 1 } ), Device::Metal( 0 ) );
        EXPECT_THROW( middle.build( BuildContext( shape_t{ 2, 3, 8 }, RuntimeMode::Inference, false ) ), std::invalid_argument );
    }

    TEST( LayerNormMetalMemory, ItsPredictionIsWhatABuildAllocates )
    {
        LayerNorm<DeviceType::Metal, TensorDataType::BF16> norm( "norm", LayerNormConfig( shape_t{ 3840 } ), Device::Metal( 0 ) );

        const BuildContext context = BuildContext( shape_t{ 1, 64, 3840 }, RuntimeMode::Inference )
            .withAllocationGranularity( allocationGranularity( Device::Metal( 0 ) ) );
        const MemoryStats priced = norm.getRequiredMemory( context );
        norm.build( context );

        EXPECT_EQ( priced.device_parameter_bytes, norm.getMemoryStats().device_parameter_bytes );
        EXPECT_EQ( priced.device_state_bytes, norm.getMemoryStats().device_state_bytes );
    }
}
