/**
 * @file GatedResidual.Metal.cpp
 * @brief GatedResidual on Metal: each step against double precision, and every residual of Qwen 4's tiny reference.
 *
 * The reference is the CUDA gate's (GatedResidual.Cuda.cpp; Specifications/Dnn/Models/Qwen4/Qwen4.md section 9, Phase 2), and those tests skip when it
 * is absent.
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
        namespace fs = std::filesystem;

        // The tiny reference's geometry: hidden 256, 4 streams, rank 32.
        constexpr dim_t kModelDim = 256;
        constexpr dim_t kStreams = 4;
        constexpr dim_t kRank = 32;
        constexpr dim_t kWidth = kStreams * kModelDim;
        constexpr dim_t kLayers = 4;
        constexpr dim_t kWidestStep = 13;

        const std::vector<std::string> kSteps{
            "prefill0", "prefill1", "decode0", "decode1", "decode2", "decode3", "decode4", "decode5", "decode6", "decode7" };

        // The weights reach either precision as BF16, so both are held to the CUDA gate's BF16 tolerance.
        constexpr double kTolerance = 3e-2;

        GatedResidualConfig config( bool has_injection = true )
        {
            return GatedResidualConfig( kModelDim, kStreams, kRank ).withEpsilon( 1e-6f ).withInjection( has_injection );
        }

        double sigmoid( double x )
        {
            return 1.0 / ( 1.0 + std::exp( -x ) );
        }

        /// output = input . weight^T for rows of `weight`'s columns.
        std::vector<double> project( std::span<const double> input, std::span<const double> weight, std::size_t inputs, std::size_t outputs )
        {
            std::vector<double> output( input.size() / inputs * outputs, 0.0 );

            for ( std::size_t row = 0; row < input.size() / inputs; ++row )
            {
                for ( std::size_t o = 0; o < outputs; ++o )
                {
                    for ( std::size_t i = 0; i < inputs; ++i )
                    {
                        output[row * outputs + o] += input[row * inputs + i] * weight[o * inputs + i];
                    }
                }
            }

            return output;
        }

        template<typename TPrecisionConstant>
        class GatedResidualMetal : public ::testing::Test
        {
        protected:
            static constexpr TensorDataType P = TPrecisionConstant::value;

            using ResidualType = Mila::Dnn::GatedResidual<DeviceType::Metal, P>;
            using DeviceTensor = Tensor<P, MetalMemoryResource>;

            struct Weights
            {
                std::vector<std::uint16_t> norm = randomBf16( kWidth, 81, 0.1f );
                std::vector<std::uint16_t> down = randomBf16( kRank * kWidth, 82, 0.1f );
                std::vector<std::uint16_t> up = randomBf16( kWidth * kRank, 83, 0.4f );
                std::vector<std::uint16_t> inject = randomBf16( kStreams * kWidth, 84, 0.2f );
            };

            static std::unique_ptr<ResidualType> builtResidual( const Weights& weights, dim_t rows, bool has_injection = true )
            {
                auto residual = std::make_unique<ResidualType>( "residual", config( has_injection ), Device::Metal( 0 ) );
                residual->build( BuildContext( shape_t{ rows, kWidth }, RuntimeMode::Inference, false ) );

                load( *residual, "residual.norm", weights.norm, shape_t{ kWidth } );
                load( *residual, "residual.fc_down", weights.down, shape_t{ kRank, kWidth } );
                load( *residual, "residual.fc_up", weights.up, shape_t{ kWidth, kRank } );

                if ( has_injection )
                {
                    load( *residual, "residual.fc_inject", weights.inject, shape_t{ kStreams, kWidth } );
                }

                return residual;
            }

            static void load( ResidualType& residual, const std::string& child, std::span<const std::uint16_t> bits, const shape_t& shape )
            {
                residual.findComponent( child )->loadParameter( "weight", blobOver( bits, shape ) );
            }

            static std::vector<double> stored( std::span<const std::uint16_t> bits )
            {
                std::vector<double> values( bits.size() );
                std::ranges::transform( bits, values.begin(), []( std::uint16_t value ) { return asStored<P>( fromBf16Bits( value ) ); } );

                return values;
            }

            static std::vector<float> read( ResidualType& residual, const DeviceTensor& tensor )
            {
                residual.synchronize();

                return readFloats<P>( tensor );
            }
        };

        TYPED_TEST_SUITE( GatedResidualMetal, Precisions, PrecisionNames );
    }

    TYPED_TEST( GatedResidualMetal, ReadAndInjectAreTheirDefinition )
    {
        constexpr TensorDataType kPrecision = TypeParam::value;
        constexpr dim_t kRows = 6;

        const typename TestFixture::Weights weights;
        auto residual = TestFixture::builtResidual( weights, kRows );

        const auto norm = TestFixture::stored( weights.norm );
        const auto down = TestFixture::stored( weights.down );
        const auto up = TestFixture::stored( weights.up );
        const auto inject = TestFixture::stored( weights.inject );

        for ( const dim_t rows : { kRows, dim_t{ 1 } } )
        {
            const auto count = static_cast<std::size_t>( rows * kWidth );
            const std::vector<float> stream = randomValues( count, 85, 2.0f );
            const std::vector<float> sublayer = randomValues( static_cast<std::size_t>( rows * kModelDim ), 86, 1.0f );
            const auto stored_stream = asStored<kPrecision>( std::span<const float>( stream ) );
            const auto stored_sublayer = asStored<kPrecision>( std::span<const float>( sublayer ) );

            std::vector<double> normed( count );

            for ( std::size_t slice = 0; slice < count / kModelDim; ++slice )
            {
                double squares = 0.0;

                for ( std::size_t h = 0; h < kModelDim; ++h )
                {
                    squares += stored_stream[slice * kModelDim + h] * stored_stream[slice * kModelDim + h];
                }

                for ( std::size_t h = 0; h < kModelDim; ++h )
                {
                    normed[slice * kModelDim + h] = stored_stream[slice * kModelDim + h] / std::sqrt( squares / kModelDim + 1e-6 )
                        * ( 1.0 + norm[slice % kStreams * kModelDim + h] );
                }
            }

            auto activated = project( normed, down, kWidth, kRank );

            for ( double& value : activated )
            {
                value = value / kStreams * sigmoid( value / kStreams );
            }

            const auto raised = project( activated, up, kRank, kWidth );
            auto gates = project( normed, inject, kWidth, kStreams );

            for ( double& value : gates )
            {
                value = 2.0 * sigmoid( value / kStreams );
            }

            std::vector<double> mixed( static_cast<std::size_t>( rows * kModelDim ), 0.0 );
            std::vector<double> updated( count );

            for ( std::size_t i = 0; i < count; ++i )
            {
                const std::size_t slice = i / kModelDim;
                const std::size_t at = slice / kStreams * kModelDim + i % kModelDim;

                mixed[at] += normed[i] * sigmoid( raised[i] ) / kStreams;
                updated[i] = stored_stream[i] + gates[slice] * stored_sublayer[at];
            }

            const auto device_stream = metalTensor<kPrecision>( stream, shape_t{ rows, kWidth } );
            const auto device_sublayer = metalTensor<kPrecision>( sublayer, shape_t{ rows, kModelDim } );

            const double errors[] = {
                relativeError( TestFixture::read( *residual, residual->read( device_stream ) ), mixed ),
                relativeError( TestFixture::read( *residual, residual->injectionWeights() ), gates ),
                relativeError( TestFixture::read( *residual, residual->inject( device_stream, device_sublayer ) ), updated ) };

            std::cout << std::format( "[ GatedResidual Metal ] {} rows: mixed {:.2e}, gates {:.2e}, updated {:.2e}\n", rows, errors[0], errors[1], errors[2] );

            // The norm and two projections each round before the mix.
            EXPECT_LE( errors[0], 2.0 * kBar<kPrecision> ) << "mixed, " << rows << " rows";
            EXPECT_LE( errors[1], kBar<kPrecision> ) << "gates, " << rows << " rows";
            EXPECT_LE( errors[2], kBar<kPrecision> ) << "updated stream, " << rows << " rows";
        }
    }

    // The write adds to the stream as it entered, never to the normalized one.
    TYPED_TEST( GatedResidualMetal, AZeroSublayerOutputLeavesTheStreamUnchanged )
    {
        const typename TestFixture::Weights weights;
        auto residual = TestFixture::builtResidual( weights, 3 );

        const auto stream = metalTensor<TypeParam::value>( randomValues( 3 * kWidth, 87, 2.0f ), shape_t{ 3, kWidth } );
        const auto zeros = metalTensor<TypeParam::value>( std::vector<float>( 3 * kModelDim, 0.0f ), shape_t{ 3, kModelDim } );

        ( void )residual->read( stream );

        EXPECT_EQ( TestFixture::read( *residual, residual->inject( stream, zeros ) ), readFloats<TypeParam::value>( stream ) );
    }

    // A decode of several tokens reads each row as one token alone does.
    TYPED_TEST( GatedResidualMetal, EachRowOfADecodeIsAOneTokenRead )
    {
        constexpr TensorDataType kPrecision = TypeParam::value;
        constexpr dim_t kRows = 8;

        const typename TestFixture::Weights weights;
        auto residual = TestFixture::builtResidual( weights, kRows );
        const std::vector<float> stream = randomValues( kRows * kWidth, 88, 2.0f );
        const auto together = metalTensor<kPrecision>( stream, shape_t{ kRows, kWidth } );

        const auto mixed = TestFixture::read( *residual, residual->decodeTokens( together ) );
        const auto gates = TestFixture::read( *residual, residual->injectionWeights() );

        for ( dim_t row = 0; row < kRows; ++row )
        {
            const auto one = metalTensor<kPrecision>( std::span( stream ).subspan( static_cast<std::size_t>( row * kWidth ), kWidth ), shape_t{ 1, kWidth } );
            const auto expected = TestFixture::read( *residual, residual->read( one ) );
            const auto expected_gates = TestFixture::read( *residual, residual->injectionWeights() );

            const std::vector<double> reference( expected.begin(), expected.end() );
            const std::vector<double> reference_gates( expected_gates.begin(), expected_gates.end() );

            EXPECT_LE( relativeError( std::span( mixed ).subspan( static_cast<std::size_t>( row * kModelDim ), kModelDim ), reference ), 2.0 * kBar<kPrecision> ) << row;
            EXPECT_LE( relativeError( std::span( gates ).subspan( static_cast<std::size_t>( row * kStreams ), kStreams ), reference_gates ), kBar<kPrecision> ) << row;
        }
    }

    TYPED_TEST( GatedResidualMetal, InjectIsRefusedBeforeAReadAndOnAReadOnlyResidual )
    {
        const typename TestFixture::Weights weights;
        const auto stream = metalTensor<TypeParam::value>( randomValues( 2 * kWidth, 89, 1.0f ), shape_t{ 2, kWidth } );
        const auto sublayer = metalTensor<TypeParam::value>( randomValues( 2 * kModelDim, 90, 1.0f ), shape_t{ 2, kModelDim } );

        auto residual = TestFixture::builtResidual( weights, 2 );
        EXPECT_THROW( ( void )residual->inject( stream, sublayer ), std::invalid_argument );

        auto read_only = TestFixture::builtResidual( weights, 2, false );
        ( void )read_only->read( stream );
        EXPECT_THROW( ( void )read_only->inject( stream, sublayer ), std::logic_error );
    }

    namespace
    {
        template<typename TPrecisionConstant>
        class GatedResidualMetalReference : public GatedResidualMetal<TPrecisionConstant>
        {
        protected:
            using Base = GatedResidualMetal<TPrecisionConstant>;

            void SetUp() override
            {
                const fs::path directory = fs::path( TEST_DATA_DIR ) / "Models" / "Qwen4" / "qwen4_tiny_moe";

                if ( !fs::exists( directory / "qwen4_tiny_moe_reference.safetensors" ) || !fs::exists( directory / "weights_fp32.safetensors" ) )
                {
                    GTEST_SKIP() << "Qwen 4 tiny reference not present in: " << directory.string();
                }

                capture_ = std::make_unique<Serialization::WeightsReader>( directory / "qwen4_tiny_moe_reference.safetensors" );
                weights_ = std::make_unique<Serialization::WeightsReader>( directory / "weights_fp32.safetensors" );
            }

            struct Captured
            {
                std::vector<float> values;
                shape_t shape;
            };

            static Captured fp32( Serialization::WeightsReader& reader, const std::string& name )
            {
                const auto blob = reader.template readTensorBlob<CpuMemoryResource>( name );
                Captured captured{ {}, blob.getMetadata().shape };
                captured.values.resize( blob.sizeBytes() / sizeof( float ) );
                std::memcpy( captured.values.data(), blob.data(), blob.sizeBytes() );

                return captured;
            }

            Captured captured( const std::string& name )
            {
                return fp32( *capture_, name );
            }

            typename Base::DeviceTensor onDevice( const std::string& name )
            {
                const Captured from = captured( name );

                return metalTensor<Base::P>( from.values, from.shape );
            }

            std::unique_ptr<typename Base::ResidualType> loadedResidual( const std::string& source, bool has_injection )
            {
                auto residual = std::make_unique<typename Base::ResidualType>( "residual", config( has_injection ), Device::Metal( 0 ) );
                residual->build( BuildContext( shape_t{ kWidestStep, kWidth }, RuntimeMode::Inference, false ) );

                const auto load = [&]( const std::string& child, const std::string& name )
                {
                    const Captured from = fp32( *weights_, source + name );
                    std::vector<std::uint16_t> bits( from.values.size() );
                    std::ranges::transform( from.values, bits.begin(), toBf16Bits );

                    Base::load( *residual, child, bits, from.shape );
                };

                load( "residual.norm", ".hc_norm.weight" );
                load( "residual.fc_down", ".input_mix_weight_down.weight" );
                load( "residual.fc_up", ".input_mix_weight_up.weight" );

                if ( has_injection )
                {
                    load( "residual.fc_inject", ".block_inject_weight.weight" );
                }

                return residual;
            }

            /// Largest error beyond tolerance, as a multiple of the tolerance; at most 1 passes.
            static double worstToleranceMultiple( std::span<const float> actual, std::span<const float> expected )
            {
                if ( actual.size() != expected.size() )
                {
                    throw std::invalid_argument( std::format( "{} values against {} captured", actual.size(), expected.size() ) );
                }

                double worst = 0.0;

                for ( std::size_t i = 0; i < expected.size(); ++i )
                {
                    const double difference = std::abs( static_cast<double>( actual[i] ) - expected[i] );

                    worst = std::max( worst, difference / ( kTolerance + kTolerance * std::abs( static_cast<double>( expected[i] ) ) ) );
                }

                return worst;
            }

            std::unique_ptr<Serialization::WeightsReader> capture_;
            std::unique_ptr<Serialization::WeightsReader> weights_;
        };

        TYPED_TEST_SUITE( GatedResidualMetalReference, Precisions, PrecisionNames );
    }

    TYPED_TEST( GatedResidualMetalReference, EveryResidualOfEveryStepMatchesTheCapture )
    {
        double worst = 0.0;
        std::string worst_at;

        for ( dim_t layer = 0; layer < kLayers; ++layer )
        {
            for ( const bool attention : { true, false } )
            {
                const std::string kind = attention ? "attn_residual" : "mlp_residual";
                auto residual = this->loadedResidual( std::format( "model.layers.{}.{}", layer, attention ? "attn_hyper_connection" : "mlp_hyper_connection" ), true );

                for ( const std::string& step : kSteps )
                {
                    const std::string prefix = std::format( "{}.layer{}.", step, layer );
                    const auto stream = this->onDevice( prefix + kind + ".stream" );
                    const auto sublayer = this->onDevice( prefix + ( attention ? "mixer" : "mlp" ) );

                    const auto check = [&]( const std::vector<float>& actual, const std::string& name )
                    {
                        const double error = this->worstToleranceMultiple( actual, this->captured( name ).values );

                        EXPECT_LE( error, 1.0 ) << name;

                        if ( error > worst )
                        {
                            worst = error;
                            worst_at = name;
                        }
                    };

                    check( this->read( *residual, residual->read( stream ) ), prefix + kind + ".mixed" );
                    check( this->read( *residual, residual->injectionWeights() ), prefix + kind + ".injection" );

                    // The stream the next residual, or the next layer, reads.
                    check( this->read( *residual, residual->inject( stream, sublayer ) ), prefix + ( attention ? "mlp_residual.stream" : "output" ) );
                }
            }
        }

        std::cout << std::format( "[ GatedResidual Metal gate ] worst error {:.3f} x tolerance, at {}\n", worst, worst_at );
    }

    TYPED_TEST( GatedResidualMetalReference, TheFinalMixerMatchesTheCaptureAtEveryStep )
    {
        auto mixer = this->loadedResidual( "model.hyper_connection_mixer", false );

        for ( const std::string& step : kSteps )
        {
            const auto stream = this->onDevice( step + ".final_mixer.stream" );

            EXPECT_LE( this->worstToleranceMultiple( this->read( *mixer, mixer->read( stream ) ), this->captured( step + ".final_mixer.mixed" ).values ), 1.0 ) << step;
        }
    }
}
