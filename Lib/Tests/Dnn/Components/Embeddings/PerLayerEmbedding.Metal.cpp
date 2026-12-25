/**
 * @file PerLayerEmbedding.Metal.cpp
 * @brief PerLayerEmbedding on Metal: its two steps against double precision, Qwen 4's tiny reference, and its table read from a file.
 *
 * The reference is the CUDA gate's (PerLayerEmbedding.Cuda.cpp), and the tests that need it skip when it is absent.
 */

#include <gtest/gtest.h>

import Mila;
import std;
import Serialization.Tensor;

#include "../MetalReference.h"
#include "NgramTable.Metal.h"

namespace Mila::Tests::Dnn::Components::Embeddings
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Tests::Dnn::MetalReference;
    using namespace Mila::Tests::Dnn::NgramTableMetal;

    namespace
    {
        namespace fs = std::filesystem;

        // The tiny reference: hidden 256, 4 streams, a kernel-4 convolution.
        constexpr dim_t kModelDim = 256;
        constexpr dim_t kStreams = 4;
        constexpr dim_t kStreamWidth = kModelDim * kStreams;
        constexpr dim_t kConvKernel = 4;

        // The CUDA gate's BF16 tolerance, for both precisions.
        constexpr double kTolerance = 3e-2;

        fs::path tableFilePath()
        {
            return captureDirectory() / "ngram_table.tf_layer_1.safetensors";
        }

        double sigmoid( double x )
        {
            return 1.0 / ( 1.0 + std::exp( -x ) );
        }

        template<typename TPrecisionConstant>
        class PerLayerEmbeddingMetal : public ::testing::Test
        {
        };

        TYPED_TEST_SUITE( PerLayerEmbeddingMetal, Precisions, PrecisionNames );
    }

    // A width that is not a multiple of a SIMD-group's 32 lanes, and one stream whose score is exactly zero.
    TYPED_TEST( PerLayerEmbeddingMetal, GateAndCombineAreTheirDefinition )
    {
        constexpr TensorDataType kPrecision = TypeParam::value;
        constexpr std::size_t kRows = 5;
        constexpr std::size_t kWidth = 300;
        constexpr std::size_t kGates = 3;
        constexpr std::size_t kCount = kRows * kGates * kWidth;

        const auto ngram = NgramEmbeddingConfig( 3, 2, 8, 0 ).withHashConstants( { 3, 5, 7 }, { 7, 11, 13, 17 }, { 0, 7, 18, 31 }, 48 );
        auto context = createExecutionContext( Device::Metal( 0 ) );
        const typename OperationTraits<OperationType::PerLayerEmbeddingOp, DeviceType::Metal, kPrecision>::type operation(
            context.get(), PerLayerEmbeddingConfig( kWidth, kGates, ngram, 4 ) );

        const shape_t shape{ static_cast<dim_t>( kRows ), static_cast<dim_t>( kGates * kWidth ) };
        std::vector<float> key = randomValues( kCount, 61, 1.0f );
        const std::vector<float> query = randomValues( kCount, 62, 1.0f );
        const std::vector<float> value = randomValues( kRows * kWidth, 63, 1.0f );
        const std::vector<float> stream = randomValues( kCount, 64, 2.0f );
        const std::vector<float> convolved = randomValues( kCount, 65, 2.0f );

        std::fill_n( key.begin() + 4 * kWidth, kWidth, 0.0f );

        const auto device_key = metalTensor<kPrecision>( key, shape );
        const auto device_query = metalTensor<kPrecision>( query, shape );
        const auto device_value = metalTensor<kPrecision>( value, shape_t{ static_cast<dim_t>( kRows ), static_cast<dim_t>( kWidth ) } );
        const auto device_stream = metalTensor<kPrecision>( stream, shape );
        const auto device_convolved = metalTensor<kPrecision>( convolved, shape );

        Tensor<kPrecision, MetalMemoryResource> gated( Device::Metal( 0 ), shape );
        Tensor<kPrecision, MetalMemoryResource> output( Device::Metal( 0 ), shape );

        operation.gate( device_key, device_query, device_value, gated );
        operation.combine( device_stream, gated, device_convolved, output );
        context->synchronize();

        const std::vector<float> actual_gated = readFloats<kPrecision>( gated );
        std::vector<double> expected_gated( kCount );
        std::vector<double> expected_output( kCount );

        for ( std::size_t gate = 0; gate < kRows * kGates; ++gate )
        {
            double score = 0.0;

            for ( std::size_t h = 0; h < kWidth; ++h )
            {
                score += asStored<kPrecision>( key[gate * kWidth + h] ) * asStored<kPrecision>( query[gate * kWidth + h] );
            }

            score /= std::sqrt( static_cast<double>( kWidth ) );
            const double opening = score == 0.0 ? 0.5 : sigmoid( std::copysign( std::sqrt( std::max( std::abs( score ), 1e-6 ) ), score ) );

            for ( std::size_t h = 0; h < kWidth; ++h )
            {
                const std::size_t at = gate * kWidth + h;
                const double c = asStored<kPrecision>( convolved[at] );

                expected_gated[at] = opening * asStored<kPrecision>( value[gate / kGates * kWidth + h] );

                // On the gated values the kernel read, so this bar is one rounding's too.
                expected_output[at] = asStored<kPrecision>( stream[at] ) + ( static_cast<double>( actual_gated[at] ) + c * sigmoid( c ) );
            }
        }

        EXPECT_LE( relativeError( actual_gated, expected_gated ), kBar<kPrecision> );

        // A score of exactly zero opens the gate to exactly a half.
        for ( std::size_t h = 0; h < kWidth; ++h )
        {
            EXPECT_EQ( actual_gated[4 * kWidth + h], asStored<kPrecision>( static_cast<float>( expected_gated[4 * kWidth + h] ) ) ) << h;
        }

        EXPECT_LE( relativeError( readFloats<kPrecision>( output ), expected_output ), kBar<kPrecision> );

        Tensor<kPrecision, MetalMemoryResource> fewer( Device::Metal( 0 ), shape_t{ 2, static_cast<dim_t>( kGates * kWidth ) } );
        EXPECT_THROW( operation.gate( device_key, device_query, device_value, fewer ), std::invalid_argument );
        EXPECT_THROW( operation.combine( device_stream, gated, device_convolved, fewer ), std::invalid_argument );
    }

    namespace
    {
        template<typename TPrecisionConstant>
        class PerLayerEmbeddingMetalReference : public ::testing::Test
        {
        protected:
            static constexpr TensorDataType P = TPrecisionConstant::value;

            using DeviceEmbeddingType = PerLayerEmbedding<DeviceType::Metal, P>;
            using FileEmbeddingType = PerLayerEmbedding<DeviceType::Metal, P, EmbeddingTableResidency::File>;
            using DeviceTensor = Tensor<P, MetalMemoryResource>;

            void SetUp() override
            {
                if ( !fs::exists( capturePath() ) || !fs::exists( captureDirectory() / "weights_fp32.safetensors" ) || !fs::exists( tableFilePath() ) )
                {
                    GTEST_SKIP() << "Qwen 4 tiny reference not present at: " << captureDirectory().string();
                }

                capture_ = std::make_unique<Serialization::WeightsReader>( capturePath() );
                weights_ = std::make_unique<Serialization::WeightsReader>( captureDirectory() / "weights_fp32.safetensors" );
                tokens_ = valuesOf<std::int32_t>( *capture_, "tokens" );
            }

            /// Every weight but the table loaded from the capture.
            template<typename TEmbedding>
            std::unique_ptr<TEmbedding> loaded( dim_t decode_tokens = 1 )
            {
                auto embedding = std::make_unique<TEmbedding>( "ple",
                    PerLayerEmbeddingConfig( kModelDim, kStreams, captureNgramConfig(), kConvKernel ).withEpsilon( 1e-6f ), Device::Metal( 0 ) );
                embedding->build( BuildContext( shape_t{ 1, kWidestStep, kStreamWidth }, RuntimeMode::Inference, false ).withDecodeTokens( decode_tokens ) );

                loadChild<typename TEmbedding::LinearType>( *embedding, "ple.fc_key_proj", "key_proj" );
                loadChild<typename TEmbedding::LinearType>( *embedding, "ple.fc_value_proj", "value_proj" );
                loadChild<typename TEmbedding::RmsNormType>( *embedding, "ple.norm_key", "norm_key" );
                loadChild<typename TEmbedding::RmsNormType>( *embedding, "ple.norm_query", "norm_query" );
                loadChild<typename TEmbedding::RmsNormType>( *embedding, "ple.norm_conv", "norm_conv" );
                loadChild<typename TEmbedding::CausalConv1dType>( *embedding, "ple.conv", "conv1d" );

                return embedding;
            }

            template<typename TChild, typename TEmbedding>
            void loadChild( TEmbedding& embedding, const std::string& child, const std::string& source )
            {
                auto& component = *embedding.findComponent( child );
                auto& parameter = *static_cast<DeviceTensor*>( component.getParameters().at( 0 ) );
                const auto values = valuesOf<float>( *weights_, std::format( "model.layers.1.ple.{}.weight", source ) );

                ASSERT_EQ( parameter.size(), static_cast<dim_t>( values.size() ) ) << child;

                embedding.synchronize();
                fill( parameter, std::span<const float>( values ) );
            }

            DeviceInt32 idsAt( dim_t first, dim_t length ) const
            {
                return idTensor( std::span( tokens_ ).subspan( static_cast<std::size_t>( first ), static_cast<std::size_t>( length ) ) );
            }

            /// The step's stream entering layer index 1.
            DeviceTensor streamOf( const Step& step ) const
            {
                return metalTensor<P>( valuesOf<float>( *capture_, step.name + ".layer1.input" ), shape_t{ 1, step.length, kStreamWidth } );
            }

            template<typename TEmbedding>
            std::vector<std::vector<float>> runCaptureSteps( TEmbedding& embedding )
            {
                std::vector<std::vector<float>> outputs;

                for ( const Step& step : captureSteps() )
                {
                    const auto ids = idsAt( step.first, step.length );
                    const auto stream = streamOf( step );

                    if ( step.length == 1 )
                    {
                        embedding.prepareDecode( ids );
                    }

                    const auto& output = step.length > 1 ? embedding.prefill( stream, ids, step.first ) : embedding.decode( stream, ids, step.first );

                    embedding.synchronize();
                    outputs.push_back( readFloats<P>( output ) );
                }

                return outputs;
            }

            std::unique_ptr<Serialization::WeightsReader> capture_;
            std::unique_ptr<Serialization::WeightsReader> weights_;
            std::vector<std::int32_t> tokens_;
        };

        TYPED_TEST_SUITE( PerLayerEmbeddingMetalReference, Precisions, PrecisionNames );
    }

    // The stream leaving the embedding is the stream entering it plus the captured output, at both prefill chunks and every decode
    // step: the n-gram history and the convolution's rows carry across all of them.
    TYPED_TEST( PerLayerEmbeddingMetalReference, EveryStepMatchesTheCapture )
    {
        auto embedding = this->template loaded<typename TestFixture::DeviceEmbeddingType>();
        loadValues( embedding->ngram(), valuesOf<float>( *this->capture_, "weights.layer1.ple.ngram_table" ) );

        const auto outputs = this->runCaptureSteps( *embedding );
        const auto steps = captureSteps();
        double worst = 0.0;
        double largest_added = 0.0;

        for ( std::size_t i = 0; i < steps.size(); ++i )
        {
            const auto entering = valuesOf<float>( *this->capture_, steps[i].name + ".layer1.input" );
            const auto added = valuesOf<float>( *this->capture_, steps[i].name + ".layer1.ple.output" );

            ASSERT_EQ( outputs[i].size(), entering.size() );

            for ( std::size_t j = 0; j < entering.size(); ++j )
            {
                const double expected = static_cast<double>( entering[j] ) + added[j];
                const double error = std::abs( outputs[i][j] - expected ) / ( kTolerance + kTolerance * std::abs( expected ) );

                EXPECT_LE( error, 1.0 ) << steps[i].name << " at " << j;
                worst = std::max( worst, error );
                largest_added = std::max( largest_added, std::abs( static_cast<double>( added[j] ) ) );
            }
        }

        EXPECT_GT( largest_added, 10.0 * kTolerance ) << "the embedding adds too little for the tolerance to see";
        std::cout << std::format( "[ PerLayerEmbedding Metal gate ] worst error {:.3f} x tolerance, largest added {:.3f}\n", worst, largest_added );
    }

    // What the file changes is where the rows are read from, not what is computed: every step, bit for bit.
    TYPED_TEST( PerLayerEmbeddingMetalReference, AFileTableEqualsTheSameTableOnTheDevice )
    {
        Serialization::WeightsReader file( tableFilePath() );
        const auto codes = valuesOf<std::uint8_t>( file, "weight" );
        const float scale = valuesOf<float>( file, "weight_scale" ).at( 0 );

        std::vector<float> table( codes.size() );
        std::ranges::transform( codes, table.begin(), [scale]( std::uint8_t code ) { return decodeE4M3( code ) * scale; } );

        auto on_device = this->template loaded<typename TestFixture::DeviceEmbeddingType>();
        loadValues( on_device->ngram(), table );

        auto from_file = this->template loaded<typename TestFixture::FileEmbeddingType>();
        from_file->mapTable( tableFilePath() );

        EXPECT_EQ( this->runCaptureSteps( *from_file ), this->runCaptureSteps( *on_device ) );
    }

    TYPED_TEST( PerLayerEmbeddingMetalReference, AFileTableNotYetMappedIsRefused )
    {
        auto embedding = this->template loaded<typename TestFixture::FileEmbeddingType>();
        const Step first = captureSteps().front();

        EXPECT_THROW( ( void )embedding->prefill( this->streamOf( first ), this->idsAt( first.first, first.length ), 0 ), std::logic_error );
    }

    // Tokens decoded together and kept in part leave the state one at a time leaves: the step after them is the same.
    TYPED_TEST( PerLayerEmbeddingMetalReference, DraftedTokensAdvanceTheStateByThoseThatStay )
    {
        const auto table = valuesOf<float>( *this->capture_, "weights.layer1.ple.ngram_table" );
        const auto steps = captureSteps();

        auto drafted = this->template loaded<typename TestFixture::DeviceEmbeddingType>( 3 );
        auto stepped = this->template loaded<typename TestFixture::DeviceEmbeddingType>();

        for ( auto* embedding : { drafted.get(), stepped.get() } )
        {
            loadValues( embedding->ngram(), table );

            for ( std::size_t i = 0; i < 2; ++i )
            {
                ( void )embedding->prefill( this->streamOf( steps[i] ), this->idsAt( steps[i].first, steps[i].length ), steps[i].first );
            }

            embedding->synchronize();
        }

        std::vector<float> three;

        for ( std::size_t i = 2; i < 5; ++i )
        {
            const auto one = valuesOf<float>( *this->capture_, steps[i].name + ".layer1.input" );
            three.insert( three.end(), one.begin(), one.end() );
        }

        const auto stream = metalTensor<TypeParam::value>( three, shape_t{ 1, 3, kStreamWidth } );
        const auto& output = drafted->decodeTokens( stream, this->idsAt( steps[2].first, 3 ), steps[2].first );
        drafted->synchronize();
        const auto together = readFloats<TypeParam::value>( output );
        drafted->advanceState( 2 );

        const auto decode = [&]( auto& embedding, const Step& step )
        {
            const auto one = this->streamOf( step );
            const auto ids = this->idsAt( step.first, 1 );
            const auto& result = embedding.decode( one, ids, step.first );
            embedding.synchronize();

            return readFloats<TypeParam::value>( result );
        };

        for ( std::size_t i = 0; i < 2; ++i )
        {
            const auto expected = decode( *stepped, steps[2 + i] );
            const std::vector<double> reference( expected.begin(), expected.end() );

            EXPECT_LE( relativeError( std::span( together ).subspan( i * kStreamWidth, kStreamWidth ), reference ), kBar<TypeParam::value> ) << i;
        }

        EXPECT_EQ( decode( *drafted, steps[4] ), decode( *stepped, steps[4] ) );
    }
}
