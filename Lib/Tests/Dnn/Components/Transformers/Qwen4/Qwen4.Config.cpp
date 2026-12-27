/**
 * @file Qwen4.Config.cpp
 * @brief Config-archetype tests for Qwen4Config (see Specifications/Tests/Testing.md), on the tiny reference's geometry.
 *
 * The geometry is the one Lib/Tools/Converters/Qwen4/hf_qwen4_tiny_reference.py writes for --variant moe.
 */

#include <gtest/gtest.h>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

import Mila;
import nlohmann.json;

namespace Mila::Tests::Dnn::Components::Transformers::Qwen4
{
    using namespace Mila::Dnn;

    namespace
    {
        NgramEmbeddingConfig tinyNgram()
        {
            std::vector<std::int64_t> sizes{ 1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049,
                1051, 1061, 1063, 1069, 1087, 1091, 1093, 1097 };
            std::vector<std::int64_t> offsets( sizes.size(), 0 );

            for ( std::size_t i = 1; i < sizes.size(); ++i )
            {
                offsets[ i ] = offsets[ i - 1 ] + sizes[ i - 1 ];
            }

            return NgramEmbeddingConfig( 3, 8, 256, 5 ).withHashConstants(
                { 4295158889762567, 35454616657218897, 19285316470915801 }, sizes, offsets, 16896 );
        }

        Qwen4Config tinyMoe()
        {
            return Qwen4Config( 256, 4 )
                .withVocabularyLength( 256 )
                .withMaxSequenceLength( 64 )
                .withRMSNormEpsilon( 1e-6f )
                .withEosTokenId( 5 )
                .withAttention( 4, 2, 128 )
                .withRoPE( 1e7f, 0.25f )
                .withFullAttentionLayers( { 3 } )
                .withIndexer( 4, 64, 8, 4 )
                .withDeltaNet( 2, 4, 128, 4 )
                .withStreams( 4, 32 )
                .withPerLayerEmbedding( 1, tinyNgram(), 4 )
                .withMixtureOfExperts( 8, 2, 64, 64 );
        }

        std::filesystem::path tinyWeightsPath()
        {
            return std::filesystem::path( TEST_DATA_DIR ) / "Models" / "Qwen4" / "qwen4_tiny_moe" / "qwen4_tiny_moe_fp32.bin";
        }
    }

    // The converter's settings of the tiny model, read as a load reads them, give the geometry the tests build by hand.
    TEST( Qwen4ConfigTests, FromModelSettings_OfTheTinyWeights_IsTheTinyGeometry )
    {
        if ( !std::filesystem::exists( tinyWeightsPath() ) )
        {
            GTEST_SKIP() << "Qwen 4 tiny weights not present at: " << tinyWeightsPath().string();
        }

        const Serialization::WeightsReader reader( tinyWeightsPath() );
        const Qwen4Config read = Qwen4Config::fromModelSettings( reader.getModelSettings() );
        const Qwen4Config expected = tinyMoe();

        EXPECT_EQ( read.toString(), expected.toString() );
        EXPECT_EQ( read.getMaxSequenceLength(), expected.getMaxSequenceLength() );
        EXPECT_FLOAT_EQ( read.getRMSNormEpsilon(), expected.getRMSNormEpsilon() );
        EXPECT_EQ( read.getEosTokenId(), expected.getEosTokenId() );
        EXPECT_FLOAT_EQ( read.getRoPETheta(), expected.getRoPETheta() );
        EXPECT_FLOAT_EQ( read.getPartialRotaryFactor(), expected.getPartialRotaryFactor() );
        EXPECT_EQ( read.getFullAttentionLayers(), expected.getFullAttentionLayers() );
        EXPECT_EQ( read.getIndexerBudget(), expected.getIndexerBudget() );
        EXPECT_EQ( read.getIndexerCompressRatio(), expected.getIndexerCompressRatio() );
        EXPECT_EQ( read.getLinearConvKernelDim(), expected.getLinearConvKernelDim() );
        EXPECT_EQ( read.getPerLayerEmbeddingLayers(), expected.getPerLayerEmbeddingLayers() );

        const NgramEmbeddingConfig read_ngram = read.getPerLayerEmbeddingConfig( 1 ).getNgramConfig();
        const NgramEmbeddingConfig expected_ngram = expected.getPerLayerEmbeddingConfig( 1 ).getNgramConfig();

        EXPECT_EQ( read_ngram.getMultipliers(), expected_ngram.getMultipliers() );
        EXPECT_EQ( read_ngram.getHeadVocabSizes(), expected_ngram.getHeadVocabSizes() );
        EXPECT_EQ( read_ngram.getHeadOffsets(), expected_ngram.getHeadOffsets() );
        EXPECT_EQ( read_ngram.getTableRows(), expected_ngram.getTableRows() );
        EXPECT_EQ( read_ngram.getEmbeddingDim(), expected_ngram.getEmbeddingDim() );
        EXPECT_EQ( read.getPerLayerEmbeddingConfig( 1 ).getConvKernelWidth(), 4 );
    }

    // What the network does not build, and settings that are not Qwen 4's, are refused by name.
    TEST( Qwen4ConfigTests, FromModelSettings_RefusesWhatThisNetworkDoesNotBuild )
    {
        if ( !std::filesystem::exists( tinyWeightsPath() ) )
        {
            GTEST_SKIP() << "Qwen 4 tiny weights not present at: " << tinyWeightsPath().string();
        }

        const nlohmann::json settings = Serialization::WeightsReader( tinyWeightsPath() ).getModelSettings();

        auto with = [&]( const std::string& key, const nlohmann::json& value )
        {
            nlohmann::json changed = settings;
            changed[ key ] = value;

            return changed;
        };

        nlohmann::json without_rows = settings;
        without_rows.erase( "ple_layer_1_table_rows" );

        EXPECT_NO_THROW( (void)Qwen4Config::fromModelSettings( settings ) );
        EXPECT_THROW( (void)Qwen4Config::fromModelSettings( with( "architecture", "qwen" ) ), std::runtime_error );
        EXPECT_THROW( (void)Qwen4Config::fromModelSettings( with( "mixture_of_experts", false ) ), std::runtime_error );
        EXPECT_THROW( (void)Qwen4Config::fromModelSettings( with( "linear_output_gate", "silu" ) ), std::runtime_error );
        EXPECT_THROW( (void)Qwen4Config::fromModelSettings( with( "num_layers", "4" ) ), std::runtime_error );
        EXPECT_THROW( (void)Qwen4Config::fromModelSettings( without_rows ), std::runtime_error );
        EXPECT_THROW( (void)Qwen4Config::fromModelSettings( with( "full_attention_layers", "4" ) ), std::invalid_argument );
    }

    TEST( Qwen4ConfigTests, TinyMoe_Validates )
    {
        EXPECT_NO_THROW( tinyMoe().validate() );
    }

    TEST( Qwen4ConfigTests, DerivedGeometry_MatchesTheTinyReference )
    {
        const Qwen4Config config = tinyMoe();

        EXPECT_EQ( config.getStreamWidth(), 4 * 256 );
        EXPECT_EQ( config.getRotaryDim(), 32 );
        EXPECT_EQ( config.getPackedQKVWidth(), 2 * 4 * 128 + 2 * 2 * 128 );
        EXPECT_EQ( config.getAttentionPackedQKVWidth(), 4 * 128 + 2 * 2 * 128 );
        EXPECT_EQ( config.getDeltaNetKeyWidth(), 2 * 128 );
        EXPECT_EQ( config.getDeltaNetValueWidth(), 4 * 128 );
        EXPECT_EQ( config.getNumFullAttentionLayers(), 1 );
    }

    TEST( Qwen4ConfigTests, FullAttentionLayers_AreThoseListed )
    {
        const Qwen4Config config = tinyMoe();

        EXPECT_FALSE( config.isFullAttentionLayer( 0 ) );
        EXPECT_FALSE( config.isFullAttentionLayer( 2 ) );
        EXPECT_TRUE( config.isFullAttentionLayer( 3 ) );
    }

    TEST( Qwen4ConfigTests, PerLayerEmbedding_IsBeforeItsLayerOnly )
    {
        const Qwen4Config config = tinyMoe();

        EXPECT_EQ( config.getPerLayerEmbeddingLayers(), ( std::vector<dim_t>{ 1 } ) );
        EXPECT_FALSE( config.hasPerLayerEmbedding( 0 ) );

        const PerLayerEmbeddingConfig ple = config.getPerLayerEmbeddingConfig( 1 );

        EXPECT_EQ( ple.getStreamWidth(), 4 * 256 );
        EXPECT_EQ( ple.getConvKernelWidth(), 4 );
        EXPECT_EQ( ple.getNgramConfig().getTableRows(), 16896 );
        EXPECT_THROW( (void)config.getPerLayerEmbeddingConfig( 0 ), std::out_of_range );
    }

    TEST( Qwen4ConfigTests, RouterConfig_IsTheBareChain )
    {
        const RouterConfig router = tinyMoe().getRouterConfig();

        EXPECT_FALSE( router.hasLearnedScales() );
        EXPECT_EQ( router.getNumExperts(), 8 );
        EXPECT_EQ( router.getTopK(), 2 );
    }

    TEST( Qwen4ConfigTests, FinalMixer_IsReadOnly )
    {
        EXPECT_TRUE( tinyMoe().getResidualConfig().hasInjection() );
        EXPECT_FALSE( tinyMoe().getFinalMixerConfig().hasInjection() );
    }

    TEST( Qwen4ConfigTests, Validate_RefusesWhatTheRouterCannotDo )
    {
        EXPECT_THROW( tinyMoe().withMixtureOfExperts( 8, 2, 64, 64, false ).validate(), std::invalid_argument );
    }

    TEST( Qwen4ConfigTests, Validate_RefusesUnsetGeometry )
    {
        EXPECT_THROW( Qwen4Config( 256, 4 ).validate(), std::invalid_argument );
        EXPECT_THROW( tinyMoe().withFullAttentionLayers( {} ).validate(), std::invalid_argument );
        EXPECT_THROW( tinyMoe().withFullAttentionLayers( { 4 } ).validate(), std::invalid_argument );
        EXPECT_THROW( tinyMoe().withEosTokenId( 256 ).validate(), std::invalid_argument );
        EXPECT_THROW( tinyMoe().withPerLayerEmbedding( 4, tinyNgram(), 4 ).validate(), std::invalid_argument );
    }

    TEST( Qwen4ConfigTests, Metadata_RoundTripPreservesTheScalarGeometry )
    {
        Qwen4Config restored( 1, 1 );

        restored.fromMetadata( tinyMoe().toMetadata() );

        EXPECT_EQ( restored.getModelDim(), 256 );
        EXPECT_EQ( restored.getNumLayers(), 4 );
        EXPECT_EQ( restored.getStreams(), 4 );
        EXPECT_EQ( restored.getStreamRank(), 32 );
        EXPECT_EQ( restored.getNumExperts(), 8 );
        EXPECT_EQ( restored.getSharedExpertHiddenDimension(), 64 );
        EXPECT_EQ( restored.getEosTokenId(), 5 );
        EXPECT_FLOAT_EQ( restored.getPartialRotaryFactor(), 0.25f );
    }
}
