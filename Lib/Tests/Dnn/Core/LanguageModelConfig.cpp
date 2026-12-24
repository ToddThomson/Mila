/**
 * @file LanguageModelConfig.cpp
 * @brief Contract tests for the stored-weights quantization rule.
 *
 * requireStoredQuantizationMatches is the one place every family decides whether the weights
 * on disk may be loaded by the policy the build compiled for. It was previously authored
 * inline in two families and absent from the other two, and its failure mode is silent: the
 * wrong answer produces a model that loads, runs, and is wrong. Device-free and fixture-free,
 * so it rides the CPU-only CI gate.
 */

#include <gtest/gtest.h>
#include <stdexcept>
#include <string>
#include <string_view>

import Mila;

namespace Mila::Tests::Dnn::Core
{
    using namespace Mila::Dnn;

    namespace
    {
        constexpr const char* kCaller = "TestModel::load";
        constexpr const char* kPath = "weights.safetensors";

        void check( std::string_view stored, WeightQuantization requested )
        {
            requireStoredQuantizationMatches( kCaller, kPath, stored, requested );
        }
    }

    // ====================================================================
    // Reference weights: derivable formats are computed at load time
    // ====================================================================

    TEST( LanguageModelConfigQuantizationRule, ReferenceWeightsAcceptReferencePrecision )
    {
        EXPECT_NO_THROW( check( "", WeightQuantization::None ) );
    }

    TEST( LanguageModelConfigQuantizationRule, ReferenceWeightsAcceptDerivableFormats )
    {
        EXPECT_NO_THROW( check( "", WeightQuantization::FP4 ) );
        EXPECT_NO_THROW( check( "", WeightQuantization::FP8 ) );
        EXPECT_NO_THROW( check( "", WeightQuantization::Q4_0 ) );
        EXPECT_NO_THROW( check( "", WeightQuantization::Q4_0Q8_0 ) );
    }

    // Q4_0 weights hold their dense projections at reference precision, so a load makes them Q8_0; nothing makes them back.
    TEST( LanguageModelConfigQuantizationRule, Q4_0WeightsServeQ8_0ProjectionsAndNotTheReverse )
    {
        EXPECT_NO_THROW( check( "q4_0", WeightQuantization::Q4_0Q8_0 ) );
        EXPECT_NO_THROW( check( "q4_0_q8_0", WeightQuantization::Q4_0Q8_0 ) );
        EXPECT_THROW( check( "q4_0_q8_0", WeightQuantization::Q4_0 ), std::runtime_error );
        EXPECT_THROW( check( "per_group_fp4_128", WeightQuantization::Q4_0Q8_0 ), std::runtime_error );
    }

    // A plan's codebooks are fitted offline against calibration data, so nothing in a
    // reference tensor recovers them. This is the asymmetry the rule exists to express.
    TEST( LanguageModelConfigQuantizationRule, ReferenceWeightsRefuseAPlan )
    {
        EXPECT_THROW( check( "", WeightQuantization::Plan ), std::runtime_error );
        EXPECT_THROW( check( "", WeightQuantization::Fp4Codebook3 ), std::runtime_error );
    }

    // Two plans of one family share no layout: the roles that are codebooks in one are FP4 in the other, so
    // weights fitted for either must be refused by a build compiled for the other.
    TEST( LanguageModelConfigQuantizationRule, OnePlanRefusesTheOthersWeights )
    {
        EXPECT_THROW( check( "codebook", WeightQuantization::Fp4Codebook3 ), std::runtime_error );
        EXPECT_THROW( check( "fp4_codebook3", WeightQuantization::Plan ), std::runtime_error );
    }

    // ====================================================================
    // Pre-quantized weights must match exactly, in either direction
    // ====================================================================

    TEST( LanguageModelConfigQuantizationRule, MatchingSchemeIsAccepted )
    {
        EXPECT_NO_THROW( check( "per_group_fp4_128", WeightQuantization::FP4 ) );
        EXPECT_NO_THROW( check( "per_channel_fp8_e4m3", WeightQuantization::FP8 ) );
        EXPECT_NO_THROW( check( "codebook", WeightQuantization::Plan ) );
        EXPECT_NO_THROW( check( "fp4_codebook3", WeightQuantization::Fp4Codebook3 ) );
        EXPECT_NO_THROW( check( "q4_0", WeightQuantization::Q4_0 ) );
    }

    // The storage dtype cannot stand in for the scheme name -- FP4 at group 128 and FP8 are
    // both stored as U8, so a load that ignored this would reinterpret the packed layout.
    TEST( LanguageModelConfigQuantizationRule, DifferentSchemeIsRefused )
    {
        EXPECT_THROW( check( "per_group_fp4_128", WeightQuantization::FP8 ), std::runtime_error );
        EXPECT_THROW( check( "per_channel_fp8_e4m3", WeightQuantization::FP4 ), std::runtime_error );
        EXPECT_THROW( check( "codebook", WeightQuantization::FP4 ), std::runtime_error );

        // Q4_0 and FP4 are both nibble-packed U8; only the scheme tells them apart.
        EXPECT_THROW( check( "q4_0", WeightQuantization::FP4 ), std::runtime_error );
        EXPECT_THROW( check( "per_group_fp4_128", WeightQuantization::Q4_0 ), std::runtime_error );
    }

    // Only a refusal involving a codebook explains codebooks.
    TEST( LanguageModelConfigQuantizationRule, MessageExplainsCodebooksOnlyWhenOneIsInvolved )
    {
        const auto message = []( std::string_view stored, WeightQuantization requested ) -> std::string
        {
            try
            {
                check( stored, requested );
            }
            catch ( const std::runtime_error& error )
            {
                return error.what();
            }

            return {};
        };

        EXPECT_EQ( message( "q4_0", WeightQuantization::FP4 ).find( "codebook" ), std::string::npos );
        EXPECT_NE( message( "codebook", WeightQuantization::FP4 ).find( "fitted offline" ), std::string::npos );
        EXPECT_NE( message( "", WeightQuantization::Plan ).find( "fitted offline" ), std::string::npos );
        EXPECT_NE( message( "fp4_codebook3", WeightQuantization::FP4 ).find( "fitted offline" ), std::string::npos );
    }

    // The group is part of the scheme: FP4 at group 64 and at 128 are both U8 with different
    // scale layouts, so a load built for one must refuse the other.
    TEST( LanguageModelConfigQuantizationRule, Fp4GroupIsPartOfTheScheme )
    {
        EXPECT_EQ( weightQuantizationName( WeightQuantization::FP4 ), "per_group_fp4_128" );
        EXPECT_EQ( weightQuantizationName( WeightQuantization::FP4, 64 ), "per_group_fp4_64" );

        EXPECT_NO_THROW( requireStoredQuantizationMatches( kCaller, kPath, "per_group_fp4_64", WeightQuantization::FP4, 64 ) );
        EXPECT_THROW( requireStoredQuantizationMatches( kCaller, kPath, "per_group_fp4_64", WeightQuantization::FP4, 128 ), std::runtime_error );
        EXPECT_THROW( requireStoredQuantizationMatches( kCaller, kPath, "per_group_fp4_128", WeightQuantization::FP4, 64 ), std::runtime_error );
    }

    // The direction GPT-2 takes: a family with no quantization policy at all must still
    // refuse weights that carry one, or it loads packed bytes as BF16.
    TEST( LanguageModelConfigQuantizationRule, QuantizedWeightsRefuseReferencePrecision )
    {
        EXPECT_THROW( check( "per_group_fp4_128", WeightQuantization::None ), std::runtime_error );
        EXPECT_THROW( check( "codebook", WeightQuantization::None ), std::runtime_error );
    }

    // ====================================================================
    // Message
    // ====================================================================

    // The caller is a parameter because one shared rule serves four families and two entry
    // points each; without it the message cannot say which load refused.
    TEST( LanguageModelConfigQuantizationRule, MessageNamesTheCallerAndBothSchemes )
    {
        try
        {
            check( "codebook", WeightQuantization::FP4 );
            FAIL() << "expected the mismatched scheme to be refused";
        }
        catch ( const std::runtime_error& error )
        {
            const std::string message = error.what();

            EXPECT_NE( message.find( kCaller ), std::string::npos );
            EXPECT_NE( message.find( "codebook" ), std::string::npos );
            EXPECT_NE( message.find( "per_group_fp4_128" ), std::string::npos );
        }
    }
}
