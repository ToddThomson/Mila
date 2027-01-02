/**
 * @file GemmaModel.Image.Metal.cpp
 * @brief A picture in Gemma 4 12B's prompt on Metal: against HuggingFace's runs on the same weights, and what a tiny network must
 *        hold whatever its weights are.
 *
 * The checks and what they need on disk are the CUDA tests' (GemmaModel.Image.Cuda.cpp). The decoder runs in FP16, as a Mac runs
 * it, and the embedder in BF16.
 */

#include <gtest/gtest.h>

import Mila;
import std;

#include "GemmaImageChecks.h"

namespace Mila::Tests::Dnn::Models::Gemma12b
{
    namespace
    {
        using GemmaFp16 = GemmaModel<DeviceType::Metal, TensorDataType::FP16>;
        using TinyGemma = GemmaTransformer<DeviceType::Metal, TensorDataType::FP16,
            Quant::Weight::NoWeightQuant, GemmaFp16::GemmaSlidingKvPolicy>;
    }

    class GemmaImageMetalTests : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            if ( getDeviceCount( DeviceType::Metal ) == 0 )
            {
                GTEST_SKIP() << "Needs a Metal device";
            }
        }
    };

    TEST_F( GemmaImageMetalTests, PricedAsBuilt )
    {
        expectPricedAsBuilt<TinyGemma>( Device::Metal( 0 ) );
    }

    TEST_F( GemmaImageMetalTests, ThePictureDecidesTheLogits )
    {
        expectThePictureDecidesTheLogits<TinyGemma>( Device::Metal( 0 ) );
    }

    TEST_F( GemmaImageMetalTests, TheChunksDoNotShowInTheLogits )
    {
        expectTheChunksNotToShow<TinyGemma>( Device::Metal( 0 ) );
    }

    TEST_F( GemmaImageMetalTests, RefusesWhatItCannotRead )
    {
        expectRefusalsOfWhatItCannotRead<TinyGemma>( Device::Metal( 0 ) );
    }

    // The 26B-A4B's pictures go through a tower whose operations Metal does not have; its text runs.
    TEST_F( GemmaImageMetalTests, ReadsTheImageWeightsItHasTheOperationsFor )
    {
        EXPECT_TRUE( GemmaFp16::readsImageWeights( GemmaImageEmbedderConfig::kArchitecture ) );
        EXPECT_FALSE( GemmaFp16::readsImageWeights( GemmaVisionTowerConfig::kArchitecture ) );
    }

    class GemmaImageHuggingFaceMetalTests : public GemmaImageMetalTests
    {
    protected:
        void SetUp() override
        {
            GemmaImageMetalTests::SetUp();

            if ( !IsSkipped() && !( fs::exists( weightsPath() ) && fs::exists( imageWeightsPath() ) && fs::exists( imageReferencePath() ) ) )
            {
                GTEST_SKIP() << "Needs the Gemma 4 12B Q4_0 weights, its image weights and the picture prompt's capture in "
                    << weightsPath().parent_path().string();
            }
        }
    };

    TEST_F( GemmaImageHuggingFaceMetalTests, LogitsAlongTheReply )
    {
        expectLogitsAlongTheReply<DeviceType::Metal, TensorDataType::FP16>( Device::Metal( 0 ) );
    }

    TEST_F( GemmaImageHuggingFaceMetalTests, RepliesAsHuggingFaceAndReusesOnlyTheSamePicture )
    {
        expectHuggingFacesReplyAndReuse<GemmaFp16>( Device::Metal( 0 ) );
    }

    TEST_F( GemmaImageHuggingFaceMetalTests, TextIsWrittenAsWithoutPictures )
    {
        expectPicturesToLeaveTextAlone<GemmaFp16>( Device::Metal( 0 ) );
    }

    TEST_F( GemmaImageHuggingFaceMetalTests, AModelLoadedForTextRefusesAPicture )
    {
        expectATextModelToRefuseAPicture<GemmaFp16>( Device::Metal( 0 ) );
    }

    TEST_F( GemmaImageHuggingFaceMetalTests, AFilesReplyIsHuggingFaces )
    {
        expectAFilesReplyToBeHuggingFaces<GemmaFp16>( Device::Metal( 0 ) );
    }
}
