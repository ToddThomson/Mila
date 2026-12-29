/**
 * @file Gemma.VisionTower.Cuda.cpp
 * @brief Gemma 4 26B-A4B's vision tower: its output against HuggingFace's, its price against its build, and its refusals.
 *
 * The weights and the reference, where they are on disk:
 *     python Gemma/convert_image.py --model google/gemma-4-26B-A4B-it-qat-q4_0-unquantized \
 *         --output <repo>/Data/Models/Gemma/gemma4_26b_a4b_it_qat_image_bf16.bin
 *     ExportArtifact --transcode <repo>/Data/Models/Gemma/gemma4_26b_a4b_it_qat_image_bf16.bin \
 *         <repo>/Data/Models/Gemma/gemma4_26b_a4b_it_qat_image_bf16.safetensors
 *     python Gemma/hf_gemma_vision_tower_reference.py \
 *         --output <repo>/Data/Models/Gemma/gemma4_26b_a4b_it_qat_image_reference.safetensors
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

import Mila;
import Serialization.Tensor;

namespace Mila::Tests::Dnn::Components::Transformers
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;

    namespace fs = std::filesystem;

    namespace
    {
        using Tower = GemmaVisionTower<DeviceType::Cuda, TensorDataType::BF16>;

        constexpr dim_t kPatchSide = 16;
        constexpr dim_t kPool = 3;

        fs::path towerData( const char* file )
        {
            return fs::path( TEST_DATA_DIR ) / "Models" / "Gemma" / file;
        }

        std::vector<float> readFloats( Serialization::WeightsReader& reader, const std::string& name )
        {
            const auto blob = reader.readTensorBlob<CpuMemoryResource>( name );
            std::vector<float> values( blob.sizeBytes() / sizeof( float ) );
            std::memcpy( values.data(), blob.data(), blob.sizeBytes() );

            return values;
        }

        /// The reference's patches of 16 x 16 pixels, across the whole image and then down, as the squares of 48 an image is prepared in.
        PreparedImage squaresOf( const std::vector<float>& patches, dim_t columns, dim_t rows )
        {
            const dim_t line = 3 * kPatchSide;
            const dim_t square_side = kPatchSide * kPool;
            std::vector<std::uint8_t> squares;
            squares.reserve( patches.size() );

            for ( dim_t token = 0; token < columns * rows; ++token )
            {
                for ( dim_t y = 0; y < square_side; ++y )
                {
                    for ( dim_t across = 0; across < kPool; ++across )
                    {
                        const dim_t patch_row = token / columns * kPool + y / kPatchSide;
                        const dim_t patch = patch_row * columns * kPool + token % columns * kPool + across;
                        const float* values = patches.data() + ( patch * kPatchSide + y % kPatchSide ) * line;

                        for ( dim_t i = 0; i < line; ++i )
                            squares.push_back( static_cast<std::uint8_t>( std::lround( values[ i ] * 255.0f ) ) );
                    }
                }
            }

            return PreparedImage( columns, rows, std::move( squares ) );
        }

        PreparedImage flatImage( dim_t columns, dim_t rows, dim_t square_dim )
        {
            return PreparedImage( columns, rows, std::vector<std::uint8_t>( static_cast<std::size_t>( columns * rows * square_dim ), 90 ) );
        }

        // The attention kernel serves heads of 72, so the smallest tower has one of them.
        GemmaVisionTowerConfig tinyConfig()
        {
            return GemmaVisionTowerConfig().withPatchSize( 4 ).withAttention( 72, 1 ).withHiddenDimension( 96 ).withNumLayers( 2 )
                .withPositionCount( 24 ).withModelDim( 64 );
        }
    }

    class GemmaVisionTowerCudaTests : public ::testing::Test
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

        std::unique_ptr<IExecutionContext> context_;
    };

    // Gemma4Modality.md 6, tower parity. Mila computes in BF16, so its difference from HuggingFace's FP32 output is held to
    // that of HuggingFace's own BF16 run.
    TEST_F( GemmaVisionTowerCudaTests, Gemma4_26B_MatchesHuggingFace )
    {
        const fs::path weights = towerData( "gemma4_26b_a4b_it_qat_image_bf16.safetensors" );
        const fs::path reference_path = towerData( "gemma4_26b_a4b_it_qat_image_reference.safetensors" );

        if ( !fs::exists( weights ) || !fs::exists( reference_path ) )
        {
            GTEST_SKIP() << "Needs " << weights.string() << " and " << reference_path.string();
        }

        Serialization::WeightsReader reader( weights );
        Tower tower( "tower", GemmaVisionTowerConfig::fromMetadata( reader.getWeightsMetadata() ), context_.get() );
        tower.build( BuildContext( shape_t{ 1, tower.getConfig().getMaxTokens(), tower.squareDim() }, RuntimeMode::Inference, false ) );
        tower.loadParameters( reader );

        Serialization::WeightsReader reference( reference_path );

        struct Case
        {
            const char* name;
            dim_t columns;
            dim_t rows;
        };

        // The whole budget first, so the smaller images after it run in memory that holds its values.
        for ( const Case& image : { Case{ "full", 20, 14 }, Case{ "strip", 90, 1 }, Case{ "single", 1, 1 } } )
        {
            SCOPED_TRACE( image.name );

            const std::string name = image.name;
            const PreparedImage prepared = squaresOf( readFloats( reference, name + ".pixel_values" ), image.columns, image.rows );
            const auto fp32 = readFloats( reference, name + ".fp32" );
            const auto bf16 = readFloats( reference, name + ".bf16" );

            const auto output = toHost<TensorDataType::FP32>( tower.embed( prepared ), context_.get() );
            context_->synchronize();

            ASSERT_EQ( output.size(), static_cast<dim_t>( fp32.size() ) );

            double mila = 0.0;
            double huggingface = 0.0;
            double norm = 0.0;

            for ( dim_t i = 0; i < output.size(); ++i )
            {
                const std::size_t at = static_cast<std::size_t>( i );
                mila += std::pow( static_cast<double>( output.data()[ i ] ) - fp32[ at ], 2 );
                huggingface += std::pow( static_cast<double>( bf16[ at ] ) - fp32[ at ], 2 );
                norm += std::pow( static_cast<double>( fp32[ at ] ), 2 );
            }

            mila = std::sqrt( mila / norm );
            huggingface = std::sqrt( huggingface / norm );

            std::cout << name << ": relative L2 from FP32, Mila " << mila << ", HuggingFace's BF16 " << huggingface << "\n";

            EXPECT_LE( mila, 1.25 * huggingface );
        }
    }

    // MilaTests --gtest_also_run_disabled_tests --gtest_filter=GemmaVisionTowerCudaTests.*Rate
    // Reports only: one image from host memory to its soft tokens. Gemma4Modality.md 4.2.
    TEST_F( GemmaVisionTowerCudaTests, DISABLED_Gemma4_26B_Rate )
    {
        const fs::path weights = towerData( "gemma4_26b_a4b_it_qat_image_bf16.safetensors" );

        if ( !fs::exists( weights ) )
        {
            GTEST_SKIP() << "Needs " << weights.string();
        }

        constexpr int kRuns = 7;

        Serialization::WeightsReader reader( weights );
        Tower tower( "tower", GemmaVisionTowerConfig::fromMetadata( reader.getWeightsMetadata() ), context_.get() );
        tower.build( BuildContext( shape_t{ 1, tower.getConfig().getMaxTokens(), tower.squareDim() }, RuntimeMode::Inference, false ) );
        tower.loadParameters( reader );

        for ( const dim_t rows : { dim_t{ 13 }, dim_t{ 14 } } )
        {
            const PreparedImage image = flatImage( 20, rows, tower.squareDim() );
            std::vector<double> times;

            for ( int run = 0; run <= kRuns; ++run )
            {
                const auto start = std::chrono::steady_clock::now();
                tower.embed( image );
                context_->synchronize();
                times.push_back( std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - start ).count() );
            }

            std::sort( times.begin() + 1, times.end() );
            std::cout << image.tokens() << " tokens: median of " << kRuns << " " << times[ 1 + kRuns / 2 ] << " ms\n";
        }
    }

    TEST_F( GemmaVisionTowerCudaTests, PricesWhatItsBuildAllocates )
    {
        for ( const GemmaVisionTowerConfig& config : { tinyConfig(), GemmaVisionTowerConfig() } )
        {
            Tower tower( "tower", config, context_.get() );
            const BuildContext context = BuildContext( shape_t{ 1, 24, tower.squareDim() }, RuntimeMode::Inference, false )
                .withAllocationGranularity( allocationGranularity( Device::Cuda( 0 ) ) );
            const MemoryStats priced = tower.getRequiredMemory( context );
            tower.build( context );
            const MemoryStats allocated = tower.getMemoryStats();

            EXPECT_EQ( priced.device_parameter_bytes, allocated.device_parameter_bytes );
            EXPECT_EQ( priced.device_state_bytes, allocated.device_state_bytes );
            EXPECT_GT( allocated.device_parameter_bytes, 0u );
        }
    }

    TEST_F( GemmaVisionTowerCudaTests, RefusesAnImageItWasNotBuiltFor )
    {
        Tower tower( "tower", tinyConfig(), context_.get() );
        tower.build( BuildContext( shape_t{ 1, 12, tower.squareDim() }, RuntimeMode::Inference, false ) );

        EXPECT_THROW( tower.embed( flatImage( 4, 4, tower.squareDim() ) ), std::invalid_argument ) << "more tokens than the build";
        EXPECT_THROW( tower.embed( flatImage( 9, 1, tower.squareDim() ) ), std::invalid_argument ) << "the table has 24 positions a side";
        EXPECT_THROW( tower.embed( flatImage( 4, 3, tower.squareDim() - 3 ) ), std::invalid_argument ) << "squares of another size";
        EXPECT_THROW( tower.embed( flatImage( 4, 3, tower.squareDim() ) ), std::logic_error ) << "no weights are loaded";
    }

    TEST_F( GemmaVisionTowerCudaTests, RefusesWeightsThatAreNotAVisionTowers )
    {
        const fs::path embedder = towerData( "gemma4_12b_it_qat_image_bf16.safetensors" );

        if ( !fs::exists( embedder ) )
        {
            GTEST_SKIP() << "Needs " << embedder.string();
        }

        Serialization::WeightsReader reader( embedder );

        EXPECT_THROW( GemmaVisionTowerConfig::fromMetadata( reader.getWeightsMetadata() ), std::invalid_argument );

        Tower tower( "tower", tinyConfig(), context_.get() );
        tower.build( BuildContext( shape_t{ 1, 12, tower.squareDim() }, RuntimeMode::Inference, false ) );

        EXPECT_THROW( tower.loadParameters( reader ), std::runtime_error );
    }
}
