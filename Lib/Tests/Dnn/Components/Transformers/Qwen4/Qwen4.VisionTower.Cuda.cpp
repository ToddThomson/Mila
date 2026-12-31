/**
 * @file Qwen4.VisionTower.Cuda.cpp
 * @brief Qwen 4 35B-A3B's vision tower: its output against HuggingFace's, its price against its build, and its refusals.
 *
 * The weights and the reference, where they are on disk:
 *     python Qwen4/convert_image.py --model Qwen/Qwen4-35B-A3B \
 *         --output <repo>/Data/Models/Qwen4/qwen4_35b_a3b/qwen4_35b_a3b_image_bf16.bin
 *     ExportArtifact --transcode <repo>/Data/Models/Qwen4/qwen4_35b_a3b/qwen4_35b_a3b_image_bf16.bin \
 *         <repo>/Data/Models/Qwen4/qwen4_35b_a3b/qwen4_35b_a3b_image_bf16.safetensors
 *     python Qwen4/hf_qwen4_vision_tower_reference.py \
 *         --output <repo>/Data/Models/Qwen4/qwen4_35b_a3b/qwen4_35b_a3b_image_reference.safetensors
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
#include <numeric>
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
        using Tower = Qwen4VisionTower<DeviceType::Cuda, TensorDataType::BF16>;

        fs::path towerData( const char* file )
        {
            return fs::path( TEST_DATA_DIR ) / "Models" / "Qwen4" / "qwen4_35b_a3b" / file;
        }

        template<typename T>
        std::vector<T> readValues( Serialization::WeightsReader& reader, const std::string& name )
        {
            const auto blob = reader.readTensorBlob<CpuMemoryResource>( name );
            std::vector<T> values( blob.sizeBytes() / sizeof( T ) );
            std::memcpy( values.data(), blob.data(), blob.sizeBytes() );

            return values;
        }

        /// An image's rows of pixels as the squares it is prepared in, one for each token.
        PreparedImage squaresOf( const std::vector<std::uint8_t>& pixels, dim_t columns, dim_t rows, dim_t side )
        {
            const dim_t line = 3 * side;
            std::vector<std::uint8_t> squares;
            squares.reserve( pixels.size() );

            for ( dim_t token = 0; token < columns * rows; ++token )
            {
                for ( dim_t y = 0; y < side; ++y )
                {
                    const auto from = pixels.begin() + ( ( token / columns * side + y ) * columns + token % columns ) * line;
                    squares.insert( squares.end(), from, from + line );
                }
            }

            return PreparedImage( columns, rows, std::move( squares ) );
        }

        PreparedImage flatImage( dim_t columns, dim_t rows, dim_t square_dim )
        {
            return PreparedImage( columns, rows, std::vector<std::uint8_t>( static_cast<std::size_t>( columns * rows * square_dim ), 90 ) );
        }

        // The attention kernel serves heads of 72, so the smallest tower has one of them.
        Qwen4VisionTowerConfig tinyConfig()
        {
            return Qwen4VisionTowerConfig().withPatch( 4, 2 ).withAttention( 72, 1 ).withHiddenDimension( 96 ).withNumLayers( 2 )
                .withPositionSide( 6 ).withModelDim( 64 );
        }

        BuildContext buildFor( const Tower& tower, dim_t tokens )
        {
            return BuildContext( shape_t{ 1, tokens, tower.squareDim() }, RuntimeMode::Inference, false );
        }
    }

    class Qwen4VisionTowerCudaTests : public ::testing::Test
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

    // Qwen4-MoE.md 2.1, tower parity. Mila computes in BF16, so its difference from HuggingFace's FP32 output is held to that
    // of HuggingFace's own BF16 run, over all the reference's images together: on one small image that yardstick itself
    // ranges from 2.2% to 5.1%, by the image, the card and the attention path. An image alone is held to a wider bound, which
    // a patch out of its place is far beyond.
    TEST_F( Qwen4VisionTowerCudaTests, Qwen4_35B_A3B_MatchesHuggingFace )
    {
        const fs::path weights = towerData( "qwen4_35b_a3b_image_bf16.safetensors" );
        const fs::path reference_path = towerData( "qwen4_35b_a3b_image_reference.safetensors" );

        if ( !fs::exists( weights ) || !fs::exists( reference_path ) )
        {
            GTEST_SKIP() << "Needs " << weights.string() << " and " << reference_path.string();
        }

        Serialization::WeightsReader reader( weights );
        Tower tower( "tower", Qwen4VisionTowerConfig::fromMetadata( reader.getWeightsMetadata() ), context_.get() );
        tower.build( buildFor( tower, tower.getConfig().getMaxTokens() ) );
        tower.loadParameters( reader );

        Serialization::WeightsReader reference( reference_path );

        struct Case
        {
            std::string name;
            dim_t columns;
            dim_t rows;
        };

        // The largest first, so the smaller images after it run in memory that holds its values.
        std::vector<Case> images{ { "screen", 80, 45 } };

        for ( int i = 0; i < 16; ++i )
            images.push_back( { "small_" + std::to_string( i ), 14, 20 } );

        images.push_back( { "strip", 90, 1 } );
        images.push_back( { "single", 1, 1 } );

        double mila_total = 0.0;
        double huggingface_total = 0.0;

        for ( const auto& [name, columns, rows] : images )
        {
            SCOPED_TRACE( name );

            const PreparedImage prepared =
                squaresOf( readValues<std::uint8_t>( reference, name + ".pixels" ), columns, rows, tower.squareSide() );
            const auto fp32 = readValues<float>( reference, name + ".fp32" );
            const auto bf16 = readValues<float>( reference, name + ".bf16" );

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

            mila_total += mila;
            huggingface_total += huggingface;
            mila = std::sqrt( mila / norm );
            huggingface = std::sqrt( huggingface / norm );

            std::cout << name << ": relative L2 from FP32, Mila " << mila << ", HuggingFace's BF16 " << huggingface << "\n";

            EXPECT_LE( mila, 0.1 );
        }

        const double ratio = std::sqrt( mila_total / huggingface_total );
        std::cout << "all images: Mila's distance from FP32 is " << ratio << " of HuggingFace's BF16\n";

        EXPECT_LE( ratio, 1.25 );
    }

    // Deployment.md 2.2: where a tower's weights wait changes no bit of what it says. Images one after another, large and
    // small, so that a place is read again after other weights were in it; then the same again after its block held something else.
    TEST_F( Qwen4VisionTowerCudaTests, WeightsInHostMemoryGiveTheSameBits )
    {
        const fs::path weights = towerData( "qwen4_35b_a3b_image_bf16.safetensors" );

        if ( !fs::exists( weights ) )
        {
            GTEST_SKIP() << "Needs " << weights.string();
        }

        std::vector<PreparedImage> images;
        std::uint32_t state = 20261230;

        for ( const auto& [columns, rows] : { std::pair<dim_t, dim_t>{ 14, 20 }, { 1, 1 }, { 64, 64 }, { 5, 3 }, { 90, 1 } } )
        {
            std::vector<std::uint8_t> pixels( static_cast<std::size_t>( columns * rows * 3072 ) );

            for ( std::uint8_t& value : pixels )
                value = static_cast<std::uint8_t>( ( state = state * 1664525u + 1013904223u ) >> 24 );

            images.emplace_back( columns, rows, std::move( pixels ) );
        }

        using HostTokens = Tensor<TensorDataType::FP32, CpuMemoryResource>;
        const auto read = [&]( Tower& tower, const PreparedImage& image )
            {
                const auto& tokens = tower.embed( image );
                HostTokens host( Device::Cpu(), tokens.shape() );
                copy( tokens, host, context_.get() );

                return host;
            };

        std::vector<HostTokens> on_device;

        {
            Serialization::WeightsReader reader( weights );
            Tower tower( "tower", Qwen4VisionTowerConfig::fromMetadata( reader.getWeightsMetadata() ), context_.get() );
            tower.build( buildFor( tower, 4096 ) );
            tower.loadParameters( reader );

            for ( const PreparedImage& image : images )
                on_device.push_back( read( tower, image ) );
        }

        Serialization::WeightsReader reader( weights );
        Tower tower( "tower", Qwen4VisionTowerConfig::fromMetadata( reader.getWeightsMetadata() ), context_.get(),
            ImageWeightsPlacement::Host );
        const BuildContext context = buildFor( tower, 4096 ).withAllocationGranularity( allocationGranularity( Device::Cuda( 0 ) ) );

        auto block = std::make_shared<DeviceArena>( std::make_unique<CudaDeviceMemoryResource>( 0 ), tower.blockBytes( context ), "lent" );
        tower.installBlock( block );
        tower.build( context );
        tower.loadParameters( reader );

        for ( int pass = 0; pass < 2; ++pass )
        {
            for ( std::size_t i = 0; i < images.size(); ++i )
            {
                SCOPED_TRACE( std::format( "pass {}, image {}", pass, i ) );
                const HostTokens tokens = read( tower, images[ i ] );

                ASSERT_EQ( tokens.shape(), on_device[ i ].shape() );
                EXPECT_EQ( std::memcmp( tokens.data(), on_device[ i ].data(), static_cast<std::size_t>( tokens.size() ) * sizeof( float ) ), 0 );
            }

            block->restart();
            Tensor<TensorDataType::UINT8, CudaDeviceMemoryResource> other(
                Device::Cuda( 0 ), shape_t{ static_cast<dim_t>( block->capacity() ) }, "other", block );
            Tensor<TensorDataType::UINT8, CpuMemoryResource> filled( Device::Cpu(), other.shape() );
            std::memset( filled.data(), 0xff, block->capacity() );
            copy( filled, other, context_.get() );
        }
    }

    // MilaTests --gtest_also_run_disabled_tests --gtest_filter=Qwen4VisionTowerCudaTests.*Rate
    // Reports only: one image from host memory to its soft tokens. Qwen4-MoE.md 2.1.
    TEST_F( Qwen4VisionTowerCudaTests, DISABLED_Qwen4_35B_A3B_Rate )
    {
        const fs::path weights = towerData( "qwen4_35b_a3b_image_bf16.safetensors" );

        if ( !fs::exists( weights ) )
        {
            GTEST_SKIP() << "Needs " << weights.string();
        }

        constexpr int kRuns = 5;

        for ( const ImageWeightsPlacement placement : { ImageWeightsPlacement::Device, ImageWeightsPlacement::Host } )
        {
            Serialization::WeightsReader reader( weights );
            Tower tower( "tower", Qwen4VisionTowerConfig::fromMetadata( reader.getWeightsMetadata() ), context_.get(), placement );
            tower.build( buildFor( tower, tower.getConfig().getMaxTokens() ) );

            const auto load_start = std::chrono::steady_clock::now();
            tower.loadParameters( reader );
            const double load = std::chrono::duration<double>( std::chrono::steady_clock::now() - load_start ).count();

            const MemoryStats memory = tower.getMemoryStats();
            std::cout << std::format( "weights in {}: {} MB on the device, block {} MB for {} tokens, {} MB pinned, loaded in {:.2f} s\n",
                imageWeightsPlacementName( placement ), memory.device_parameter_bytes / 1000000, memory.device_state_bytes / 1000000,
                tower.getConfig().getMaxTokens(), memory.host_state_bytes / 1000000, load );

            for ( const auto& [columns, rows] : { std::pair<dim_t, dim_t>{ 20, 14 }, { 32, 32 }, { 80, 45 } } )
            {
                const PreparedImage image = flatImage( columns, rows, tower.squareDim() );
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
    }

    TEST_F( Qwen4VisionTowerCudaTests, PricesWhatItsBuildAllocates )
    {
        for ( const Qwen4VisionTowerConfig& config : { tinyConfig(), Qwen4VisionTowerConfig() } )
        {
            for ( const ImageWeightsPlacement placement : { ImageWeightsPlacement::Device, ImageWeightsPlacement::Host } )
            {
                Tower tower( "tower", config, context_.get(), placement );
                const BuildContext context =
                    buildFor( tower, 24 ).withAllocationGranularity( allocationGranularity( Device::Cuda( 0 ) ) );
                const MemoryStats priced = tower.getRequiredMemory( context );
                const std::vector<std::size_t> pinned = tower.pinnedHostBlocks( context );
                tower.build( context );
                const MemoryStats allocated = tower.getMemoryStats();

                EXPECT_EQ( priced.device_parameter_bytes, allocated.device_parameter_bytes );
                EXPECT_EQ( priced.device_state_bytes, allocated.device_state_bytes );
                EXPECT_EQ( priced.host_state_bytes, allocated.host_state_bytes );
                EXPECT_EQ( allocated.host_state_bytes, std::accumulate( pinned.begin(), pinned.end(), std::size_t{ 0 } ) );
                EXPECT_EQ( allocated.device_parameter_bytes > 0, placement == ImageWeightsPlacement::Device );
                EXPECT_EQ( allocated.host_state_bytes > 0, placement == ImageWeightsPlacement::Host );
            }
        }
    }

    TEST_F( Qwen4VisionTowerCudaTests, RefusesAnImageItWasNotBuiltFor )
    {
        Tower tower( "tower", tinyConfig(), context_.get() );
        tower.build( buildFor( tower, 12 ) );

        EXPECT_THROW( tower.embed( flatImage( 4, 4, tower.squareDim() ) ), std::invalid_argument ) << "more tokens than the build";
        EXPECT_THROW( tower.embed( flatImage( 4, 3, tower.squareDim() - 3 ) ), std::invalid_argument ) << "squares of another size";
        EXPECT_THROW( tower.embed( flatImage( 4, 3, tower.squareDim() ) ), std::logic_error ) << "no weights are loaded";

        Tower in_a_small_block( "tower", tinyConfig(), context_.get(), ImageWeightsPlacement::Host );
        in_a_small_block.installBlock( std::make_shared<DeviceArena>( std::make_unique<CudaDeviceMemoryResource>( 0 ),
            in_a_small_block.blockBytes( buildFor( in_a_small_block, 12 ) ) - kArenaPlacementAlignmentBytes, "small" ) );
        EXPECT_THROW( in_a_small_block.build( buildFor( in_a_small_block, 12 ) ), std::logic_error );
    }

    TEST_F( Qwen4VisionTowerCudaTests, RefusesWeightsThatAreNotItsOwn )
    {
        const fs::path drafter = towerData( "qwen4_35b_a3b_drafter_bf16.safetensors" );

        if ( !fs::exists( drafter ) )
        {
            GTEST_SKIP() << "Needs " << drafter.string();
        }

        Serialization::WeightsReader reader( drafter );

        EXPECT_THROW( Qwen4VisionTowerConfig::fromMetadata( reader.getWeightsMetadata() ), std::invalid_argument );

        Tower tower( "tower", tinyConfig(), context_.get() );
        tower.build( buildFor( tower, 12 ) );

        EXPECT_THROW( tower.loadParameters( reader ), std::runtime_error );
    }
}
