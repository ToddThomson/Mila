/**
 * @file Gemma.ImageEmbedder.cpp
 * @brief Gemma 4 12B's image embedder on the build's device: its output against HuggingFace's, its price against its build, and its refusals.
 *
 * The weights and the reference, where they are on disk:
 *     python Gemma/convert_image.py --model google/gemma-4-12B-it-qat-q4_0-unquantized \
 *         --output <repo>/Data/Models/Gemma/gemma4_12b_it_qat_image_bf16.bin
 *     ExportArtifact --transcode <repo>/Data/Models/Gemma/gemma4_12b_it_qat_image_bf16.bin \
 *         <repo>/Data/Models/Gemma/gemma4_12b_it_qat_image_bf16.safetensors
 *     python Gemma/hf_gemma_image_reference.py --output <repo>/Data/Models/Gemma/gemma4_12b_it_qat_image_reference.safetensors
 */

#include <gtest/gtest.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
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
#ifdef MILA_HAS_METAL
        constexpr DeviceType kDeviceType = DeviceType::Metal;
#else
        constexpr DeviceType kDeviceType = DeviceType::Cuda;
#endif
        const DeviceId kDevice( kDeviceType, 0 );

        // BF16 on every device: the weights are, and the patches' projection passes FP16's largest value.
        using Embedder = GemmaImageEmbedder<kDeviceType, TensorDataType::BF16>;
        using DeviceTensor = Embedder::TensorType;
        using HostTensor = Tensor<TensorDataType::FP32, CpuMemoryResource>;

        /// The processor's soft tokens for one image, the most the embedder is built for.
        constexpr dim_t kMaxSoftTokens = 280;

        fs::path gemmaData( const char* file )
        {
            return fs::path( TEST_DATA_DIR ) / "Models" / "Gemma" / file;
        }

        GemmaImageEmbedderConfig tinyConfig()
        {
            return GemmaImageEmbedderConfig().withPatchSize( 4 ).withEmbeddingDim( 32 ).withPositionCount( 8 ).withModelDim( 64 );
        }

        std::vector<float> readFloats( Serialization::WeightsReader& reader, const std::string& name )
        {
            const auto blob = reader.readTensorBlob<CpuMemoryResource>( name );
            std::vector<float> values( blob.sizeBytes() / sizeof( float ) );
            std::memcpy( values.data(), blob.data(), blob.sizeBytes() );

            return values;
        }
    }

    class GemmaImageEmbedderTests : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            if ( getDeviceCount( kDeviceType ) == 0 )
            {
                GTEST_SKIP() << "No " << deviceTypeToString( kDeviceType ) << " device available";
            }

            context_ = createExecutionContext( kDevice );
        }

        std::unique_ptr<Embedder> built( const GemmaImageEmbedderConfig& config, dim_t patches )
        {
            auto embedder = std::make_unique<Embedder>( "image", config, context_.get() );
            embedder->build( BuildContext( shape_t{ 1, patches, config.getPatchDim() }, RuntimeMode::Inference, false ) );

            return embedder;
        }

        DeviceTensor patchTensor( const std::vector<float>& values, dim_t patches )
        {
            HostTensor host( Device::Cpu(), shape_t{ 1, patches, static_cast<dim_t>( values.size() ) / patches } );
            std::memcpy( host.data(), values.data(), values.size() * sizeof( float ) );

            DeviceTensor device( kDevice, host.shape() );
            copy( host, device, context_.get() );
            context_->synchronize();

            return device;
        }

        std::unique_ptr<IExecutionContext> context_;
    };

    // Gemma4Modality.md 6, embedder parity. Mila computes in BF16, so its difference from HuggingFace's FP32 output is
    // held to that of HuggingFace's own BF16 run.
    TEST_F( GemmaImageEmbedderTests, Gemma4_12B_MatchesHuggingFace )
    {
        const fs::path weights = gemmaData( "gemma4_12b_it_qat_image_bf16.safetensors" );
        const fs::path reference_path = gemmaData( "gemma4_12b_it_qat_image_reference.safetensors" );

        if ( !fs::exists( weights ) || !fs::exists( reference_path ) )
        {
            GTEST_SKIP() << "Needs " << weights.string() << " and " << reference_path.string();
        }

        Serialization::WeightsReader reader( weights );
        auto embedder = built( GemmaImageEmbedderConfig::fromMetadata( reader.getWeightsMetadata() ), kMaxSoftTokens );
        embedder->loadParameters( reader );

        Serialization::WeightsReader reference( reference_path );

        struct Case
        {
            const char* name;
            dim_t columns;
            dim_t rows;
        };

        // The whole budget first, so the smaller images after it run in buffers that hold its values.
        for ( const Case& image : { Case{ "full", 20, 14 }, Case{ "strip", 280, 1 }, Case{ "single", 1, 1 } } )
        {
            SCOPED_TRACE( image.name );

            const std::string name = image.name;
            const auto patches = patchTensor( readFloats( reference, name + ".pixel_values" ), image.columns * image.rows );
            const auto fp32 = readFloats( reference, name + ".fp32" );
            const auto bf16 = readFloats( reference, name + ".bf16" );

            const auto output = toHost<TensorDataType::FP32>( embedder->forward( patches, image.columns, image.rows ), context_.get() );
            context_->synchronize();

            ASSERT_EQ( output.size(), static_cast<dim_t>( fp32.size() ) );

            double mila_difference = 0.0;
            double reference_difference = 0.0;
            double mila_largest = 0.0;
            double reference_largest = 0.0;

            for ( dim_t i = 0; i < output.size(); ++i )
            {
                const double mila = std::abs( static_cast<double>( output.data()[ i ] ) - fp32[ i ] );
                const double huggingface = std::abs( static_cast<double>( bf16[ i ] ) - fp32[ i ] );
                mila_difference += mila;
                reference_difference += huggingface;
                mila_largest = std::max( mila_largest, mila );
                reference_largest = std::max( reference_largest, huggingface );
            }

            mila_difference /= static_cast<double>( output.size() );
            reference_difference /= static_cast<double>( output.size() );

            std::cout << name << ": mean |difference| from FP32, Mila " << mila_difference << ", HuggingFace's BF16 "
                << reference_difference << "; largest " << mila_largest << ", " << reference_largest << "\n";

            EXPECT_LE( mila_difference, 1.25 * reference_difference );
            EXPECT_LE( mila_largest, 2.0 * reference_largest );
        }
    }

    TEST_F( GemmaImageEmbedderTests, PricesWhatItsBuildAllocates )
    {
        const GemmaImageEmbedderConfig config = tinyConfig();
        const BuildContext context = BuildContext( shape_t{ 1, 24, config.getPatchDim() }, RuntimeMode::Inference, false )
            .withAllocationGranularity( allocationGranularity( kDevice ) );

        Embedder embedder( "image", config, context_.get() );
        const MemoryStats priced = embedder.getRequiredMemory( context );
        embedder.build( context );
        const MemoryStats allocated = embedder.getMemoryStats();

        EXPECT_EQ( priced.device_parameter_bytes, allocated.device_parameter_bytes );
        EXPECT_EQ( priced.device_state_bytes, allocated.device_state_bytes );
        EXPECT_GT( allocated.device_parameter_bytes, 0u );
    }

    TEST_F( GemmaImageEmbedderTests, RefusesAGridThePatchesOrTheBuildDoNotHold )
    {
        const GemmaImageEmbedderConfig config = tinyConfig();
        auto embedder = built( config, 12 );

        const auto patches = patchTensor( std::vector<float>( static_cast<std::size_t>( 12 * config.getPatchDim() ), 0.5f ), 12 );
        const auto too_many = patchTensor( std::vector<float>( static_cast<std::size_t>( 16 * config.getPatchDim() ), 0.5f ), 16 );

        EXPECT_NO_THROW( embedder->forward( patches, 4, 3 ) );
        EXPECT_THROW( embedder->forward( patches, 4, 4 ), std::invalid_argument );
        EXPECT_THROW( embedder->forward( patches, 12, 1 ), std::invalid_argument ) << "the table has 8 positions a side";
        EXPECT_THROW( embedder->forward( patches, 0, 3 ), std::invalid_argument );
        EXPECT_THROW( embedder->forward( too_many, 4, 4 ), std::invalid_argument );
    }

    TEST_F( GemmaImageEmbedderTests, RefusesWeightsThatAreNotAnImageEmbedders )
    {
        const fs::path drafter = gemmaData( "gemma4_12b_it_qat_drafter_int6_head.safetensors" );

        if ( !fs::exists( drafter ) )
        {
            GTEST_SKIP() << "Needs " << drafter.string();
        }

        Serialization::WeightsReader reader( drafter );

        EXPECT_THROW( GemmaImageEmbedderConfig::fromMetadata( reader.getWeightsMetadata() ), std::invalid_argument );
        EXPECT_THROW( built( tinyConfig(), 4 )->loadParameters( reader ), std::runtime_error );
    }
}
