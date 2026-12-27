/**
 * @file Qwen4Model.Cuda.cpp
 * @brief Qwen4Model on CUDA at FP32: planned and loaded from the tiny model's two packages, the n-gram table in the
 * weights or in its own file, and its greedy generation against a network built and loaded by hand.
 *
 * Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md 8, phase C step 7. The weights are the converter's files of the tiny reference
 * (Lib/Tools/Converters/README.md); each test skips when its input is absent.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <vector>

import Mila;

namespace Mila::Tests::Dnn::Models::Qwen4
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Deployment;

    namespace
    {
        namespace fs = std::filesystem;

        constexpr TensorDataType P = TensorDataType::FP32;

        using ModelType = Qwen4Model<DeviceType::Cuda, P>;
        using DeviceTablesNetwork = Qwen4Transformer<DeviceType::Cuda, P>;
        using FileTablesNetwork = Qwen4Transformer<DeviceType::Cuda, P, Quant::Weight::NoWeightQuant, EmbeddingTableResidency::File>;

        constexpr dim_t kContext = 32;
        constexpr dim_t kPrompt = 24;
        constexpr int kNewTokens = 8;
        constexpr dim_t kVocabulary = 256;

        fs::path captureDirectory()
        {
            return fs::path( TEST_DATA_DIR ) / "Models" / "Qwen4" / "qwen4_tiny_moe";
        }

        fs::path capturePath()
        {
            return captureDirectory() / "qwen4_tiny_moe_reference.safetensors";
        }

        fs::path deviceTablesPath()
        {
            return captureDirectory() / "qwen4_tiny_moe_fp32.bin";
        }

        fs::path fileTablesPath()
        {
            return captureDirectory() / "qwen4_tiny_moe_fp32_table_files.bin";
        }

        Qwen4ModelConfig modelConfig()
        {
            return Qwen4ModelConfig( kContext );
        }

        std::int32_t argmax( const float* logits )
        {
            return static_cast<std::int32_t>( std::max_element( logits, logits + kVocabulary ) - logits );
        }
    }

    class Qwen4ModelCudaTests : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            if ( getDeviceCount( DeviceType::Cuda ) == 0 )
            {
                GTEST_SKIP() << "No CUDA device available";
            }

            if ( !fs::exists( capturePath() ) || !fs::exists( deviceTablesPath() ) || !fs::exists( fileTablesPath() ) )
            {
                GTEST_SKIP() << "Qwen 4 tiny packages not present at: " << captureDirectory().string();
            }

            context_ = createExecutionContext( Device::Cuda( 0 ) );

            Serialization::WeightsReader capture( capturePath() );

            const auto token_blob = capture.readTensorBlob<CpuMemoryResource>( "tokens" );
            tokens_.resize( static_cast<std::size_t>( token_blob.getMetadata().shape[ 0 ] ) );
            std::memcpy( tokens_.data(), token_blob.data(), tokens_.size() * sizeof( std::int32_t ) );

            const auto logits_blob = capture.readTensorBlob<CpuMemoryResource>( "full.logits" );
            reference_logits_.resize( static_cast<std::size_t>( logits_blob.sizeBytes() / sizeof( float ) ) );
            std::memcpy( reference_logits_.data(), logits_blob.data(), logits_blob.sizeBytes() );
        }

        std::vector<std::int32_t> prompt() const
        {
            return std::vector<std::int32_t>( tokens_.begin(), tokens_.begin() + kPrompt );
        }

        /// The model's greedy reply to the prompt, kNewTokens long.
        std::vector<std::int32_t> greedyReply( ModelType& model ) const
        {
            GenerateParams params;
            params.max_new_tokens = kNewTokens;
            params.sampling.temperature = 0.0f;

            std::vector<std::int32_t> reply;
            const auto prompt_tokens = prompt();

            const GenerateStatus status = model.generate( prompt_tokens, [&]( std::int32_t token ) { reply.push_back( token ); }, params ).status;

            EXPECT_EQ( status, GenerateStatus::MaxNewTokensReached );

            return reply;
        }

        /// The same reply from a network built and loaded by hand, each step's token the host's argmax of its logits.
        template<typename TNetwork>
        std::vector<std::int32_t> handBuiltGreedyReply( const fs::path& weights, bool tables_in_files )
        {
            const Serialization::WeightsReader settings( weights );
            TNetwork network( "qwen4", Qwen4Config::fromModelSettings( settings.getModelSettings() ), Device::Cuda( 0 ) );
            network.build( BuildContext( shape_t{ 1, kContext }, RuntimeMode::Inference ).withPrefillSize( kContext ) );

            Serialization::WeightsReader reader( weights );
            network.loadParameters( reader );

            if constexpr ( TNetwork::kTablesInFiles )
                network.mapNgramTables( Serialization::PackageFiles::besideWeights( weights ) );

            EXPECT_EQ( TNetwork::kTablesInFiles, tables_in_files );

            Tensor<TensorDataType::INT32, CpuMemoryResource> host_prompt( Device::Cpu(), shape_t{ 1, kPrompt } );
            std::copy( tokens_.begin(), tokens_.begin() + kPrompt, host_prompt.data() );

            Tensor<TensorDataType::INT32, CudaDeviceMemoryResource> device_prompt( Device::Cuda( 0 ), shape_t{ 1, kPrompt } );
            copy( host_prompt, device_prompt );

            std::vector<std::int32_t> reply;
            std::int32_t token = argmax( hostLogits( network, network.prefill( device_prompt ) ).data() );

            Tensor<TensorDataType::INT32, CpuMemoryResource> host_token( Device::Cpu(), shape_t{ 1, 1 } );
            Tensor<TensorDataType::INT32, CudaDeviceMemoryResource> device_token( Device::Cuda( 0 ), shape_t{ 1, 1 } );

            for ( dim_t position = kPrompt; static_cast<int>( reply.size() ) < kNewTokens; ++position )
            {
                reply.push_back( token );

                if ( static_cast<int>( reply.size() ) == kNewTokens )
                    break;

                host_token.data()[ 0 ] = token;
                copy( host_token, device_token, context_.get() );
                context_->synchronize();

                token = argmax( hostLogits( network, network.decode( device_token, position ) ).data() );
            }

            return reply;
        }

        template<typename TNetwork>
        std::vector<float> hostLogits( TNetwork& network, const typename TNetwork::TensorType& logits )
        {
            network.synchronize();

            auto host = toHost<TensorDataType::FP32>( logits, context_.get() );
            context_->synchronize();

            return std::vector<float>( host.data(), host.data() + host.size() );
        }

        std::unique_ptr<IExecutionContext> context_;
        std::vector<std::int32_t> tokens_;
        std::vector<float> reference_logits_;
    };

    // ====================================================================
    // A. Where the n-gram tables are held
    // ====================================================================

    TEST_F( Qwen4ModelCudaTests, TableResidency_IsThePackages )
    {
        const Serialization::WeightsReader in_weights( deviceTablesPath() );
        const Serialization::WeightsReader in_files( fileTablesPath() );
        const Qwen4Config config = Qwen4Config::fromModelSettings( in_weights.getModelSettings() );

        EXPECT_EQ( ModelType::tableResidency( deviceTablesPath(), Serialization::PackageFiles::besideWeights( deviceTablesPath() ), in_weights, config ), EmbeddingTableResidency::Device );
        EXPECT_EQ( ModelType::tableResidency( fileTablesPath(), Serialization::PackageFiles::besideWeights( fileTablesPath() ), in_files, config ), EmbeddingTableResidency::File );

        // The same weights where no table file is beside them, and a store's package that has no table.
        const fs::path elsewhere = captureDirectory() / "elsewhere" / fileTablesPath().filename();

        EXPECT_THROW( (void)ModelType::tableResidency( elsewhere, Serialization::PackageFiles::besideWeights( elsewhere ),
            in_files, config ), std::runtime_error );
        EXPECT_THROW( (void)ModelType::tableResidency( fileTablesPath(), Serialization::PackageFiles::atPaths( {} ),
            in_files, config ), std::runtime_error );
    }

    // ====================================================================
    // B. Planning
    // ====================================================================

    TEST_F( Qwen4ModelCudaTests, PlanDeployment_PlansTheRequestedContext )
    {
        const auto plans = ModelType::planDeployment( deviceTablesPath(),
            Deployment::Request::fromModelConfig( modelConfig() ).withAllowedDevices( Device::Cuda( 0 ) ) );

        ASSERT_TRUE( plans.has_value() );
        EXPECT_EQ( plans->best().contextLength(), kContext );
    }

    // Q4_0 experts and an FP8 KV cache compute at BF16 only, so at FP32 they are refused as a format Qwen 4 does not offer is.
    TEST_F( Qwen4ModelCudaTests, PlanDeployment_RefusesWhatItDoesNotCarry )
    {
        EXPECT_THROW( (void)ModelType::planDeployment( deviceTablesPath(), Deployment::Request::fromModelConfig(
            modelConfig().withWeightQuantization( WeightQuantization::FP8 ) ).withAllowedDevices( Device::Cuda( 0 ) ) ),
            std::runtime_error );
        EXPECT_THROW( (void)ModelType::planDeployment( deviceTablesPath(), Deployment::Request::fromModelConfig(
            modelConfig().withWeightQuantization( WeightQuantization::Q4_0 ) ).withAllowedDevices( Device::Cuda( 0 ) ) ),
            std::runtime_error );
        EXPECT_THROW( (void)ModelType::planDeployment( deviceTablesPath(), Deployment::Request::fromModelConfig(
            modelConfig().withKvCacheCompression( KvCacheCompression::FP8 ) ).withAllowedDevices( Device::Cuda( 0 ) ) ),
            std::runtime_error );
        EXPECT_THROW( (void)ModelType::planDeployment( deviceTablesPath(), Deployment::Request::fromModelConfig(
            Qwen4ModelConfig( 65 ) ).withAllowedDevices( Device::Cuda( 0 ) ) ), std::invalid_argument );
    }

    // ====================================================================
    // C. Loading and generating
    // ====================================================================

    // The first token of the reply is the reference's top token after the prompt: the load reads the geometry, the
    // weights and the table as the reference has them.
    TEST_F( Qwen4ModelCudaTests, Load_FirstTokenIsTheReferencesTopToken )
    {
        auto model = ModelType::load( deviceTablesPath(), modelConfig(), Device::Cuda( 0 ) );

        EXPECT_FALSE( model->readsNgramTablesFromFiles() );
        EXPECT_EQ( model->contextLength(), kContext );

        const auto reply = greedyReply( *model );

        ASSERT_FALSE( reply.empty() );
        EXPECT_EQ( reply.front(), argmax( reference_logits_.data() + ( kPrompt - 1 ) * kVocabulary ) );
    }

    // With the table in the weights: the model's greedy reply, decode replayed, is the hand-built network's, called.
    TEST_F( Qwen4ModelCudaTests, Generate_TablesOnTheDevice_IsTheHandBuiltNetworksReply )
    {
        auto model = ModelType::load( deviceTablesPath(), modelConfig(), Device::Cuda( 0 ) );

        EXPECT_EQ( greedyReply( *model ), handBuiltGreedyReply<DeviceTablesNetwork>( deviceTablesPath(), false ) );
    }

    // With the table in its file: the model maps it and reads each step's rows before the step.
    TEST_F( Qwen4ModelCudaTests, Generate_TablesInFiles_IsTheHandBuiltNetworksReply )
    {
        auto model = ModelType::load( fileTablesPath(), modelConfig(), Device::Cuda( 0 ) );

        EXPECT_TRUE( model->readsNgramTablesFromFiles() );
        EXPECT_EQ( greedyReply( *model ), handBuiltGreedyReply<FileTablesNetwork>( fileTablesPath(), true ) );
    }

    // A second generation starts a new sequence: the same prompt gives the same reply.
    TEST_F( Qwen4ModelCudaTests, Generate_Twice_GivesTheSameReply )
    {
        auto model = ModelType::load( fileTablesPath(), modelConfig(), Device::Cuda( 0 ) );

        const auto first = greedyReply( *model );

        EXPECT_EQ( greedyReply( *model ), first );
    }
}
