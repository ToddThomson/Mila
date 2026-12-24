/**
 * @file Qwen4Model.Q4_0.Cuda.cpp
 * @brief Qwen 4 with Q4_0 experts on CUDA at BF16, the experts split between device and pinned host memory: the split
 * network's logits against the network holding every expert on the device, and Qwen4Model's plan and reply.
 *
 * Specifications/Models/Qwen4-MoE.md 8, phase F step 1. The weights are the converter's BF16 files of the tiny
 * reference (Lib/Tools/Converters/README.md); each test skips when its input is absent.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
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

        constexpr TensorDataType P = TensorDataType::BF16;

        using Q4_0 = Quant::Weight::PerGroupInt4<32>;
        using ModelType = Qwen4Model<DeviceType::Cuda, P>;
        using Q4Network = Qwen4Transformer<DeviceType::Cuda, P, Q4_0>;
        using Q4Fp8CacheNetwork = Qwen4Transformer<DeviceType::Cuda, P, Q4_0, EmbeddingTableResidency::Device,
            Quant::KvCache::PerTokenKvFp8<>>;
        using Q8DenseNetwork = Qwen4Transformer<DeviceType::Cuda, P, Q4_0, EmbeddingTableResidency::Device,
            Quant::KvCache::NoKvCompression, Quant::Weight::PerGroupInt8<32>>;

        constexpr dim_t kContext = 32;
        constexpr dim_t kPrompt = 24;
        constexpr int kNewTokens = 8;
        constexpr dim_t kVocabulary = 256;
        constexpr dim_t kExperts = 8;

        fs::path captureDirectory()
        {
            return fs::path( TEST_DATA_DIR ) / "Models" / "Qwen4" / "qwen4_tiny_moe";
        }

        fs::path capturePath()
        {
            return captureDirectory() / "qwen4_tiny_moe_reference.safetensors";
        }

        fs::path weightsPath()
        {
            return captureDirectory() / "qwen4_tiny_moe_bf16.bin";
        }

        Qwen4ModelConfig q4ModelConfig()
        {
            Qwen4ModelConfig config( kContext );
            config.withWeightQuantization( WeightQuantization::Q4_0 );

            return config;
        }

        std::int32_t argmax( const float* logits )
        {
            return static_cast<std::int32_t>( std::max_element( logits, logits + kVocabulary ) - logits );
        }

        std::int64_t bitMismatches( const std::vector<float>& actual, const std::vector<float>& expected )
        {
            if ( actual.size() != expected.size() )
                return static_cast<std::int64_t>( std::max( actual.size(), expected.size() ) );

            std::int64_t mismatches = 0;

            for ( std::size_t i = 0; i < actual.size(); ++i )
            {
                if ( std::bit_cast<std::uint32_t>( actual[ i ] ) != std::bit_cast<std::uint32_t>( expected[ i ] ) )
                    ++mismatches;
            }

            return mismatches;
        }
    }

    class Qwen4ModelQ4CudaTests : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            if ( getDeviceCount( DeviceType::Cuda ) == 0 )
            {
                GTEST_SKIP() << "No CUDA device available";
            }

            if ( !fs::exists( capturePath() ) || !fs::exists( weightsPath() ) )
            {
                GTEST_SKIP() << "Qwen 4 tiny BF16 package not present at: " << captureDirectory().string();
            }

            context_ = createExecutionContext( Device::Cuda( 0 ) );

            Serialization::WeightsReader capture( capturePath() );

            const auto token_blob = capture.readTensorBlob<CpuMemoryResource>( "tokens" );
            tokens_.resize( static_cast<std::size_t>( token_blob.getMetadata().shape[ 0 ] ) );
            std::memcpy( tokens_.data(), token_blob.data(), tokens_.size() * sizeof( std::int32_t ) );
        }

        /// A greedy run's logits, the prefill's last row then each decode step's, from a network built and loaded by
        /// hand with @p on_device experts a layer in device memory, or every expert when there is no count.
        /// @p ranking orders the experts of each layer when it is not empty. With @p trades, experts are traded in the
        /// background of the decode steps, and traded_ counts those moved; with @p replay the
        /// decode steps are replayed, and replayed_ says whether replay survived. The first @p prompt tokens are the prompt,
        /// and decode fills the rest of the context.
        template<typename TNetwork = Q4Network>
        std::vector<std::vector<float>> handBuiltLogits( std::optional<dim_t> on_device, std::span<const std::int32_t> ranking = {},
            bool trades = false, bool replay = false, dim_t prompt = kPrompt )
        {
            const Serialization::WeightsReader settings( weightsPath() );
            TNetwork network( "qwen4", Qwen4Config::fromModelSettings( settings.getModelSettings() ), Device::Cuda( 0 ) );

            if ( on_device )
                network.placeExpertsOnDevice( *on_device, ranking );

            network.build( BuildContext( shape_t{ 1, kContext }, RuntimeMode::Inference ).withPrefillSize( kContext ) );
            network.setDecodeReplay( replay );
            traded_ = 0;

            Serialization::WeightsReader reader( weightsPath() );
            network.loadParameters( reader );

            Tensor<TensorDataType::INT32, CpuMemoryResource> host_prompt( Device::Cpu(), shape_t{ 1, prompt } );
            std::copy( tokens_.begin(), tokens_.begin() + prompt, host_prompt.data() );

            Tensor<TensorDataType::INT32, CudaDeviceMemoryResource> device_prompt( Device::Cuda( 0 ), shape_t{ 1, prompt } );
            copy( host_prompt, device_prompt );

            std::vector<std::vector<float>> steps;
            const std::vector<float> prefill = hostLogits( network, network.prefill( device_prompt ) );
            steps.emplace_back( prefill.end() - kVocabulary, prefill.end() );

            Tensor<TensorDataType::INT32, CpuMemoryResource> host_token( Device::Cpu(), shape_t{ 1, 1 } );
            Tensor<TensorDataType::INT32, CudaDeviceMemoryResource> device_token( Device::Cuda( 0 ), shape_t{ 1, 1 } );

            for ( dim_t position = prompt; position + 1 < kContext; ++position )
            {
                host_token.data()[ 0 ] = argmax( steps.back().data() );
                copy( host_token, device_token, context_.get() );
                context_->synchronize();

                // New trades every four steps at most, so the steps between find them part done.
                if ( trades )
                    network.tradeExperts( TNetwork::kExpertTradeInterval / 4 );

                steps.push_back( hostLogits( network, network.decode( device_token, position ) ) );
            }

            replayed_ = network.isDecodeReplayed();
            traded_ = network.expertsTraded();

            return steps;
        }

        /// A ranking unlike the experts' order and different in every layer: layer l's row counts down from l.
        static std::vector<std::int32_t> descendingRanking( dim_t layers )
        {
            std::vector<std::int32_t> ranking;

            for ( dim_t layer = 0; layer < layers; ++layer )
            {
                for ( dim_t rank = 0; rank < kExperts; ++rank )
                    ranking.push_back( static_cast<std::int32_t>( ( layer + kExperts * 2 - rank ) % kExperts ) );
            }

            return ranking;
        }

        static std::vector<std::int32_t> greedyTokens( const std::vector<std::vector<float>>& steps )
        {
            std::vector<std::int32_t> tokens;

            for ( const auto& step : steps )
                tokens.push_back( argmax( step.data() ) );

            return tokens;
        }

        std::vector<std::int32_t> greedyReply( ModelType& model ) const
        {
            GenerateParams params;
            params.max_new_tokens = kNewTokens;
            params.sampling.temperature = 0.0f;

            std::vector<std::int32_t> reply;
            const std::vector<std::int32_t> prompt( tokens_.begin(), tokens_.begin() + kPrompt );

            const GenerateStatus status = model.generate( prompt, [&]( std::int32_t token ) { reply.push_back( token ); }, params ).status;

            EXPECT_EQ( status, GenerateStatus::MaxNewTokensReached );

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
        dim_t traded_{ 0 };
        bool replayed_{ false };
    };

    // Where an expert is read from changes nothing the network computes: the prefill's and every decode step's logits are
    // bit for bit those of the network holding every expert on the device, with none of them there and with some.
    TEST_F( Qwen4ModelQ4CudaTests, SplitNetwork_LogitsBitIdenticalToTheNetworkOnTheDevice )
    {
        const auto whole = handBuiltLogits( std::nullopt );

        for ( const dim_t on_device : { dim_t{ 0 }, dim_t{ 3 } } )
        {
            const auto split = handBuiltLogits( on_device );

            ASSERT_EQ( split.size(), whole.size() );

            for ( std::size_t step = 0; step < whole.size(); ++step )
            {
                EXPECT_EQ( bitMismatches( split[ step ], whole[ step ] ), 0 )
                    << std::format( "{} experts a layer on the device, step {}", on_device, step );
            }
        }
    }

    // Every layer's device holds the first experts of its own row of the ranking, and the logits stay the same.
    TEST_F( Qwen4ModelQ4CudaTests, RankedPlacement_HoldsEachLayersFirstExperts )
    {
        const Serialization::WeightsReader settings( weightsPath() );
        const Qwen4Config config = Qwen4Config::fromModelSettings( settings.getModelSettings() );
        const dim_t layers = config.getNumLayers();
        Q4Network network( "qwen4", config, Device::Cuda( 0 ) );
        const std::vector<std::int32_t> ranking = descendingRanking( layers );
        constexpr dim_t kOnDevice = 3;

        network.placeExpertsOnDevice( kOnDevice, ranking );

        for ( dim_t layer = 0; layer < layers; ++layer )
        {
            const auto row = std::span( ranking ).subspan( static_cast<std::size_t>( layer * kExperts ), kOnDevice );

            for ( dim_t expert = 0; expert < kExperts; ++expert )
            {
                const bool ranked = std::ranges::find( row, static_cast<std::int32_t>( expert ) ) != row.end();

                EXPECT_EQ( network.isExpertOnDevice( layer, expert ), ranked ) << std::format( "layer {}, expert {}", layer, expert );
            }
        }

        const auto whole = handBuiltLogits( std::nullopt );
        const auto split = handBuiltLogits( kOnDevice, ranking );

        ASSERT_EQ( split.size(), whole.size() );

        for ( std::size_t step = 0; step < whole.size(); ++step )
            EXPECT_EQ( bitMismatches( split[ step ], whole[ step ] ), 0 ) << "step " << step;
    }

    // Trading experts between decode steps changes no logit, with decode replayed and the replay kept: a trade rewrites the
    // table a recorded step reads, never where it is.
    TEST_F( Qwen4ModelQ4CudaTests, TradedExperts_LogitsBitIdenticalAndReplayKept )
    {
        constexpr dim_t kShortPrompt = 8;
        const auto whole = handBuiltLogits( std::nullopt, {}, false, false, kShortPrompt );

        for ( const bool replay : { false, true } )
        {
            const auto traded = handBuiltLogits( 3, {}, true, replay, kShortPrompt );
            const std::string decoded = replay ? "replayed" : "called";

            EXPECT_GT( traded_, 0 ) << decoded << ": no expert moved";

            if ( replay )
                EXPECT_TRUE( replayed_ ) << "the trades turned replay off";

            ASSERT_EQ( traded.size(), whole.size() );

            for ( std::size_t step = 0; step < whole.size(); ++step )
                EXPECT_EQ( bitMismatches( traded[ step ], whole[ step ] ), 0 ) << decoded << ", step " << step;
        }
    }

    // Several tokens a call over split banks: the pass copies its host experts into the staging slots a prefill also uses.
    // Three conversations, so a prefill writes the slots between passes replayed from one recording. Bit for bit the
    // network on the device.
    TEST_F( Qwen4ModelQ4CudaTests, SplitNetwork_DecodeTokensBitIdenticalAcrossPrefills )
    {
        constexpr dim_t kRows = 3;
        constexpr dim_t kStart = 14;

        const auto conversations = [&]( std::optional<dim_t> on_device, bool replay )
        {
            Q4Network network( "qwen4", Qwen4Config::fromModelSettings( Serialization::WeightsReader( weightsPath() ).getModelSettings() )
                .withDecodeTokens( kRows ), Device::Cuda( 0 ) );

            if ( on_device )
                network.placeExpertsOnDevice( *on_device );

            network.build( BuildContext( shape_t{ 1, kContext }, RuntimeMode::Inference ).withPrefillSize( kContext ) );
            network.setDecodeReplay( replay );

            Serialization::WeightsReader reader( weightsPath() );
            network.loadParameters( reader );

            Tensor<TensorDataType::INT32, CudaDeviceMemoryResource> input( Device::Cuda( 0 ), shape_t{ 1, kRows } );
            std::vector<std::vector<float>> passes;

            for ( const int conversation : { 0, 1, 2 } )
            {
                const auto hostTokens = [&]( dim_t first, dim_t count )
                {
                    Tensor<TensorDataType::INT32, CpuMemoryResource> host( Device::Cpu(), shape_t{ 1, count } );

                    for ( dim_t i = 0; i < count; ++i )
                        host.data()[ i ] = ( tokens_[ first + i ] + 37 * conversation ) % static_cast<std::int32_t>( kVocabulary );

                    return host;
                };

                Tensor<TensorDataType::INT32, CudaDeviceMemoryResource> prompt( Device::Cuda( 0 ), shape_t{ 1, kStart } );
                copy( hostTokens( 0, kStart ), prompt );
                passes.push_back( hostLogits( network, network.prefill( prompt ) ) );

                for ( dim_t position = kStart; position + kRows <= kContext; position += kRows )
                {
                    copy( hostTokens( position, kRows ), input, context_.get() );
                    context_->synchronize();
                    passes.push_back( hostLogits( network, network.decodeTokens( input, position ) ) );
                }
            }

            EXPECT_EQ( network.isDecodeReplayed(), replay );

            return passes;
        };

        const auto whole = conversations( std::nullopt, false );

        for ( const dim_t on_device : { dim_t{ 0 }, dim_t{ 3 } } )
        {
            for ( const bool replay : { false, true } )
            {
                const auto split = conversations( on_device, replay );
                ASSERT_EQ( split.size(), whole.size() );

                for ( std::size_t pass = 0; pass < whole.size(); ++pass )
                {
                    EXPECT_EQ( bitMismatches( split[ pass ], whole[ pass ] ), 0 ) << std::format( "{} experts a layer on the device, {}, pass {}",
                        on_device, replay ? "replayed" : "called", pass );
                }
            }
        }
    }

    // The model takes the ranking beside its weights: one for this model loads and replies the same, and one that ranks
    // another number of experts, or repeats one, is refused.
    TEST_F( Qwen4ModelQ4CudaTests, Load_ReadsTheRankingBesideTheWeights )
    {
        const fs::path directory = fs::temp_directory_path() / "mila_qwen4_expert_ranking";
        fs::create_directories( directory );
        fs::copy_file( weightsPath(), directory / weightsPath().filename(), fs::copy_options::overwrite_existing );

        const auto writeRanking = [&]( const std::vector<std::int32_t>& ranking, dim_t experts )
        {
            Serialization::SafeTensorsWriter writer( directory / Q4Network::kExpertRankingFileName );
            writer.declareTensor( "expert_ranking", TensorDataType::INT32,
                shape_t{ static_cast<dim_t>( ranking.size() ) / experts, experts } );
            writer.beginData();
            writer.writeTensorData( "expert_ranking", ranking.data(), ranking.size() * sizeof( std::int32_t ) );
            writer.close();
        };

        const auto load = [&]
        {
            return ModelType::load( directory / weightsPath().filename(), q4ModelConfig(), Device::Cuda( 0 ) );
        };

        const Serialization::WeightsReader settings( weightsPath() );
        std::vector<std::int32_t> ranking = descendingRanking(
            Qwen4Config::fromModelSettings( settings.getModelSettings() ).getNumLayers() );

        writeRanking( ranking, kExperts );
        EXPECT_EQ( greedyReply( *load() ), greedyTokens( handBuiltLogits( std::nullopt ) ) );

        writeRanking( ranking, kExperts / 2 );
        EXPECT_THROW( load(), std::runtime_error ) << "rows of another length";

        ranking[ 1 ] = ranking[ 0 ];
        writeRanking( ranking, kExperts );
        EXPECT_THROW( load(), std::invalid_argument ) << "a repeated expert";

        std::error_code ignored;
        fs::remove_all( directory, ignored );
    }

    // The tiny model's bank fits the device whole, so the plan holds every expert there: its host memory is the token
    // embedding's alone, as the plan with BF16 experts has it.
    TEST_F( Qwen4ModelQ4CudaTests, Plan_HoldsEveryExpertThatFits )
    {
        const auto plans = ModelType::planDeployment( weightsPath(),
            DeploymentRequest::fromModelConfig( q4ModelConfig() ).withAllowedDevices( Device::Cuda( 0 ) ) );
        const auto unquantized = ModelType::planDeployment( weightsPath(),
            DeploymentRequest::fromModelConfig( Qwen4ModelConfig( kContext ) ).withAllowedDevices( Device::Cuda( 0 ) ) );

        ASSERT_TRUE( plans.has_value() );
        ASSERT_TRUE( unquantized.has_value() );
        ASSERT_TRUE( plans->best().expertsOnDevice().has_value() );
        EXPECT_EQ( *plans->best().expertsOnDevice(), kExperts );
        EXPECT_FALSE( unquantized->best().expertsOnDevice().has_value() );
        EXPECT_EQ( plans->best().footprint().host_parameter_bytes, unquantized->best().footprint().host_parameter_bytes );
        EXPECT_EQ( plans->best().weightQuantization(), WeightQuantization::Q4_0 );
    }

    // The model's greedy reply, decode replayed, is the hand-built network's.
    TEST_F( Qwen4ModelQ4CudaTests, Generate_IsTheHandBuiltNetworksReply )
    {
        auto model = ModelType::load( weightsPath(), q4ModelConfig(), Device::Cuda( 0 ) );

        EXPECT_EQ( greedyReply( *model ), greedyTokens( handBuiltLogits( std::nullopt ) ) );
    }

    // A request for the FP8 KV cache is planned at less state than the BF16 cache, and loads the network that holds it:
    // the greedy reply, decode replayed, is the hand-built one's.
    TEST_F( Qwen4ModelQ4CudaTests, Fp8KvCache_IsPlannedAndGeneratesAsTheHandBuiltNetwork )
    {
        const auto config = q4ModelConfig().withKvCacheCompression( KvCacheCompression::FP8 );
        const auto planOf = [&]( const Qwen4ModelConfig& asked )
        {
            return ModelType::planDeployment( weightsPath(),
                DeploymentRequest::fromModelConfig( asked ).withAllowedDevices( Device::Cuda( 0 ) ) );
        };

        const auto fp8 = planOf( config );
        const auto bf16 = planOf( q4ModelConfig() );

        ASSERT_TRUE( fp8.has_value() );
        ASSERT_TRUE( bf16.has_value() );
        EXPECT_EQ( fp8->best().kvCacheCompression(), KvCacheCompression::FP8 );
        EXPECT_LE( fp8->best().footprint().device_state_bytes, bf16->best().footprint().device_state_bytes );

        auto model = ModelType::load( weightsPath(), config, Device::Cuda( 0 ) );

        EXPECT_EQ( greedyReply( *model ), greedyTokens( handBuiltLogits<Q4Fp8CacheNetwork>( std::nullopt ) ) );
    }

    // Q8_0 dense projections beside the Q4_0 experts: planned at fewer device bytes than BF16 ones, and the greedy reply,
    // decode replayed, is the hand-built network's.
    TEST_F( Qwen4ModelQ4CudaTests, Q8_0Projections_ArePlannedAndGenerateAsTheHandBuiltNetwork )
    {
        auto config = q4ModelConfig();
        config.withWeightQuantization( WeightQuantization::Q4_0Q8_0 );

        const auto planOf = [&]( const Qwen4ModelConfig& asked )
        {
            return ModelType::planDeployment( weightsPath(),
                DeploymentRequest::fromModelConfig( asked ).withAllowedDevices( Device::Cuda( 0 ) ) );
        };

        const auto q8_0 = planOf( config );
        const auto bf16 = planOf( q4ModelConfig() );

        ASSERT_TRUE( q8_0.has_value() );
        ASSERT_TRUE( bf16.has_value() );
        EXPECT_EQ( q8_0->best().weightQuantization(), WeightQuantization::Q4_0Q8_0 );
        EXPECT_LT( q8_0->best().footprint().device_parameter_bytes, bf16->best().footprint().device_parameter_bytes );

        auto model = ModelType::load( weightsPath(), config, Device::Cuda( 0 ) );

        EXPECT_EQ( greedyReply( *model ), greedyTokens( handBuiltLogits<Q8DenseNetwork>( std::nullopt ) ) );
    }

    TEST_F( Qwen4ModelQ4CudaTests, PlaceExpertsOnDevice_RefusesACountPastTheExperts )
    {
        const Serialization::WeightsReader settings( weightsPath() );
        Q4Network network( "qwen4", Qwen4Config::fromModelSettings( settings.getModelSettings() ), Device::Cuda( 0 ) );

        EXPECT_THROW( network.placeExpertsOnDevice( kExperts + 1 ), std::invalid_argument );
        EXPECT_THROW( network.placeExpertsOnDevice( -1 ), std::invalid_argument );
        EXPECT_THROW( network.placeExpertsOnDevice( 1, std::vector<std::int32_t>{ 0, 1 } ), std::invalid_argument );
    }
}
