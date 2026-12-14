/**
 * @file SavedState.Cuda.cpp
 * @brief A conversation's saved state, put back after another conversation ran over every layer, goes on as the run
 *        that never stopped, bit for bit (Specifications/Apps/AssistantMasterSession.md 8.2 and 8.4).
 *
 * On small seeded Llama, Gemma and Qwen networks, decode replay on and off; and on the published models, through
 * LanguageModel, whose state carries the prefix-reuse records and the sampling stream as well.
 */

#include <gtest/gtest.h>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

import Mila;

#include "Common/DecodeHarness.h"
#include "Measurement/LogLikelihoodHarness.h"
#include "Common/TinyDecodeNetworks.h"

namespace Mila::Tests::Dnn::Models
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;

    namespace fs = std::filesystem;

    namespace
    {
        using TinyLlama = LlamaTransformer<DeviceType::Cuda, TensorDataType::BF16>;
        using TinyLlamaFp8Kv = LlamaTransformer<DeviceType::Cuda, TensorDataType::BF16,
            Quant::Weight::NoWeightQuant, Quant::KvCache::PerTokenKvFp8<>>;
        using TinyGemma = GemmaTransformer<DeviceType::Cuda, TensorDataType::BF16,
            Quant::Weight::NoWeightQuant, GemmaModel<DeviceType::Cuda, TensorDataType::BF16>::GemmaSlidingKvPolicy>;
        using TinyQwen = QwenTransformer<DeviceType::Cuda, TensorDataType::BF16>;

        constexpr dim_t kContextLength = 512;

        // The tiny Gemma's ring is 128 + 64 - 1 = 191 rows and rewinds 63 behind its fill: 100 + 150 wraps it past
        // the prompt's end.
        constexpr dim_t kPrompt = 100;
        constexpr dim_t kBeforeSave = 150;
        constexpr dim_t kAfter = 40;

        std::int32_t tokenAt( dim_t position, std::int32_t salt = 7 )
        {
            return static_cast<std::int32_t>( ( salt + 37 * position ) % Common::kTinyVocabulary );
        }

        std::vector<std::int32_t> tokensTo( dim_t length, std::int32_t salt )
        {
            std::vector<std::int32_t> tokens;

            for ( dim_t position = 0; position < length; ++position )
                tokens.push_back( tokenAt( position, salt ) );

            return tokens;
        }

        /// Teacher-forced from `first`, so one step's difference cannot move the next.
        template<typename TNetwork>
        std::vector<std::vector<float>> decodeSteps( TNetwork& network, Common::DecodeInput<TNetwork>& input,
            dim_t first, dim_t steps )
        {
            std::vector<std::vector<float>> logits;

            for ( dim_t position = first; position < first + steps; ++position )
                logits.push_back( Measurement::hostLogits( network, network.decode( input.set( tokenAt( position ) ), position ) ) );

            return logits;
        }

        std::size_t differingSteps( const std::vector<std::vector<float>>& a, const std::vector<std::vector<float>>& b )
        {
            std::size_t differing = a.size() > b.size() ? a.size() - b.size() : b.size() - a.size();

            for ( std::size_t i = 0; i < a.size() && i < b.size(); ++i )
            {
                if ( a[ i ].size() != b[ i ].size()
                    || std::memcmp( a[ i ].data(), b[ i ].data(), a[ i ].size() * sizeof( float ) ) != 0 )
                {
                    ++differing;
                }
            }

            return differing;
        }

        struct ParkedRun
        {
            std::vector<std::vector<float>> never_parked;
            std::vector<std::vector<float>> after;
            bool replayed{ false };
            bool returns_to_prompt_end{ false };
        };

        /**
         * A prompt, its end saved for a return, and a reply; the state saved; the next steps decoded, which is the run
         * never parked. Then another conversation prefilled over every row, and, when `restore`, the state put back;
         * the same steps decoded again.
         */
        template<typename TNetwork, typename TConfig>
        ParkedRun runParked( const TConfig& config, bool replay, bool restore )
        {
            auto network = Common::buildTinyNetwork<TNetwork>( config, kContextLength );
            network->setDecodeReplay( replay );

            Common::DecodeInput<TNetwork> input( *network );

            ( void )Measurement::hostLogits( *network, network->prefill( Measurement::deviceTokens( *network, tokensTo( kPrompt, 7 ) ) ) );
            EXPECT_EQ( network->savePosition(), kPrompt );
            ( void )decodeSteps( *network, input, kPrompt, kBeforeSave );

            ModelState state;
            network->saveState( state );
            network->synchronize();

            ParkedRun run;
            run.never_parked = decodeSteps( *network, input, kPrompt + kBeforeSave, kAfter );

            const dim_t other_length = kPrompt + kBeforeSave + kAfter;
            ( void )Measurement::hostLogits( *network, network->prefill( Measurement::deviceTokens( *network, tokensTo( other_length, 11 ) ) ) );

            if ( restore )
                network->restoreState( state );

            run.after = decodeSteps( *network, input, kPrompt + kBeforeSave, kAfter );
            run.replayed = network->isDecodeReplayed();
            run.returns_to_prompt_end = network->rewindKvCache( kPrompt );

            return run;
        }

        template<typename TNetwork, typename TConfig>
        void expectRestoredContinuesAsNeverParked( const TConfig& config, bool replay )
        {
            const ParkedRun run = runParked<TNetwork>( config, replay, true );

            EXPECT_EQ( differingSteps( run.after, run.never_parked ), 0u ) << "a restored step differs from the run never parked";
            EXPECT_TRUE( run.returns_to_prompt_end ) << "the saved position did not come back with the state";

            if ( replay )
                EXPECT_TRUE( run.replayed ) << "a restore turned decode replay off";
        }

        /// The comparison above passes through the restore: without it, the other conversation's caches give others.
        template<typename TNetwork, typename TConfig>
        void expectWithoutTheRestoreTheStepsDiffer( const TConfig& config )
        {
            const ParkedRun run = runParked<TNetwork>( config, false, false );

            EXPECT_EQ( differingSteps( run.after, run.never_parked ), static_cast<std::size_t>( kAfter ) );
        }

        class SavedStateCudaTests : public ::testing::Test
        {
        protected:
            void SetUp() override
            {
                if ( getDeviceCount( DeviceType::Cuda ) == 0 )
                    GTEST_SKIP() << "CUDA device not available";
            }
        };
    }

    TEST_F( SavedStateCudaTests, Llama_RestoredContinuesAsNeverParked )
    {
        expectRestoredContinuesAsNeverParked<TinyLlama>( Common::tinyLlamaConfig( kContextLength ), false );
        expectRestoredContinuesAsNeverParked<TinyLlama>( Common::tinyLlamaConfig( kContextLength ), true );
        expectWithoutTheRestoreTheStepsDiffer<TinyLlama>( Common::tinyLlamaConfig( kContextLength ) );
    }

    TEST_F( SavedStateCudaTests, LlamaFp8Cache_RestoredContinuesAsNeverParked )
    {
        expectRestoredContinuesAsNeverParked<TinyLlamaFp8Kv>( Common::tinyLlamaConfig( kContextLength ), true );
    }

    TEST_F( SavedStateCudaTests, GemmaRing_RestoredContinuesAsNeverParked )
    {
        expectRestoredContinuesAsNeverParked<TinyGemma>( Common::tinyGemmaConfig( kContextLength ), false );
        expectRestoredContinuesAsNeverParked<TinyGemma>( Common::tinyGemmaConfig( kContextLength ), true );
        expectWithoutTheRestoreTheStepsDiffer<TinyGemma>( Common::tinyGemmaConfig( kContextLength ) );
    }

    TEST_F( SavedStateCudaTests, QwenHybrid_RestoredContinuesAsNeverParked )
    {
        expectRestoredContinuesAsNeverParked<TinyQwen>( Common::tinyQwenConfig( kContextLength ), false );
        expectRestoredContinuesAsNeverParked<TinyQwen>( Common::tinyQwenConfig( kContextLength ), true );
        expectWithoutTheRestoreTheStepsDiffer<TinyQwen>( Common::tinyQwenConfig( kContextLength ) );
    }

    TEST_F( SavedStateCudaTests, RestoreRefusesAnotherNetworksState )
    {
        auto network = Common::buildTinyNetwork<TinyLlama>( Common::tinyLlamaConfig( kContextLength ), kContextLength );
        auto other = Common::buildTinyNetwork<TinyQwen>( Common::tinyQwenConfig( kContextLength ), kContextLength );

        ( void )Measurement::hostLogits( *network, network->prefill( Measurement::deviceTokens( *network, tokensTo( kPrompt, 7 ) ) ) );

        ModelState state;
        network->saveState( state );

        EXPECT_THROW( other->restoreState( state ), std::invalid_argument );
    }

    // ====================================================================
    // Through LanguageModel, on the published models
    // ====================================================================

    namespace
    {
        constexpr std::uint64_t kSeed = 42;
        constexpr int kReply = 24;

        fs::path modelsDirectory()
        {
            return fs::path( TEST_DATA_DIR ) / "models";
        }

        std::vector<std::int32_t> promptOf( std::size_t length, std::int32_t first )
        {
            std::vector<std::int32_t> prompt( length );

            for ( std::size_t index = 0; index < length; ++index )
                prompt[ index ] = static_cast<std::int32_t>( first + ( 37 * index ) % 7000 );

            return prompt;
        }

        template<typename TModel>
        std::vector<std::int32_t> replyTo( TModel& model, const std::vector<std::int32_t>& prompt, const GenerateParams& params )
        {
            std::vector<std::int32_t> reply;
            [[maybe_unused]] const auto status = model.generate(
                prompt, [&]( std::int32_t token ) { reply.push_back( token ); }, params );

            return reply;
        }

        /**
         * One conversation run straight through, then again with its state saved after the first reply, another
         * conversation sampled in between, and the state put back: the second reply is the same, its prefix reused as
         * the first run reused it and its draws taken from the conversation's own sampling stream, seeded once.
         */
        template<typename TModel, typename TConfig>
        void expectModelGoesOnAsNeverParked( const std::string& label, const fs::path& weights, const TConfig& config )
        {
            if ( !fs::exists( weights ) )
                GTEST_SKIP() << "Not present: " << weights.string();

            auto model = TModel::load( weights, config, Device::Cuda( 0 ) );
            ASSERT_NE( model, nullptr );

            GenerateParams sampled;
            sampled.max_new_tokens = kReply;
            sampled.sampling.temperature = 1.0f;
            sampled.sampling.top_k = 0;
            sampled.sampling.top_p = 1.0f;

            // A stop no reply here samples, so every reply runs its whole length.
            sampled.stop_tokens = { 999999 };

            const auto unrelated = promptOf( 32, 3000 );
            const auto first = promptOf( 48, 1000 );
            const auto other = promptOf( 64, 2000 );

            const auto continued = [&]( const std::vector<std::int32_t>& reply )
            {
                std::vector<std::int32_t> prompt = first;
                prompt.insert( prompt.end(), reply.begin(), reply.end() );

                const auto more = promptOf( 16, 4000 );
                prompt.insert( prompt.end(), more.begin(), more.end() );

                return prompt;
            };

            model->seedSampler( kSeed );
            ( void )replyTo( *model, unrelated, sampled );
            const auto straight_first = replyTo( *model, first, sampled );
            const auto straight_second = replyTo( *model, continued( straight_first ), sampled );

            model->seedSampler( kSeed );
            ( void )replyTo( *model, unrelated, sampled );
            const auto parked_first = replyTo( *model, first, sampled );

            ModelState state;
            model->saveState( state );
            EXPECT_TRUE( state.holdsConversation() );
            EXPECT_GT( state.hostBytes(), 0u );

            ( void )replyTo( *model, other, sampled );

            model->restoreState( state );
            EXPECT_FALSE( state.holdsConversation() );

            const auto parked_second = replyTo( *model, continued( parked_first ), sampled );

            ASSERT_EQ( parked_first, straight_first ) << label;
            ASSERT_EQ( straight_second.size(), static_cast<std::size_t>( kReply ) ) << label;
            EXPECT_EQ( parked_second, straight_second ) << label << ": the conversation did not go on as if never parked";

            EXPECT_THROW( model->restoreState( state ), std::logic_error ) << label << ": a spent state restored";
        }
    }

    TEST( SavedStateModelCudaTests, Llama32_3B_Bf16 )
    {
        expectModelGoesOnAsNeverParked<LlamaModel<DeviceType::Cuda, TensorDataType::BF16>>(
            "llama 3.2 3b bf16", modelsDirectory() / "llama" / "llama32_3b_instruct_bf16.bin", LlamaModelConfig( 4096 ) );
    }

    TEST( SavedStateModelCudaTests, Gemma4_12B_Fp4 )
    {
        GemmaModelConfig config;
        config.withContextLength( 4096 ).withWeightQuantization( WeightQuantization::FP4 );

        expectModelGoesOnAsNeverParked<GemmaModel<DeviceType::Cuda, TensorDataType::BF16>>(
            "gemma 4 12b fp4", modelsDirectory() / "gemma" / "gemma4_12b_it_fp4.safetensors", config );
    }
}
