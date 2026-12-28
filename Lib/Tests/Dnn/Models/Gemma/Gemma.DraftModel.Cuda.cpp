/**
 * @file Gemma.DraftModel.Cuda.cpp
 * @brief A Gemma network built with a draft model beside it (Gemma4Mtp.md 4.1), and greedy generation through it.
 *
 * The seeded tiny Gemma carries a seeded tiny draft model, for what needs no weights: the plan prices exactly what the
 * build allocates, and a draft reads the caches without writing them. The 12B and Google's draft model, where they
 * are on disk, for what does: greedy generation with the draft model gives tokens the 12B itself chooses.
 */

#include <gtest/gtest.h>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <vector>

import Mila;

#include "Common/DecodeHarness.h"
#include "Measurement/LogLikelihoodHarness.h"
#include "Common/TinyDecodeNetworks.h"
#include "Dnn/Models/Gemma/Gemma.DraftedReplyCheck.h"

namespace Mila::Tests::Dnn::Models
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Deployment;

    namespace fs = std::filesystem;

    namespace
    {
        using GemmaBf16 = GemmaModel<DeviceType::Cuda, TensorDataType::BF16>;
        using TinyGemma = GemmaTransformer<DeviceType::Cuda, TensorDataType::BF16,
            Quant::Weight::NoWeightQuant, GemmaBf16::GemmaSlidingKvPolicy>;
        using TinyQuantizedGemma = GemmaTransformer<DeviceType::Cuda, TensorDataType::BF16,
            Quant::Weight::PerGroupInt4<32>, GemmaBf16::GemmaSlidingKvPolicy>;
        using CountedTinyGemma = Common::CountedDecodeNetwork<TinyGemma>;

        constexpr dim_t kContextLength = 256;
        constexpr dim_t kDraftTokens = 4;

        /// A draft model the tiny Gemma can carry: its head sizes, window and key/value heads are the network's.
        GemmaConfig tinyDrafterConfig( const GemmaConfig& target )
        {
            return GemmaConfig( 128, 2 )
                .withVocabularyLength( Common::kTinyVocabulary )
                .withMaxSequenceLength( target.getMaxSequenceLength() )
                .withNumHeads( 4 )
                .withNumKVHeads( target.getNumKVHeads() )
                .withHeadDim( target.getHeadDim() )
                .withGlobalHeadDim( target.getGlobalHeadDim() )
                .withNumGlobalKVHeads( target.getNumGlobalKVHeads() )
                .withHiddenDimension( 256 )
                .withRMSNormEpsilon( 1e-6f )
                .withWindow( target.getWindow() )
                .withSlidingWindowPattern( 2 )
                .withGlobalRotaryDim( target.getGlobalRotaryDim() )
                .withRoPETheta( target.getRoPEThetaLocal() )
                .withGlobalRoPETheta( target.getRoPEThetaGlobal() )
                .withTieWordEmbeddings( true );
        }

        GemmaConfig tinyConfig()
        {
            return Common::tinyGemmaConfig( kContextLength ).withDecodeTokens( kDraftTokens + 1 );
        }

        BuildContext tinyBuildContext()
        {
            return BuildContext( shape_t{ 1, kContextLength }, RuntimeMode::Inference, true )
                .withPrefillSize( Common::kTinyPrefillRows );
        }

        /// The tiny Gemma, with the tiny draft model when asked, its parameters from the tiny networks' seed.
        template<typename TNetwork = TinyGemma>
        std::unique_ptr<TNetwork> buildTinyGemma( bool with_drafter )
        {
            auto& generator = Core::RandomGenerator::getInstance();
            const unsigned int previous = generator.getSeed();
            generator.setSeed( Common::kTinyDecodeSeed );

            auto network = std::make_unique<TNetwork>( "tiny", tinyConfig(), Device::Cuda( 0 ) );

            if ( with_drafter )
                network->addDrafter( tinyDrafterConfig( network->getConfig() ) );

            network->build( tinyBuildContext() );
            network->synchronize();

            generator.setSeed( previous );

            return network;
        }

        std::vector<std::int32_t> tokensFrom( std::size_t first, std::size_t count )
        {
            std::vector<std::int32_t> tokens( count );

            for ( std::size_t i = 0; i < count; ++i )
                tokens[ i ] = static_cast<std::int32_t>( ( 7 + 31 * ( first + i ) ) % Common::kTinyVocabulary );

            return tokens;
        }

        fs::path gemmaData( const char* file )
        {
            return fs::path( TEST_DATA_DIR ) / "models" / "gemma" / file;
        }
    }

    /// The plan's price of the tiny network with a draft model against what its build allocates, category by category.
    template<typename TNetwork>
    void expectPricedAsBuilt()
    {
        const BuildContext priced = BuildContext( shape_t{ 1, kContextLength }, RuntimeMode::Inference, false )
            .withAllocationGranularity( allocationGranularity( Device::Cuda( 0 ) ) )
            .withPrefillSize( Common::kTinyPrefillRows );

        MemoryStats predicted_with;
        MemoryStats predicted_without;

        {
            TNetwork predictor( "tiny", tinyConfig(), Device::Cuda( 0 ) );
            predicted_without = predictor.getRequiredMemory( priced );
        }

        {
            TNetwork predictor( "tiny", tinyConfig(), Device::Cuda( 0 ) );
            predictor.addDrafter( tinyDrafterConfig( predictor.getConfig() ) );
            predicted_with = predictor.getRequiredMemory( priced );
        }

        MemoryStats built;

        {
            TNetwork network( "tiny", tinyConfig(), Device::Cuda( 0 ) );
            network.addDrafter( tinyDrafterConfig( network.getConfig() ) );
            network.build( priced );
            built = network.getMemoryStats();
        }

        EXPECT_EQ( predicted_with.device_parameter_bytes, built.device_parameter_bytes );
        EXPECT_EQ( predicted_with.device_state_bytes, built.device_state_bytes );
        EXPECT_EQ( predicted_with.device_scratch_bytes, built.device_scratch_bytes );
        EXPECT_GT( predicted_with.device_parameter_bytes, predicted_without.device_parameter_bytes );
    }

    class GemmaDraftModelCudaTests : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            if ( getDeviceCount( DeviceType::Cuda ) == 0 )
            {
                GTEST_SKIP() << "Needs a CUDA device";
            }
        }
    };

    // Deployment.md 2.1: a selection is priced exactly, category by category, and a network without one allocates
    // nothing for it. One network alive at a time, as PlanEqualsBuild.Cuda.cpp prices.
    TEST_F( GemmaDraftModelCudaTests, PricedAsBuilt )
    {
        expectPricedAsBuilt<TinyGemma>();
    }

    // A quantized network, whose draft model's head is at six bits as its own table is (Gemma4Mtp.md 4.7).
    TEST_F( GemmaDraftModelCudaTests, PricedAsBuiltWithASixBitHead )
    {
        static_assert( TinyQuantizedGemma::DrafterType::HeadType::kWeightDtype == TensorDataType::UINT8 );

        expectPricedAsBuilt<TinyQuantizedGemma>();
    }

    // Gemma4Mtp.md 4.3: a draft reads the caches and writes nothing, so the decode after it is the decode without it,
    // bit for bit. Its tokens are a function of the network's state: two drafts from one state agree.
    TEST_F( GemmaDraftModelCudaTests, ADraftLeavesTheCachesAsTheyWere )
    {
        const auto prompt = tokensFrom( 0, 40 );
        const auto next = tokensFrom( 40, 1 );
        const dim_t position = static_cast<dim_t>( prompt.size() );

        auto drafted = buildTinyGemma( true );
        auto plain = buildTinyGemma( true );

        ( void )Measurement::hostLogits( *drafted, drafted->prefill( Measurement::deviceTokens( *drafted, prompt ) ) );
        ( void )Measurement::hostLogits( *plain, plain->prefill( Measurement::deviceTokens( *plain, prompt ) ) );

        std::vector<std::int32_t> slots( kDraftTokens + 1, 0 );
        slots[ 0 ] = next[ 0 ];

        auto first = Measurement::deviceTokens( *drafted, slots );
        auto second = Measurement::deviceTokens( *drafted, slots );
        drafted->draftTokens( first, position, 0 );
        drafted->draftTokens( second, position, 0 );
        drafted->synchronize();

        const auto first_draft = toHost<TensorDataType::INT32>( first );
        const auto second_draft = toHost<TensorDataType::INT32>( second );

        EXPECT_EQ( std::memcmp( first_draft.data(), second_draft.data(), sizeof( std::int32_t ) * slots.size() ), 0 );
        EXPECT_EQ( first_draft.data()[ 0 ], next[ 0 ] ) << "the draft overwrote the known token";

        for ( std::size_t i = 1; i < slots.size(); ++i )
        {
            EXPECT_GE( first_draft.data()[ i ], 0 );
            EXPECT_LT( first_draft.data()[ i ], Common::kTinyVocabulary );
        }

        const auto after_draft = Measurement::hostLogits( *drafted,
            drafted->decode( Measurement::deviceTokens( *drafted, next ), position ) );
        const auto without_draft = Measurement::hostLogits( *plain,
            plain->decode( Measurement::deviceTokens( *plain, next ), position ) );

        EXPECT_EQ( std::memcmp( after_draft.data(), without_draft.data(), after_draft.size() * sizeof( float ) ), 0 );
    }

    // AssistantMasterSession.md 8.3: a draft paused between rounds goes on from the row the last check left it, which
    // another conversation's passes write over. Kept before the other conversation runs and put back after, with the
    // conversation's state, the draft is the one never interrupted; without the row put back it is not.
    TEST_F( GemmaDraftModelCudaTests, ADraftsRowKeptAndRestored_DraftsAsNeverInterrupted )
    {
        const auto prompt = tokensFrom( 0, 40 );
        const auto other = tokensFrom( 500, 30 );
        const dim_t check_position = static_cast<dim_t>( prompt.size() );

        // A round that kept the token at its position and three drafts: the next draft continues from row 3.
        const dim_t hidden_row = 3;
        const dim_t position = check_position + hidden_row + 1;
        const std::int32_t first = tokensFrom( 900, 1 )[ 0 ];

        const auto draftFrom = [&]( auto& network )
        {
            std::vector<std::int32_t> slots( kDraftTokens + 1, 0 );
            slots[ 0 ] = first;

            auto tokens = Measurement::deviceTokens( network, slots );
            network.draftTokens( tokens, position, hidden_row );
            network.synchronize();

            const auto host = toHost<TensorDataType::INT32>( tokens );

            return std::vector<std::int32_t>( host.data(), host.data() + host.size() );
        };

        const auto interrupted = [&]( bool put_the_row_back )
        {
            auto network = buildTinyGemma( true );

            ( void )Measurement::hostLogits( *network, network->prefill( Measurement::deviceTokens( *network, prompt ) ) );
            ( void )Measurement::hostLogits( *network, network->decodeTokens(
                Measurement::deviceTokens( *network, tokensFrom( 40, kDraftTokens + 1 ) ), check_position ) );
            EXPECT_TRUE( network->rewindKvCache( position ) );

            const auto never_interrupted = draftFrom( *network );

            const auto kept = network->keepDraftRow( hidden_row );
            ModelState state;
            network->saveState( state );
            network->synchronize();

            // Another conversation's prefill and check write every row the draft could continue from.
            ( void )Measurement::hostLogits( *network, network->prefill( Measurement::deviceTokens( *network, other ) ) );
            ( void )Measurement::hostLogits( *network, network->decodeTokens(
                Measurement::deviceTokens( *network, tokensFrom( 530, kDraftTokens + 1 ) ), static_cast<dim_t>( other.size() ) ) );

            network->restoreState( state );

            if ( put_the_row_back )
                network->restoreDraftRow( hidden_row, *kept );

            return std::pair{ never_interrupted, draftFrom( *network ) };
        };

        const auto [ never_interrupted, restored ] = interrupted( true );
        EXPECT_EQ( restored, never_interrupted ) << "a draft resumed from its kept row differs from the one never interrupted";

        const auto [ reference, without_the_row ] = interrupted( false );
        EXPECT_EQ( reference, never_interrupted );
        EXPECT_NE( without_the_row, reference ) << "the comparison does not depend on the row put back";
    }

    // DecodeGraph.md: a draft and its check replay as a decode step does, each with one recording for each number of
    // tokens. Two networks run the same rounds, one calling every pass and one replaying; every draft and every check
    // is equal between them bit for bit. Each round continues from another row of the last check, which the draft takes
    // before its replay, so a row frozen into the recording shows; a shorter round among the full ones is recorded on
    // its own and leaves theirs in place. The rounds cross the sliding ring's wrap (capacity 128 + 64 - 1 = 191), where
    // a check's writes come nearest the keys the next draft reads.
    TEST_F( GemmaDraftModelCudaTests, ReplayedRoundsEqualCalledRounds )
    {
        const dim_t prompt_length = 180;
        const auto prompt = tokensFrom( 0, static_cast<std::size_t>( prompt_length ) );
        const std::vector<dim_t> round_rows{ 5, 5, 5, 5, 3, 5, 5, 5 };

        auto called = buildTinyGemma<CountedTinyGemma>( true );
        auto replayed = buildTinyGemma<CountedTinyGemma>( true );
        replayed->setDecodeReplay( true );

        ( void )Measurement::hostLogits( *called, called->prefill( Measurement::deviceTokens( *called, prompt ) ) );
        ( void )Measurement::hostLogits( *replayed, replayed->prefill( Measurement::deviceTokens( *replayed, prompt ) ) );

        // One token tensor per network and round size, slot 0 rewritten each round: a recording holds its input's address.
        const std::vector<std::int32_t> full( kDraftTokens + 1, 0 );
        const std::vector<std::int32_t> shorter( 3, 0 );
        auto called_full = Measurement::deviceTokens( *called, full );
        auto called_shorter = Measurement::deviceTokens( *called, shorter );
        auto replayed_full = Measurement::deviceTokens( *replayed, full );
        auto replayed_shorter = Measurement::deviceTokens( *replayed, shorter );

        const auto setFirst = []( auto& network, auto& tokens, std::int32_t id )
        {
            Tensor<TensorDataType::INT32, CpuMemoryResource> host( Device::Cpu(), shape_t{ 1, 1 } );
            host.data()[ 0 ] = id;
            auto first = tokens.view( shape_t{ 1, 1 }, 0 );
            copy( host, first );
            network.synchronize();
        };

        const auto sameOnHost = []( const auto& a, const auto& b )
        {
            const auto host_a = toHost<TensorDataType::INT32>( a );
            const auto host_b = toHost<TensorDataType::INT32>( b );

            return std::memcmp( host_a.data(), host_b.data(), sizeof( std::int32_t ) * host_a.size() ) == 0;
        };

        dim_t position = prompt_length;
        dim_t hidden_row = 0;
        int differing_drafts = 0;
        int differing_checks = 0;

        for ( std::size_t round = 0; round < round_rows.size(); ++round )
        {
            const dim_t rows = round_rows[ round ];
            auto& called_tokens = rows == kDraftTokens + 1 ? called_full : called_shorter;
            auto& replayed_tokens = rows == kDraftTokens + 1 ? replayed_full : replayed_shorter;
            const std::int32_t first = tokensFrom( 1000 + round, 1 )[ 0 ];

            setFirst( *called, called_tokens, first );
            setFirst( *replayed, replayed_tokens, first );

            called->draftTokens( called_tokens, position, hidden_row );
            replayed->draftTokens( replayed_tokens, position, hidden_row );
            called->synchronize();
            replayed->synchronize();

            differing_drafts += !sameOnHost( called_tokens, replayed_tokens );

            const auto a = Measurement::hostLogits( *called, called->decodeTokens( called_tokens, position ) );
            const auto b = Measurement::hostLogits( *replayed, replayed->decodeTokens( replayed_tokens, position ) );

            differing_checks += std::memcmp( a.data(), b.data(), a.size() * sizeof( float ) ) != 0;

            // Keep the token at the round's position and some of its drafts, as a round's acceptance would.
            const dim_t kept = static_cast<dim_t>( round ) % rows;
            position += kept + 1;
            hidden_row = kept;

            ASSERT_TRUE( called->rewindKvCache( position ) );
            ASSERT_TRUE( replayed->rewindKvCache( position ) );
        }

        EXPECT_TRUE( replayed->isDecodeReplayed() ) << "a self-check turned replay off";
        EXPECT_EQ( differing_drafts, 0 ) << "a replayed draft differs from the same draft called";
        EXPECT_EQ( differing_checks, 0 ) << "a replayed multi-token decode differs from the same one called";

        // Priming, recording and the self-check for each round size; every other full round replayed.
        EXPECT_EQ( replayed->calledDrafts(), 4 );
        EXPECT_EQ( replayed->calledDecodeTokens(), 4 );
        EXPECT_EQ( called->calledDrafts(), static_cast<int>( round_rows.size() ) );
    }

    TEST_F( GemmaDraftModelCudaTests, ADraftNeedsADraftModel )
    {
        auto network = buildTinyGemma( false );
        ( void )Measurement::hostLogits( *network, network->prefill( Measurement::deviceTokens( *network, tokensFrom( 0, 16 ) ) ) );

        auto tokens = Measurement::deviceTokens( *network, tokensFrom( 16, 3 ) );

        EXPECT_THROW( network->draftTokens( tokens, 16, 0 ), std::logic_error );
    }

    TEST_F( GemmaDraftModelCudaTests, FamiliesWithoutADraftModelRefuseTheRequest )
    {
        const auto request = Deployment::Request().withContextLength( 1024 ).withSpeculativeDecode( "drafter.bin", 3 );

        using Llama = LlamaModel<DeviceType::Cuda, TensorDataType::BF16>;
        using Qwen = QwenModel<DeviceType::Cuda, TensorDataType::BF16>;

        // Refused before the package is read.
        EXPECT_THROW( ( void )Llama::planDeployment( "absent.safetensors", request ), std::invalid_argument );
        EXPECT_THROW( ( void )Qwen::planDeployment( "absent.safetensors", request ), std::invalid_argument );
        EXPECT_THROW( ( void )Deployment::Request().withSpeculativeDecode( "drafter.bin", 8 ), std::invalid_argument );
    }

    /// Greedy generation with the draft model, replayed and called, then read back through the plain model.
    void expectGreedyDraftedReplyIsThePlainModelsChoice( const fs::path& weights, const fs::path& drafter,
        const fs::path& tokenizer_path, KvCacheCompression kv_cache, dim_t draft_tokens )
    {
        auto tokenizer = Mila::Data::BpeTokenizer::loadGemma( tokenizer_path );

        const std::vector<Mila::Dnn::Conversation::Turn> history{ { Mila::Dnn::Conversation::Role::User,
            "Explain how a sliding-window KV cache works in a transformer, why it saves memory at long context, and "
            "what it costs. Use a short example." } };
        const auto encoded = tokenizer->encode( Mila::Dnn::Gemma::formatPrompt( history ) );
        const std::vector<std::int32_t> prompt( encoded.begin(), encoded.end() );

        GenerateParams params;
        params.max_new_tokens = 256;
        params.sampling.temperature = 0.0f;

        const auto generate = [&]( const Deployment::Request& request, bool replay )
        {
            auto model = GemmaBf16::load( weights, request );
            model->setDecodeReplay( replay );
            std::vector<std::int32_t> tokens;

            const GenerateStatus status = model->generate( prompt, [&]( std::int32_t token ) { tokens.push_back( token ); }, params ).status;
            EXPECT_EQ( status, GenerateStatus::MaxNewTokensReached );
            EXPECT_EQ( model->isDecodeReplayed(), replay ) << "a self-check turned replay off";

            return tokens;
        };

        const Deployment::Request plain_request = Deployment::Request()
            .withWeightQuantization( WeightQuantization::Q4_0 )
            .withKvCacheCompression( kv_cache )
            .withContextLength( 4096 );
        const Deployment::Request drafted_request = Deployment::Request( plain_request ).withSpeculativeDecode( drafter, draft_tokens );

        // One model on the card at a time.
        const auto drafted = generate( drafted_request, true );
        const auto drafted_called = generate( drafted_request, false );

        // With the draft and its check replayed the tokens are those of the same passes called (DecodeGraph.md 4.7).
        ASSERT_EQ( drafted.size(), 256u );
        EXPECT_EQ( drafted, drafted_called );

        const auto plain = GemmaBf16::load( weights, plain_request );
        expectDraftedReplyIsThePlainModelsChoice( *plain, prompt, drafted );
    }

    // Gemma4Mtp.md 5.2: greedy generation with the draft model differs from greedy generation without it only at
    // near-ties (Gemma.DraftedReplyCheck.h).
    TEST_F( GemmaDraftModelCudaTests, Gemma4_12B_GreedyDraftedReplyIsThePlainModelsChoice )
    {
        const fs::path weights = gemmaData( "gemma4_12b_it_qat_q4_0.safetensors" );
        const fs::path drafter = gemmaData( "gemma4_12b_it_qat_drafter_int6_head.safetensors" );
        const fs::path tokenizer_path = gemmaData( "gemma_tokenizer.bin" );

        if ( !fs::exists( weights ) || !fs::exists( drafter ) || !fs::exists( tokenizer_path ) )
        {
            GTEST_SKIP() << "Needs " << weights.string() << ", " << drafter.string() << " and the Gemma tokenizer";
        }

        expectGreedyDraftedReplyIsThePlainModelsChoice( weights, drafter, tokenizer_path, KvCacheCompression::None, kDraftTokens );
    }

    // The mixture of experts, whose check of a draft reads the experts of every token at once. Its package, from the model
    // store, on a card with room for it beside its draft model.
    TEST_F( GemmaDraftModelCudaTests, Gemma4_26B_A4B_GreedyDraftedReplyIsThePlainModelsChoice )
    {
        const auto installed = InstalledModel::find( "gemma-4-26b-a4b-it-q4_0" );

        if ( !installed || !installed->isComplete() || !installed->speculativeDecode() )
        {
            GTEST_SKIP() << "Needs gemma-4-26b-a4b-it-q4_0 with its draft model in the model store";
        }

        if ( DeviceReading::take( Device::Cuda( 0 ) ).free_bytes < 15'700'000'000 )
        {
            GTEST_SKIP() << "Needs 15.7 GB free on the card";
        }

        const auto draft = installed->speculativeDecode();

        expectGreedyDraftedReplyIsThePlainModelsChoice( installed->weightsPath(), draft->draft_model, installed->tokenizerPath(),
            KvCacheCompression::FP8, draft->draft_tokens );
    }
}
