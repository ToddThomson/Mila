/**
 * @file SavedStateChecks.h
 * @brief The saved-state and paused-reply checks every backend runs (Specifications/Apps/Assistant/AssistantMasterSession.md 8.2
 *        to 8.4): a state restored after another conversation goes on as the run never parked, bit for bit, and a
 *        reply paused at its pause points is the reply never paused. SavedState.Cuda.cpp and SavedState.Metal.cpp
 *        name the types and the device.
 *
 * Include after `import Mila;`, DecodeHarness.h, LogLikelihoodHarness.h and TinyDecodeNetworks.h.
 */

#pragma once

#include <gtest/gtest.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace Mila::Tests::Dnn::Models::SavedStateChecks
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;

    namespace fs = std::filesystem;

    // ====================================================================
    // Small seeded networks
    // ====================================================================

    inline constexpr dim_t kContextLength = 512;

    // The tiny Gemma's ring is 128 + 64 - 1 = 191 rows and rewinds 63 behind its fill: 100 + 150 wraps it past the
    // prompt's end.
    inline constexpr dim_t kPrompt = 100;
    inline constexpr dim_t kBeforeSave = 150;
    inline constexpr dim_t kAfter = 40;

    inline std::int32_t tokenAt( dim_t position, std::int32_t salt = 7 )
    {
        return static_cast<std::int32_t>( ( salt + 37 * position ) % Common::kTinyVocabulary );
    }

    inline std::vector<std::int32_t> tokensTo( dim_t length, std::int32_t salt )
    {
        std::vector<std::int32_t> tokens;

        for ( dim_t position = 0; position < length; ++position )
            tokens.push_back( tokenAt( position, salt ) );

        return tokens;
    }

    /// Teacher-forced from `first`, so one step's difference cannot move the next.
    template<typename TNetwork>
    std::vector<std::vector<float>> decodeSteps( TNetwork& network, Common::DecodeInput<TNetwork>& input, dim_t first, dim_t steps )
    {
        std::vector<std::vector<float>> logits;

        for ( dim_t position = first; position < first + steps; ++position )
            logits.push_back( Measurement::hostLogits( network, network.decode( input.set( tokenAt( position ) ), position ) ) );

        return logits;
    }

    inline std::size_t differingSteps( const std::vector<std::vector<float>>& a, const std::vector<std::vector<float>>& b )
    {
        std::size_t differing = a.size() > b.size() ? a.size() - b.size() : b.size() - a.size();

        for ( std::size_t i = 0; i < a.size() && i < b.size(); ++i )
        {
            if ( a[ i ].size() != b[ i ].size() || std::memcmp( a[ i ].data(), b[ i ].data(), a[ i ].size() * sizeof( float ) ) != 0 )
                ++differing;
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
     * never parked. Then another conversation prefilled over every row, and, when `restore`, the state put back; the
     * same steps decoded again.
     */
    template<typename TNetwork, typename TConfig>
    ParkedRun runParked( const TConfig& config, DeviceId device, bool replay, bool restore )
    {
        auto network = Common::buildTinyNetwork<TNetwork>( config, kContextLength, device );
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
    void expectRestoredContinuesAsNeverParked( const TConfig& config, DeviceId device, bool replay )
    {
        const ParkedRun run = runParked<TNetwork>( config, device, replay, true );

        EXPECT_EQ( differingSteps( run.after, run.never_parked ), 0u ) << "a restored step differs from the run never parked";
        EXPECT_TRUE( run.returns_to_prompt_end ) << "the saved position did not come back with the state";

        if ( replay )
            EXPECT_TRUE( run.replayed ) << "a restore turned decode replay off";
    }

    /// The comparison above passes through the restore: without it, the other conversation's caches give others.
    template<typename TNetwork, typename TConfig>
    void expectWithoutTheRestoreTheStepsDiffer( const TConfig& config, DeviceId device )
    {
        const ParkedRun run = runParked<TNetwork>( config, device, false, false );

        EXPECT_EQ( differingSteps( run.after, run.never_parked ), static_cast<std::size_t>( kAfter ) );
    }

    // The shared prefix, and a conversation after it long enough to wrap the tiny Gemma's ring past it.
    inline constexpr dim_t kShared = 80;

    /**
     * One conversation, its shared prefix saved on the way and its prompt's end after it, then a reply past both; a
     * second conversation returns to the shared prefix, and its steps are those of a network that read nothing else.
     * The return discards the first prompt's end and keeps the prefix; `parked` saves and restores the state first.
     */
    template<typename TNetwork, typename TConfig>
    void expectAnotherConversationResumesAtTheSharedPrefix( const TConfig& config, DeviceId device, bool replay, bool parked )
    {
        const auto shared = tokensTo( kShared, 7 );

        const auto conversation = [&]( std::int32_t salt )
        {
            auto tokens = tokensTo( kPrompt, salt );
            std::ranges::copy( shared, tokens.begin() );

            return tokens;
        };

        const auto second = [&]( TNetwork& network, Common::DecodeInput<TNetwork>& input )
        {
            std::vector<std::vector<float>> logits;
            logits.push_back( Measurement::hostLogits( network,
                network.prefillFrom( Measurement::deviceTokens( network, conversation( 11 ) ), kShared ) ) );

            for ( auto& step : decodeSteps( network, input, kPrompt, kAfter ) )
                logits.push_back( std::move( step ) );

            return logits;
        };

        const auto readShared = [&]( TNetwork& network )
        {
            ( void )Measurement::hostLogits( network, network.prefill( Measurement::deviceTokens( network, shared ) ) );
        };

        auto fresh = Common::buildTinyNetwork<TNetwork>( config, kContextLength, device );
        fresh->setDecodeReplay( replay );
        Common::DecodeInput<TNetwork> fresh_input( *fresh );
        readShared( *fresh );
        const auto expected = second( *fresh, fresh_input );

        auto network = Common::buildTinyNetwork<TNetwork>( config, kContextLength, device );
        network->setDecodeReplay( replay );
        Common::DecodeInput<TNetwork> input( *network );
        readShared( *network );
        EXPECT_EQ( network->savePosition( SavedPosition::SharedPrefix ), kShared );

        ( void )Measurement::hostLogits( *network,
            network->prefillFrom( Measurement::deviceTokens( *network, conversation( 5 ) ), kShared ) );
        EXPECT_EQ( network->savePosition(), kPrompt );
        ( void )decodeSteps( *network, input, kPrompt, kBeforeSave );

        if ( parked )
        {
            ModelState state;
            network->saveState( state );
            network->synchronize();
            EXPECT_EQ( network->savedPosition( SavedPosition::SharedPrefix ), -1 ) << "the copies left with the state";

            ( void )Measurement::hostLogits( *network,
                network->prefill( Measurement::deviceTokens( *network, tokensTo( kPrompt + kBeforeSave, 3 ) ) ) );
            network->restoreState( state );
        }

        ASSERT_EQ( network->savedPosition( SavedPosition::PromptEnd ), kPrompt );
        ASSERT_EQ( network->savedPosition( SavedPosition::SharedPrefix ), kShared );
        ASSERT_TRUE( network->rewindKvCache( kShared ) );

        EXPECT_EQ( differingSteps( second( *network, input ), expected ), 0u ) << "the first conversation shows in the second";
        EXPECT_EQ( network->savedPosition( SavedPosition::PromptEnd ), -1 ) << "written over by the second prompt";
        EXPECT_EQ( network->savedPosition( SavedPosition::SharedPrefix ), kShared );

        if ( replay )
            EXPECT_TRUE( network->isDecodeReplayed() );
    }

    template<typename TNetwork, typename TConfig>
    void expectConversationsShareThePrefix( const TConfig& config, DeviceId device, bool replay )
    {
        expectAnotherConversationResumesAtTheSharedPrefix<TNetwork>( config, device, replay, false );
        expectAnotherConversationResumesAtTheSharedPrefix<TNetwork>( config, device, replay, true );
    }

    // ====================================================================
    // Through LanguageModel, on the published models
    // ====================================================================

    inline constexpr std::uint64_t kSeed = 42;
    inline constexpr int kReply = 24;
    inline constexpr int kPausedReply = 48;

    inline fs::path modelsDirectory()
    {
        return fs::path( TEST_DATA_DIR ) / "models";
    }

    inline std::vector<std::int32_t> promptOf( std::size_t length, std::int32_t first )
    {
        std::vector<std::int32_t> prompt( length );

        for ( std::size_t index = 0; index < length; ++index )
            prompt[ index ] = static_cast<std::int32_t>( first + ( 37 * index ) % 7000 );

        return prompt;
    }

    /// A chat prompt in prose, as Gemma's template frames it: the drafter's own greedy test's question.
    inline std::vector<std::int32_t> gemmaChatPrompt( const fs::path& tokenizer_path )
    {
        auto tokenizer = Mila::Data::BpeTokenizer::loadGemma( tokenizer_path );

        const std::vector<Mila::Dnn::Conversation::Turn> history{ { Mila::Dnn::Conversation::Role::User,
            "Explain how a sliding-window KV cache works in a transformer, why it saves memory at long context, and "
            "what it costs. Use a short example." } };
        const auto encoded = tokenizer->encode( Mila::Dnn::Gemma::formatPrompt( history ) );

        return std::vector<std::int32_t>( encoded.begin(), encoded.end() );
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
     * conversation sampled in between, and the state put back: the second reply is the same, its prefix reused as the
     * first run reused it and its draws taken from the conversation's own sampling stream, seeded once.
     */
    template<typename TLoad>
    void expectModelGoesOnAsNeverParked( const std::string& label, const fs::path& weights, TLoad load )
    {
        if ( !fs::exists( weights ) )
            GTEST_SKIP() << "Not present: " << weights.string();

        auto model = load();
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

    /**
     * Asks at the pause points it names, counting every point the model reads. At each it does what a shared model
     * does: saves the model's state, runs another conversation's reply on the model, and puts the state back -- unless
     * told not to, the control that shows the comparison passes through the restore.
     */
    template<typename TModel>
    class InterleavingPause : public GenerationPause
    {
    public:

        InterleavingPause( TModel& model, std::set<int> ask_at, bool restore = true )
            : model_( model ), ask_at_( std::move( ask_at ) ), restore_( restore )
        {
            other_params_.max_new_tokens = 12;
            other_params_.sampling.temperature = 1.0f;
            other_params_.sampling.top_k = 0;
            other_params_.sampling.top_p = 1.0f;
            other_params_.reuse_kv_prefix = false;

            // A reply that holds a token and tracks what it produced, so this reply's own hold and flags must come
            // back after it.
            other_params_.sampling.presence_penalty = 1.5f;
            other_params_.held_token = 2000;
            other_params_.held_token_draws = 6;
            other_params_.stop_tokens = { 999999 };
        }

        bool asked() const noexcept override
        {
            return ask_at_.contains( points_++ );
        }

        void pause() override
        {
            ++paused_;

            model_.saveState( state_ );
            other_reply_ = replyTo( model_, promptOf( 96, 2500 ), other_params_ );

            if ( restore_ )
                model_.restoreState( state_ );
        }

        [[nodiscard]] int paused() const noexcept
        {
            return paused_;
        }

        [[nodiscard]] std::size_t otherReplyLength() const noexcept
        {
            return other_reply_.size();
        }

    private:

        TModel& model_;
        std::set<int> ask_at_;
        bool restore_;
        GenerateParams other_params_;
        ModelState state_;
        std::vector<std::int32_t> other_reply_;
        mutable int points_{ 0 };
        int paused_{ 0 };
    };

    /// A reply sampled at temperature 1 with a presence penalty and a held token, so a reply's own sampler state shows.
    inline GenerateParams pausedReplyParams()
    {
        GenerateParams params;
        params.max_new_tokens = kPausedReply;
        params.sampling.temperature = 1.0f;
        params.sampling.top_k = 0;
        params.sampling.top_p = 1.0f;
        params.sampling.presence_penalty = 0.5f;
        params.held_token = 3000;
        params.held_token_draws = 4;
        params.stop_tokens = { 999999 };

        return params;
    }

    /**
     * The reply to `prompt`, after `warm` when it is given, run four ways from one seed: with no pause; with a pause
     * that never asks, which prefills in pieces; with pauses asked at `ask_at`, another conversation run at each; and
     * the last without the restore. The first three are the same reply, and leave the sampling stream at the same
     * draw, bit for bit; the fourth differs. The stream is what shows a draft that went wrong after a pause, which
     * changes how many drafts a round keeps and not which tokens it keeps.
     */
    template<typename TModel>
    void expectPausedRunsAsNeverPaused( const std::string& label, TModel& model, const std::vector<std::int32_t>& warm,
        const std::vector<std::int32_t>& prompt, const GenerateParams& params, const std::set<int>& ask_at )
    {
        // Prefilled whole every run, so the prefix the reply reuses holds the same rows each time.
        GenerateParams warm_params = params;
        warm_params.max_new_tokens = 4;
        warm_params.reuse_kv_prefix = false;

        // The reply, and the sampling stream where the reply left it, read by a save the restore at once undoes.
        const auto run = [&]( GenerationPause* pause )
        {
            model.seedSampler( kSeed );

            if ( !warm.empty() )
                ( void )replyTo( model, warm, warm_params );

            GenerateParams with = params;
            with.pause = pause;

            auto reply = replyTo( model, prompt, with );

            ModelState state;
            model.saveState( state );
            const std::optional<std::mt19937> stream = state.sampling_stream;
            model.restoreState( state );

            return std::pair{ std::move( reply ), stream };
        };

        const auto [ never_paused, never_paused_stream ] = run( nullptr );
        ASSERT_EQ( never_paused.size(), static_cast<std::size_t>( *params.max_new_tokens ) ) << label;
        ASSERT_TRUE( never_paused_stream.has_value() ) << label;

        InterleavingPause<TModel> never_asks( model, {} );
        const auto [ in_pieces, in_pieces_stream ] = run( &never_asks );
        EXPECT_EQ( in_pieces, never_paused ) << label << ": a prefill in pieces changed the reply";
        EXPECT_TRUE( in_pieces_stream == never_paused_stream ) << label << ": a prefill in pieces changed the draws";

        InterleavingPause<TModel> interleaving( model, ask_at );
        const auto [ resumed, resumed_stream ] = run( &interleaving );
        EXPECT_EQ( resumed, never_paused ) << label << ": a reply paused and resumed differs from the one never paused";
        EXPECT_TRUE( resumed_stream == never_paused_stream )
            << label << ": a reply paused and resumed drew from the stream as the one never paused did not";
        EXPECT_EQ( interleaving.paused(), static_cast<int>( ask_at.size() ) ) << label << ": a pause asked for was not taken";
        EXPECT_GT( interleaving.otherReplyLength(), 0u ) << label << ": the other conversation did not run";

        InterleavingPause<TModel> not_restored( model, ask_at, false );
        EXPECT_NE( run( &not_restored ).first, never_paused ) << label << ": the comparison does not depend on the restore";
    }

    /**
     * A reply after a first prompt whose prefix it reuses, the prompt two chunks and a half past it, paused twice
     * between its prefill chunks and at `decode_points`, counted from the first pause point after the prefill
     * (expectPausedRunsAsNeverPaused).
     */
    template<typename TModel>
    void expectPausedReplyAsNeverPaused( const std::string& label, TModel& model, std::set<int> decode_points )
    {
        const dim_t chunk = model.getDeploymentPlan().prefillChunkRows();
        const dim_t context = model.getDeploymentPlan().contextLength();

        // A reused prefix of a quarter chunk, then two chunks and a half from there: two prefill pause points, at
        // chunks that start where the reuse ends.
        const std::size_t warm_length = static_cast<std::size_t>( std::max<dim_t>( chunk / 4, 8 ) );
        const std::size_t prompt_length = warm_length + static_cast<std::size_t>( chunk * 5 / 2 );

        if ( static_cast<dim_t>( prompt_length ) + kPausedReply + 1 >= context )
            GTEST_SKIP() << label << ": a chunk of " << chunk << " leaves no room for a prompt of three in a context of " << context;

        const auto warm = promptOf( warm_length, 1000 );
        auto prompt = warm;
        const auto rest = promptOf( prompt_length - warm_length, 5000 );
        prompt.insert( prompt.end(), rest.begin(), rest.end() );

        // Two points between the prompt's three pieces, then the decode points.
        std::set<int> ask_at{ 0, 1 };

        for ( const int point : decode_points )
            ask_at.insert( 2 + point );

        expectPausedRunsAsNeverPaused( label, model, warm, prompt, pausedReplyParams(), ask_at );
    }

    /**
     * A reply to a chat prompt in prose, prefilled whole each run, paused at `points` between its decode steps or draft
     * rounds. Where the model's next token is less sure than on the synthetic prompts, a draft that went wrong after a
     * pause keeps fewer drafts, and the draws show it.
     */
    template<typename TLoad>
    void expectPausedProseReplyAsNeverPaused( const std::string& label, const fs::path& weights, TLoad load,
        const std::vector<std::int32_t>& prompt, std::set<int> points )
    {
        if ( !fs::exists( weights ) )
            GTEST_SKIP() << "Not present: " << weights.string();

        auto model = load();
        ASSERT_NE( model, nullptr );

        GenerateParams params = pausedReplyParams();
        params.reuse_kv_prefix = false;

        expectPausedRunsAsNeverPaused( label, *model, {}, prompt, params, points );
    }

    template<typename TLoad>
    void expectPausedReplyAsNeverPaused( const std::string& label, const fs::path& weights, TLoad load,
        std::set<int> decode_points = { 0, 5, 17 } )
    {
        if ( !fs::exists( weights ) )
            GTEST_SKIP() << "Not present: " << weights.string();

        auto model = load();
        ASSERT_NE( model, nullptr );

        expectPausedReplyAsNeverPaused( label, *model, std::move( decode_points ) );
    }
}
