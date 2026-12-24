/**
 * @file Qwen4Model.DraftHead.Cuda.cpp
 * @brief Qwen4Model with the checkpoint's draft head on CUDA: its greedy reply against the same model's without the head,
 * through rejections, a second turn, a pause and every way a reply ends, and what the plan counts for it.
 *
 * Specifications/Models/Qwen4-MoE.md 9, decision 7. The head is tiny_draft_head_reference.py's fitted one: sure of its
 * drafts on this prompt's reply, and wrong at every fourth position, so a reply holds rounds kept whole, rounds with a
 * draft rejected and rounds not drafted at all. Each test skips when its input is absent.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <set>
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

        constexpr dim_t kContext = 64;
        constexpr std::size_t kPrompt = 24;
        constexpr int kNewTokens = 40;
        constexpr dim_t kDrafts = 6;
        constexpr dim_t kVocabulary = 256;

        fs::path tinyFile( const char* name )
        {
            return fs::path( TEST_DATA_DIR ) / "Models" / "Qwen4" / "qwen4_tiny_moe" / name;
        }

        struct Fp32
        {
            static constexpr const char* name = "Fp32";
            static constexpr TensorDataType kPrecision = TensorDataType::FP32;
            static constexpr WeightQuantization kWeights = WeightQuantization::None;
            static constexpr KvCacheCompression kKvCache = KvCacheCompression::None;
            using Network = Qwen4Transformer<DeviceType::Cuda, TensorDataType::FP32>;
            static constexpr float kTie = 0.0f;
            static constexpr const char* kWeightsFile = "qwen4_tiny_moe_fp32.bin";
            static constexpr const char* kHeadFile = "qwen4_tiny_moe_drafter_fitted_fp32.bin";
        };

        struct Q4Experts
        {
            static constexpr const char* name = "Q4_0Experts";
            static constexpr TensorDataType kPrecision = TensorDataType::BF16;
            static constexpr WeightQuantization kWeights = WeightQuantization::Q4_0;
            static constexpr KvCacheCompression kKvCache = KvCacheCompression::None;
            using Network = Qwen4Transformer<DeviceType::Cuda, TensorDataType::BF16, Quant::Weight::PerGroupInt4<32>>;

            // Twice the 0.037 this precision's logits are off HuggingFace's on this model (Qwen4TransformerCudaTests).
            static constexpr float kTie = 0.075f;
            static constexpr const char* kWeightsFile = "qwen4_tiny_moe_bf16.bin";
            static constexpr const char* kHeadFile = "qwen4_tiny_moe_drafter_fitted_bf16.bin";
        };

        struct Q4ExpertsFp8KvCache : Q4Experts
        {
            static constexpr const char* name = "Q4_0ExpertsFp8KvCache";
            static constexpr KvCacheCompression kKvCache = KvCacheCompression::FP8;
            using Network = Qwen4Transformer<DeviceType::Cuda, TensorDataType::BF16, Quant::Weight::PerGroupInt4<32>,
                EmbeddingTableResidency::Device, Quant::KvCache::PerTokenKvFp8<>>;
        };

        struct FormatNames
        {
            template<typename TFormat>
            static std::string GetName( int )
            {
                return TFormat::name;
            }
        };

        /// Lets another conversation run on the model at every @p every-th pause point.
        class AnotherConversation : public GenerationPause
        {
        public:
            AnotherConversation( std::function<void()> run, int every ) : run_( std::move( run ) ), every_( every ) {}

            bool asked() const noexcept override
            {
                return ++points_ % every_ == 0;
            }

            void pause() override
            {
                run_();
                ++pauses;
            }

            int pauses{ 0 };

        private:
            std::function<void()> run_;
            int every_;
            mutable int points_{ 0 };
        };
    }

    template<typename TFormat>
    class Qwen4ModelDraftHeadCudaTests : public ::testing::Test
    {
    protected:
        using ModelType = Qwen4Model<DeviceType::Cuda, TFormat::kPrecision>;

        void SetUp() override
        {
            if ( getDeviceCount( DeviceType::Cuda ) == 0 )
            {
                GTEST_SKIP() << "No CUDA device available";
            }

            const fs::path capture_path = tinyFile( "qwen4_tiny_moe_reference.safetensors" );

            for ( const fs::path& path : { capture_path, tinyFile( TFormat::kWeightsFile ), tinyFile( TFormat::kHeadFile ) } )
            {
                if ( !fs::exists( path ) )
                    GTEST_SKIP() << "Not present: " << path.string();
            }

            Serialization::WeightsReader capture( capture_path );
            const auto blob = capture.readTensorBlob<CpuMemoryResource>( "tokens" );
            tokens_.resize( static_cast<std::size_t>( blob.getMetadata().shape[ 0 ] ) );
            std::memcpy( tokens_.data(), blob.data(), tokens_.size() * sizeof( std::int32_t ) );
        }

        static DeploymentRequest request( std::optional<dim_t> drafts )
        {
            DeploymentRequest request = DeploymentRequest()
                .withWeightQuantization( TFormat::kWeights )
                .withKvCacheCompression( TFormat::kKvCache )
                .withContextLength( kContext )
                .withAllowedDevices( Device::Cuda( 0 ) );

            if ( drafts )
                request.withSpeculativeDecode( tinyFile( TFormat::kHeadFile ), *drafts );

            return request;
        }

        static std::unique_ptr<ModelType> loaded( std::optional<dim_t> drafts )
        {
            return ModelType::load( tinyFile( TFormat::kWeightsFile ), request( drafts ) );
        }

        std::vector<std::int32_t> prompt() const
        {
            return { tokens_.begin(), tokens_.begin() + kPrompt };
        }

        /// The greedy reply, and how it ended in status_.
        std::vector<std::int32_t> reply( ModelType& model, std::span<const std::int32_t> prompt_tokens, int new_tokens,
            std::vector<int> stop_tokens = { -1 }, GenerationPause* pause = nullptr )
        {
            GenerateParams params;
            params.max_new_tokens = new_tokens;
            params.sampling.temperature = 0.0f;
            params.stop_tokens = std::move( stop_tokens );
            params.pause = pause;

            std::vector<std::int32_t> tokens;
            status_ = model.generate( prompt_tokens, [&]( std::int32_t token ) { tokens.push_back( token ); }, params ).status;

            return tokens;
        }

        /// Two greedy replies to one prompt are the same, or part at a token whose logit is within kTie of the other's: a pass
        /// over several tokens rounds BF16 differently than a decode of one, so there either may win.
        void expectSameReply( const std::vector<std::int32_t>& actual, const std::vector<std::int32_t>& expected,
            const std::vector<std::int32_t>& prompt_tokens, const std::string& what )
        {
            const auto [ parted, expected_at ] = std::ranges::mismatch( actual, expected );

            if ( parted == actual.end() && expected_at == expected.end() )
                return;

            ASSERT_TRUE( parted != actual.end() && expected_at != expected.end() ) << what << ": " << actual.size() << " tokens against " << expected.size();

            std::vector<std::int32_t> before( prompt_tokens );
            before.insert( before.end(), actual.begin(), parted );

            const std::vector<float> logits = logitsAfter( before );
            const float margin = std::abs( logits[ static_cast<std::size_t>( *parted ) ] - logits[ static_cast<std::size_t>( *expected_at ) ] );

            EXPECT_LT( margin, TFormat::kTie ) << what << ": parts at token " << ( parted - actual.begin() ) << ", " << *parted << " against " << *expected_at;
            ties_.insert( before.size() );
        }

        std::vector<float> logitsAfter( const std::vector<std::int32_t>& tokens )
        {
            using Network = typename TFormat::Network;

            if ( !network_ )
            {
                Serialization::WeightsReader reader( tinyFile( TFormat::kWeightsFile ) );
                network_ = std::make_unique<Network>( "qwen4", Qwen4Config::fromModelSettings( reader.getModelSettings() ), Device::Cuda( 0 ) );
                network_->build( BuildContext( shape_t{ 1, kContext }, RuntimeMode::Inference ).withPrefillSize( kContext ) );
                network_->loadParameters( reader );
            }

            const shape_t shape{ 1, std::ssize( tokens ) };
            Tensor<TensorDataType::INT32, CpuMemoryResource> host( Device::Cpu(), shape );
            std::ranges::copy( tokens, host.data() );

            Tensor<TensorDataType::INT32, CudaDeviceMemoryResource> device( Device::Cuda( 0 ), shape );
            copy( host, device );

            const auto& logits = network_->prefill( device );
            const auto read = toHost<TensorDataType::FP32>( logits, network_->getExecutionContext() );
            network_->synchronize();

            return std::vector<float>( read.data() + read.size() - kVocabulary, read.data() + read.size() );
        }

        std::unique_ptr<typename TFormat::Network> network_;
        std::set<std::size_t> ties_;
        std::vector<std::int32_t> tokens_;
        GenerateStatus status_{ GenerateStatus::Success };
    };

    using Formats = ::testing::Types<Fp32, Q4Experts, Q4ExpertsFp8KvCache>;
    TYPED_TEST_SUITE( Qwen4ModelDraftHeadCudaTests, Formats, FormatNames );

    // What the other tests stand on: over this reply the head proposes drafts the model keeps, drafts it rejects, and at
    // BF16 some positions with none.
    TYPED_TEST( Qwen4ModelDraftHeadCudaTests, Drafts_AreKeptRejectedAndWithheld )
    {
        using Network = typename TypeParam::Network;

        auto sequence = this->prompt();
        const auto reply = this->reply( *this->loaded( std::nullopt ), sequence, kNewTokens );
        sequence.insert( sequence.end(), reply.begin(), reply.end() );

        Serialization::WeightsReader reader( tinyFile( TypeParam::kWeightsFile ) );
        Qwen4Config config = Qwen4Config::fromModelSettings( reader.getModelSettings() );
        Network network( "qwen4", config.withDecodeTokens( kDrafts + 1 ), Device::Cuda( 0 ) );
        network.addDraftHead();
        network.build( BuildContext( shape_t{ 1, kContext }, RuntimeMode::Inference ).withPrefillSize( kContext ) );
        network.loadParameters( reader );

        Serialization::WeightsReader head( tinyFile( TypeParam::kHeadFile ) );
        network.loadDraftHeadParameters( head );

        const auto onDevice = [&]( std::span<const std::int32_t> values )
        {
            Tensor<TensorDataType::INT32, CpuMemoryResource> host( Device::Cpu(), shape_t{ 1, std::ssize( values ) } );
            std::ranges::copy( values, host.data() );

            Tensor<TensorDataType::INT32, CudaDeviceMemoryResource> device( Device::Cuda( 0 ), shape_t{ 1, std::ssize( values ) } );
            copy( host, device );

            return device;
        };

        int kept = 0;
        int rounds_with_a_rejection = 0;
        int rounds_without_a_draft = 0;

        for ( std::size_t position = kPrompt; position + kDrafts < sequence.size(); ++position )
        {
            ( void )network.prefill( onDevice( std::span( sequence ).first( position ) ) );

            std::vector<std::int32_t> slots( kDrafts + 1, 0 );
            slots[ 0 ] = sequence[ position ];
            auto tokens = onDevice( slots );

            const dim_t drafted = network.draftTokensWhileSure( tokens, static_cast<dim_t>( position ), 0.8f );
            const auto read = toHost<TensorDataType::INT32>( tokens, network.getExecutionContext() );
            network.synchronize();

            dim_t right = 0;

            while ( right < drafted && read.data()[ 1 + right ] == sequence[ position + 1 + static_cast<std::size_t>( right ) ] )
                ++right;

            kept += static_cast<int>( right );
            rounds_with_a_rejection += right < drafted;
            rounds_without_a_draft += drafted == 0;
        }

        std::cout << std::format( "[ {} ] {} drafts kept, {} rounds with one rejected, {} with none drafted\n", TypeParam::name, kept,
            rounds_with_a_rejection, rounds_without_a_draft );

        EXPECT_GE( kept, 10 );
        EXPECT_GE( rounds_with_a_rejection, 5 );

        // At FP32 the fitted head is sure at every position; rounded to BF16, not at all of them.
        if ( TypeParam::kPrecision == TensorDataType::BF16 )
            EXPECT_GE( rounds_without_a_draft, 1 );
    }

    // The reply is the model's own whatever the head proposes, for the fewest and the most drafts a round, twice from one
    // model so the second starts from what the first left, and replayed as called.
    TYPED_TEST( Qwen4ModelDraftHeadCudaTests, Generate_IsTheReplyWithoutTheHead )
    {
        const auto prompt = this->prompt();
        const auto plain = this->reply( *this->loaded( std::nullopt ), prompt, kNewTokens );

        ASSERT_EQ( std::ssize( plain ), kNewTokens );

        for ( const dim_t drafts : { 1, 3, 7 } )
        {
            for ( const bool replay : { true, false } )
            {
                const auto model = this->loaded( drafts );
                model->setDecodeReplay( replay );

                const auto drafted = this->reply( *model, prompt, kNewTokens );

                this->expectSameReply( drafted, plain, prompt, std::format( "{} drafts, replay {}", drafts, replay ) );
                EXPECT_EQ( std::ssize( drafted ), kNewTokens );
                EXPECT_EQ( this->status_, GenerateStatus::MaxNewTokensReached );
                EXPECT_EQ( this->reply( *model, prompt, kNewTokens ), drafted ) << drafts << " drafts again, replay " << replay;
                EXPECT_EQ( model->isDecodeReplayed(), replay ) << "a self-check turned replay off";
            }
        }

        std::cout << std::format( "[ {} ] {} tokens decided by rounding\n", TypeParam::name, this->ties_.size() );
    }

    // Every length ends where it was asked to, whether or not a round's drafts reach past it, and a context ends the reply
    // where it does without the head.
    TYPED_TEST( Qwen4ModelDraftHeadCudaTests, Generate_EndsWhereItDoesWithoutTheHead )
    {
        const auto prompt = this->prompt();
        const auto without = this->loaded( std::nullopt );
        const auto with = this->loaded( kDrafts );

        for ( const int length : { 1, 2, 3, 4, 5, 9, 14 } )
        {
            const auto plain = this->reply( *without, prompt, length );
            const GenerateStatus plain_status = this->status_;

            this->expectSameReply( this->reply( *with, prompt, length ), plain, prompt, std::format( "{} tokens", length ) );
            EXPECT_EQ( this->status_, plain_status ) << length << " tokens";
        }

        const auto plain = this->reply( *without, prompt, 1000 );
        ASSERT_EQ( this->status_, GenerateStatus::ContextOverflow );

        const auto drafted = this->reply( *with, prompt, 1000 );

        EXPECT_EQ( drafted.size(), plain.size() );
        this->expectSameReply( drafted, plain, prompt, "to the end of the context" );
        EXPECT_EQ( this->status_, GenerateStatus::ContextOverflow );

        // A stop token at every place of the reply: among a round's drafts, or the token after them.
        for ( std::size_t at = 0; at < 16; ++at )
        {
            const std::vector<int> stop{ plain[ at ] };
            const auto stopped = this->reply( *without, prompt, kNewTokens, stop );
            ASSERT_EQ( this->status_, GenerateStatus::Success );

            EXPECT_EQ( this->reply( *with, prompt, kNewTokens, stop ), stopped ) << "stopped at " << at;
            EXPECT_EQ( this->status_, GenerateStatus::Success );
        }
    }

    // A second turn that extends the first's reply, wherever a round left it, and one that parts from it inside.
    TYPED_TEST( Qwen4ModelDraftHeadCudaTests, Generate_ASecondTurnIsTheOneWithoutTheHead )
    {
        const auto prompt = this->prompt();
        const auto with = this->loaded( kDrafts );

        for ( const int first_length : { 1, 2, 3, 4, 5, 6, 7, 8 } )
        {
            for ( const int kept : { first_length, first_length - 1 } )
            {
                const auto first = this->reply( *with, prompt, first_length );

                std::vector<std::int32_t> second( prompt );
                second.insert( second.end(), first.begin(), first.begin() + kept );
                second.insert( second.end(), this->tokens_.begin(), this->tokens_.begin() + 5 );

                const auto plain = this->reply( *this->loaded( std::nullopt ), second, 16 );

                this->expectSameReply( this->reply( *with, second, 16 ), plain, second, std::format( "{} of {} tokens", kept, first_length ) );
            }
        }
    }

    // Another conversation at the pause points: its passes write the slots, the head's cache and the kept row.
    TYPED_TEST( Qwen4ModelDraftHeadCudaTests, Generate_PausedGoesOnAsNeverPaused )
    {
        const auto prompt = this->prompt();
        const auto plain = this->reply( *this->loaded( kDrafts ), prompt, kNewTokens );
        const std::vector<std::int32_t> other( this->tokens_.rbegin(), this->tokens_.rbegin() + 11 );

        for ( const int every : { 1, 2 } )
        {
            const auto model = this->loaded( kDrafts );

            AnotherConversation pause( [&]
                {
                    ModelState state;
                    model->saveState( state );
                    ( void )this->reply( *model, other, 9 );
                    model->restoreState( state );
                }, every );

            EXPECT_EQ( this->reply( *model, prompt, kNewTokens, { -1 }, &pause ), plain ) << "every " << every;
            EXPECT_GE( pause.pauses, 3 );
        }
    }

    // The head is priced: its layer, cache, experts and the kept rows of a longer round.
    TYPED_TEST( Qwen4ModelDraftHeadCudaTests, PlanDeployment_CountsTheHead )
    {
        using ModelType = typename TestFixture::ModelType;

        const auto bytes = [&]( std::optional<dim_t> drafts )
        {
            const auto plans = ModelType::planDeployment( tinyFile( TypeParam::kWeightsFile ), this->request( drafts ) );

            EXPECT_TRUE( plans.has_value() );
            EXPECT_EQ( plans->best().speculativeDecode().has_value(), drafts.has_value() );

            return plans->best().footprint().totalDeviceBytes();
        };

        const std::size_t without = bytes( std::nullopt );
        const std::size_t one = bytes( 1 );

        // The tiny head's parameters are 2.6 MB at BF16 and 5.1 at FP32; a third of that is more than anything else added.
        EXPECT_GT( one, without + ( std::size_t{ 1 } << 20 ) );
        EXPECT_GT( bytes( 7 ), one );
    }

    /// Q8_0 dense layers, made on load from the BF16 weights or already packed in the file.
    class Qwen4ModelStoredDraftHeadCudaTests : public Qwen4ModelDraftHeadCudaTests<Q4Experts>
    {
    protected:
        /// A file that is gone when the test is.
        struct TemporaryFile
        {
            fs::path path;

            ~TemporaryFile()
            {
                std::error_code ignored;
                fs::remove( path, ignored );
            }
        };

        static std::unique_ptr<ModelType> q8_0From( const fs::path& weights, std::optional<dim_t> drafts )
        {
            return ModelType::load( weights, request( drafts ).withWeightQuantization( WeightQuantization::Q4_0Q8_0 ) );
        }
    };

    // The file holds lm_head as Q8_0, which the head's Q4_0 copy cannot be made from: the head's own file has it.
    TEST_F( Qwen4ModelStoredDraftHeadCudaTests, StoredQ8_0_DraftsAsQuantizedOnLoad )
    {
        const TemporaryFile stored{ fs::temp_directory_path() / "mila_qwen4_tiny_moe_stored_q8_0.safetensors" };
        q8_0From( tinyFile( Q4Experts::kWeightsFile ), std::nullopt )->save( stored.path );

        ASSERT_EQ( Serialization::WeightsReader( stored.path ).getTensorDataType( "lm_head.weight" ), TensorDataType::UINT8 );

        const auto prompt = this->prompt();
        const auto made = reply( *q8_0From( tinyFile( Q4Experts::kWeightsFile ), kDrafts ), prompt, kNewTokens );

        ASSERT_EQ( std::ssize( made ), kNewTokens );
        EXPECT_EQ( reply( *q8_0From( stored.path, kDrafts ), prompt, kNewTokens ), made );
    }

    // A head's file from before it held its copy of lm_head would draft from memory nothing wrote.
    TEST_F( Qwen4ModelStoredDraftHeadCudaTests, PlanDeployment_RefusesAHeadWithoutItsLmHead )
    {
        const DeploymentRequest asked = request( std::nullopt )
            .withSpeculativeDecode( tinyFile( "qwen4_tiny_moe_reference.safetensors" ), kDrafts );

        try
        {
            ( void )ModelType::planDeployment( tinyFile( Q4Experts::kWeightsFile ), asked );
            FAIL() << "a head without lm_head was planned";
        }
        catch ( const std::runtime_error& error )
        {
            EXPECT_NE( std::string( error.what() ).find( "drafter.lm_head.weight" ), std::string::npos ) << error.what();
        }
    }
}
