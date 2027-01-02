/**
 * @file Qwen4Model.Whole.Cuda.cpp
 * @brief Qwen 4 35B-A3B whole, as it is published, its experts split between one card and pinned host memory: its top token
 *        against HuggingFace's FP32, a reply replayed and called, and the return to a saved prompt and conversation.
 *
 * One model is loaded for each KV cache and shared by that cache's tests (Specifications/Tests/Testing.LoadedModels.md). It
 * needs the package in Data/Hub and HuggingFace's references, and skips without them.
 */

#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

import Mila;

namespace Mila::Tests::Dnn::Models::Qwen4Whole
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Dnn::Serialization;
    using namespace Mila::Deployment;

    namespace
    {
        namespace fs = std::filesystem;

        using ModelType = Qwen4Model<DeviceType::Cuda, TensorDataType::BF16>;
        using Clock = std::chrono::steady_clock;

        /// The longest any test here needs, and short enough that no card of 16 GB holds every expert.
        constexpr dim_t kContext = 3072;

        /// Past the vocabulary, so a reply stopped only by it runs its whole length.
        constexpr std::int32_t kNeverSampled = 999999;

        fs::path weightsPath()
        {
            return fs::path( TEST_DATA_DIR ) / "Hub" / "qwen4-35b-a3b-q4_0-q8_0" / "qwen4_35b_a3b_q4_0-q8_0.safetensors";
        }

        fs::path referencePath( const char* file )
        {
            return fs::path( TEST_DATA_DIR ) / "Models" / "Qwen4" / "qwen4_35b_a3b" / file;
        }

        template<typename TValue>
        std::vector<TValue> readValues( const fs::path& path, const std::string& name )
        {
            WeightsReader reader( path );
            const auto blob = reader.readTensorBlob<CpuMemoryResource>( name );
            std::vector<TValue> values( blob.sizeBytes() / sizeof( TValue ) );
            std::memcpy( values.data(), blob.data(), blob.sizeBytes() );

            return values;
        }

        double relativeError( const std::vector<float>& got, const std::vector<float>& want )
        {
            double difference = 0.0;
            double norm = 0.0;

            for ( std::size_t i = 0; i < want.size(); ++i )
            {
                const double d = static_cast<double>( got[ i ] ) - static_cast<double>( want[ i ] );
                difference += d * d;
                norm += static_cast<double>( want[ i ] ) * static_cast<double>( want[ i ] );
            }

            return std::sqrt( difference / norm );
        }

        std::int64_t argmax( const std::vector<float>& values )
        {
            return std::ranges::max_element( values ) - values.begin();
        }

        struct UncompressedCache
        {
            static constexpr KvCacheCompression kCompression = KvCacheCompression::None;
        };

        struct Fp8Cache
        {
            static constexpr KvCacheCompression kCompression = KvCacheCompression::FP8;
        };

        struct CacheNames
        {
            template<typename TCache>
            static std::string GetName( int )
            {
                return TCache::kCompression == KvCacheCompression::FP8 ? "Fp8KvCache" : "UncompressedKvCache";
            }
        };

        struct Reply
        {
            std::vector<std::int32_t> tokens;
            dim_t reused{ 0 };
            double first_token_seconds{ 0.0 };
            double decode_seconds{ 0.0 };
        };
    }

    template<typename TCache>
    class Qwen4WholeModelCudaTests : public ::testing::Test
    {
    protected:

        static void SetUpTestSuite()
        {
            missing_.clear();
            failure_.clear();

            if ( getDeviceCount( DeviceType::Cuda ) == 0 )
            {
                missing_ = "No CUDA device available";

                return;
            }

            for ( const auto& path : { weightsPath(), referencePath( "qwen4_35b_a3b_fp8_ref.bin" ), referencePath( "qwen4_35b_a3b_fp8_ref_fp32.bin" ) } )
            {
                if ( !fs::exists( path ) )
                {
                    missing_ = "Not present: " + path.string();

                    return;
                }
            }

            try
            {
                prompt_ = readValues<std::int32_t>( referencePath( "qwen4_35b_a3b_fp8_ref.bin" ), "prompt_ids" );

                Qwen4ModelConfig config( kContext );
                config.withWeightQuantization( WeightQuantization::Q4_0Q8_0 );
                config.withKvCacheCompression( TCache::kCompression );

                const auto plans = ModelType::planDeployment( weightsPath(),
                    Request::fromModelConfig( config ).withAllowedDevices( Device::Cuda( 0 ) ) );

                if ( !plans.has_value() )
                {
                    failure_ = "the plan was refused";

                    return;
                }

                const auto start = Clock::now();
                model_ = ModelType::load( weightsPath(), plans->best() );

                std::cout << std::format( "[ Qwen 4 whole ] {} cache, {} of 256 experts a layer on the device, loaded in {:.1f} s\n",
                    TCache::kCompression == KvCacheCompression::FP8 ? "FP8" : "uncompressed",
                    plans->best().expertsOnDevice().value_or( 256 ), std::chrono::duration<double>( Clock::now() - start ).count() )
                    << std::flush;
            }
            catch ( const std::exception& error )
            {
                failure_ = error.what();
            }
        }

        static void TearDownTestSuite()
        {
            model_.reset();
        }

        void SetUp() override
        {
            if ( !missing_.empty() )
            {
                GTEST_SKIP() << missing_;
            }

            // Not a skip: a model that stops loading is a fault.
            ASSERT_TRUE( failure_.empty() ) << "the model did not load: " << failure_;

            model_->stopObserving();

            // Off and on again, so this test's replies are recorded and checked anew.
            model_->setDecodeReplay( false );
            model_->setDecodeReplay( true );
            ASSERT_TRUE( model_->isDecodeReplayed() );

            forgetThePrompt();
            model_->seedSampler( 7 );
        }

        /// Leaves the model holding a prompt that none of these tests' prompts begins with, so none is taken up from
        /// where another test left it.
        static void forgetThePrompt()
        {
            GenerateParams params = greedy( 1 );
            params.reuse_kv_prefix = false;

            ( void )generate( { prompt_.front() + 1, prompt_.front() + 1 }, params );
        }

        /// A reply of exactly @p tokens, since one that ends at its first token compares nothing.
        static GenerateParams greedy( int tokens )
        {
            GenerateParams params;
            params.max_new_tokens = tokens;
            params.stop_tokens = { kNeverSampled };
            params.sampling.temperature = 0.0f;

            return params;
        }

        static Reply generate( const std::vector<std::int32_t>& prompt, const GenerateParams& params )
        {
            Reply reply;
            const auto start = Clock::now();
            auto first = start;

            reply.reused = model_->generate( prompt, [&]( std::int32_t token )
                {
                    if ( reply.tokens.empty() )
                        first = Clock::now();

                    reply.tokens.push_back( token );
                }, params ).reused_prompt_tokens;

            reply.first_token_seconds = std::chrono::duration<double>( first - start ).count();
            reply.decode_seconds = std::chrono::duration<double>( Clock::now() - first ).count();

            return reply;
        }

        static void print( std::string_view name, const Reply& reply )
        {
            std::string ids;

            for ( const auto token : reply.tokens )
                ids += std::format( " {}", token );

            std::cout << std::format( "[ Qwen 4 whole ] {}: {} tokens reused, first after {:.2f} s, {} tokens, decode {:.2f} tokens/s:{}\n",
                name, reply.reused, reply.first_token_seconds, reply.tokens.size(),
                reply.tokens.size() > 1 ? static_cast<double>( reply.tokens.size() - 1 ) / reply.decode_seconds : 0.0, ids ) << std::flush;
        }

        /// HuggingFace's reference prompt.
        static inline std::vector<std::int32_t> prompt_;
        static inline std::unique_ptr<ModelType> model_;

        /// Why there is nothing to run, and why what there is did not load.
        static inline std::string missing_;
        static inline std::string failure_;
    };

    using Caches = ::testing::Types<UncompressedCache, Fp8Cache>;
    TYPED_TEST_SUITE( Qwen4WholeModelCudaTests, Caches, CacheNames );

    // The logits' error against FP32 is printed and not bounded, since the quantized weights' rounding is not HuggingFace's.
    TYPED_TEST( Qwen4WholeModelCudaTests, TopTokenIsFp32s )
    {
        using Fp32Logits = Tensor<TensorDataType::FP32, CudaDeviceMemoryResource>;
        using Bf16Logits = Tensor<TensorDataType::BF16, CudaDeviceMemoryResource>;

        const auto exact = readValues<float>( referencePath( "qwen4_35b_a3b_fp8_ref_fp32.bin" ), "logits_last" );
        const auto hugging_face = readValues<float>( referencePath( "qwen4_35b_a3b_fp8_ref.bin" ), "logits_last" );
        auto& model = *TestFixture::model_;
        const auto on_device = model.getDeploymentPlan().expertsOnDevice();

        ASSERT_TRUE( on_device.has_value() );
        EXPECT_GT( *on_device, 0 ) << "the card holds none of the experts";
        EXPECT_LT( *on_device, 256 ) << "the bank is not split";

        std::vector<float> last_row;

        const std::size_t observed = model.observe( "*.lm_head", ComputePassMask::inference(),
            [&]( std::string_view, ComputePass, std::string_view stage, const ITensor& value )
            {
                if ( stage != "output" || !last_row.empty() )
                    return;

                cudaDeviceSynchronize();

                std::vector<float> values;

                if ( const auto* fp32 = dynamic_cast<const Fp32Logits*>( &value ) )
                {
                    auto host = toHost<TensorDataType::FP32>( *fp32 );
                    values.assign( host.data(), host.data() + host.size() );
                }
                else if ( const auto* bf16 = dynamic_cast<const Bf16Logits*>( &value ) )
                {
                    auto host = toHost<TensorDataType::FP32>( *bf16 );
                    values.assign( host.data(), host.data() + host.size() );
                }

                if ( values.size() >= exact.size() )
                    last_row.assign( values.end() - std::ssize( exact ), values.end() );
            } );

        const Reply reply = TestFixture::generate( TestFixture::prompt_, TestFixture::greedy( 1 ) );
        model.stopObserving();

        ASSERT_EQ( observed, 1u ) << "the head was not selected";
        ASSERT_EQ( reply.tokens.size(), 1u );
        ASSERT_EQ( last_row.size(), exact.size() ) << "no logits row was observed";

        std::cout << std::format( "[ Qwen 4 whole ] logits against FP32: {:.3e}, HuggingFace's BF16 {:.3e}; top token {} (FP32 {})\n",
            relativeError( last_row, exact ), relativeError( hugging_face, exact ), reply.tokens[ 0 ], argmax( exact ) ) << std::flush;

        EXPECT_EQ( reply.tokens[ 0 ], argmax( exact ) );
        EXPECT_EQ( argmax( last_row ), argmax( exact ) );
    }

    // Replay must survive its self-check on the 35B (DecodeGraph.md) and change no token.
    TYPED_TEST( Qwen4WholeModelCudaTests, KeepsGenerating )
    {
        auto& model = *TestFixture::model_;
        const GenerateParams params = TestFixture::greedy( 64 );

        const Reply replayed = TestFixture::generate( TestFixture::prompt_, params );
        const bool replay_survived = model.isDecodeReplayed();

        model.setDecodeReplay( false );
        const Reply called = TestFixture::generate( TestFixture::prompt_, params );

        TestFixture::print( "replayed", replayed );
        TestFixture::print( "called", called );

        EXPECT_TRUE( replay_survived ) << "the replay self-check turned replay off";
        EXPECT_EQ( replayed.tokens.size(), 64u );
        EXPECT_EQ( replayed.tokens, called.tokens ) << "replay changed the reply";
    }

    // A prompt prefix past the indexer's budget, so every full-attention layer selects, and ending inside one of its
    // blocks. Each path is compared with a reference that prefills the same chunks without the detour, so the replies are
    // equal token for token:
    //   - a reply decoded past the prefix, the conversation saved, another prefilled in its place and the first restored,
    //     then a prompt that extends the prefix but not the reply: the return to the saved position, carried in the state;
    //   - the conversation saved after a reply and restored after another, then a prompt extending every token it held.
    // A path that fell back to prefilling the whole prompt would also be equal, so each is held to the tokens it reused.
    TYPED_TEST( Qwen4WholeModelCudaTests, ReturnsToASavedPromptAndASavedConversation )
    {
        constexpr std::size_t kPrefix = 2134;
        constexpr std::size_t kOther = 300;
        constexpr int kReplyTokens = 24;

        auto& model = *TestFixture::model_;
        const auto& base = TestFixture::prompt_;
        const auto generate = &TestFixture::generate;

        const auto repeated = [&]( std::size_t length, std::size_t shift )
        {
            std::vector<std::int32_t> tokens;

            for ( std::size_t i = 0; i < length; ++i )
                tokens.push_back( base[ ( i + shift ) % base.size() ] );

            return tokens;
        };

        const auto extended = [&]( std::vector<std::int32_t> head )
        {
            head.insert( head.end(), base.rbegin(), base.rend() );

            return head;
        };

        const auto prefix = repeated( kPrefix, 0 );
        const auto prompt = extended( prefix );
        const auto other = repeated( kOther, 7 );

        const dim_t budget = Qwen4Config::fromModelSettings( WeightsReader( weightsPath() ).getModelSettings() ).getIndexerBudget();
        ASSERT_GT( static_cast<dim_t>( kPrefix ), budget + 3 ) << "the prefix does not reach the indexer's selection";
        ASSERT_NE( kPrefix % 4, 0u ) << "the prefix ends on a block boundary";

        const GenerateParams params = TestFixture::greedy( kReplyTokens );
        const GenerateParams prefill_only = TestFixture::greedy( 1 );
        GenerateParams another_conversation = TestFixture::greedy( 4 );
        another_conversation.reuse_kv_prefix = false;

        // ---- The return to the saved prompt, through a saved conversation -------
        const Reply prefix_alone = generate( prefix, prefill_only );
        const Reply expected = generate( prompt, params );

        ( void )generate( prefix, params );

        ModelState saved_prompt;
        model.saveState( saved_prompt );
        ( void )generate( other, another_conversation );
        model.restoreState( saved_prompt );

        const Reply returned = generate( prompt, params );

        // ---- The continuation of a restored conversation ------------------------
        ModelState held;
        model.saveState( held );

        const auto continued_prompt = extended( held.cached_tokens );
        const dim_t held_tokens = std::ssize( held.cached_tokens );

        ( void )generate( other, another_conversation );
        model.restoreState( held );

        const Reply continued = generate( continued_prompt, params );

        // The held state rebuilt through the same chunks: the prefix, then the prompt from it.
        ( void )generate( prefix, prefill_only );
        const Reply returned_again = generate( prompt, params );
        const Reply continued_expected = generate( continued_prompt, params );

        TestFixture::print( "prefix alone", prefix_alone );
        TestFixture::print( "returned", returned );
        TestFixture::print( "continued", continued );

        EXPECT_EQ( prefix_alone.reused, 0 ) << "the model still held another test's prompt";
        EXPECT_GT( held_tokens, std::ssize( prompt ) );
        EXPECT_EQ( returned_again.tokens, returned.tokens ) << "a greedy reply to the same prompt changed";

        for ( const auto* reply : { &expected, &returned, &continued } )
            EXPECT_EQ( reply->tokens.size(), static_cast<std::size_t>( kReplyTokens ) );

        EXPECT_EQ( returned.tokens, expected.tokens ) << "the return to the saved prompt changed the reply";
        EXPECT_EQ( returned.reused, static_cast<dim_t>( kPrefix ) ) << "the saved prompt was not returned to";

        EXPECT_EQ( continued.tokens, continued_expected.tokens ) << "the restored conversation changed the reply";
        EXPECT_EQ( continued.reused, held_tokens ) << "the restored conversation was not gone on from";

        EXPECT_TRUE( model.isDecodeReplayed() ) << "the replay self-check turned replay off";
    }
}
