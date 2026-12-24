/**
 * @file PrefixReuse.Cuda.cpp
 * @brief With KV prefix reuse off, a seeded reply does not depend on what the model ran before it, and a generation
 *        reports how much of its prompt it reused.
 *
 * PromptCaching.md section 5. Reuse rounds a prompt differently from a whole prefill, so the same seeded request
 * reused and prefilled whole can sample different tokens; a caller that turns reuse off gets the reply a fresh
 * model gives. Needs exported weights of each model, so it never runs in CI.
 */

#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "Common/CudaDeviceScope.h"

import Mila;

namespace Mila::Tests::Dnn::Models
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;

    namespace fs = std::filesystem;

    namespace
    {
        constexpr std::uint64_t kSeed = 42;
        constexpr std::size_t kSharedPrefix = 48;
        constexpr std::size_t kExtension = 16;
        constexpr int kReply = 48;

        fs::path modelsDirectory()
        {
            return fs::path( TEST_DATA_DIR ) / "models";
        }

        // Ids no model here reads as text, so the next-token distribution is wide and a rounding difference has
        // tokens to move between.
        std::vector<std::int32_t> promptOf( std::size_t length )
        {
            std::vector<std::int32_t> prompt( length );

            for ( std::size_t index = 0; index < length; ++index )
            {
                prompt[ index ] = static_cast<std::int32_t>( 1000 + ( 37 * index ) % 7000 );
            }

            return prompt;
        }

        template<typename TModel>
        std::vector<std::int32_t> replyTo( TModel& model, const std::vector<std::int32_t>& prompt, const GenerateParams& params,
            dim_t* reused_prompt_tokens = nullptr )
        {
            std::vector<std::int32_t> reply;
            const GenerateResult result = model.generate(
                prompt, [&]( std::int32_t token ) { reply.push_back( token ); }, params );

            if ( reused_prompt_tokens != nullptr )
                *reused_prompt_tokens = result.reused_prompt_tokens;

            return reply;
        }

        // The prompt the model last ran is the start of this one, which is the case every family reuses: Llama and
        // Gemma match their token history, and Qwen returns to the position saved at the end of the last prompt.
        template<typename TModel, typename TConfig>
        void expectSeededReplyIndependentOfThePromptBefore( const std::string& label, const fs::path& weights, const TConfig& config )
        {
            if ( !fs::exists( weights ) )
            {
                GTEST_SKIP() << "Not present: " << weights.string();
            }

            int ordinal = 0;
            ASSERT_EQ( cudaGetDevice( &ordinal ), cudaSuccess );
            const DeviceId device{ DeviceType::Cuda, ordinal };
            const Common::ScopedCurrentCudaDevice current( ordinal );

            ASSERT_TRUE( current.selected() );

            cudaFree( nullptr );

            std::size_t free_bytes = 0;
            std::size_t total_bytes = 0;
            ASSERT_EQ( cudaMemGetInfo( &free_bytes, &total_bytes ), cudaSuccess );

            const DeploymentFootprint footprint = TModel::getDeploymentFootprint( weights, config, device );

            if ( footprint.memory.totalDeviceBytes() >= free_bytes )
            {
                GTEST_SKIP() << std::format( "{}: needs {} bytes and CUDA device {} has {} free",
                    label, footprint.memory.totalDeviceBytes(), ordinal, free_bytes );
            }

            auto model = TModel::load( weights, config, device );
            ASSERT_NE( model, nullptr );

            const std::vector<std::int32_t> earlier = promptOf( kSharedPrefix );
            const std::vector<std::int32_t> extended = promptOf( kSharedPrefix + kExtension );

            GenerateParams seeded;
            seeded.max_new_tokens = kReply;
            seeded.sampling.temperature = 1.0f;
            seeded.sampling.top_k = 0;
            seeded.sampling.top_p = 1.0f;
            seeded.reuse_kv_prefix = false;

            GenerateParams earlier_params;
            earlier_params.max_new_tokens = 8;
            earlier_params.sampling.temperature = 0.0f;
            earlier_params.sampling.top_k = 1;

            model->seedSampler( kSeed );
            const std::vector<std::int32_t> fresh = replyTo( *model, extended, seeded );

            [[maybe_unused]] const auto earlier_reply = replyTo( *model, earlier, earlier_params );

            dim_t reused = -1;
            model->seedSampler( kSeed );
            const std::vector<std::int32_t> after = replyTo( *model, extended, seeded, &reused );

            ASSERT_EQ( fresh.size(), static_cast<std::size_t>( kReply ) ) << label;
            EXPECT_EQ( after, fresh ) << label << ": the seeded reply changed with the prompt run before it";
            EXPECT_EQ( reused, 0 ) << label << ": a prompt read whole reports tokens reused";

            // The same two prompts with reuse on: what the second reports is the first, whole.
            GenerateParams reusing = seeded;
            reusing.reuse_kv_prefix = true;

            [[maybe_unused]] const auto earlier_again = replyTo( *model, earlier, earlier_params );
            [[maybe_unused]] const auto resumed = replyTo( *model, extended, reusing, &reused );

            EXPECT_EQ( reused, static_cast<dim_t>( kSharedPrefix ) ) << label;
        }

        // Longer than any ring's spare rows at this context: a chunk of up to 2,048 leaves at most 2,047.
        constexpr int kLongReply = 2100;

        // A stop no reply here produces, so the long reply runs its whole length.
        constexpr std::int32_t kNeverSampled = 999999;
    }

    // A Gemma reply long enough to wrap the sliding layers' rings past the end of its prompt: the next prompt reuses
    // that prompt, from the rings saved at its end (AssistantMasterSession.md 8.2, BACKLOG "A Gemma reply longer than
    // about 1,024 tokens"), and its reply is the one the same reuse gives after a short reply, which wraps nothing.
    // That the reuse happens is GemmaTransformerCudaTests.SavedPosition_ReturnsAfterTheRingsWrap's to show: here a
    // whole prefill can sample the same reply, these ids giving a repeating one.
    TEST( PrefixReuseCudaTests, Gemma4_12B_Fp4_ResumesAfterALongReply )
    {
        const fs::path weights = modelsDirectory() / "gemma" / "gemma4_12b_it_fp4.safetensors";

        if ( !fs::exists( weights ) )
        {
            GTEST_SKIP() << "Not present: " << weights.string();
        }

        using Model = GemmaModel<DeviceType::Cuda, TensorDataType::BF16>;

        GemmaModelConfig config;
        config.withContextLength( 4096 ).withWeightQuantization( WeightQuantization::FP4 );

        int ordinal = 0;
        ASSERT_EQ( cudaGetDevice( &ordinal ), cudaSuccess );
        const DeviceId device{ DeviceType::Cuda, ordinal };
        const Common::ScopedCurrentCudaDevice current( ordinal );

        ASSERT_TRUE( current.selected() );

        auto model = Model::load( weights, config, device );
        ASSERT_NE( model, nullptr );

        const std::vector<std::int32_t> earlier = promptOf( kSharedPrefix );
        const std::vector<std::int32_t> extended = promptOf( kSharedPrefix + kExtension );

        GenerateParams long_reply;
        long_reply.max_new_tokens = kLongReply;
        long_reply.sampling.temperature = 0.0f;
        long_reply.sampling.top_k = 1;
        long_reply.stop_tokens = { kNeverSampled };

        GenerateParams short_reply = long_reply;
        short_reply.max_new_tokens = 8;

        GenerateParams seeded;
        seeded.max_new_tokens = kReply;
        seeded.sampling.temperature = 1.0f;
        seeded.sampling.top_k = 0;
        seeded.sampling.top_p = 1.0f;

        // A prompt sharing no first token with the others, so the prompt after it is prefilled whole and both runs
        // of `earlier` leave the same rows.
        const std::vector<std::int32_t> unrelated( kSharedPrefix, 3000 );

        [[maybe_unused]] const auto first = replyTo( *model, unrelated, short_reply );

        ASSERT_EQ( replyTo( *model, earlier, long_reply ).size(), static_cast<std::size_t>( kLongReply ) );

        model->seedSampler( kSeed );
        const std::vector<std::int32_t> after_long = replyTo( *model, extended, seeded );

        [[maybe_unused]] const auto second = replyTo( *model, unrelated, short_reply );
        [[maybe_unused]] const auto short_one = replyTo( *model, earlier, short_reply );

        model->seedSampler( kSeed );
        const std::vector<std::int32_t> after_short = replyTo( *model, extended, seeded );

        ASSERT_EQ( after_short.size(), static_cast<std::size_t>( kReply ) );
        EXPECT_EQ( after_long, after_short ) << "the reply after a long one differs from the reply after a short one";
    }

    // An agent's conversations begin with the same system prompt and tools. The second one, after a reply that wraps
    // the rings, resumes at the end of them: a fraction of the first's time to its first token, and the reply a model
    // gives that read only the shared part before it.
    template<typename TModel, typename TConfig>
    void expectTheSecondConversationResumesAtTheSharedPrefix( const std::string& label, const fs::path& weights, const TConfig& config )
    {
        if ( !fs::exists( weights ) )
        {
            GTEST_SKIP() << "Not present: " << weights.string();
        }

        int ordinal = 0;
        ASSERT_EQ( cudaGetDevice( &ordinal ), cudaSuccess );
        const DeviceId device{ DeviceType::Cuda, ordinal };
        const Common::ScopedCurrentCudaDevice current( ordinal );

        ASSERT_TRUE( current.selected() );

        std::unique_ptr<TModel> model;

        try
        {
            model = TModel::load( weights, config, device );
        }
        catch ( const Mila::Deployment::DeploymentRefusedError& refused )
        {
            GTEST_SKIP() << label << ": " << refused.what();
        }

        constexpr std::size_t kSystemPrompt = 3000;

        const auto conversation = [&]( std::int32_t salt )
        {
            std::vector<std::int32_t> prompt = promptOf( kSystemPrompt );

            for ( std::int32_t index = 0; index < 40; ++index )
                prompt.push_back( 9000 + salt + 13 * index );

            return prompt;
        };

        GenerateParams params;
        params.max_new_tokens = 24;
        params.sampling.temperature = 0.0f;
        params.sampling.top_k = 1;
        params.stop_tokens = { kNeverSampled };
        params.shared_prefix = static_cast<dim_t>( kSystemPrompt );

        GenerateParams long_reply = params;
        long_reply.max_new_tokens = kLongReply / 2;

        const auto timed = [&]( const std::vector<std::int32_t>& prompt, const GenerateParams& with )
        {
            std::pair<std::vector<std::int32_t>, double> reply;
            const auto start = std::chrono::steady_clock::now();

            [[maybe_unused]] const auto status = model->generate( prompt, [&]( std::int32_t token )
                {
                    if ( reply.first.empty() )
                        reply.second = std::chrono::duration<double>( std::chrono::steady_clock::now() - start ).count();

                    reply.first.push_back( token );
                }, with );

            return reply;
        };

        // Nothing before it but a prompt that shares no first token: the shared part, then its own words.
        const std::vector<std::int32_t> unrelated( kSharedPrefix, 3000 );

        ( void )timed( unrelated, params );
        const auto alone = timed( conversation( 500 ), params );

        ( void )timed( unrelated, params );
        const auto first = timed( conversation( 0 ), long_reply );
        const auto second = timed( conversation( 500 ), params );

        std::cout << std::format( "[ {} ] first token after {:.3f} s, the second conversation's after {:.3f} s\n",
            label, first.second, second.second ) << std::flush;

        EXPECT_EQ( second.first, alone.first ) << label << ": the first conversation shows in the second's reply";
        EXPECT_LT( second.second, first.second / 2 ) << label << ": the second conversation read the shared part again";
    }

    TEST( PrefixReuseCudaTests, Gemma4_12B_Fp4_AnotherConversationResumesAtTheSharedPrefix )
    {
        GemmaModelConfig config;
        config.withContextLength( 8192 ).withWeightQuantization( WeightQuantization::FP4 );

        expectTheSecondConversationResumesAtTheSharedPrefix<GemmaModel<DeviceType::Cuda, TensorDataType::BF16>>(
            "gemma 4 12b fp4", modelsDirectory() / "gemma" / "gemma4_12b_it_fp4.safetensors", config );
    }

    TEST( PrefixReuseCudaTests, Qwen38_27B_Fp4_AnotherConversationResumesAtTheSharedPrefix )
    {
        QwenModelConfig config( 8192 );
        config.withWeightQuantization( WeightQuantization::FP4 );

        expectTheSecondConversationResumesAtTheSharedPrefix<QwenModel<DeviceType::Cuda, TensorDataType::BF16>>(
            "qwen 3.8 27b fp4", modelsDirectory() / "qwen" / "qwen38_27b_fp4.safetensors", config );
    }

    TEST( PrefixReuseCudaTests, Llama32_3B_Bf16 )
    {
        expectSeededReplyIndependentOfThePromptBefore<LlamaModel<DeviceType::Cuda, TensorDataType::BF16>>(
            "llama 3.2 3b bf16", modelsDirectory() / "llama" / "llama32_3b_instruct_bf16.bin", LlamaModelConfig( 4096 ) );
    }

    TEST( PrefixReuseCudaTests, Gemma4_12B_Fp4 )
    {
        GemmaModelConfig config;
        config.withContextLength( 4096 ).withWeightQuantization( WeightQuantization::FP4 );

        expectSeededReplyIndependentOfThePromptBefore<GemmaModel<DeviceType::Cuda, TensorDataType::BF16>>(
            "gemma 4 12b fp4", modelsDirectory() / "gemma" / "gemma4_12b_it_fp4.safetensors", config );
    }

    // About 15 GiB of weights, so it runs only where a device that large is visible.
    TEST( PrefixReuseCudaTests, Qwen38_27B_Fp4 )
    {
        QwenModelConfig config( 4096 );
        config.withWeightQuantization( WeightQuantization::FP4 );

        expectSeededReplyIndependentOfThePromptBefore<QwenModel<DeviceType::Cuda, TensorDataType::BF16>>(
            "qwen 3.8 27b fp4", modelsDirectory() / "qwen" / "qwen38_27b_fp4.safetensors", config );
    }
}
