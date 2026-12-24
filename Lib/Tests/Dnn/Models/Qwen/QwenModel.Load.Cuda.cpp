/**
 * @file QwenModel.Load.Cuda.cpp
 * @brief QwenModel against a real converted artifact: geometry, footprint, generation.
 *
 * WHY A TRUNCATED FIXTURE. The full Qwen 3.8 27B artifact is 50 GiB at BF16 -- it fits
 * neither card in the rig nor host RAM, so reference precision cannot be exercised on the
 * whole stack anywhere on this hardware (that gap is what the Phase 4 layer-streamed parity
 * harness exists to close). The converter's `--max-layers 4` output is the vehicle that does
 * fit: 3 Gated DeltaNet layers plus 1 full-attention layer, which is every block kind and
 * every transform the converter performs, at ~7.6 GiB.
 *
 * It is NOT a model. Four layers of a sixty-four layer stack produce meaningless tokens, so
 * nothing here asserts anything about what is generated -- only that the machinery runs and
 * stays inside its contracts. Coherence is Phase 4's gate and needs the HF reference.
 *
 * Produce the fixture with:
 *   python Qwen/convert_weights.py --model Qwen/Qwen3.8-27B --max-layers 4 \
 *       --output <repo>/Data/Models/Qwen/qwen38_27b_l4_bf16.bin
 *
 * Requires a real checkpoint and is skipped without one, so it does not run in CI.
 */

#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <filesystem>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <format>
// C stdio rather than <fstream>: including any input-stream header in a TU that does
// `import Mila;` leaves std::basic_istream::sentry incomplete, and the failure surfaces
// inside <istream> rather than at the include.
#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <string>
#include <vector>
#include <stop_token>
#include <unordered_set>

import Mila;

// The helpers name GenerateParams. Every std header they need is already
// included above, so their own includes are no-ops in this TU -- which is what keeps this
// clear of import Mila poisoning std headers first seen after it.
#include "Common/GenerationRates.h"
#include "Measurement/LogLikelihoodHarness.h"
#include "Measurement/Pg19Books.h"

namespace Mila::Tests::Dnn::Models
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;

    namespace fs = std::filesystem;

    namespace
    {
        fs::path qwenFixturePath()
        {
            return fs::path( TEST_DATA_DIR ) / "models" / "qwen" / "qwen38_27b_l4_bf16.bin";
        }

        // Small enough that the fixture plus its workspaces fit a 12 GiB card alongside a
        // desktop; the geometry under test does not depend on the context length.
        constexpr dim_t kContextLength = 512;
    }

    class QwenModelLoadCudaTests : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            if ( getDeviceCount( DeviceType::Cuda ) == 0 )
            {
                GTEST_SKIP() << "No CUDA device available";
            }

            fixture_ = qwenFixturePath();

            if ( !fs::exists( fixture_ ) )
            {
                GTEST_SKIP() << "Qwen fixture not present at: " << fixture_.string();
            }
        }

        fs::path fixture_;
    };

    using QwenBf16 = QwenModel<DeviceType::Cuda, TensorDataType::BF16>;

    // The geometry the artifact declares must survive the round trip through the converter's
    // metadata and WeightsMetadata into QwenConfig. Three of these fields are invisible in
    // the HF config.json and were read from the checkpoint, so a silent zero here is exactly
    // the failure this checks for -- a zeroed interleave would build the wrong block kinds.
    TEST_F( QwenModelLoadCudaTests, Metadata_CarriesTheQwenGeometry )
    {
        QwenModelConfig model_config( kContextLength );

        auto model = QwenBf16::load( fixture_, model_config );
        const QwenConfig& config = model->getNetworkConfig();

        EXPECT_EQ( config.getModelDim(), 5120 );
        EXPECT_EQ( config.getVocabSize(), 248320 );
        EXPECT_EQ( config.getNumHeads(), 24 );
        EXPECT_EQ( config.getNumKVHeads(), 4 );
        EXPECT_EQ( config.getHeadDim(), 256 );
        EXPECT_EQ( config.getHiddenDimension(), 17408 );
        EXPECT_TRUE( config.hasAttentionOutputGate() );
        EXPECT_EQ( config.getFullAttentionInterval(), 4 );
        EXPECT_EQ( config.getRotaryDim(), 64 );
        EXPECT_FALSE( config.getTieWordEmbeddings() );

        EXPECT_EQ( config.getLinearNumKeyHeads(), 16 );
        EXPECT_EQ( config.getLinearNumValueHeads(), 48 );
        EXPECT_EQ( config.getLinearHeadDim(), 128 );
        EXPECT_EQ( config.getLinearConvKernelDim(), 4 );

        // The fixture is truncated, so the interleave places exactly one full-attention layer
        // (index 3) and three DeltaNet layers.
        EXPECT_EQ( config.getNumLayers(), 4 );
        EXPECT_EQ( config.getNumFullAttentionLayers(), 1 );
        EXPECT_EQ( config.getNumDeltaNetLayers(), 3 );
    }

    // The prediction runs before the model exists, so it must not need the device to have
    // room -- which is the situation it is asked in.
    TEST_F( QwenModelLoadCudaTests, DeploymentFootprint_IsReportedWithoutLoading )
    {
        QwenModelConfig model_config( kContextLength );

        const DeploymentFootprint footprint =
            QwenBf16::getDeploymentFootprint( fixture_, model_config );

        // The embedding table is host-resident (Qwen3.8.md section 5, item 6), so the
        // fixture's ~7.6 GiB of weights arrives split. Both halves are asserted: the total
        // still catches a prediction that is not seeing the tables, and the split is the
        // property the residency exists for -- 248320 x 5120 BF16 rows off the card.
        constexpr std::size_t kEmbeddingTableBytes = std::size_t{ 248320 } * 5120 * 2;

        EXPECT_EQ( footprint.memory.host_parameter_bytes, kEmbeddingTableBytes );
        EXPECT_GT( footprint.memory.device_parameter_bytes + footprint.memory.host_parameter_bytes,
            std::size_t{ 7 } * 1024 * 1024 * 1024 );
        EXPECT_LT( footprint.memory.device_parameter_bytes,
            std::size_t{ 7 } * 1024 * 1024 * 1024 );

        EXPECT_GT( footprint.prefill.chunk_rows, 0 );
        EXPECT_LE( footprint.prefill.chunk_rows, kContextLength );
    }

    // Prefill then a bounded decode run. Nothing is asserted about WHICH tokens appear --
    // four layers of sixty-four cannot produce meaningful ones -- only that every id the
    // sampler returns is a real vocabulary index. A NaN logit row would surface here, since
    // an argmax over NaN does not land inside the vocabulary by accident.
    TEST_F( QwenModelLoadCudaTests, Generation_RunsAndStaysInsideTheVocabulary )
    {
        QwenModelConfig model_config( kContextLength );

        auto model = QwenBf16::load( fixture_, model_config );

        const std::vector<int32_t> prompt{ 9707, 11, 1879, 0 };
        std::vector<int32_t> produced;

        GenerateParams params;
        params.max_new_tokens = 4;
        params.sampling.temperature = 0.0f;

        const GenerateStatus status = model->generate(
            prompt,
            [&]( int32_t token ) { produced.push_back( token ); },
            params,
            std::stop_token{} ).status;

        EXPECT_TRUE( status == GenerateStatus::MaxNewTokensReached
            || status == GenerateStatus::Success );

        for ( int32_t token : produced )
        {
            EXPECT_GE( token, 0 );
            EXPECT_LT( token, model->vocabSize() );
        }
    }

    // Two generations from one model must not differ, and on this family that is a stronger
    // statement than it is on an attention stack: 48 of 64 layers carry a recurrent state, and
    // nothing resets it explicitly. Prefill at position 0 is what zeroes it, so a second
    // greedy generation reproducing the first is the evidence that the state does not leak
    // across calls. It fails loudly if that ever stops being true.
    TEST_F( QwenModelLoadCudaTests, RecurrentState_DoesNotLeakBetweenGenerations )
    {
        QwenModelConfig model_config( kContextLength );

        auto model = QwenBf16::load( fixture_, model_config );

        const std::vector<int32_t> prompt{ 9707, 11, 1879, 0 };

        GenerateParams params;
        params.max_new_tokens = 4;
        params.sampling.temperature = 0.0f;

        auto run = [&]()
        {
            std::vector<int32_t> tokens;

            const GenerateStatus status = model->generate(
                prompt, [&]( int32_t token ) { tokens.push_back( token ); }, params, std::stop_token{} ).status;

            EXPECT_TRUE( status == GenerateStatus::MaxNewTokensReached || status == GenerateStatus::Success );

            return tokens;
        };

        const std::vector<int32_t> first = run();
        const std::vector<int32_t> second = run();

        EXPECT_EQ( first, second );
    }

    // A second turn whose prompt extends the first resumes from the position saved at the end of the first prompt,
    // and picks the tokens a model that never saw the first turn picks for the whole conversation.
    TEST_F( QwenModelLoadCudaTests, SecondTurn_ResumesFromTheSavedPromptAndMatchesAFreshModel )
    {
        QwenModelConfig model_config( kContextLength );

        const std::vector<int32_t> first_prompt{ 9707, 11, 1879, 0, 576, 3974, 13876, 38835 };
        const std::vector<int32_t> second_turn{ 151645, 198, 151644, 872, 198, 3838, 374, 279 };

        GenerateParams params;
        params.max_new_tokens = 6;
        params.sampling.temperature = 0.0f;

        const auto generate = []( QwenBf16& model, const std::vector<int32_t>& prompt, const GenerateParams& params )
        {
            std::vector<int32_t> tokens;
            (void)model.generate( prompt, [&]( int32_t token ) { tokens.push_back( token ); }, params, std::stop_token{} );

            return tokens;
        };

        std::vector<int32_t> second_prompt = first_prompt;
        std::vector<int32_t> continued;

        {
            auto model = QwenBf16::load( fixture_, model_config );

            EXPECT_EQ( model->promptPrefixReuse(), PromptPrefixReuse::SavedPosition );

            const std::vector<int32_t> reply = generate( *model, first_prompt, params );

            // The reply is left out of the next prompt, as the chat template leaves out a reply's reasoning.
            second_prompt.insert( second_prompt.end(), second_turn.begin(), second_turn.end() );
            ASSERT_FALSE( reply.empty() );

            continued = generate( *model, second_prompt, params );
        }

        auto fresh_model = QwenBf16::load( fixture_, model_config );

        EXPECT_EQ( continued, generate( *fresh_model, second_prompt, params ) );
    }

    // The Phase 4 / Phase 5 boundary, refused by name. Checked before the artifact is opened,
    // so it needs no fixture -- and it must stay that way: a caller asking for an allocation
    // this chassis cannot build should hear so immediately.
    TEST( QwenModelQuantizationTests, QuantizedModes_AreRefusedNamingThePlan )
    {
        if ( getDeviceCount( DeviceType::Cuda ) == 0 )
        {
            GTEST_SKIP() << "No CUDA device available";
        }

        QwenModelConfig model_config( kContextLength );
        model_config.withWeightQuantization( WeightQuantization::FP4 );

        EXPECT_THROW(
            QwenBf16::load( "does-not-exist.bin", model_config ),
            std::runtime_error );

        QwenModelConfig none_config( kContextLength );

        // The same call with the supported mode reaches the file and fails on THAT instead,
        // which is what proves the refusal above was the quantization mode and not the path.
        EXPECT_THROW(
            QwenBf16::load( "does-not-exist.bin", none_config ),
            std::exception );
    }

    // ====================================================================
    // The Section 5 allocation, against the published cb2-3 artifact
    //
    // Two steps, because the codebooks are fitted offline and nothing else about the model
    // is. The fit is the long one (about 50 minutes on a 12 GiB card):
    //   python Tools/Quantization/pack_qwen.py --model Qwen/Qwen3.8-27B \
    //       --calib-text corpus/wiki.train.raw \
    //       --output <repo>/Data/Models/Qwen/qwen38_27b_2p9bit.safetensors
    //   ExportArtifact <repo>/Data/Models/Qwen/qwen38_27b_2p9bit.safetensors \
    //       <repo>/Data/Models/Qwen/qwen38_27b_cb2-3.safetensors --quantization plan
    //
    // The second file is what this gates, and the distinction is the point: the fitted
    // source still quantizes its FP4 roles on load, and the published artifact does not.
    //
    // Unlike the 4-layer fixture above this IS the whole model, so what it proves is not
    // just that the machinery runs: a 27B stack that fits a 12 GiB card at all is the claim
    // the entire Qwen 3.8 track exists to make.
    // ====================================================================

    class QwenPackedArtifactTests : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            if ( getDeviceCount( DeviceType::Cuda ) == 0 )
            {
                GTEST_SKIP() << "No CUDA device available";
            }

            // MILA_QWEN_PACKED_ARTIFACT names another packed build, so a re-fit is gated without
            // overwriting the published one these tests otherwise read.
            const char* const packed_override = std::getenv( "MILA_QWEN_PACKED_ARTIFACT" );

            artifact_ = packed_override != nullptr
                ? fs::path( packed_override )
                : fs::path( TEST_DATA_DIR ) / "models" / "qwen" / "qwen38_27b_cb2-3.safetensors";

            if ( !fs::exists( artifact_ ) )
            {
                GTEST_SKIP() << "Packed Qwen artifact not present at: " << artifact_.string();
            }
        }

        /**
         * @brief Tokenize the held-out corpus. Empty when the corpus or tokenizer is absent.
         *
         * wikitext-2 TEST, and the split matters: the packer calibrates on wiki.train.raw, so
         * scoring the model on that text would measure how well it memorized its own
         * calibration set. The corpus directory is gitignored -- a download, not a repository
         * artifact -- hence the Shakespeare fallback and the empty return.
         */
        std::vector<int32_t> loadCorpusTokens( dim_t token_budget, dim_t context_length,
            fs::path& corpus_path )
        {
            const fs::path tokenizer_path =
                fs::path( TEST_DATA_DIR ) / "models" / "qwen" / "qwen38_tokenizer.bin";

            if ( !fs::exists( tokenizer_path ) )
            {
                return {};
            }

            const fs::path repository_root = fs::path( TEST_DATA_DIR ).parent_path();

            const fs::path candidates[] = {
                repository_root / "Lib" / "Tools" / "Quantization" / "corpus" / "wiki.test.raw",
                fs::path( TEST_DATA_DIR ) / "datasets" / "Shakespeare" / "raw" / "TinyShakespeare.txt"
            };

            corpus_path.clear();

            for ( const fs::path& candidate : candidates )
            {
                if ( fs::exists( candidate ) )
                {
                    corpus_path = candidate;
                    break;
                }
            }

            if ( corpus_path.empty() )
            {
                return {};
            }

            std::FILE* corpus_file = std::fopen( corpus_path.string().c_str(), "rb" );

            if ( corpus_file == nullptr )
            {
                return {};
            }

            // Four characters per token is a deliberate over-read: encoding more text than the
            // budget needs and truncating is correct, while under-reading would silently score
            // fewer positions than asked for.
            std::string text( static_cast<size_t>( token_budget ) * 4, '\0' );
            const size_t characters_read = std::fread( text.data(), 1, text.size(), corpus_file );
            std::fclose( corpus_file );

            text.resize( characters_read );

            auto tokenizer = Mila::Data::BpeTokenizer::loadQwen( tokenizer_path );
            auto tokens = tokenizer->encode( text );

            if ( tokens.size() <= static_cast<size_t>( context_length ) )
            {
                return {};
            }

            if ( tokens.size() > static_cast<size_t>( token_budget ) )
            {
                tokens.resize( static_cast<size_t>( token_budget ) );
            }

            return tokens;
        }

        /// One arm of the gate at one segment length.
        struct ArmResult
        {
            double perplexity{ 0.0 };
            double mean_negative_log_probability{ 0.0 };
            dim_t  scored_positions{ 0 };
            double elapsed_seconds{ 0.0 };
        };

        template<typename TWeightPlan>
        using MeasuredQwen = QwenTransformer<DeviceType::Cuda, TensorDataType::BF16, TWeightPlan, Quant::KvCache::NoKvCompression>;

        /// The network geometry a load of `weights` builds, with the log-likelihood window a measurement asks for.
        static QwenConfig measuredQwenConfig( const fs::path& weights, dim_t window )
        {
            Serialization::WeightsReader reader( weights );

            QwenConfig config = QwenBf16::configFromMetadata( reader.getWeightsMetadata() );
            config.withLogLikelihoodWindow( window );

            return config;
        }

        template<typename TWeightPlan>
        static std::unique_ptr<MeasuredQwen<TWeightPlan>> buildMeasuredQwen(
            const fs::path& weights, dim_t window, dim_t context_length )
        {
            PrefillChunking chunking;

            auto network = Measurement::buildMeasuredNetwork<MeasuredQwen<TWeightPlan>>(
                weights, measuredQwenConfig( weights, window ), DeviceId{ DeviceType::Cuda, 0 }, context_length, &chunking );

            std::cout << "  prefill chunk: " << chunking.chunk_rows << "\n" << std::flush;

            return network;
        }

        // QwenModel's own stop set, from the checkpoint's tokenizer and generation configs: <|im_end|> and
        // <|endoftext|>. Greedy generation here runs at the network layer, which has no stop set of its own.
        static inline const std::unordered_set<int32_t> kQwenStopTokens{ 248046, 248044 };

        /**
         * @brief Score a token stream under one weight plan.
         *
         * Shared by both arms so the protocol cannot drift between them: the comparison is
         * only meaningful if segmentation, window and corpus are identical and the
         * allocation is the only difference.
         */
        template<typename TWeightPlan>
        ArmResult scoreCorpus( const fs::path& weights, dim_t window,
            const std::vector<int32_t>& tokens, dim_t context_length )
        {
            // Announced because the oracle arm reads a 50 GiB blob and is otherwise silent
            // for half a minute before any progress is visible.
            std::cout << "  loading " << weights.filename().string()
                << " at context " << context_length << " ...\n" << std::flush;

            auto network = buildMeasuredQwen<TWeightPlan>( weights, window, context_length );

            SequenceLogLikelihood total;

            const auto start = std::chrono::steady_clock::now();

            for ( size_t offset = 0; offset + 1 < tokens.size(); offset += context_length )
            {
                const size_t length =
                    std::min<size_t>( static_cast<size_t>( context_length ), tokens.size() - offset );

                // A one-token tail scores nothing and cannot be scored -- a log-likelihood needs
                // two tokens. Dropping it costs one position of a segment's worth.
                if ( length < 2 )
                {
                    break;
                }

                const std::vector<int32_t> segment(
                    tokens.begin() + static_cast<std::ptrdiff_t>( offset ),
                    tokens.begin() + static_cast<std::ptrdiff_t>( offset + length ) );

                const SequenceLogLikelihood scored = Measurement::sequenceLogLikelihoodOf( *network, segment );

                total.total_log_probability += scored.total_log_probability;
                total.scored_positions += scored.scored_positions;
            }

            ArmResult result;

            result.elapsed_seconds =
                std::chrono::duration<double>( std::chrono::steady_clock::now() - start ).count();
            result.scored_positions = total.scored_positions;

            if ( total.scored_positions > 0 )
            {
                result.mean_negative_log_probability =
                    -total.total_log_probability / static_cast<double>( total.scored_positions );
                result.perplexity = std::exp( result.mean_negative_log_probability );
            }

            return result;
        }

        /**
         * @brief Score separate sequences under one weight plan, each from its own start.
         *
         * scoreCorpus cuts one stream into segments; this scores each sequence as given, so nothing
         * one sequence holds reaches the next.
         */
        template<typename TWeightPlan>
        ArmResult scoreSequences( const fs::path& weights, dim_t window,
            const std::vector<std::vector<int32_t>>& sequences, dim_t context_length )
        {
            std::cout << "  loading " << weights.filename().string()
                << " at context " << context_length << " ...\n" << std::flush;

            auto network = buildMeasuredQwen<TWeightPlan>( weights, window, context_length );

            SequenceLogLikelihood total;

            const auto start = std::chrono::steady_clock::now();

            for ( const std::vector<int32_t>& sequence : sequences )
            {
                const SequenceLogLikelihood scored = Measurement::sequenceLogLikelihoodOf( *network, sequence );

                total.total_log_probability += scored.total_log_probability;
                total.scored_positions += scored.scored_positions;
            }

            ArmResult result;

            result.elapsed_seconds =
                std::chrono::duration<double>( std::chrono::steady_clock::now() - start ).count();
            result.scored_positions = total.scored_positions;

            if ( total.scored_positions > 0 )
            {
                result.mean_negative_log_probability =
                    -total.total_log_probability / static_cast<double>( total.scored_positions );
                result.perplexity = std::exp( result.mean_negative_log_probability );
            }

            return result;
        }

        /// The BF16 reference's most likely next tokens at every position, as hf_qwen_conversation_loss.py writes them.
        struct ReferenceTopK
        {
            int k{ 0 };
            std::vector<std::vector<int32_t>> tokens;
            std::vector<std::vector<int32_t>> ids;
            std::vector<std::vector<float>> log_probabilities;
        };

        static ReferenceTopK readReferenceTopK( const fs::path& path )
        {
            ReferenceTopK reference;
            std::FILE* file = std::fopen( path.string().c_str(), "rb" );

            if ( file == nullptr )
            {
                return reference;
            }

            char magic[ 4 ]{};
            int32_t conversations = 0;
            bool complete = std::fread( magic, 1, 4, file ) == 4 && std::string_view( magic, 4 ) == "MQTK"
                && std::fread( &reference.k, sizeof( int32_t ), 1, file ) == 1
                && std::fread( &conversations, sizeof( int32_t ), 1, file ) == 1;

            for ( int32_t c = 0; complete && c < conversations; ++c )
            {
                int32_t length = 0;
                complete = std::fread( &length, sizeof( int32_t ), 1, file ) == 1 && length >= 2;

                if ( !complete )
                {
                    break;
                }

                const size_t entries = static_cast<size_t>( length - 1 ) * static_cast<size_t>( reference.k );
                std::vector<int32_t> tokens( static_cast<size_t>( length ) );
                std::vector<int32_t> ids( entries );
                std::vector<float> log_probabilities( entries );

                complete = std::fread( tokens.data(), sizeof( int32_t ), tokens.size(), file ) == tokens.size()
                    && std::fread( ids.data(), sizeof( int32_t ), entries, file ) == entries
                    && std::fread( log_probabilities.data(), sizeof( float ), entries, file ) == entries;

                reference.tokens.push_back( std::move( tokens ) );
                reference.ids.push_back( std::move( ids ) );
                reference.log_probabilities.push_back( std::move( log_probabilities ) );
            }

            std::fclose( file );

            if ( !complete )
            {
                return ReferenceTopK{};
            }

            return reference;
        }

        /// Where in a conversation a position falls, for divergence that grows or shrinks along it.
        static constexpr size_t kPositionBandStarts[] = { 0, 64, 256, 1024 };

        /// A build against the BF16 reference over the same positions.
        struct ReferenceDivergence
        {
            double mean_kl{ 0.0 };
            double top1_agreement{ 0.0 };
            double perplexity{ 0.0 };
            dim_t positions{ 0 };
            double elapsed_seconds{ 0.0 };

            std::array<double, std::size( kPositionBandStarts )> band_kl{};
            std::array<double, std::size( kPositionBandStarts )> band_top1{};
            std::array<dim_t, std::size( kPositionBandStarts )> band_positions{};

            // The mean is carried by a few positions the reference is near-certain of, so the spread is reported too,
            // at llama-perplexity's own percentiles.
            double median_kl{ 0.0 };
            double percentile_99_kl{ 0.0 };
            double maximum_kl{ 0.0 };
        };

        /**
         * @brief KL( reference || build ) and top-1 agreement at every position, teacher-forced.
         *
         * The build reads the reference's own token ids, the first by prefill and each next by decode, and is
         * judged at every position on its full distribution. The KL is over the reference's top k plus the
         * probability left outside them as one remainder: a lower bound on the full KL that loses only how the
         * remainder splits. Decode runs BF16 activations where a served prompt's prefill does not, so this
         * measures the weights under decode's arithmetic.
         */
        template<typename TWeightPlan>
        ReferenceDivergence divergenceAgainstReference( const fs::path& weights, const ReferenceTopK& reference,
            size_t conversations, dim_t context_length )
        {
            std::cout << "  loading " << weights.filename().string()
                << " at context " << context_length << " ...\n" << std::flush;

            auto network = buildMeasuredQwen<TWeightPlan>( weights, 1, context_length );

            const size_t k = static_cast<size_t>( reference.k );

            // MILA_QWEN_TRACE_POSITIONS prints the first conversation position by position, to see which side a
            // divergence that starts at the first token comes from.
            const char* const trace = std::getenv( "MILA_QWEN_TRACE_POSITIONS" );
            const size_t trace_positions = trace != nullptr ? static_cast<size_t>( std::stoul( trace ) ) : 0;

            // MILA_QWEN_POSITIONS_OUT writes every position as one CSV row, so a class of tokens -- closing brackets,
            // say -- can be scored apart from the average that hides it.
            const char* const positions_out = std::getenv( "MILA_QWEN_POSITIONS_OUT" );
            std::ofstream rows;

            if ( positions_out != nullptr )
            {
                rows.open( positions_out );
                rows << "conversation,position,next,reference_top,build_top,build_log_probability_of_next\n";
            }

            double summed_kl = 0.0;
            double summed_negative_log_probability = 0.0;
            dim_t agreements = 0;
            dim_t positions = 0;
            ReferenceDivergence result;

            const auto start = std::chrono::steady_clock::now();

            for ( size_t c = 0; c < conversations; ++c )
            {
                const std::vector<int32_t>& tokens = reference.tokens[ c ];

                std::vector<float> logits = Measurement::hostLogits(
                    *network, network->prefill( Measurement::deviceTokens( *network, { tokens.front() } ) ) );

                for ( size_t position = 0; position + 1 < tokens.size(); ++position )
                {
                    if ( position > 0 )
                    {
                        logits = Measurement::hostLogits( *network, network->decode(
                            Measurement::deviceTokens( *network, { tokens[ position ] } ),
                            static_cast<dim_t>( position ) ) );
                    }

                    const float maximum = *std::max_element( logits.begin(), logits.end() );
                    double sum = 0.0;

                    for ( const float logit : logits )
                    {
                        sum += std::exp( static_cast<double>( logit - maximum ) );
                    }

                    const double log_normalizer = static_cast<double>( maximum ) + std::log( sum );
                    const int32_t* top_ids = reference.ids[ c ].data() + position * k;
                    const float* top_log_probabilities = reference.log_probabilities[ c ].data() + position * k;

                    double kl = 0.0;
                    double reference_mass = 0.0;
                    double build_mass = 0.0;

                    for ( size_t i = 0; i < k; ++i )
                    {
                        const double reference_log_probability = top_log_probabilities[ i ];
                        const double build_log_probability = logits[ static_cast<size_t>( top_ids[ i ] ) ] - log_normalizer;
                        const double probability = std::exp( reference_log_probability );

                        kl += probability * ( reference_log_probability - build_log_probability );
                        reference_mass += probability;
                        build_mass += std::exp( build_log_probability );
                    }

                    const double reference_rest = std::max( 0.0, 1.0 - reference_mass );
                    const double build_rest = std::max( 1e-30, 1.0 - build_mass );

                    if ( reference_rest > 0.0 )
                    {
                        kl += reference_rest * ( std::log( reference_rest ) - std::log( build_rest ) );
                    }

                    const bool agrees = Measurement::argMax( logits ) == top_ids[ 0 ];

                    if ( rows.is_open() )
                    {
                        rows << std::format( "{},{},{},{},{},{:.5f}\n", c, position, tokens[ position + 1 ], top_ids[ 0 ],
                            Measurement::argMax( logits ),
                            logits[ static_cast<size_t>( tokens[ position + 1 ] ) ] - log_normalizer );
                    }

                    if ( c == 0 && position < trace_positions )
                    {
                        const int32_t build_top = Measurement::argMax( logits );

                        std::cout << std::format(
                            "    trace {:>4}: next {:>6} | reference top {:>6} at {:>8.4f} | build top {:>6} at {:>8.4f},"
                            " reference top at {:>8.4f} | KL {:.4f}\n",
                            position, tokens[ position + 1 ], top_ids[ 0 ], top_log_probabilities[ 0 ], build_top,
                            logits[ static_cast<size_t>( build_top ) ] - log_normalizer,
                            logits[ static_cast<size_t>( top_ids[ 0 ] ) ] - log_normalizer, kl );
                    }

                    size_t band = 0;

                    while ( band + 1 < std::size( kPositionBandStarts ) && position >= kPositionBandStarts[ band + 1 ] )
                    {
                        ++band;
                    }

                    summed_kl += kl;
                    agreements += agrees;
                    result.band_kl[ band ] += kl;
                    result.band_top1[ band ] += agrees;
                    ++result.band_positions[ band ];
                    summed_negative_log_probability +=
                        log_normalizer - logits[ static_cast<size_t>( tokens[ position + 1 ] ) ];
                    ++positions;
                }
            }

            for ( size_t band = 0; band < std::size( kPositionBandStarts ); ++band )
            {
                if ( result.band_positions[ band ] > 0 )
                {
                    result.band_kl[ band ] /= static_cast<double>( result.band_positions[ band ] );
                    result.band_top1[ band ] /= static_cast<double>( result.band_positions[ band ] );
                }
            }

            result.elapsed_seconds = std::chrono::duration<double>( std::chrono::steady_clock::now() - start ).count();
            result.positions = positions;

            if ( positions > 0 )
            {
                result.mean_kl = summed_kl / static_cast<double>( positions );
                result.top1_agreement = static_cast<double>( agreements ) / static_cast<double>( positions );
                result.perplexity = std::exp( summed_negative_log_probability / static_cast<double>( positions ) );
            }

            return result;
        }

        /**
         * @brief KL( reference || build ) against a llama-perplexity --kl-divergence base, over the full vocabulary.
         *
         * The base holds chunks of n_ctx tokens and, for positions n_ctx/2 to n_ctx-2 of each, the reference's
         * whole distribution as llama.cpp's uint16 log_softmax stores it. The build prefills each chunk to the first
         * of those positions and decodes the rest teacher-forced. KL, top-1 and the build's own loss are counted as
         * llama-perplexity counts them -- the KL over reference log-probabilities above -16 -- so the numbers sit
         * beside a GGUF build's measured against the same file. Empty when the file is unreadable.
         */
        template<typename TWeightPlan>
        ReferenceDivergence divergenceAgainstLlamaBase( const fs::path& weights, const fs::path& base_path )
        {
            ReferenceDivergence result;
            std::FILE* file = std::fopen( base_path.string().c_str(), "rb" );

            if ( file == nullptr )
            {
                return result;
            }

            char magic[ 8 ]{};
            int32_t n_ctx = 0;
            int32_t n_vocab = 0;
            int32_t n_chunk = 0;

            const bool header_read = std::fread( magic, 1, 8, file ) == 8
                && std::string_view( magic, 8 ) == "_logits_"
                && std::fread( &n_ctx, sizeof( int32_t ), 1, file ) == 1
                && std::fread( &n_vocab, sizeof( int32_t ), 1, file ) == 1
                && std::fread( &n_chunk, sizeof( int32_t ), 1, file ) == 1;

            std::vector<int32_t> tokens( header_read ? static_cast<size_t>( n_ctx ) * static_cast<size_t>( n_chunk ) : 0 );

            if ( !header_read || std::fread( tokens.data(), sizeof( int32_t ), tokens.size(), file ) != tokens.size() )
            {
                std::fclose( file );

                return result;
            }

            const size_t first = static_cast<size_t>( n_ctx / 2 );
            const size_t rows = static_cast<size_t>( n_ctx ) - 1 - first;
            const size_t row_words = 2 * ( ( static_cast<size_t>( n_vocab ) + 1 ) / 2 ) + 4;
            std::vector<uint16_t> block( rows * row_words );

            std::cout << "  loading " << weights.filename().string() << " at context " << n_ctx << " ...\n" << std::flush;

            auto network = buildMeasuredQwen<TWeightPlan>( weights, 1, static_cast<dim_t>( n_ctx ) );

            double summed_kl = 0.0;
            double summed_negative_log_probability = 0.0;
            dim_t agreements = 0;
            std::vector<double> kl_values;

            const auto start = std::chrono::steady_clock::now();

            for ( int32_t c = 0; c < n_chunk; ++c )
            {
                if ( std::fread( block.data(), sizeof( uint16_t ), block.size(), file ) != block.size() )
                {
                    std::fclose( file );

                    return ReferenceDivergence{};
                }

                const int32_t* chunk = tokens.data() + static_cast<size_t>( c ) * static_cast<size_t>( n_ctx );

                std::vector<float> logits = Measurement::hostLogits( *network, network->prefill(
                    Measurement::deviceTokens( *network, std::vector<int32_t>( chunk, chunk + first + 1 ) ) ) );

                for ( size_t row = 0; row < rows; ++row )
                {
                    const size_t position = first + row;

                    if ( row > 0 )
                    {
                        logits = Measurement::hostLogits( *network, network->decode(
                            Measurement::deviceTokens( *network, { chunk[ position ] } ), static_cast<dim_t>( position ) ) );
                    }

                    const uint16_t* words = block.data() + row * row_words;
                    float scale = 0.0f;
                    float minimum_log_probability = 0.0f;

                    std::memcpy( &scale, words, sizeof( float ) );
                    std::memcpy( &minimum_log_probability, words + 2, sizeof( float ) );

                    const uint16_t* quantized = words + 4;
                    const float maximum = *std::max_element( logits.begin(), logits.end() );
                    double sum = 0.0;

                    for ( const float logit : logits )
                    {
                        sum += std::exp( static_cast<double>( logit - maximum ) );
                    }

                    const double log_normalizer = static_cast<double>( maximum ) + std::log( sum );
                    double kl = 0.0;
                    uint16_t reference_best = 0;
                    int32_t reference_top = 0;

                    for ( int32_t v = 0; v < n_vocab; ++v )
                    {
                        if ( quantized[ v ] > reference_best )
                        {
                            reference_best = quantized[ v ];
                            reference_top = v;
                        }

                        const double reference_log_probability =
                            static_cast<double>( scale ) * quantized[ v ] + minimum_log_probability;

                        if ( reference_log_probability > -16.0 )
                        {
                            kl += std::exp( reference_log_probability )
                                * ( reference_log_probability - ( logits[ static_cast<size_t>( v ) ] - log_normalizer ) );
                        }
                    }

                    summed_kl += kl;
                    kl_values.push_back( kl );
                    agreements += Measurement::argMax( logits ) == reference_top;
                    summed_negative_log_probability += log_normalizer - logits[ static_cast<size_t>( chunk[ position + 1 ] ) ];
                    ++result.positions;
                }
            }

            std::fclose( file );

            result.elapsed_seconds = std::chrono::duration<double>( std::chrono::steady_clock::now() - start ).count();

            if ( result.positions > 0 )
            {
                std::sort( kl_values.begin(), kl_values.end() );

                result.median_kl = kl_values[ kl_values.size() / 2 ];
                result.percentile_99_kl = kl_values[ static_cast<size_t>( 0.99 * static_cast<double>( kl_values.size() - 1 ) ) ];
                result.maximum_kl = kl_values.back();
                result.mean_kl = summed_kl / static_cast<double>( result.positions );
                result.top1_agreement = static_cast<double>( agreements ) / static_cast<double>( result.positions );
                result.perplexity = std::exp( summed_negative_log_probability / static_cast<double>( result.positions ) );
            }

            return result;
        }

        /// One arm's response to the whole prompt set, from a single load.
        /**
         * @brief What the reference thinks of two roads taken from the same prompt.
         *
         * Both continuations scored teacher-forced under the ORACLE, over the same number of
         * tokens. The prompt's own positions contribute identically to each and cancel in the
         * difference, so what survives is exactly the continuation.
         */
        struct TrajectoryComparison
        {
            double oracle_path_log_probability{ 0.0 };
            double plan_path_log_probability{ 0.0 };
            dim_t  compared_tokens{ 0 };

            /// Nats per token the plan's road gives up, judged by the oracle.
            double costPerToken() const
            {
                return compared_tokens > 0
                    ? ( oracle_path_log_probability - plan_path_log_probability )
                        / static_cast<double>( compared_tokens )
                    : 0.0;
            }
        };

        struct ArmOutcome
        {
            std::vector<std::vector<int32_t>> generated;
            std::vector<std::vector<float>> last_logits;

            /// Filled only on the arm that also scores, which must be the oracle.
            std::vector<TrajectoryComparison> trajectories;
        };

        /**
         * @brief Greedy-generate and capture the prefill's logit row for every prompt, one build.
         *
         * The logit row is the prefill's own output -- the distribution over what follows the
         * prompt, before a single token has been generated. Every prompt starts a fresh prefill
         * from position 0, which zeroes the recurrent state, so no prompt sees another's.
         */
        template<typename TWeightPlan>
        ArmOutcome runPromptSet( std::string_view label, const fs::path& weights, dim_t context_length,
            const std::vector<std::vector<int32_t>>& prompts, int generated_tokens,
            const std::vector<std::vector<int32_t>>& other_arm_continuations = {} )
        {
            std::cout << "  loading " << weights.filename().string()
                << " for " << label << " ...\n" << std::flush;

            auto network = buildMeasuredQwen<TWeightPlan>( weights, 1, context_length );

            ArmOutcome outcome;

            for ( size_t index = 0; index < prompts.size(); ++index )
            {
                const std::vector<int32_t>& prompt = prompts[ index ];

                // A context overflow would mean the harness, not the model, ended the run.
                EXPECT_LT( static_cast<dim_t>( prompt.size() ) + generated_tokens, context_length );

                Measurement::GreedyContinuation continuation = Measurement::greedyContinuationOf(
                    *network, prompt, generated_tokens, kQwenStopTokens, context_length );

                EXPECT_FALSE( continuation.prompt_logits.empty() ) << "the prefill returned no logits for this prompt";

                outcome.last_logits.push_back( std::move( continuation.prompt_logits ) );

                if ( index < other_arm_continuations.size() )
                {
                    outcome.trajectories.push_back( compareTrajectories(
                        *network, prompt, continuation.tokens, other_arm_continuations[ index ] ) );
                }

                outcome.generated.push_back( std::move( continuation.tokens ) );
            }

            return outcome;
        }

        /**
         * @brief Score both arms' continuations under `oracle` and report what the plan gives up.
         *
         * This is the criterion that replaces a bare divergence index. Where two greedy runs
         * part is chaotic -- one near-tie flips the argmax and they never re-converge, which
         * two builds of the SAME precision already do (Qwen3.8.md section 8). What is not
         * chaotic is whether the road the plan took is worse, and the reference model is the
         * only thing entitled to judge that.
         *
         * Truncated to the shorter continuation so both are scored over the same number of
         * tokens; the prompt is common to both and cancels.
         *
         * The result should be POSITIVE: the oracle's own greedy path is locally optimal under
         * the oracle, so anything else should score no better. A negative value would say the
         * plan found a road the reference likes MORE than its own -- which greedy decoding
         * does not forbid, and which would be strong evidence the divergence is noise rather
         * than damage. Either way the sign is a check on the measurement.
         */
        template<typename TNetwork>
        TrajectoryComparison compareTrajectories( TNetwork& oracle,
            const std::vector<int32_t>& prompt,
            const std::vector<int32_t>& oracle_continuation,
            const std::vector<int32_t>& plan_continuation )
        {
            TrajectoryComparison comparison;

            const size_t length =
                std::min( oracle_continuation.size(), plan_continuation.size() );

            if ( length == 0 )
            {
                return comparison;
            }

            auto scorePath = [&]( const std::vector<int32_t>& continuation )
                {
                    std::vector<int32_t> sequence = prompt;

                    sequence.insert( sequence.end(), continuation.begin(),
                        continuation.begin() + static_cast<std::ptrdiff_t>( length ) );

                    return Measurement::sequenceLogLikelihoodOf( oracle, sequence ).total_log_probability;
                };

            comparison.oracle_path_log_probability = scorePath( oracle_continuation );
            comparison.plan_path_log_probability = scorePath( plan_continuation );
            comparison.compared_tokens = static_cast<dim_t>( length );

            return comparison;
        }

        /**
         * @brief KL( softmax(left) || softmax(right) ) in nats, accumulated in double.
         *
         * Asymmetric on purpose and in this order: it weighs each disagreement by how much
         * probability the ORACLE put there, which is the question being asked -- what does
         * using the quantized distribution cost, judged against the reference. The reverse
         * direction would let the plan's own confident mistakes dominate.
         */
        static double klDivergence( const std::vector<float>& left, const std::vector<float>& right )
        {
            const float left_max = *std::max_element( left.begin(), left.end() );
            const float right_max = *std::max_element( right.begin(), right.end() );

            double left_sum = 0.0;
            double right_sum = 0.0;

            for ( size_t i = 0; i < left.size(); ++i )
            {
                left_sum += std::exp( static_cast<double>( left[ i ] - left_max ) );
                right_sum += std::exp( static_cast<double>( right[ i ] - right_max ) );
            }

            const double left_log_normalizer = std::log( left_sum );
            const double right_log_normalizer = std::log( right_sum );

            double divergence = 0.0;

            for ( size_t i = 0; i < left.size(); ++i )
            {
                const double left_log_probability =
                    static_cast<double>( left[ i ] - left_max ) - left_log_normalizer;
                const double right_log_probability =
                    static_cast<double>( right[ i ] - right_max ) - right_log_normalizer;

                divergence += std::exp( left_log_probability )
                    * ( left_log_probability - right_log_probability );
            }

            return divergence;
        }

        void reportArm( std::string_view label, const fs::path& corpus_path,
            dim_t context_length, dim_t window, const ArmResult& result )
        {
            std::cout << std::format(
                "  arm: {}\n"
                "  corpus: {}\n"
                "  protocol: non-overlapping segments of {} tokens, teacher-forced, window {}\n"
                "  scored positions: {}\n"
                "  mean negative log-likelihood: {:.4f} nats/token ({:.17g})\n"
                "  PERPLEXITY: {:.3f}\n"
                "  elapsed: {:.1f} s ({:.1f} positions/s)\n",
                label, corpus_path.filename().string(), context_length, window,
                result.scored_positions, result.mean_negative_log_probability,
                result.mean_negative_log_probability,
                result.perplexity, result.elapsed_seconds,
                result.scored_positions / result.elapsed_seconds ) << std::flush;
        }

        fs::path artifact_;
    };

    // The prediction needs no room on the device, so it runs even where the load would not --
    // and it is the first thing that reads the packed container at all.
    TEST_F( QwenPackedArtifactTests, Footprint_ReportsTheSectionFiveAllocation )
    {
        QwenModelConfig model_config( 16384 );
        model_config.withPrecisionPlan();

        const DeploymentFootprint footprint =
            QwenBf16::getDeploymentFootprint( artifact_, model_config );

        // Printed, not just asserted: this is the Section 5 budget table as the runtime
        // actually computes it, and the bounds below are far looser than the numbers are
        // interesting. A reader chasing a memory regression wants the breakdown.
        std::cout << footprint.memory.toString() << "\n"
                  << "  prefill chunk rows: " << footprint.prefill.chunk_rows << "\n";

        // Section 5 budgets 8.65 GiB of resident weights at 2.90 average bits, with the
        // 2.37 GiB embedding table host-resident. The bound is deliberately loose in both
        // directions: what it has to catch is an order-of-magnitude miss, which is what
        // loading these codes as BF16 -- or ignoring the plan and building BF16 -- would be.
        const double device_gib =
            static_cast<double>( footprint.memory.device_parameter_bytes ) / ( 1024.0 * 1024 * 1024 );
        const double host_gib =
            static_cast<double>( footprint.memory.host_parameter_bytes ) / ( 1024.0 * 1024 * 1024 );

        EXPECT_GT( device_gib, 7.0 );
        EXPECT_LT( device_gib, 10.5 );

        // The embedding table, off the card by design (Qwen3.8.md section 5, item 6).
        EXPECT_NEAR( host_gib, 2.37, 0.05 );

        EXPECT_GT( footprint.prefill.chunk_rows, 0 );
    }

    // The Section 5 budget across the context ladder, which is what decides whether the
    // model fits. DISABLED because it is a measurement, not an assertion:
    //   MilaTests --gtest_also_run_disabled_tests
    //       --gtest_filter=QwenPackedArtifactTests.DISABLED_FootprintAcrossContexts
    TEST_F( QwenPackedArtifactTests, DISABLED_FootprintAcrossContexts )
    {
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        cudaMemGetInfo( &free_bytes, &total_bytes );

        std::cout << "  device: " << ( total_bytes / ( 1024.0 * 1024 * 1024 ) ) << " GiB total, "
                  << ( free_bytes / ( 1024.0 * 1024 * 1024 ) ) << " GiB free\n\n"
                  << "  context   params    state    device   chunk\n";

        for ( const dim_t context : { 512, 2048, 4096, 8192, 16384, 32768 } )
        {
            QwenModelConfig model_config( context );
            model_config.withPrecisionPlan();

            const DeploymentFootprint footprint =
                QwenBf16::getDeploymentFootprint( artifact_, model_config );

            const double gib = 1024.0 * 1024 * 1024;

            std::cout << std::format(
                "  {:>7}   {:>6.2f}   {:>6.2f}   {:>6.2f}   {:>5}\n",
                static_cast<long long>( context ),
                footprint.memory.device_parameter_bytes / gib,
                footprint.memory.device_state_bytes / gib,
                footprint.memory.totalDeviceBytes() / gib,
                static_cast<long long>( footprint.prefill.chunk_rows ) );
        }
    }

    // A build and an artifact must agree on the storage format, in BOTH directions: packed
    // codes read as BF16, or a BF16 blob decoded through a codebook, produce a model that
    // loads and runs and is wrong. Neither failure announces itself downstream.
    TEST_F( QwenPackedArtifactTests, MismatchedStorageFormat_IsRefusedInBothDirections )
    {
        QwenModelConfig reference_config( 512 );

        EXPECT_THROW(
            QwenBf16::getDeploymentFootprint( artifact_, reference_config ),
            std::runtime_error );

        QwenModelConfig plan_config( 512 );
        plan_config.withPrecisionPlan();

        const fs::path bf16_fixture =
            fs::path( TEST_DATA_DIR ) / "models" / "qwen" / "qwen38_27b_l4_bf16.bin";

        if ( fs::exists( bf16_fixture ) )
        {
            EXPECT_THROW(
                QwenBf16::getDeploymentFootprint( bf16_fixture, plan_config ),
                std::runtime_error );
        }
    }

    // The packed path at fixture scale. Four layers of sixty-four generate nothing
    // meaningful, but they exercise every codebook policy, both block kinds and the whole
    // load path at a size that fits anywhere -- so a failure here is a defect in the
    // machinery rather than a memory ceiling, which the full artifact cannot distinguish.
    TEST_F( QwenPackedArtifactTests, FourLayerPacked_LoadsAndRuns )
    {
        const fs::path fixture =
            fs::path( TEST_DATA_DIR ) / "models" / "qwen" / "qwen38_27b_l4_2p9bit.safetensors";

        if ( !fs::exists( fixture ) )
        {
            GTEST_SKIP() << "Packed 4-layer fixture not present at: " << fixture.string();
        }

        QwenModelConfig model_config( 512 );
        model_config.withPrecisionPlan();

        // Predicted before, measured after: the two together are what say whether
        // getRequiredMemory describes the allocation a load actually makes.
        const DeploymentFootprint predicted =
            QwenBf16::getDeploymentFootprint( fixture, model_config );

        size_t free_before = 0;
        size_t total_bytes = 0;
        cudaMemGetInfo( &free_before, &total_bytes );

        auto model = QwenBf16::load( fixture, model_config );

        size_t free_after = 0;
        cudaMemGetInfo( &free_after, &total_bytes );

        const double gib = 1024.0 * 1024 * 1024;

        std::cout << std::format(
            "  4-layer packed: predicted {:.2f} GiB device, actually consumed {:.2f} GiB\n"
            "  ({} layers, chunk {})\n",
            predicted.memory.totalDeviceBytes() / gib,
            ( free_before - free_after ) / gib,
            static_cast<long long>( model->getNetworkConfig().getNumLayers() ),
            static_cast<long long>( predicted.prefill.chunk_rows ) ) << std::flush;

        const std::vector<int32_t> prompt{ 9707, 11, 1879, 0 };
        std::vector<int32_t> produced;

        GenerateParams params;
        params.max_new_tokens = 4;
        params.sampling.temperature = 0.0f;

        const GenerateStatus status = model->generate(
            prompt,
            [&]( int32_t token ) { produced.push_back( token ); },
            params,
            std::stop_token{} ).status;

        EXPECT_NE( status, GenerateStatus::ContextOverflow );
        EXPECT_FALSE( produced.empty() );
    }

    // Gate B for Qwen, on the packed 4-layer fixture.
    //
    // Run on the FIXTURE rather than the full artifact deliberately: the 64-layer model
    // oversubscribes the card, so WDDM backs part of it in system memory and cudaMemGetInfo
    // -- which sees dedicated VRAM only -- reports a number that is not the allocation. At
    // 4 layers everything is resident and the three figures are comparable.
    //
    // Gemma's equivalent asserts predicted == reported EXACTLY, on the reasoning that the
    // prediction is an accounting of the same allocations getMemoryStats counts. Which of
    // those two Qwen violates is the whole diagnostic:
    //
    //   predicted < reported   a component's getRequiredMemory disagrees with its own
    //                          getMemoryStats -- findable by walking the tree.
    //   predicted == reported  but both below consumed: the buffers are invisible to Mila's
    //                          accounting altogether, i.e. allocated outside a component's
    //                          reported state.
    TEST_F( QwenPackedArtifactTests, DISABLED_GateB_PredictionAgainstActual )
    {
        const fs::path fixture =
            fs::path( TEST_DATA_DIR ) / "models" / "qwen" / "qwen38_27b_l4_2p9bit.safetensors";

        if ( !fs::exists( fixture ) )
        {
            GTEST_SKIP() << "Packed 4-layer fixture not present at: " << fixture.string();
        }

        constexpr dim_t kContext = 512;
        const double gib = 1024.0 * 1024 * 1024;

        auto freeBytes = [] () -> std::size_t
            {
                std::size_t free_bytes = 0;
                std::size_t total_bytes = 0;
                cudaMemGetInfo( &free_bytes, &total_bytes );

                return free_bytes;
            };

        cudaFree( nullptr );

        QwenModelConfig model_config( kContext );
        model_config.withPrecisionPlan();

        const MemoryStats predicted =
            QwenBf16::getRequiredMemory( fixture, model_config );

        const std::size_t free_before = freeBytes();

        auto model = QwenBf16::load( fixture, model_config );

        ASSERT_NE( model, nullptr );

        const std::size_t consumed = free_before - freeBytes();
        const MemoryStats reported = model->getMemoryStats();

        std::cout << std::format(
            "[gate B] Qwen 4-layer packed, context {}\n"
            "  predicted (getRequiredMemory) {:.3f} GiB  (params {:.3f} / state {:.3f})\n"
            "  reported  (getMemoryStats)    {:.3f} GiB  (params {:.3f} / state {:.3f})\n"
            "  consumed  (cudaMemGetInfo)    {:.3f} GiB\n"
            "  scratch (reported)            {:.3f} GiB\n",
            static_cast<long long>( kContext ),
            predicted.totalDeviceBytes() / gib,
            predicted.device_parameter_bytes / gib,
            predicted.device_state_bytes / gib,
            reported.totalDeviceBytes() / gib,
            reported.device_parameter_bytes / gib,
            reported.device_state_bytes / gib,
            consumed / gib,
            reported.device_scratch_bytes / gib ) << std::flush;

        EXPECT_EQ( predicted.device_parameter_bytes, reported.device_parameter_bytes );
        EXPECT_EQ( predicted.device_state_bytes, reported.device_state_bytes );
        EXPECT_EQ( predicted.device_scratch_bytes, reported.device_scratch_bytes );
    }

    // Where a layer's device state actually sits, component by component.
    //
    // Gate B says the prediction understates state by ~95 MB per layer while getMemoryStats
    // sees it, so the bytes are held by some component that the block's getRequiredMemory
    // mis-sizes. This prints the built tree's own accounting so the component can be named
    // rather than reasoned about.
    //   MilaTests --gtest_also_run_disabled_tests
    //       --gtest_filter=QwenPackedArtifactTests.DISABLED_WhereTheLayerStateSits
    TEST_F( QwenPackedArtifactTests, DISABLED_WhereTheLayerStateSits )
    {
        const fs::path fixture =
            fs::path( TEST_DATA_DIR ) / "models" / "qwen" / "qwen38_27b_l4_2p9bit.safetensors";

        if ( !fs::exists( fixture ) )
        {
            GTEST_SKIP() << "Packed 4-layer fixture not present at: " << fixture.string();
        }

        // The transformer is built directly rather than loaded through QwenModel: only the
        // STATE allocation is in question, and building allocates it without reading a
        // single weight. Seconds instead of minutes, and no 5 GiB of I/O.
        Serialization::WeightsReader reader( fixture );
        const QwenConfig network_config =
            QwenBf16::configFromMetadata( reader.getWeightsMetadata() );

        using QwenPacked = QwenTransformer<DeviceType::Cuda, TensorDataType::BF16,
            QwenPrecisionPlan, Mila::Dnn::Quant::KvCache::NoKvCompression>;

        QwenPacked network( "qwen", network_config, Device::Cuda( 0 ) );
        network.build( BuildContext( shape_t{ 1, 512 }, RuntimeMode::Inference, false ).withPrefillSize( 512 ) );

        const double mib = 1024.0 * 1024;

        for ( const auto& layer : network.getComponents() )
        {
            const MemoryStats layer_stats = layer->getMemoryStats();

            if ( layer_stats.device_state_bytes < 1024 * 1024 )
            {
                continue;
            }

            // The block's own prediction for itself, against what it actually holds. Agreement
            // puts the mis-sizing at the transformer level; disagreement puts it inside the
            // block's getRequiredMemory.
            MemoryStats layer_predicted;

            try
            {
                layer_predicted = layer->getRequiredMemory(
                    BuildContext( shape_t{ 1, 512, network_config.getModelDim() },
                        RuntimeMode::Inference, false )
                    .withAllocationGranularity( allocationGranularity( layer->getDeviceId() ) ) );
            }
            catch ( const std::exception& e )
            {
                std::cout << "      (self-prediction threw: " << e.what() << ")\n";
            }

            std::cout << std::format(
                "\n  {} -- state {:.1f} MiB actual, {:.1f} MiB self-predicted\n",
                layer->getName(), layer_stats.device_state_bytes / mib,
                layer_predicted.device_state_bytes / mib );

            const auto* composite =
                dynamic_cast<const CompositeComponent<DeviceType::Cuda, TensorDataType::BF16>*>(
                    layer.get() );

            if ( composite == nullptr )
            {
                continue;
            }

            for ( const auto& child : composite->getComponents() )
            {
                const MemoryStats child_stats = child->getMemoryStats();

                if ( child_stats.device_state_bytes >= 1024 * 1024 )
                {
                    std::cout << std::format( "      {:<44} {:>8.1f} MiB\n",
                        child->getName(), child_stats.device_state_bytes / mib );
                }
            }
        }

        std::cout << std::flush;
    }

    // ====================================================================
    // How much of PREFILL the DeltaNet recurrence actually is.
    //   MilaTests --gtest_also_run_disabled_tests
    //       --gtest_filter=QwenPackedArtifactTests.DISABLED_PrefillShareOfTheDeltaNetMixer
    //
    // Section 8 item 5 says the 27B is not shippable at prefill without the chunked
    // (UT-transform) kernel, and the Phase 5 breakdown says prefill owns 68% of a scoring
    // run. Neither of those measures what the RECURRENCE costs INSIDE prefill, which is the
    // only figure a chunked kernel could remove.
    //
    // The mixer's own cost comes from GatedDeltaRulePublishedGeometryTests'
    // DISABLED_ChunkedAgainstRecurrentAtPublishedGeometry, which times one mixer alone at the
    // published geometry with no projections and no weights. Run the two together on ONE
    // card: a figure recorded from another run is not a baseline.
    //
    // The 4-layer fixture carries the same 3 linear : 1 full interleave the 64-layer stack
    // does, so the SHARE it reports carries to the full model even though its absolute rate
    // does not. Timed by SUBTRACTION between two prompt lengths, so the load, the single
    // decode step and lm_head all cancel.
    // ====================================================================
    TEST_F( QwenPackedArtifactTests, DISABLED_PrefillShareOfTheDeltaNetMixer )
    {
        // Measured by the sibling test named above, same card, same build. Stated rather
        // than imported because the two tests share no fixture; re-measure both together.
        constexpr double kMixerMicrosecondsPerTokenPerLayer = 4.5;
        constexpr int kDeltaNetLayersOfFour = 3;

        const fs::path fixture =
            fs::path( TEST_DATA_DIR ) / "models" / "qwen" / "qwen38_27b_l4_2p9bit.safetensors";

        if ( !fs::exists( fixture ) )
        {
            GTEST_SKIP() << "Packed 4-layer fixture not present at: " << fixture.string();
        }

        constexpr dim_t kContextLength = 1152;
        constexpr dim_t kLongPrompt = 1024;
        constexpr dim_t kShortPrompt = 64;

        QwenModelConfig model_config( kContextLength );
        model_config.withPrecisionPlan();

        auto model = QwenBf16::load( fixture, model_config );

        auto promptOf = [] ( dim_t length )
            {
                std::vector<int32_t> prompt;
                prompt.reserve( static_cast<size_t>( length ) );

                for ( dim_t i = 0; i < length; ++i )
                {
                    prompt.push_back( static_cast<int32_t>( 1000 + (i * 37) % 4096 ) );
                }

                return prompt;
            };

        auto timePrefill = [&]( const std::vector<int32_t>& prompt ) -> double
            {
                GenerateParams params;
                params.max_new_tokens = 1;
                params.sampling.temperature = 0.0f;

                const auto start = std::chrono::steady_clock::now();

                const GenerateStatus status = model->generate( prompt, []( int32_t ) {}, params, std::stop_token{} ).status;

                // One new token either way, so the prompt was prefilled whether or not that token stopped the run.
                EXPECT_TRUE( status == GenerateStatus::MaxNewTokensReached || status == GenerateStatus::Success );

                return std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - start ).count();
            };

        const std::vector<int32_t> long_prompt = promptOf( kLongPrompt );
        const std::vector<int32_t> short_prompt = promptOf( kShortPrompt );

        // Warm: the first pass pays lazy cuBLASLt plan selection and first-touch paging.
        timePrefill( long_prompt );

        const double long_seconds = timePrefill( long_prompt );
        const double short_seconds = timePrefill( short_prompt );

        const double per_token_microseconds = 1e6 * ( long_seconds - short_seconds )
            / static_cast<double>( kLongPrompt - kShortPrompt );

        const double mixer_microseconds =
            kMixerMicrosecondsPerTokenPerLayer * kDeltaNetLayersOfFour;

        std::cout << std::format(
            "\n  4-layer packed fixture (3 DeltaNet : 1 full attention), context {}\n"
            "  prefill: {:.1f} us/token for the whole 4-layer forward\n"
            "  of which the DeltaNet mixers: {:.1f} us/token ({} x {:.1f})\n"
            "\n"
            "  THE RECURRENCE IS {:.1f}% OF PREFILL.\n"
            "  A chunked kernel that cost NOTHING removes at most that much.\n",
            kContextLength, per_token_microseconds,
            mixer_microseconds, kDeltaNetLayersOfFour, kMixerMicrosecondsPerTokenPerLayer,
            100.0 * mixer_microseconds / per_token_microseconds ) << std::flush;

        EXPECT_GT( per_token_microseconds, mixer_microseconds )
            << "prefill cannot be cheaper than the mixers it contains -- one of the two "
               "measurements is not measuring what it says";
    }

    using Mila::Tests::Common::decodeSecondsPerToken;
    using Mila::Tests::Common::prefillSecondsPerToken;

    // Prefill rate on the FULL 64-layer artifact. DISABLED because it is a measurement:
    //   MilaTests --gtest_also_run_disabled_tests
    //       --gtest_filter=QwenPackedArtifactTests.DISABLED_PrefillRate
    //
    // The sibling above reports prefill on the 4-layer fixture, which carries the same 3:1
    // interleave and so carries SHARES faithfully -- but not rates. Sixteen times four layers
    // is not this model: the fixture is 1.2 GiB with nothing to evict and never walks down the
    // chunk ladder, where the full artifact is 8.69 GiB resident and its chunk is chosen
    // against what the KV cache leaves. A prefill tok/s for the 27B has to come from the 27B.
    //
    // Timed by SUBTRACTION between two prompt lengths at max_new_tokens = 1, so the 15 GiB
    // load, the single decode step and the head all cancel.
    TEST_F( QwenPackedArtifactTests, DISABLED_PrefillRate )
    {
        constexpr dim_t kContextLength = 4096;
        constexpr dim_t kLongPrompt = 2048;
        constexpr dim_t kShortPrompt = 128;

        QwenModelConfig model_config( kContextLength );
        model_config.withPrecisionPlan();

        auto model = QwenBf16::load( artifact_, model_config );

        const double per_token_seconds =
            prefillSecondsPerToken( model, kLongPrompt, kShortPrompt );

        std::cout << std::format(
            "\n  packed 2.82-bit 27B, 64 layers, context {}, prompts {} vs {}\n"
            "  PREFILL: {:.2f} ms/token, {:.0f} tok/s\n",
            kContextLength, kLongPrompt, kShortPrompt,
            per_token_seconds * 1000.0, 1.0 / per_token_seconds ) << std::flush;

        EXPECT_GT( per_token_seconds, 0.0 );
    }

    // ====================================================================
    // The SAME two rates on the FP4 arm, which is a different card as well as a different
    // bit width -- 12.31 GiB of weights does not fit the 4070, so this pair must run on the
    // 16 GiB 5060 Ti and the comparison against the packed arm CONFOUNDS bits with
    // architecture. That is not a flaw to be corrected here: the two are different
    // DEPLOYMENTS, and which one a user should run is the question being asked. It only
    // means neither number may be quoted as the cost of a bit width.
    //
    // PIN THE CARD BY UUID -- CUDA's device 0 is the 4070 on this rig, and 12.31 GiB aborts
    // there in two seconds with no diagnostic:
    //   set CUDA_VISIBLE_DEVICES=GPU-9a81c7d1-9db2-16b3-c256-2f991ec2a22c
    //   MilaTests --gtest_also_run_disabled_tests
    //       --gtest_filter=QwenPackedArtifactTests.DISABLED_PrefillRateFp4Oracle
    //
    // The FP4 arm loads the 50.10 GiB BF16 blob and quantizes on the way in, so the load is
    // minutes rather than seconds. The subtraction cancels it either way.
    // ====================================================================
    TEST_F( QwenPackedArtifactTests, DISABLED_PrefillRateFp4Oracle )
    {
        constexpr dim_t kContextLength = 4096;
        constexpr dim_t kLongPrompt = 2048;
        constexpr dim_t kShortPrompt = 128;

        const fs::path reference_blob =
            fs::path( TEST_DATA_DIR ) / "models" / "qwen" / "qwen38_27b_bf16.bin";

        if ( !fs::exists( reference_blob ) )
        {
            GTEST_SKIP() << "Reference BF16 blob not present at: " << reference_blob.string();
        }

        QwenModelConfig model_config( kContextLength );
        model_config.withWeightQuantization( WeightQuantization::FP4 );

        auto model = QwenBf16::load( reference_blob, model_config );

        const double per_token_seconds =
            prefillSecondsPerToken( model, kLongPrompt, kShortPrompt );

        std::cout << std::format(
            "\n  FP4 oracle 27B (4.125 bits), 64 layers, context {}, prompts {} vs {}\n"
            "  PREFILL: {:.2f} ms/token, {:.0f} tok/s\n",
            kContextLength, kLongPrompt, kShortPrompt,
            per_token_seconds * 1000.0, 1.0 / per_token_seconds ) << std::flush;

        EXPECT_GT( per_token_seconds, 0.0 );
    }

    TEST_F( QwenPackedArtifactTests, DISABLED_DecodeRateFp4Oracle )
    {
        constexpr dim_t kContextLength = 512;
        constexpr int kShort = 8;
        constexpr int kLong = 72;

        const fs::path reference_blob =
            fs::path( TEST_DATA_DIR ) / "models" / "qwen" / "qwen38_27b_bf16.bin";

        if ( !fs::exists( reference_blob ) )
        {
            GTEST_SKIP() << "Reference BF16 blob not present at: " << reference_blob.string();
        }

        QwenModelConfig model_config( kContextLength );
        model_config.withWeightQuantization( WeightQuantization::FP4 );

        auto model = QwenBf16::load( reference_blob, model_config );

        const std::vector<int32_t> prompt{ 760, 6511, 314, 9338, 369 };
        const double per_token = decodeSecondsPerToken( model, prompt, kLong, kShort );

        // 12.31 GiB against the packed arm's 8.69: decode reads every weight once per token,
        // so the bit width sets the floor and the card's bandwidth sets the rate.
        const double weight_gib = 12.31;
        const double achieved_gb_per_second =
            ( weight_gib * 1024 * 1024 * 1024 ) / per_token / 1e9;

        std::cout << std::format(
            "\n  FP4 oracle 27B (4.125 bits), 64 layers, context {}\n"
            "  DECODE: {:.2f} ms/token, {:.1f} tok/s\n"
            "  implied weight bandwidth: {:.0f} GB/s (RTX 5060 Ti peak 448)\n",
            kContextLength, per_token * 1000.0, 1.0 / per_token,
            achieved_gb_per_second ) << std::flush;

        EXPECT_GT( per_token, 0.0 );
    }

    // Decode cost per LAYER, on a model small enough to be genuinely VRAM-resident.
    //
    // The control for the full artifact's rate. The 4-layer packed fixture runs the same
    // kernels on the same policies at ~1.2 GiB resident, where nothing can be evicted.
    //
    // If per-layer cost matches between the two, the GEMVs are simply slow. If the full
    // model is several times worse per layer, its weights are not resident and the rate is
    // measuring PCIe. Nothing else in the two runs differs.
    //
    // That is how the residency defect was found and it is what settled it: the full model
    // read 4.7 tok/s against this control's 18.9, and once the DeltaNet activations were
    // pooled it reads 33.7. The extrapolation below UNDERSTATES for a known reason -- it
    // charges each of these four layers a share of lm_head and then multiplies it back
    // sixteenfold -- so the full model coming in faster than the control is expected.
    //   MilaTests --gtest_also_run_disabled_tests
    //       --gtest_filter=QwenPackedArtifactTests.DISABLED_DecodeRatePerLayer
    TEST_F( QwenPackedArtifactTests, DISABLED_DecodeRatePerLayer )
    {
        const fs::path fixture =
            fs::path( TEST_DATA_DIR ) / "models" / "qwen" / "qwen38_27b_l4_2p9bit.safetensors";

        if ( !fs::exists( fixture ) )
        {
            GTEST_SKIP() << "Packed 4-layer fixture not present at: " << fixture.string();
        }

        QwenModelConfig model_config( 512 );
        model_config.withPrecisionPlan();

        auto model = QwenBf16::load( fixture, model_config );

        size_t free_bytes = 0;
        size_t total_bytes = 0;
        cudaMemGetInfo( &free_bytes, &total_bytes );

        const std::vector<int32_t> prompt{ 760, 6511, 314, 9338, 369 };

        auto timeGeneration = [&]( int tokens ) -> double
            {
                std::vector<int32_t> produced;

                GenerateParams params;
                params.max_new_tokens = tokens;
                params.sampling.temperature = 0.0f;

                const auto start = std::chrono::steady_clock::now();

                const GenerateStatus status = model->generate(
                    prompt,
                    [&]( int32_t token ) { produced.push_back( token ); },
                    params,
                    std::stop_token{} ).status;

                // A run that stopped early timed fewer tokens than the subtraction below assumes.
                EXPECT_EQ( status, GenerateStatus::MaxNewTokensReached );

                return std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - start ).count();
            };

        timeGeneration( 8 );

        constexpr int kShort = 8;
        constexpr int kLong = 72;

        const double per_token =
            ( timeGeneration( kLong ) - timeGeneration( kShort ) ) / ( kLong - kShort );

        // lm_head runs once per token regardless of depth, so it is NOT divided out; the
        // comparison is deliberately crude, because the effect being tested for is 5x.
        const int layers = static_cast<int>( model->getNetworkConfig().getNumLayers() );

        std::cout << std::format(
            "  4-layer packed: {:.2f} ms/token over {} layers, {:.2f} ms/layer\n"
            "  {:.2f} GiB still free after load\n"
            "  extrapolated to 64 layers: {:.0f} ms/token, {:.1f} tok/s (understates -- see above)\n"
            "  measured on the 64-layer model: 29.7 ms/token, 33.7 tok/s\n",
            per_token * 1000.0, layers, per_token * 1000.0 / layers,
            free_bytes / ( 1024.0 * 1024 * 1024 ),
            per_token * 1000.0 / layers * 64, 1.0 / ( per_token / layers * 64 ) )
            << std::flush;

        EXPECT_GT( per_token, 0.0 );
    }

    // Decode rate on the packed model. DISABLED because it is a measurement:
    //   MilaTests --gtest_also_run_disabled_tests
    //       --gtest_filter=QwenPackedArtifactTests.DISABLED_DecodeRate
    //
    // Timed by SUBTRACTION between two generation lengths rather than by timing one run.
    // A single run's wall clock is dominated by the 15 GiB load and then by prefill, and
    // both cancel exactly when the same prompt is generated twice at different lengths --
    // leaving the marginal cost of a decode step, which is the number Section 5 predicts.
    //
    // This is the first DRAM-resident measurement of these kernels. Every codebook figure
    // recorded so far came off an L2-resident benchmark at 3072x8192, which the spec is
    // explicit overstates what DRAM can sustain; here the model is 8.69 GiB and every
    // weight is read once per token, so there is nowhere for it to hide.
    TEST_F( QwenPackedArtifactTests, DISABLED_DecodeRate )
    {
        QwenModelConfig model_config( 512 );
        model_config.withPrecisionPlan();

        auto model = QwenBf16::load( artifact_, model_config );

        const std::vector<int32_t> prompt{ 760, 6511, 314, 9338, 369 };

        constexpr int kShort = 8;
        constexpr int kLong = 72;

        const double per_token = decodeSecondsPerToken( model, prompt, kLong, kShort );
        const double tokens_per_second = 1.0 / per_token;

        // Section 5 derives its ceiling from bytes moved per token, so the achieved
        // bandwidth is the figure that says whether decode is bandwidth-bound at all --
        // and the spec's open question is precisely that these kernels are not.
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        cudaMemGetInfo( &free_bytes, &total_bytes );

        const double weight_gib = 8.69;
        const double achieved_gb_per_second = ( weight_gib * 1024 * 1024 * 1024 )
                                              / per_token / 1e9;

        std::cout << std::format(
            "  prefill+load cancelled by subtraction ({} vs {} tokens)\n"
            "  decode: {:.2f} ms/token, {:.1f} tok/s\n"
            "  implied weight bandwidth: {:.0f} GB/s "
            "(RTX 4070 peak 504, Section 5 ceiling 47 tok/s)\n",
            kShort, kLong, per_token * 1000.0, tokens_per_second,
            achieved_gb_per_second ) << std::flush;

        EXPECT_GT( tokens_per_second, 0.0 );
    }

    // ====================================================================
    // Coherence
    //
    // Every other test here checks that generated ids are inside the vocabulary, which
    // catches NaN logits and index errors and NOTHING ELSE -- a 2.82-bit model emitting
    // plausible garbage passes all of them. These two read the actual text.
    // ====================================================================

    // The strongest single assertion available, because it ties to a number already of
    // record: on "The capital of France is", Phase 4 measured the HF reference AND Mila at
    // BF16 both choosing 11751 = " Paris", through all 64 layers on real weights. If the
    // packed 2.82-bit build still chooses it, quantization did not destroy the model --
    // and if it does not, that is the first thing anyone would want to know.
    TEST_F( QwenPackedArtifactTests, PackedModel_StillAnswersParis )
    {
        const fs::path tokenizer_path =
            fs::path( TEST_DATA_DIR ) / "models" / "qwen" / "qwen38_tokenizer.bin";

        if ( !fs::exists( tokenizer_path ) )
        {
            GTEST_SKIP() << "Qwen tokenizer not present at: " << tokenizer_path.string();
        }

        std::shared_ptr<Mila::Data::BpeTokenizer> tokenizer =
            Mila::Data::BpeTokenizer::loadQwen( tokenizer_path );

        const auto encoded = tokenizer->encode( "The capital of France is" );
        std::vector<int32_t> prompt;

        for ( const auto id : encoded )
        {
            prompt.push_back( static_cast<int32_t>( id ) );
        }

        QwenModelConfig model_config( 512 );
        model_config.withPrecisionPlan();

        auto model = QwenBf16::load( artifact_, model_config );

        std::vector<int32_t> produced;

        GenerateParams params;
        params.max_new_tokens = 24;
        params.sampling.temperature = 0.0f;

        const GenerateStatus status = model->generate(
            prompt,
            [&]( int32_t token ) { produced.push_back( token ); },
            params,
            std::stop_token{} ).status;

        ASSERT_FALSE( produced.empty() );

        std::cout << "  prompt:     \"The capital of France is\"\n"
                  << "  completion: \"" << tokenizer->decode( produced ) << "\"\n"
                  << "  status:     " << to_string( status ) << std::endl;

        // 11751 = " Paris". The assertion is on the FIRST token, which is the one the
        // Phase 4 parity gate measured; what follows it is read above, not asserted.
        const std::vector<int32_t> first_only{ produced.front() };

        EXPECT_EQ( produced.front(), 11751 )
            << "first token decoded as \"" << tokenizer->decode( first_only ) << "\"";
    }

    // A longer, open-ended completion, printed for a human read. No assertion beyond
    // non-degeneracy: whether prose is good is not a thing a test can decide, but a model
    // that has collapsed into a repetition loop is, and that is the failure mode Phase 0
    // saw at these bit widths before compensation was added.
    TEST_F( QwenPackedArtifactTests, PackedModel_ProducesNonDegenerateProse )
    {
        const fs::path tokenizer_path =
            fs::path( TEST_DATA_DIR ) / "models" / "qwen" / "qwen38_tokenizer.bin";

        if ( !fs::exists( tokenizer_path ) )
        {
            GTEST_SKIP() << "Qwen tokenizer not present at: " << tokenizer_path.string();
        }

        std::shared_ptr<Mila::Data::BpeTokenizer> tokenizer =
            Mila::Data::BpeTokenizer::loadQwen( tokenizer_path );

        const auto encoded = tokenizer->encode(
            "A gardener explains why compost matters:" );
        std::vector<int32_t> prompt;

        for ( const auto id : encoded )
        {
            prompt.push_back( static_cast<int32_t>( id ) );
        }

        QwenModelConfig model_config( 512 );
        model_config.withPrecisionPlan();

        auto model = QwenBf16::load( artifact_, model_config );

        std::vector<int32_t> produced;

        GenerateParams params;
        params.max_new_tokens = 64;
        params.sampling.temperature = 0.0f;

        const GenerateStatus status = model->generate(
            prompt,
            [&]( int32_t token ) { produced.push_back( token ); },
            params,
            std::stop_token{} ).status;

        ASSERT_FALSE( produced.empty() );

        std::cout << "  prompt:     \"A gardener explains why compost matters:\"\n"
                  << "  completion: \"" << tokenizer->decode( produced ) << "\"\n"
                  << "  status:     " << to_string( status ) << std::endl;

        // Degeneracy check: a greedy run that emits one token over and over has collapsed.
        // Counted rather than eyeballed so it fails in CI as well as on a reading.
        const size_t distinct =
            std::set<int32_t>( produced.begin(), produced.end() ).size();

        EXPECT_GT( distinct, produced.size() / 4 )
            << "only " << distinct << " distinct tokens in " << produced.size()
            << " -- the model has collapsed into a repetition loop";
    }

    // The whole claim, end to end: 27B on a 12 GiB card, generating.
    //
    // Context 4096, where this once ran at 512 because the load died at 2048. That limit was an
    // unmodelled residual of ~0.9 GiB, since accounted for: driver rounding is predicted
    // (MemoryFootprint.md 11.8), the rest is the display card's video memory budget (11.5), and
    // the prefill chunk now follows free memory. The cb2-3 scratch reservation case loaded and
    // generated at 4096 on the RTX 4070 with the desktop running.
    TEST_F( QwenPackedArtifactTests, Generation_RunsAndStaysInsideTheVocabulary )
    {
        QwenModelConfig model_config( 4096 );
        model_config.withPrecisionPlan();

        size_t free_before = 0;
        size_t total_bytes = 0;
        cudaMemGetInfo( &free_before, &total_bytes );

        std::cout << "  before load: " << ( free_before / ( 1024.0 * 1024 * 1024 ) )
                  << " GiB free" << std::endl;

        auto model = QwenBf16::load( artifact_, model_config );

        size_t free_after = 0;
        cudaMemGetInfo( &free_after, &total_bytes );

        // What the load actually took, against what getDeploymentFootprint predicted. The
        // two are not expected to match exactly -- the CUDA context, the cuBLASLt workspace
        // and per-allocation rounding are outside the model's own accounting -- but the gap
        // is the number a deployment decision rests on, so it is printed rather than assumed.
        std::cout << "  load consumed "
                  << ( ( free_before - free_after ) / ( 1024.0 * 1024 * 1024 ) )
                  << " GiB device, " << ( free_after / ( 1024.0 * 1024 * 1024 ) )
                  << " GiB still free" << std::endl;

        const std::vector<int32_t> prompt{ 760, 6511, 314, 9338, 369 };
        std::vector<int32_t> produced;

        GenerateParams params;
        params.max_new_tokens = 8;
        params.sampling.temperature = 0.0f;

        const GenerateStatus status = model->generate(
            prompt,
            [&]( int32_t token ) { produced.push_back( token ); },
            params,
            std::stop_token{} ).status;

        // Eight new tokens from a five-token prompt at 4096 context: the run ends either by
        // reaching the cap or on a stop token. ContextOverflow here would mean the bound
        // arithmetic is wrong, which is the one outcome that would not be visible in the
        // tokens themselves.
        EXPECT_NE( status, GenerateStatus::ContextOverflow );
        EXPECT_FALSE( produced.empty() );

        const int32_t vocabulary_size =
            static_cast<int32_t>( model->getNetworkConfig().getVocabSize() );

        for ( const int32_t token : produced )
        {
            EXPECT_GE( token, 0 );
            EXPECT_LT( token, vocabulary_size );
        }
    }

    // ====================================================================
    // Corpus perplexity -- the Phase 5 quality gate (Qwen3.8.md section 8, item 9)
    //
    // Perplexity is only comparable between runs that used the SAME protocol, so this one
    // states its own and the printed line repeats it. The protocol here:
    //
    //   - the corpus is tokenized once, as one stream;
    //   - the stream is cut into NON-OVERLAPPING segments of the deployment context length;
    //   - each segment is scored independently, from a cold cache and a zeroed recurrent
    //     state, and the log-probabilities are summed across segments;
    //   - the first token of each segment scores nothing, having no context, so a segment of
    //     N tokens contributes N-1 positions;
    //   - perplexity is exp( -total / positions ).
    //
    // Non-overlapping segments are the cheap protocol, not the flattering one: every segment
    // spends its early positions predicting from almost no context, which a sliding window
    // would avoid. It reads slightly worse than a sliding-window number on the same text and
    // is what both arms of a quantization comparison must use.
    // ====================================================================

    // A measurement, so DISABLED:
    //   MilaTests --gtest_also_run_disabled_tests
    //       --gtest_filter=QwenPackedArtifactTests.DISABLED_CorpusPerplexity
    TEST_F( QwenPackedArtifactTests, DISABLED_CorpusPerplexity )
    {
        // Cost is linear in scored positions: the head runs once per token and the reduction
        // is on the host, together about 190 positions/s. 16K tokens is ~90 seconds and is
        // far more than enough to separate two quantizations, whose perplexities differ by
        // percent. The whole wikitext-2 test split is ~300K tokens, so a full-corpus number
        // is ~26 minutes at this rate -- worth it for a published figure, not for iteration.
        constexpr dim_t kTokenBudget = 16384;
        constexpr dim_t kContextLength = 1024;

        // 64 rows per head pass. This was 1 until the W4A8-FP8 prefill path learned to
        // stripe its weight expansion: unstriped it asked for 1212.5 MiB of staging for the
        // head whatever the row count, which did not fit beside the model and aborted.
        constexpr dim_t kWindow = 64;

        fs::path corpus_path;
        const std::vector<int32_t> tokens = loadCorpusTokens( kTokenBudget, kContextLength, corpus_path );

        if ( tokens.empty() )
        {
            GTEST_SKIP() << "No corpus or tokenizer available";
        }

        const ArmResult result = scoreCorpus<QwenPrecisionPlan>( artifact_, kWindow, tokens, kContextLength );

        reportArm( "Section 5 plan, 2.82 bits", corpus_path, kContextLength, kWindow, result );

        EXPECT_GT( result.perplexity, 1.0 );
    }

    // The other arm of the gate. DISABLED, and slower than the one above: it reads the
    // 50 GiB reference blob and quantizes on the way in.
    //   MilaTests --gtest_also_run_disabled_tests
    //       --gtest_filter=QwenPackedArtifactTests.DISABLED_CorpusPerplexityFp4Oracle
    //
    // Uniform FP4 over the same weights -- 4.125 bits everywhere the plan quantizes, 12.31
    // GiB, which needs the 16 GiB card. Section 5's exit criterion is the RATIO of this to
    // the packed number, so the two must be read together and under one protocol: same
    // corpus, same segment length, same head width. Only the allocation differs.
    //
    // RUN BOTH ARMS ON ONE CARD, pinned by UUID. CUDA's device 0 is NOT nvidia-smi's: this
    // rig reports the 5060 Ti at nvidia-smi index 0 while CUDA orders the 4070 first, so the
    // default DeviceId{ Cuda, 0 } lands on the 12 GiB card and 12.31 GiB of weights aborts
    // there. Set CUDA_VISIBLE_DEVICES to the 16 GiB card's UUID. The two cards also disagree
    // in the last digits -- the packed arm measured 7.506 unpinned and 7.513 on the 5060 Ti,
    // which is float non-associativity between architectures, not a defect -- so a ratio
    // built from two different cards is not a measurement.
    TEST_F( QwenPackedArtifactTests, DISABLED_CorpusPerplexityFp4Oracle )
    {
        constexpr dim_t kTokenBudget = 16384;
        constexpr dim_t kContextLength = 1024;
        constexpr dim_t kWindow = 1;

        const fs::path reference_blob =
            fs::path( TEST_DATA_DIR ) / "models" / "qwen" / "qwen38_27b_bf16.bin";

        if ( !fs::exists( reference_blob ) )
        {
            GTEST_SKIP() << "Reference BF16 blob not present at: " << reference_blob.string();
        }

        fs::path corpus_path;
        const std::vector<int32_t> tokens = loadCorpusTokens( kTokenBudget, kContextLength, corpus_path );

        if ( tokens.empty() )
        {
            GTEST_SKIP() << "No corpus or tokenizer available";
        }

        const ArmResult result = scoreCorpus<QwenOraclePrecisionPlan>( reference_blob, kWindow, tokens, kContextLength );

        reportArm( "FP4 oracle, 4.125 bits", corpus_path, kContextLength, kWindow, result );

        EXPECT_GT( result.perplexity, 1.0 );
    }

    // ====================================================================
    // The gate itself: both arms, three context lengths.
    //   MilaTests --gtest_also_run_disabled_tests
    //       --gtest_filter=QwenPackedArtifactTests.DISABLED_QualityGateAcrossContextLengths
    //
    // A ratio at one segment length is not the claim the model makes. 48 of the 64 layers
    // carry a recurrent state, which is where quantization error compounds ALONG a sequence
    // rather than across parameters, so a gap measured at 1024 tokens says nothing about the
    // 16K context this model is sold on. This sweep is what separates "the allocation is
    // sound" from "the allocation is sound at the length we happened to measure".
    //
    // Each cell is its own deployment: the context length sizes the KV cache and the prefill
    // chunk, so scoring 4K segments inside a 16K build would measure a deployment nobody
    // runs. Six loads, and they are cheap against the scoring.
    //
    // PIN THE CARD. Both arms must share one GPU (see the note above), and the oracle needs
    // the 16 GiB one -- 12.31 GiB of weights plus a 16K KV cache is close to its ceiling, so
    // the last row is the one that may not fit. Rows print as they complete, ascending, so a
    // failure at 16K still leaves 4K and 8K on the record.
    // ====================================================================
    TEST_F( QwenPackedArtifactTests, DISABLED_QualityGateAcrossContextLengths )
    {
        // Above every segment length, so each row scores the same span of the same corpus
        // and only the segmentation differs.
        constexpr dim_t kTokenBudget = 32768;
        constexpr dim_t kWindow = 1;
        constexpr dim_t kSegmentLengths[] = { 4096, 8192, 16384 };

        const fs::path reference_blob =
            fs::path( TEST_DATA_DIR ) / "models" / "qwen" / "qwen38_27b_bf16.bin";

        if ( !fs::exists( reference_blob ) )
        {
            GTEST_SKIP() << "Reference BF16 blob not present at: " << reference_blob.string();
        }

        std::cout << "\n  context | oracle 4.125b | plan 2.82b | ratio | positions\n"
                  << "  --------+---------------+------------+-------+----------\n" << std::flush;

        for ( const dim_t context_length : kSegmentLengths )
        {
            fs::path corpus_path;
            const std::vector<int32_t> tokens =
                loadCorpusTokens( kTokenBudget, context_length, corpus_path );

            if ( tokens.empty() )
            {
                GTEST_SKIP() << "No corpus or tokenizer available";
            }

            const ArmResult oracle =
                scoreCorpus<QwenOraclePrecisionPlan>( reference_blob, kWindow, tokens, context_length );

            const ArmResult packed = scoreCorpus<QwenPrecisionPlan>( artifact_, kWindow, tokens, context_length );

            ASSERT_GT( oracle.scored_positions, 0 );
            ASSERT_GT( packed.scored_positions, 0 );
            ASSERT_EQ( oracle.scored_positions, packed.scored_positions )
                << "the two arms scored different positions, so the ratio compares nothing";

            std::cout << std::format(
                "  {:>7} | {:>13.3f} | {:>10.3f} | {:>5.3f} | {:>9}\n",
                context_length, oracle.perplexity, packed.perplexity,
                packed.perplexity / oracle.perplexity, packed.scored_positions ) << std::flush;

            EXPECT_GT( packed.perplexity, oracle.perplexity )
                << "fewer bits scoring BETTER is a defect in the measurement, not a result";
        }
    }

    // ====================================================================
    // Served text: each conversation scored alone, from its own start, both arms.
    //   MILA_QWEN_CONVERSATIONS=<held-out file> MilaTests --gtest_also_run_disabled_tests
    //       --gtest_filter=QwenPackedArtifactTests.DISABLED_QualityOnConversations
    //
    // The file is what Tools/Quantization/calibration_text.py --held-out-tool or --held-out-chat writes:
    // conversations the calibration text never held, rendered through the chat template, separated by 0x1E.
    // Laid end to end, the same conversations score worse the more of them precede (Untriaged.md), so each is
    // its own sequence here. Reports the ratio and gates nothing; MILA_QWEN_PACKED_ARTIFACT picks the build.
    // ====================================================================
    TEST_F( QwenPackedArtifactTests, DISABLED_QualityOnConversations )
    {
        constexpr dim_t kWindow = 1;
        constexpr dim_t kContextLength = 8192;

        const char* const conversations_path = std::getenv( "MILA_QWEN_CONVERSATIONS" );
        const fs::path tokenizer_path = fs::path( TEST_DATA_DIR ) / "models" / "qwen" / "qwen38_tokenizer.bin";
        const fs::path reference_blob = fs::path( TEST_DATA_DIR ) / "models" / "qwen" / "qwen38_27b_bf16.bin";

        if ( conversations_path == nullptr || !fs::exists( conversations_path ) )
        {
            GTEST_SKIP() << "MILA_QWEN_CONVERSATIONS names no held-out conversation file";
        }

        if ( !fs::exists( tokenizer_path ) || !fs::exists( reference_blob ) )
        {
            GTEST_SKIP() << "Qwen tokenizer or reference BF16 blob not present";
        }

        std::FILE* file = std::fopen( conversations_path, "rb" );
        ASSERT_NE( file, nullptr );

        std::string text( static_cast<size_t>( fs::file_size( conversations_path ) ), '\0' );
        text.resize( std::fread( text.data(), 1, text.size(), file ) );
        std::fclose( file );

        auto tokenizer = Mila::Data::BpeTokenizer::loadQwen( tokenizer_path );
        std::vector<std::vector<int32_t>> conversations;
        size_t too_long = 0;
        size_t begin = 0;

        while ( begin < text.size() )
        {
            const size_t end = std::min( text.find( '\x1e', begin ), text.size() );
            std::vector<int32_t> tokens = tokenizer->encode( text.substr( begin, end - begin ) );
            begin = end + 1;

            if ( tokens.size() > static_cast<size_t>( kContextLength ) )
            {
                ++too_long;
            }
            else if ( tokens.size() >= 2 )
            {
                conversations.push_back( std::move( tokens ) );
            }
        }

        ASSERT_FALSE( conversations.empty() );

        const ArmResult oracle =
            scoreSequences<QwenOraclePrecisionPlan>( reference_blob, kWindow, conversations, kContextLength );
        const ArmResult packed = scoreSequences<QwenPrecisionPlan>( artifact_, kWindow, conversations, kContextLength );

        ASSERT_EQ( oracle.scored_positions, packed.scored_positions );

        std::cout << std::format(
            "\n  {}: {} conversations ({} longer than {} left out)\n"
            "  oracle 4.125b {:.3f} | plan 2.82b {:.3f} | ratio {:.3f} | {} positions\n",
            fs::path( conversations_path ).filename().string(), conversations.size(), too_long, kContextLength,
            oracle.perplexity, packed.perplexity, packed.perplexity / oracle.perplexity,
            packed.scored_positions ) << std::flush;

        EXPECT_GT( packed.perplexity, oracle.perplexity )
            << "fewer bits scoring BETTER is a defect in the measurement, not a result";
    }

    // ====================================================================
    // Served text against the BF16 reference: KL and top-1 at every position, one build.
    //   MILA_QWEN_REFERENCE_TOPK=<file> MILA_QWEN_BUILD=fp4|packed|fp4-cb3 MilaTests --gtest_also_run_disabled_tests
    //       --gtest_filter=QwenPackedArtifactTests.DISABLED_DivergenceOnConversations
    //
    // The file is Tools/Converters/Qwen/qwen38_BF16/hf_qwen_conversation_loss.py --top-k-output: HuggingFace
    // BF16 on held-out conversations, layer-streamed. Perplexity cannot rank the builds on this text -- the
    // original scores it worse than FP4 (Qwen3.8.md, "On served text, perplexity does not rank the builds") --
    // so each is judged by how far its distribution sits from the original's. fp4 quantizes the BF16 blob at load;
    // packed is the 2.82-bit build and fp4-cb3 the FP4 one with three-bit codebook roles, MILA_QWEN_PACKED_ARTIFACT
    // naming the file for either (fp4-cb3 has no default). MILA_QWEN_MAX_CONVERSATIONS
    // bounds the run, one decode a position. Reports and gates nothing.
    // ====================================================================
    TEST_F( QwenPackedArtifactTests, DISABLED_DivergenceOnConversations )
    {
        constexpr dim_t kContextLength = 8192;

        const char* const reference_path = std::getenv( "MILA_QWEN_REFERENCE_TOPK" );
        const char* const build = std::getenv( "MILA_QWEN_BUILD" );
        const char* const limit = std::getenv( "MILA_QWEN_MAX_CONVERSATIONS" );
        const fs::path reference_blob = fs::path( TEST_DATA_DIR ) / "models" / "qwen" / "qwen38_27b_bf16.bin";

        if ( reference_path == nullptr || build == nullptr )
        {
            GTEST_SKIP() << "MILA_QWEN_REFERENCE_TOPK and MILA_QWEN_BUILD (fp4, packed or fp4-cb3) are both needed";
        }

        const ReferenceTopK reference = readReferenceTopK( reference_path );
        ASSERT_FALSE( reference.tokens.empty() ) << "no reference read from " << reference_path;

        size_t conversations = reference.tokens.size();

        if ( limit != nullptr )
        {
            conversations = std::min( conversations, static_cast<size_t>( std::stoul( limit ) ) );
        }

        for ( size_t c = 0; c < conversations; ++c )
        {
            ASSERT_LE( reference.tokens[ c ].size(), static_cast<size_t>( kContextLength ) );
        }

        ReferenceDivergence result;
        const std::string_view build_name( build );

        if ( build_name == "fp4" )
        {
            ASSERT_TRUE( fs::exists( reference_blob ) ) << reference_blob.string();
            result = divergenceAgainstReference<QwenOraclePrecisionPlan>( reference_blob, reference, conversations, kContextLength );
        }
        else if ( build_name == "fp4-cb3" )
        {
            ASSERT_NE( std::getenv( "MILA_QWEN_PACKED_ARTIFACT" ), nullptr ) << "fp4-cb3 reads MILA_QWEN_PACKED_ARTIFACT";
            result = divergenceAgainstReference<QwenFp4Codebook3PrecisionPlan>( artifact_, reference, conversations,
                kContextLength );
        }
        else
        {
            ASSERT_EQ( build_name, "packed" ) << "MILA_QWEN_BUILD is fp4, packed or fp4-cb3";
            result = divergenceAgainstReference<QwenPrecisionPlan>( artifact_, reference, conversations, kContextLength );
        }

        std::cout << std::format(
            "\n  {} against BF16, {}: {} conversations, {} positions, {:.0f} s\n"
            "  mean KL {:.4f} nats | top-1 agreement {:.4f} | perplexity {:.3f}\n",
            build_name == "fp4" ? "fp4" : fs::path( artifact_ ).filename().string(),
            fs::path( reference_path ).filename().string(), conversations, result.positions,
            result.elapsed_seconds, result.mean_kl, result.top1_agreement, result.perplexity ) << std::flush;

        for ( size_t band = 0; band < std::size( kPositionBandStarts ); ++band )
        {
            std::cout << std::format( "    from position {:>5}: KL {:.4f} | top-1 {:.4f} | {} positions\n",
                kPositionBandStarts[ band ], result.band_kl[ band ], result.band_top1[ band ],
                result.band_positions[ band ] );
        }

        EXPECT_GT( result.positions, 0 );
    }

    // ====================================================================
    // The same, against a llama-perplexity --kl-divergence base, so a GGUF build sits beside Mila's on one reference.
    //   MILA_QWEN_LLAMA_BASE=<file> MILA_QWEN_BUILD=fp4|packed MilaTests --gtest_also_run_disabled_tests
    //       --gtest_filter=QwenPackedArtifactTests.DISABLED_DivergenceAgainstLlamaBase
    //
    // The base is hf_qwen_conversation_loss.py --llama-kl-base: HuggingFace BF16, conversations laid end to end in
    // chunks that open with <|endoftext|>. `llama-perplexity -m <gguf> --kl-divergence-base <file> --kl-divergence
    // -c <n_ctx>` scores a GGUF build against the same positions. Reports and gates nothing.
    // ====================================================================
    TEST_F( QwenPackedArtifactTests, DISABLED_DivergenceAgainstLlamaBase )
    {
        const char* const base_path = std::getenv( "MILA_QWEN_LLAMA_BASE" );
        const char* const build = std::getenv( "MILA_QWEN_BUILD" );
        const fs::path reference_blob = fs::path( TEST_DATA_DIR ) / "models" / "qwen" / "qwen38_27b_bf16.bin";

        if ( base_path == nullptr || build == nullptr )
        {
            GTEST_SKIP() << "MILA_QWEN_LLAMA_BASE and MILA_QWEN_BUILD (fp4 or packed) are both needed";
        }

        const std::string_view build_name( build );
        ReferenceDivergence result;

        if ( build_name == "fp4" )
        {
            ASSERT_TRUE( fs::exists( reference_blob ) ) << reference_blob.string();
            result = divergenceAgainstLlamaBase<QwenOraclePrecisionPlan>( reference_blob, base_path );
        }
        else
        {
            ASSERT_EQ( build_name, "packed" ) << "MILA_QWEN_BUILD is fp4 or packed";
            result = divergenceAgainstLlamaBase<QwenPrecisionPlan>( artifact_, base_path );
        }

        ASSERT_GT( result.positions, 0 ) << "no positions read from " << base_path;

        std::cout << std::format(
            "\n  {} against {}: {} positions, {:.0f} s\n"
            "  mean KL {:.4f} nats | median {:.6f} | 99% {:.4f} | maximum {:.4f} | same top {:.4f} | perplexity {:.3f}\n",
            build_name == "fp4" ? "fp4" : artifact_.filename().string(), fs::path( base_path ).filename().string(),
            result.positions, result.elapsed_seconds, result.mean_kl, result.median_kl, result.percentile_99_kl,
            result.maximum_kl, result.top1_agreement, result.perplexity ) << std::flush;
    }

    // ====================================================================
    // Decode against prefill deep into a book, both builds (ContextProfile.md section 8, the FP4 build's loss arm).
    //   MilaTests --gtest_also_run_disabled_tests
    //       --gtest_filter=QwenPackedArtifactTests.DISABLED_DecodeAgainstPrefillAlongTheBook
    //
    // From 8K on, the FP4 build scores a PG-19 book worse with the whole book before it than with 1024 tokens of it;
    // the 2.82-bit build does not. FP4's prefill multiplies FP8 activations whose scale is shared across a chunk, its
    // decode BF16 activations; the 2.82-bit build is BF16 in both. After P tokens of the book turn the next 257 targets
    // are scored both ways -- decode one token at a time from a prefill of P, and the prefix of P + 257 less the prefix
    // of P -- at window 1, so both reach the same head. P = 2048 is the control. Reports and does not gate.
    // ====================================================================
    TEST_F( QwenPackedArtifactTests, DISABLED_DecodeAgainstPrefillAlongTheBook )
    {
        constexpr dim_t kSteps = 256;
        constexpr dim_t kContextLength = 16384;

        const fs::path tokenizer_path = fs::path( TEST_DATA_DIR ) / "models" / "qwen" / "qwen38_tokenizer.bin";
        const fs::path fp4_weights = fs::path( TEST_DATA_DIR ) / "models" / "qwen" / "qwen38_27b_fp4.safetensors";

        if ( !fs::exists( tokenizer_path ) || !fs::exists( fp4_weights )
            || !fs::exists( Measurement::pg19TestPath( TEST_DATA_DIR ) ) )
        {
            GTEST_SKIP() << "Needs the Qwen tokenizer, " << fp4_weights.string() << " and PG-19";
        }

        auto tokenizer = Mila::Data::BpeTokenizer::loadQwen( tokenizer_path );

        // The loss arm's book turn: a user turn and the assistant's reasoning span closed.
        const std::vector<::Mila::Dnn::Conversation::Turn> history{
            { ::Mila::Dnn::Conversation::Role::User, "Continue this book." } };

        auto report = [&]<typename TWeightPlan>( const fs::path& weights, std::string_view label, std::string_view book )
        {
            std::vector<int32_t> tokens = tokenizer->encode( ::Mila::Dnn::Qwen::formatPrompt( history, false ) );
            const std::size_t opening = tokens.size();

            const std::vector<int32_t> text = tokenizer->encode( Measurement::joinWraps( Measurement::readBook(
                Measurement::pg19TestPath( TEST_DATA_DIR ) / book, static_cast<std::size_t>( kContextLength ) * 6 ) ) );

            ASSERT_GE( text.size(), static_cast<std::size_t>( kContextLength ) - opening );

            tokens.insert( tokens.end(), text.begin(),
                text.begin() + static_cast<std::ptrdiff_t>( static_cast<std::size_t>( kContextLength ) - opening ) );

            auto network = buildMeasuredQwen<TWeightPlan>( weights, 1, kContextLength );

            auto prefix = [&]( dim_t length )
            {
                return std::vector<int32_t>( tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>( length ) );
            };

            for ( const dim_t start : { dim_t{ 2048 }, dim_t{ 8192 }, dim_t{ 12288 } } )
            {
                SequenceLogLikelihood decoded;

                std::vector<float> logits = Measurement::hostLogits( *network,
                    network->prefill( Measurement::deviceTokens( *network, prefix( start ) ) ) );
                const dim_t vocab = static_cast<dim_t>( logits.size() );

                decoded.addNextTokenLogProbabilities( logits.data(), 1, vocab, tokens.data(), start - 1, kContextLength, 0.0f );

                for ( dim_t step = 0; step < kSteps; ++step )
                {
                    const dim_t position = start + step;

                    logits = Measurement::hostLogits( *network, network->decode(
                        Measurement::deviceTokens( *network, { tokens[ static_cast<std::size_t>( position ) ] } ), position ) );

                    decoded.addNextTokenLogProbabilities( logits.data(), 1, vocab, tokens.data(), position, kContextLength, 0.0f );
                }

                const SequenceLogLikelihood longer = Measurement::sequenceLogLikelihoodOf( *network, prefix( start + kSteps + 1 ) );
                const SequenceLogLikelihood shorter = Measurement::sequenceLogLikelihoodOf( *network, prefix( start ) );

                const double prefilled = longer.total_log_probability - shorter.total_log_probability;
                const dim_t prefilled_positions = longer.scored_positions - shorter.scored_positions;

                std::cout << std::format( "  {} book {} after {:>5}: decode {:.4f} nats/token over {}, prefill {:.4f} over {}\n",
                    label, book, start, -decoded.total_log_probability / static_cast<double>( decoded.scored_positions ),
                    decoded.scored_positions, -prefilled / static_cast<double>( prefilled_positions ), prefilled_positions )
                    << std::flush;
            }
        };

        for ( const std::string_view book : { std::string_view( "10321.txt" ), std::string_view( "10356.txt" ) } )
        {
            report.template operator()<QwenOraclePrecisionPlan>( fp4_weights, "FP4     ", book );
            report.template operator()<QwenPrecisionPlan>( artifact_, "2.82-bit", book );
        }
    }

    // ====================================================================
    // Section 5's other two quality criteria: divergence point and logit divergence.
    //   MilaTests --gtest_also_run_disabled_tests
    //       --gtest_filter=QwenPackedArtifactTests.DISABLED_DivergenceAgainstTheOracle
    //
    // Perplexity is prose next-token accuracy averaged over tens of thousands of positions,
    // which is the property a quantized model keeps longest. These two read what it cannot:
    //
    //   - DIVERGENCE POINT: how many tokens of matched greedy generation the two arms agree
    //     on before they part. Averaging cannot see this. Two models with the same perplexity
    //     can fork at token 3 or track each other for a hundred, and for anything agentic --
    //     a tool call, a JSON body, a chain of reasoning -- that difference is the product.
    //   - LOGIT DIVERGENCE: how far apart the two distributions are at a fixed position,
    //     as KL( oracle || plan ) in nats. The sampled token says only which side of a
    //     boundary the argmax fell on; the KL says whether the model was nearly indifferent
    //     or confidently disagreed.
    //
    // The KL doubles as a cross-check on the perplexity gate. ln( 1.139 ) = 0.130 nats is the
    // mean log-probability the plan gives up per token, so a mean KL in that neighbourhood
    // means two independent measurements agree; a mean KL far below it would say the gap
    // lives somewhere the prompt set is not looking.
    //
    // Both arms, one card, greedy (temperature 0). Two loads, shared.
    // ====================================================================
    TEST_F( QwenPackedArtifactTests, DISABLED_DivergenceAgainstTheOracle )
    {
        constexpr dim_t kContextLength = 1024;
        constexpr int kGeneratedTokens = 128;

        // Fixed and stated, because a divergence point means nothing without the prompt that
        // produced it. Chosen to spread across what the model is actually asked to do rather
        // than to flatter: recall, code, exposition, narrative and an instruction.
        const std::vector<std::string> prompts = {
            "The capital of France is",
            "In 1969, humans first walked on the",
            "def fibonacci(n):\n    ",
            "The main difference between a list and a tuple in Python is",
            "Once upon a time, in a village at the edge of the forest,",
            "Summarize in one sentence: the committee met on Tuesday and approved the budget."
        };

        const fs::path tokenizer_path =
            fs::path( TEST_DATA_DIR ) / "models" / "qwen" / "qwen38_tokenizer.bin";
        const fs::path reference_blob =
            fs::path( TEST_DATA_DIR ) / "models" / "qwen" / "qwen38_27b_bf16.bin";

        if ( !fs::exists( tokenizer_path ) || !fs::exists( reference_blob ) )
        {
            GTEST_SKIP() << "Tokenizer or reference blob not present";
        }

        auto tokenizer = Mila::Data::BpeTokenizer::loadQwen( tokenizer_path );

        std::vector<std::vector<int32_t>> encoded;

        for ( const std::string& prompt : prompts )
        {
            encoded.push_back( tokenizer->encode( prompt ) );
        }

        // The PLAN loads first and the ORACLE second, which is not arbitrary: the oracle is
        // the only model entitled to judge either road, so it has to still be resident when
        // the trajectories are scored. Loading it last lets one load both generate its own
        // continuations and score the plan's -- two loads rather than three.
        const ArmOutcome packed = runPromptSet<QwenPrecisionPlan>(
            "Section 5 plan", artifact_, kContextLength, encoded, kGeneratedTokens );

        const ArmOutcome oracle = runPromptSet<QwenOraclePrecisionPlan>( "FP4 oracle", reference_blob,
            kContextLength, encoded, kGeneratedTokens, packed.generated );

        ASSERT_EQ( oracle.generated.size(), prompts.size() );
        ASSERT_EQ( packed.generated.size(), prompts.size() );
        ASSERT_EQ( oracle.trajectories.size(), prompts.size() );

        std::cout << "\n  prompt                          | forks at | KL(o||p) | top-1 | plan cost/tok\n"
                  <<   "  --------------------------------+----------+----------+-------+--------------\n"
                  << std::flush;

        double summed_kl = 0.0;
        double summed_trajectory_cost = 0.0;
        int top1_agreements = 0;
        int never_diverged = 0;

        for ( size_t index = 0; index < prompts.size(); ++index )
        {
            const std::vector<int32_t>& left = oracle.generated[ index ];
            const std::vector<int32_t>& right = packed.generated[ index ];

            const size_t compared = std::min( left.size(), right.size() );

            size_t divergence = compared;

            for ( size_t position = 0; position < compared; ++position )
            {
                if ( left[ position ] != right[ position ] )
                {
                    divergence = position;
                    break;
                }
            }

            const bool diverged = divergence < compared;

            if ( !diverged )
            {
                ++never_diverged;
            }

            const double kl = klDivergence( oracle.last_logits[ index ], packed.last_logits[ index ] );
            summed_kl += kl;

            const bool same_top1 =
                Measurement::argMax( oracle.last_logits[ index ] ) == Measurement::argMax( packed.last_logits[ index ] );

            if ( same_top1 )
            {
                ++top1_agreements;
            }

            std::string label = prompts[ index ];

            if ( label.size() > 31 )
            {
                label = label.substr( 0, 28 ) + "...";
            }

            std::replace( label.begin(), label.end(), '\n', ' ' );

            const double trajectory_cost = oracle.trajectories[ index ].costPerToken();
            summed_trajectory_cost += trajectory_cost;

            std::cout << std::format( "  {:<31} | {:>8} | {:>8.4f} | {:<5} | {:>13.4f}\n",
                label,
                diverged ? std::to_string( divergence ) : std::format( ">={}", compared ),
                kl, same_top1 ? "same" : "DIFF", trajectory_cost ) << std::flush;
        }

        const double mean_kl = summed_kl / static_cast<double>( prompts.size() );
        const double mean_trajectory_cost =
            summed_trajectory_cost / static_cast<double>( prompts.size() );

        std::cout << std::format(
            "\n  mean trajectory cost: {:.4f} nats/token -- what the plan's road gives up,\n"
            "                        judged by the oracle. THIS is the discriminating number.\n"
            "  mean KL at the prompt: {:.4f} nats\n"
            "  perplexity gate implies: {:.4f} nats  (ln 1.139)\n"
            "  top-1 agreement: {} of {}\n"
            "  generations that never forked within {} tokens: {} of {}\n",
            mean_trajectory_cost, mean_kl, std::log( 1.139 ),
            top1_agreements, prompts.size(),
            kGeneratedTokens, never_diverged, prompts.size() ) << std::flush;

        // The two arms are different models; identical output everywhere would mean the
        // harness loaded one model twice, which is the failure that would make every number
        // above meaningless.
        EXPECT_GT( summed_kl, 0.0 )
            << "the arms are indistinguishable -- did both loads resolve to the same weights?";

        // The oracle's own greedy path is locally optimal under the oracle, so the plan's
        // road should score no better. Negative would not be a bug in the model -- greedy is
        // not globally optimal -- but it would mean the divergence is at noise level, which
        // is a different conclusion and must not pass unnoticed.
        EXPECT_GE( mean_trajectory_cost, 0.0 )
            << "the plan's road scores BETTER under the oracle than the oracle's own -- "
               "read this as the fork being noise, not as the plan being better";
    }

    // ====================================================================
    // Where scoring's time actually goes.
    //   MilaTests --gtest_also_run_disabled_tests
    //       --gtest_filter=QwenPackedArtifactTests.DISABLED_ScoringCostBreakdown
    //
    // Widening the head from 1 position to 64 bought only 1.4x, which says the head was never
    // what scoring spends its time on. This separates the two things that could be: the model
    // forward itself, which no amount of optimizing the scoring path can remove, and the
    // per-position overhead scoring adds on top of it -- the head passes, the device-to-host
    // transfer of each logit row, and the host-side log-probability reduction.
    //
    // The baseline is the network's own prefill over the same segment: the same chunked forward
    // the log-likelihood runs, with the head evaluated at the last position only.
    //
    // What the answer decides: whether a device-side reduction is worth building. If the
    // overhead is small against the forward, it is not, whatever the arithmetic below says
    // about exp() calls.
    // ====================================================================
    TEST_F( QwenPackedArtifactTests, DISABLED_ScoringCostBreakdown )
    {
        constexpr dim_t kContextLength = 1024;

        // One short of the context, as the measurement recorded in Qwen3.8.md was taken.
        constexpr dim_t kSegmentLength = 1023;
        constexpr dim_t kTokenBudget = 8192;
        constexpr dim_t kWindow = 64;

        fs::path corpus_path;
        const std::vector<int32_t> tokens =
            loadCorpusTokens( kTokenBudget, kSegmentLength, corpus_path );

        if ( tokens.empty() )
        {
            GTEST_SKIP() << "No corpus or tokenizer available";
        }

        std::cout << "  loading " << artifact_.filename().string() << " ...\n" << std::flush;

        auto network = buildMeasuredQwen<QwenPrecisionPlan>( artifact_, kWindow, kContextLength );

        std::vector<std::vector<int32_t>> segments;

        for ( size_t offset = 0; offset + 1 < tokens.size(); offset += kSegmentLength )
        {
            const size_t length =
                std::min<size_t>( static_cast<size_t>( kSegmentLength ), tokens.size() - offset );

            if ( length < 2 )
            {
                break;
            }

            segments.emplace_back(
                tokens.begin() + static_cast<std::ptrdiff_t>( offset ),
                tokens.begin() + static_cast<std::ptrdiff_t>( offset + length ) );
        }

        ASSERT_FALSE( segments.empty() );

        // Warm: the first pass of either kind pays lazy cuBLASLt plan selection and
        // first-touch paging, and charging that to whichever ran first would invent a
        // difference between them.
        {
            (void)network->prefill( Measurement::deviceTokens( *network, segments.front() ) );
            network->synchronize();

            (void)Measurement::sequenceLogLikelihoodOf( *network, segments.front() );
        }

        double forward_seconds = 0.0;
        double scoring_seconds = 0.0;
        dim_t scored_positions = 0;

        for ( const std::vector<int32_t>& segment : segments )
        {
            const auto forward_start = std::chrono::steady_clock::now();

            (void)network->prefill( Measurement::deviceTokens( *network, segment ) );
            network->synchronize();

            forward_seconds += std::chrono::duration<double>(
                std::chrono::steady_clock::now() - forward_start ).count();

            const auto scoring_start = std::chrono::steady_clock::now();

            const SequenceLogLikelihood scored = Measurement::sequenceLogLikelihoodOf( *network, segment );

            scoring_seconds += std::chrono::duration<double>(
                std::chrono::steady_clock::now() - scoring_start ).count();

            scored_positions += scored.scored_positions;
        }

        ASSERT_GT( scored_positions, 0 );

        const double overhead_seconds = scoring_seconds - forward_seconds;
        const double vocabulary = static_cast<double>( measuredQwenConfig( artifact_, kWindow ).getVocabSize() );

        // What the transfer alone could possibly cost, so it can be ruled in or out rather
        // than assumed. BF16 on the wire, converted host-side.
        const double transferred_gigabytes =
            static_cast<double>( scored_positions ) * vocabulary * 2.0 / 1e9;

        std::cout << std::format(
            "\n  segments: {} of {} tokens; scored positions: {}\n"
            "  model forward (prefill baseline): {:.1f} s\n"
            "  scoring (forward + head + transfer + host reduction): {:.1f} s\n"
            "  scoring OVERHEAD: {:.1f} s  ({:.0f}% of scoring, {:.0f} us/position)\n"
            "\n"
            "  of that overhead, what the parts could be:\n"
            "    logit rows transferred: {:.1f} GB -> ~{:.1f} s at 12 GB/s\n"
            "    host exp() calls: {:.2f} billion -> ~{:.1f} s at 5 ns each\n",
            segments.size(), kSegmentLength, scored_positions,
            forward_seconds, scoring_seconds,
            overhead_seconds, 100.0 * overhead_seconds / scoring_seconds,
            1e6 * overhead_seconds / static_cast<double>( scored_positions ),
            transferred_gigabytes, transferred_gigabytes / 12.0,
            static_cast<double>( scored_positions ) * vocabulary / 1e9,
            static_cast<double>( scored_positions ) * vocabulary * 5e-9 ) << std::flush;

        EXPECT_GT( scoring_seconds, forward_seconds )
            << "scoring cannot be cheaper than the forward it contains";
    }
}
