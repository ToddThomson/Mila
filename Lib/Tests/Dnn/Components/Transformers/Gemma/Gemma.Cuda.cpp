/**
 * @file Gemma.Cuda.cpp
 * @brief Concrete-network tests for GemmaTransformer<DeviceType::Cuda, FP32>.
 *
 * GemmaTransformer is the Gemma 4 decoder-only language network:
 *   TokenEmbedding -> N x GemmaBlock (heterogeneous local/global) -> RmsNorm -> lm_head
 *
 * Like LlamaTransformer it is a LanguageModelNetwork, but INFERENCE-ONLY: forward()/
 * backward() throw, and generation is driven by prefill()/decode(). This suite tests
 * the GemmaTransformer DELTA over the base: construction/validation, the rank-2
 * [B, T] build contract, the inference-only contract, the heterogeneous layer list
 * (a local + a global GemmaBlock built into one network), logits shape, and type
 * identity. The constituent components are covered in their own suites.
 *
 * Execution (prefill/decode logits shape + finiteness) is asserted on an ALL-LOCAL
 * config, which exercises the validated compact-NKV GQA path. The heterogeneous
 * (with-global) case is exercised for BUILD only: the global K=V / head_dim-512
 * attention kernels are not yet HF-validated (BACKLOG: confirm hand-written GQA
 * kernels at the global geometry), so running them is deferred to the Step 5f
 * parity oracle rather than asserted blind here.
 *
 * Numerics are intentionally NOT asserted -- the value oracle is HF parity (5f).
 *
 * CUDA device tests -- skipped when no CUDA device is present.
 */

#include <gtest/gtest.h>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <stdexcept>
#include <vector>

import Mila;

#include "Dnn/Components/Transformers/BatchPrefillChecks.h"

namespace Mila::Tests::Dnn::Components::Transformers::Gemma
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;

    namespace
    {
        using GemmaCuda = Mila::Dnn::GemmaTransformer<DeviceType::Cuda, TensorDataType::FP32>;
        using TokenTensor = Tensor<TensorDataType::INT32, CpuMemoryResource>;
        using HostTensor = Tensor<TensorDataType::FP32, CpuMemoryResource>;

        constexpr int64_t kModelDim      = 64;
        constexpr int64_t kLayers        = 2;
        constexpr int64_t kHeads         = 4;
        constexpr int64_t kKVHeads       = 2;
        constexpr int64_t kHeadDim       = 32;
        constexpr int64_t kGlobalHeadDim = 64;
        constexpr int64_t kHidden        = 128;
        constexpr int64_t kVocab         = 128;
        constexpr int64_t kMaxSeq        = 32;

        // pattern 6 over 2 layers -> both layers local (validated GQA path).
        // pattern 2 over 2 layers -> layer 1 global (heterogeneous build coverage).
        GemmaConfig configWithPattern( int64_t pattern, int64_t layers = kLayers )
        {
            return GemmaConfig( kModelDim, layers )
                .withVocabularyLength( kVocab )
                .withNumHeads( kHeads )
                .withNumKVHeads( kKVHeads )
                .withHeadDim( kHeadDim )
                .withGlobalHeadDim( kGlobalHeadDim )
                .withNumGlobalKVHeads( 1 )
                .withKeyEqualsValue( true )
                .withHiddenDimension( kHidden )
                .withMaxSequenceLength( kMaxSeq )
                .withRMSNormEpsilon( 1e-6f )
                .withWindow( 8 )
                .withSlidingWindowPattern( pattern )
                .withGlobalRotaryDim( 32 )
                .withRoPETheta( 10000.0f )
                .withGlobalRoPETheta( 1000000.0f )
                .withFinalLogitSoftcapping( 30.0f );
        }

        GemmaConfig allLocalConfig() { return configWithPattern( 6 ); }
        GemmaConfig heterogeneousConfig() { return configWithPattern( 2 ); }
        GemmaConfig fourLayerAllLocalConfig() { return configWithPattern( 6, 4 ); }
    }

    class GemmaTransformerCudaTests : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            if ( getDeviceCount( DeviceType::Cuda ) == 0 )
            {
                GTEST_SKIP() << "No CUDA device available";
            }
        }

        std::unique_ptr<GemmaCuda> builtNet( const GemmaConfig& config, int64_t batch, int64_t seq )
        {
            auto net = std::make_unique<GemmaCuda>( "gemma", config, Device::Cuda( 0 ) );
            net->build( BuildContext( shape_t{ batch, seq }, RuntimeMode::Inference ).withPrefillSize( seq ) );

            return net;
        }

        GemmaCuda::TokenIndexType makeTokens( int64_t batch, int64_t seq )
        {
            TokenTensor host( Device::Cpu(), shape_t{ batch, seq } );
            auto* data = host.data();

            for ( size_t i = 0; i < host.size(); ++i )
            {
                data[ i ] = static_cast<int32_t>( i % static_cast<size_t>( kVocab ) );
            }

            GemmaCuda::TokenIndexType device_tokens( Device::Cuda( 0 ), shape_t{ batch, seq } );
            copy( host, device_tokens );

            return device_tokens;
        }

        static bool allFinite( const HostTensor& t )
        {
            const auto* data = t.data();

            for ( size_t i = 0; i < t.size(); ++i )
            {
                if ( !std::isfinite( data[ i ] ) )
                {
                    return false;
                }
            }

            return true;
        }

        static constexpr int64_t batch_ = 1;
        static constexpr int64_t seq_ = 4;
    };

    // ====================================================================
    // A. Construction & Validation
    // ====================================================================

    TEST_F( GemmaTransformerCudaTests, Construct_StandaloneSucceeds )
    {
        GemmaCuda net( "gemma", allLocalConfig(), Device::Cuda( 0 ) );

        EXPECT_EQ( net.getName(), "gemma" );
        EXPECT_EQ( net.getDeviceId().type, DeviceType::Cuda );
    }

    TEST_F( GemmaTransformerCudaTests, Construct_DeviceTypeMismatchThrows )
    {
        EXPECT_THROW( GemmaCuda( "gemma", allLocalConfig(), Device::Cpu() ), std::invalid_argument );
    }

    // ====================================================================
    // B. Build Lifecycle
    // ====================================================================

    TEST_F( GemmaTransformerCudaTests, Build_SetsIsBuilt )
    {
        auto net = builtNet( allLocalConfig(), batch_, seq_ );

        EXPECT_TRUE( net->isBuilt() );
    }

    TEST_F( GemmaTransformerCudaTests, Build_AllocatesParameters )
    {
        auto net = builtNet( allLocalConfig(), batch_, seq_ );

        EXPECT_GT( net->parameterCount(), 0 );
    }

    // ====================================================================
    // Required-memory contract at model level (MemoryFootprint.md 7, Gate A)
    //
    // Load-bearing rather than belt-and-braces (MemoryFootprint.md 4.4). A block does
    // not cascade one BuildContext -- it derives seven, and getRequiredMemory pairs
    // children to them by hand. A mispairing, a forgotten pooled buffer, or wrong RoPE
    // deduplication all produce a PLAUSIBLE total, not an obviously wrong one. This
    // comparison is the only thing that distinguishes them.
    // ====================================================================

    class GemmaRequiredMemoryCudaTests : public GemmaTransformerCudaTests
    {
    protected:
        void expectPredictionMatchesBuild( const GemmaConfig& config, const char* label )
        {
            const BuildContext context = BuildContext( shape_t{ batch_, seq_ }, RuntimeMode::Inference )
                .withAllocationGranularity( allocationGranularity( Device::Cuda( 0 ) ) )
                .withPrefillSize( seq_ );

            GemmaCuda predictor( "gemma", config, Device::Cuda( 0 ) );
            const MemoryStats predicted = predictor.getRequiredMemory( context );

            GemmaCuda built( "gemma", config, Device::Cuda( 0 ) );
            built.build( context );
            const MemoryStats actual = built.getMemoryStats();

            EXPECT_EQ( predicted.device_parameter_bytes, actual.device_parameter_bytes )
                << label << ": parameters";
            EXPECT_EQ( predicted.device_state_bytes, actual.device_state_bytes )
                << label << ": state";
            EXPECT_EQ( predicted.device_gradient_bytes, actual.device_gradient_bytes )
                << label << ": gradients";
        }
    };

    TEST_F( GemmaRequiredMemoryCudaTests, MatchesBuiltFootprint_AllLocalLayers )
    {
        expectPredictionMatchesBuild( allLocalConfig(), "all-local" );
    }

    // Heterogeneous layers exercise the two block instantiations, which differ in head_dim,
    // KV heads and RoPE theta -- so they also exercise the two distinct RoPE cache keys the
    // transformer must deduplicate rather than sum per layer.
    TEST_F( GemmaRequiredMemoryCudaTests, MatchesBuiltFootprint_HeterogeneousLayers )
    {
        expectPredictionMatchesBuild( heterogeneousConfig(), "heterogeneous" );
    }

    // Four layers of one kind: with only one cache per key allocated, three of the four RoPE
    // reports must be subtracted. Two layers cannot tell a correct deduplication from an
    // off-by-one, so this case is the one that pins the arithmetic.
    TEST_F( GemmaRequiredMemoryCudaTests, MatchesBuiltFootprint_FourLayersPinsRopeDeduplication )
    {
        expectPredictionMatchesBuild( fourLayerAllLocalConfig(), "four-layer" );
    }

    // Weight tying is the largest single correction: the head reports the shared table and
    // the transformer subtracts it exactly once. Getting this wrong is a whole embedding
    // table -- ~2.0 GB on a real 12B.
    TEST_F( GemmaRequiredMemoryCudaTests, MatchesBuiltFootprint_TiedWordEmbeddings )
    {
        expectPredictionMatchesBuild(
            allLocalConfig().withTieWordEmbeddings( true ), "tied" );
    }

    // Deployment.md G3: pricing reads nothing from the device the graph is bound to. One graph,
    // three granularities, three predictions -- each exactly what that granularity's rounding
    // makes of the allocations the build would make. At a vocabulary of 20480 the embedding
    // table and the untied head are 5 MiB each and are the only allocations over 1 MiB, so every
    // difference between the three lives in those two tables.
    TEST_F( GemmaRequiredMemoryCudaTests, PricesAtTheGranularityTheContextCarries )
    {
        constexpr std::size_t kMiB = std::size_t{ 1024 } * 1024;
        constexpr std::size_t kTableBytes = 5 * kMiB;

        GemmaConfig config = heterogeneousConfig();
        config.withVocabularyLength( 20480 );

        const std::size_t native = allocationGranularity( Device::Cuda( 0 ) );
        const BuildContext unpriced = BuildContext( shape_t{ batch_, seq_ }, RuntimeMode::Inference )
            .withPrefillSize( seq_ );

        auto priced = [&]( std::size_t granularity )
        {
            GemmaCuda predictor( "gemma", config, Device::Cuda( 0 ) );

            return predictor.getRequiredMemory( unpriced.withAllocationGranularity( granularity ) );
        };

        const MemoryStats at_zero = priced( 0 );
        const MemoryStats at_native = priced( native );
        const MemoryStats at_four = priced( 4 * kMiB );

        // At the device's own granularity it is the build, category by category.
        {
            GemmaCuda built( "gemma", config, Device::Cuda( 0 ) );
            built.build( unpriced );

            EXPECT_EQ( at_native.device_parameter_bytes, built.getMemoryStats().device_parameter_bytes );
            EXPECT_EQ( at_native.device_state_bytes, built.getMemoryStats().device_state_bytes );
        }

        auto rounding = [&]( std::size_t granularity )
        {
            return 2 * ( occupiedDeviceBytes( kTableBytes, granularity ) - kTableBytes );
        };

        ASSERT_NE( occupiedDeviceBytes( kTableBytes, native ), occupiedDeviceBytes( kTableBytes, 4 * kMiB ) )
            << "the geometry must round differently at the two granularities or the test proves nothing";

        EXPECT_EQ( at_native.device_parameter_bytes - at_zero.device_parameter_bytes, rounding( native ) );
        EXPECT_EQ( at_four.device_parameter_bytes - at_zero.device_parameter_bytes, rounding( 4 * kMiB ) );

        // Nothing else is over 1 MiB, so nothing else may move.
        EXPECT_EQ( at_zero.device_state_bytes, at_native.device_state_bytes );
        EXPECT_EQ( at_four.device_state_bytes, at_native.device_state_bytes );
    }

    // A prediction without a granularity is refused rather than priced at zero, which would
    // under-predict every CUDA allocation over 1 MiB without saying so.
    TEST_F( GemmaRequiredMemoryCudaTests, RefusesAContextWithoutAGranularity )
    {
        GemmaCuda predictor( "gemma", allLocalConfig(), Device::Cuda( 0 ) );

        EXPECT_THROW(
            predictor.getRequiredMemory( BuildContext( shape_t{ batch_, seq_ }, RuntimeMode::Inference )
                .withPrefillSize( seq_ ) ),
            std::logic_error );
    }

    // Deployment.md section 7: the build executes the chunk it is given. An inference context
    // without one is refused by the prediction and the build alike, rather than one being chosen.
    TEST_F( GemmaRequiredMemoryCudaTests, RefusesAnInferenceContextWithoutAPrefillChunk )
    {
        const BuildContext unchunked = BuildContext( shape_t{ batch_, seq_ }, RuntimeMode::Inference )
            .withAllocationGranularity( allocationGranularity( Device::Cuda( 0 ) ) );

        GemmaCuda predictor( "gemma", allLocalConfig(), Device::Cuda( 0 ) );
        EXPECT_THROW( predictor.getRequiredMemory( unchunked ), std::logic_error );

        GemmaCuda built( "gemma", allLocalConfig(), Device::Cuda( 0 ) );
        EXPECT_THROW( built.build( unchunked ), std::logic_error );
    }

    TEST_F( GemmaRequiredMemoryCudaTests, RefusesAPrefillChunkLongerThanTheContext )
    {
        GemmaCuda built( "gemma", allLocalConfig(), Device::Cuda( 0 ) );

        EXPECT_THROW(
            built.build( BuildContext( shape_t{ batch_, seq_ }, RuntimeMode::Inference ).withPrefillSize( seq_ + 1 ) ),
            std::invalid_argument );
    }

    // The premise the model-level report rests on, asserted at model scale: a constructed
    // graph holds no device memory but its execution context's, which is what makes prediction possible at all.
    TEST_F( GemmaRequiredMemoryCudaTests, Construct_AllocatesNoDeviceMemoryOfItsOwn )
    {
        GemmaCuda unbuilt( "gemma", allLocalConfig(), Device::Cuda( 0 ) );
        const MemoryStats held = unbuilt.getMemoryStats();

        EXPECT_EQ( held.device_parameter_bytes, 0u );
        EXPECT_EQ( held.device_state_bytes,
            unbuilt.getExecutionContext()->getHeldDeviceBytes( allocationGranularity( Device::Cuda( 0 ) ) ) );
    }

    TEST_F( GemmaTransformerCudaTests, Build_ThrowsOnNonRank2Input )
    {
        GemmaCuda net( "gemma", allLocalConfig(), Device::Cuda( 0 ) );

        // Rank-3 input violates the [B, T] token-index contract.
        EXPECT_THROW( net.build( BuildContext( shape_t{ batch_, seq_, kModelDim }, RuntimeMode::Inference ) ),
            std::invalid_argument );
    }

    // ====================================================================
    // C. Heterogeneous layer list — a local + a global GemmaBlock in one net
    // ====================================================================

    TEST_F( GemmaTransformerCudaTests, HeterogeneousConfig_BuildsBothBlockKinds )
    {
        // pattern 2 makes layer 1 global, so build constructs a LocalBlock AND a
        // GlobalBlock instantiation into the same network. Build only -- the global
        // GQA execution path is deferred to the 5f parity oracle (see file note).
        auto net = builtNet( heterogeneousConfig(), batch_, seq_ );

        EXPECT_TRUE( net->isBuilt() );
        EXPECT_GT( net->parameterCount(), 0 );
        EXPECT_EQ( net->getComponents().size(), static_cast<size_t>( kLayers + 3 ) );
    }

    // ====================================================================
    // D. Inference-only contract
    // ====================================================================

    TEST_F( GemmaTransformerCudaTests, Forward_ThrowsInferenceOnly )
    {
        auto net = builtNet( allLocalConfig(), batch_, seq_ );
        auto input = makeTokens( batch_, seq_ );

        EXPECT_THROW( net->forward( input ), std::runtime_error );
    }

    TEST_F( GemmaTransformerCudaTests, Backward_ThrowsInferenceOnly )
    {
        auto net = builtNet( allLocalConfig(), batch_, seq_ );
        auto input = makeTokens( batch_, seq_ );
        GemmaCuda::TensorType output_grad( Device::Cuda( 0 ), shape_t{ batch_, seq_, kVocab } );

        EXPECT_THROW( net->backward( input, output_grad ), std::runtime_error );
    }

    TEST_F( GemmaTransformerCudaTests, BuiltForInference_IsInferenceMode )
    {
        auto net = builtNet( allLocalConfig(), batch_, seq_ );

        EXPECT_TRUE( net->isInferenceMode() );
        EXPECT_FALSE( net->isTrainingMode() );
    }

    // ====================================================================
    // E. Prefill / Decode (logits shape + finiteness; all-local path)
    // ====================================================================

    TEST_F( GemmaTransformerCudaTests, Prefill_ProducesLastTokenLogitsShape )
    {
        auto net = builtNet( allLocalConfig(), batch_, seq_ );
        auto input = makeTokens( batch_, seq_ );

        auto& logits = net->prefill( input );

        // prefill returns logits for the last position only: [B, 1, vocab].
        EXPECT_EQ( logits.shape(), ( shape_t{ batch_, 1, kVocab } ) );
    }

    TEST_F( GemmaTransformerCudaTests, Prefill_ProducesFiniteLogits )
    {
        // Build with parameters explicitly initialized so finiteness is meaningful
        // without a loaded checkpoint (independent of the inference-mode init default).
        auto net = std::make_unique<GemmaCuda>( "gemma", allLocalConfig(), Device::Cuda( 0 ) );
        net->build( BuildContext( shape_t{ batch_, seq_ }, RuntimeMode::Inference, true ).withPrefillSize( seq_ ) );

        auto input = makeTokens( batch_, seq_ );

        auto& logits = net->prefill( input );

        HostTensor host( Device::Cpu(), logits.shape() );
        copy( logits, host );
        net->synchronize();

        EXPECT_TRUE( allFinite( host ) );
    }

    TEST_F( GemmaTransformerCudaTests, Prefill_ReadsEverySequencesOwnChunks )
    {
        expectBatchPrefillsEachSequenceAsAlone<GemmaCuda>( allLocalConfig(), kVocab );
        expectBatchPrefillsEachSequenceAsAlone<GemmaCuda>( heterogeneousConfig(), kVocab );
    }

    // Incremental prefill (prompt-prefix reuse, PromptCaching.md): rewinding to a
    // prefix boundary and prefilling only the tail must reproduce the full-prefill
    // logits -- the KV rows [0, split) are a deterministic function of the tokens,
    // so the two paths differ only in float accumulation across chunk boundaries.
    // Real weights (explicit init) make the comparison numerically meaningful.
    TEST_F( GemmaTransformerCudaTests, PrefillFrom_AfterRewind_MatchesFullPrefill )
    {
        constexpr int64_t kSeq = 24;
        constexpr int64_t kSplit = 16;

        auto net = std::make_unique<GemmaCuda>( "gemma", allLocalConfig(), Device::Cuda( 0 ) );
        net->build( BuildContext( shape_t{ batch_, kSeq }, RuntimeMode::Inference, true ).withPrefillSize( kSeq ) );

        auto tokens = makeTokens( batch_, kSeq );

        auto& logits_full = net->prefill( tokens );
        HostTensor full_host( Device::Cpu(), logits_full.shape() );
        copy( logits_full, full_host );
        net->synchronize();

        // Rewind to the split ([0, kSplit) stays resident) and prefill only the tail.
        ASSERT_TRUE( net->rewindKvCache( kSplit ) );

        auto& logits_incremental = net->prefillFrom( tokens, kSplit );
        HostTensor incremental_host( Device::Cpu(), logits_incremental.shape() );
        copy( logits_incremental, incremental_host );
        net->synchronize();

        ASSERT_EQ( incremental_host.size(), full_host.size() );

        for ( size_t i = 0; i < full_host.size(); ++i )
        {
            const float expected = full_host.data()[ i ];
            const float tolerance = 1e-4f + 1e-3f * std::fabs( expected );

            EXPECT_NEAR( incremental_host.data()[ i ], expected, tolerance )
                << "incremental prefill diverged from full prefill at logit " << i;
        }
    }

    TEST_F( GemmaTransformerCudaTests, RewindKvCache_RejectsPositionsBeyondFill )
    {
        auto net = builtNet( allLocalConfig(), batch_, seq_ );
        auto tokens = makeTokens( batch_, seq_ );

        net->prefill( tokens );
        net->synchronize();

        EXPECT_TRUE( net->rewindKvCache( seq_ - 1 ) );
        EXPECT_FALSE( net->rewindKvCache( seq_ + 10 ) );
    }

    // The fill a rewind is judged against is the network's, not an op's: prefill sets it, decode
    // advances it and an accepted rewind moves it (DecodeGraph.md 4.3).
    TEST_F( GemmaTransformerCudaTests, RewindKvCache_JudgesAgainstTheNetworksFill )
    {
        auto net = builtNet( allLocalConfig(), batch_, seq_ );

        net->prefill( makeTokens( batch_, seq_ - 2 ) );
        net->decode( makeTokens( batch_, 1 ), seq_ - 2 );
        net->synchronize();

        EXPECT_FALSE( net->rewindKvCache( seq_ ) );
        EXPECT_TRUE( net->rewindKvCache( seq_ - 1 ) );
        EXPECT_TRUE( net->rewindKvCache( 1 ) );
        EXPECT_FALSE( net->rewindKvCache( 2 ) );
    }

    // A decode past the ring's spare rows wraps the sliding layers' rings over the window a return to the prompt's end
    // attends, and the rewind is refused; with the position saved first, the rings saved at it return, and the
    // prompt after continues bit for bit as it does when nothing wrapped (AssistantMasterSession.md 8.2).
    TEST_F( GemmaTransformerCudaTests, SavedPosition_ReturnsAfterTheRingsWrap )
    {
        using Ring = Mila::Dnn::GemmaTransformer<DeviceType::Cuda, TensorDataType::FP32,
            Mila::Dnn::Quant::Weight::NoWeightQuant, Mila::Dnn::Quant::KvCache::SlidingWindowKvCache>;

        // Window 8 and chunk 4: a ring of 11 rows, which rewinds at most 3 positions behind its fill.
        constexpr int64_t kChunk = 4;
        constexpr int64_t kPrompt = 6;
        constexpr int64_t kExtended = 10;
        constexpr int64_t kDecoded = 10;

        auto net = std::make_unique<Ring>( "gemma", heterogeneousConfig(), Device::Cuda( 0 ) );
        net->build( BuildContext( shape_t{ batch_, kMaxSeq }, RuntimeMode::Inference, true ).withPrefillSize( kChunk ) );

        const auto prompt = makeTokens( batch_, kPrompt );
        const auto extended = makeTokens( batch_, kExtended );
        const auto step = makeTokens( batch_, 1 );

        const auto decodePastTheRing = [&]
        {
            for ( int64_t position = kPrompt; position < kPrompt + kDecoded; ++position )
                net->decode( step, position );
        };

        const auto logitsFrom = [&]( int64_t offset )
        {
            auto& logits = net->prefillFrom( extended, offset );
            HostTensor host( Device::Cpu(), logits.shape() );
            copy( logits, host );
            net->synchronize();

            return std::vector<float>( host.data(), host.data() + host.size() );
        };

        // Nothing wrapped: the reference.
        net->prefill( prompt );
        ASSERT_EQ( net->savePosition(), kPrompt );
        ASSERT_TRUE( net->rewindKvCache( kPrompt ) );
        const std::vector<float> reference = logitsFrom( kPrompt );

        // Wrapped with nothing saved: refused.
        net->prefill( makeTokens( batch_, kPrompt ) );
        decodePastTheRing();
        EXPECT_FALSE( net->rewindKvCache( kPrompt ) );

        // Wrapped after a save: returned, and continued as the reference.
        net->prefill( prompt );
        ASSERT_EQ( net->savePosition(), kPrompt );
        decodePastTheRing();

        EXPECT_FALSE( net->rewindKvCache( 1 ) ) << "a ring rewinds at most 3 positions behind the saved one";
        ASSERT_TRUE( net->rewindKvCache( kPrompt ) );
        EXPECT_EQ( logitsFrom( kPrompt ), reference );

        // A little before the saved position, as a template that drops an empty thought parts there.
        net->prefill( prompt );
        ASSERT_EQ( net->savePosition(), kPrompt );
        decodePastTheRing();

        ASSERT_TRUE( net->rewindKvCache( kPrompt - 1 ) );
        EXPECT_EQ( logitsFrom( kPrompt - 1 ).size(), reference.size() );
    }

    TEST_F( GemmaTransformerCudaTests, PrefillFrom_ThrowsOnOffsetOutsidePrompt )
    {
        auto net = builtNet( allLocalConfig(), batch_, seq_ );
        auto tokens = makeTokens( batch_, seq_ );

        EXPECT_THROW( net->prefillFrom( tokens, seq_ ), std::invalid_argument );
        EXPECT_THROW( net->prefillFrom( tokens, -1 ), std::invalid_argument );
    }

    TEST_F( GemmaTransformerCudaTests, Decode_ProducesLogitsShape )
    {
        auto net = builtNet( allLocalConfig(), batch_, seq_ );

        // Prefill the prompt, then decode one token at the next position.
        auto prompt = makeTokens( batch_, seq_ );
        net->prefill( prompt );

        auto step = makeTokens( batch_, 1 );

        auto& logits = net->decode( step, seq_ - 1 );

        EXPECT_EQ( logits.shape(), ( shape_t{ batch_, 1, kVocab } ) );
    }

    // ====================================================================
    // F. Execution Context
    // ====================================================================

    TEST_F( GemmaTransformerCudaTests, Synchronize_Succeeds )
    {
        auto net = builtNet( allLocalConfig(), batch_, seq_ );

        EXPECT_NO_THROW( net->synchronize() );
    }

    // ====================================================================
    // G. Parameters & Components
    // ====================================================================

    TEST_F( GemmaTransformerCudaTests, GetComponents_ReturnsLayersPlusThree )
    {
        auto net = builtNet( allLocalConfig(), batch_, seq_ );

        // token_embedding + kLayers blocks + final_rmsnorm + lm_head.
        EXPECT_EQ( net->getComponents().size(), static_cast<size_t>( kLayers + 3 ) );
    }

    // ====================================================================
    // I. Diagnostics
    // ====================================================================

    TEST_F( GemmaTransformerCudaTests, ToString_ContainsExpectedFields )
    {
        GemmaCuda net( "my_gemma", allLocalConfig(), Device::Cuda( 0 ) );

        const std::string text = net.toString();

        EXPECT_NE( text.find( "Gemma Network" ), std::string::npos );
        EXPECT_NE( text.find( "my_gemma" ), std::string::npos );
    }

    // ====================================================================
    // K. KV-cache policy wiring (SlidingWindowKvCache.md Phase 3)
    //
    // Compile-time proof that the transformer routes the sliding-window policy to
    // the LOCAL (sliding) layers only; GLOBAL (full-attention) layers always use
    // the full-context cache regardless of the policy. This pins the per-block-kind
    // selection in Gemma.ixx (the actual byte footprint of each op is asserted
    // closed-form in CudaGqaOp.Cuda.cpp::StateMemory_MatchesClosedFormAndShrinks).
    // ====================================================================

    TEST_F( GemmaTransformerCudaTests, KvPolicy_RoutesBoundedRingToLocalLayersOnly )
    {
        using Bounded = Mila::Dnn::GemmaTransformer<
            DeviceType::Cuda, TensorDataType::FP32,
            Mila::Dnn::Quant::Weight::NoWeightQuant,
            Mila::Dnn::Quant::KvCache::SlidingWindowKvCache>;

        // Assert the routed POLICY (kKvCompressed = TKvPolicy::kIsActive), not the
        // resolved op: naming OpType would complete CudaGqaOp and drag its build()
        // body (and ExecutionContext<Cuda>) into this TU. Phase 0's dispatch test
        // already pins policy -> bounded op; here we pin the transformer's routing.

        // Sliding policy -> local layers carry the active (bounded) policy; global
        // layers stay full regardless (hardwired NoKvCompression in Gemma.ixx).
        static_assert( Bounded::LocalBlockType::AttentionType::kKvCompressed,
            "SlidingWindowKvCache must reach the local (sliding) layers" );
        static_assert( !Bounded::GlobalBlockType::AttentionType::kKvCompressed,
            "global (full-attention) layers must never be compressed/bounded" );

        // Default policy (NoKvCompression) -> both layer kinds full.
        static_assert( !GemmaCuda::LocalBlockType::AttentionType::kKvCompressed );
        static_assert( !GemmaCuda::GlobalBlockType::AttentionType::kKvCompressed );

        SUCCEED();
    }

    // ====================================================================
    // L. Activation pooling (Gemma4InferenceReview.md section 7)
    //
    // With the shared block workspace installed, per-layer retained State
    // collapses to the KV cache plus small fixed per-layer buffers (RoPE
    // frequency tables, the GQA decode output). The chunk-scaled activation
    // buffers that used to dominate (component output widths x chunk x 48
    // layers on the real model) must NOT appear in the per-layer slope --
    // that is the pooling contract. The workspace itself is counted once at
    // the transformer, so it cancels in the layer delta.
    // ====================================================================

    TEST_F( GemmaTransformerCudaTests, StateMemory_PerLayerSlopeIsKvCacheNotActivations )
    {
        constexpr int64_t kBatch = 1;
        constexpr int64_t kSeq = 32;

        auto two_layer_net = builtNet( allLocalConfig(), kBatch, kSeq );
        auto four_layer_net = builtNet( fourLayerAllLocalConfig(), kBatch, kSeq );

        const size_t state_two = two_layer_net->getMemoryStats().device_state_bytes;
        const size_t state_four = four_layer_net->getMemoryStats().device_state_bytes;

        ASSERT_GT( state_four, state_two );

        const size_t per_layer = ( state_four - state_two ) / 2;

        // Closed-form full-context KV cache per local layer: K and V tensors,
        // [B, NKV, T, head_dim] FP32 each (NoKvCompression default policy).
        const size_t kv_bytes = 2ull * kBatch * kKVHeads * kSeq * kHeadDim * sizeof( float );

        // Component-owned GQA decode output per layer: [B, 1, NH * head_dim] FP32.
        const size_t decode_output_bytes = kBatch * kHeads * kHeadDim * sizeof( float );

        // Above the floor, allow only fixed chunk-independent slack. Pre-pooling,
        // the per-layer activation buffers alone were several times this allowance
        // even at this tiny geometry.
        const size_t fixed_allowance = 64 * 1024;

        EXPECT_GE( per_layer, kv_bytes + decode_output_bytes );
        EXPECT_LE( per_layer, kv_bytes + fixed_allowance )
            << "per-layer State slope " << per_layer
            << " exceeds KV + fixed allowance: chunk-scaled activation buffers have leaked back";
    }

    // ====================================================================
    // J. Type identity
    // ====================================================================

    TEST_F( GemmaTransformerCudaTests, GetType_IsNetwork_GetModelType_IsGemma )
    {
        GemmaCuda net( "gemma", allLocalConfig(), Device::Cuda( 0 ) );

        // Structural kind is Network; the Gemma architecture identity is ModelType.
        EXPECT_EQ( net.getType(), ComponentType::Network );
        EXPECT_EQ( net.getModelType(), ModelType::Gemma );
    }
}
