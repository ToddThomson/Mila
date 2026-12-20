/**
 * @file Qwen4.Transformer.Cuda.cpp
 * @brief Qwen4Transformer on CUDA, FP32 and BF16: the tiny reference's dense logits at every position, through a whole
 * prefill, the capture's two chunks and each decode step, called and replayed.
 *
 * The gate of Specifications/Models/Qwen4-MoE.md phase C, step 6. The reference is
 * Lib/Tools/Converters/Qwen4/hf_qwen4_tiny_reference.py --variant moe: `dense.logits` is HuggingFace's run of the whole
 * sequence with the indexer's budget lifted, which is the dense attention this network computes, and the weights are
 * the converter's file of the same checkpoint. Each test skips when its input is absent.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

import Mila;

namespace Mila::Tests::Dnn::Components::Transformers::Qwen4
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;

    namespace
    {
        namespace fs = std::filesystem;

        using HostTokens = Tensor<TensorDataType::INT32, CpuMemoryResource>;
        using DeviceTokens = Tensor<TensorDataType::INT32, CudaDeviceMemoryResource>;

        constexpr dim_t kContext = 32;
        constexpr dim_t kCaptureChunk = 13;
        constexpr dim_t kFirstDecode = 24;
        constexpr dim_t kVocabulary = 256;

        // FP32 logits against FP32 logits, absolute: the largest logit is 1.4. BF16 rounds every weight and activation:
        // its worst logit error is 0.037 and its worst relative L2 0.040 (measured 2026-12-20), and every gross wiring
        // fault moves the logits by 1.0 or more. A top-token check is not one: at position 15 the reference's top two
        // logits differ by 0.0007, a tie at BF16. The final mixer's fc_up zeroed moves the logits by 0.043, inside BF16's
        // own error; FP32 fails it at 430 times its bound.
        struct Fp32Precision
        {
            static constexpr TensorDataType value = TensorDataType::FP32;
            static constexpr const char* name = "Fp32";
        };

        struct Bf16Precision
        {
            static constexpr TensorDataType value = TensorDataType::BF16;
            static constexpr const char* name = "Bf16";
        };

        constexpr double kFp32Absolute = 1e-4;
        constexpr double kBf16Absolute = 1e-1;
        constexpr double kBf16RelativeL2 = 1e-1;

        using NetworkPrecisions = ::testing::Types<Fp32Precision, Bf16Precision>;

        class PrecisionNames
        {
        public:
            template<typename TPrecisionTag>
            static std::string GetName( int )
            {
                return TPrecisionTag::name;
            }
        };

        fs::path captureDirectory()
        {
            return fs::path( TEST_DATA_DIR ) / "Models" / "Qwen4" / "qwen4_tiny_moe";
        }

        fs::path capturePath()
        {
            return captureDirectory() / "qwen4_tiny_moe_reference.safetensors";
        }

        fs::path constantsPath()
        {
            return captureDirectory() / "qwen4_tiny_moe_ngram_constants.txt";
        }

        fs::path weightsPath( TensorDataType precision )
        {
            return captureDirectory() / ( precision == TensorDataType::BF16 ? "qwen4_tiny_moe_bf16.bin" : "qwen4_tiny_moe_fp32.bin" );
        }

        std::map<std::string, std::string> readConstants()
        {
            std::map<std::string, std::string> values;
            std::ifstream file( constantsPath() );
            std::string line;

            while ( std::getline( file, line ) )
            {
                const auto equals = line.find( '=' );

                if ( equals != std::string::npos )
                    values[ line.substr( 0, equals ) ] = line.substr( equals + 1 );
            }

            return values;
        }

        /// The tiny reference's geometry, with layer 1's n-gram hash constants from the capture's text file. The weights'
        /// metadata carries the same, but WeightsReader cannot yet read Qwen 4's per-layer keys (Qwen4-MoE.md 8, step 3).
        Qwen4Config tinyConfig()
        {
            const auto constants = readConstants();

            auto ngram = NgramEmbeddingConfig( 3, 8, 256, 5 ).withHashConstants(
                NgramEmbeddingConfig::splitIntegers( constants.at( "layer1.multipliers" ) ),
                NgramEmbeddingConfig::splitIntegers( constants.at( "layer1.head_vocab_sizes" ) ),
                NgramEmbeddingConfig::splitIntegers( constants.at( "layer1.head_offsets" ) ),
                static_cast<dim_t>( std::stoll( constants.at( "layer1.table_rows" ) ) ) );

            return Qwen4Config( 256, 4 )
                .withVocabularyLength( kVocabulary )
                .withMaxSequenceLength( 64 )
                .withRMSNormEpsilon( 1e-6f )
                .withEosTokenId( 5 )
                .withAttention( 4, 2, 128 )
                .withRoPE( 1e7f, 0.25f )
                .withFullAttentionLayers( { 3 } )
                .withIndexer( 4, 64, 8, 4 )
                .withDeltaNet( 2, 4, 128, 4 )
                .withStreams( 4, 32 )
                .withPerLayerEmbedding( 1, ngram, 4 )
                .withMixtureOfExperts( 8, 2, 64, 64 );
        }

        BuildContext networkContext( dim_t chunk )
        {
            return BuildContext( shape_t{ 1, kContext }, RuntimeMode::Inference ).withPrefillSize( chunk );
        }

        struct LogitError
        {
            double worst_absolute{ 0.0 };
            double relative_l2{ 0.0 };
        };

        LogitError compare( const float* actual, const float* expected )
        {
            LogitError error;
            double difference_squares = 0.0;
            double expected_squares = 0.0;

            for ( dim_t i = 0; i < kVocabulary; ++i )
            {
                const double difference = static_cast<double>( actual[ i ] ) - expected[ i ];

                error.worst_absolute = std::max( error.worst_absolute, std::fabs( difference ) );
                difference_squares += difference * difference;
                expected_squares += static_cast<double>( expected[ i ] ) * expected[ i ];
            }

            error.relative_l2 = std::sqrt( difference_squares / expected_squares );

            return error;
        }
    }

    template<typename TPrecisionTag>
    class Qwen4TransformerCudaTests : public ::testing::Test
    {
    protected:
        static constexpr TensorDataType P = TPrecisionTag::value;

        using NetworkType = Qwen4Transformer<DeviceType::Cuda, P>;

        void SetUp() override
        {
            if ( getDeviceCount( DeviceType::Cuda ) == 0 )
            {
                GTEST_SKIP() << "No CUDA device available";
            }

            if ( !fs::exists( capturePath() ) || !fs::exists( weightsPath( P ) ) || !fs::exists( constantsPath() ) )
            {
                GTEST_SKIP() << "Qwen 4 tiny reference not present at: " << capturePath().string();
            }

            context_ = createExecutionContext( Device::Cuda( 0 ) );

            Serialization::WeightsReader capture( capturePath() );

            const auto token_blob = capture.readTensorBlob<CpuMemoryResource>( "tokens" );
            tokens_.resize( static_cast<std::size_t>( token_blob.getMetadata().shape[ 0 ] ) );
            std::memcpy( tokens_.data(), token_blob.data(), tokens_.size() * sizeof( std::int32_t ) );

            const auto logits_blob = capture.readTensorBlob<CpuMemoryResource>( "dense.logits" );
            dense_logits_.resize( static_cast<std::size_t>( logits_blob.sizeBytes() / sizeof( float ) ) );
            std::memcpy( dense_logits_.data(), logits_blob.data(), logits_blob.sizeBytes() );

            ASSERT_EQ( static_cast<dim_t>( tokens_.size() ), kContext );
            ASSERT_EQ( static_cast<dim_t>( dense_logits_.size() ), kContext * kVocabulary );
        }

        std::unique_ptr<NetworkType> loadedNetwork( dim_t chunk )
        {
            auto network = std::make_unique<NetworkType>( "qwen4", tinyConfig(), Device::Cuda( 0 ) );
            network->build( networkContext( chunk ) );

            Serialization::WeightsReader weights( weightsPath( P ) );
            network->loadParameters( weights );


            return network;
        }

        DeviceTokens deviceTokens( dim_t first, dim_t count )
        {
            HostTokens host( Device::Cpu(), shape_t{ 1, count } );
            std::copy( tokens_.begin() + first, tokens_.begin() + first + count, host.data() );

            DeviceTokens device( Device::Cuda( 0 ), shape_t{ 1, count } );
            copy( host, device );

            return device;
        }

        std::vector<float> hostLogits( NetworkType& network, const typename NetworkType::TensorType& logits )
        {
            network.synchronize();

            auto host = toHost<TensorDataType::FP32>( logits, context_.get() );
            context_->synchronize();

            return std::vector<float>( host.data(), host.data() + host.size() );
        }

        /// Logits at @p position against the dense reference; folds the result into the worst seen.
        void expectPosition( const std::vector<float>& actual, dim_t position, const char* path )
        {
            ASSERT_EQ( static_cast<dim_t>( actual.size() ), kVocabulary );

            const LogitError error = compare( actual.data(), dense_logits_.data() + position * kVocabulary );

            worst_absolute_ = std::max( worst_absolute_, error.worst_absolute );
            worst_relative_l2_ = std::max( worst_relative_l2_, error.relative_l2 );

            if constexpr ( P == TensorDataType::FP32 )
            {
                EXPECT_LE( error.worst_absolute, kFp32Absolute ) << path << " position " << position;
            }
            else
            {
                EXPECT_LE( error.worst_absolute, kBf16Absolute ) << path << " position " << position;
                EXPECT_LE( error.relative_l2, kBf16RelativeL2 ) << path << " position " << position;
            }
        }

        void report( const char* path ) const
        {
            std::cout << std::format( "[ {} {} ] worst absolute {:.3e}, worst relative L2 {:.3e}\n",
                TPrecisionTag::name, path, worst_absolute_, worst_relative_l2_ );
        }

        /// Every prefix of the sequence prefilled from position 0, each one's last logits against the reference. A network
        /// for each prefix: after resetKvCache the attention refuses the next prefill (Issues/Untriaged.md).
        void expectEveryPrefix( dim_t chunk, const char* path )
        {
            for ( dim_t length = 1; length <= kContext; ++length )
            {
                auto network = loadedNetwork( chunk );

                const auto input = deviceTokens( 0, length );
                expectPosition( hostLogits( *network, network->prefill( input ) ), length - 1, path );
            }

            report( path );
        }

        /// The capture's steps: two chunks to position 23, then a decode step for each later token, written into one input
        /// tensor as a generation loop writes it.
        std::vector<std::vector<float>> captureSteps( NetworkType& network )
        {
            std::vector<std::vector<float>> logits;

            const auto prompt = deviceTokens( 0, kFirstDecode );
            logits.push_back( hostLogits( network, network.prefill( prompt ) ) );

            DeviceTokens input( Device::Cuda( 0 ), shape_t{ 1, 1 } );

            for ( dim_t position = kFirstDecode; position < kContext; ++position )
            {
                copy( deviceTokens( position, 1 ), input, context_.get() );
                context_->synchronize();

                logits.push_back( hostLogits( network, network.decode( input, position ) ) );
            }

            return logits;
        }

        std::unique_ptr<IExecutionContext> context_;
        std::vector<std::int32_t> tokens_;
        std::vector<float> dense_logits_;
        double worst_absolute_{ 0.0 };
        double worst_relative_l2_{ 0.0 };
    };

    TYPED_TEST_SUITE( Qwen4TransformerCudaTests, NetworkPrecisions, PrecisionNames );

    // ====================================================================
    // A. Construction
    // ====================================================================

    TYPED_TEST( Qwen4TransformerCudaTests, Construct_HasTheConvertersNames )
    {
        typename TestFixture::NetworkType network( "qwen4", tinyConfig(), Device::Cuda( 0 ) );

        for ( const char* path : { "temb", "tf_layer_0", "tf_layer_1.ple", "tf_layer_1.ple.ngram", "tf_layer_3.fc_qkv_proj",
                                   "final_mixer", "lm_head" } )
        {
            EXPECT_NE( network.findComponent( path ), nullptr ) << path;
        }

        EXPECT_EQ( network.tryFindComponent( "tf_layer_0.ple" ), nullptr );
        EXPECT_EQ( network.tryFindComponent( "final_mixer.fc_inject" ), nullptr );
    }

    // ====================================================================
    // B. The Qwen 4 reference gate
    // ====================================================================

    // One chunk holds the whole sequence: every prefix is one prefill.
    TYPED_TEST( Qwen4TransformerCudaTests, WholePrefill_EveryPositionMatchesTheReference )
    {
        this->expectEveryPrefix( kContext, "whole prefill" );
    }

    // At the capture's chunk, every prefix past 13 tokens crosses a chunk boundary: the KV cache, the recurrent states,
    // the convolution windows and the n-gram history carry across it.
    TYPED_TEST( Qwen4TransformerCudaTests, ChunkedPrefill_EveryPositionMatchesTheReference )
    {
        this->expectEveryPrefix( kCaptureChunk, "chunked prefill" );
    }

    // The capture's two chunks, then each decode step called.
    TYPED_TEST( Qwen4TransformerCudaTests, Decode_EveryStepMatchesTheReference )
    {
        auto network = this->loadedNetwork( kCaptureChunk );
        const auto logits = this->captureSteps( *network );

        for ( std::size_t i = 0; i < logits.size(); ++i )
            this->expectPosition( logits[ i ], kFirstDecode - 1 + static_cast<dim_t>( i ), "decode" );

        this->report( "decode" );
    }

    // The same steps with decode replay on: the third step checks a replay against a called step from the same state,
    // which holds and puts back the recurrent states and the n-gram history, and every later step is replayed. Replay
    // stays on, and every step equals the called network's bit for bit.
    TYPED_TEST( Qwen4TransformerCudaTests, Decode_ReplayedEqualsCalled )
    {
        auto called = this->loadedNetwork( kCaptureChunk );
        auto replayed = this->loadedNetwork( kCaptureChunk );
        replayed->setDecodeReplay( true );

        const auto expected = this->captureSteps( *called );
        const auto actual = this->captureSteps( *replayed );

        EXPECT_TRUE( replayed->isDecodeReplayed() );
        ASSERT_EQ( actual.size(), expected.size() );

        for ( std::size_t i = 0; i < actual.size(); ++i )
        {
            EXPECT_EQ( std::memcmp( actual[ i ].data(), expected[ i ].data(), actual[ i ].size() * sizeof( float ) ), 0 )
                << "position " << kFirstDecode - 1 + static_cast<dim_t>( i );
        }
    }

    // ====================================================================
    // C. Memory prediction agrees with the allocation
    // ====================================================================

    TYPED_TEST( Qwen4TransformerCudaTests, GetRequiredMemory_CoversWhatBuildAllocates )
    {
        const BuildContext context = networkContext( kCaptureChunk ).withAllocationGranularity( allocationGranularity( Device::Cuda( 0 ) ) );

        typename TestFixture::NetworkType network( "qwen4", tinyConfig(), Device::Cuda( 0 ) );
        const MemoryStats predicted = network.getRequiredMemory( context );

        network.build( context );
        const MemoryStats built = network.getMemoryStats();

        EXPECT_EQ( predicted.device_parameter_bytes, built.device_parameter_bytes );
        EXPECT_EQ( predicted.host_parameter_bytes, built.host_parameter_bytes );
        EXPECT_EQ( predicted.device_state_bytes, built.device_state_bytes );
    }
}
