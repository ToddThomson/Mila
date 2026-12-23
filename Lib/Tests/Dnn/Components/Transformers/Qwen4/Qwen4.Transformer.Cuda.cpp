/**
 * @file Qwen4.Transformer.Cuda.cpp
 * @brief Qwen4Transformer on CUDA, FP32 and BF16: the tiny reference's logits at every position, through a whole
 * prefill, the capture's two chunks and each decode step, called and replayed, and after a return to a saved position
 * or a saved conversation.
 *
 * The gate of Specifications/Models/Qwen4-MoE.md phase C, step 6, and step 7's for the n-gram table in its file. The
 * reference is
 * Lib/Tools/Converters/Qwen4/hf_qwen4_tiny_reference.py --variant moe: `full.logits` is HuggingFace's run of the whole
 * sequence with the indexer selecting, so every position from 11 on attends only part of what it sees (Qwen4.md 3.3),
 * and the weights are the converter's file of the same checkpoint. Each test skips when its input is absent.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <iostream>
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

        // The saved position lies inside the indexer's open block (positions 12 to 15), and the tokens decoded past it
        // complete that block and the next, so a return to it puts back slots a later write reused.
        constexpr dim_t kSavedPosition = 14;
        constexpr dim_t kOtherEnd = 20;

        // FP32 logits against FP32 logits, absolute: the largest logit is 1.4. BF16 rounds every weight and activation:
        // its worst logit error is 0.037 and its worst relative L2 0.040 (measured 2026-12-20), and every gross wiring
        // fault moves the logits by 1.0 or more. A top-token check is not one: at position 15 the reference's top two
        // logits differ by 0.0007, a tie at BF16. The final mixer's fc_up zeroed moves the logits by 0.043, inside BF16's
        // own error; FP32 fails it at 430 times its bound.
        struct Fp32Precision
        {
            static constexpr TensorDataType value = TensorDataType::FP32;
            static constexpr const char* name = "Fp32";
            using KvCache = Quant::KvCache::NoKvCompression;
        };

        struct Bf16Precision
        {
            static constexpr TensorDataType value = TensorDataType::BF16;
            static constexpr const char* name = "Bf16";
            using KvCache = Quant::KvCache::NoKvCompression;
        };

        // BF16 over the FP8 KV cache, the indexer's keys at BF16 (Models/Qwen4-MoE.md 9.9).
        struct Fp8KvCachePrecision
        {
            static constexpr TensorDataType value = TensorDataType::BF16;
            static constexpr const char* name = "Fp8KvCache";
            using KvCache = Quant::KvCache::PerTokenKvFp8<>;
        };

        constexpr double kFp32Absolute = 1e-4;
        constexpr double kBf16Absolute = 1e-1;
        constexpr double kBf16RelativeL2 = 1e-1;

        using NetworkPrecisions = ::testing::Types<Fp32Precision, Bf16Precision, Fp8KvCachePrecision>;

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

        fs::path weightsPath( TensorDataType precision )
        {
            return captureDirectory() / ( precision == TensorDataType::BF16 ? "qwen4_tiny_moe_bf16.bin" : "qwen4_tiny_moe_fp32.bin" );
        }

        /// The same weights converted with --ngram-table-files: every tensor but the n-gram table, which is in its own file.
        fs::path tableFilesWeightsPath( TensorDataType precision )
        {
            return captureDirectory() / ( precision == TensorDataType::BF16
                ? "qwen4_tiny_moe_bf16_table_files.bin" : "qwen4_tiny_moe_fp32_table_files.bin" );
        }

        fs::path tableFilePath()
        {
            return captureDirectory() / "ngram_table.tf_layer_1.safetensors";
        }

        /// The tiny reference's geometry, as a load reads it from the weights' settings.
        Qwen4Config tinyConfig()
        {
            return Qwen4Config::fromModelSettings( Serialization::WeightsReader( weightsPath( TensorDataType::FP32 ) ).getModelSettings() );
        }

        /// FP8 E4M3 (the fn variant: no infinities, one NaN pattern) to float, exactly.
        float decodeE4M3( std::uint8_t byte )
        {
            const int sign = byte >> 7;
            const int exponent = ( byte >> 3 ) & 0xF;
            const int mantissa = byte & 0x7;

            if ( exponent == 0xF && mantissa == 0x7 )
            {
                return std::nanf( "" );
            }

            const float magnitude = exponent == 0
                ? std::ldexp( static_cast<float>( mantissa ) / 8.0f, -6 )
                : std::ldexp( 1.0f + static_cast<float>( mantissa ) / 8.0f, exponent - 7 );

            return sign ? -magnitude : magnitude;
        }

        /// The table file's values, dequantized on the host: what the device computes from its rows.
        std::vector<float> dequantizedTable()
        {
            Serialization::WeightsReader reader( tableFilePath() );

            const auto weight = reader.readTensorBlob<CpuMemoryResource>( "weight" );
            const auto scale_blob = reader.readTensorBlob<CpuMemoryResource>( "weight_scale" );

            float scale = 0.0f;
            std::memcpy( &scale, scale_blob.data(), sizeof( float ) );

            const auto* bytes = static_cast<const std::uint8_t*>( static_cast<const void*>( weight.data() ) );
            std::vector<float> table( weight.sizeBytes() );

            for ( std::size_t i = 0; i < table.size(); ++i )
            {
                table[ i ] = decodeE4M3( bytes[ i ] ) * scale;
            }

            return table;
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

        using NetworkType = Qwen4Transformer<DeviceType::Cuda, P, Quant::Weight::NoWeightQuant, EmbeddingTableResidency::Device,
            typename TPrecisionTag::KvCache>;
        using FileTablesNetworkType = Qwen4Transformer<DeviceType::Cuda, P, Quant::Weight::NoWeightQuant, EmbeddingTableResidency::File,
            typename TPrecisionTag::KvCache>;

        void SetUp() override
        {
            if ( getDeviceCount( DeviceType::Cuda ) == 0 )
            {
                GTEST_SKIP() << "No CUDA device available";
            }

            if ( !fs::exists( capturePath() ) || !fs::exists( weightsPath( P ) ) || !fs::exists( weightsPath( TensorDataType::FP32 ) ) )
            {
                GTEST_SKIP() << "Qwen 4 tiny reference not present at: " << capturePath().string();
            }

            context_ = createExecutionContext( Device::Cuda( 0 ) );

            Serialization::WeightsReader capture( capturePath() );

            const auto token_blob = capture.readTensorBlob<CpuMemoryResource>( "tokens" );
            tokens_.resize( static_cast<std::size_t>( token_blob.getMetadata().shape[ 0 ] ) );
            std::memcpy( tokens_.data(), token_blob.data(), tokens_.size() * sizeof( std::int32_t ) );

            const auto logits_blob = capture.readTensorBlob<CpuMemoryResource>( "full.logits" );
            reference_logits_.resize( static_cast<std::size_t>( logits_blob.sizeBytes() / sizeof( float ) ) );
            std::memcpy( reference_logits_.data(), logits_blob.data(), logits_blob.sizeBytes() );

            ASSERT_EQ( static_cast<dim_t>( tokens_.size() ), kContext );
            ASSERT_EQ( static_cast<dim_t>( reference_logits_.size() ), kContext * kVocabulary );
        }

        std::unique_ptr<NetworkType> loadedNetwork( dim_t chunk )
        {
            auto network = std::make_unique<NetworkType>( "qwen4", tinyConfig(), Device::Cuda( 0 ) );
            network->build( networkContext( chunk ) );

            Serialization::WeightsReader weights( weightsPath( P ) );
            network->loadParameters( weights );

            return network;
        }

        /// The network with its n-gram table in the table file, the rest from the weights converted without it.
        std::unique_ptr<FileTablesNetworkType> loadedFileTablesNetwork( dim_t chunk )
        {
            auto network = std::make_unique<FileTablesNetworkType>( "qwen4", tinyConfig(), Device::Cuda( 0 ) );
            network->build( networkContext( chunk ) );

            Serialization::WeightsReader weights( tableFilesWeightsPath( P ) );
            network->loadParameters( weights );
            network->mapNgramTables( Serialization::PackageFiles::inDirectory( captureDirectory() ) );

            return network;
        }

        /// The network with its table on the device holding the table file's values, dequantized on the host.
        std::unique_ptr<NetworkType> loadedNetworkWithTheFileTable( dim_t chunk )
        {
            auto network = loadedNetwork( chunk );

            auto* table = static_cast<Tensor<P, CudaDeviceMemoryResource>*>(
                network->findComponent( "tf_layer_1.ple.ngram" )->getParameters().at( 0 ) );
            const std::vector<float> values = dequantizedTable();

            EXPECT_EQ( static_cast<std::size_t>( table->size() ), values.size() );

            Tensor<TensorDataType::FP32, CpuMemoryResource> host( Device::Cpu(), table->shape() );
            std::memcpy( host.data(), values.data(), values.size() * sizeof( float ) );

            copy( host, *table, context_.get() );
            context_->synchronize();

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

        /// Tokens other than the sequence's at the same positions: what another reply would have written.
        DeviceTokens otherTokens( dim_t first, dim_t count )
        {
            HostTokens host( Device::Cpu(), shape_t{ 1, count } );

            for ( dim_t i = 0; i < count; ++i )
                host.data()[ i ] = ( tokens_[ first + i ] + 101 ) % static_cast<std::int32_t>( kVocabulary );

            DeviceTokens device( Device::Cuda( 0 ), shape_t{ 1, count } );
            copy( host, device );

            return device;
        }

        /// Decode another reply's tokens over [first, end), from a network holding [0, first).
        template<typename TNetwork>
        void decodeOtherReply( TNetwork& network, dim_t first, dim_t end )
        {
            DeviceTokens input( Device::Cuda( 0 ), shape_t{ 1, 1 } );

            for ( dim_t position = first; position < end; ++position )
            {
                copy( otherTokens( position, 1 ), input, context_.get() );
                context_->synchronize();

                ( void )network.decode( input, position );
            }

            network.synchronize();
        }

        /// From a network holding [0, @p from): the prompt prefilled from there to the capture's first decode, then each
        /// later token decoded; the logits of position 23 on, as captureSteps returns them.
        template<typename TNetwork>
        std::vector<std::vector<float>> continueFrom( TNetwork& network, dim_t from )
        {
            std::vector<std::vector<float>> logits;

            const auto prompt = deviceTokens( 0, kFirstDecode );
            logits.push_back( hostLogits( network, network.prefillFrom( prompt, from ) ) );

            DeviceTokens input( Device::Cuda( 0 ), shape_t{ 1, 1 } );

            for ( dim_t position = kFirstDecode; position < kContext; ++position )
            {
                copy( deviceTokens( position, 1 ), input, context_.get() );
                context_->synchronize();

                logits.push_back( hostLogits( network, network.decode( input, position ) ) );
            }

            return logits;
        }

        /// The capture's prompt up to the saved position, saved, then another reply decoded past it.
        template<typename TNetwork>
        void saveThenDecodeAnotherReply( TNetwork& network )
        {
            ( void )network.prefill( deviceTokens( 0, kSavedPosition ) );
            EXPECT_EQ( network.savePosition(), kSavedPosition );

            decodeOtherReply( network, kSavedPosition, kOtherEnd );
        }

        void expectSteps( const std::vector<std::vector<float>>& logits, const char* path )
        {
            for ( std::size_t i = 0; i < logits.size(); ++i )
                expectPosition( logits[ i ], kFirstDecode - 1 + static_cast<dim_t>( i ), path );

            report( path );
        }

        template<typename TNetwork>
        std::vector<float> hostLogits( TNetwork& network, const typename TNetwork::TensorType& logits )
        {
            network.synchronize();

            auto host = toHost<TensorDataType::FP32>( logits, context_.get() );
            context_->synchronize();

            return std::vector<float>( host.data(), host.data() + host.size() );
        }

        /// Logits at @p position against the reference; folds the result into the worst seen.
        void expectPosition( const std::vector<float>& actual, dim_t position, const char* path )
        {
            ASSERT_EQ( static_cast<dim_t>( actual.size() ), kVocabulary );

            const LogitError error = compare( actual.data(), reference_logits_.data() + position * kVocabulary );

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
        template<typename TNetwork>
        std::vector<std::vector<float>> captureSteps( TNetwork& network )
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
        std::vector<float> reference_logits_;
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
    // C. The n-gram table in its file (Models/Qwen4-MoE.md 8, step 7)
    // ====================================================================

    // Every row read from the file equals the same values held on the device: the capture's prefill, then each decode
    // step, its rows read by onPrepareDecode outside the step. Bit for bit.
    TYPED_TEST( Qwen4TransformerCudaTests, FileTables_EqualTheSameValuesOnTheDevice )
    {
        if ( !fs::exists( tableFilesWeightsPath( TestFixture::P ) ) || !fs::exists( tableFilePath() ) )
        {
            GTEST_SKIP() << "Qwen 4 tiny table-file weights not present at: " << tableFilesWeightsPath( TestFixture::P ).string();
        }

        auto on_device = this->loadedNetworkWithTheFileTable( kCaptureChunk );
        auto from_file = this->loadedFileTablesNetwork( kCaptureChunk );

        const auto expected = this->captureSteps( *on_device );
        const auto actual = this->captureSteps( *from_file );

        ASSERT_EQ( actual.size(), expected.size() );

        for ( std::size_t i = 0; i < actual.size(); ++i )
        {
            EXPECT_EQ( std::memcmp( actual[ i ].data(), expected[ i ].data(), actual[ i ].size() * sizeof( float ) ), 0 )
                << "position " << kFirstDecode - 1 + static_cast<dim_t>( i );
        }
    }

    // The same with decode replay on: the self-check runs onPrepareDecode before both of its runs, every later step is
    // replayed after its rows are read, replay stays on, and each step equals the called network's bit for bit.
    TYPED_TEST( Qwen4TransformerCudaTests, FileTables_ReplayedEqualsCalled )
    {
        if ( !fs::exists( tableFilesWeightsPath( TestFixture::P ) ) || !fs::exists( tableFilePath() ) )
        {
            GTEST_SKIP() << "Qwen 4 tiny table-file weights not present at: " << tableFilesWeightsPath( TestFixture::P ).string();
        }

        auto called = this->loadedFileTablesNetwork( kCaptureChunk );
        auto replayed = this->loadedFileTablesNetwork( kCaptureChunk );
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
    // D. Prefix reuse and a saved conversation (Qwen4.md phase 5)
    // ====================================================================

    // Another reply decoded past the saved position, then a return to it and the prompt prefilled on from there: the
    // DeltaNet states, the per-layer embeddings' histories and windows, and the indexers' open blocks put back, so every
    // later position equals the reference.
    TYPED_TEST( Qwen4TransformerCudaTests, RewindToSavedPosition_ContinuesAsTheReference )
    {
        auto network = this->loadedNetwork( kCaptureChunk );
        this->saveThenDecodeAnotherReply( *network );

        ASSERT_TRUE( network->rewindKvCache( kSavedPosition ) );

        this->expectSteps( this->continueFrom( *network, kSavedPosition ), "rewind" );
    }

    // The same with decode replay on: the other reply's steps record the decode, the return to the saved position puts
    // the state back into the same memory, and the replayed steps after it equal the reference.
    TYPED_TEST( Qwen4TransformerCudaTests, RewindToSavedPosition_ReplayedContinuesAsTheReference )
    {
        auto network = this->loadedNetwork( kCaptureChunk );
        network->setDecodeReplay( true );
        this->saveThenDecodeAnotherReply( *network );

        ASSERT_TRUE( network->rewindKvCache( kSavedPosition ) );

        this->expectSteps( this->continueFrom( *network, kSavedPosition ), "rewind replayed" );
        EXPECT_TRUE( network->isDecodeReplayed() );
    }

    // The same position kept as a shared prefix while another prompt runs past it and saves its own end: both are held,
    // the return is to the prefix, and every later position equals the reference.
    TYPED_TEST( Qwen4TransformerCudaTests, ReturnToTheSharedPrefix_PastAnotherPromptsEnd_ContinuesAsTheReference )
    {
        auto network = this->loadedNetwork( kCaptureChunk );

        ( void )network->prefill( this->deviceTokens( 0, kSavedPosition ) );
        EXPECT_EQ( network->savePosition( SavedPosition::SharedPrefix ), kSavedPosition );

        this->decodeOtherReply( *network, kSavedPosition, kSavedPosition + 3 );
        EXPECT_EQ( network->savePosition(), kSavedPosition + 3 );
        this->decodeOtherReply( *network, kSavedPosition + 3, kOtherEnd );

        ModelState state;
        network->saveState( state );
        network->synchronize();
        ( void )network->prefill( this->otherTokens( 0, kOtherEnd ) );
        network->restoreState( state );

        EXPECT_EQ( network->savedPosition( SavedPosition::PromptEnd ), kSavedPosition + 3 );
        ASSERT_TRUE( network->rewindKvCache( kSavedPosition ) );

        this->expectSteps( this->continueFrom( *network, kSavedPosition ), "shared prefix" );
        EXPECT_EQ( network->savedPosition( SavedPosition::SharedPrefix ), kSavedPosition );
        EXPECT_EQ( network->savedPosition( SavedPosition::PromptEnd ), -1 );
    }

    // A recurrent state cannot drop a suffix, so any position but the saved one is refused, and a refusal changes
    // nothing: the saved position is still there to return to.
    TYPED_TEST( Qwen4TransformerCudaTests, RewindToAnotherPosition_IsRefusedAndChangesNothing )
    {
        auto network = this->loadedNetwork( kCaptureChunk );
        this->saveThenDecodeAnotherReply( *network );

        EXPECT_FALSE( network->rewindKvCache( kSavedPosition - 1 ) );
        EXPECT_FALSE( network->rewindKvCache( 16 ) );
        ASSERT_TRUE( network->rewindKvCache( kSavedPosition ) );

        this->expectSteps( this->continueFrom( *network, kSavedPosition ), "rewind after refusals" );
    }

    // A prefill that writes inside the saved prefix leaves nothing to return to.
    TYPED_TEST( Qwen4TransformerCudaTests, PrefillInsideTheSavedPrefix_DiscardsIt )
    {
        auto network = this->loadedNetwork( kCaptureChunk );
        this->saveThenDecodeAnotherReply( *network );

        ( void )network->prefill( this->otherTokens( 0, kOtherEnd ) );
        network->synchronize();

        EXPECT_FALSE( network->rewindKvCache( kSavedPosition ) );
    }

    // The capture's prompt saved into a ModelState, another conversation prefilled in its place, then the state put
    // back: every cache row, indexer key, DeltaNet state and per-layer embedding comes back, and each later decode step
    // equals the reference.
    TYPED_TEST( Qwen4TransformerCudaTests, SaveAndRestoreState_ContinuesAsTheReference )
    {
        auto network = this->loadedNetwork( kCaptureChunk );

        std::vector<std::vector<float>> logits;
        logits.push_back( this->hostLogits( *network, network->prefill( this->deviceTokens( 0, kFirstDecode ) ) ) );

        ModelState state;
        network->saveState( state );
        network->synchronize();

        EXPECT_EQ( state.cached_length, kFirstDecode );

        ( void )network->prefill( this->otherTokens( 0, kOtherEnd ) );
        network->synchronize();

        network->restoreState( state );

        DeviceTokens input( Device::Cuda( 0 ), shape_t{ 1, 1 } );

        for ( dim_t position = kFirstDecode; position < kContext; ++position )
        {
            copy( this->deviceTokens( position, 1 ), input, this->context_.get() );
            this->context_->synchronize();

            logits.push_back( this->hostLogits( *network, network->decode( input, position ) ) );
        }

        this->expectSteps( logits, "restored state" );
    }

    // The saved position moves into the state with the conversation and comes back with it: after the round trip the
    // return to it continues as the reference, while the network held no saved position in between.
    TYPED_TEST( Qwen4TransformerCudaTests, SaveAndRestoreState_CarriesTheSavedPosition )
    {
        auto network = this->loadedNetwork( kCaptureChunk );
        this->saveThenDecodeAnotherReply( *network );

        ModelState state;
        network->saveState( state );
        network->synchronize();

        EXPECT_EQ( state.saved_positions[ indexOf( SavedPosition::PromptEnd ) ], kSavedPosition );
        EXPECT_FALSE( network->rewindKvCache( kSavedPosition ) );

        ( void )network->prefill( this->otherTokens( 0, kOtherEnd ) );
        network->synchronize();

        network->restoreState( state );

        ASSERT_TRUE( network->rewindKvCache( kSavedPosition ) );

        this->expectSteps( this->continueFrom( *network, kSavedPosition ), "restored saved position" );
    }

    // ====================================================================
    // E. Memory prediction agrees with the allocation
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

    // One slot set serves every layer (Qwen4BlockWorkspace): every block, of either kind, writes its output to the same
    // memory, and the network's activations do not grow with its layers.
    TYPED_TEST( Qwen4TransformerCudaTests, Blocks_ShareOneWorkspace )
    {
        auto network = this->loadedNetwork( kContext );

        std::vector<std::pair<std::string, const void*>> outputs;

        const std::size_t observed = network->observe( "*tf_layer_*", ComputePassMask::inference(),
            [&]( std::string_view path, ComputePass, std::string_view stage, const ITensor& value )
            {
                const std::string_view last = path.substr( path.rfind( '.' ) + 1 );

                if ( stage == "output" && last.starts_with( "tf_layer_" ) )
                    outputs.emplace_back( std::string( path ), value.rawData() );
            } );

        ASSERT_GT( observed, 0u );

        ( void )network->prefill( this->deviceTokens( 0, kFirstDecode ) );
        network->synchronize();
        network->stopObserving();

        ASSERT_EQ( static_cast<dim_t>( outputs.size() ), tinyConfig().getNumLayers() );

        for ( const auto& [ path, address ] : outputs )
            EXPECT_EQ( address, outputs.front().second ) << path << " writes its own output";
    }
}
