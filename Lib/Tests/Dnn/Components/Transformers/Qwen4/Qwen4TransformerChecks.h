/**
 * @file Qwen4TransformerChecks.h
 * @brief The checks of Qwen4Transformer every backend runs: the tiny reference's logits at every position, through a whole
 * prefill, the capture's two chunks and each decode step, called and replayed, after a return to a saved position or a saved
 * conversation, and the draft head's guesses. Qwen4.Transformer.Cuda.cpp and Qwen4.Transformer.Metal.cpp name the device
 * and the precisions.
 *
 * The gate of Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md phase C, step 6, and step 7's for the n-gram table in its file. The
 * reference is
 * Lib/Tools/Converters/Qwen4/hf_qwen4_tiny_reference.py --variant moe: `full.logits` is HuggingFace's run of the whole
 * sequence with the indexer selecting, so every position from 11 on attends only part of what it sees (Qwen4.md 3.3),
 * and the weights are the converter's file of the same checkpoint. Each test skips when its input is absent.
 *
 * Include after `import Mila;` and after these, in the namespace below: kDeviceType, DeviceMemoryResource, testDevice(),
 * kReplays (whether the backend replays a decode step it is asked to) and NetworkPrecisions, the types tested, each with a
 * value, a name and a KvCache.
 */

#pragma once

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

namespace Mila::Tests::Dnn::Components::Transformers::Qwen4
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;

    namespace
    {
        namespace fs = std::filesystem;

        using HostTokens = Tensor<TensorDataType::INT32, CpuMemoryResource>;
        using DeviceTokens = Tensor<TensorDataType::INT32, DeviceMemoryResource>;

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
        constexpr double kFp32Absolute = 1e-4;
        constexpr double kBf16Absolute = 1e-1;
        constexpr double kBf16RelativeL2 = 1e-1;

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

        /// The tiny draft head and what it drafts, written by Tools/Converters/Qwen4/tiny_draft_head_reference.py.
        fs::path draftHeadWeightsPath( TensorDataType precision )
        {
            return captureDirectory() / ( precision != TensorDataType::FP32
                ? "qwen4_tiny_moe_drafter_bf16.bin" : "qwen4_tiny_moe_drafter_fp32.bin" );
        }

        fs::path draftReferencePath()
        {
            return captureDirectory() / "qwen4_tiny_moe_drafter_reference.safetensors";
        }

        fs::path weightsPath( TensorDataType precision )
        {
            return captureDirectory() / ( precision != TensorDataType::FP32 ? "qwen4_tiny_moe_bf16.bin" : "qwen4_tiny_moe_fp32.bin" );
        }

        /// The same weights converted with --ngram-table-files: every tensor but the n-gram table, which is in its own file.
        fs::path tableFilesWeightsPath( TensorDataType precision )
        {
            return captureDirectory() / ( precision != TensorDataType::FP32
                ? "qwen4_tiny_moe_bf16_table_files.bin" : "qwen4_tiny_moe_fp32_table_files.bin" );
        }

        fs::path tableFilePath()
        {
            return captureDirectory() / "ngram_table.tf_layer_1.safetensors";
        }

        /// The tiny reference's geometry, as a load reads it from the weights' settings.
        Qwen4Config tinyConfig( dim_t decode_tokens = 1 )
        {
            return Qwen4Config::fromModelSettings( Serialization::WeightsReader( weightsPath( TensorDataType::FP32 ) ).getModelSettings() )
                .withDecodeTokens( decode_tokens );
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
    class Qwen4TransformerTests : public ::testing::Test
    {
    protected:
        static constexpr TensorDataType P = TPrecisionTag::value;

        using NetworkType = Qwen4Transformer<kDeviceType, P, Quant::Weight::NoWeightQuant, EmbeddingTableResidency::Device,
            typename TPrecisionTag::KvCache>;
        using FileTablesNetworkType = Qwen4Transformer<kDeviceType, P, Quant::Weight::NoWeightQuant, EmbeddingTableResidency::File,
            typename TPrecisionTag::KvCache>;

        void SetUp() override
        {
            if ( getDeviceCount( kDeviceType ) == 0 )
            {
                GTEST_SKIP() << "No " << deviceTypeToString( kDeviceType ) << " device available";
            }

            if ( !fs::exists( capturePath() ) || !fs::exists( weightsPath( P ) ) || !fs::exists( weightsPath( TensorDataType::FP32 ) ) )
            {
                GTEST_SKIP() << "Qwen 4 tiny reference not present at: " << capturePath().string();
            }

            context_ = createExecutionContext( testDevice() );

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

        std::unique_ptr<NetworkType> loadedNetwork( dim_t chunk, dim_t decode_tokens = 1 )
        {
            auto network = std::make_unique<NetworkType>( "qwen4", tinyConfig( decode_tokens ), testDevice() );
            network->build( networkContext( chunk ) );

            Serialization::WeightsReader weights( weightsPath( P ) );
            network->loadParameters( weights );

            return network;
        }

        /// The network with its n-gram table in the table file, the rest from the weights converted without it.
        std::unique_ptr<FileTablesNetworkType> loadedFileTablesNetwork( dim_t chunk, dim_t decode_tokens = 1 )
        {
            auto network = std::make_unique<FileTablesNetworkType>( "qwen4", tinyConfig( decode_tokens ), testDevice() );
            network->build( networkContext( chunk ) );

            Serialization::WeightsReader weights( tableFilesWeightsPath( P ) );
            network->loadParameters( weights );
            network->mapNgramTables( Serialization::PackageFiles::inDirectory( captureDirectory() ) );

            return network;
        }

        /// The network with its table on the device holding the table file's values, dequantized on the host.
        std::unique_ptr<NetworkType> loadedNetworkWithTheFileTable( dim_t chunk, dim_t decode_tokens = 1 )
        {
            auto network = loadedNetwork( chunk, decode_tokens );

            auto* table = static_cast<Tensor<P, DeviceMemoryResource>*>(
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

            DeviceTokens device( testDevice(), shape_t{ 1, count } );
            copy( host, device );

            return device;
        }

        /// Tokens other than the sequence's at the same positions, after @p kept of its own: what another reply would have
        /// written, or a draft that went wrong there.
        DeviceTokens otherTokens( dim_t first, dim_t count, dim_t kept = 0, std::int32_t shift = 101 )
        {
            HostTokens host( Device::Cpu(), shape_t{ 1, count } );

            for ( dim_t i = 0; i < count; ++i )
                host.data()[ i ] = ( tokens_[ first + i ] + ( i < kept ? 0 : shift ) ) % static_cast<std::int32_t>( kVocabulary );

            DeviceTokens device( testDevice(), shape_t{ 1, count } );
            copy( host, device );

            return device;
        }

        /// Decode another reply's tokens over [first, end), from a network holding [0, first).
        template<typename TNetwork>
        void decodeOtherReply( TNetwork& network, dim_t first, dim_t end )
        {
            DeviceTokens input( testDevice(), shape_t{ 1, 1 } );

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

            DeviceTokens input( testDevice(), shape_t{ 1, 1 } );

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

            if ( least_exact_ == TensorDataType::FP32 )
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

            DeviceTokens input( testDevice(), shape_t{ 1, 1 } );

            for ( dim_t position = kFirstDecode; position < kContext; ++position )
            {
                copy( deviceTokens( position, 1 ), input, context_.get() );
                context_->synchronize();

                logits.push_back( hostLogits( network, network.decode( input, position ) ) );
            }

            return logits;
        }

        /// The sequence's first @p prompt tokens prefilled, then every later one decoded @p rows at a time, written into
        /// one input tensor; a run that does not fill the last call is left out. Each decoded position's logits, in order.
        template<typename TNetwork>
        std::vector<std::vector<float>> decodeRuns( TNetwork& network, dim_t prompt, dim_t rows )
        {
            std::vector<std::vector<float>> logits;
            ( void )network.prefill( deviceTokens( 0, prompt ) );

            DeviceTokens input( testDevice(), shape_t{ 1, rows } );

            for ( dim_t position = prompt; position + rows <= kContext; position += rows )
            {
                copy( deviceTokens( position, rows ), input, context_.get() );
                context_->synchronize();

                const auto run = hostLogits( network, network.decodeTokens( input, position ) );
                EXPECT_EQ( static_cast<dim_t>( run.size() ), rows * kVocabulary );

                for ( dim_t row = 0; row < rows; ++row )
                    logits.emplace_back( run.begin() + row * kVocabulary, run.begin() + ( row + 1 ) * kVocabulary );
            }

            return logits;
        }

        /// The sequence as a drafter decodes it, four tokens checked a round: each round's first ones are the sequence's,
        /// the rest are not and are dropped by a rewind to where they start. The logits of every token kept, in order.
        template<typename TNetwork>
        std::vector<std::vector<float>> draftedRounds( TNetwork& network, dim_t prompt )
        {
            constexpr dim_t kRow = 4;
            constexpr std::array<dim_t, 7> kAccepted{ 1, 3, 4, 2, 1, 4, 3 };

            std::vector<std::vector<float>> logits;
            ( void )network.prefill( deviceTokens( 0, prompt ) );

            DeviceTokens input( testDevice(), shape_t{ 1, kRow } );
            dim_t position = prompt;

            for ( std::size_t round = 0; position + kRow <= kContext; ++round )
            {
                const dim_t accepted = kAccepted[ round % kAccepted.size() ];

                copy( otherTokens( position, kRow, accepted ), input, context_.get() );
                context_->synchronize();

                const auto rows = hostLogits( network, network.decodeTokens( input, position ) );

                for ( dim_t row = 0; row < accepted; ++row )
                    logits.emplace_back( rows.begin() + row * kVocabulary, rows.begin() + ( row + 1 ) * kVocabulary );

                position += accepted;

                if ( accepted < kRow )
                    EXPECT_TRUE( network.rewindKvCache( position ) );
            }

            return logits;
        }

        static void expectBitIdentical( const std::vector<std::vector<float>>& actual, const std::vector<std::vector<float>>& expected,
            const std::string& what )
        {
            ASSERT_EQ( actual.size(), expected.size() ) << what;

            for ( std::size_t i = 0; i < actual.size(); ++i )
            {
                ASSERT_EQ( actual[ i ].size(), expected[ i ].size() ) << what;
                EXPECT_EQ( std::memcmp( actual[ i ].data(), expected[ i ].data(), actual[ i ].size() * sizeof( float ) ), 0 )
                    << what << ", decoded token " << i;
            }
        }

        /// The drafts after each position's token, as PyTorch makes them: [position - 1][draft].
        struct DraftReference
        {
            static constexpr dim_t kDrafts = 3;

            std::vector<std::int32_t> tokens;
            std::vector<float> probability;
            std::vector<float> margin;

            dim_t positions() const
            {
                return std::ssize( tokens ) / kDrafts;
            }
        };

        static bool hasDraftReference()
        {
            return fs::exists( draftReferencePath() ) && fs::exists( draftHeadWeightsPath( P ) );
        }

        static DraftReference draftReference()
        {
            Serialization::WeightsReader reader( draftReferencePath() );
            DraftReference reference;

            const auto read = [ & ]( const char* name, auto& values )
            {
                const auto blob = reader.readTensorBlob<CpuMemoryResource>( name );
                values.resize( blob.sizeBytes() / sizeof( values[ 0 ] ) );
                std::memcpy( values.data(), blob.data(), blob.sizeBytes() );
            };

            read( "draft.tokens", reference.tokens );
            read( "draft.probability", reference.probability );
            read( "draft.margin", reference.margin );

            return reference;
        }

        std::unique_ptr<NetworkType> loadedDraftingNetwork( dim_t chunk, bool replay = false, dim_t draft_vocabulary = kVocabulary )
        {
            auto network = std::make_unique<NetworkType>( "qwen4",
                tinyConfig( DraftReference::kDrafts + 1 ).withDraftVocabulary( draft_vocabulary ), testDevice() );
            network->addDraftHead();
            network->build( networkContext( chunk ) );

            Serialization::WeightsReader weights( weightsPath( P ) );
            network->loadParameters( weights );

            Serialization::WeightsReader head( draftHeadWeightsPath( P ) );
            network->loadDraftHeadParameters( head );
            network->setDecodeReplay( replay );

            return network;
        }

        /// The tokens @p network drafts after the sequence's token at @p position, up to the reference's number.
        std::vector<std::int32_t> draftAt( NetworkType& network, dim_t position, float sure_to_keep = 0.0f,
            std::span<const std::int32_t> conversation = {}, float sure_to_go_on = 0.0f )
        {
            DeviceTokens tokens( testDevice(), shape_t{ 1, DraftReference::kDrafts + 1 } );
            auto first = tokens.view( shape_t{ 1, 1 }, 0 );
            copy( deviceTokens( position, 1 ), first, context_.get() );
            context_->synchronize();

            int runs = 0;
            const dim_t drafted = network.draftTokensWhileSure( tokens, position, sure_to_keep, std::max( sure_to_keep, sure_to_go_on ), conversation,
                [&runs] { ++runs; } );
            network.synchronize();

            EXPECT_EQ( runs, 1 ) << "host work given to a draft of " << drafted << " tokens";

            const auto host = toHost<TensorDataType::INT32>( tokens, context_.get() );
            context_->synchronize();

            return std::vector<std::int32_t>( host.data() + 1, host.data() + 1 + drafted );
        }

        /// The drafts at @p position against the reference's, each until one whose top two logits are closer than this
        /// precision tells apart. At BF16 the head's logits go through Q4_0 as well.
        void expectDrafts( NetworkType& network, const DraftReference& reference, dim_t position, const char* path )
        {
            const float resolved = P == TensorDataType::FP32 ? 1e-3f : 0.15f;
            const auto drafts = draftAt( network, position );

            ASSERT_EQ( std::ssize( drafts ), DraftReference::kDrafts ) << path << " position " << position;

            for ( dim_t draft = 0; draft < DraftReference::kDrafts; ++draft )
            {
                const std::size_t at = static_cast<std::size_t>( ( position - 1 ) * DraftReference::kDrafts + draft );

                if ( reference.margin[ at ] < resolved )
                    return;

                EXPECT_EQ( drafts[ static_cast<std::size_t>( draft ) ], reference.tokens[ at ] ) << path << " position " << position << " draft " << draft;
                ++drafts_compared_;
            }
        }

        dim_t drafts_compared_{ 0 };

        std::unique_ptr<IExecutionContext> context_;
        std::vector<std::int32_t> tokens_;
        std::vector<float> reference_logits_;
        // What the logits are held to: the network's precision, or that of a part of it which computes in less.
        TensorDataType least_exact_{ P };

        double worst_absolute_{ 0.0 };
        double worst_relative_l2_{ 0.0 };
    };

    TYPED_TEST_SUITE( Qwen4TransformerTests, NetworkPrecisions, PrecisionNames );

    // ====================================================================
    // A. Construction
    // ====================================================================

    TYPED_TEST( Qwen4TransformerTests, Construct_HasTheConvertersNames )
    {
        typename TestFixture::NetworkType network( "qwen4", tinyConfig(), testDevice() );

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
    TYPED_TEST( Qwen4TransformerTests, WholePrefill_EveryPositionMatchesTheReference )
    {
        this->expectEveryPrefix( kContext, "whole prefill" );
    }

    // At the capture's chunk, every prefix past 13 tokens crosses a chunk boundary: the KV cache, the recurrent states,
    // the convolution windows and the n-gram history carry across it.
    TYPED_TEST( Qwen4TransformerTests, ChunkedPrefill_EveryPositionMatchesTheReference )
    {
        this->expectEveryPrefix( kCaptureChunk, "chunked prefill" );
    }

    // The capture's two chunks, then each decode step called.
    TYPED_TEST( Qwen4TransformerTests, Decode_EveryStepMatchesTheReference )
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
    TYPED_TEST( Qwen4TransformerTests, Decode_ReplayedEqualsCalled )
    {
        auto called = this->loadedNetwork( kCaptureChunk );
        auto replayed = this->loadedNetwork( kCaptureChunk );
        replayed->setDecodeReplay( true );

        const auto expected = this->captureSteps( *called );
        const auto actual = this->captureSteps( *replayed );

        EXPECT_EQ( replayed->isDecodeReplayed(), kReplays );
        ASSERT_EQ( actual.size(), expected.size() );

        for ( std::size_t i = 0; i < actual.size(); ++i )
        {
            EXPECT_EQ( std::memcmp( actual[ i ].data(), expected[ i ].data(), actual[ i ].size() * sizeof( float ) ), 0 )
                << "position " << kFirstDecode - 1 + static_cast<dim_t>( i );
        }
    }

    // Several tokens a call (Gemma4Mtp.md 4.7): each row equals the reference, for every count, from a prompt that ends
    // inside a block of the indexer, with blocks completing inside a call.
    TYPED_TEST( Qwen4TransformerTests, DecodeTokens_EveryRowMatchesTheReference )
    {
        constexpr dim_t kPrompt = 13;
        auto network = this->loadedNetwork( kCaptureChunk, 8 );

        for ( dim_t rows = 1; rows <= 8; ++rows )
        {
            const auto logits = this->decodeRuns( *network, kPrompt, rows );

            for ( std::size_t i = 0; i < logits.size(); ++i )
                this->expectPosition( logits[ i ], kPrompt + static_cast<dim_t>( i ), std::format( "{} tokens a call", rows ).c_str() );
        }

        this->report( "decode of several tokens" );
    }

    // A call of one token is a decode, bit for bit, and a decode carries on from a call of several.
    TYPED_TEST( Qwen4TransformerTests, DecodeTokens_MixedWithDecode )
    {
        auto several = this->loadedNetwork( kCaptureChunk, 8 );
        auto single = this->loadedNetwork( kCaptureChunk );

        const auto decoded = this->captureSteps( *single );
        this->expectBitIdentical( this->decodeRuns( *several, kFirstDecode, 1 ),
            { decoded.begin() + 1, decoded.end() }, "one token a call" );

        ( void )several->prefill( this->deviceTokens( 0, kFirstDecode ) );
        const auto run = this->hostLogits( *several, several->decodeTokens( this->deviceTokens( kFirstDecode, 5 ), kFirstDecode ) );

        for ( dim_t row = 0; row < 5; ++row )
            this->expectPosition( { run.begin() + row * kVocabulary, run.begin() + ( row + 1 ) * kVocabulary }, kFirstDecode + row, "five tokens" );

        for ( dim_t position = kFirstDecode + 5; position < kContext; ++position )
            this->expectPosition( this->hostLogits( *several, several->decode( this->deviceTokens( position, 1 ), position ) ), position, "a decode after them" );
    }

    // With replay on, the third call of a count checks a replay against the called pass from the same state. Replay stays
    // on and every call equals the called network's bit for bit.
    TYPED_TEST( Qwen4TransformerTests, DecodeTokens_ReplayedEqualsCalled )
    {
        for ( const dim_t rows : { 2, 3, 4, 5 } )
        {
            const dim_t prompt = kContext - 5 * rows;
            auto called = this->loadedNetwork( kCaptureChunk, 8 );
            auto replayed = this->loadedNetwork( kCaptureChunk, 8 );
            replayed->setDecodeReplay( true );

            this->expectBitIdentical( this->decodeRuns( *replayed, prompt, rows ), this->decodeRuns( *called, prompt, rows ),
                std::format( "{} tokens a call", rows ) );
            EXPECT_EQ( replayed->isDecodeReplayed(), kReplays ) << rows << " tokens a call";
        }
    }

    // The table's rows are read before the pass, for every token of it, called or replayed.
    TYPED_TEST( Qwen4TransformerTests, DecodeTokens_FileTablesEqualTheSameValuesOnTheDevice )
    {
        if ( !fs::exists( tableFilesWeightsPath( TestFixture::P ) ) || !fs::exists( tableFilePath() ) )
        {
            GTEST_SKIP() << "Qwen 4 tiny table-file weights not present at: " << tableFilesWeightsPath( TestFixture::P ).string();
        }

        for ( const bool replay : { false, true } )
        {
            auto on_device = this->loadedNetworkWithTheFileTable( kCaptureChunk, 4 );
            auto from_file = this->loadedFileTablesNetwork( kCaptureChunk, 4 );
            from_file->setDecodeReplay( replay );

            this->expectBitIdentical( this->decodeRuns( *from_file, 12, 4 ), this->decodeRuns( *on_device, 12, 4 ),
                replay ? "replayed" : "called" );
            EXPECT_EQ( from_file->isDecodeReplayed(), kReplays && replay );
        }
    }

    // A call of several tokens leaves a saved position before it to return to.
    TYPED_TEST( Qwen4TransformerTests, DecodeTokens_ThenRewindToSavedPosition_ContinuesAsTheReference )
    {
        auto network = this->loadedNetwork( kCaptureChunk, 8 );

        ( void )network->prefill( this->deviceTokens( 0, kSavedPosition ) );
        ASSERT_EQ( network->savePosition(), kSavedPosition );
        ( void )network->decodeTokens( this->otherTokens( kSavedPosition, 6 ), kSavedPosition );
        network->synchronize();

        ASSERT_TRUE( network->rewindKvCache( kSavedPosition ) );
        this->expectSteps( this->continueFrom( *network, kSavedPosition ), "rewind after several tokens" );
    }

    // Tokens rejected leave nothing behind: after a rewind to where the kept ones end, everything the network carries is
    // byte for byte the same whichever tokens were rejected, and the sequence goes on as the reference. Every number kept
    // of eight, over blocks of the indexer that complete among them.
    TYPED_TEST( Qwen4TransformerTests, DecodeTokens_RejectedTokensLeaveNothingBehind )
    {
        constexpr dim_t kPrompt = 13;
        constexpr dim_t kRows = 8;

        for ( const bool replay : { false, true } )
        {
            auto network = this->loadedNetwork( kCaptureChunk, kRows );
            network->setDecodeReplay( replay );

            DeviceTokens several( testDevice(), shape_t{ 1, kRows } );
            DeviceTokens single( testDevice(), shape_t{ 1, 1 } );

            for ( dim_t kept = 0; kept <= kRows; ++kept )
            {
                std::array<ModelState, 2> states;

                for ( std::size_t draft = 0; draft < states.size(); ++draft )
                {
                    ( void )network->prefill( this->deviceTokens( 0, kPrompt ) );
                    copy( this->otherTokens( kPrompt, kRows, kept, draft == 0 ? 57 : 101 ), several, this->context_.get() );
                    this->context_->synchronize();

                    ( void )network->decodeTokens( several, kPrompt );
                    ASSERT_TRUE( network->rewindKvCache( kPrompt + kept ) );

                    network->saveState( states[ draft ] );
                    network->synchronize();
                    EXPECT_EQ( states[ draft ].cached_length, kPrompt + kept );
                }

                ASSERT_EQ( states[ 0 ].layers.size(), states[ 1 ].layers.size() );

                for ( std::size_t layer = 0; layer < states[ 0 ].layers.size(); ++layer )
                {
                    const ITensor& first = *states[ 0 ].layers[ layer ];
                    const ITensor& second = *states[ 1 ].layers[ layer ];

                    ASSERT_EQ( first.size(), second.size() );
                    EXPECT_EQ( std::memcmp( first.rawData(), second.rawData(), static_cast<std::size_t>( first.size() ) ), 0 )
                        << kept << " of " << kRows << " kept, layer " << layer;
                }

                for ( dim_t position = kPrompt + kept; position < kContext; ++position )
                {
                    copy( this->deviceTokens( position, 1 ), single, this->context_.get() );
                    this->context_->synchronize();
                    this->expectPosition( this->hostLogits( *network, network->decode( single, position ) ), position,
                        std::format( "{} of {} kept", kept, kRows ).c_str() );
                }
            }

            EXPECT_EQ( network->isDecodeReplayed(), kReplays && replay );
            this->report( replay ? "after rejected tokens, replayed" : "after rejected tokens" );
        }
    }

    // Rounds as a drafter runs them, each going on from the last one's kept tokens: every kept token is the reference's,
    // a replayed round equals a called one bit for bit, and so do rounds that read the n-gram table from its file.
    TYPED_TEST( Qwen4TransformerTests, DecodeTokens_DraftedRoundsAreTheReference )
    {
        constexpr dim_t kPrompt = 5;

        auto called = this->loadedNetwork( kCaptureChunk, 4 );
        auto replayed = this->loadedNetwork( kCaptureChunk, 4 );
        replayed->setDecodeReplay( true );

        const auto expected = this->draftedRounds( *called, kPrompt );

        for ( std::size_t i = 0; i < expected.size(); ++i )
            this->expectPosition( expected[ i ], kPrompt + static_cast<dim_t>( i ), "drafted rounds" );

        this->expectBitIdentical( this->draftedRounds( *replayed, kPrompt ), expected, "replayed rounds" );
        EXPECT_EQ( replayed->isDecodeReplayed(), kReplays );
        this->report( "drafted rounds" );

        if ( !fs::exists( tableFilesWeightsPath( TestFixture::P ) ) || !fs::exists( tableFilePath() ) )
        {
            GTEST_SKIP() << "Qwen 4 tiny table-file weights not present at: " << tableFilesWeightsPath( TestFixture::P ).string();
        }

        auto on_device = this->loadedNetworkWithTheFileTable( kCaptureChunk, 4 );
        auto from_file = this->loadedFileTablesNetwork( kCaptureChunk, 4 );
        from_file->setDecodeReplay( true );

        this->expectBitIdentical( this->draftedRounds( *from_file, kPrompt ), this->draftedRounds( *on_device, kPrompt ), "rounds from the table file" );
        EXPECT_EQ( from_file->isDecodeReplayed(), kReplays );
    }

    // Until a rewind says where the kept tokens end, a pass or a copy from inside them is refused and changes nothing. A
    // position saved after the rewind is one to come back to.
    TYPED_TEST( Qwen4TransformerTests, DecodeTokens_AreDecidedByARewind )
    {
        constexpr dim_t kPrompt = 13;
        constexpr dim_t kKept = 3;
        auto network = this->loadedNetwork( kCaptureChunk, 8 );

        ( void )network->prefill( this->deviceTokens( 0, kPrompt ) );
        ( void )network->decodeTokens( this->otherTokens( kPrompt, 8, kKept ), kPrompt );

        EXPECT_THROW( ( void )network->decode( this->deviceTokens( kPrompt + kKept, 1 ), kPrompt + kKept ), std::logic_error );
        EXPECT_THROW( ( void )network->prefillFrom( this->deviceTokens( 0, kFirstDecode ), kPrompt + kKept ), std::logic_error );
        EXPECT_FALSE( network->rewindKvCache( kPrompt - 1 ) );

        ASSERT_TRUE( network->rewindKvCache( kPrompt + kKept ) );
        ASSERT_EQ( network->savePosition(), kPrompt + kKept );

        ( void )network->decodeTokens( this->otherTokens( kPrompt + kKept, 5 ), kPrompt + kKept );
        ASSERT_TRUE( network->rewindKvCache( kPrompt + kKept + 2 ) );
        ( void )network->decodeTokens( this->otherTokens( kPrompt + kKept + 2, 5 ), kPrompt + kKept + 2 );
        ASSERT_TRUE( network->rewindKvCache( kPrompt + kKept ) );

        this->expectSteps( this->continueFrom( *network, kPrompt + kKept ), "saved after a rewind" );
    }

    TYPED_TEST( Qwen4TransformerTests, DecodeTokens_MoreThanItWasBuiltForAreRefused )
    {
        auto network = this->loadedNetwork( kCaptureChunk, 3 );
        ( void )network->prefill( this->deviceTokens( 0, 16 ) );

        EXPECT_THROW( ( void )network->decodeTokens( this->deviceTokens( 16, 4 ), 16 ), std::invalid_argument );
        this->expectPosition( [ & ] { auto run = this->hostLogits( *network, network->decodeTokens( this->deviceTokens( 16, 3 ), 16 ) );
            return std::vector<float>( run.end() - kVocabulary, run.end() ); }(), 18, "after a refusal" );

        EXPECT_THROW( ( void )tinyConfig( 9 ), std::invalid_argument );
        EXPECT_THROW( ( void )tinyConfig( 0 ), std::invalid_argument );
    }

    // ====================================================================
    // C. The n-gram table in its file (Dnn/Models/Qwen4/Qwen4-MoE.md 8, step 7)
    // ====================================================================

    // Every row read from the file equals the same values held on the device: the capture's prefill, then each decode
    // step, its rows read by onPrepareDecode outside the step. Bit for bit.
    TYPED_TEST( Qwen4TransformerTests, FileTables_EqualTheSameValuesOnTheDevice )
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
    TYPED_TEST( Qwen4TransformerTests, FileTables_ReplayedEqualsCalled )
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

        EXPECT_EQ( replayed->isDecodeReplayed(), kReplays );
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
    TYPED_TEST( Qwen4TransformerTests, RewindToSavedPosition_ContinuesAsTheReference )
    {
        auto network = this->loadedNetwork( kCaptureChunk );
        this->saveThenDecodeAnotherReply( *network );

        ASSERT_TRUE( network->rewindKvCache( kSavedPosition ) );

        this->expectSteps( this->continueFrom( *network, kSavedPosition ), "rewind" );
    }

    // The same with decode replay on: the other reply's steps record the decode, the return to the saved position puts
    // the state back into the same memory, and the replayed steps after it equal the reference.
    TYPED_TEST( Qwen4TransformerTests, RewindToSavedPosition_ReplayedContinuesAsTheReference )
    {
        auto network = this->loadedNetwork( kCaptureChunk );
        network->setDecodeReplay( true );
        this->saveThenDecodeAnotherReply( *network );

        ASSERT_TRUE( network->rewindKvCache( kSavedPosition ) );

        this->expectSteps( this->continueFrom( *network, kSavedPosition ), "rewind replayed" );
        EXPECT_EQ( network->isDecodeReplayed(), kReplays );
    }

    // The same position kept as a shared prefix while another prompt runs past it and saves its own end: both are held,
    // the return is to the prefix, and every later position equals the reference.
    TYPED_TEST( Qwen4TransformerTests, ReturnToTheSharedPrefix_PastAnotherPromptsEnd_ContinuesAsTheReference )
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
    TYPED_TEST( Qwen4TransformerTests, RewindToAnotherPosition_IsRefusedAndChangesNothing )
    {
        auto network = this->loadedNetwork( kCaptureChunk );
        this->saveThenDecodeAnotherReply( *network );

        EXPECT_FALSE( network->rewindKvCache( kSavedPosition - 1 ) );
        EXPECT_FALSE( network->rewindKvCache( 16 ) );
        ASSERT_TRUE( network->rewindKvCache( kSavedPosition ) );

        this->expectSteps( this->continueFrom( *network, kSavedPosition ), "rewind after refusals" );
    }

    // A prefill that writes inside the saved prefix leaves nothing to return to.
    TYPED_TEST( Qwen4TransformerTests, PrefillInsideTheSavedPrefix_DiscardsIt )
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
    TYPED_TEST( Qwen4TransformerTests, SaveAndRestoreState_ContinuesAsTheReference )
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

        DeviceTokens input( testDevice(), shape_t{ 1, 1 } );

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
    TYPED_TEST( Qwen4TransformerTests, SaveAndRestoreState_CarriesTheSavedPosition )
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
    // E. The draft head (Dnn/Models/Qwen4/Qwen4-MoE.md 9, decision 7)
    // ====================================================================

    // Every prefix prefilled, in chunks of 13 that end inside an indexer block, then drafted from: the tokens PyTorch's
    // run of the same head gives, and at FP32 its probability for the first, held between two bounds around it.
    TYPED_TEST( Qwen4TransformerTests, Draft_AfterAPrefill_EqualsTheReference )
    {
        if ( !TestFixture::hasDraftReference() )
            GTEST_SKIP() << "Qwen 4 tiny draft head not present at: " << draftReferencePath().string();

        const auto reference = TestFixture::draftReference();
        auto network = this->loadedDraftingNetwork( kCaptureChunk );

        for ( dim_t position = 1; position <= reference.positions(); ++position )
        {
            ( void )network->prefill( this->deviceTokens( 0, position ) );
            this->expectDrafts( *network, reference, position, "after a prefill" );

            if constexpr ( TestFixture::P == TensorDataType::FP32 )
            {
                const float expected = reference.probability[ static_cast<std::size_t>( ( position - 1 ) * TestFixture::DraftReference::kDrafts ) ];

                EXPECT_FALSE( this->draftAt( *network, position, expected * 0.999f ).empty() ) << "position " << position;
                EXPECT_TRUE( this->draftAt( *network, position, expected * 1.001f ).empty() ) << "position " << position;

                // Sure enough to keep the first and not to go on; then of the first two together, by their product.
                EXPECT_EQ( this->draftAt( *network, position, expected * 0.999f, {}, expected * 1.001f ).size(), 1u ) << "position " << position;

                const float both = expected * reference.probability[ static_cast<std::size_t>( ( position - 1 ) * TestFixture::DraftReference::kDrafts + 1 ) ];

                EXPECT_GE( this->draftAt( *network, position, both * 0.999f ).size(), 2u ) << "position " << position;
                EXPECT_LE( this->draftAt( *network, position, both * 1.001f ).size(), 1u ) << "position " << position;
            }
        }

        std::cout << std::format( "[ {} drafts ] {} compared\n", TypeParam::name, this->drafts_compared_ );
        EXPECT_GT( this->drafts_compared_, TestFixture::P == TensorDataType::FP32 ? 60 : 5 );
    }

    // A draft among the vocabulary's first tokens is the whole vocabulary's wherever that is one of them, and one of them
    // everywhere else; with one more later token among the conversation's last 64 it is the whole vocabulary's. Each kind
    // replays from its own recording.
    TYPED_TEST( Qwen4TransformerTests, Draft_AmongTheFirstTokens )
    {
        if ( !TestFixture::hasDraftReference() )
            GTEST_SKIP() << "Qwen 4 tiny draft head not present at: " << draftReferencePath().string();

        constexpr dim_t kFirst = kVocabulary / 2;

        // Later tokens before the last 64 do not count.
        std::vector<std::int32_t> keeps( 100, static_cast<std::int32_t>( kFirst ) );
        keeps.insert( keeps.end(), 56, 1 );
        keeps.insert( keeps.end(), 8, static_cast<std::int32_t>( kFirst ) );

        std::vector<std::int32_t> leaves = keeps;
        leaves[ 100 ] = static_cast<std::int32_t>( kFirst );

        const auto reference = TestFixture::draftReference();
        auto whole = this->loadedDraftingNetwork( kCaptureChunk );
        auto first = this->loadedDraftingNetwork( kCaptureChunk, true, kFirst );
        int among = 0;
        int beyond = 0;

        for ( dim_t position = 1; position <= reference.positions(); ++position )
        {
            ( void )whole->prefill( this->deviceTokens( 0, position ) );
            ( void )first->prefill( this->deviceTokens( 0, position ) );

            const auto expected = this->draftAt( *whole, position );
            const auto drafts = this->draftAt( *first, position, 0.0f, keeps );

            ASSERT_EQ( drafts.size(), expected.size() ) << "position " << position;
            EXPECT_TRUE( std::ranges::all_of( drafts, []( std::int32_t token ) { return token < kFirst; } ) ) << "position " << position;

            if ( expected.front() < kFirst )
            {
                EXPECT_EQ( drafts.front(), expected.front() ) << "position " << position;
                ++among;
            }
            else
            {
                ++beyond;
            }

            EXPECT_EQ( this->draftAt( *first, position, 0.0f, leaves ), expected ) << "position " << position;
            EXPECT_EQ( this->draftAt( *first, position ), expected ) << "position " << position << ", no conversation given";
        }

        EXPECT_GT( among, 0 );
        EXPECT_GT( beyond, 0 );
        EXPECT_EQ( first->isDecodeReplayed(), kReplays );
    }

    // A token at a time, and a draft before each that no pass checks: the head's rows come from the decode steps, and what
    // a draft wrote does not reach the next. Called, then replayed.
    TYPED_TEST( Qwen4TransformerTests, Draft_BetweenDecodeSteps_EqualsTheReference )
    {
        if ( !TestFixture::hasDraftReference() )
            GTEST_SKIP() << "Qwen 4 tiny draft head not present at: " << draftReferencePath().string();

        const auto reference = TestFixture::draftReference();

        for ( const bool replay : { false, true } )
        {
            auto network = this->loadedDraftingNetwork( kCaptureChunk, replay );
            ( void )network->prefill( this->deviceTokens( 0, 2 ) );

            DeviceTokens input( testDevice(), shape_t{ 1, 1 } );

            for ( dim_t position = 2; position <= reference.positions(); ++position )
            {
                this->expectDrafts( *network, reference, position, replay ? "replayed" : "called" );

                copy( this->deviceTokens( position, 1 ), input, this->context_.get() );
                this->context_->synchronize();
                this->expectPosition( this->hostLogits( *network, network->decode( input, position ) ), position, "beside drafts" );
            }

            EXPECT_EQ( network->isDecodeReplayed(), kReplays && replay );
        }
    }

    // Rounds as a drafter's: a draft, then four tokens checked of which the first one to four stay. The head takes in the
    // ones that stay and nothing of the others.
    TYPED_TEST( Qwen4TransformerTests, Draft_BetweenRoundsWithRejections_EqualsTheReference )
    {
        if ( !TestFixture::hasDraftReference() )
            GTEST_SKIP() << "Qwen 4 tiny draft head not present at: " << draftReferencePath().string();

        constexpr dim_t kRow = 4;
        constexpr std::array<dim_t, 7> kAccepted{ 1, 3, 4, 2, 1, 4, 3 };

        const auto reference = TestFixture::draftReference();
        auto network = this->loadedDraftingNetwork( kCaptureChunk, true );
        ( void )network->prefill( this->deviceTokens( 0, 3 ) );

        DeviceTokens input( testDevice(), shape_t{ 1, kRow } );
        dim_t position = 3;

        for ( std::size_t round = 0; position <= reference.positions(); ++round )
        {
            const dim_t accepted = kAccepted[ round % kAccepted.size() ];
            this->expectDrafts( *network, reference, position, "between rounds" );

            copy( this->otherTokens( position, kRow, accepted ), input, this->context_.get() );
            this->context_->synchronize();

            const auto rows = this->hostLogits( *network, network->decodeTokens( input, position ) );

            for ( dim_t row = 0; row < accepted; ++row )
            {
                this->expectPosition( std::vector<float>( rows.begin() + row * kVocabulary, rows.begin() + ( row + 1 ) * kVocabulary ),
                    position + row, "checked beside drafts" );
            }

            position += accepted;
            ASSERT_TRUE( network->rewindKvCache( position ) );
        }

        EXPECT_EQ( network->isDecodeReplayed(), kReplays );
    }

    // The head beside the layers changes none of their logits, bit for bit, drafts between the steps or not.
    TYPED_TEST( Qwen4TransformerTests, Draft_LeavesTheNetworksLogitsAsTheyWere )
    {
        if ( !TestFixture::hasDraftReference() )
            GTEST_SKIP() << "Qwen 4 tiny draft head not present at: " << draftReferencePath().string();

        auto without = this->loadedNetwork( kCaptureChunk, 4 );
        auto with = this->loadedDraftingNetwork( kCaptureChunk );

        const auto expected = this->captureSteps( *without );
        const auto actual = this->captureSteps( *with );

        this->expectBitIdentical( actual, expected, "beside a draft head" );
    }

    // A return to a saved position, and a conversation put away and brought back with it, give the head its state back
    // with the layers': the drafts after each are the reference's.
    TYPED_TEST( Qwen4TransformerTests, Draft_AfterAReturnAndARestore_EqualsTheReference )
    {
        if ( !TestFixture::hasDraftReference() )
            GTEST_SKIP() << "Qwen 4 tiny draft head not present at: " << draftReferencePath().string();

        const auto reference = TestFixture::draftReference();
        auto network = this->loadedDraftingNetwork( kCaptureChunk, true );
        this->saveThenDecodeAnotherReply( *network );

        ASSERT_TRUE( network->rewindKvCache( kSavedPosition ) );
        this->expectDrafts( *network, reference, kSavedPosition, "after a return" );

        ( void )network->prefillFrom( this->deviceTokens( 0, kFirstDecode ), kSavedPosition );
        this->expectDrafts( *network, reference, kFirstDecode, "after a return and a prefill" );

        ModelState state;
        network->saveState( state );
        network->synchronize();

        ( void )network->prefill( this->otherTokens( 0, kOtherEnd ) );
        ( void )this->draftAt( *network, kOtherEnd );
        network->restoreState( state );

        this->expectDrafts( *network, reference, kFirstDecode, "after a restore" );
        EXPECT_EQ( network->savedPosition( SavedPosition::PromptEnd ), kSavedPosition );
        ASSERT_TRUE( network->rewindKvCache( kSavedPosition ) );
        this->expectDrafts( *network, reference, kSavedPosition, "after a restore and a return" );
    }

    TYPED_TEST( Qwen4TransformerTests, Draft_IsRefusedWithoutAHeadOrAToken )
    {
        auto plain = this->loadedNetwork( kCaptureChunk, 4 );
        ( void )plain->prefill( this->deviceTokens( 0, 4 ) );
        EXPECT_THROW( ( void )this->draftAt( *plain, 4 ), std::logic_error );
        EXPECT_THROW( plain->addDraftHead(), std::logic_error );

        typename TestFixture::NetworkType one_token( "qwen4", tinyConfig( 1 ), testDevice() );
        EXPECT_THROW( one_token.addDraftHead(), std::invalid_argument );

        typename TestFixture::NetworkType drafting( "qwen4", tinyConfig( 4 ), testDevice() );
        drafting.addDraftHead();
        EXPECT_THROW( drafting.addDraftHead(), std::logic_error );
        drafting.build( networkContext( kCaptureChunk ) );
        EXPECT_THROW( ( void )this->draftAt( drafting, 0 ), std::invalid_argument );
    }

    // ====================================================================
    // F. Memory prediction agrees with the allocation
    // ====================================================================

    TYPED_TEST( Qwen4TransformerTests, GetRequiredMemory_CoversWhatBuildAllocates )
    {
        for ( const auto& [ decode_tokens, draft_head, sequences ] : { std::tuple{ 1, false, 1 }, std::tuple{ 8, false, 1 }, std::tuple{ 7, true, 1 }, std::tuple{ 1, false, 3 } } )
        {
            const BuildContext context = networkContext( kCaptureChunk ).withShape( shape_t{ sequences, kContext } )
                .withAllocationGranularity( allocationGranularity( testDevice() ) );
            typename TestFixture::NetworkType network( "qwen4", tinyConfig( decode_tokens ), testDevice() );

            if ( draft_head )
                network.addDraftHead();

            const MemoryStats predicted = network.getRequiredMemory( context );

            network.build( context );
            const MemoryStats built = network.getMemoryStats();

            EXPECT_EQ( predicted.device_parameter_bytes, built.device_parameter_bytes ) << decode_tokens << " decode tokens";
            EXPECT_EQ( predicted.host_parameter_bytes, built.host_parameter_bytes ) << decode_tokens << " decode tokens";
            EXPECT_EQ( predicted.device_state_bytes, built.device_state_bytes ) << decode_tokens << " decode tokens";
        }
    }

    // One slot set serves every layer (Qwen4BlockWorkspace): every block, of either kind, writes its output to the same
    // memory, and the network's activations do not grow with its layers.
    TYPED_TEST( Qwen4TransformerTests, Blocks_ShareOneWorkspace )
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
