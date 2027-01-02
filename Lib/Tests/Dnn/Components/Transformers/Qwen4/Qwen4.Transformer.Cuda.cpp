/**
 * @file Qwen4.Transformer.Cuda.cpp
 * @brief Qwen4Transformer on CUDA, FP32 and BF16, against the tiny reference. The checks are Qwen4TransformerChecks.h.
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
#include <iterator>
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
        constexpr DeviceType kDeviceType = DeviceType::Cuda;
        using DeviceMemoryResource = CudaDeviceMemoryResource;

        DeviceId testDevice()
        {
            return Device::Cuda( 0 );
        }

        constexpr bool kReplays = true;

        struct Fp32Precision
        {
            static constexpr TensorDataType value = TensorDataType::FP32;
            static constexpr const char* name = "CudaFp32";
            using KvCache = Quant::KvCache::NoKvCompression;
        };

        struct Bf16Precision
        {
            static constexpr TensorDataType value = TensorDataType::BF16;
            static constexpr const char* name = "CudaBf16";
            using KvCache = Quant::KvCache::NoKvCompression;
        };

        // BF16 over the FP8 KV cache, the indexer's keys at BF16 (Dnn/Models/Qwen4/Qwen4-MoE.md 9.9).
        struct Fp8KvCachePrecision
        {
            static constexpr TensorDataType value = TensorDataType::BF16;
            static constexpr const char* name = "CudaFp8KvCache";
            using KvCache = Quant::KvCache::PerTokenKvFp8<>;
        };

        using NetworkPrecisions = ::testing::Types<Fp32Precision, Bf16Precision, Fp8KvCachePrecision>;
    }
}

#include "Dnn/Components/Transformers/Qwen4/Qwen4TransformerChecks.h"

// Several sequences in one pass, one token of each a step (Specifications/Direction/DynamicDeployment.md 14.6).
namespace Mila::Tests::Dnn::Components::Transformers::Qwen4
{
    template<typename TPrecisionTag>
    class Qwen4BatchTests : public Qwen4TransformerTests<TPrecisionTag>
    {
    protected:
        using Base = Qwen4TransformerTests<TPrecisionTag>;
        using Base::P;
        using Rows = std::vector<std::vector<float>>;

        /// Sequence @p s at @p position: the capture's for 0, another in every token for the others.
        std::int32_t tokenOf( dim_t s, dim_t position ) const
        {
            return static_cast<std::int32_t>( ( this->tokens_[ static_cast<std::size_t>( position ) ] + 37 * s ) % kVocabulary );
        }

        /// Sequences [first, first + sequences) over positions [from, from + count), as [sequences, count].
        DeviceTokens batchTokens( dim_t first, dim_t sequences, dim_t from, dim_t count )
        {
            HostTokens host( Device::Cpu(), shape_t{ sequences, count } );

            for ( dim_t s = 0; s < sequences; ++s )
            {
                for ( dim_t i = 0; i < count; ++i )
                    host.data()[ s * count + i ] = tokenOf( first + s, from + i );
            }

            DeviceTokens device( testDevice(), host.shape() );
            copy( host, device );

            return device;
        }

        template<typename TNetwork>
        void load( TNetwork& network, dim_t sequences, dim_t chunk, bool replay )
        {
            network.build( BuildContext( shape_t{ sequences, kContext }, RuntimeMode::Inference ).withPrefillSize( chunk ) );

            constexpr bool kFiles = std::is_same_v<TNetwork, typename Base::FileTablesNetworkType>;
            Serialization::WeightsReader weights( kFiles ? tableFilesWeightsPath( P ) : weightsPath( P ) );
            network.loadParameters( weights );

            if constexpr ( kFiles )
                network.mapNgramTables( Serialization::PackageFiles::inDirectory( captureDirectory() ) );

            network.setDecodeReplay( replay );
        }

        /// The prompt's last logits, then each decode step's: [step][sequence x vocabulary], every token given.
        template<typename TNetwork>
        Rows steps( dim_t first, dim_t sequences, dim_t chunk, bool replay = false )
        {
            TNetwork network( "qwen4", tinyConfig(), testDevice() );
            load( network, sequences, chunk, replay );

            Rows logits;
            logits.push_back( this->hostLogits( network, network.prefill( batchTokens( first, sequences, 0, kFirstDecode ) ) ) );

            DeviceTokens input( testDevice(), shape_t{ sequences, 1 } );

            for ( dim_t position = kFirstDecode; position < kContext; ++position )
            {
                copy( batchTokens( first, sequences, position, 1 ), input, this->context_.get() );
                this->context_->synchronize();
                logits.push_back( this->hostLogits( network, network.decode( input, position ) ) );
            }

            replayed_ = network.isDecodeReplayed();

            return logits;
        }

        /// Every row of a batch, the prompt's last and each decoded one, against its sequence alone. A tie the rounding tips the
        /// other way (the indexer's choice of a block) moves one row by up to 0.25 at reduced precision, so there each
        /// sequence's median row is bounded; at FP32 every row is.
        template<typename TNetwork>
        void expectEachAlone( dim_t sequences, dim_t chunk, const char* path )
        {
            const Rows batch = steps<TNetwork>( 0, sequences, chunk );
            double worst = 0.0;

            for ( dim_t s = 0; s < sequences; ++s )
            {
                const Rows alone = steps<TNetwork>( s, 1, chunk );
                ASSERT_EQ( alone.size(), batch.size() );
                std::vector<double> errors;

                for ( std::size_t step = 0; step < alone.size(); ++step )
                {
                    ASSERT_EQ( static_cast<dim_t>( batch[ step ].size() ), sequences * kVocabulary );
                    errors.push_back( compare( batch[ step ].data() + s * kVocabulary, alone[ step ].data() ).worst_absolute );
                }

                std::ranges::sort( errors );
                worst = std::max( worst, errors.back() );

                if constexpr ( P == TensorDataType::FP32 )
                    EXPECT_LE( errors.back(), kFp32Absolute ) << path << ", sequence " << s << " of " << sequences;
                else
                    EXPECT_LE( errors[ errors.size() / 2 ], kBf16Absolute ) << path << ", sequence " << s << " of " << sequences;
            }

            std::cout << std::format( "[ {} {}, {} sequences ] worst row against its sequence alone {:.2e}\n", TPrecisionTag::name, path, sequences, worst );
        }

        bool replayed_{ false };
    };

    TYPED_TEST_SUITE( Qwen4BatchTests, NetworkPrecisions, PrecisionNames );

    // Price and build agree whether or not a layer places its weights, so placement is checked on its own.
    TYPED_TEST( Qwen4TransformerTests, EveryLayersWeightsAreInItsOneAllocation )
    {
        auto network = this->loadedNetwork( kCaptureChunk );
        EXPECT_NE( network->findComponent( "tf_layer_1.ple" ), nullptr );

        for ( dim_t layer = 0; layer < tinyConfig().getNumLayers(); ++layer )
        {
            const auto parameters = network->findComponent( std::format( "tf_layer_{}", layer ) )->getParameters();
            EXPECT_FALSE( parameters.empty() );

            for ( const ITensor* parameter : parameters )
                EXPECT_TRUE( parameter->isPlacedInArena() ) << parameter->getName();
        }
    }

    TYPED_TEST( Qwen4BatchTests, WholePrefill_EachSequenceAsAlone )
    {
        for ( const dim_t sequences : { 2, 4, 8 } )
            this->template expectEachAlone<typename TestFixture::NetworkType>( sequences, kContext, "prompt in one chunk" );
    }

    TYPED_TEST( Qwen4BatchTests, ChunkedPrefill_EachSequenceAsAlone )
    {
        for ( const dim_t sequences : { 2, 4, 8 } )
            this->template expectEachAlone<typename TestFixture::NetworkType>( sequences, 10, "prompt in three chunks" );
    }

    TYPED_TEST( Qwen4BatchTests, FileTables_EachSequenceAsAlone )
    {
        if ( !fs::exists( tableFilesWeightsPath( TestFixture::P ) ) || !fs::exists( tableFilePath() ) )
            GTEST_SKIP() << "Qwen 4 tiny table files not present";

        for ( const dim_t sequences : { 2, 4, 8 } )
            this->template expectEachAlone<typename TestFixture::FileTablesNetworkType>( sequences, 10, "prompt in three chunks, table in its file" );
    }

    TYPED_TEST( Qwen4BatchTests, Decode_ReplayedEqualsCalled )
    {
        for ( const dim_t sequences : { 2, 4, 8 } )
        {
            const auto called = this->template steps<typename TestFixture::NetworkType>( 0, sequences, kContext );
            const auto replayed = this->template steps<typename TestFixture::NetworkType>( 0, sequences, kContext, true );

            EXPECT_TRUE( this->replayed_ ) << sequences << " sequences";
            this->expectBitIdentical( replayed, called, std::format( "{} sequences", sequences ) );
        }
    }
}

// A prompt with two images, against HuggingFace's run of the same tiny decoder (Tools/Converters/Qwen4/hf_qwen4_tiny_image_reference.py):
// the three-part positions at every precision, and the soft tokens of a tiny vision tower at BF16, where Mila has one.
namespace Mila::Tests::Dnn::Components::Transformers::Qwen4
{
    template<typename TPrecisionTag>
    class Qwen4ImageTests : public Qwen4TransformerTests<TPrecisionTag>
    {
    protected:
        using Base = Qwen4TransformerTests<TPrecisionTag>;
        using Base::P;
        using NetworkType = typename Base::NetworkType;

        // The capture's: 3 columns by 2 rows of tokens in the first chunk, 2 by 4 in the second. The second ends inside a
        // block of the key selection, so a prompt of kImagePrompt leaves decode to complete a block that begins in an image.
        static constexpr std::int32_t kImageToken = 7;
        static constexpr dim_t kImagePrompt = 22;
        static constexpr dim_t kSquareSide = 32;
        static constexpr dim_t kImageTokens = 8;

        static fs::path imageCapturePath()
        {
            return captureDirectory() / "qwen4_tiny_moe_image_reference.safetensors";
        }

        static fs::path imageWeightsPath()
        {
            return captureDirectory() / "qwen4_tiny_moe_image_bf16.bin";
        }

        void SetUp() override
        {
            Base::SetUp();

            if ( this->IsSkipped() )
                return;

            if ( !fs::exists( imageCapturePath() ) || !fs::exists( imageWeightsPath() ) )
                GTEST_SKIP() << "Qwen 4 tiny image reference not present at: " << imageCapturePath().string();

            Serialization::WeightsReader capture( imageCapturePath() );
            this->tokens_ = read<std::int32_t>( capture, "tokens" );
            this->reference_logits_ = read<float>( capture, "positions.logits" );
            const std::vector prepared{ squaresOf( read<std::uint8_t>( capture, "image0.pixels" ), 3, 2 ),
                squaresOf( read<std::uint8_t>( capture, "image1.pixels" ), 2, 4 ) };
            images_ = placeImages( this->tokens_, kImageToken, prepared );
        }

        template<typename TValue>
        static std::vector<TValue> read( Serialization::WeightsReader& reader, const char* name )
        {
            const auto blob = reader.readTensorBlob<CpuMemoryResource>( name );
            std::vector<TValue> values( blob.sizeBytes() / sizeof( TValue ) );
            std::memcpy( values.data(), blob.data(), blob.sizeBytes() );

            return values;
        }

        /// An image's rows of pixels as the squares it is prepared in, one for each token.
        static PreparedImage squaresOf( const std::vector<std::uint8_t>& pixels, dim_t columns, dim_t rows )
        {
            constexpr dim_t kLine = 3 * kSquareSide;
            std::vector<std::uint8_t> squares;

            for ( dim_t token = 0; token < columns * rows; ++token )
            {
                for ( dim_t y = 0; y < kSquareSide; ++y )
                {
                    const auto from = pixels.begin() + ( token / columns * kSquareSide + y ) * columns * kLine + token % columns * kLine;
                    squares.insert( squares.end(), from, from + kLine );
                }
            }

            return PreparedImage( columns, rows, std::move( squares ) );
        }

        /// The network turning by the images' positions, their tokens embedded as the placeholder: no tower, any precision.
        std::unique_ptr<NetworkType> networkAtThePositions( dim_t chunk, dim_t decode_tokens = 1 )
        {
            auto network = this->loadedNetwork( chunk, decode_tokens );
            const Qwen4RotaryPositions positions = Qwen4RotaryPositions::around( images_ );
            network->getExecutionContext()->reserveRotaryPositions( kContext, 5, 5 );
            network->getExecutionContext()->setRotaryPositions( positions.rows, positions.shift );

            return network;
        }

        static Qwen4VisionTowerConfig towerConfig()
        {
            return Qwen4VisionTowerConfig::fromMetadata( Serialization::WeightsReader( imageWeightsPath() ).getWeightsMetadata() )
                .withMaxTokens( kImageTokens );
        }

        std::unique_ptr<NetworkType> networkWithTheTower( dim_t chunk, dim_t decode_tokens = 1 )
            requires ( NetworkType::kImagesRun )
        {
            auto network = std::make_unique<NetworkType>( "qwen4", tinyConfig( decode_tokens ), testDevice() );
            network->addVisionTower( towerConfig() );
            network->build( networkContext( chunk ) );

            Serialization::WeightsReader weights( weightsPath( P ) );
            network->loadParameters( weights );
            Serialization::WeightsReader image_weights( imageWeightsPath() );
            network->loadImageParameters( image_weights );

            return network;
        }

        void expectImageLogits()
        {
            Serialization::WeightsReader capture( imageCapturePath() );
            this->reference_logits_ = read<float>( capture, "images.logits" );
        }

        /// The tokens from @p from decoded @p rows a call: each one's logits, in order.
        std::vector<std::vector<float>> decodeFrom( NetworkType& network, dim_t from, dim_t rows = 1 )
        {
            std::vector<std::vector<float>> logits;
            DeviceTokens input( testDevice(), shape_t{ 1, rows } );

            for ( dim_t position = from; position + rows <= kContext; position += rows )
            {
                copy( this->deviceTokens( position, rows ), input, this->context_.get() );
                this->context_->synchronize();
                const auto run = this->hostLogits( network, rows > 1 ? network.decodeTokens( input, position ) : network.decode( input, position ) );

                for ( dim_t row = 0; row < rows; ++row )
                    logits.emplace_back( run.begin() + row * kVocabulary, run.begin() + ( row + 1 ) * kVocabulary );
            }

            return logits;
        }

        void expectFrom( dim_t position, const std::vector<std::vector<float>>& logits, const std::string& path )
        {
            for ( const auto& row : logits )
                this->expectPosition( row, position++, path.c_str() );
        }

        std::vector<PlacedImage> images_;
    };

    TYPED_TEST_SUITE( Qwen4ImageTests, NetworkPrecisions, PrecisionNames );

    TYPED_TEST( Qwen4ImageTests, Positions_AreHuggingFaces )
    {
        Serialization::WeightsReader capture( TestFixture::imageCapturePath() );
        const auto expected = TestFixture::template read<std::int32_t>( capture, "positions" );
        const Qwen4RotaryPositions positions = Qwen4RotaryPositions::around( this->images_ );

        ASSERT_EQ( std::ssize( positions.rows ), this->images_.back().end() );
        EXPECT_EQ( positions.shift, TestFixture::template read<std::int32_t>( capture, "shift" ).front() );

        for ( dim_t row = 0; row < kContext; ++row )
        {
            const dim_t later = row + positions.shift;
            const RotaryPosition at = row < std::ssize( positions.rows ) ? positions.rows[ row ] : RotaryPosition{ later, later, later };
            EXPECT_EQ( at, ( RotaryPosition{ expected[ 3 * row ], expected[ 3 * row + 1 ], expected[ 3 * row + 2 ] } ) ) << "row " << row;
        }

        EXPECT_TRUE( Qwen4RotaryPositions::around( {} ).rows.empty() );
        EXPECT_EQ( Qwen4RotaryPositions::around( {} ).shift, 0 );
    }

    // The keys, the queries and the indexer's own turn by the positions, whole, in chunks that cut both images, and decoded.
    TYPED_TEST( Qwen4ImageTests, ThePositions_GiveTheReferenceAtEveryRow )
    {
        for ( const dim_t chunk : { kContext, kCaptureChunk, dim_t{ 5 } } )
        {
            for ( dim_t length = 1; length <= kContext; ++length )
            {
                auto network = this->networkAtThePositions( chunk );
                this->expectPosition( this->hostLogits( *network, network->prefill( this->deviceTokens( 0, length ) ) ), length - 1, "prefill" );
            }
        }

        for ( const bool replay : { false, true } )
        {
            for ( const dim_t rows : { 1, 2 } )
            {
                auto network = this->networkAtThePositions( kCaptureChunk, 2 );
                network->setDecodeReplay( replay );
                ( void )network->prefill( this->deviceTokens( 0, TestFixture::kImagePrompt ) );
                this->expectFrom( TestFixture::kImagePrompt, this->decodeFrom( *network, TestFixture::kImagePrompt, rows ),
                    std::format( "{} tokens decoded, replay {}", rows, replay ) );
                EXPECT_EQ( network->isDecodeReplayed(), replay );
            }
        }

        this->report( "three-part positions" );
    }

    TYPED_TEST( Qwen4ImageTests, Images_GiveTheReferenceAtEveryRow )
    {
        if constexpr ( TestFixture::NetworkType::kImagesRun )
        {
            this->expectImageLogits();

            // The tower computes in BF16 whatever the layers do.
            this->least_exact_ = TestFixture::NetworkType::kImagePrecision;

            for ( const dim_t chunk : { kContext, kCaptureChunk, dim_t{ 5 } } )
            {
                auto network = this->networkWithTheTower( chunk );

                for ( dim_t length = 1; length <= kContext; ++length )
                {
                    this->expectPosition( this->hostLogits( *network, network->prefillWithImages( this->deviceTokens( 0, length ), 0, this->images_ ) ),
                        length - 1, "prefill" );
                }
            }

            for ( const bool replay : { false, true } )
            {
                for ( const dim_t rows : { 1, 2 } )
                {
                    auto network = this->networkWithTheTower( kCaptureChunk, 2 );
                    network->setDecodeReplay( replay );
                    ( void )network->prefillWithImages( this->deviceTokens( 0, TestFixture::kImagePrompt ), 0, this->images_ );
                    this->expectFrom( TestFixture::kImagePrompt, this->decodeFrom( *network, TestFixture::kImagePrompt, rows ),
                        std::format( "{} tokens decoded, replay {}", rows, replay ) );
                    EXPECT_EQ( network->isDecodeReplayed(), replay );
                }
            }

            this->report( "images" );
        }
    }

    // A conversation with images left inside the second one, another in its place, and back: the positions come back with it,
    // and the prompt goes on from there. The text between runs as in a network without a tower, bit for bit.
    TYPED_TEST( Qwen4ImageTests, AConversation_GoesOnWhereItStopped )
    {
        if constexpr ( TestFixture::NetworkType::kImagesRun )
        {
            constexpr dim_t kStop = 17;
            auto undisturbed = this->networkWithTheTower( kCaptureChunk );
            auto network = this->networkWithTheTower( kCaptureChunk );
            auto text_only = this->loadedNetwork( kCaptureChunk );
            const auto prompt = this->deviceTokens( 0, TestFixture::kImagePrompt );
            const auto text = this->otherTokens( 0, kOtherEnd );

            ( void )undisturbed->prefillWithImages( this->deviceTokens( 0, kStop ), 0, this->images_ );
            std::vector<std::vector<float>> expected{ this->hostLogits( *undisturbed, undisturbed->prefillWithImages( prompt, kStop, this->images_ ) ) };
            std::ranges::copy( this->decodeFrom( *undisturbed, TestFixture::kImagePrompt ), std::back_inserter( expected ) );

            const auto anotherConversation = [&]
            {
                this->expectBitIdentical( { this->hostLogits( *network, network->prefill( text ) ) },
                    { this->hostLogits( *text_only, text_only->prefill( text ) ) }, "text after images" );
            };

            const auto awayAndBack = [&]
            {
                ModelState state;
                state.cached_images = this->images_;
                network->saveState( state );
                network->synchronize();
                anotherConversation();
                network->restoreState( state );
            };

            ( void )network->prefillWithImages( this->deviceTokens( 0, kStop ), 0, this->images_ );
            awayAndBack();
            std::vector<std::vector<float>> actual{ this->hostLogits( *network, network->prefillWithImages( prompt, kStop, this->images_ ) ) };
            awayAndBack();
            std::ranges::copy( this->decodeFrom( *network, TestFixture::kImagePrompt ), std::back_inserter( actual ) );

            this->expectBitIdentical( actual, expected, "after another conversation" );
        }
    }

    TYPED_TEST( Qwen4ImageTests, Footprint_CountsTheTowerAndThePositions )
    {
        if constexpr ( TestFixture::NetworkType::kImagesRun )
        {
            typename TestFixture::NetworkType network( "qwen4", tinyConfig(), testDevice() );
            const BuildContext priced = networkContext( kCaptureChunk ).withAllocationGranularity( allocationGranularity( testDevice() ) );
            const MemoryStats without = network.getRequiredMemory( priced );
            network.addVisionTower( TestFixture::towerConfig() );
            const MemoryStats predicted = network.getRequiredMemory( priced );

            network.build( networkContext( kCaptureChunk ) );
            const MemoryStats built = network.getMemoryStats();

            EXPECT_GT( predicted.device_parameter_bytes, without.device_parameter_bytes );
            EXPECT_EQ( predicted.device_parameter_bytes, built.device_parameter_bytes );
            EXPECT_EQ( predicted.host_parameter_bytes, built.host_parameter_bytes );
            EXPECT_EQ( predicted.device_state_bytes, built.device_state_bytes );
            EXPECT_EQ( predicted.device_scratch_bytes, built.device_scratch_bytes );
        }
    }

    TYPED_TEST( Qwen4ImageTests, Images_AreRefusedWhereTheyCannotBeRead )
    {
        auto without = this->loadedNetwork( kCaptureChunk );
        EXPECT_THROW( without->prefillWithImages( this->deviceTokens( 0, 12 ), 0, this->images_ ), std::logic_error );

        if constexpr ( TestFixture::NetworkType::kImagesRun )
        {
            typename TestFixture::NetworkType network( "qwen4", tinyConfig(), testDevice() );
            EXPECT_THROW( network.addVisionTower( TestFixture::towerConfig().withModelDim( 128 ) ), std::invalid_argument );
            EXPECT_THROW( network.addVisionTower( TestFixture::towerConfig().withDecoderPositionPairs( 11, 10 ) ), std::invalid_argument );
            network.addVisionTower( TestFixture::towerConfig() );
            EXPECT_THROW( network.addVisionTower( TestFixture::towerConfig() ), std::logic_error );
        }
    }
}
