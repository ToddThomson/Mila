/**
 * @file NgramEmbedding.Metal.cpp
 * @brief NgramEmbedding on Metal: its hash by hand, Qwen 4's tiny reference id for id, and its table read from an FP8 file.
 *
 * The same checks as NgramEmbedding.Cuda.cpp, which describes the reference. That one skips when it is absent.
 */

#include <gtest/gtest.h>

import Mila;
import std;
import Serialization.Tensor;
import Serialization.SafeTensors;

#include "../MetalReference.h"
#include "NgramTable.Metal.h"

namespace Mila::Tests::Dnn::Components::Embeddings
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Tests::Dnn::MetalReference;
    using namespace Mila::Tests::Dnn::NgramTableMetal;

    namespace
    {
        namespace fs = std::filesystem;

        constexpr dim_t kSmallTableRows = 48;
        constexpr dim_t kSmallRowWidth = 2;
        constexpr float kSmallTableScale = 0.37f;

        /// A small hand-built table: sizes 7, 11, 13, 17 for two orders of two heads.
        NgramEmbeddingConfig smallConfig()
        {
            return NgramEmbeddingConfig( 3, 2, 8, 0 ).withHashConstants( { 3, 5, 7 }, { 7, 11, 13, 17 }, { 0, 7, 18, 31 }, kSmallTableRows );
        }

        /// Every byte of the small table, an FP8 E4M3 pattern that is never NaN.
        std::vector<std::uint8_t> smallTableBytes()
        {
            std::vector<std::uint8_t> bytes( static_cast<std::size_t>( kSmallTableRows * kSmallRowWidth ) );

            for ( std::size_t i = 0; i < bytes.size(); ++i )
            {
                bytes[i] = static_cast<std::uint8_t>( i * 37 + 11 );

                if ( ( bytes[i] & 0x7F ) == 0x7F )
                {
                    bytes[i] ^= 1;
                }
            }

            return bytes;
        }

        /// A table file in a directory of its own, removed with the object.
        class TableFile
        {
        public:

            TableFile( TensorDataType type, dim_t rows, bool with_scale )
                : directory_( fs::temp_directory_path() / std::format( "MilaNgramTable-{}", std::chrono::steady_clock::now().time_since_epoch().count() ) )
            {
                fs::create_directories( directory_ );

                std::vector<std::uint8_t> bytes = smallTableBytes();
                bytes.resize( storageBytesOf( type, rows ) );

                Serialization::SafeTensorsWriter writer( path() );
                writer.declareTensor( "weight", type, shape_t{ rows, kSmallRowWidth } );

                if ( with_scale )
                {
                    writer.declareTensor( "weight_scale", TensorDataType::FP32, shape_t{ 1 } );
                }

                writer.beginData();
                writer.writeTensorData( "weight", bytes.data(), bytes.size() );

                if ( with_scale )
                {
                    writer.writeTensorData( "weight_scale", &kSmallTableScale, sizeof( float ) );
                }

                writer.close();
            }

            TableFile() : TableFile( TensorDataType::FP8_E4M3, kSmallTableRows, true )
            {
            }

            ~TableFile()
            {
                std::error_code ignored;
                fs::remove_all( directory_, ignored );
            }

            fs::path path() const
            {
                return directory_ / "ngram_table.safetensors";
            }

        private:

            static std::size_t storageBytesOf( TensorDataType type, dim_t rows )
            {
                return static_cast<std::size_t>( rows * kSmallRowWidth ) * ( type == TensorDataType::FP8_E4M3 ? 1 : 2 );
            }

            fs::path directory_;
        };

        template<typename TPrecisionConstant>
        class NgramEmbeddingMetal : public ::testing::Test
        {
        protected:
            static constexpr TensorDataType P = TPrecisionConstant::value;

            using EmbeddingType = NgramEmbedding<DeviceType::Metal, P>;
            using FileEmbeddingType = NgramEmbedding<DeviceType::Metal, P, EmbeddingTableResidency::File>;

            static std::unique_ptr<EmbeddingType> built( const NgramEmbeddingConfig& config, dim_t length, dim_t decode_tokens = 1 )
            {
                auto embedding = std::make_unique<EmbeddingType>( "ngram", config, Device::Metal( 0 ) );
                embedding->build( BuildContext( shape_t{ 1, length }, RuntimeMode::Inference, true ).withDecodeTokens( decode_tokens ) );

                return embedding;
            }

            static std::unique_ptr<FileEmbeddingType> builtFromFile( const TableFile& file, dim_t length )
            {
                auto embedding = std::make_unique<FileEmbeddingType>( "ngram", smallConfig(), Device::Metal( 0 ) );
                embedding->build( BuildContext( shape_t{ 1, length }, RuntimeMode::Inference, false ) );
                embedding->mapTable( file.path() );

                return embedding;
            }

            /// The small file's values held on the device: each byte dequantized on the host.
            static std::unique_ptr<EmbeddingType> builtWithDequantizedTable( dim_t length )
            {
                auto embedding = built( smallConfig(), length );
                const auto bytes = smallTableBytes();

                std::vector<float> table( bytes.size() );
                std::ranges::transform( bytes, table.begin(), []( std::uint8_t byte ) { return decodeE4M3( byte ) * kSmallTableScale; } );
                loadValues( *embedding, table );

                return embedding;
            }

            template<typename TEmbedding>
            static std::vector<std::int32_t> idsOf( TEmbedding& embedding )
            {
                embedding.synchronize();

                const auto host = toHost<TensorDataType::INT32>( embedding.ngramIds() );

                return std::vector<std::int32_t>( host.data(), host.data() + host.size() );
            }

            template<typename TEmbedding>
            static std::vector<float> read( TEmbedding& embedding, const typename EmbeddingType::TensorType& output )
            {
                embedding.synchronize();

                return readFloats<P>( output );
            }
        };

        TYPED_TEST_SUITE( NgramEmbeddingMetal, Precisions, PrecisionNames );
    }

    // Token 4 after 2 and 3: the bigram mixes (4 * 3) ^ (3 * 5) = 12 ^ 15 = 3, the trigram 3 ^ (2 * 7) = 3 ^ 14 = 13.
    TYPED_TEST( NgramEmbeddingMetal, HashMatchesHandComputedRows )
    {
        auto embedding = TestFixture::built( smallConfig(), 3 );
        ( void )embedding->prefill( idTensor( std::array{ 2, 3, 4 } ), 0 );

        const auto rows = TestFixture::idsOf( *embedding );

        EXPECT_EQ( ( std::vector<std::int32_t>( rows.end() - 4, rows.end() ) ), ( std::vector<std::int32_t>{ 3, 3 + 7, 0 + 18, 13 + 31 } ) );
    }

    // An EOS ends a segment: the token after it sees only eos behind it, as the first token of a sequence does.
    TYPED_TEST( NgramEmbeddingMetal, TokenAfterEosHashesLikeTheFirstToken )
    {
        auto embedding = TestFixture::built( smallConfig(), 4 );
        ( void )embedding->prefill( idTensor( std::array{ 4, 9, 0, 4 } ), 0 );

        const auto rows = TestFixture::idsOf( *embedding );

        EXPECT_EQ( ( std::vector<std::int32_t>( rows.end() - 4, rows.end() ) ), ( std::vector<std::int32_t>( rows.begin(), rows.begin() + 4 ) ) );
    }

    // ( 1 * -3 ) ^ ( 0 * 1 ) = -3, and floor_mod( -3, 7 ) = 4 where -3 % 7 = -3.
    TYPED_TEST( NgramEmbeddingMetal, ANegativeMixedValueMapsIntoTheHead )
    {
        auto embedding = TestFixture::built( NgramEmbeddingConfig( 2, 1, 4, 0 ).withHashConstants( { -3, 1 }, { 7 }, { 0 }, 8 ), 1 );
        ( void )embedding->prefill( idTensor( std::array{ 1 } ), 0 );

        EXPECT_EQ( TestFixture::idsOf( *embedding )[0], 4 );
    }

    // Multipliers of the size Qwen 4 draws, whose products wrap 64 bits, over more positions than a threadgroup has threads and with
    // EOS tokens among them, against the definition on the host.
    TYPED_TEST( NgramEmbeddingMetal, ALongChunkWithWrappingProductsIsItsDefinition )
    {
        constexpr std::int64_t kEos = 5;
        constexpr int kTokens = 300;

        const std::vector<std::int64_t> multipliers{ 6148914691236517205, -7046029254386353131, 1609587929392839161 };
        const std::vector<std::int64_t> sizes{ 1000003, 1000033, 1000037, 1000039 };
        const std::vector<std::int64_t> offsets{ 0, 1000003, 2000036, 3000073 };

        auto embedding = TestFixture::built( NgramEmbeddingConfig( 3, 2, 4, kEos ).withHashConstants( multipliers, sizes, offsets, 4000112 ), kTokens );

        std::mt19937 engine( 91 );
        std::vector<std::int32_t> tokens( kTokens );
        std::ranges::generate( tokens, [&] { return engine() % 6 == 0 ? static_cast<std::int32_t>( kEos ) : static_cast<std::int32_t>( engine() % 250000 ); } );

        ( void )embedding->prefill( idTensor( tokens ), 0 );
        const auto actual = TestFixture::idsOf( *embedding );

        std::vector<std::int32_t> expected;

        for ( int t = 0; t < kTokens; ++t )
        {
            std::uint64_t mixed = static_cast<std::uint64_t>( tokens[t] ) * static_cast<std::uint64_t>( multipliers[0] );
            bool cut = false;

            for ( int s = 1; s < 3; ++s )
            {
                cut = cut || t - s < 0 || tokens[t - s] == kEos;
                mixed ^= static_cast<std::uint64_t>( cut ? kEos : tokens[t - s] ) * static_cast<std::uint64_t>( multipliers[s] );

                for ( int head = ( s - 1 ) * 2; head < s * 2; ++head )
                {
                    const std::int64_t remainder = static_cast<std::int64_t>( mixed ) % sizes[head];

                    expected.push_back( static_cast<std::int32_t>( offsets[head] + ( remainder < 0 ? remainder + sizes[head] : remainder ) ) );
                }
            }
        }

        EXPECT_EQ( actual, expected );
    }

    // Two sequences at once: each hashes over its own ids and keeps its own history.
    TYPED_TEST( NgramEmbeddingMetal, EachSequenceOfABatchKeepsItsOwnHistory )
    {
        const std::array<std::int32_t, 6> first{ 2, 3, 4, 6, 9, 1 };
        const std::array<std::int32_t, 6> second{ 7, 0, 8, 5, 3, 3 };

        typename TestFixture::EmbeddingType together( "ngram", smallConfig(), Device::Metal( 0 ) );
        together.build( BuildContext( shape_t{ 2, 3 }, RuntimeMode::Inference, true ) );

        auto one = TestFixture::built( smallConfig(), 3 );
        auto other = TestFixture::built( smallConfig(), 3 );

        for ( const std::size_t chunk : { std::size_t{ 0 }, std::size_t{ 3 } } )
        {
            std::vector<std::int32_t> both( first.begin() + chunk, first.begin() + chunk + 3 );
            both.insert( both.end(), second.begin() + chunk, second.begin() + chunk + 3 );

            DeviceInt32 ids( Device::Metal( 0 ), shape_t{ 2, 3 } );
            fill( ids, std::span<const std::int32_t>( both ) );

            ( void )together.prefill( ids, static_cast<dim_t>( chunk ) );
            ( void )one->prefill( idTensor( std::span( first ).subspan( chunk, 3 ) ), static_cast<dim_t>( chunk ) );
            ( void )other->prefill( idTensor( std::span( second ).subspan( chunk, 3 ) ), static_cast<dim_t>( chunk ) );

            auto expected = TestFixture::idsOf( *one );
            const auto rest = TestFixture::idsOf( *other );
            expected.insert( expected.end(), rest.begin(), rest.end() );

            EXPECT_EQ( TestFixture::idsOf( together ), expected ) << "chunk at " << chunk;
        }
    }

    // A chunk shorter than the history keeps the older ids: the decode after [2, 3] then [4] hashes 4 after 3 and 2.
    TYPED_TEST( NgramEmbeddingMetal, TokenByTokenEqualsOneChunk )
    {
        const std::array tokens{ 2, 3, 4, 6 };

        auto whole = TestFixture::built( smallConfig(), 4 );
        ( void )whole->prefill( idTensor( tokens ), 0 );
        const auto expected = TestFixture::idsOf( *whole );

        auto stepped = TestFixture::built( smallConfig(), 4 );
        ( void )stepped->prefill( idTensor( std::span( tokens ).first( 1 ) ), 0 );

        for ( std::size_t t = 1; t < tokens.size(); ++t )
        {
            ( void )stepped->decode( idTensor( std::span( tokens ).subspan( t, 1 ) ), static_cast<dim_t>( t ) );

            EXPECT_EQ( TestFixture::idsOf( *stepped ), ( std::vector<std::int32_t>( expected.begin() + t * 4, expected.begin() + t * 4 + 4 ) ) ) << t;
        }
    }

    // Three drafted tokens of which two stay: the ids left behind are those two's, so the next token hashes as if one at a time.
    TYPED_TEST( NgramEmbeddingMetal, DraftedTokensAdvanceTheHistoryByThoseThatStay )
    {
        auto drafted = TestFixture::built( smallConfig(), 4, 3 );
        auto stepped = TestFixture::built( smallConfig(), 4 );

        for ( auto* embedding : { drafted.get(), stepped.get() } )
        {
            ( void )embedding->prefill( idTensor( std::array{ 2, 3 } ), 0 );
        }

        ( void )drafted->decodeTokens( idTensor( std::array{ 4, 6, 9 } ), 2 );
        const auto together = TestFixture::idsOf( *drafted );
        drafted->advanceState( 2 );

        for ( const int t : { 0, 1 } )
        {
            ( void )stepped->decode( idTensor( std::array{ t == 0 ? 4 : 6 } ), 2 + t );

            EXPECT_EQ( ( std::vector<std::int32_t>( together.begin() + t * 4, together.begin() + t * 4 + 4 ) ), TestFixture::idsOf( *stepped ) ) << t;
        }

        for ( auto* embedding : { drafted.get(), stepped.get() } )
        {
            ( void )embedding->decode( idTensor( std::array{ 8 } ), 4 );
        }

        EXPECT_EQ( TestFixture::idsOf( *drafted ), TestFixture::idsOf( *stepped ) );
    }

    TYPED_TEST( NgramEmbeddingMetal, DecodeBeforeAnyPrefillIsRefused )
    {
        auto embedding = TestFixture::built( smallConfig(), 1 );

        EXPECT_THROW( ( void )embedding->decode( idTensor( std::array{ 3 } ), 0 ), std::logic_error );
    }

    TYPED_TEST( NgramEmbeddingMetal, AConfigBeyondTheKernelLimitsIsRefused )
    {
        std::vector<std::int64_t> offsets( 9 );

        for ( std::size_t i = 0; i < offsets.size(); ++i )
        {
            offsets[i] = static_cast<std::int64_t>( i ) * 7;
        }

        const auto config = NgramEmbeddingConfig( 10, 1, 9, 0 ).withHashConstants(
            std::vector<std::int64_t>( 10, 3 ), std::vector<std::int64_t>( 9, 7 ), offsets, 63 );

        EXPECT_ANY_THROW( ( typename TestFixture::EmbeddingType( "ngram", config, Device::Metal( 0 ) ) ) );
    }

    // Every id equals the reference's across the EOS tokens and the chunk boundary, and every embedding is the row its id names.
    TYPED_TEST( NgramEmbeddingMetal, EveryIdAndEveryEmbeddingEqualsTheCapture )
    {
        if ( !fs::exists( capturePath() ) )
        {
            GTEST_SKIP() << "Qwen 4 tiny reference not present at: " << captureDirectory().string();
        }

        const auto config = captureNgramConfig();
        const auto row_width = static_cast<std::size_t>( config.getRowWidth() );
        Serialization::WeightsReader capture( capturePath() );

        auto embedding = TestFixture::built( config, kWidestStep );
        loadValues( *embedding, valuesOf<float>( capture, "weights.layer1.ple.ngram_table" ) );

        const auto table = readFloats<TypeParam::value>( *static_cast<const typename TestFixture::EmbeddingType::TensorType*>( embedding->getParameters()[0] ) );
        const auto tokens = valuesOf<std::int32_t>( capture, "tokens" );

        for ( const Step& step : captureSteps() )
        {
            const auto ids = idTensor( std::span( tokens ).subspan( static_cast<std::size_t>( step.first ), static_cast<std::size_t>( step.length ) ) );
            const auto output = TestFixture::read( *embedding, step.length > 1 ? embedding->prefill( ids, step.first ) : embedding->decode( ids, step.first ) );
            const auto expected_ids = valuesOf<std::int32_t>( capture, step.name + ".layer1.ple.ngram_ids" );

            EXPECT_EQ( TestFixture::idsOf( *embedding ), expected_ids ) << step.name;

            std::vector<float> expected;

            for ( const std::int32_t id : expected_ids )
            {
                expected.insert( expected.end(), table.begin() + id * row_width, table.begin() + ( id + 1 ) * row_width );
            }

            EXPECT_EQ( output, expected ) << step.name;
        }
    }

    // Rows read from the file and dequantized equal the same values held as a table, at every prefill and decode step, bit for bit.
    TYPED_TEST( NgramEmbeddingMetal, AFileTableEqualsTheSameValuesOnTheDevice )
    {
        const TableFile file;
        const std::vector<std::int32_t> tokens{ 2, 3, 4, 0, 6, 2, 9, 4, 4, 0, 1, 3 };
        const auto prompt = idTensor( std::span( tokens ).first( 4 ) );

        auto on_device = TestFixture::builtWithDequantizedTable( 4 );
        auto from_file = TestFixture::builtFromFile( file, 4 );

        const auto expected_prompt = TestFixture::read( *on_device, on_device->prefill( prompt, 0 ) );
        EXPECT_EQ( TestFixture::read( *from_file, from_file->prefill( prompt, 0 ) ), expected_prompt );

        for ( std::size_t t = 4; t < tokens.size(); ++t )
        {
            const auto ids = idTensor( std::span( tokens ).subspan( t, 1 ) );

            // Prepared twice, as the replay self-check does: it leaves the history alone.
            from_file->prepareDecode( ids );
            from_file->prepareDecode( ids );

            const auto expected = TestFixture::read( *on_device, on_device->decode( ids, static_cast<dim_t>( t ) ) );

            EXPECT_EQ( TestFixture::read( *from_file, from_file->decode( ids, static_cast<dim_t>( t ) ) ), expected ) << t;
            EXPECT_EQ( TestFixture::idsOf( *from_file ), TestFixture::idsOf( *on_device ) ) << t;
        }
    }

    // A chunk whose rows were read ahead equals one whose rows were not, over full chunks and a last short one, and so does a new
    // prompt after a read whose chunk never came.
    TYPED_TEST( NgramEmbeddingMetal, ReadingAFileTableAheadChangesNothing )
    {
        const TableFile file;
        const std::vector<std::vector<std::int32_t>> chunks{ { 2, 3, 4, 0 }, { 6, 2, 9, 4 }, { 4, 0, 1, 3 }, { 7, 5 } };

        auto on_device = TestFixture::builtWithDequantizedTable( 4 );
        auto from_file = TestFixture::builtFromFile( file, 4 );

        for ( const std::size_t prefilled : { std::size_t{ 2 }, chunks.size() } )
        {
            dim_t position = 0;

            for ( std::size_t chunk = 0; chunk < prefilled; ++chunk )
            {
                const auto ids = idTensor( chunks[chunk] );
                const auto expected = TestFixture::read( *on_device, on_device->prefill( ids, position ) );
                const auto& output = from_file->prefill( ids, position );

                // Before the output is read, as the network does it.
                if ( chunk + 1 < chunks.size() )
                {
                    from_file->readAhead( idTensor( chunks[chunk + 1] ) );
                }

                EXPECT_EQ( TestFixture::read( *from_file, output ), expected ) << "chunk " << chunk;
                position += static_cast<dim_t>( chunks[chunk].size() );
            }
        }
    }

    TYPED_TEST( NgramEmbeddingMetal, AFileThatIsNotTheTableIsRefused )
    {
        typename TestFixture::FileEmbeddingType embedding( "ngram", smallConfig(), Device::Metal( 0 ) );

        EXPECT_THROW( embedding.mapTable( TableFile( TensorDataType::BF16, kSmallTableRows, true ).path() ), std::invalid_argument ) << "not FP8";
        EXPECT_THROW( embedding.mapTable( TableFile( TensorDataType::FP8_E4M3, kSmallTableRows, false ).path() ), std::invalid_argument ) << "no scale";
        EXPECT_THROW( embedding.mapTable( TableFile( TensorDataType::FP8_E4M3, kSmallTableRows - 1, true ).path() ), std::invalid_argument ) << "a row short";
    }
}
