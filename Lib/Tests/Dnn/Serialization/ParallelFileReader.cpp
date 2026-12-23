/**
 * @file ParallelFileReader.cpp
 * @brief ParallelFileReader's bytes and failures, and the pinned stream of a weights file that reads through it.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <format>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

import Mila;

namespace Mila::Tests::Dnn::Serialization
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Serialization;

    namespace
    {
        constexpr std::size_t kMiB = std::size_t{ 1024 } * 1024;

        std::vector<std::uint8_t> patterned( std::size_t bytes, std::size_t seed )
        {
            std::vector<std::uint8_t> out( bytes );

            for ( std::size_t i = 0; i < bytes; ++i )
                out[ i ] = static_cast<std::uint8_t>( i * 131 + ( i >> 8 ) * 7 + ( i >> 20 ) * 29 + seed );

            return out;
        }

        class ParallelFileReaderTest : public ::testing::Test
        {
        protected:

            std::filesystem::path path_ = std::filesystem::temp_directory_path()
                / std::format( "mila_parallel_reader_{}.bin", ::testing::UnitTest::GetInstance()->current_test_info()->name() );

            void TearDown() override
            {
                std::error_code ignored;
                std::filesystem::remove( path_, ignored );
            }

            void write( const std::vector<std::uint8_t>& bytes ) const
            {
                std::FILE* file = std::fopen( path_.string().c_str(), "wb" );

                ASSERT_NE( file, nullptr );
                EXPECT_EQ( std::fwrite( bytes.data(), 1, bytes.size(), file ), bytes.size() );
                std::fclose( file );
            }
        };
    }

    TEST_F( ParallelFileReaderTest, EveryPieceHoldsItsOwnBytes )
    {
        const std::vector<std::uint8_t> bytes = patterned( 37 * kMiB + 13, 0 );
        write( bytes );

        // Smaller than a request, exactly one, several with a remainder, empty, and up to the last byte.
        const std::vector<std::pair<std::size_t, std::size_t>> ranges{
            { 3, 5 }, { 1 * kMiB + 1, 8 * kMiB }, { 7, 20 * kMiB + 9 }, { 100, 0 }, { 37 * kMiB, 13 } };

        ParallelFileReader reader( path_ );

        for ( int pass = 0; pass < 3; ++pass )
        {
            std::vector<std::vector<std::uint8_t>> read;
            std::vector<ParallelFileReader::Piece> pieces;

            for ( const auto& [offset, size] : ranges )
                read.emplace_back( size );

            for ( std::size_t r = 0; r < ranges.size(); ++r )
                pieces.push_back( { .offset = ranges[ r ].first, .destination = read[ r ].data(), .bytes = ranges[ r ].second } );

            reader.read( pieces );

            for ( std::size_t r = 0; r < ranges.size(); ++r )
            {
                EXPECT_TRUE( std::equal( read[ r ].begin(), read[ r ].end(),
                    bytes.begin() + static_cast<std::ptrdiff_t>( ranges[ r ].first ) ) ) << "piece " << r << ", pass " << pass;
            }
        }
    }

    TEST_F( ParallelFileReaderTest, AFileThatEndsInsideAPieceIsAFailureAndTheNextReadIsNot )
    {
        const std::vector<std::uint8_t> bytes = patterned( 9 * kMiB, 0 );
        write( bytes );

        ParallelFileReader reader( path_ );
        std::vector<std::uint8_t> read( 40 * kMiB );

        const ParallelFileReader::Piece past_the_end{ .offset = 1, .destination = read.data(), .bytes = read.size() };
        const ParallelFileReader::Piece whole{ .offset = 0, .destination = read.data(), .bytes = bytes.size() };

        EXPECT_THROW( reader.read( { &past_the_end, 1 } ), std::runtime_error );
        EXPECT_NO_THROW( reader.read( { &whole, 1 } ) );
        EXPECT_TRUE( std::equal( bytes.begin(), bytes.end(), read.begin() ) );
    }

    TEST_F( ParallelFileReaderTest, AMissingFileIsAFailure )
    {
        EXPECT_THROW( ParallelFileReader{ path_ }, std::runtime_error );
    }

#ifdef MILA_HAS_CUDA
    namespace
    {
        // Large and small by turns, as a model's are, so that the buffers hold one blob and many; odd sizes, so that
        // what follows one in the file is not aligned.
        std::vector<std::vector<std::uint8_t>> writeMixedWeights( const std::filesystem::path& path )
        {
            std::vector<std::vector<std::uint8_t>> contents;

            for ( const std::size_t bytes : { 9 * kMiB + 1, std::size_t{ 3 }, 5 * kMiB + 7, std::size_t{ 1 }, 9 * kMiB + 1,
                std::size_t{ 65 }, std::size_t{ 64 }, 4 * kMiB, 4 * kMiB, 2 * kMiB, std::size_t{ 2 } } )
            {
                contents.push_back( patterned( bytes, contents.size() * 17 ) );
            }

            SafeTensorsWriter writer( path );

            for ( std::size_t t = 0; t < contents.size(); ++t )
                writer.declareTensor( std::format( "t{}", t ), TensorDataType::UINT8, shape_t{ static_cast<std::int64_t>( contents[ t ].size() ) } );

            writer.beginData();

            for ( std::size_t t = 0; t < contents.size(); ++t )
                writer.writeTensorData( std::format( "t{}", t ), contents[ t ].data(), contents[ t ].size() );

            writer.close();

            return contents;
        }
    }

    TEST_F( ParallelFileReaderTest, ThePinnedStreamHandsOverEveryTensorInFileOrder )
    {
        const std::vector<std::vector<std::uint8_t>> contents = writeMixedWeights( path_ );
        WeightsReader reader( path_ );
        std::size_t next = 0;

        reader.streamTensorBlobs<Compute::CudaPinnedMemoryResource>( [&]( const std::string& name, const ITensorBlob& blob )
        {
            ASSERT_LT( next, contents.size() );
            EXPECT_EQ( name, std::format( "t{}", next ) );
            ASSERT_EQ( blob.sizeBytes(), contents[ next ].size() );
            EXPECT_EQ( reinterpret_cast<std::uintptr_t>( blob.data() ) % 64, 0u ) << name;
            EXPECT_TRUE( std::equal( contents[ next ].begin(), contents[ next ].end(), static_cast<const std::uint8_t*>( blob.data() ) ) ) << name;
            ++next;
        } );

        EXPECT_EQ( next, contents.size() );
    }

    TEST_F( ParallelFileReaderTest, AConsumerThatThrowsEndsThePinnedStream )
    {
        writeMixedWeights( path_ );
        WeightsReader reader( path_ );

        for ( int last = 0; last < 11; ++last )
        {
            int seen = 0;

            EXPECT_THROW( reader.streamTensorBlobs<Compute::CudaPinnedMemoryResource>( [&]( const std::string&, const ITensorBlob& )
            {
                if ( seen++ == last )
                    throw std::invalid_argument( "refused" );
            } ), std::invalid_argument );
        }
    }
#endif
}
