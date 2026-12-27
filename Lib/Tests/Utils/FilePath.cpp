/**
 * @file FilePath.cpp
 * @brief Files, weights, tokens, packages and stores under a folder whose name no ANSI code page holds.
 *
 * On Windows a path's own `string()` throws for such a name, and std::fopen given its ANSI text opens nothing. The
 * name mixes three scripts, so no one code page has it. Elsewhere a path is bytes and these hold already.
 */

#include <gtest/gtest.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <memory>
#include <string>
#include <system_error>
#include <vector>

import Mila;

namespace Mila::Tests::Utils
{
    using namespace Mila::Core;
    using namespace Mila::Dnn;

    namespace
    {
        const std::u8string kFolderName = u8"mila-\u65e5\u672c\u8a9e-\u0416-\u00e9";

        class FilePathTests : public ::testing::Test
        {
        protected:

            void SetUp() override
            {
                folder_ = std::filesystem::temp_directory_path() / kFolderName;
                remove();
                std::filesystem::create_directories( folder_ );
            }

            void TearDown() override
            {
                remove();
            }

            static void writeFile( const std::filesystem::path& path, const void* data, std::size_t bytes )
            {
                std::filesystem::create_directories( path.parent_path() );
                const FileHandle file = openFile( path, "wb" );
                ASSERT_NE( file, nullptr );
                ASSERT_EQ( std::fwrite( data, 1, bytes, file.get() ), bytes );
            }

            std::filesystem::path folder_;

        private:

            void remove() const
            {
                std::error_code ignored;
                std::filesystem::remove_all( folder_, ignored );
            }
        };
    }

    TEST_F( FilePathTests, TextIsUtf8AndNamesThePathAgain )
    {
        const std::string text = utf8FromPath( folder_.filename() );

        EXPECT_EQ( text, std::string( kFolderName.begin(), kFolderName.end() ) );
        EXPECT_EQ( pathFromUtf8( utf8FromPath( folder_ ) ), folder_ );
    }

    TEST_F( FilePathTests, AFileThatIsNotThereOpensAsNull )
    {
        EXPECT_EQ( openFile( folder_ / "absent", "rb" ), nullptr );
    }

    TEST_F( FilePathTests, WeightsAreWrittenAndRead )
    {
        const std::filesystem::path path = folder_ / "weights.safetensors";
        const std::vector<float> values{ 1.0f, -2.5f, 3.25f };

        {
            Serialization::SafeTensorsWriter writer( path );
            writer.declareTensor( "weight", TensorDataType::FP32, shape_t{ 3 } );
            writer.beginData();
            writer.writeTensorData( "weight", values.data(), values.size() * sizeof( float ) );
            writer.close();
        }

        Serialization::WeightsReader reader( path );
        const auto blob = reader.readTensorBlob<Compute::CpuMemoryResource>( "weight" );

        ASSERT_EQ( blob.sizeBytes(), values.size() * sizeof( float ) );
        EXPECT_EQ( std::memcmp( blob.data(), values.data(), blob.sizeBytes() ), 0 );
    }

    // The message has to name the file, not fail while it is written.
    TEST_F( FilePathTests, AMissingWeightsFileIsRefusedByName )
    {
        try
        {
            Serialization::WeightsReader reader( folder_ / "absent.safetensors" );
            FAIL() << "opened a file that is not there";
        } catch ( const std::runtime_error& error )
        {
            EXPECT_NE( std::string( error.what() ).find( std::string( kFolderName.begin(), kFolderName.end() ) ),
                std::string::npos ) << error.what();
        }
    }

    TEST_F( FilePathTests, TokensAreLoaded )
    {
        std::vector<std::uint32_t> tokens( 1000 );

        for ( std::size_t i = 0; i < tokens.size(); ++i )
        {
            tokens[ i ] = static_cast<std::uint32_t>( i );
        }

        const std::filesystem::path path = folder_ / "corpus.tokens";
        writeFile( path, tokens.data(), tokens.size() * sizeof( std::uint32_t ) );

        Data::TokenSequenceLoaderConfig config;
        config.verbose_logging = true;
        testing::internal::CaptureStdout();

        const Data::TokenSequenceLoader<Compute::CpuMemoryResource> loader(
            path, 2, 16, false, Compute::Device::Cpu(), config );

        testing::internal::GetCapturedStdout();
        EXPECT_EQ( loader.inputs().data()[ 1 ], 1 );
    }

    TEST_F( FilePathTests, AFolderHubServesAModelAndAStoreHoldsIt )
    {
        using namespace Mila::Distribution;

        const std::string payload = "the weights";
        const std::string digest = sha256Hex( payload.data(), payload.size() );
        const std::string manifest = std::format( R"({{ "manifest_version": 1, "name": "tiny", "architecture": "llama",
            "files": {{ "weights": {{ "path": "w.safetensors", "sha256": "{}", "bytes": {} }} }} }})", digest, payload.size() );
        const std::filesystem::path package = folder_ / "hub" / "tiny";

        writeFile( package / "mila.json", manifest.data(), manifest.size() );
        writeFile( package / "w.safetensors", payload.data(), payload.size() );

        const LocalDirectoryHub hub( folder_ / "hub" );
        ASSERT_EQ( hub.listModels( "mila-llm" ).size(), 1u );

        ModelCoordinate coordinate;
        coordinate.organization = "mila-llm";
        coordinate.repository = "tiny";
        EXPECT_EQ( hub.fetchManifest( coordinate ), manifest );

        std::string received;
        const FetchReport report = hub.fetchFile( coordinate, "w.safetensors", 0,
            [&received]( const char* data, std::size_t bytes ) { received.append( data, bytes ); return true; } );
        EXPECT_EQ( report.outcome, FetchOutcome::Complete ) << report.message;
        EXPECT_EQ( received, payload );

        ModelStore store( folder_ / "store" );
        store.install( ModelPackage::open( package ) );

        const auto installed = store.locate( "tiny" );
        ASSERT_TRUE( installed.has_value() );
        EXPECT_TRUE( std::filesystem::exists( installed->weights_path ) );
    }

#ifdef _WIN32
    // std::getenv gives such a value with a question mark for every character the code page lacks.
    TEST_F( FilePathTests, AnEnvironmentVariableNamesTheFolder )
    {
        ASSERT_EQ( ::_wputenv_s( L"MILA_FILE_PATH_TEST", folder_.c_str() ), 0 );

        const auto path = Mila::Distribution::readEnvironmentPath( "MILA_FILE_PATH_TEST" );
        ::_wputenv_s( L"MILA_FILE_PATH_TEST", L"" );

        ASSERT_TRUE( path.has_value() );
        EXPECT_EQ( *path, folder_ );
        EXPECT_FALSE( Mila::Distribution::readEnvironmentPath( "MILA_FILE_PATH_TEST" ).has_value() );
    }
#endif
}
