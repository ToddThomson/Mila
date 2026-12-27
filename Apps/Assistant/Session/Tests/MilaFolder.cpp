/**
 * @file MilaFolder.cpp
 * @brief A project's `.mila`: made before a program may write the project, kept from it, never a link or a file, and gone
 *        with a folder nothing was put in (AssistantProjects.md 3.6).
 */

#include <gtest/gtest.h>
#include <chrono>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

import Assistant.MilaFolder;

namespace Mila::Tests::Apps::Assistant
{
    using namespace Mila::Assistant;

    namespace
    {
        namespace fs = std::filesystem;

        void write( const fs::path& path, const std::string& bytes )
        {
            fs::create_directories( path.parent_path() );
            std::ofstream( path, std::ios::binary ) << bytes;
        }

        class MilaFolderTest : public ::testing::Test
        {
        protected:

            void SetUp() override
            {
                root = fs::temp_directory_path() / std::format( "mila-folder-{}", std::chrono::steady_clock::now().time_since_epoch().count() );
                fs::create_directories( root );
            }

            void TearDown() override
            {
                std::error_code error;
                fs::remove_all( root, error );
            }

            fs::path root;
        };
    }

    TEST_F( MilaFolderTest, IsMadeForAProgramThatMayWriteTheProjectAndOnlyNamedForOneThatMayNot )
    {
        EXPECT_TRUE( MilaFolder::offLimits( root, false ).empty() );
        EXPECT_FALSE( fs::exists( root / ".mila" ) ) << "reading a project makes nothing in it";

        EXPECT_EQ( MilaFolder::offLimits( root, true ), std::vector<fs::path>{ root / ".mila" } );
        EXPECT_TRUE( fs::is_directory( root / ".mila" ) );

        std::ifstream ignore( root / ".mila" / ".gitignore", std::ios::binary );
        EXPECT_EQ( std::string( std::istreambuf_iterator<char>( ignore ), {} ), "*\n" );

        EXPECT_EQ( MilaFolder::offLimits( root, false ), std::vector<fs::path>{ root / ".mila" } );
    }

    TEST_F( MilaFolderTest, AFileInItsPlaceIsRefusedAndLeftAsItIs )
    {
        write( root / ".mila", "the person's" );

        EXPECT_THROW( (void)MilaFolder::offLimits( root, true ), std::runtime_error );
        EXPECT_THROW( (void)MilaFolder::offLimits( root, false ), std::runtime_error );
        EXPECT_TRUE( fs::is_regular_file( root / ".mila" ) );
    }

    TEST_F( MilaFolderTest, AProjectThatIsNotThereIsNotMade )
    {
        EXPECT_THROW( (void)MilaFolder::make( root / "gone" ), std::invalid_argument );
        EXPECT_FALSE( fs::exists( root / "gone" ) );
    }

    TEST_F( MilaFolderTest, AFolderGoesWithAnUnusedMilaAndStaysWithAFileOrAHistory )
    {
        fs::create_directories( root / "unused" );
        MilaFolder::make( root / "unused" );
        EXPECT_TRUE( MilaFolder::removeUnused( root / "unused" ) );
        EXPECT_FALSE( fs::exists( root / "unused" ) );

        write( root / "file" / "notes.txt", "mine" );
        MilaFolder::make( root / "file" );
        EXPECT_FALSE( MilaFolder::removeUnused( root / "file" ) );
        EXPECT_TRUE( fs::exists( root / "file" / "notes.txt" ) );

        // The files were deleted and the history can still put them back.
        write( root / "history" / ".mila" / "History" / "HEAD", "ref: refs/heads/history" );
        EXPECT_FALSE( MilaFolder::removeUnused( root / "history" ) );
        EXPECT_TRUE( fs::exists( root / "history" / ".mila" / "History" / "HEAD" ) );

        EXPECT_FALSE( MilaFolder::removeUnused( root / "gone" ) );
    }
}
