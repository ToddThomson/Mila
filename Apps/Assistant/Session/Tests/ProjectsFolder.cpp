/**
 * @file ProjectsFolder.cpp
 * @brief Mila proposes a new project's folder in `Mila` under the person's documents folder, named for the project, and
 *        never takes over a folder already there (AssistantProjects.md 2.1).
 */

#include <gtest/gtest.h>
#include <atomic>
#include <filesystem>
#include <format>
#include <string>
#include <system_error>

import Assistant.ProjectsFolder;

namespace Mila::Tests::Apps::Assistant
{
    using namespace Mila::Assistant;

    namespace
    {
        class ProjectsFolderTest : public ::testing::Test
        {
        protected:

            void SetUp() override
            {
                static std::atomic<int> counter{ 0 };

                parent_ = std::filesystem::temp_directory_path() / std::format( "mila_projects_folder_test_{}", counter++ );
                std::filesystem::remove_all( parent_ );
            }

            void TearDown() override
            {
                std::error_code ignored;
                std::filesystem::remove_all( parent_, ignored );
            }

            std::filesystem::path parent_;
        };
    }

    TEST_F( ProjectsFolderTest, AFolderIsMadeNamedForTheProjectBesideOneAlreadyThereWhichIsLeft )
    {
        std::filesystem::create_directories( parent_ / "Lisbon Trip" );
        std::filesystem::create_directories( parent_ / "Garden" );

        const std::filesystem::path made = makeProjectFolder( parent_, "Lisbon Trip" );
        const std::filesystem::path fresh = makeProjectFolder( parent_, "Calculator app" );

        EXPECT_EQ( made, parent_ / "Lisbon Trip 2" );
        EXPECT_TRUE( std::filesystem::is_directory( made ) );
        EXPECT_EQ( fresh, parent_ / "Calculator app" );
        EXPECT_EQ( makeProjectFolder( parent_, "Lisbon Trip" ), parent_ / "Lisbon Trip 3" );
    }

    TEST_F( ProjectsFolderTest, ANameIsKeptToWhatEveryFileSystemTakesBesideOneThatAlreadyIs )
    {
        EXPECT_EQ( makeProjectFolder( parent_, "Plans: 2027/Q1?" ).filename(), "Plans  2027 Q1" );
        EXPECT_EQ( makeProjectFolder( parent_, "Notes..." ).filename(), "Notes" );
        EXPECT_EQ( makeProjectFolder( parent_, "con" ).filename(), "con project" ) << "a name Windows reserves";
        EXPECT_EQ( makeProjectFolder( parent_, "  ///  " ).filename(), "Project" );
        EXPECT_EQ( makeProjectFolder( parent_, "Kyoto in November" ).filename(), "Kyoto in November" );
    }

    // Todd, 2026-12-01: the project "Hello World" in the folder "Hello World 2" read as two things.
    TEST_F( ProjectsFolderTest, AProjectWhoseFolderNeededANumberTakesItToo )
    {
        std::filesystem::create_directories( parent_ / "Hello World" );

        EXPECT_EQ( projectNameFor( "Hello World", makeProjectFolder( parent_, "Hello World" ) ), "Hello World 2" );
        EXPECT_EQ( projectNameFor( "Garden", makeProjectFolder( parent_, "Garden" ) ), "Garden" );
        EXPECT_EQ( projectNameFor( "Plans: Q1?", makeProjectFolder( parent_, "Plans: Q1?" ) ), "Plans: Q1?" )
            << "a name the file system could not take whole is still the project's own";
        EXPECT_EQ( projectNameFor( "Plans: Q1?", makeProjectFolder( parent_, "Plans: Q1?" ) ), "Plans: Q1? 2" );
        EXPECT_EQ( projectNameFor( "Garden", parent_ / "Garden plans" ), "Garden" ) << "only a number is the folder's";
    }

    // make_project's card shows where the project would be made before it is (AssistantProjects.md 7.4, 10.1).
    TEST_F( ProjectsFolderTest, TheFolderAProjectWouldGetIsTheOneItGetsAndNothingIsMadeToSayIt )
    {
        std::filesystem::create_directories( parent_ / "Frogs" );

        const std::filesystem::path shown = projectFolderFor( parent_, "Frogs" );

        EXPECT_EQ( shown, parent_ / "Frogs 2" );
        EXPECT_FALSE( std::filesystem::exists( shown ) );
        EXPECT_EQ( makeProjectFolder( parent_, "Frogs" ), shown );
        EXPECT_EQ( projectFolderFor( parent_, "Plans: Q1?" ), parent_ / "Plans  Q1" );
    }

    TEST( ProjectsFolderPlaceTest, NewProjectsAreProposedInMilaUnderTheDocumentsFolder )
    {
        const std::filesystem::path place = proposedProjectsFolder();

        EXPECT_EQ( place.filename(), "Mila" );
        EXPECT_TRUE( place.is_absolute() ) << place.string();
    }
}
