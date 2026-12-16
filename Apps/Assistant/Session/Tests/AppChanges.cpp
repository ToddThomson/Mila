/**
 * @file AppChanges.cpp
 * @brief Mila reading and changing a project's app (AssistantProjectApps.md 4.6, step 4): what read_app gives, a new
 *        version written only once the window's check found no problem, edits made exactly, and nothing changed with
 *        no window, on a stop, or for a wrong use.
 */

#include <gtest/gtest.h>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

import nlohmann.json;
import Assistant.AppChanges;

namespace Mila::Tests::Apps::Assistant
{
    using namespace Mila::Assistant;

    namespace
    {
        /// An app as the kit's are written: @p body, then the script that starts it.
        std::string kitApp( std::string body )
        {
            return body + "<script>kit.start( { name: 'A', version: 1 }, () => {} );</script>";
        }

        class AppChangesTest : public ::testing::Test
        {
        protected:

            void SetUp() override
            {
                static int counter = 0;
                root_ = std::filesystem::temp_directory_path() / std::format( "mila_app_changes_test_{}", counter++ ) / "Spending";
                std::filesystem::remove_all( root_.parent_path() );
                std::filesystem::create_directories( root_ );
            }

            void TearDown() override
            {
                std::error_code ignored;
                std::filesystem::remove_all( root_.parent_path(), ignored );
            }

            void kitIsKnown()
            {
                changes_.handle( { { "type", "app.kit" }, { "version", 1 }, { "description", "# The kit, version 1" } } );
            }

            std::optional<std::string> file( const char* name ) const
            {
                std::ifstream stream( root_ / "App" / name, std::ios::binary );

                if ( !stream )
                    return std::nullopt;

                return std::string( std::istreambuf_iterator<char>( stream ), {} );
            }

            AppChanges::Outcome change( const nlohmann::json& arguments, std::stop_token stop = {} )
            {
                return changes_.change( "project-a", root_, arguments, stop );
            }

            std::filesystem::path root_;

            // What the window says of each check; each check sent is kept, and answered at once with these problems.
            std::optional<std::vector<std::string>> answer_{ std::vector<std::string>{} };
            std::vector<nlohmann::ordered_json> checks_;
            AppChanges changes_{ [this]( std::string_view type, nlohmann::ordered_json fields )
                {
                    EXPECT_EQ( type, "app.check" );
                    checks_.push_back( fields );

                    if ( answer_.has_value() )
                        changes_.handle( { { "type", "app.checked" }, { "id", fields[ "id" ] }, { "problems", *answer_ } } );
                } };
        };
    }

    TEST_F( AppChangesTest, ReadSaysThereIsNoAppAndNoKitUntilThereAre )
    {
        const nlohmann::ordered_json empty = changes_.read( root_ );

        EXPECT_TRUE( empty[ "app_html" ].is_null() );
        EXPECT_TRUE( empty[ "kit_description" ].is_null() );
        EXPECT_NE( empty[ "note" ].get<std::string>().find( "no app yet" ), std::string::npos );
        EXPECT_NE( empty[ "note" ].get<std::string>().find( "has not given the kit" ), std::string::npos );

        kitIsKnown();
        ASSERT_TRUE( change( { { "html", kitApp( "<p>spending</p>" ) }, { "tools", { "list_records" } } } ).kept );

        const nlohmann::ordered_json read = changes_.read( root_ );

        EXPECT_EQ( read[ "app_html" ], kitApp( "<p>spending</p>" ) );
        EXPECT_EQ( read[ "app_json" ][ "tools" ], nlohmann::json( { "list_records" } ) );
        EXPECT_EQ( read[ "kit_version" ], 1 );
        EXPECT_EQ( read[ "kit_description" ], "# The kit, version 1" );
        EXPECT_FALSE( read.contains( "note" ) );
    }

    TEST_F( AppChangesTest, TheFileToolsWritingTheAppAreMadeWriteAppCalls )
    {
        const auto asApp = [ this ]( std::string_view tool, nlohmann::json arguments ) { return AppChanges::fromFileTool( tool, arguments, root_ ); };

        // The app however the path is written; anything else is the file tool's own.
        EXPECT_EQ( asApp( "write_file", { { "path", "App/app.html" }, { "content", "<p>a</p>" } } ), nlohmann::json( { { "html", "<p>a</p>" } } ) );
        EXPECT_TRUE( asApp( "write_file", { { "path", "./app/APP.html" }, { "content", "x" } } ).has_value() );
        EXPECT_TRUE( asApp( "write_file", { { "path", "Notes/../App/app.html" }, { "content", "x" } } ).has_value() );
        EXPECT_TRUE( asApp( "write_file", { { "path", ( root_ / "App" / "app.html" ).string() }, { "content", "x" } } ).has_value() );
        EXPECT_FALSE( asApp( "write_file", { { "path", "App/app.json" }, { "content", "{}" } } ).has_value() );
        EXPECT_FALSE( asApp( "write_file", { { "path", "Notes/app.html" }, { "content", "x" } } ).has_value() );
        EXPECT_FALSE( asApp( "read_file", { { "path", "App/app.html" } } ).has_value() );
        EXPECT_FALSE( asApp( "write_file", { { "path", "App/app.html" } } ).has_value() ) << "no content is the file tool's to refuse";

        // An edit is the same edit to the version there, checked before it is kept.
        kitIsKnown();
        ASSERT_TRUE( change( { { "html", kitApp( "<p>old</p>" ) } } ).kept );

        const std::optional<nlohmann::json> edit = asApp( "edit_file", { { "path", "App/app.html" }, { "old_text", "old" }, { "new_text", "new" } } );

        ASSERT_TRUE( edit.has_value() );
        answer_ = std::vector<std::string>{ "page \"biology\" takes no params" };
        EXPECT_FALSE( change( *edit ).kept );
        EXPECT_EQ( file( "app.html" ), kitApp( "<p>old</p>" ) );

        answer_ = std::vector<std::string>{};
        EXPECT_TRUE( change( *edit ).kept );
        EXPECT_EQ( file( "app.html" ), kitApp( "<p>new</p>" ) );
    }

    TEST_F( AppChangesTest, ANewVersionIsWrittenOnlyOnceTheWindowsCheckFoundNoProblem )
    {
        kitIsKnown();
        answer_ = std::vector<std::string>{ "ReferenceError: rows is not defined (line 12)" };

        const AppChanges::Outcome refused = change( { { "html", kitApp( "<script>rows.map()</script>" ) }, { "name", "Spending" } } );

        EXPECT_FALSE( refused.kept );
        EXPECT_NE( refused.text.find( "rows is not defined" ), std::string::npos );
        EXPECT_FALSE( file( "app.html" ).has_value() );
        ASSERT_EQ( checks_.size(), 1u );
        EXPECT_EQ( checks_[ 0 ][ "project" ], "project-a" );
        EXPECT_EQ( checks_[ 0 ][ "app" ][ "html" ], kitApp( "<script>rows.map()</script>" ) );
        EXPECT_EQ( checks_[ 0 ][ "app" ][ "kit" ], 1 );

        answer_ = std::vector<std::string>{};

        const AppChanges::Outcome kept = change( { { "html", kitApp( "<p>ok</p>" ) }, { "name", "Spending" }, { "tools", { "list_records", "read_record" } } } );

        EXPECT_TRUE( kept.kept );
        EXPECT_EQ( file( "app.html" ), kitApp( "<p>ok</p>" ) );
        EXPECT_EQ( kept.app[ "html" ], kitApp( "<p>ok</p>" ) );
        EXPECT_EQ( kept.app[ "name" ], "Spending" );

        const nlohmann::json about = nlohmann::json::parse( *file( "app.json" ) );

        EXPECT_EQ( about[ "kit" ], 1 );
        EXPECT_EQ( about[ "tools" ], nlohmann::json( { "list_records", "read_record" } ) );
        EXPECT_EQ( checks_.back()[ "tools" ], nlohmann::json( { "list_records", "read_record" } ) );
    }

    TEST_F( AppChangesTest, EditsAreMadeExactlyAndTheRestOfAppJsonIsKept )
    {
        kitIsKnown();
        ASSERT_TRUE( change( { { "html", kitApp( "<h1>Spending</h1><p>by month</p>" ) }, { "tools", { "list_records" } } } ).kept );

        const AppChanges::Outcome edited = change( { { "edits", { { { "old", "by month" }, { "new", "by week" } } } } } );

        EXPECT_TRUE( edited.kept );
        EXPECT_EQ( file( "app.html" ), kitApp( "<h1>Spending</h1><p>by week</p>" ) );
        EXPECT_EQ( nlohmann::json::parse( *file( "app.json" ) )[ "tools" ], nlohmann::json( { "list_records" } ) );
        EXPECT_EQ( nlohmann::json::parse( *file( "app.json" ) )[ "name" ], "Spending" );

        EXPECT_THROW( change( { { "edits", { { { "old", "by year" }, { "new", "x" } } } } } ), std::invalid_argument );
        EXPECT_THROW( change( { { "edits", { { { "old", "h1>" }, { "new", "h2>" } } } } } ), std::invalid_argument ) << "twice in the document";
        EXPECT_EQ( file( "app.html" ), kitApp( "<h1>Spending</h1><p>by week</p>" ) );
    }

    TEST_F( AppChangesTest, NothingIsChangedWithNoWindowOnAStopOrForAWrongUse )
    {
        const AppChanges::Outcome no_window = change( { { "html", kitApp( "<p>x</p>" ) } } );

        EXPECT_FALSE( no_window.kept );
        EXPECT_NE( no_window.text.find( "has not given the kit" ), std::string::npos );
        EXPECT_TRUE( checks_.empty() );

        kitIsKnown();
        answer_.reset();

        std::stop_source stop;
        stop.request_stop();

        const AppChanges::Outcome stopped = change( { { "html", kitApp( "<p>x</p>" ) } }, stop.get_token() );

        EXPECT_FALSE( stopped.kept );
        EXPECT_NE( stopped.text.find( "Stopped" ), std::string::npos );

        // An answer to a check nobody waits on any more changes nothing.
        changes_.handle( { { "type", "app.checked" }, { "id", checks_.back()[ "id" ] }, { "problems", nlohmann::json::array() } } );
        EXPECT_FALSE( file( "app.html" ).has_value() );

        answer_ = std::vector<std::string>{};
        EXPECT_THROW( change( { { "edits", { { { "old", "a" }, { "new", "b" } } } } } ), std::invalid_argument ) << "no app to edit";
        EXPECT_THROW( change( { { "html", kitApp( "<p>x</p>" ) }, { "edits", nlohmann::json::array() } } ), std::invalid_argument );
        EXPECT_THROW( change( { { "html", "   " } } ), std::invalid_argument );
        EXPECT_THROW( change( { { "html", std::string( 5 * 1024 * 1024, 'x' ) } } ), std::invalid_argument );
        EXPECT_THROW( change( { { "html", kitApp( "<p>x</p>" ) }, { "tools", { "run_command" } } } ), std::invalid_argument );
        EXPECT_FALSE( file( "app.html" ).has_value() );
    }

    TEST_F( AppChangesTest, ALateAnswerToAnEarlierCheckIsNotTakenAsTheVerdictOnANewOne )
    {
        std::vector<std::string> sent;
        AppChanges* waiting = nullptr;
        AppChanges quick( [ & ]( std::string_view, nlohmann::ordered_json fields )
            {
                sent.push_back( fields[ "id" ].get<std::string>() );

                // The window answers the check before this one, late, and never this one.
                if ( sent.size() == 2 )
                    waiting->handle( { { "type", "app.checked" }, { "id", sent.front() }, { "problems", nlohmann::json::array() } } );
            }, std::chrono::milliseconds( 200 ) );

        waiting = &quick;
        quick.handle( { { "type", "app.kit" }, { "version", 1 }, { "description", "kit" } } );

        EXPECT_FALSE( quick.change( "project-a", root_, { { "html", kitApp( "<p>first</p>" ) } }, {} ).kept );

        const AppChanges::Outcome second = quick.change( "project-a", root_, { { "html", kitApp( "<p>second</p>" ) } }, {} );

        ASSERT_EQ( sent.size(), 2u );
        EXPECT_NE( sent[ 0 ], sent[ 1 ] );
        EXPECT_FALSE( second.kept );
        EXPECT_NE( second.text.find( "did not check the new version in time" ), std::string::npos );
        EXPECT_FALSE( file( "app.html" ).has_value() );
    }

    // Todd's first run, 2026-12-12: the model wrote an app over a stylesheet from the web, and no kit.
    TEST_F( AppChangesTest, AnAppThatLoadsFromTheWebOrNeverStartsTheKitIsRefusedBeforeTheWindowIsAsked )
    {
        kitIsKnown();

        const auto refusal = [ & ]( const std::string& html )
            {
                try
                {
                    (void)change( { { "html", html } } );
                }
                catch ( const std::invalid_argument& refused )
                {
                    return std::string( refused.what() );
                }

                return std::string( "kept" );
            };

        EXPECT_NE( refusal( kitApp( "<script src=\"https://cdn.tailwindcss.com\"></script>" ) ).find( "loads https://cdn.tailwindcss.com" ), std::string::npos );
        EXPECT_NE( refusal( kitApp( "<link rel='stylesheet' href='//fonts.example.com/a.css'>" ) ).find( "//fonts.example.com/a.css" ), std::string::npos );
        EXPECT_NE( refusal( "<p>a table drawn by hand</p>" ).find( "does not call kit.start" ), std::string::npos );
        // As Gemma 4 ended one on Claude's first-run drive (2026-12-12): its script never closed.
        EXPECT_NE( refusal( "<body><script>kit.start( { name: 'A', version: 1 }, () => {} );\n</code>" ).find( "never closed with </script>" ),
            std::string::npos );
        EXPECT_TRUE( checks_.empty() ) << "the window is asked nothing";

        EXPECT_EQ( refusal( kitApp( "<a href=\"https://example.com\">a link</a><img src=\"data:image/png;base64,AA\">" ) ), "kept" )
            << "a link the person may follow, and an image of its own, load nothing";
    }

    TEST_F( AppChangesTest, OnlyItsOwnRequestsAreTakenAndAKitDescribedWronglyIsNot )
    {
        EXPECT_FALSE( changes_.handle( { { "type", "app.call" } } ) );
        EXPECT_TRUE( changes_.handle( { { "type", "app.kit" }, { "version", 0 }, { "description", "x" } } ) );
        EXPECT_TRUE( changes_.read( root_ )[ "kit_version" ].is_null() );
    }
}
