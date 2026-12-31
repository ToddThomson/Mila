/**
 * @file ProjectStore.cpp
 * @brief The workspace keeps each project in a folder of its own, named only by an id it gave, in the folder each
 *        platform keeps an application's data in (AssistantInterface.md 8); its record is a snapshot its journal
 *        rebuilds (AssistantWorkspaceNodes.md 4).
 */

#include <gtest/gtest.h>
#include <atomic>
#include <filesystem>
#include <format>
#include <fstream>
#include <stdexcept>
#include <string>
#include <system_error>

import nlohmann.json;
import Assistant.Journal;
import Assistant.ProjectStore;
import Assistant.StoreFile;
import Assistant.WorkspaceFolder;

namespace Mila::Tests::Apps::Assistant
{
    using namespace Mila::Assistant;

    namespace
    {
        class ProjectStoreTest : public ::testing::Test
        {
        protected:

            void SetUp() override
            {
                static std::atomic<int> counter{ 0 };

                folder_ = std::filesystem::temp_directory_path() / std::format( "mila_project_store_test_{}", counter++ );
                std::filesystem::remove_all( folder_ );
            }

            void TearDown() override
            {
                std::error_code ignored;
                std::filesystem::remove_all( folder_, ignored );
            }

            static nlohmann::json project( const std::string& id, const std::string& name, const std::string& updated )
            {
                return { { "v", 1 }, { "id", id }, { "name", name }, { "purpose", "" }, { "instructions", "" },
                    { "folders", nlohmann::json::array() }, { "created", updated }, { "updated", updated } };
            }

            std::filesystem::path folder_;
        };
    }

    TEST_F( ProjectStoreTest, AProjectsUnderstandingIsKeptBesideItAndGoesWithIt )
    {
        const ProjectStore store( folder_ );
        const std::string id = store.newIdentifier();

        EXPECT_TRUE( store.understanding( id )[ "current" ].is_null() ) << "a project not stored has an understanding";
        EXPECT_THROW( store.saveUnderstanding( id, { { "v", 1 } } ), std::runtime_error ) << "a note brought a project back";

        store.save( project( id, "Garden", "2026-11-21T10:00:00.000Z" ) );

        EXPECT_TRUE( store.understanding( id )[ "current" ].is_null() );
        EXPECT_TRUE( store.understanding( id )[ "marked" ].is_null() );

        const nlohmann::json kept = { { "v", 2 }, { "current", { { "id", "note-1" }, { "summary", "Tomatoes." } } }, { "marked", nullptr } };
        store.saveUnderstanding( id, kept );

        EXPECT_EQ( store.understanding( id ), kept );
        EXPECT_TRUE( std::filesystem::exists( folder_ / id / "understanding.json" ) );

        ASSERT_TRUE( store.remove( id ) );
        EXPECT_TRUE( store.understanding( id )[ "current" ].is_null() );
    }

    TEST_F( ProjectStoreTest, SuggestedInstructionsAreKeptApartFromTheRecordAndGoOnceAnswered )
    {
        const ProjectStore store( folder_ );
        const std::string id = store.newIdentifier();

        EXPECT_TRUE( store.suggestion( id ).is_null() );
        EXPECT_THROW( store.saveSuggestion( id, { { "id", "suggestion-1" } } ), std::runtime_error );

        store.save( project( id, "Garden", "2026-11-21T10:00:00.000Z" ) );
        const nlohmann::json record = *store.load( id );
        EXPECT_TRUE( store.suggestion( id ).is_null() );

        const nlohmann::json suggested = { { "id", "suggestion-1" }, { "instructions", "Use centimetres." } };
        store.saveSuggestion( id, suggested );
        EXPECT_EQ( store.suggestion( id ), suggested );
        EXPECT_EQ( *store.load( id ), record ) << "a suggestion changed the project's record";

        store.saveSuggestion( id, nullptr );
        EXPECT_TRUE( store.suggestion( id ).is_null() );
        EXPECT_NO_THROW( store.saveSuggestion( id, nullptr ) );
    }

    TEST_F( ProjectStoreTest, WhatIsSavedIsListedMostRecentlyChangedFirst )
    {
        const ProjectStore store( folder_ );
        const std::string first = store.newIdentifier();
        const std::string second = first + "b";

        store.save( project( first, "Kyoto in November", "2026-11-19T10:00:00.000Z" ) );
        store.save( project( second, "Calculator app", "2026-11-19T11:00:00.000Z" ) );

        const auto projects = store.list();

        ASSERT_EQ( projects.size(), 2u );
        EXPECT_EQ( projects[ 0 ][ "name" ], "Calculator app" );
        EXPECT_EQ( projects[ 1 ][ "name" ], "Kyoto in November" );
        EXPECT_EQ( store.load( first ).value()[ "name" ], "Kyoto in November" );
        EXPECT_TRUE( std::filesystem::exists( folder_ / first / "project.json" ) );
        EXPECT_FALSE( std::filesystem::exists( folder_ / first / "project.json.partial" ) );
    }

    TEST_F( ProjectStoreTest, AnIdItDidNotGiveNamesNoProject )
    {
        const ProjectStore store( folder_ );

        EXPECT_THROW( store.save( project( "../outside", "x", "2026-11-19T10:00:00.000Z" ) ), std::runtime_error );
        EXPECT_THROW( store.save( project( "Project-1", "x", "2026-11-19T10:00:00.000Z" ) ), std::runtime_error );
        EXPECT_FALSE( store.load( "../outside" ).has_value() );
        EXPECT_FALSE( store.remove( ".." ) );
        EXPECT_THROW( store.history( "a/b" ), std::invalid_argument );
        EXPECT_FALSE( std::filesystem::exists( folder_.parent_path() / "outside" ) );
    }

    TEST_F( ProjectStoreTest, AFolderWhoseRecordNamesAnotherIdIsNotThatProject )
    {
        const ProjectStore store( folder_ );
        const std::string id = store.newIdentifier();

        writeStoreFile( folder_ / id / "project.json", project( "project-other", "Moved in", "2026-11-19T10:00:00.000Z" ).dump() );
        std::filesystem::create_directories( folder_ / "not-a-project" );

        EXPECT_FALSE( store.load( id ).has_value() );
        EXPECT_TRUE( store.list().empty() );
    }

    // AssistantProjects.md 2.4: a project stored with folders takes its first as its root, at its access.
    TEST_F( ProjectStoreTest, AProjectStoredWithFoldersLoadsWithItsFirstAsItsRootBesideOneWithNone )
    {
        const ProjectStore store( folder_ );
        const std::string id = store.newIdentifier();
        const std::string empty = id + "b";

        nlohmann::json stored = project( id, "Calculator app", "2026-11-19T10:00:00.000Z" );
        stored[ "folders" ] = nlohmann::json::array( { { { "path", "C:\\calc" }, { "access", "read_write" } },
            { { "path", "C:\\notes" }, { "access", "read" } } } );
        writeStoreFile( folder_ / id / "project.json", stored.dump() );
        writeStoreFile( folder_ / empty / "project.json", project( empty, "Garden", "2026-11-19T10:00:00.000Z" ).dump() );

        const nlohmann::json loaded = store.load( id ).value();

        EXPECT_EQ( loaded[ "root" ], ( nlohmann::json{ { "path", "C:\\calc" }, { "access", "read_write" } } ) );
        EXPECT_FALSE( loaded.contains( "folders" ) );
        EXPECT_TRUE( store.load( empty ).value()[ "root" ].is_null() );
        EXPECT_FALSE( store.load( empty ).value().contains( "folders" ) );

        nlohmann::json rooted = project( empty, "Garden", "2026-11-19T10:00:00.000Z" );
        rooted.erase( "folders" );
        rooted[ "root" ] = { { "path", "C:\\garden" }, { "access", "read" }, { "made", true } };
        store.save( rooted );

        EXPECT_EQ( store.load( empty ).value()[ "root" ], rooted[ "root" ] ) << "a root is kept as it was saved";
    }

    TEST_F( ProjectStoreTest, RemovingAProjectRemovesItsFolderAndHistory )
    {
        const ProjectStore store( folder_ );
        const std::string id = store.newIdentifier();

        store.save( project( id, "Kyoto in November", "2026-11-19T10:00:00.000Z" ) );
        nlohmann::json made = { { "kind", "project.made" }, { "time", "2026-11-19T10:00:00.000Z" } };
        completeAsAppFact( made );
        store.history( id ).append( made );

        ASSERT_EQ( store.history( id ).read().size(), 1u );
        EXPECT_TRUE( store.remove( id ) );
        EXPECT_FALSE( std::filesystem::exists( folder_ / id ) );
        EXPECT_FALSE( store.load( id ).has_value() );
        EXPECT_FALSE( store.remove( id ) );
    }

    TEST( ProjectFromJournalTest, TheLastRecordAndTheChangesAfterItRebuildTheRecord )
    {
        const nlohmann::json first = { { "id", "project-a" }, { "name", "Health" }, { "purpose", "" } };
        const nlohmann::json second = { { "id", "project-a" }, { "name", "Health and fitness" }, { "purpose", "Feel well" },
            { "within", nullptr }, { "suggested", true } };

        const std::vector<nlohmann::json> entries = {
            { { "kind", "project.renamed" }, { "changes", { { "name", "Before any record" } } } },
            { { "kind", "project.made" }, { "record", first } },
            { { "kind", "project.renamed" }, { "changes", { { "name", "Ignored, a later record replaces it" } } } },
            { { "kind", "project.recorded" }, { "record", second } },
            { { "kind", "chat.moved" }, { "conversation", "conversation-c" } },
            { { "kind", "project.purpose" }, { "changes", { { "purpose", "Run a marathon" }, { "updated", "2026-12-09T10:00:00.000Z" } } } },
            { { "kind", "project.placed" }, { "changes", { { "within", "project-life" } } }, { "removed", { "suggested" } } } };

        const nlohmann::json expected = { { "id", "project-a" }, { "name", "Health and fitness" }, { "purpose", "Run a marathon" },
            { "within", "project-life" }, { "updated", "2026-12-09T10:00:00.000Z" } };

        EXPECT_EQ( projectFromJournal( entries ), expected );
        EXPECT_FALSE( projectFromJournal( std::vector<nlohmann::json>( 1, entries[ 0 ] ) ).has_value() ) << "a record was made from changes alone";
        EXPECT_FALSE( projectFromJournal( std::vector<nlohmann::json>() ).has_value() );
    }

    TEST( ProjectFromJournalTest, AChangeNamesWhatItSetAndWhatItTookAway )
    {
        const nlohmann::json before = { { "name", "Health" }, { "purpose", "" }, { "suggested", { { "call_id", "c" } } } };
        const nlohmann::json after = { { "name", "Health" }, { "purpose", "Feel well" }, { "within", nullptr } };

        const nlohmann::json held = recordChanges( before, after );

        EXPECT_EQ( held[ "changes" ], ( nlohmann::json{ { "purpose", "Feel well" }, { "within", nullptr } } ) );
        EXPECT_EQ( held[ "removed" ], nlohmann::json::array( { "suggested" } ) );
        EXPECT_EQ( recordChanges( after, after ), nlohmann::json::object() ) << "no change named something";

        // What a change names, applied to the record before it, is the record after it.
        const std::vector<nlohmann::json> entries = { { { "record", before } }, held };
        EXPECT_EQ( projectFromJournal( entries ), after );
    }

    TEST_F( ProjectStoreTest, AProjectWhoseRecordIsLostIsRebuiltFromItsJournal )
    {
        const ProjectStore store( folder_ );
        const std::string id = store.newIdentifier();

        nlohmann::json record = project( id, "Health", "2026-12-09T10:00:00.000Z" );
        record.erase( "folders" );
        record[ "root" ] = nullptr;
        store.save( record );

        nlohmann::json made = { { "time", "2026-12-09T10:00:00.000Z" }, { "kind", "project.made" }, { "project", id }, { "record", record } };
        completeAsAppFact( made );
        store.history( id ).append( made );

        nlohmann::json renamed = record;
        renamed[ "name" ] = "Health and fitness";
        renamed[ "updated" ] = "2026-12-09T11:00:00.000Z";
        store.save( renamed );

        nlohmann::json change = { { "time", "2026-12-09T11:00:00.000Z" }, { "kind", "project.renamed" }, { "project", id } };
        change.update( recordChanges( record, renamed ) );
        completeAsAppFact( change );
        store.history( id ).append( change );

        std::filesystem::remove( folder_ / id / "project.json" );

        EXPECT_EQ( store.load( id ), renamed );
        ASSERT_EQ( store.list().size(), 1u );
        EXPECT_EQ( store.list()[ 0 ][ "name" ], "Health and fitness" );
        EXPECT_FALSE( store.alignJournal( id ) ) << "a journal that rebuilds the record was started again";
    }

    TEST_F( ProjectStoreTest, AnOlderProjectsJournalIsStartedFromItsRecordOnce )
    {
        const ProjectStore store( folder_ );
        const std::string id = store.newIdentifier();

        nlohmann::json record = project( id, "Calculator app", "2026-11-19T10:00:00.000Z" );
        record.erase( "folders" );
        record[ "root" ] = { { "path", "C:\\calc" }, { "access", "read_write" } };
        store.save( record );

        // As a session before the journal wrote it: no envelope, no record.
        appendStoreLine( folder_ / id / "history.jsonl", { { "time", "2026-11-19T10:00:00.000Z" }, { "who", "you" },
            { "kind", "project.made" }, { "project", id }, { "name", "Calculator app" } } );

        ASSERT_TRUE( store.alignJournal( id ) );

        const auto entries = store.history( id ).read();

        ASSERT_EQ( entries.size(), 2u );
        EXPECT_FALSE( envelopeProblem( entries[ 0 ] ).has_value() ) << "the older line was not brought to the envelope";
        EXPECT_EQ( entries[ 1 ][ "kind" ], "project.recorded" );
        EXPECT_FALSE( envelopeProblem( entries[ 1 ] ).has_value() );
        EXPECT_EQ( projectFromJournal( entries ), store.load( id ) );

        EXPECT_FALSE( store.alignJournal( id ) ) << "the journal was started twice";
        EXPECT_EQ( store.history( id ).read().size(), 2u );
    }

    TEST_F( ProjectStoreTest, ARecordChangedWithoutItsEntryIsCaughtUpAtTheStart )
    {
        const ProjectStore store( folder_ );
        const std::string id = store.newIdentifier();

        nlohmann::json record = project( id, "Garden", "2026-11-19T10:00:00.000Z" );
        record.erase( "folders" );
        record[ "root" ] = nullptr;
        store.save( record );
        ASSERT_TRUE( store.alignJournal( id ) );

        // A crash between the record's write and its entry's.
        record[ "name" ] = "Back garden";
        store.save( record );

        ASSERT_TRUE( store.alignJournal( id ) );
        EXPECT_EQ( projectFromJournal( store.history( id ).read() ), record );
    }

    TEST( StoreFileTest, AnIdIsItsKindTheTimeAndHexInTheCharactersAnIdMayHave )
    {
        const std::string id = newStoreIdentifier( "project" );

        EXPECT_TRUE( id.starts_with( "project-" ) );
        EXPECT_EQ( id.size(), std::string( "project-20261119100000-abcdef" ).size() );
        EXPECT_TRUE( isStoreIdentifier( id ) );
        EXPECT_FALSE( isStoreIdentifier( "" ) );
        EXPECT_FALSE( isStoreIdentifier( "project/1" ) );
        EXPECT_FALSE( isStoreIdentifier( "project.1" ) );
        EXPECT_FALSE( isStoreIdentifier( std::string( 65, 'a' ) ) );
    }

    TEST( WorkspaceFolderTest, EachPlatformNamesItsFoldersAsItsOwnAre )
    {
        const std::filesystem::path workspace = std::filesystem::path( "workspace" );

#if defined( _WIN32 ) || defined( __APPLE__ )
        EXPECT_EQ( chatsFolder( workspace ), workspace / "Chats" );
        EXPECT_EQ( projectsFolder( workspace ), workspace / "Projects" );
#else
        EXPECT_EQ( chatsFolder( workspace ), workspace / "chats" );
        EXPECT_EQ( projectsFolder( workspace ), workspace / "projects" );
#endif

        EXPECT_EQ( activityFile( workspace ), workspace / "activity.jsonl" );

#if defined( __APPLE__ )
        const std::filesystem::path expected = std::filesystem::path( "Library" ) / "Application Support" / "Mila" / "Assistant";
        EXPECT_TRUE( defaultWorkspaceFolder().relative_path().string().ends_with( expected.string() ) );
#elif defined( _WIN32 )
        EXPECT_EQ( defaultWorkspaceFolder().filename(), "Assistant" );
        EXPECT_EQ( defaultWorkspaceFolder().parent_path().filename(), "Mila" );
#else
        EXPECT_EQ( defaultWorkspaceFolder().filename(), "assistant" );
        EXPECT_EQ( defaultWorkspaceFolder().parent_path().filename(), "mila" );
#endif
    }
}
