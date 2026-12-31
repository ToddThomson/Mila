/**
 * @file ConversationStore.cpp
 * @brief A conversation names its project by one field, and one stored before projects is in none
 *        (AssistantInterface.md 8).
 */

#include <gtest/gtest.h>
#include <atomic>
#include <filesystem>
#include <format>
#include <fstream>
#include <string>
#include <system_error>
#include <thread>

import nlohmann.json;
import Assistant.ConversationStore;

namespace Mila::Tests::Apps::Assistant
{
    using namespace Mila::Assistant;

    namespace
    {
        class ConversationStoreTest : public ::testing::Test
        {
        protected:

            void SetUp() override
            {
                static std::atomic<int> counter{ 0 };

                folder_ = std::filesystem::temp_directory_path() / std::format( "mila_conversation_store_test_{}", counter++ );
                std::filesystem::remove_all( folder_ );
            }

            void TearDown() override
            {
                std::error_code ignored;
                std::filesystem::remove_all( folder_, ignored );
            }

            static nlohmann::json conversation( const std::string& id, const std::string& updated )
            {
                return { { "v", 1 }, { "id", id }, { "title", "A chat" }, { "model", "m" }, { "folder", nullptr },
                    { "created", updated }, { "updated", updated }, { "messages", nlohmann::json::array() } };
            }

            std::filesystem::path folder_;
        };
    }

    TEST_F( ConversationStoreTest, AConversationStoredBeforeProjectsIsInNone )
    {
        const ConversationStore store( folder_ );
        const std::string id = store.newIdentifier();

        store.save( conversation( id, "2026-11-19T10:00:00.000Z" ) );

        const nlohmann::json items = store.list();

        ASSERT_EQ( items.size(), 1u );
        EXPECT_TRUE( items[ 0 ][ "project" ].is_null() );
        EXPECT_EQ( items[ 0 ][ "folder_from_project" ], false );
    }

    TEST_F( ConversationStoreTest, ItsProjectIsListedAndKeptAsItWasSaved )
    {
        const ConversationStore store( folder_ );
        const std::string id = store.newIdentifier();

        nlohmann::json stored = conversation( id, "2026-11-19T10:00:00.000Z" );
        stored[ "project" ] = "project-20261119100000-abcdef";
        stored[ "folder_from_project" ] = true;
        store.save( stored );

        EXPECT_EQ( store.list()[ 0 ][ "project" ], "project-20261119100000-abcdef" );
        EXPECT_EQ( store.list()[ 0 ][ "folder_from_project" ], true );
        EXPECT_EQ( store.load( id ).value(), stored );
        EXPECT_TRUE( id.starts_with( "conversation-" ) );
    }

    // A rename, Mila's or the person's, names the chat, so Mila is not offered to name it again (AssistantInterface.md 4.7).
    TEST_F( ConversationStoreTest, ARenameNamesTheChat )
    {
        const ConversationStore store( folder_ );
        const std::string id = store.newIdentifier();

        nlohmann::json stored = conversation( id, "2026-11-28T10:00:00.000Z" );
        stored[ "named" ] = false;
        store.save( stored );

        EXPECT_TRUE( store.rename( id, "Hello World in C++", "mila", true ) );

        const nlohmann::json renamed = store.load( id ).value();

        EXPECT_EQ( renamed[ "title" ], "Hello World in C++" );
        EXPECT_EQ( renamed[ "named" ], true );
        EXPECT_EQ( renamed[ "title_marked" ], true );
        EXPECT_EQ( renamed[ "named_by" ], "mila" ) << "who named it is kept, so the window can say so";
        EXPECT_EQ( store.list().front()[ "named_by" ], "mila" );
        EXPECT_EQ( store.list().front()[ "named" ], true ) << "the list says so, so the window shows no hint beside the name";

        EXPECT_TRUE( store.rename( id, "Hello", "person", false ) );
        EXPECT_EQ( store.load( id ).value()[ "named_by" ], "person" );
        EXPECT_FALSE( store.rename( store.newIdentifier(), "Nothing", "person", false ) );
    }

    // The session reads a conversation on its request reader while the reply's thread saves it (2026-12-01: a file
    // Mila made showed "Reading..." until the reply ended). A save replaces the file, which on Windows fails while it is
    // open to read, so the two take turns.
    TEST_F( ConversationStoreTest, AConversationReadWhileItIsSavedIsWholeAndTheSaveHolds )
    {
        const ConversationStore store( folder_ );
        const std::string id = store.newIdentifier();
        constexpr int kTimes = 300;

        store.save( conversation( id, "2026-12-01T10:00:00.000Z" ) );

        std::atomic<int> failed_saves{ 0 };
        std::atomic<int> missing_reads{ 0 };
        std::string first_failure;

        std::jthread saving( [&]
            {
                for ( int index = 0; index < kTimes; ++index )
                {
                    try
                    {
                        store.save( conversation( id, std::format( "2026-12-01T10:00:{:02}.000Z", index % 60 ) ) );
                    }
                    catch ( const std::exception& failure )
                    {
                        if ( failed_saves++ == 0 )
                        {
                            first_failure = failure.what();
                        }
                    }
                }
            } );

        for ( int index = 0; index < kTimes; ++index )
        {
            if ( !store.load( id ).has_value() )
            {
                ++missing_reads;
            }
        }

        saving.join();

        EXPECT_EQ( failed_saves.load(), 0 ) << "a save failed while the file was being read: " << first_failure;
        EXPECT_EQ( missing_reads.load(), 0 ) << "a read found no whole conversation while it was being saved";
    }

    TEST_F( ConversationStoreTest, AnIdItDidNotGiveNamesNoConversation )
    {
        const ConversationStore store( folder_ );

        EXPECT_THROW( store.save( conversation( "../outside", "2026-11-19T10:00:00.000Z" ) ), std::runtime_error );
        EXPECT_FALSE( store.load( "../outside" ).has_value() );
        EXPECT_FALSE( store.remove( "../outside" ) );
        EXPECT_FALSE( store.holds( "../outside" ) );
    }

    // The chat on hold is named only while it is stored (AssistantWorkspaceNodes.md 5.3).
    TEST_F( ConversationStoreTest, ItHoldsAConversationUntilItIsRemoved )
    {
        const ConversationStore store( folder_ );
        const std::string id = store.newIdentifier();

        EXPECT_FALSE( store.holds( id ) );

        store.save( conversation( id, "2026-12-13T10:00:00.000Z" ) );
        EXPECT_TRUE( store.holds( id ) );

        store.remove( id );
        EXPECT_FALSE( store.holds( id ) );
    }
}
