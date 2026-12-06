/**
 * @file Offers.cpp
 * @brief What make_project and move_to_project would do, and how their records are found and undone
 *        (AssistantInterface.md 5.4 and 6).
 */

#include <gtest/gtest.h>
#include <string>
#include <vector>

import nlohmann.json;
import Assistant.Offers;

namespace Mila::Tests::Apps::Assistant
{
    using namespace Mila::Assistant;

    namespace
    {
        std::vector<nlohmann::json> projects()
        {
            return {
                { { "id", "project-1" }, { "name", "Calculator app" }, { "created", "2026-11-01T10:00:00.000Z" }, { "updated", "2026-11-10T10:00:00.000Z" } },
                { { "id", "project-2" }, { "name", "Calculator tests" }, { "created", "2026-11-02T10:00:00.000Z" }, { "updated", "2026-11-01T10:00:00.000Z" } },
                { { "id", "project-3" }, { "name", "Holiday in Lisbon" }, { "created", "2026-11-03T10:00:00.000Z" }, { "updated", "2026-11-12T10:00:00.000Z" } } };
        }

        nlohmann::json chat( std::string id, std::string title, nlohmann::json project = nullptr,
            nlohmann::json offers = nlohmann::json::array() )
        {
            return { { "id", std::move( id ) }, { "title", std::move( title ) }, { "updated", "2026-11-15T10:00:00.000Z" },
                { "project", std::move( project ) }, { "offers", std::move( offers ) } };
        }

        nlohmann::json chats()
        {
            return nlohmann::json::array( {
                chat( "chat-asking", "Which tomatoes grow in shade" ),
                chat( "chat-beds", "Raised beds for the garden" ),
                chat( "chat-soil", "Soil for the vegetable patch" ),
                chat( "chat-keys", "Keys of the calculator", "project-1" ),
                chat( "chat-taxes", "2026 taxes" ),
                chat( "chat-pots-1", "Pots for herbs" ),
                chat( "chat-pots-2", "Pots for the balcony" ) } );
        }

        std::string proposal( const std::string& name, const std::string& named_chats, const std::string& purpose = "Growing vegetables" )
        {
            return nlohmann::json{ { "name", name }, { "purpose", purpose }, { "chats", named_chats } }.dump();
        }

        std::vector<std::string> gatheredIds( const nlohmann::json& offered )
        {
            std::vector<std::string> ids;

            for ( const nlohmann::json& gathered : offered[ "offer" ][ "chats" ] )
            {
                ids.push_back( gathered[ "id" ].get<std::string>() );
            }

            return ids;
        }

        nlohmann::json assistant( nlohmann::json calls )
        {
            return { { "role", "assistant" }, { "content", "" }, { "tool_calls", std::move( calls ) } };
        }

        nlohmann::json withOffer( std::string call_id, nlohmann::json offer )
        {
            return { { "call_id", std::move( call_id ) }, { "name", "make_project" }, { "offer", std::move( offer ) } };
        }
    }

    // The card shows the project, not the call's arguments (AssistantProjects.md 7.4); a call that does not say whether
    // its work makes files is taken to, as makeSuggestedProject takes it.
    TEST( OffersTest, AProposalIsTheProjectsNamePurposeFolderAndWhetherItsSessionsWorkOnFiles )
    {
        const nlohmann::json frogs = projectProposal( R"({"name":"  Frogs ","purpose":"Learning about frogs.","folder":false})", "D:/Mila/Frogs" );

        EXPECT_EQ( frogs[ "name" ], "Frogs" );
        EXPECT_EQ( frogs[ "purpose" ], "Learning about frogs." );
        EXPECT_EQ( frogs[ "folder" ], "D:/Mila/Frogs" );
        EXPECT_EQ( frogs[ "files" ], false );
        EXPECT_EQ( projectProposal( R"({"name":"Hello World"})", "" )[ "files" ], true );
        EXPECT_EQ( projectProposal( "not json", "" )[ "name" ], "" );
    }

    // Todd's walk, 2026-12-06: the card came with "no conversation about why Mila is proposing a project".
    TEST( OffersTest, AProjectIsPutToThePersonOnlyOnceMilaHasWrittenToThem )
    {
        EXPECT_FALSE( projectUnexplained( "This goes on beyond today, so it fits a project; this chat will move into it." ).has_value() );

        for ( const std::string_view silent : { std::string_view( "" ), std::string_view( " \n\t " ) } )
        {
            const std::optional<std::string> refused = projectUnexplained( silent );

            ASSERT_TRUE( refused.has_value() );
            EXPECT_NE( refused->find( "Nothing was made, and the user was not asked" ), std::string::npos );
            EXPECT_NE( refused->find( "in this same reply, call make_project again" ), std::string::npos );
            EXPECT_NE( refused->find( "do not end your reply without it" ), std::string::npos );
        }
    }

    TEST( OffersTest, AProjectGathersTheAskingChatFirstThenEachChatNamedByItsTitle )
    {
        const nlohmann::json checked = projectToMake( proposal( "Garden", "Raised beds for the garden\n- soil\n3. Raised beds" ),
            chats(), projects(), "chat-asking", true );

        ASSERT_TRUE( checked[ "offer" ].is_object() );
        EXPECT_EQ( gatheredIds( checked ), ( std::vector<std::string>{ "chat-asking", "chat-beds", "chat-soil" } ) );
        EXPECT_EQ( checked[ "offer" ][ "kind" ], "project" );
        EXPECT_EQ( checked[ "offer" ][ "name" ], "Garden" );
        EXPECT_EQ( checked[ "offer" ][ "purpose" ], "Growing vegetables" );

        // Nothing waits on an answer: the person agreed in words before the call (AssistantInterface.md 5.4).
        EXPECT_FALSE( checked[ "offer" ].contains( "state" ) );
        EXPECT_FALSE( checked[ "offer" ].contains( "in_window" ) );
        EXPECT_EQ( checked[ "gathers" ], "this chat and 2 others: Raised beds for the garden; Soil for the vegetable patch" );
        EXPECT_EQ( checked[ "not_gathered" ], "" );
    }

    TEST( OffersTest, TheChatsToGatherMayBeAListOfTitles )
    {
        // As the schema asks, and as Gemma 4 26B-A4B wrote them (Todd's walk, 2026-11-27); an empty list is this chat alone.
        const std::string listed = nlohmann::json{ { "name", "Garden" }, { "purpose", "Growing vegetables" },
            { "chats", nlohmann::json::array( { "Raised beds for the garden", "soil" } ) } }.dump();

        EXPECT_EQ( gatheredIds( projectToMake( listed, chats(), projects(), "chat-asking", true ) ),
            ( std::vector<std::string>{ "chat-asking", "chat-beds", "chat-soil" } ) );

        const std::string alone = nlohmann::json{ { "name", "Garden" }, { "chats", nlohmann::json::array() } }.dump();
        const nlohmann::json checked = projectToMake( alone, chats(), projects(), "chat-asking", true );

        EXPECT_EQ( gatheredIds( checked ), ( std::vector<std::string>{ "chat-asking" } ) );
        EXPECT_EQ( checked[ "gathers" ], "this chat" );
    }

    TEST( OffersTest, ATitleThatBeginsWithANumberIsNotAListsNumber )
    {
        const nlohmann::json checked = projectToMake( proposal( "Paperwork", "2026 taxes" ), chats(), projects(), "chat-asking", true );

        EXPECT_EQ( gatheredIds( checked ), ( std::vector<std::string>{ "chat-asking", "chat-taxes" } ) );
    }

    TEST( OffersTest, AChatInAProjectSeveralThatFitAndNoneAreToldBackAndNotGathered )
    {
        const nlohmann::json checked = projectToMake( proposal( "Garden", "Keys of the calculator\npots\nweather" ),
            chats(), projects(), "chat-asking", true );

        EXPECT_EQ( gatheredIds( checked ), ( std::vector<std::string>{ "chat-asking" } ) );

        const std::string left = checked[ "not_gathered" ].get<std::string>();

        EXPECT_NE( left.find( "\"Keys of the calculator\" is in a project, so it stays there" ), std::string::npos ) << left;
        EXPECT_NE( left.find( "\"pots\" fits several chats: Pots for herbs; Pots for the balcony" ), std::string::npos ) << left;
        EXPECT_NE( left.find( "\"weather\" names no chat" ), std::string::npos ) << left;
    }

    TEST( OffersTest, InAChatThatHasReadFromOutsideTheModelIsToldNoTitle )
    {
        const nlohmann::json checked = projectToMake( proposal( "Garden", "raised beds\npots" ), chats(), projects(), "chat-asking", false );

        ASSERT_TRUE( checked[ "offer" ].is_object() );
        EXPECT_EQ( checked[ "gathers" ], "this chat and 1 other" );

        const std::string left = checked[ "not_gathered" ].get<std::string>();

        EXPECT_EQ( left.find( "Pots for" ), std::string::npos ) << left;
        EXPECT_NE( left.find( "\"pots\" fits 2 chats" ), std::string::npos ) << left;
    }

    TEST( OffersTest, NothingIsMadeWithNoNameOrANameAProjectHas )
    {
        EXPECT_TRUE( projectToMake( proposal( "  ", "" ), chats(), projects(), "chat-asking", true )[ "offer" ].is_null() );

        const nlohmann::json taken = projectToMake( proposal( "calculator APP", "" ), chats(), projects(), "chat-asking", true );

        EXPECT_TRUE( taken[ "offer" ].is_null() );
        EXPECT_NE( taken[ "result" ].get<std::string>().find( "already a project called Calculator app, so nothing was made" ),
            std::string::npos );
    }

    TEST( OffersTest, NothingIsMadeFromAChatInAProject )
    {
        EXPECT_TRUE( projectToMake( proposal( "Garden", "" ), chats(), projects(), "chat-keys", true )[ "offer" ].is_null() );
    }

    TEST( OffersTest, AChatOnceInADeclinedOfferIsGatheredWhenThePersonAgreesNow )
    {
        // The app no longer reads a no; the person's yes in words is what make_project follows (5.4).
        nlohmann::json held = chats();
        held[ 0 ][ "offers" ] = nlohmann::json::array( { { { "kind", "project" }, { "state", "declined" }, { "name", "Garden" },
            { "chats", nlohmann::json::array( { { { "id", "chat-asking" } }, { { "id", "chat-beds" } } } ) } } } );

        EXPECT_EQ( gatheredIds( projectToMake( proposal( "Vegetables", "raised beds" ), held, projects(), "chat-asking", true ) ),
            ( std::vector<std::string>{ "chat-asking", "chat-beds" } ) );
    }

    TEST( OffersTest, AMoveNamesOneProjectAsOpenPlaceMatchesOne )
    {
        const nlohmann::json one = projectForMove( R"({"project":"the lisbon project"})", projects(), true );

        ASSERT_TRUE( one.contains( "project" ) );
        EXPECT_EQ( one[ "project" ][ "id" ], "project-3" );
        EXPECT_EQ( one[ "project" ][ "name" ], "Holiday in Lisbon" );

        const nlohmann::json several = projectForMove( R"({"project":"calculator"})", projects(), true );

        EXPECT_FALSE( several.contains( "project" ) );
        EXPECT_NE( several[ "result" ].get<std::string>().find( "Calculator app; Calculator tests" ), std::string::npos );
        EXPECT_EQ( projectForMove( R"({"project":"calculator"})", projects(), false )[ "result" ], "2 projects fit, and nothing was moved." );
    }

    TEST( OffersTest, AMoveToNoProjectListsThemOnlyWhereNamesMayReachTheModel )
    {
        const nlohmann::json allowed = projectForMove( R"({"project":"garden"})", projects(), true );

        EXPECT_NE( allowed[ "result" ].get<std::string>().find( "The projects are: Calculator app; Calculator tests; Holiday in Lisbon." ), std::string::npos );
        EXPECT_EQ( projectForMove( R"({"project":"garden"})", projects(), false )[ "result" ], "No project is called that, and nothing was moved." );
    }

    TEST( OffersTest, EveryOfferIsFoundWithWhereItIsKeptAndCanBeChangedInPlace )
    {
        nlohmann::json messages = nlohmann::json::array( {
            { { "role", "user" }, { "content", "garden" } },
            assistant( nlohmann::json::array( { { { "call_id", "call-1" }, { "name", "find_records" } },
                withOffer( "call-2", { { "kind", "project" }, { "state", "open" }, { "name", "Garden" } } ) } ) ) } );

        const nlohmann::json offers = offersIn( messages );

        ASSERT_EQ( offers.size(), 1u );
        EXPECT_EQ( offers[ 0 ][ "message" ], 1 );
        EXPECT_EQ( offers[ 0 ][ "call_id" ], "call-2" );
        EXPECT_EQ( offers[ 0 ][ "name" ], "Garden" );

        nlohmann::json* offer = offerOnCall( messages, "call-2" );

        ASSERT_NE( offer, nullptr );
        ( *offer )[ "state" ] = "declined";

        EXPECT_EQ( messages[ 1 ][ "tool_calls" ][ 1 ][ "offer" ][ "state" ], "declined" );
        EXPECT_EQ( offerOnCall( messages, "call-1" ), nullptr );
    }

    TEST( OffersTest, AProjectMadeFromASuggestionIsUndoneOnlyUntilItChangesOrAnotherIsMade )
    {
        const nlohmann::json made = { { "id", "project-4" }, { "name", "Garden" }, { "created", "2026-11-20T10:00:00.000Z" },
            { "suggested", { { "conversation_id", "chat-asking" }, { "call_id", "call-2" } } } };

        std::vector<nlohmann::json> all = projects();
        all.push_back( made );

        std::vector<nlohmann::json> history = { { { "kind", "project.made" }, { "suggested", true } },
            { { "kind", "chat.moved" }, { "suggested", "project" } }, { { "kind", "suggestion.made" } } };

        EXPECT_TRUE( projectUndoable( made, history, all ) );

        std::vector<nlohmann::json> renamed = history;
        renamed.push_back( { { "kind", "project.renamed" } } );

        EXPECT_FALSE( projectUndoable( made, renamed, all ) );

        std::vector<nlohmann::json> moved_by_person = history;
        moved_by_person.push_back( { { "kind", "chat.moved" } } );

        EXPECT_FALSE( projectUndoable( made, moved_by_person, all ) );

        // The folder the gathered chat held became the project's as it was made: still the making (Todd, 2026-11-27).
        std::vector<nlohmann::json> with_folder = history;
        with_folder.push_back( { { "kind", "project.folder_added" }, { "suggested", "project" } } );

        EXPECT_TRUE( projectUndoable( made, with_folder, all ) );

        // One the person gave later is a change.
        std::vector<nlohmann::json> folder_given = history;
        folder_given.push_back( { { "kind", "project.folder_added" } } );

        EXPECT_FALSE( projectUndoable( made, folder_given, all ) );

        std::vector<nlohmann::json> later = all;
        later.push_back( { { "id", "project-5" }, { "created", "2026-11-21T10:00:00.000Z" } } );

        EXPECT_FALSE( projectUndoable( made, history, later ) );

        nlohmann::json by_person = made;
        by_person.erase( "suggested" );

        EXPECT_FALSE( projectUndoable( by_person, history, all ) );
    }
}
