/**
 * @file PromptFile.cpp
 * @brief Mila Assistant's prompt loads as shipped, its passages follow the tools offered, each tool's schema reaches
 *        the model as its file writes it, a prompt that is wrong is refused by name, and a call is shown by its tool's
 *        summary (AssistantInterface.md 5.5).
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <atomic>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <set>
#include <source_location>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

import Assistant.PromptTool;
import Assistant.PromptFile;
import Mila;

namespace Mila::Tests::Apps::Assistant
{
    using namespace Mila::Assistant;

    namespace
    {
        /// The prompts the app ships, found from this file's own place in the tree.
        std::filesystem::path shippedPrompts()
        {
            const std::filesystem::path here = std::filesystem::path( std::source_location::current().file_name() ).parent_path();

            return here.parent_path().parent_path() / "Prompts";
        }

        class PromptFileTest : public ::testing::Test
        {
        protected:

            void SetUp() override
            {
                static std::atomic<int> counter{ 0 };

                folder_ = std::filesystem::temp_directory_path() / std::format( "mila_prompt_test_{}", counter++ );
                std::filesystem::remove_all( folder_ );
                std::filesystem::create_directories( folder_ );
            }

            void TearDown() override
            {
                std::error_code ignored;
                std::filesystem::remove_all( folder_, ignored );
            }

            std::filesystem::path store( std::string_view text ) const
            {
                const std::filesystem::path path = folder_ / "prompt.json";
                std::ofstream( path, std::ios::binary ) << text;

                return path;
            }

            /// The message the load refused with, or empty when it loaded.
            std::string refusal( std::string_view text ) const
            {
                try
                {
                    (void)PromptFile::load( store( text ) );
                }
                catch ( const std::runtime_error& error )
                {
                    return error.what();
                }

                return {};
            }

            std::filesystem::path folder_;
        };
    }

    TEST( PromptFileShipped, TheChatsPromptLoadsWithEveryTool )
    {
        std::vector<Mila::Agents::Tool> provided = Mila::Agents::FileTools::tools();
        provided.push_back( Mila::Agents::WebPageReader::tool() );

        const PromptFile prompt = PromptFile::load( shippedPrompts() / "general.json" );

        // offer_answered went when Mila came to read the person's answer itself, name_chat came when Mila came to name the
        // chat (AssistantInterface.md 5.4 and 4.2), and remember_about_user when Mila came to learn about the person
        // (AssistantPersonRecord.md 3); change_project, rename_chat and delete_from_workspace when Mila came to change the
        // workspace as the person can (AssistantWorkspaceNodes.md 5.2); list_records, describe_record, read_record and
        // search_records when Mila came to read a project's records (AssistantProjectApps.md 5), read_app and write_app
        // when Mila came to write a project's app (4.6), and where_and_when when Mila came to know the date, time and
        // place (AssistantWorkspaceNodes.md 5.3). move_chat, move_to_project and chat_on_hold went when the person came to
        // have one conversation (AssistantMasterSession.md 4.1). run_program came when Mila came to run a program with a
        // window beside it (AssistantWindowPrograms.md 5), and program_result when it came to return as the program opens.
        EXPECT_EQ( prompt.tools.size(), 31u );

        for ( const PromptTool& tool : prompt.tools )
        {
            // A tool the file only names is one Mila::Agents provides; the session takes the rest from it.
            if ( tool.description.empty() )
            {
                EXPECT_NE( std::ranges::find( provided, tool.name, &Mila::Agents::Tool::name ), provided.end() ) << tool.name;

                continue;
            }

            EXPECT_TRUE( tool.parameters.starts_with( R"({"type":"object")" ) ) << tool.name;
            EXPECT_FALSE( tool.summary.empty() ) << tool.name;
        }
    }

    // A prompt naming a tool not offered draws calls of it, so no passage names a tool the chat was not given.
    TEST( PromptFileShipped, ThePromptNamesOnlyTheToolsOffered )
    {
        const PromptFile prompt = PromptFile::load( shippedPrompts() / "general.json" );
        const std::set<std::string, std::less<>> mac{ "make_plan", "update_step", "read_web_page" };
        const std::set<std::string, std::less<>> windows{ "make_plan", "update_step", "read_web_page", "web_search",
            "request_folder", "list_folder", "read_file", "find_files", "search_text", "write_file", "edit_file" };

        const std::string on_mac = prompt.systemPromptFor( mac );
        const std::string on_windows = prompt.systemPromptFor( windows );

        for ( const std::string_view absent : { "web_search", "request_folder", "list_folder", "edit_file", "run_command",
            "run_program", "program_result", "open_place", "find_records", "make_project" } )
        {
            EXPECT_EQ( on_mac.find( absent ), std::string::npos ) << absent;
        }

        EXPECT_NE( on_mac.find( "read_web_page" ), std::string::npos );
        EXPECT_NE( on_mac.find( "You cannot search the web" ), std::string::npos );

        // Only work in a project that has no folder yet calls request_folder, and it then works in the project's own
        // folder, unasked (AssistantProjects.md 7.4, 10.1; Todd's walk, 2026-12-07: "The Project already has a folder").
        // The passage holds wherever the person is, since the tools never change with the focus
        // (AssistantMasterSession.md 4.1).
        EXPECT_NE( on_windows.find( "the project the user is in comes to need files" ), std::string::npos );
        EXPECT_NE( on_windows.find( "you then work in the project's own folder" ), std::string::npos );
        EXPECT_EQ( on_windows.find( "picker" ), std::string::npos );
        EXPECT_NE( on_windows.find( "web_search" ), std::string::npos );

        // The person met Mila in Greetings, so no later chat opens with an introduction (Todd's walk, 2026-12-06).
        EXPECT_NE( on_mac.find( "do not introduce yourself" ), std::string::npos );
        EXPECT_EQ( on_windows.find( "You cannot search the web" ), std::string::npos );
        EXPECT_EQ( on_windows.find( "run_command" ), std::string::npos );

        // Commands come with a folder, so a chat before one is told whether they will, naming no tool it lacks
        // (2026-11-26: a plan made before the folder said the work could not be built).
        std::set<std::string, std::less<>> before_folder = mac;
        before_folder.insert( { "request_folder", "commands_on" } );
        const std::string commands_coming = prompt.systemPromptFor( before_folder );

        EXPECT_NE( commands_coming.find( "In a project's chats you can also run commands" ), std::string::npos );
        EXPECT_EQ( commands_coming.find( "run_command" ), std::string::npos );

        // What a plan holds, git and a commit among it, is the model's and the person's to decide, never set out by the
        // prompt (Todd, 2026-12-06); only that a folder's own build system and repository are kept.
        EXPECT_EQ( commands_coming.find( "cmake --build build" ), std::string::npos );
        EXPECT_EQ( commands_coming.find( "first commit" ), std::string::npos );
        EXPECT_EQ( commands_coming.find( "git init" ), std::string::npos );
        EXPECT_NE( commands_coming.find( "never start a second" ), std::string::npos );

        // Who a commit is by is Mila Assistant's to give, from Settings, never the model's to ask for: told in every
        // reply to end it by asking, the replays ended more replies with nothing said (Todd, 2026-12-05).
        EXPECT_EQ( commands_coming.find( "name and email" ), std::string::npos );
        EXPECT_EQ( commands_coming.find( "git config user" ), std::string::npos );
        EXPECT_EQ( commands_coming.find( "turning on Commands in Settings" ), std::string::npos );

        before_folder.erase( "commands_on" );
        before_folder.insert( "commands_off" );
        const std::string commands_off = prompt.systemPromptFor( before_folder );

        EXPECT_NE( commands_off.find( "turning on Commands in Settings" ), std::string::npos );
        EXPECT_EQ( commands_off.find( "run_command" ), std::string::npos );
        EXPECT_EQ( commands_off.find( "cmake --build build" ), std::string::npos );
        EXPECT_EQ( commands_off.find( "experimental" ), std::string::npos ) << "commands are no longer an experiment";

        // On, where this computer cannot run them: no setting to send the person to.
        before_folder.erase( "commands_off" );
        before_folder.insert( "commands_unavailable" );
        const std::string cannot_here = prompt.systemPromptFor( before_folder );

        EXPECT_NE( cannot_here.find( "on this computer" ), std::string::npos );
        EXPECT_EQ( cannot_here.find( "Settings" ), std::string::npos );

        // With a folder and commands on, the command's passage and not the promise of one.
        std::set<std::string, std::less<>> with_commands = windows;
        with_commands.insert( { "run_command", "run_powershell", "commands_on" } );
        const std::string commands_here = prompt.systemPromptFor( with_commands );

        EXPECT_NE( commands_here.find( "no && or ||" ), std::string::npos );
        EXPECT_EQ( commands_here.find( "runs zsh" ), std::string::npos );

        // A Mac's passage in place of Windows', never both.
        with_commands.erase( "run_powershell" );
        with_commands.insert( "run_zsh" );
        const std::string commands_on_mac = prompt.systemPromptFor( with_commands );

        EXPECT_NE( commands_on_mac.find( "runs zsh" ), std::string::npos );
        EXPECT_NE( commands_on_mac.find( "Read each command's exit code" ), std::string::npos );
        EXPECT_EQ( commands_on_mac.find( "PowerShell" ), std::string::npos );
        EXPECT_NE( commands_here.find( "A program that fails stops the command there" ), std::string::npos );

        // No plan is set out for new software (Todd, 2026-12-06); a folder's own build system and repository are kept.
        EXPECT_EQ( commands_here.find( "cmake --build build" ), std::string::npos );
        EXPECT_NE( commands_here.find( "never start a second" ), std::string::npos );

        // A step inside a script the model wrote neither stops the command nor always shows in its exit code.
        EXPECT_NE( commands_here.find( "not from a script file you write" ), std::string::npos );

        // A program's output is shown as output, not as a sentence (Todd's walk, 2026-11-27).
        EXPECT_NE( commands_here.find( "show what it printed in your reply" ), std::string::npos );

        // The walk's model looked in build\Debug twice before finding the program (2026-11-27).
        EXPECT_NE( commands_here.find( "not in build\\Debug" ), std::string::npos );
        EXPECT_NE( commands_here.find( "in a code block" ), std::string::npos );
        EXPECT_EQ( commands_here.find( "you will also be able to run commands" ), std::string::npos );

        // The workspace's own tools are named only where they are offered (AssistantInterface.md 5.2).
        std::set<std::string, std::less<>> workspace = mac;
        workspace.insert( { "open_place", "find_records" } );

        const std::string with_workspace = prompt.systemPromptFor( workspace );

        EXPECT_NE( with_workspace.find( "call open_place" ), std::string::npos );
        EXPECT_NE( with_workspace.find( "call find_records" ), std::string::npos );

        // Mila proposes structure only where its tools are offered (AssistantInterface.md 6).
        workspace.insert( "make_project" );

        const std::string proposing = prompt.systemPromptFor( workspace );

        EXPECT_NE( proposing.find( "call make_project" ), std::string::npos );
        EXPECT_EQ( with_workspace.find( "make_project" ), std::string::npos );

        // Work that needs a place of its own is a project's, asked about in conversation: Mila says why, asks, and ends its
        // reply; the person's yes in words is what make_project follows, and a no is fine (Todd, 2026-12-07: "User
        // interaction should be conversational when it can be", replacing the card of 2026-12-06). On a yes the chat
        // moves into the project and the work goes on in it. No offer is scripted word for word: the script was followed
        // after the project was made ("I've created the project ... Shall I make it?"). And work that goes on beyond one
        // sitting, files or not (Todd, 2026-12-06: "A project can be just a set of sessions").
        EXPECT_NE( proposing.find( "A project is for work that goes on beyond one sitting" ), std::string::npos );
        EXPECT_NE( proposing.find( "learning a subject" ), std::string::npos );
        EXPECT_NE( proposing.find( "whether its work makes files or runs commands" ), std::string::npos );
        EXPECT_NE( proposing.find( "ask whether you should make one, and end your reply there" ), std::string::npos );
        EXPECT_NE( proposing.find( "When they say yes, in any words, or when they ask for a project themselves, call make_project" ),
            std::string::npos );
        EXPECT_EQ( proposing.find( "the call's card" ), std::string::npos );
        EXPECT_EQ( proposing.find( "ask for their grant" ), std::string::npos );
        // The reason is the request's: the project is made because of what was asked (Todd, 2026-12-06: "It about the
        // creation of the project because of the chat"), and the conversation goes on working in it, no chat moving: the
        // person has one conversation (AssistantMasterSession.md 4.1).
        EXPECT_NE( proposing.find( "why it needs a project of its own" ), std::string::npos );
        EXPECT_NE( proposing.find( "you are working in it" ), std::string::npos );
        EXPECT_EQ( proposing.find( "this chat becomes its first chat" ), std::string::npos );
        EXPECT_EQ( proposing.find( "that this chat will move" ), std::string::npos );
        EXPECT_NE( proposing.find( "When they say no, that is fine" ), std::string::npos );
        EXPECT_EQ( proposing.find( "a new session will start" ), std::string::npos );
        EXPECT_EQ( proposing.find( "Shall I make it?" ), std::string::npos );
        EXPECT_EQ( proposing.find( "offer_answered" ), std::string::npos );

        // Named for the thing made, not what it is made with: "a simple Hello World software project using C++ 23
        // modules" was named C++ 23 Modules (Todd's walk 17, 2026-11-29: "Hello World should have been used").
        EXPECT_NE( proposing.find( "for the thing being made or done, in their own words" ), std::string::npos );
        EXPECT_NE( proposing.find( "never the language or tools it is made with" ), std::string::npos );
        EXPECT_NE( proposing.find( "a short name of two to four words" ), std::string::npos );

        // A chat is named by Mila while it has no name, and the passage goes with the tool (4.2).
        EXPECT_EQ( proposing.find( "name_chat" ), std::string::npos );

        std::set<std::string, std::less<>> unnamed = mac;
        unnamed.insert( "name_chat" );
        const std::string naming = prompt.systemPromptFor( unnamed );

        EXPECT_NE( naming.find( "This chat has no name yet" ), std::string::npos );
        EXPECT_NE( naming.find( "call name_chat once" ), std::string::npos );
        EXPECT_NE( naming.find( "never their whole message" ), std::string::npos );

        // A project's note is named only in a chat in a project, which alone is offered its tools (phase 7).
        EXPECT_EQ( proposing.find( "note_understanding" ), std::string::npos );
        EXPECT_EQ( proposing.find( "read_project_notes" ), std::string::npos );

        workspace.insert( { "note_understanding", "read_project_notes" } );

        const std::string in_project = prompt.systemPromptFor( workspace );

        // Before the reply, since a call is always followed by a round: called after it, the reply was written twice
        // (the HelloWorld walk, 2026-11-27).
        EXPECT_NE( in_project.find( "call note_understanding before you write your reply" ), std::string::npos );
        EXPECT_NE( in_project.find( "read_project_notes" ), std::string::npos );
        EXPECT_NE( in_project.find( "not the user's words" ), std::string::npos );
    }

    // Todd's walk, 2026-12-01: Gemma 4 26B-A4B planned a design discussion Todd had asked "just to discuss", then marked
    // its last three steps done in one reply with no word from him. Since 2026-12-06 a plan is a project's alone
    // ("multiple chat sessions in a project is needed (not a plan)"), which make_plan refuses in the Workspace; its
    // passages go with the tool, which a session without plans is not offered.
    TEST( PromptFileShipped, APlanIsAProjectsAndAStepWaitsForThePersonsAnswer )
    {
        const PromptFile prompt = PromptFile::load( shippedPrompts() / "general.json" );
        const std::set<std::string, std::less<>> chat{};
        const std::set<std::string, std::less<>> project{ "make_plan", "update_step" };

        const std::string in_chat = prompt.systemPromptFor( chat );
        const std::string in_project = prompt.systemPromptFor( project );

        EXPECT_NE( in_project.find( "neither does a discussion" ), std::string::npos );
        EXPECT_NE( in_project.find( "mark that step done only once they have answered, never for them" ), std::string::npos );
        // Whether there is a plan arises in conversation, never by rule (Todd's walk, 2026-12-07: "It should be organic and
        // arise through conversation with the user").
        EXPECT_NE( in_project.find( "whether there is a plan is for you and the user to decide as you talk" ), std::string::npos );
        EXPECT_EQ( in_project.find( "first propose a plan" ), std::string::npos );

        // What the person asked for is done, and said in words (Todd, 2026-12-12: "If the user asks for something then the
        // model should do it"; "the model does NOT communicate via tool calls").
        EXPECT_NE( in_project.find( "When the user asks you to do something, do it, and talk with them as you go" ), std::string::npos );
        EXPECT_NE( in_project.find( "never let a call speak for you" ), std::string::npos );
        EXPECT_EQ( in_project.find( "whether to start" ), std::string::npos ) << "a plan never waits for a start the person already gave";

        EXPECT_NE( in_project.find( "several steps in a project" ), std::string::npos );
        EXPECT_EQ( in_chat.find( "make_plan" ), std::string::npos ) << "a session without plans is told of none";
        EXPECT_EQ( in_chat.find( "neither does a discussion" ), std::string::npos );

        // It knows what it is: asked to design a feature "added to you, Mila Assistant", it did not.
        EXPECT_NE( in_chat.find( "You are Mila, the assistant in Mila Assistant" ), std::string::npos );
        EXPECT_NE( in_chat.find( "Mila::Agents" ), std::string::npos );
    }

    TEST_F( PromptFileTest, APassageIsKeptByTheToolItNamesAndLeftOutByTheOneItStandsInFor )
    {
        const PromptFile prompt = PromptFile::load( store( R"({ "system_prompt": [ "Always.",
            { "when": "read", "text": "Read." }, { "when": "read", "unless": "search", "text": "No search." } ] })" ) );

        EXPECT_EQ( prompt.systemPromptFor( {} ), "Always." );
        EXPECT_EQ( prompt.systemPromptFor( { "read" } ), "Always. Read. No search." );
        EXPECT_EQ( prompt.systemPromptFor( { "read", "search" } ), "Always. Read." );
    }

    TEST_F( PromptFileTest, ASystemPromptWrittenAsOneTextIsOnePassage )
    {
        const PromptFile prompt = PromptFile::load( store( R"({ "system_prompt": "Help." })" ) );

        EXPECT_EQ( prompt.systemPromptFor( { "read" } ), "Help." );
    }

    TEST_F( PromptFileTest, APassageWithNoTextIsRefused )
    {
        EXPECT_NE( refusal( R"({ "system_prompt": [ { "when": "read" } ] })" ).find( "passage" ), std::string::npos );
        EXPECT_NE( refusal( R"({ "system_prompt": [ { "when": 3, "text": "Read." } ] })" ).find( "when" ), std::string::npos );
        EXPECT_NE( refusal( R"({ "system_prompt": [] })" ).find( "system_prompt" ), std::string::npos );
    }

    TEST_F( PromptFileTest, AToolsSchemaKeepsTheKeysInTheOrderTheFileWritesThem )
    {
        const PromptFile prompt = PromptFile::load( store( R"({ "system_prompt": "Help.", "tools": [ { "name": "pick",
            "description": "Pick one.", "parameters": { "type": "object", "properties": { "zebra": { "type": "string",
            "description": "Last." }, "apple": { "type": "string", "description": "First." } }, "required": [ "zebra" ] } } ] })" ) );

        ASSERT_EQ( prompt.tools.size(), 1u );
        EXPECT_EQ( prompt.tools.front().parameters,
            R"({"type":"object","properties":{"zebra":{"type":"string","description":"Last."},"apple":{"type":"string","description":"First."}},"required":["zebra"]})" );
    }

    TEST_F( PromptFileTest, AToolNamedByAStringHasOnlyItsName )
    {
        const PromptFile prompt = PromptFile::load( store( R"({ "system_prompt": "Help.", "tools": [ "read_file" ] })" ) );

        ASSERT_EQ( prompt.tools.size(), 1u );
        EXPECT_EQ( prompt.tools.front().name, "read_file" );
        EXPECT_TRUE( prompt.tools.front().description.empty() );
    }

    TEST_F( PromptFileTest, APromptWithNoSystemPromptIsRefused )
    {
        EXPECT_NE( refusal( R"({ "tools": [] })" ).find( "system_prompt" ), std::string::npos );
    }

    TEST_F( PromptFileTest, AToolWithNoDescriptionIsRefusedByName )
    {
        const std::string message = refusal( R"({ "system_prompt": "Help.", "tools": [ { "name": "pick" } ] })" );

        EXPECT_NE( message.find( "pick" ), std::string::npos ) << message;
        EXPECT_NE( message.find( "description" ), std::string::npos ) << message;
    }

    TEST_F( PromptFileTest, AToolWhoseParametersAreNotAnObjectIsRefusedByName )
    {
        const std::string message = refusal(
            R"({ "system_prompt": "Help.", "tools": [ { "name": "pick", "description": "Pick.", "parameters": [] } ] })" );

        EXPECT_NE( message.find( "pick" ), std::string::npos ) << message;
    }

    TEST_F( PromptFileTest, AFileThatIsNotJsonIsRefused )
    {
        EXPECT_FALSE( refusal( "{ not json" ).empty() );
    }

    TEST( CallSummary, ACallIsShownByItsToolsSummaryWithTheArgumentsInIt )
    {
        const std::vector<PromptTool> tools{
            { "read_file", "Read a file.", "{}", "Reading {path} from line {start_line}" },
            { "list_folder", "List a folder.", "{}", "" } };

        EXPECT_EQ( callSummary( tools, "read_file", R"({"path":"notes.txt","start_line":3})" ), "Reading notes.txt from line 3" );
        EXPECT_EQ( callSummary( tools, "read_file", "not json" ), "Reading {path} from line {start_line}" );
        EXPECT_EQ( callSummary( tools, "list_folder", R"({"path":"."})" ), "Calling list_folder" );
        EXPECT_EQ( callSummary( tools, "no_such_tool", "{}" ), "Calling no_such_tool" );
    }

    TEST( ToolNamedIn, AnUnreadableCallIsATryAtTheOfferedToolItNamesFirst )
    {
        const std::vector<PromptTool> tools{
            { "read_record", "", "{}", "" }, { "write_app", "", "{}", "" }, { "write", "", "{}", "" } };

        // As Gemma 4 wrote one on a first run (2026-12-12): its app's script names read_record after the call's tool.
        EXPECT_EQ( toolNamedIn( tools, "<|tool_call>call:write_app{html:<|\"|>kit.call( 'read_record' )`,name:" ), "write_app" );
        EXPECT_EQ( toolNamedIn( tools, "<|tool_call>call:write{path:<|\"|>a" ), "write" );
        EXPECT_EQ( toolNamedIn( tools, "<|tool_call>call:rewrite_app{" ), "" );
    }
}
