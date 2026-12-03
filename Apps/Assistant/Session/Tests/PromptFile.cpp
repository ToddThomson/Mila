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

        // offer_answered went when Mila came to read the person's answer itself, and name_chat came when Mila came to
        // name the chat (AssistantInterface.md 5.4 and 4.2).
        EXPECT_EQ( prompt.tools.size(), 19u );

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
        const std::set<std::string, std::less<>> mac{ "propose_plan", "update_step", "read_web_page" };
        const std::set<std::string, std::less<>> windows{ "propose_plan", "update_step", "read_web_page", "web_search",
            "request_folder", "list_folder", "read_file", "find_files", "search_text", "write_file", "edit_file" };

        const std::string on_mac = prompt.systemPromptFor( mac );
        const std::string on_windows = prompt.systemPromptFor( windows );

        for ( const std::string_view absent : { "web_search", "request_folder", "list_folder", "edit_file", "run_command",
            "open_place", "find_records", "make_project", "move_to_project" } )
        {
            EXPECT_EQ( on_mac.find( absent ), std::string::npos ) << absent;
        }

        EXPECT_NE( on_mac.find( "read_web_page" ), std::string::npos );
        EXPECT_NE( on_mac.find( "You cannot search the web" ), std::string::npos );
        EXPECT_NE( on_windows.find( "request_folder" ), std::string::npos );
        EXPECT_NE( on_windows.find( "files they already have" ), std::string::npos ) << "a folder asked for is the person's own";
        EXPECT_NE( on_windows.find( "do not call request_folder, not even in the same reply" ), std::string::npos );
        EXPECT_NE( on_windows.find( "web_search" ), std::string::npos );
        EXPECT_EQ( on_windows.find( "You cannot search the web" ), std::string::npos );
        EXPECT_EQ( on_windows.find( "run_command" ), std::string::npos );

        // Commands come with a folder, so a chat before one is told whether they will, naming no tool it lacks
        // (2026-11-26: a plan made before the folder said the work could not be built).
        std::set<std::string, std::less<>> before_folder = mac;
        before_folder.insert( { "request_folder", "commands_on" } );
        const std::string commands_coming = prompt.systemPromptFor( before_folder );

        EXPECT_NE( commands_coming.find( "run commands in it" ), std::string::npos );
        EXPECT_EQ( commands_coming.find( "run_command" ), std::string::npos );

        // A plan is made before the folder, so how new software is planned is said then too: given only with the folder,
        // the plan of Todd's walk had no git (2026-11-27).
        EXPECT_NE( commands_coming.find( "cmake --build build" ), std::string::npos );

        // The first commit is offered with the plan, for the person to decide on (Todd, 2026-11-27).
        EXPECT_NE( commands_coming.find( "and last, the first commit" ), std::string::npos );
        EXPECT_NE( commands_coming.find( "git init" ), std::string::npos );

        // With no git identity on the Mac, the model committed as todd@example.com (Todd, 2026-12-02).
        EXPECT_NE( commands_coming.find( "never make up either" ), std::string::npos );
        EXPECT_NE( commands_coming.find( "asking the user which name and email" ), std::string::npos );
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

        // New software is planned with its developers' own build system and source control (Todd, 2026-11-27).
        EXPECT_NE( commands_here.find( "cmake --build build" ), std::string::npos );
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
        workspace.insert( { "make_project", "move_to_project" } );

        const std::string proposing = prompt.systemPromptFor( workspace );

        EXPECT_NE( proposing.find( "call make_project" ), std::string::npos );
        EXPECT_NE( proposing.find( "call move_to_project" ), std::string::npos );
        EXPECT_EQ( with_workspace.find( "make_project" ), std::string::npos );

        // New software is asked about a project before it is planned, whatever the person calls it: "a simple C++
        // helloworld project" was planned with none (Todd, 2026-11-27). Asked in words and made on the person's yes,
        // since an offer the app read answers from left "That sounds good" unanswered (Todd, 2026-11-28, 5.4).
        EXPECT_NE( proposing.find( "ask them before you plan it whether they would like a project for it" ), std::string::npos );
        EXPECT_NE( proposing.find( "When they agree, in whatever words, call make_project" ), std::string::npos );
        EXPECT_EQ( proposing.find( "offer_answered" ), std::string::npos );

        // Named for the thing made, not what it is made with: "a simple Hello World software project using C++ 23
        // modules" was named C++ 23 Modules (Todd's walk 17, 2026-11-29: "Hello World should have been used").
        EXPECT_NE( proposing.find( "for the thing being made or done, in their own words" ), std::string::npos );
        EXPECT_NE( proposing.find( "never the language, tools or method it is made with" ), std::string::npos );

        // A project brings its folder, so it is never asked for, even in the reply that makes the project: walk 17's
        // model planned make_project and request_folder together, before make_project's result named the folder.
        EXPECT_NE( proposing.find( "never ask for a folder for a project, not even in the same reply" ), std::string::npos );

        // The question says what a project does, and names it in a few words: "Would you like to create a project for
        // "simple c++23 project to output 'Hello World!'"?" left the person unsure what would happen (Todd, 2026-11-28).
        EXPECT_NE( proposing.find( "a short name of two to four words" ), std::string::npos );
        EXPECT_NE( proposing.find( "say that a project keeps this chat" ), std::string::npos );
        EXPECT_NE( proposing.find( "they can undo it there" ), std::string::npos );

        // "A project that is called "XXX project" is a bit redundant" (Todd's walk 11, 2026-11-28).
        EXPECT_NE( proposing.find( "without the word project in it" ), std::string::npos );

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
    // its last three steps done in one reply with no word from him. "Do chats have a plan? I guess they can but it
    // should be asked."
    TEST( PromptFileShipped, AChatAsksBeforeItPlansAndAStepWaitsForThePersonsAnswer )
    {
        const PromptFile prompt = PromptFile::load( shippedPrompts() / "general.json" );
        const std::set<std::string, std::less<>> chat{ "propose_plan", "update_step", "in_chat" };
        const std::set<std::string, std::less<>> project{ "propose_plan", "update_step", "in_project" };

        const std::string in_chat = prompt.systemPromptFor( chat );
        const std::string in_project = prompt.systemPromptFor( project );

        for ( const std::string& either : { in_chat, in_project } )
        {
            EXPECT_NE( either.find( "neither does a discussion" ), std::string::npos );
            EXPECT_NE( either.find( "mark that step done only once they have answered, never for them" ), std::string::npos );
        }

        EXPECT_NE( in_chat.find( "whether they would like a plan for it" ), std::string::npos );
        EXPECT_NE( in_chat.find( "when you made a project for the work in this reply" ), std::string::npos );
        EXPECT_EQ( in_project.find( "whether they would like a plan" ), std::string::npos );
        EXPECT_NE( in_project.find( "first propose a plan with propose_plan" ), std::string::npos );
        EXPECT_EQ( in_chat.find( "first propose a plan with propose_plan" ), std::string::npos );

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
}
