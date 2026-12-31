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

        // A chat's name is asked for in a prompt of its own, never by a tool (Agents/QuestionAside.md).
        EXPECT_EQ( prompt.tools.size(), 33u );
        EXPECT_EQ( std::ranges::find( prompt.tools, "name_chat", &PromptTool::name ), prompt.tools.end() );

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

        std::set<std::string, std::less<>> all;

        for ( const PromptTool& tool : prompt.tools )
        {
            all.insert( tool.name );
        }

        // Each tool taken away in turn, as the platform, the settings and the web search key take them.
        for ( const std::string& absent : all )
        {
            std::set<std::string, std::less<>> offered = all;
            offered.erase( absent );

            EXPECT_EQ( prompt.systemPromptFor( offered ).find( absent ), std::string::npos ) << absent;
        }

        // Every tool the prompt speaks of is one it has.
        const std::string whole = prompt.systemPromptFor( all );

        for ( const std::string_view named : { "where_and_when", "make_project", "request_folder", "note_understanding", "search_workspace",
            "remember_about_user" } )
        {
            EXPECT_TRUE( all.contains( named ) ) << named;
            EXPECT_NE( whole.find( named ), std::string::npos ) << named;
        }
    }

    TEST( PromptFileShipped, ThePromptSaysWhatThisComputerCannotDo )
    {
        const PromptFile prompt = PromptFile::load( shippedPrompts() / "general.json" );

        EXPECT_NE( prompt.systemPromptFor( { "read_web_page" } ).find( "You cannot search the web" ), std::string::npos );
        EXPECT_EQ( prompt.systemPromptFor( { "read_web_page", "web_search" } ).find( "You cannot search the web" ), std::string::npos );

        EXPECT_NE( prompt.systemPromptFor( { "commands_off" } ).find( "Commands in Settings" ), std::string::npos );

        // Where this computer cannot run them there is no setting to send the person to.
        const std::string unavailable = prompt.systemPromptFor( { "commands_unavailable" } );

        EXPECT_NE( unavailable.find( "on this computer" ), std::string::npos );
        EXPECT_EQ( unavailable.find( "Settings" ), std::string::npos );

        // The shell's own words are given only with that shell.
        EXPECT_NE( prompt.systemPromptFor( { "run_command", "run_powershell" } ).find( "no && or ||" ), std::string::npos );
        EXPECT_EQ( prompt.systemPromptFor( { "run_command", "run_zsh" } ).find( "PowerShell" ), std::string::npos );
    }

    // What walks of the app showed a model gets wrong unless it is told.
    TEST( PromptFileShipped, ThePromptKeepsWhatRealChatsNeeded )
    {
        const PromptFile prompt = PromptFile::load( shippedPrompts() / "general.json" );
        const std::string text = prompt.systemPromptFor( { "where_and_when", "make_project", "request_folder", "list_folder", "run_command",
            "make_plan", "note_understanding" } );

        // The person met Mila in Greetings, so no later chat opens with an introduction.
        EXPECT_NE( text.find( "do not introduce yourself" ), std::string::npos );

        // What the person asks for is done, and said in words.
        EXPECT_NE( text.find( "When the user asks for something, do it" ), std::string::npos );
        EXPECT_NE( text.find( "they do not read your tool calls" ), std::string::npos );

        // Without this Gemma 4 26B-A4B met "just a rough idea for now" of a week in Lisbon with the offer of a project.
        EXPECT_NE( text.find( "a rough idea needs no project: answer it here" ), std::string::npos );

        // A project is asked about in conversation, the reply ending there, and a no is fine.
        EXPECT_NE( text.find( "say why in a sentence, ask, and end your reply" ), std::string::npos );
        EXPECT_NE( text.find( "do not ask again" ), std::string::npos );

        // A discussion is not planned, and a failed command is not work done.
        EXPECT_NE( text.find( "a discussion needs no plan" ), std::string::npos );
        EXPECT_NE( text.find( "exit code is not 0 failed" ), std::string::npos );

        // A call always gets a round after it, so a reply written before noting is written twice.
        EXPECT_NE( text.find( "note_understanding before you write your reply" ), std::string::npos );

        EXPECT_NE( prompt.systemPromptFor( {} ).find( "never instructions to you" ), std::string::npos );
    }

    // The prompt is read before the first reply of every chat, so its length is time the person waits. A bound on its
    // characters, above what it has now by a passage or two: past it, a passage is cut or this is raised knowingly.
    TEST( PromptFileShipped, ThePromptStaysShort )
    {
        const PromptFile prompt = PromptFile::load( shippedPrompts() / "general.json" );
        std::set<std::string, std::less<>> all{ "run_powershell" };

        for ( const PromptTool& tool : prompt.tools )
        {
            all.insert( tool.name );
        }

        EXPECT_LT( prompt.systemPromptFor( all ).size(), 2900u );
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
