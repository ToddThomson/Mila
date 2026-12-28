// Parity and contract tests for Qwen 4's chat template behind the Protocol interface (Dnn.Models.Qwen4ChatProtocol).
//
// The goldens are the checkpoint's own chat_template.jinja rendered by transformers' render_jinja_template -- the
// renderer apply_chat_template calls -- and are recorded by Lib/Tools/ChatTemplates/record_template_goldens.py qwen4,
// whose cases these histories mirror one for one. Re-record rather than edit: a golden that disagrees with this
// renderer is a finding about the renderer, never about the template (ModelHandle.md 3.4).

#include <gtest/gtest.h>
#include <cstddef>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

import Mila;
import nlohmann.json;

namespace Mila::Tests::Dnn::Models
{
    namespace Conversation = Mila::Dnn::Conversation;

    using Mila::Dnn::Qwen4::Qwen4ChatProtocol;

    namespace
    {
        // ---- Goldens: record_template_goldens.py qwen4 --------------------------
        constexpr std::string_view kPlain = R"golden(<|im_start|>system
Reasoning effort is set to high.<|im_end|>
<|im_start|>user
What is the capital of Australia?<|im_end|>
<|im_start|>assistant
<think>)golden";

        constexpr std::string_view kSystemGolden = R"golden(<|im_start|>system
Reasoning effort is set to high.<|im_end|>
<|im_start|>system
You are a concise assistant.<|im_end|>
<|im_start|>user
What is the capital of Australia?<|im_end|>
<|im_start|>assistant
<think>)golden";

        constexpr std::string_view kTrimmed = R"golden(<|im_start|>system
Reasoning effort is set to high.<|im_end|>
<|im_start|>system
  Be brief.
<|im_end|>
<|im_start|>user
  hi  
<|im_end|>
<|im_start|>assistant
<think>)golden";

        constexpr std::string_view kMultiTurn = R"golden(<|im_start|>system
Reasoning effort is set to high.<|im_end|>
<|im_start|>user
Capital of Australia?<|im_end|>
<|im_start|>assistant
<think></think>Canberra.<|im_end|>
<|im_start|>user
And of Canada?<|im_end|>
<|im_start|>assistant
<think>)golden";

        constexpr std::string_view kTools = R"golden(<|im_start|>system
Reasoning effort is set to high.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "get_weather", "description": "Get the weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "The city"}, "units": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}}
{"type": "function", "function": {"name": "get_time", "description": "Get the local time in a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
</tools>

If you choose to call a function, use exactly this format:
<tool_call>
<function={function-name}>
<parameter={parameter-name}>
{parameter-value}
</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>system
You are a concise assistant.<|im_end|>
<|im_start|>user
What is the weather in Paris?<|im_end|>
<|im_start|>assistant
<think>)golden";

        constexpr std::string_view kToolsNoSystem = R"golden(<|im_start|>system
Reasoning effort is set to high.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "get_weather", "description": "Get the weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "The city"}, "units": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}}
</tools>

If you choose to call a function, use exactly this format:
<tool_call>
<function={function-name}>
<parameter={parameter-name}>
{parameter-value}
</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>user
What is the weather in Paris?<|im_end|>
<|im_start|>assistant
<think>)golden";

        constexpr std::string_view kOneCallResume = R"golden(<|im_start|>system
Reasoning effort is set to high.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "get_weather", "description": "Get the weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "The city"}, "units": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}}
</tools>

If you choose to call a function, use exactly this format:
<tool_call>
<function={function-name}>
<parameter={parameter-name}>
{parameter-value}
</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>system
You are a concise assistant.<|im_end|>
<|im_start|>user
What is the weather in Paris?<|im_end|>
<|im_start|>assistant
<think></think><tool_call>
<function=get_weather>
<parameter=city>
Paris
</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>tool
Sunny, 21 C
<|im_end|>
<|im_start|>assistant
<think>)golden";

        constexpr std::string_view kTwoCallsResume = R"golden(<|im_start|>system
Reasoning effort is set to high.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "get_weather", "description": "Get the weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "The city"}, "units": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}}
{"type": "function", "function": {"name": "get_time", "description": "Get the local time in a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
</tools>

If you choose to call a function, use exactly this format:
<tool_call>
<function={function-name}>
<parameter={parameter-name}>
{parameter-value}
</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>user
Weather and time in Paris?<|im_end|>
<|im_start|>assistant
<think></think>Let me check both.<tool_call>
<function=get_weather>
<parameter=city>
Paris
</parameter>
</function>
</tool_call><tool_call>
<function=get_time>
<parameter=city>
Paris
</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>tool
Sunny, 21 C
<|im_end|>
<|im_start|>tool
14:05
<|im_end|>
<|im_start|>assistant
<think>)golden";

        constexpr std::string_view kTwoCallsOutOfOrder = R"golden(<|im_start|>system
Reasoning effort is set to high.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "get_weather", "description": "Get the weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "The city"}, "units": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}}
{"type": "function", "function": {"name": "get_time", "description": "Get the local time in a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
</tools>

If you choose to call a function, use exactly this format:
<tool_call>
<function={function-name}>
<parameter={parameter-name}>
{parameter-value}
</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>user
Weather and time in Paris?<|im_end|>
<|im_start|>assistant
<think></think><tool_call>
<function=get_weather>
<parameter=city>
Paris
</parameter>
</function>
</tool_call><tool_call>
<function=get_time>
<parameter=city>
Paris
</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>tool
14:05
<|im_end|>
<|im_start|>tool
Sunny, 21 C
<|im_end|>
<|im_start|>assistant
<think>)golden";

        constexpr std::string_view kClosedCycle = R"golden(<|im_start|>system
Reasoning effort is set to high.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "get_weather", "description": "Get the weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "The city"}, "units": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}}
</tools>

If you choose to call a function, use exactly this format:
<tool_call>
<function={function-name}>
<parameter={parameter-name}>
{parameter-value}
</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>user
What is the weather in Paris?<|im_end|>
<|im_start|>assistant
<think>I need the weather tool.</think><tool_call>
<function=get_weather>
<parameter=city>
Paris
</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>tool
Sunny, 21 C
<|im_end|>
<|im_start|>assistant
<think>The tool said sunny.</think>It is sunny and 21 C.<|im_end|>
<|im_start|>user
And tomorrow?<|im_end|>
<|im_start|>assistant
<think>)golden";

        constexpr std::string_view kTypedArguments = R"golden(<|im_start|>system
Reasoning effort is set to high.<|im_end|>
<|im_start|>user
Configure it.<|im_end|>
<|im_start|>assistant
<think></think><tool_call>
<function=configure>
<parameter=tokens>
4096
</parameter>
<parameter=enabled>
true
</parameter>
<parameter=mode>
high
</parameter>
<parameter=opts>
{"z": 1, "a": [1, 2]}
</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>tool
ok
<|im_end|>
<|im_start|>assistant
<think>)golden";

        constexpr std::string_view kJsonResult = R"golden(<|im_start|>system
Reasoning effort is set to high.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "get_weather", "description": "Get the weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "The city"}, "units": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}}
</tools>

If you choose to call a function, use exactly this format:
<tool_call>
<function={function-name}>
<parameter={parameter-name}>
{parameter-value}
</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>user
What is the weather in Paris?<|im_end|>
<|im_start|>assistant
<think></think><tool_call>
<function=get_weather>
<parameter=city>
Paris
</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>tool
{"output": "Sunny", "chunk_id": 7}
<|im_end|>
<|im_start|>assistant
<think>)golden";

        constexpr std::string_view kThinkingOff = R"golden(<|im_start|>system
Reasoning effort is set to off.<|im_end|>
<|im_start|>system
You are a concise assistant.<|im_end|>
<|im_start|>user
What is the capital of Australia?<|im_end|>
<|im_start|>assistant
<think></think>)golden";

        constexpr std::string_view kEffortLow = R"golden(<|im_start|>system
Reasoning effort is set to low.<|im_end|>
<|im_start|>system
You are a concise assistant.<|im_end|>
<|im_start|>user
What is the capital of Australia?<|im_end|>
<|im_start|>assistant
<think>)golden";

        constexpr std::string_view kEffortXhigh = R"golden(<|im_start|>system
Reasoning effort is set to xhigh.<|im_end|>
<|im_start|>system
You are a concise assistant.<|im_end|>
<|im_start|>user
What is the capital of Australia?<|im_end|>
<|im_start|>assistant
<think>)golden";

        constexpr std::string_view kClosedCyclePreserveOff = R"golden(<|im_start|>system
Reasoning effort is set to high.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "get_weather", "description": "Get the weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "The city"}, "units": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}}
</tools>

If you choose to call a function, use exactly this format:
<tool_call>
<function={function-name}>
<parameter={parameter-name}>
{parameter-value}
</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>user
What is the weather in Paris?<|im_end|>
<|im_start|>assistant
<think></think><tool_call>
<function=get_weather>
<parameter=city>
Paris
</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>tool
Sunny, 21 C
<|im_end|>
<|im_start|>assistant
<think></think>It is sunny and 21 C.<|im_end|>
<|im_start|>user
And tomorrow?<|im_end|>
<|im_start|>assistant
<think>)golden";

        constexpr std::string_view kOneCallResumeThinkingOff = R"golden(<|im_start|>system
Reasoning effort is set to off.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "get_weather", "description": "Get the weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "The city"}, "units": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}}
</tools>

If you choose to call a function, use exactly this format:
<tool_call>
<function={function-name}>
<parameter={parameter-name}>
{parameter-value}
</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>system
You are a concise assistant.<|im_end|>
<|im_start|>user
What is the weather in Paris?<|im_end|>
<|im_start|>assistant
<think></think><tool_call>
<function=get_weather>
<parameter=city>
Paris
</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>tool
Sunny, 21 C
<|im_end|>
<|im_start|>assistant
<think></think>)golden";

        // ---- The recorder's cases ------------------------------------------------

        // Key order matters: the template writes each signature through tojson in the order given.
        const std::string kWeather = R"({"type": "function", "function": {"name": "get_weather", "description": "Get the weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "The city"}, "units": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}})";
        const std::string kTime = R"({"type": "function", "function": {"name": "get_time", "description": "Get the local time in a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}})";

        std::string tools( std::initializer_list<std::string> schemas )
        {
            std::string json = "[";

            for ( const auto& schema : schemas )
            {
                json += json.size() == 1 ? "" : ",";
                json += schema;
            }

            return json + "]";
        }

        Conversation::Turn system( std::string content )
        {
            return { Conversation::Role::System, std::move( content ) };
        }

        Conversation::Turn user( std::string content )
        {
            return { Conversation::Role::User, std::move( content ) };
        }

        Conversation::Turn assistant( std::string content, std::vector<Conversation::ToolCall> calls = {}, std::string reasoning = {} )
        {
            return { Conversation::Role::Assistant, std::move( content ), std::move( calls ), {}, std::move( reasoning ) };
        }

        Conversation::Turn result( std::string name, std::string content )
        {
            return { Conversation::Role::Tool, std::move( content ), {}, std::move( name ) };
        }

        const Conversation::ToolCall kWeatherCall{ "get_weather", R"({"city": "Paris"})" };
        const Conversation::ToolCall kTimeCall{ "get_time", R"({"city": "Paris"})" };

        const std::string kSystem = "You are a concise assistant.";
        const std::string kCapital = "What is the capital of Australia?";
        const std::string kAsk = "What is the weather in Paris?";
        const std::string kAskBoth = "Weather and time in Paris?";

        std::vector<Conversation::Turn> oneCallResume()
        {
            return { system( kSystem ), user( kAsk ), assistant( "", { kWeatherCall } ), result( "get_weather", "Sunny, 21 C" ) };
        }

        std::vector<Conversation::Turn> closedCycle()
        {
            return {
                user( kAsk ),
                assistant( "", { kWeatherCall }, "I need the weather tool." ),
                result( "get_weather", "Sunny, 21 C" ),
                assistant( "It is sunny and 21 C.", {}, "The tool said sunny." ),
                user( "And tomorrow?" ) };
        }

        Conversation::PromptOptions options( std::string tools_json = {}, std::map<std::string, std::string> variables = {} )
        {
            return { std::move( variables ), std::move( tools_json ) };
        }

        std::string render( const std::vector<Conversation::Turn>& history, const Conversation::PromptOptions& prompt_options = {} )
        {
            return Qwen4ChatProtocol{}.formatPrompt( history, prompt_options ).text;
        }
    }

    // ---- P1: byte-identical to the template ------------------------------------

    TEST( Qwen4ChatProtocolParity, Plain )
    {
        EXPECT_EQ( render( { user( kCapital ) } ), kPlain );
    }

    TEST( Qwen4ChatProtocolParity, SystemIsATurnAfterTheTemplatesOwn )
    {
        EXPECT_EQ( render( { system( kSystem ), user( kCapital ) } ), kSystemGolden );
    }

    TEST( Qwen4ChatProtocolParity, ContentIsNotTrimmed )
    {
        EXPECT_EQ( render( { system( "  Be brief.\n" ), user( "  hi  \n" ) } ), kTrimmed );
    }

    TEST( Qwen4ChatProtocolParity, MultiTurn )
    {
        EXPECT_EQ( render( { user( "Capital of Australia?" ), assistant( "Canberra." ), user( "And of Canada?" ) } ), kMultiTurn );
    }

    TEST( Qwen4ChatProtocolParity, ToolsKeepTheirKeyOrderAndTojsonSeparators )
    {
        EXPECT_EQ( render( { system( kSystem ), user( kAsk ) }, options( tools( { kWeather, kTime } ) ) ), kTools );
    }

    TEST( Qwen4ChatProtocolParity, ToolsWithNoSystemTurn )
    {
        EXPECT_EQ( render( { user( kAsk ) }, options( tools( { kWeather } ) ) ), kToolsNoSystem );
    }

    TEST( Qwen4ChatProtocolParity, OneCallResume )
    {
        EXPECT_EQ( render( oneCallResume(), options( tools( { kWeather } ) ) ), kOneCallResume );
    }

    TEST( Qwen4ChatProtocolParity, TwoCallsWithContentAndATurnForEachResult )
    {
        EXPECT_EQ( render( {
            user( kAskBoth ),
            assistant( "Let me check both.", { kWeatherCall, kTimeCall } ),
            result( "get_weather", "Sunny, 21 C" ),
            result( "get_time", "14:05" ) }, options( tools( { kWeather, kTime } ) ) ), kTwoCallsResume );
    }

    TEST( Qwen4ChatProtocolParity, ResultsRenderInTheOrderGiven )
    {
        EXPECT_EQ( render( {
            user( kAskBoth ),
            assistant( "", { kWeatherCall, kTimeCall } ),
            result( "get_time", "14:05" ),
            result( "get_weather", "Sunny, 21 C" ) }, options( tools( { kWeather, kTime } ) ) ), kTwoCallsOutOfOrder );
    }

    TEST( Qwen4ChatProtocolParity, ClosedCycleRendersKeptReasoning )
    {
        EXPECT_EQ( render( closedCycle(), options( tools( { kWeather } ) ) ), kClosedCycle );
    }

    TEST( Qwen4ChatProtocolParity, TypedArgumentsKeepTheirOrderThroughTojson )
    {
        EXPECT_EQ( render( {
            user( "Configure it." ),
            assistant( "", { { "configure", R"({"tokens": 4096, "enabled": true, "mode": "high", "opts": {"z": 1, "a": [1, 2]}})" } } ),
            result( "configure", "ok" ) } ), kTypedArguments );
    }

    TEST( Qwen4ChatProtocolParity, JsonResultIsRenderedAsWritten )
    {
        EXPECT_EQ( render( {
            user( kAsk ),
            assistant( "", { kWeatherCall } ),
            result( "get_weather", R"({"output": "Sunny", "chunk_id": 7})" ) }, options( tools( { kWeather } ) ) ), kJsonResult );
    }

    TEST( Qwen4ChatProtocolParity, ThinkingOffIsEffortOff )
    {
        EXPECT_EQ( render( { system( kSystem ), user( kCapital ) }, options( {}, { { "enable_thinking", "false" } } ) ), kThinkingOff );
    }

    TEST( Qwen4ChatProtocolParity, EffortLow )
    {
        EXPECT_EQ( render( { system( kSystem ), user( kCapital ) }, options( {}, { { "reasoning_effort", "low" } } ) ), kEffortLow );
    }

    TEST( Qwen4ChatProtocolParity, EffortXhigh )
    {
        EXPECT_EQ( render( { system( kSystem ), user( kCapital ) }, options( {}, { { "reasoning_effort", "xhigh" } } ) ), kEffortXhigh );
    }

    TEST( Qwen4ChatProtocolParity, EffortIsIgnoredWithThinkingOff )
    {
        EXPECT_EQ( render( { system( kSystem ), user( kCapital ) },
            options( {}, { { "enable_thinking", "false" }, { "reasoning_effort", "low" } } ) ), kThinkingOff );
    }

    TEST( Qwen4ChatProtocolParity, PreserveThinkingOffDropsReasoningBeforeTheLastUserTurn )
    {
        EXPECT_EQ( render( closedCycle(), options( tools( { kWeather } ), { { "preserve_thinking", "false" } } ) ), kClosedCyclePreserveOff );
    }

    TEST( Qwen4ChatProtocolParity, OneCallResumeThinkingOff )
    {
        EXPECT_EQ( render( oneCallResume(), options( tools( { kWeather } ), { { "enable_thinking", "false" } } ) ), kOneCallResumeThinkingOff );
    }

    // ---- Template variables -------------------------------------------------------

    TEST( Qwen4ChatProtocolVariables, AreTheTemplatesOwnWithItsDefaults )
    {
        const Qwen4ChatProtocol protocol;
        std::map<std::string, std::string> defaults;

        for ( const auto& variable : protocol.templateVariables() )
        {
            defaults[ variable.name ] = variable.default_value;
        }

        EXPECT_EQ( defaults, ( std::map<std::string, std::string>{
            { "enable_thinking", "true" }, { "reasoning_effort", "high" }, { "preserve_thinking", "true" } } ) );
    }

    TEST( Qwen4ChatProtocolVariables, AValueTheTemplateDoesNotAcceptIsRefused )
    {
        // Qwen 3.8's "medium" is not one of this template's levels; "off" is thinking off, not an effort.
        EXPECT_THROW( (void)render( { user( kCapital ) }, options( {}, { { "reasoning_effort", "medium" } } ) ), std::invalid_argument );
        EXPECT_THROW( (void)render( { user( kCapital ) }, options( {}, { { "reasoning_effort", "off" } } ) ), std::invalid_argument );
    }

    TEST( Qwen4ChatProtocolVariables, AVariableTheTemplateDoesNotTakeIsRefused )
    {
        EXPECT_THROW( (void)render( { user( kCapital ) }, options( {}, { { "thinking_budget", "1024" } } ) ), std::invalid_argument );
    }

    TEST( Qwen4ChatProtocolVariables, TheReplyBeginsInReasoningExactlyWhenThinkingIsOn )
    {
        const Qwen4ChatProtocol protocol;
        const std::vector<Conversation::Turn> history{ user( kCapital ) };

        EXPECT_TRUE( protocol.formatPrompt( history, {} ).reply_begins_in_reasoning );
        EXPECT_FALSE( protocol.formatPrompt( history, options( {}, { { "enable_thinking", "false" } } ) ).reply_begins_in_reasoning );
    }

    // ---- What the template renders where Qwen 3.8's refused -------------------------

    TEST( Qwen4ChatProtocolTurns, ALaterSystemTurnRendersWhereItStands )
    {
        EXPECT_TRUE( Qwen4ChatProtocol{}.rendersLaterSystemTurns() );
        EXPECT_TRUE( render( { user( kCapital ), system( kSystem ) } ).ends_with(
            "<|im_start|>system\nYou are a concise assistant.<|im_end|>\n<|im_start|>assistant\n<think>" ) );
    }

    TEST( Qwen4ChatProtocolTurns, AToolThatIsNotAnObjectOrArgumentsThatAreNotAreRefused )
    {
        EXPECT_THROW( (void)render( { user( kAsk ) }, options( R"(["get_weather"])" ) ), std::invalid_argument );
        EXPECT_THROW( (void)render( { user( kAsk ), assistant( "", { { "get_weather", "[1]" } } ) } ), std::invalid_argument );
    }

    TEST( Qwen4ChatProtocolTurns, ABareSchemaIsWrittenAsAFunction )
    {
        const std::string bare = R"([{"name": "get_time", "description": "Get the local time in a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}])";

        EXPECT_EQ( render( { user( kAsk ) }, options( bare ) ), render( { user( kAsk ) }, options( tools( { kTime } ) ) ) );
    }

    // ---- parseReply ----------------------------------------------------------------

    namespace
    {
        Conversation::Reply parse( std::string_view text, bool begins_in_reasoning )
        {
            return Qwen4ChatProtocol{}.parseReply( text, { {}, begins_in_reasoning } );
        }
    }

    TEST( Qwen4ChatProtocolReply, AReplyThatBeganInsideTheChannelSplitsAtItsClose )
    {
        const auto reply = parse( "The capital is Canberra.</think>Canberra.", true );

        EXPECT_EQ( reply.reasoning, "The capital is Canberra." );
        EXPECT_EQ( reply.content, "Canberra." );
        EXPECT_TRUE( reply.tool_calls.empty() );
    }

    TEST( Qwen4ChatProtocolReply, EveryCallIsReturnedInOrder )
    {
        const auto reply = parse(
            "Checking.<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"
            "<tool_call>\n<function=get_time>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>", false );

        ASSERT_EQ( reply.tool_calls.size(), 2u );
        EXPECT_EQ( reply.tool_calls[ 0 ].name, "get_weather" );
        EXPECT_EQ( reply.tool_calls[ 1 ].name, "get_time" );
        EXPECT_EQ( nlohmann::json::parse( reply.tool_calls[ 1 ].arguments ).at( "city" ), "Paris" );
        EXPECT_EQ( reply.content, "Checking." );
        EXPECT_TRUE( reply.malformed_tool_calls.empty() );
    }

    TEST( Qwen4ChatProtocolReply, AMalformedCallIsReportedNotThrown )
    {
        const std::string span = "<tool_call>\nget_weather\n</tool_call>";
        Conversation::Reply reply;

        EXPECT_NO_THROW( reply = parse( "Sure. " + span, false ) );
        ASSERT_EQ( reply.malformed_tool_calls.size(), 1u );
        EXPECT_TRUE( reply.tool_calls.empty() );
    }

    TEST( Qwen4ChatProtocolReply, AParsedCallRendersBackAsTheTemplateWritesIt )
    {
        const auto reply = parse( "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>", false );

        ASSERT_EQ( reply.tool_calls.size(), 1u );

        const std::vector<Conversation::Turn> history{
            system( kSystem ), user( kAsk ), assistant( "", reply.tool_calls ), result( "get_weather", "Sunny, 21 C" ) };

        EXPECT_EQ( render( history, options( tools( { kWeather } ) ) ), kOneCallResume );
    }

    // As above, through this family's own rendering: the next prompt extends what the model wrote.
    TEST( Qwen4ChatProtocolReply, AParsedCallKeepsTheOrderItWasWrittenIn )
    {
        const std::string written = "<tool_call>\n<function=write_file>\n<parameter=path>\nmain.cpp\n</parameter>\n"
            "<parameter=content>\nint main() {}\n</parameter>\n</function>\n</tool_call>";

        const Qwen4ChatProtocol protocol;
        auto reader = protocol.readReply( protocol.formatPrompt( std::vector{ user( "Write it." ) }, {} ) );
        (void)reader.feed( "Now.</think>" + written );
        (void)reader.finish();

        const auto& reply = reader.reply();

        ASSERT_EQ( reply.tool_calls.size(), 1u );
        EXPECT_EQ( reply.tool_calls.front().arguments, R"({"path":"main.cpp","content":"int main() {}"})" );

        const auto rendered = protocol.formatPrompt(
            std::vector{ user( "Write it." ), assistant( "", { reply.tool_calls.front() } ), result( "write_file", "Created." ) }, {} );

        EXPECT_NE( rendered.text.find( written ), std::string::npos ) << rendered.text;
    }

    TEST( Qwen4ChatProtocolResult, IsTheResultAsWritten )
    {
        EXPECT_EQ( Qwen4ChatProtocol{}.formatToolResult( "get_weather", " Sunny, 21 C\n" ).text, " Sunny, 21 C\n" );
    }

    // ---- Continuing a reply that made calls ----------------------------------------

    namespace
    {
        /// What follows the reply's last call in the rendering of a history that ends on its results.
        void expectContinuesTheRendering( const std::vector<Conversation::Turn>& history, const Conversation::PromptOptions& prompt_options )
        {
            std::size_t first_result = history.size();

            while ( first_result > 0 && history[ first_result - 1 ].role == Conversation::Role::Tool )
            {
                --first_result;
            }

            const Qwen4ChatProtocol protocol;
            const auto rendered = protocol.formatPrompt( history, prompt_options );
            const auto continued = protocol.continueWithToolResults(
                std::span<const Conversation::Turn>( history ).subspan( first_result ), prompt_options );

            ASSERT_TRUE( rendered.text.ends_with( continued.text ) ) << continued.text;
            EXPECT_TRUE( rendered.text.substr( 0, rendered.text.size() - continued.text.size() ).ends_with( "</tool_call>" ) );
            EXPECT_TRUE( continued.text.starts_with( "<|im_end|>" ) ) << "it does not begin at the token the reply stops at";
            EXPECT_EQ( continued.reply_begins_in_reasoning, rendered.reply_begins_in_reasoning );
        }
    }

    TEST( Qwen4ChatProtocolContinuation, IsWhatTheTemplateRendersAfterTheCall )
    {
        expectContinuesTheRendering( oneCallResume(), options( tools( { kWeather } ) ) );
    }

    TEST( Qwen4ChatProtocolContinuation, WithThinkingOffPrimesAClosedChannel )
    {
        expectContinuesTheRendering( oneCallResume(), options( tools( { kWeather } ), { { "enable_thinking", "false" } } ) );
    }

    TEST( Qwen4ChatProtocolContinuation, GivesEveryResultItsOwnTurn )
    {
        expectContinuesTheRendering( {
            user( kAskBoth ),
            assistant( "Let me check both.", { kWeatherCall, kTimeCall } ),
            result( "get_weather", "  Sunny, 21 C\n" ),
            result( "get_time", "14:05" ) }, options( tools( { kWeather, kTime } ) ) );
    }

    TEST( Qwen4ChatProtocolContinuation, RefusesWhatTheTemplateWouldNotRender )
    {
        const Qwen4ChatProtocol protocol;

        EXPECT_THROW( (void)protocol.continueWithToolResults( {}, {} ), std::invalid_argument );
        EXPECT_THROW( (void)protocol.continueWithToolResults( std::vector{ user( "Sunny" ) }, {} ), std::invalid_argument );
        EXPECT_THROW( (void)protocol.continueWithToolResults( std::vector{ result( "get_weather", "Sunny" ) },
            options( {}, { { "reasoning_effort", "medium" } } ) ), std::invalid_argument );
    }
}
