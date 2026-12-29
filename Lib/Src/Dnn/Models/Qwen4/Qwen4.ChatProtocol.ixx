/**
 * @file Qwen4.ChatProtocol.ixx
 * @brief Qwen 4's chat template behind the Protocol interface, rendered exactly as the checkpoint ships it.
 *
 * Ported from Qwen/Qwen4-35B-A3B's chat_template.jinja and held to it byte for byte by goldens that
 * Tools/ChatTemplates/record_template_goldens.py records through transformers.
 */

export module Dnn.Models.Qwen4ChatProtocol;

import std;
import Dnn.Models.Conversation;
import Dnn.Models.Conversation.TemplateJson;
import Dnn.Models.Qwen4ImagePreparation;
import Dnn.Models.QwenProtocol;
import Dnn.TensorTypes;

import nlohmann.json;

namespace Mila::Dnn::Qwen4
{
    namespace detail
    {
        inline constexpr std::string_view kWhitespace = " \t\n\r\v\f";

        /// Jinja's `trim`, which is Python's str.strip().
        inline std::string_view trim( std::string_view text )
        {
            const auto first = text.find_first_not_of( kWhitespace );

            if ( first == std::string_view::npos )
            {
                return {};
            }

            return text.substr( first, text.find_last_not_of( kWhitespace ) - first + 1 );
        }

        inline constexpr std::string_view kToolsHeader =
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";

        inline constexpr std::string_view kToolsFooter =
            "</tools>\n\nIf you choose to call a function, use exactly this format:\n";

        inline constexpr std::string_view kCallExample =
            "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n";

        /// Qwen 4 was trained on each segment's own tokens (encoding_qwen4.py in its repository), so no token spans two.
        inline Conversation::Prompt emptyPrompt()
        {
            Conversation::Prompt prompt;
            prompt.joins_segments = false;

            return prompt;
        }

        inline std::optional<Conversation::ToolCall> readToolCall( std::string_view span )
        {
            try
            {
                return Qwen::parseToolCall( std::string( span ) );
            }
            catch ( const std::exception& )
            {
                return std::nullopt;
            }
        }

        /// A result the model writes is the engine's, so it is not part of the reply.
        inline Conversation::ReplyGrammar replyGrammar()
        {
            Conversation::ReplyGrammar grammar;

            grammar.reasoning_open = Qwen::kThinkOpen;
            grammar.reasoning_close = Qwen::kThinkClose;
            grammar.tool_call_open = Qwen::kToolCallOpen;
            grammar.tool_call_close = Qwen::kToolCallClose;
            grammar.tool_response_open = Qwen::kToolResponseOpen;
            grammar.tool_response_close = Qwen::kToolResponseClose;
            grammar.read_tool_call = &readToolCall;

            return grammar;
        }
    }

    /**
     * @brief The grammar of Qwen 4's chat template.
     *
     * Its variables are the template's own: enable_thinking (true), reasoning_effort (xhigh, high, low; read only
     * while thinking is on) and preserve_thinking (true). Thinking off is the template's effort "off". A result keeps
     * the place it is given: the template orders a run of results by call ids, which a Turn does not carry.
     *
     * Its segments are those of the encoder published with the model (encoding_qwen4.py), whose ids it was trained on.
     *
     * A picture stands where it stands in its message or result, with a token for each position it takes, up to
     * PromptOptions::largest_image_tokens.
     */
    export class Qwen4ChatProtocol final : public Conversation::Protocol
    {
    public:

        Qwen4ChatProtocol()
            : variables_{
                { "enable_thinking", { "true", "false" }, "true" },
                { "reasoning_effort", { "xhigh", "high", "low" }, "high" },
                { "preserve_thinking", { "true", "false" }, "true" } },
            markers_{
                std::string( Qwen::kThinkOpen ), std::string( Qwen::kThinkClose ),
                std::string( Qwen::kToolCallOpen ), std::string( Qwen::kToolCallClose ),
                std::string( Qwen::kToolResponseOpen ), { std::string( Qwen::kToolResponseOpen ) } },
            grammar_( detail::replyGrammar() )
        {
        }

        /**
         * @throws std::invalid_argument for a template variable the template does not accept, a tool that is not a
         *         JSON object, or call arguments that are not a JSON object -- each a history the template itself
         *         refuses -- and a picture of a shape the model does not take (Qwen4::imageGrid).
         */
        Conversation::Prompt formatPrompt(
            std::span<const Conversation::Turn> history, const Conversation::PromptOptions& options ) const override
        {
            Conversation::validateTemplateVariables( variables_, options.template_variables );

            const bool thinking = variable( options, "enable_thinking" ) == "true";
            const bool preserve_thinking = variable( options, "preserve_thinking" ) == "true";

            Conversation::Prompt prompt = detail::emptyPrompt();
            prompt.reply_begins_in_reasoning = thinking;

            prompt.markup( "<|im_start|>system\n" );
            prompt.data( std::format( "Reasoning effort is set to {}.",
                thinking ? variable( options, "reasoning_effort" ) : std::string_view( "off" ) ) );

            const nlohmann::ordered_json tools = parseTools( options.tools_json );

            if ( !tools.empty() )
            {
                prompt.markup( "\n\n" );
                prompt.markup( detail::kToolsHeader );

                for ( const auto& tool : tools )
                {
                    prompt.data( Conversation::templateJson( asFunction( tool ) ) );
                    prompt.markup( "\n" );
                }

                prompt.markup( detail::kToolsFooter );
                prompt.markup( "<tool_call>\n" );
                prompt.data( detail::kCallExample );
                prompt.markup( "</tool_call>" );
            }

            prompt.markup( "<|im_end|>\n" );

            // With preserve_thinking off, reasoning survives only on and after the last user turn.
            const std::optional<std::size_t> last_user = lastUserIndex( history );

            for ( std::size_t index = 0; index < history.size(); ++index )
            {
                const auto& turn = history[ index ];

                switch ( turn.role )
                {
                    case Conversation::Role::System:
                        appendTurn( prompt, "system", turn.content, options );
                        break;

                    case Conversation::Role::User:
                        appendTurn( prompt, "user", turn.content, options );
                        break;

                    case Conversation::Role::Assistant:
                    {
                        const bool keeps_reasoning = preserve_thinking || !last_user || index >= *last_user;
                        appendAssistant( prompt, turn, keeps_reasoning ? detail::trim( turn.reasoning ) : std::string_view{} );
                        break;
                    }

                    case Conversation::Role::Tool:
                        appendToolResult( prompt, turn.content, options );
                        break;
                }
            }

            appendPrimer( prompt, thinking );

            return prompt;
        }

        const Conversation::ReplyGrammar& replyGrammar() const noexcept override
        {
            return grammar_;
        }

        /// The result as written: the tool turn around it is the whole of the template's framing.
        Conversation::PromptText formatToolResult( std::string_view, std::string_view result ) const override
        {
            Conversation::PromptText text = detail::emptyPrompt();
            text.data( result );

            return text;
        }

        /**
         * The end of the assistant turn, a tool turn for each result, and the primer of the next assistant turn.
         *
         * @throws std::invalid_argument for no results, or one that is not a Tool turn.
         */
        Conversation::Prompt continueWithToolResults(
            std::span<const Conversation::Turn> results, const Conversation::PromptOptions& options ) const override
        {
            Conversation::validateTemplateVariables( variables_, options.template_variables );

            if ( results.empty() )
            {
                throw std::invalid_argument( "Qwen 4 chat template: a reply that made calls continues with their results" );
            }

            Conversation::Prompt prompt = detail::emptyPrompt();
            prompt.markup( "<|im_end|>\n" );

            for ( const auto& result : results )
            {
                if ( result.role != Conversation::Role::Tool )
                {
                    throw std::invalid_argument( "Qwen 4 chat template: only tool results continue a reply that made calls" );
                }

                appendToolResult( prompt, result.content, options );
            }

            prompt.reply_begins_in_reasoning = variable( options, "enable_thinking" ) == "true";
            appendPrimer( prompt, prompt.reply_begins_in_reasoning );

            return prompt;
        }

        const Conversation::ProtocolMarkers& markers() const noexcept override
        {
            return markers_;
        }

        std::span<const Conversation::TemplateVariable> templateVariables() const noexcept override
        {
            return variables_;
        }

        // The template renders a system turn wherever it stands, after its own.
        bool rendersLaterSystemTurns() const noexcept override
        {
            return true;
        }

    private:

        static constexpr std::string_view kVisionStart = "<|vision_start|>";
        static constexpr std::string_view kVisionEnd = "<|vision_end|>";
        static constexpr std::string_view kImage = "<|image_pad|>";

        std::vector<Conversation::TemplateVariable> variables_;
        Conversation::ProtocolMarkers markers_;
        Conversation::ReplyGrammar grammar_;

        std::string_view variable( const Conversation::PromptOptions& options, std::string_view name ) const
        {
            return Conversation::resolveTemplateVariable( variables_, options.template_variables, name );
        }

        /// Tools in the order given, with each one's keys in the order given: the template writes them through tojson.
        static nlohmann::ordered_json parseTools( const std::string& tools_json )
        {
            if ( detail::trim( tools_json ).empty() )
            {
                return nlohmann::ordered_json::array();
            }

            nlohmann::ordered_json tools = nlohmann::ordered_json::parse( tools_json, nullptr, false );

            if ( tools.is_discarded() || !tools.is_array() )
            {
                throw std::invalid_argument( "Qwen 4 chat template: tools must be a JSON array" );
            }

            return tools;
        }

        /// The template's three spellings of a tool, written as one: a function schema under "function".
        static nlohmann::ordered_json asFunction( const nlohmann::ordered_json& tool )
        {
            if ( !tool.is_object() )
            {
                throw std::invalid_argument( "Qwen 4 chat template: a tool must be a function schema object" );
            }

            if ( tool.contains( "function" ) && tool.value( "type", nlohmann::ordered_json() ) == "function" )
            {
                return tool;
            }

            nlohmann::ordered_json function;
            function[ "type" ] = "function";
            function[ "function" ] = tool.contains( "function" ) ? tool[ "function" ] : tool;

            return function;
        }

        static std::optional<std::size_t> lastUserIndex( std::span<const Conversation::Turn> history )
        {
            for ( std::size_t index = history.size(); index-- > 0; )
            {
                if ( history[ index ].role == Conversation::Role::User )
                {
                    return index;
                }
            }

            return std::nullopt;
        }

        static void appendTurn( Conversation::Prompt& prompt, std::string_view role, const Conversation::Content& content,
            const Conversation::PromptOptions& options )
        {
            prompt.markup( std::format( "<|im_start|>{}\n", role ) );
            appendContent( prompt, content, options );
            prompt.markup( "<|im_end|>\n" );
        }

        static void appendToolResult( Conversation::Prompt& prompt, const Conversation::Content& content,
            const Conversation::PromptOptions& options )
        {
            prompt.markup( "<|im_start|>tool\n" );
            appendContent( prompt, content, options );
            prompt.markup( "\n<|im_end|>\n" );
        }

        /// The words and pictures in the order they stand.
        static void appendContent( Conversation::Prompt& prompt, const Conversation::Content& content,
            const Conversation::PromptOptions& options )
        {
            const Conversation::Content read = content.asRead( true );

            for ( const Conversation::Content::Part& part : read.parts() )
            {
                if ( const auto* image = std::get_if<Conversation::Content::Image>( &part ) )
                    appendImage( prompt, image->image, options );
                else
                    prompt.data( std::get<Conversation::Content::Text>( part ).text );
            }
        }

        /// The template writes one image token, which the checkpoint's processor repeats for each position between two markers.
        static void appendImage( Conversation::Prompt& prompt, const Conversation::ImageContent& image,
            const Conversation::PromptOptions& options )
        {
            const dim_t most = options.largest_image_tokens > 0 ? options.largest_image_tokens : kNormalImageTokens;
            std::string run( kVisionStart );

            for ( dim_t token = imageGrid( image.width, image.height, most ).tokens(); token > 0; --token )
            {
                run += kImage;
            }

            run += kVisionEnd;
            prompt.markup( run );
            prompt.images.push_back( image );
        }

        static void appendPrimer( Conversation::PromptText& prompt, bool thinking )
        {
            prompt.markup( "<|im_start|>assistant\n" );
            prompt.markup( Qwen::kThinkOpen );

            if ( !thinking )
            {
                prompt.markup( Qwen::kThinkClose );
            }
        }

        static void appendAssistant( Conversation::PromptText& prompt, const Conversation::Turn& turn, std::string_view reasoning )
        {
            prompt.markup( "<|im_start|>assistant\n" );
            prompt.markup( Qwen::kThinkOpen );
            prompt.data( reasoning );
            prompt.markup( Qwen::kThinkClose );
            prompt.data( detail::trim( turn.content.asReadText() ) );

            for ( const auto& call : turn.tool_calls )
            {
                // Everything between the call's markers is one segment, as the model was trained on it.
                std::string body = std::format( "<function={}>\n", call.name );

                if ( !detail::trim( call.arguments ).empty() )
                {
                    const nlohmann::ordered_json arguments = nlohmann::ordered_json::parse( call.arguments, nullptr, false );

                    if ( arguments.is_discarded() || !arguments.is_object() )
                    {
                        throw std::invalid_argument( std::format(
                            "Qwen 4 chat template: the arguments of call '{}' are not a JSON object", call.name ) );
                    }

                    for ( auto entry = arguments.begin(); entry != arguments.end(); ++entry )
                    {
                        body += std::format( "<parameter={}>\n", entry.key() );
                        body += entry.value().is_string()
                            ? entry.value().get<std::string>() : Conversation::templateJson( entry.value() );
                        body += "\n</parameter>\n";
                    }
                }

                body += "</function>\n";

                prompt.markup( std::format( "{}\n", Qwen::kToolCallOpen ) );
                prompt.data( body );
                prompt.markup( Qwen::kToolCallClose );
            }

            prompt.markup( "<|im_end|>\n" );
        }
    };
}
