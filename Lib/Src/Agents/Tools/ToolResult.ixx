/**
 * @file ToolResult.ixx
 * @brief What one call of a tool returns: the text and pictures the model reads, and where they came from when that differs from
 *        call to call.
 */

export module Agents.ToolResult;

import std;
import Agents.ResultOrigin;
export import Dnn.Models.Conversation.Content;

namespace Mila::Agents
{
    /**
     * @brief One call's result (ToolCalling.md 3.3, *What a result may cause*).
     *
     * A tool whose results always come from the same place returns its content alone, and its `Tool::result_origin`
     * says where. One whose results differ, such as a search whose matches may come from content that may not direct
     * the agent or from the program's own records, says so on each result.
     */
    export struct ToolResult
    {
        using Content = Mila::Dnn::Conversation::Content;
        using ContentSource = Mila::Dnn::Conversation::ContentSource;

        ToolResult( std::string result_text ) : content( std::move( result_text ), ContentSource::Tool ) {}

        ToolResult( std::string result_text, ResultOrigin result_origin )
            : content( std::move( result_text ), ContentSource::Tool ), origin( result_origin )
        {
        }

        ToolResult( const char* result_text ) : ToolResult( std::string( result_text ) ) {}

        /// A result with pictures in it. The gate opens each as it does a person's (Messages.md 6).
        ToolResult( Content result ) : content( result.from( ContentSource::Tool ) ) {}

        Content content;

        /// Where this result came from; the tool's own `result_origin` when not set.
        std::optional<ResultOrigin> origin;

        /// The tool ran and the work it was asked for failed, its text saying how: a command that exited with an
        /// error, say. The model reads the text as it is; the call is reported as failed, as one that threw is.
        bool failed{ false };
    };
}
