/**
 * @file ExposureSource.ixx
 * @brief One thing from outside the program that exposed a conversation: a call's result, or what the person brought.
 */

export module Agents.ExposureSource;

import std;
import Dnn.Models.Conversation.Content;

namespace Mila::Agents
{
    /**
     * @brief What a conversation read from outside, and when (ToolCalling.md 3.3, *What a result may cause*).
     *
     * A tool's result, or a part of a message the person pasted, dropped or attached (Messages.md 5.1).
     */
    export struct ExposureSource
    {
        /// The tool whose result it was; empty for what the person brought.
        std::string tool;

        /// The call's arguments as the model wrote them; empty when the conversation was reopened without them.
        std::string arguments;

        /// When the call ran; empty when the conversation was reopened without it.
        std::optional<std::chrono::system_clock::time_point> when;

        /// How the person brought it, where they did and no tool.
        std::optional<Mila::Dnn::Conversation::ContentSource> brought;

        /// Of what the person brought: whether it was a picture, and the file's name where it had one.
        bool picture{ false };
        std::string name;

        bool operator==( const ExposureSource& ) const = default;
    };

    /// Each part of a message that the person brought from outside, in order; none for one they typed.
    export inline std::vector<ExposureSource> exposureOf(
        const Mila::Dnn::Conversation::Content& message, std::optional<std::chrono::system_clock::time_point> when )
    {
        using Mila::Dnn::Conversation::Content;

        std::vector<ExposureSource> sources;

        for ( const Content::Part& part : message.parts() )
        {
            const auto source = std::visit( []( const auto& held ) { return held.source; }, part );

            if ( !broughtFromOutside( source ) )
            {
                continue;
            }

            const Content::Image* image = std::get_if<Content::Image>( &part );
            sources.push_back( ExposureSource{ {}, {}, when, source, image != nullptr, image != nullptr ? image->image.name : std::string{} } );
        }

        return sources;
    }
}
