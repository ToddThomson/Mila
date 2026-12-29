/**
 * @file Conversation.ContentSource.ixx
 * @brief Where a part of a message came from.
 */

export module Dnn.Models.Conversation.ContentSource;

import std;

namespace Mila::Dnn::Conversation
{
    /**
     * @brief Who or what a part of a message came from (Messages.md 2).
     *
     * Only what a person typed is their instruction. What they pasted, dropped or attached was written by somebody else as
     * far as anyone can tell, so it is material to work on (Messages.md 5.1).
     */
    export enum class ContentSource
    {
        /// The person typed it, or a program gave it as its caller's own words.
        Typed,

        Pasted,
        Dropped,
        Attached,

        /// A tool returned it.
        Tool,

        /// The model wrote it: a reply, or the summary a compaction leaves.
        Model,

        /// The program wrote it, on nobody's behalf.
        Program,
    };

    /// Whether the person brought it from outside the conversation without writing it there.
    export constexpr bool broughtFromOutside( ContentSource source ) noexcept
    {
        return source == ContentSource::Pasted || source == ContentSource::Dropped || source == ContentSource::Attached;
    }
}
