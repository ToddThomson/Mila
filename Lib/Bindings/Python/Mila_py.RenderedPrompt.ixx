/**
 * @file Mila_py.RenderedPrompt.ixx
 * @brief A prompt as the binding hands it over, with a std-only surface.
 */

export module Mila.Bindings.RenderedPrompt;

import std;

namespace Mila::Bindings
{
    /// Text a template rendered, which of it is the template's own, and whether the reply begins in the reasoning channel.
    export struct RenderedPrompt
    {
        std::string text;

        /// The text's segments in order, each as Data::TextSegment's {length, special_tokens, joined}.
        std::vector<std::tuple<std::size_t, bool, bool>> segments;

        bool reply_begins_in_reasoning{ false };
    };
}
