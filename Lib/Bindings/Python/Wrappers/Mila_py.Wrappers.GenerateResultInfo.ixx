/**
 * @file Mila_py.Wrappers.GenerateResultInfo.ixx
 * @brief The library's GenerateResult as a std-only value.
 */

export module Mila.Bindings:GenerateResultInfo;

import std;

namespace Mila::Bindings
{
    /// The library's fields under their own names, with the status in its to_string() spelling.
    export struct GenerateResultInfo
    {
        std::string status; ///< "stop", "length", "context_limit" or "cancelled".
        std::int64_t reused_prompt_tokens{ 0 };
    };
}
