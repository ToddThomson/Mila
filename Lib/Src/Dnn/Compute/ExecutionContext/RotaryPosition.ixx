/**
 * @file RotaryPosition.ixx
 * @brief A token's position for a rotary embedding that turns some channels by an image's rows and some by its columns.
 */

export module Compute.RotaryPosition;

import std;
import Dnn.TensorTypes;

namespace Mila::Dnn::Compute
{
    /// Three positions that are one for text. An image's tokens share a time and differ in row and column.
    export struct RotaryPosition
    {
        dim_t time;
        dim_t row;
        dim_t column;

        [[nodiscard]] bool operator==( const RotaryPosition& ) const noexcept = default;
    };
}
