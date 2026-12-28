/**
 * @file VisionRotaryLayout.ixx
 * @brief Which channels of a vision tower's attention head turn together.
 */

export module Dnn.Components.VisionRotaryLayout;

namespace Mila::Dnn
{
    /**
     * @brief How a head's channels pair for a rotary embedding over two axes. In both, the first half of the pairs turns
     *        by the position's first axis and the second half by its second, over the same frequencies.
     *
     * Both rotate every channel, so the wrong one gives plausible values.
     */
    export enum class VisionRotaryLayout
    {
        /// Channel i pairs with i + head_dim / 4 inside each half of the head, a half an axis. Gemma 4.
        EachHalf,

        /// Channel i pairs with i + head_dim / 2 across the head. Qwen 4.
        WholeHead
    };
}
