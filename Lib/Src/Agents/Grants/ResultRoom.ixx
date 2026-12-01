/**
 * @file ResultRoom.ixx
 * @brief How much of the context one tool call's result may take, and how a text is counted against it.
 */

export module Agents.ResultRoom;

import std;
import Dnn.TensorTypes;

namespace Mila::Agents
{
    /**
     * @brief The room one call's result has: what the next prompt leaves once the reply has its own, and no more than
     *        the tool or the response allows a result.
     *
     * A tool that returns a part of something, and says where to read on, ends its part within this room, so the agent
     * never cuts the part and with it the words that say where to read on. A result over the room is still cut.
     */
    export struct ResultRoom
    {
        /// The most tokens of the result the model can read now; zero when the context has none left for it.
        Mila::Dnn::dim_t tokens{ 0 };

        /// How many tokens a text is, counted by the model's own tokenizer.
        std::function<Mila::Dnn::dim_t( std::string_view )> count;
    };
}
