/**
 * @file ModelState.ixx
 * @brief A model's state for one conversation, copied out of the device so another can use it.
 */

export module Dnn.ModelState;

import std;
import Dnn.ITensor;
import Dnn.TensorTypes;

namespace Mila::Dnn
{
    /**
     * @brief Everything a model needs to go on with a conversation as if it had never stopped: what its caches and
     *        recurrent layers hold, what it keeps for prefix reuse, and its sampling stream
     *        (Specifications/Apps/AssistantMasterSession.md 8.2).
     *
     * Made by LanguageModel::saveState and put back by LanguageModel::restoreState, on the model that made it and only
     * for the life of that model. A program moves it and asks its size; its members are the model's to write and read.
     * Host memory: pinned on CUDA, the host's own on the Mac. Restoring keeps that memory in the state, spent, for the
     * next save of the same conversation to reuse.
     */
    export struct ModelState
    {
        ModelState() = default;

        ModelState( const ModelState& ) = delete;
        ModelState& operator=( const ModelState& ) = delete;
        ModelState( ModelState&& ) noexcept = default;
        ModelState& operator=( ModelState&& ) noexcept = default;

        ~ModelState() = default;

        /// Whether the state holds a conversation to restore: saved and not yet restored.
        [[nodiscard]] bool holdsConversation() const noexcept
        {
            return held;
        }

        /// The host memory the state takes, for the planner's budget and for measuring.
        [[nodiscard]] std::size_t hostBytes() const noexcept
        {
            std::size_t bytes = 0;

            for ( const auto* buffers : { &layers, &saved_position_layers } )
            {
                for ( const auto& buffer : *buffers )
                    bytes += buffer ? buffer->getStorageSize() : 0;
            }

            return bytes;
        }

        /// The model that made the state; restoring it into another is refused.
        const void* owner{ nullptr };

        bool held{ false };

        /// The positions the caches held.
        dim_t cached_length{ 0 };

        /// Each layer's state, in the network's order: a cache's rows, or a recurrent layer's state. Reused by the next
        /// save into this state where it fits.
        std::vector<std::unique_ptr<ITensor>> layers;

        /// The position the network saved for a later rewind (LanguageModelNetwork::savePosition), -1 for none, and
        /// what it kept for it, moved out of the network and back.
        dim_t saved_position{ -1 };
        std::vector<std::unique_ptr<ITensor>> saved_position_layers;

        /// The tokens the caches hold, and the prompt whose end the network saved: the model's prefix-reuse records.
        std::vector<std::int32_t> cached_tokens;
        std::vector<std::int32_t> saved_prompt;

        /// The sampler's random stream, when the model has sampled.
        std::optional<std::mt19937> sampling_stream;
    };
}
