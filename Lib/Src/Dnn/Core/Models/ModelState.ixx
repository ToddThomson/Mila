/**
 * @file ModelState.ixx
 * @brief A model's state for one conversation, copied out of the device so another can use it.
 */

export module Dnn.ModelState;

import std;
import Dnn.ITensor;
import Dnn.PlacedImage;
import Dnn.SavedPosition;
import Dnn.TensorTypes;

namespace Mila::Dnn
{
    /**
     * @brief Everything a model needs to go on with a conversation as if it had never stopped: what its caches and
     *        recurrent layers hold, what it keeps for prefix reuse, and its sampling stream
     *        (Specifications/Apps/Assistant/AssistantMasterSession.md 8.2).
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

        /// The host memory the state takes, for the planner's budget and for measuring. The pixels of its images are left
        /// out: a copy of an image shares them with the program that gave it.
        [[nodiscard]] std::size_t hostBytes() const noexcept
        {
            std::size_t bytes = 0;

            const auto count = [&]( const std::vector<std::unique_ptr<ITensor>>& buffers )
            {
                for ( const auto& buffer : buffers )
                    bytes += buffer ? buffer->getStorageSize() : 0;
            };

            count( layers );

            for ( const auto& buffers : saved_position_layers )
                count( buffers );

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

        /// The positions the network saved for a later rewind (LanguageModelNetwork::savePosition), -1 for none, and
        /// what it kept for each, moved out of the network and back. Indexed by SavedPosition.
        std::array<dim_t, kSavedPositions.size()> saved_positions{ -1, -1 };
        std::array<std::vector<std::unique_ptr<ITensor>>, kSavedPositions.size()> saved_position_layers;

        /// The tokens the caches hold, the prompt whose end the network saved, and the shared prefix it saved: the
        /// model's prefix-reuse records.
        std::vector<std::int32_t> cached_tokens;
        std::vector<std::int32_t> saved_prompt;
        std::vector<std::int32_t> shared_prefix;

        /// The images among the tokens the caches hold.
        std::vector<PlacedImage> cached_images;

        /// The sampler's random stream, when the model has sampled.
        std::optional<std::mt19937> sampling_stream;
    };
}
