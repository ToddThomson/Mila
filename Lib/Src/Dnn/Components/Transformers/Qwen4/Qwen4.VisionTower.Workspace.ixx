/**
 * @file Qwen4.VisionTower.Workspace.ixx
 * @brief The one block of memory a Qwen 4 vision tower computes in.
 */

export module Dnn.Components.Qwen4VisionTowerWorkspace;

import std;
import Dnn.Tensor;
import Dnn.TensorTypes;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeTraits;
import Dnn.Components.Qwen4VisionTowerConfig;
import Compute.DeviceType;
import Compute.DeviceTypeTraits;

namespace Mila::Dnn
{
    using namespace Mila::Dnn::Compute;

    /**
     * @brief Views of one block, which the patch embedding, every layer and the merger compute in, one after the other.
     *
     * Two values whose lives do not meet share a place. A comment by each slot names what it holds, in the order it is
     * written. The block may be any tensor of elements() values, so it can be memory something else computes in while no
     * image is read.
     */
    export template<DeviceType TDeviceType, TensorDataType TPrecision>
        requires PrecisionSupportedOnDevice<TPrecision, TDeviceType>
    struct Qwen4VisionTowerWorkspace
    {
        using MR = typename DeviceTypeTraits<TDeviceType>::memory_resource;
        using TensorType = Tensor<TPrecision, MR>;
        using Slot = std::shared_ptr<TensorType>;

        Slot stream;    // the residual stream, for the whole tower
        Slot pixels;    // the image's patches, before the first layer: over first and what follows it
        Slot vectors;   // the patches' position vectors, before the first layer: after pixels
        Slot first;     // the normed stream, what attention gives, then the feed-forward's in and out; the merger's normed patches
        Slot second;    // the queries, then the attention's output projected
        Slot third;     // the keys
        Slot fourth;    // the values
        Slot hidden;    // the feed-forward's hidden values, over second, third and fourth
        Slot merged;    // the merger's hidden values, over second
        Slot soft_tokens; // the tower's output, over first, whose patches the merger has read by then

        /// The most patches the feed-forward takes at once, half the image's. It treats each patch alone, and taken in parts its
        /// wide projection fits where attention's queries, keys and values were.
        static dim_t feedForwardPatches( dim_t patches )
        {
            return ( patches + 1 ) / 2;
        }

        /// Values the block must hold for an image of this many patches.
        static dim_t elements( const Qwen4VisionTowerConfig& config, dim_t patches )
        {
            const dim_t width = config.getEmbeddingDim();

            return width * patches + std::max( ( config.getPatchDim() + width ) * patches,
                width * patches + std::max( 3 * width * patches, config.getHiddenDimension() * feedForwardPatches( patches ) ) );
        }

        /// @throws std::invalid_argument When the block is smaller than elements().
        static Qwen4VisionTowerWorkspace over( const TensorType& block, const Qwen4VisionTowerConfig& config, dim_t patches )
        {
            if ( block.size() < elements( config, patches ) )
            {
                throw std::invalid_argument( std::format(
                    "Qwen4VisionTowerWorkspace: {} patches need {} values, and the block holds {}",
                    patches, elements( config, patches ), block.size() ) );
            }

            const dim_t width = config.getEmbeddingDim();
            const dim_t patch = config.getPatchDim();
            const dim_t group = config.getPatchesPerToken();
            const auto slot = [&]( dim_t rows, dim_t slot_width, dim_t offset )
                {
                    return std::make_shared<TensorType>( block.view( shape_t{ 1, rows, slot_width }, offset ) );
                };

            return {
                .stream = slot( patches, width, 0 ),
                .pixels = slot( patches, patch, width * patches ),
                .vectors = slot( patches, width, ( width + patch ) * patches ),
                .first = slot( patches, width, width * patches ),
                .second = slot( patches, width, 2 * width * patches ),
                .third = slot( patches, width, 3 * width * patches ),
                .fourth = slot( patches, width, 4 * width * patches ),
                .hidden = slot( feedForwardPatches( patches ), config.getHiddenDimension(), 2 * width * patches ),
                .merged = slot( patches / group, group * width, 2 * width * patches ),
                .soft_tokens = slot( patches / group, config.getModelDim(), width * patches ) };
        }
    };
}
