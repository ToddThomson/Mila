/**
 * @file Gemma.VisionTower.Workspace.ixx
 * @brief The one block of memory a Gemma vision tower's layers compute in.
 */

export module Dnn.Components.GemmaVisionTowerWorkspace;

import std;
import Dnn.Tensor;
import Dnn.TensorTypes;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeTraits;
import Dnn.Components.GemmaVisionTowerConfig;
import Compute.DeviceType;
import Compute.DeviceTypeTraits;

namespace Mila::Dnn
{
    using namespace Mila::Dnn::Compute;

    /**
     * @brief Views of one block, which every layer of the tower computes in, one after the other.
     *
     * Two values whose lives do not meet share a place: attention's and the feed-forward's slots overlap, and so do some
     * within attention. A comment by each slot names what it holds, in the order a layer writes it. The block may be any
     * tensor of elements() values, so it can be memory something else computes in while no image is read.
     */
    export template<DeviceType TDeviceType, TensorDataType TPrecision>
        requires PrecisionSupportedOnDevice<TPrecision, TDeviceType>
    struct GemmaVisionTowerWorkspace
    {
        using MR = typename DeviceTypeTraits<TDeviceType>::memory_resource;
        using TensorType = Tensor<TPrecision, MR>;
        using Slot = std::shared_ptr<TensorType>;

        Slot stream;    // the residual stream, for the whole tower
        Slot first;     // the normed stream, the normed queries, the attention's output projected, then the feed-forward's in and out
        Slot second;    // the queries, the normed keys, then each half's normed output
        Slot third;     // the keys, then the normed values
        Slot fourth;    // the values, then what attention gives
        Slot gate_up;   // the feed-forward's gate and up projections, over second, third and fourth
        Slot gated;     // the gate times the up projection

        // After the last layer only the stream is read, so what follows it is in the layers' slots, a row for each soft token.
        Slot pooled;        // each token's patches averaged
        Slot pooled_normed;
        Slot soft_tokens;   // the tower's output, in the decoder's width

        /// The most patches the feed-forward takes at once, a quarter of the image's. It treats each patch alone, and taken
        /// in parts its wide projections fit where attention's queries, keys and values were.
        static dim_t feedForwardPatches( dim_t patches )
        {
            return ( patches + 3 ) / 4;
        }

        /// Values the block must hold for an image of this many patches.
        static dim_t elements( const GemmaVisionTowerConfig& config, dim_t patches )
        {
            const dim_t width = config.getEmbeddingDim();

            return 2 * width * patches
                + std::max( { 3 * width * patches, 3 * config.getHiddenDimension() * feedForwardPatches( patches ),
                    width * patches + config.getModelDim() * ( patches / config.getPatchesPerToken() ) } );
        }

        /// @throws std::invalid_argument When the block is smaller than elements().
        static GemmaVisionTowerWorkspace over( const TensorType& block, const GemmaVisionTowerConfig& config, dim_t patches )
        {
            if ( block.size() < elements( config, patches ) )
            {
                throw std::invalid_argument( std::format(
                    "GemmaVisionTowerWorkspace: {} patches need {} values, and the block holds {}",
                    patches, elements( config, patches ), block.size() ) );
            }

            const dim_t width = config.getEmbeddingDim();
            const dim_t hidden = config.getHiddenDimension();
            const dim_t part = feedForwardPatches( patches );
            const dim_t tokens = patches / config.getPatchesPerToken();
            const auto slot = [&]( dim_t rows, dim_t slot_width, dim_t offset )
                {
                    return std::make_shared<TensorType>( block.view( shape_t{ 1, rows, slot_width }, offset ) );
                };

            return {
                .stream = slot( patches, width, 0 ),
                .first = slot( patches, width, width * patches ),
                .second = slot( patches, width, 2 * width * patches ),
                .third = slot( patches, width, 3 * width * patches ),
                .fourth = slot( patches, width, 4 * width * patches ),
                .gate_up = slot( part, 2 * hidden, 2 * width * patches ),
                .gated = slot( part, hidden, 2 * width * patches + 2 * hidden * part ),
                .pooled = slot( tokens, width, width * patches ),
                .pooled_normed = slot( tokens, width, 2 * width * patches ),
                .soft_tokens = slot( tokens, config.getModelDim(), 3 * width * patches ) };
        }
    };
}
