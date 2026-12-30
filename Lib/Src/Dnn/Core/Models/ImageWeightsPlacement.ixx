/**
 * @file ImageWeightsPlacement.ixx
 * @brief Where a deployment keeps the weights a model reads images with.
 */

export module Dnn.ImageWeightsPlacement;

import std;

namespace Mila::Dnn
{
    /**
     * @brief Where the weights of a vision tower wait between images (Specifications/Deployment/Deployment.md 2.2).
     *
     * Either gives the same output. In both the tower computes in memory the decoder has idle until the prompt is read.
     */
    export enum class ImageWeightsPlacement : std::uint8_t
    {
        Device,  ///< In device memory, loaded with the model.
        Host,    ///< In the computer's ordinary memory, a layer at a time on the device while an image is read.
    };

    export constexpr std::string_view imageWeightsPlacementName( ImageWeightsPlacement placement ) noexcept
    {
        return placement == ImageWeightsPlacement::Host ? "host memory" : "device memory";
    }
}
