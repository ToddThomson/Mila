/**
 * @file Gemma.ImagePreparation.ixx
 * @brief A picture resized and cut into the patches Gemma 4 12B reads (Gemma4Modality.md 2).
 *
 * The size is that of HuggingFace's Gemma4UnifiedImageProcessor, and the pixels those of the resize it calls (ImagePatches.ixx).
 */

export module Dnn.Models.GemmaImagePreparation;

import std;
import Dnn.TensorTypes;
import Dnn.DecodedImage;
import Dnn.PreparedImage;
import Dnn.ImagePatches;

namespace Mila::Dnn::Gemma
{
    /// The side of a patch in pixels: three of the model's 16-pixel patches, merged.
    export inline constexpr dim_t kImagePatchSide = 48;

    /// The most patches a picture is cut into, which is the most positions of a prompt it takes.
    export inline constexpr dim_t kMaximumImageTokens = 280;

    /**
     * @brief The grid a picture of this size is resized to: the largest of its shape within kMaximumImageTokens.
     *
     * A picture too long and thin for one row at its own shape gets one row or column, of at most kMaximumImageTokens.
     *
     * @throws std::invalid_argument When the width or the height is not positive.
     */
    export inline ImageGrid imageGrid( dim_t width, dim_t height )
    {
        if ( width < 1 || height < 1 )
        {
            throw std::invalid_argument( std::format( "Gemma::imageGrid: a picture of {} x {} has no pixels", width, height ) );
        }

        // The reference's own arithmetic, in its order, so that a shape on an edge rounds the same way.
        const double budget = static_cast<double>( kMaximumImageTokens * kImagePatchSide * kImagePatchSide );
        const double factor = std::sqrt( budget / static_cast<double>( width * height ) );
        const auto patches = [&]( dim_t side )
            {
                return static_cast<dim_t>( std::floor( factor * static_cast<double>( side ) / static_cast<double>( kImagePatchSide ) ) );
            };

        const dim_t columns = patches( width );
        const dim_t rows = patches( height );

        if ( rows == 0 )
        {
            return { std::min( width / height, kMaximumImageTokens ), 1 };
        }

        if ( columns == 0 )
        {
            return { 1, std::min( height / width, kMaximumImageTokens ) };
        }

        return { columns, rows };
    }

    /// A picture as Gemma 4 12B reads it: resized to its imageGrid and cut into patches.
    export inline PreparedImage prepareImage( const DecodedImage& image )
    {
        return resizedToPatches( image, imageGrid( image.width(), image.height() ), kImagePatchSide );
    }
}
