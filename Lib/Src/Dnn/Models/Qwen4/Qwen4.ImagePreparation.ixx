/**
 * @file Qwen4.ImagePreparation.ixx
 * @brief A picture resized and cut into the squares Qwen 4's vision tower reads (Dnn/Models/Qwen4/Qwen4-MoE.md 2.1).
 *
 * The size is that of HuggingFace's Qwen2VLImageProcessor, which the checkpoint names, with the
 * largest size the deployment's in place of the checkpoint's.
 */

export module Dnn.Models.Qwen4ImagePreparation;

import std;
import Dnn.TensorTypes;
import Dnn.DecodedImage;
import Dnn.PreparedImage;
import Dnn.ImagePatches;

namespace Mila::Dnn::Qwen4
{
    /// The side in pixels of the square a position of the prompt stands for: two by two of the tower's 16-pixel patches.
    export inline constexpr dim_t kImageSquareSide = 32;

    /// The most positions of a prompt a picture of the normal size takes, a 2560 x 1440 screen whole. The checkpoint reads up
    /// to four times as many (Qwen4-MoE.md 2.1).
    export inline constexpr dim_t kNormalImageTokens = 4096;

    /**
     * @brief The grid a picture of this size is resized to: each side to its nearest square, or the whole picture scaled when
     *        that is under 65,536 pixels or over @p maximum_tokens squares.
     *
     * @throws std::invalid_argument When a side is not positive, or one is more than 200 times the other.
     */
    export inline ImageGrid imageGrid( dim_t width, dim_t height, dim_t maximum_tokens )
    {
        if ( width < 1 || height < 1 )
        {
            throw std::invalid_argument( std::format( "Qwen4::imageGrid: a picture of {} x {} has no pixels", width, height ) );
        }

        constexpr double kLongestShape = 200.0;
        constexpr double kFewestPixels = 65536.0;

        const double across = static_cast<double>( width );
        const double down = static_cast<double>( height );
        const double side = static_cast<double>( kImageSquareSide );
        const double most_pixels = static_cast<double>( maximum_tokens * kImageSquareSide * kImageSquareSide );

        if ( std::max( across, down ) / std::min( across, down ) > kLongestShape )
        {
            throw std::invalid_argument( std::format(
                "Qwen4::imageGrid: a picture of {} x {} is too long and thin; one side may be at most 200 times the other", width, height ) );
        }

        // The reference's own arithmetic, in its order, so that a size on an edge rounds the same way: halves to even.
        const double columns = std::nearbyint( across / side );
        const double rows = std::nearbyint( down / side );
        const double pixels = columns * side * rows * side;

        if ( pixels > most_pixels )
        {
            const double shrink = std::sqrt( across * down / most_pixels );
            const auto squares = [&]( double length ) { return std::max<dim_t>( 1, static_cast<dim_t>( std::floor( length / shrink / side ) ) ); };

            return { squares( across ), squares( down ) };
        }

        if ( pixels < kFewestPixels )
        {
            const double grow = std::sqrt( kFewestPixels / ( across * down ) );
            const auto squares = [&]( double length ) { return static_cast<dim_t>( std::ceil( length * grow / side ) ); };

            return { squares( across ), squares( down ) };
        }

        return { static_cast<dim_t>( columns ), static_cast<dim_t>( rows ) };
    }

    /// A picture as Qwen 4 reads it: resized to its imageGrid and cut into squares, at most @p maximum_tokens.
    export inline PreparedImage prepareImage( const DecodedImage& image, dim_t maximum_tokens )
    {
        return resizedToPatches( image, imageGrid( image.width(), image.height(), maximum_tokens ), kImageSquareSide );
    }
}
