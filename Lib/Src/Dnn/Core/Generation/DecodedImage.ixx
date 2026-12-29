/**
 * @file DecodedImage.ixx
 * @brief The pixels of one picture, as a decoder gives them and a model's resize takes them.
 */

export module Dnn.DecodedImage;

import std;
import Dnn.TensorTypes;

namespace Mila::Dnn
{
    /**
     * @brief A picture turned upright: 8-bit red, green and blue for each pixel, left to right and then down (Messages.md 4).
     */
    export class DecodedImage
    {
    public:

        /// @throws std::invalid_argument When there are no pixels, or their number is not width x height x 3.
        DecodedImage( dim_t width, dim_t height, std::vector<std::uint8_t> pixels )
            : width_( width ), height_( height ), pixels_( std::move( pixels ) )
        {
            if ( width < 1 || height < 1 || static_cast<dim_t>( pixels_.size() ) != width * height * 3 )
            {
                throw std::invalid_argument( std::format(
                    "DecodedImage: {} values are not {} x {} pixels of three", pixels_.size(), width, height ) );
            }
        }

        [[nodiscard]] dim_t width() const noexcept
        {
            return width_;
        }

        [[nodiscard]] dim_t height() const noexcept
        {
            return height_;
        }

        [[nodiscard]] std::span<const std::uint8_t> pixels() const noexcept
        {
            return pixels_;
        }

    private:
        dim_t width_;
        dim_t height_;
        std::vector<std::uint8_t> pixels_;
    };
}
