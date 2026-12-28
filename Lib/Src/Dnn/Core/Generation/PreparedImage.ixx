/**
 * @file PreparedImage.ixx
 * @brief One image, resized and cut into the patches a model reads.
 */

export module Dnn.PreparedImage;

import std;
import Dnn.TensorTypes;

namespace Mila::Dnn
{
    /**
     * @brief The patches of one image, each of which takes one position of the prompt (Gemma4Modality.md 2).
     *
     * The patches are in reading order, left to right and then down, and each holds its pixels in the same order, red,
     * green and blue together. A copy shares the pixels, so an image is kept with a conversation at no cost beyond its
     * first. Two images are equal when their pixels are, which is what decides whether a cached one is reused.
     */
    export class PreparedImage
    {
    public:

        /**
         * @param columns Patches across the image.
         * @param rows    Patches down it.
         * @param pixels  The patches' 8-bit values, the same number for each patch.
         * @throws std::invalid_argument When the grid is empty or the pixels do not divide among its patches.
         */
        PreparedImage( dim_t columns, dim_t rows, std::vector<std::uint8_t> pixels )
            : columns_( columns ), rows_( rows )
        {
            if ( columns < 1 || rows < 1 || pixels.empty() || static_cast<dim_t>( pixels.size() ) % ( columns * rows ) != 0 )
            {
                throw std::invalid_argument( std::format(
                    "PreparedImage: {} values do not make {} x {} patches", pixels.size(), columns, rows ) );
            }

            pixels_ = std::make_shared<const std::vector<std::uint8_t>>( std::move( pixels ) );
        }

        [[nodiscard]] dim_t columns() const noexcept
        {
            return columns_;
        }

        [[nodiscard]] dim_t rows() const noexcept
        {
            return rows_;
        }

        /// The positions of the prompt the image takes, one a patch.
        [[nodiscard]] dim_t tokens() const noexcept
        {
            return columns_ * rows_;
        }

        /// The values of one patch.
        [[nodiscard]] dim_t patchSize() const noexcept
        {
            return static_cast<dim_t>( pixels_->size() ) / tokens();
        }

        [[nodiscard]] std::span<const std::uint8_t> pixels() const noexcept
        {
            return *pixels_;
        }

        [[nodiscard]] bool operator==( const PreparedImage& other ) const noexcept
        {
            return columns_ == other.columns_ && rows_ == other.rows_
                && ( pixels_ == other.pixels_ || *pixels_ == *other.pixels_ );
        }

    private:
        dim_t columns_;
        dim_t rows_;
        std::shared_ptr<const std::vector<std::uint8_t>> pixels_;
    };
}
