/**
 * @file Qwen4.RotaryPositions.ixx
 * @brief The positions the rotary embedding of Qwen 4's decoder turns a prompt's tokens by when it holds images.
 */

export module Dnn.Components.Qwen4RotaryPositions;

import std;
import Dnn.PlacedImage;
import Dnn.TensorTypes;
import Compute.RotaryPosition;

namespace Mila::Dnn
{
    /**
     * @brief Each cache row's position up to the end of a prompt's last image, and what every later row adds to its index.
     *
     * A token of text stands one past the furthest position before it, alike for all three axes. An image's tokens share
     * its place as their time and count their rows and columns from it, so an image takes as many positions as its longer
     * side has tokens (Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md 2.1).
     */
    export struct Qwen4RotaryPositions
    {
        std::vector<Compute::RotaryPosition> rows;
        dim_t shift{ 0 };

        /// The positions of a prompt with @p images, in the order they lie in it; without one, every row's is its index.
        static Qwen4RotaryPositions around( std::span<const PlacedImage> images )
        {
            Qwen4RotaryPositions positions;

            if ( images.empty() )
                return positions;

            positions.rows.reserve( static_cast<std::size_t>( images.back().end() ) );

            dim_t next = 0;

            for ( const PlacedImage& placed : images )
            {
                while ( std::ssize( positions.rows ) < placed.position )
                {
                    positions.rows.push_back( { next, next, next } );
                    ++next;
                }

                const dim_t columns = placed.image.columns();

                for ( dim_t token = 0; token < placed.image.tokens(); ++token )
                    positions.rows.push_back( { next, next + token / columns, next + token % columns } );

                next += std::max( placed.image.rows(), columns );
            }

            positions.shift = next - std::ssize( positions.rows );

            return positions;
        }
    };
}
