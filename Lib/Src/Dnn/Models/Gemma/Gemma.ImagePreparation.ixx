/**
 * @file Gemma.ImagePreparation.ixx
 * @brief A picture resized and cut into the patches Gemma 4 12B reads (Gemma4Modality.md 2).
 *
 * The size is that of HuggingFace's Gemma4UnifiedImageProcessor, and the pixels those of the torch resize it calls:
 * bicubic, antialiased, on 8-bit values with 16-bit fixed-point weights, across and then down.
 */

export module Dnn.Models.GemmaImagePreparation;

import std;
import Dnn.TensorTypes;
import Dnn.DecodedImage;
import Dnn.PreparedImage;

namespace Mila::Dnn::Gemma
{
    /// The side of a patch in pixels: three of the model's 16-pixel patches, merged.
    export inline constexpr dim_t kImagePatchSide = 48;

    /// The most patches a picture is cut into, which is the most positions of a prompt it takes.
    export inline constexpr dim_t kMaximumImageTokens = 280;

    /// The patches across a picture and down it.
    export struct ImageGrid
    {
        dim_t columns;
        dim_t rows;

        [[nodiscard]] dim_t tokens() const noexcept
        {
            return columns * rows;
        }
    };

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

    namespace detail
    {
        /// What one output position takes of the input along an axis: values from `first`, weighted.
        struct ResizeWindow
        {
            std::size_t first;
            std::vector<std::int32_t> weights;
        };

        struct ResizeAxis
        {
            std::vector<ResizeWindow> windows;

            /// The weights' fractional bits.
            int precision{ 0 };
        };

        inline double bicubic( double x ) noexcept
        {
            constexpr double a = -0.5;
            x = std::abs( x );

            if ( x < 1.0 )
            {
                return ( ( a + 2.0 ) * x - ( a + 3.0 ) ) * x * x + 1.0;
            }

            if ( x < 2.0 )
            {
                return ( ( ( x - 5.0 ) * x + 8.0 ) * x - 4.0 ) * a;
            }

            return 0.0;
        }

        /// Each output position's window, wide enough to average the input it stands for, in the widest fixed point that
        /// holds the largest weight in 16 bits.
        inline ResizeAxis resizeAxis( dim_t from, dim_t to )
        {
            const double scale = static_cast<double>( from ) / static_cast<double>( to );
            const double widened = std::max( scale, 1.0 );
            const double support = 2.0 * widened;

            std::vector<std::vector<double>> weights;
            ResizeAxis axis;
            double largest = 0.0;

            for ( dim_t position = 0; position < to; ++position )
            {
                const double centre = scale * ( static_cast<double>( position ) + 0.5 );
                const dim_t first = std::max<dim_t>( static_cast<dim_t>( centre - support + 0.5 ), 0 );
                const dim_t end = std::min<dim_t>( static_cast<dim_t>( centre + support + 0.5 ), from );

                std::vector<double> window;
                double total = 0.0;

                for ( dim_t source = first; source < end; ++source )
                {
                    window.push_back( bicubic( ( static_cast<double>( source ) - centre + 0.5 ) / widened ) );
                    total += window.back();
                }

                for ( double& weight : window )
                {
                    weight /= total;
                    largest = std::max( largest, weight );
                }

                axis.windows.push_back( { static_cast<std::size_t>( first ), {} } );
                weights.push_back( std::move( window ) );
            }

            while ( axis.precision < 22 && static_cast<int>( 0.5 + largest * ( 1 << ( axis.precision + 1 ) ) ) < ( 1 << 15 ) )
            {
                ++axis.precision;
            }

            for ( std::size_t position = 0; position < weights.size(); ++position )
            {
                for ( const double weight : weights[ position ] )
                {
                    const double fixed = weight * ( 1 << axis.precision );
                    axis.windows[ position ].weights.push_back( static_cast<std::int32_t>( fixed < 0 ? fixed - 0.5 : fixed + 0.5 ) );
                }
            }

            return axis;
        }

        inline std::uint8_t fromFixed( std::int32_t sum, int precision ) noexcept
        {
            return static_cast<std::uint8_t>( std::clamp( ( sum + ( 1 << ( precision - 1 ) ) ) >> precision, 0, 255 ) );
        }

        /// RGB pixels of width x height made to_width x to_height.
        inline std::vector<std::uint8_t> resizeRgb(
            std::span<const std::uint8_t> pixels, dim_t width, dim_t height, dim_t to_width, dim_t to_height )
        {
            const auto extent = []( dim_t count ) { return static_cast<std::size_t>( count ); };

            std::vector<std::uint8_t> across;

            if ( to_width != width )
            {
                const ResizeAxis axis = resizeAxis( width, to_width );
                across.resize( extent( to_width * height * 3 ) );
                std::uint8_t* out = across.data();

                for ( dim_t row = 0; row < height; ++row )
                {
                    const std::uint8_t* line = pixels.data() + extent( row * width * 3 );

                    for ( const ResizeWindow& window : axis.windows )
                    {
                        const std::uint8_t* in = line + window.first * 3;
                        std::int32_t red = 0;
                        std::int32_t green = 0;
                        std::int32_t blue = 0;

                        for ( const std::int32_t weight : window.weights )
                        {
                            red += weight * in[ 0 ];
                            green += weight * in[ 1 ];
                            blue += weight * in[ 2 ];
                            in += 3;
                        }

                        *out++ = fromFixed( red, axis.precision );
                        *out++ = fromFixed( green, axis.precision );
                        *out++ = fromFixed( blue, axis.precision );
                    }
                }
            } else {
                across.assign( pixels.begin(), pixels.end() );
            }

            if ( to_height == height )
            {
                return across;
            }

            const ResizeAxis axis = resizeAxis( height, to_height );
            const std::size_t line = extent( to_width * 3 );
            std::vector<std::uint8_t> down;
            down.reserve( line * extent( to_height ) );
            std::vector<std::int32_t> sums( line );

            for ( const ResizeWindow& window : axis.windows )
            {
                std::ranges::fill( sums, 0 );

                for ( std::size_t offset = 0; offset < window.weights.size(); ++offset )
                {
                    const std::uint8_t* in = across.data() + ( window.first + offset ) * line;
                    const std::int32_t weight = window.weights[ offset ];

                    for ( std::size_t value = 0; value < line; ++value )
                    {
                        sums[ value ] += weight * in[ value ];
                    }
                }

                for ( const std::int32_t sum : sums )
                {
                    down.push_back( fromFixed( sum, axis.precision ) );
                }
            }

            return down;
        }
    }

    /// A picture as Gemma 4 12B reads it: resized to its imageGrid and cut into patches.
    export inline PreparedImage prepareImage( const DecodedImage& image )
    {
        const ImageGrid grid = imageGrid( image.width(), image.height() );
        const dim_t width = grid.columns * kImagePatchSide;
        const dim_t height = grid.rows * kImagePatchSide;
        const std::vector<std::uint8_t> resized = detail::resizeRgb( image.pixels(), image.width(), image.height(), width, height );

        std::vector<std::uint8_t> patches;
        patches.reserve( resized.size() );

        const std::size_t line = static_cast<std::size_t>( width * 3 );
        const std::size_t patch_line = static_cast<std::size_t>( kImagePatchSide * 3 );

        for ( dim_t row = 0; row < grid.rows; ++row )
        {
            for ( dim_t column = 0; column < grid.columns; ++column )
            {
                for ( dim_t y = 0; y < kImagePatchSide; ++y )
                {
                    const auto begin = resized.begin() + static_cast<std::ptrdiff_t>(
                        static_cast<std::size_t>( row * kImagePatchSide + y ) * line + static_cast<std::size_t>( column ) * patch_line );
                    patches.insert( patches.end(), begin, begin + static_cast<std::ptrdiff_t>( patch_line ) );
                }
            }
        }

        return PreparedImage( grid.columns, grid.rows, std::move( patches ) );
    }
}
