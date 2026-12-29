/**
 * @file ImagePatches.ixx
 * @brief A picture resized and cut into the square patches a model reads, one for each position it takes of a prompt.
 *
 * The pixels are those of torch's resize of 8-bit values, which HuggingFace's image processors call: bicubic, antialiased,
 * with 16-bit fixed-point weights, across and then down.
 */

export module Dnn.ImagePatches;

import std;
import Dnn.TensorTypes;
import Dnn.DecodedImage;
import Dnn.PreparedImage;

namespace Mila::Dnn
{
    /// The patches across a picture and down it.
    export struct ImageGrid
    {
        dim_t columns;
        dim_t rows;

        [[nodiscard]] dim_t tokens() const noexcept
        {
            return columns * rows;
        }

        [[nodiscard]] bool operator==( const ImageGrid& other ) const noexcept = default;
    };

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

    /// The picture resized to @p grid patches of @p patch_side pixels a side, whatever its own shape, and cut into them.
    export inline PreparedImage resizedToPatches( const DecodedImage& image, const ImageGrid& grid, dim_t patch_side )
    {
        const dim_t width = grid.columns * patch_side;
        const dim_t height = grid.rows * patch_side;
        const std::vector<std::uint8_t> resized = detail::resizeRgb( image.pixels(), image.width(), image.height(), width, height );

        std::vector<std::uint8_t> patches;
        patches.reserve( resized.size() );

        const std::size_t line = static_cast<std::size_t>( width * 3 );
        const std::size_t patch_line = static_cast<std::size_t>( patch_side * 3 );

        for ( dim_t row = 0; row < grid.rows; ++row )
        {
            for ( dim_t column = 0; column < grid.columns; ++column )
            {
                for ( dim_t y = 0; y < patch_side; ++y )
                {
                    const auto begin = resized.begin() + static_cast<std::ptrdiff_t>(
                        static_cast<std::size_t>( row * patch_side + y ) * line + static_cast<std::size_t>( column ) * patch_line );
                    patches.insert( patches.end(), begin, begin + static_cast<std::ptrdiff_t>( patch_line ) );
                }
            }
        }

        return PreparedImage( grid.columns, grid.rows, std::move( patches ) );
    }
}
