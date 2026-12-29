/**
 * @file PlacedImage.ixx
 * @brief Where an image's tokens lie in a prompt, and the places a prefill and a cached prefix may stop around them.
 */

export module Dnn.PlacedImage;

import std;
export import Dnn.PreparedImage;
import Dnn.TensorTypes;

namespace Mila::Dnn
{
    /**
     * @brief An image and the prompt position of its first token.
     *
     * Where a family's image tokens attend each other in both directions, as Gemma's do, they are prefilled in one chunk,
     * and a cache that holds some of them holds none a later prompt can use (Gemma4Modality.md 5.4): prefillChunkEnd() and
     * outsideImages() keep to that. Where they attend causally, as Qwen 4's do, an image may be cut as text may, and neither
     * is needed. Each function takes a prompt's images in the order they lie in it.
     */
    export struct PlacedImage
    {
        dim_t position;
        PreparedImage image;

        /// The position after the image's last token.
        [[nodiscard]] dim_t end() const noexcept
        {
            return position + image.tokens();
        }

        [[nodiscard]] bool operator==( const PlacedImage& other ) const noexcept = default;
    };

    /**
     * @brief Match each run of a prompt's image tokens to its image, in order.
     *
     * @param prompt      The prompt, each image's token repeated once for each of its patches.
     * @param image_token The token an image's positions hold.
     * @param images      The images, in the order the prompt has them.
     * @throws std::invalid_argument When the runs and the images differ in number, or a run in length from its image.
     */
    export std::vector<PlacedImage> placeImages(
        std::span<const std::int32_t> prompt, std::int32_t image_token, std::span<const PreparedImage> images )
    {
        std::vector<PlacedImage> placed;
        auto next = std::ranges::find( prompt, image_token );

        while ( next != prompt.end() )
        {
            const auto after = std::find_if( next, prompt.end(), [&]( std::int32_t token ) { return token != image_token; } );
            const dim_t position = static_cast<dim_t>( next - prompt.begin() );
            const dim_t length = static_cast<dim_t>( after - next );

            if ( placed.size() == images.size() )
            {
                throw std::invalid_argument( std::format(
                    "placeImages: the prompt has image tokens at position {} and no image for them; {} were given",
                    position, images.size() ) );
            }

            const PreparedImage& image = images[ placed.size() ];

            if ( image.tokens() != length )
            {
                throw std::invalid_argument( std::format(
                    "placeImages: the prompt has {} image tokens at position {}, and its image takes {}",
                    length, position, image.tokens() ) );
            }

            placed.push_back( PlacedImage{ position, image } );
            next = std::find( after, prompt.end(), image_token );
        }

        if ( placed.size() != images.size() )
        {
            throw std::invalid_argument( std::format(
                "placeImages: {} images were given and the prompt has tokens for {}", images.size(), placed.size() ) );
        }

        return placed;
    }

    /**
     * @brief Where the prefill chunk that starts at `from` ends: `chunk` positions on, or at the end of the prompt, or
     *        before the first image that would be cut. For images that are read whole.
     *
     * An image past the end of the prompt is passed over, so a prompt's own images serve a prefill of its beginning.
     *
     * @throws std::invalid_argument When the chunk starts inside an image, the prompt ends inside one, or an image takes
     *                               more positions than a chunk has.
     */
    export dim_t prefillChunkEnd( dim_t from, dim_t chunk, dim_t length, std::span<const PlacedImage> images )
    {
        const dim_t end = std::min( from + chunk, length );

        for ( const PlacedImage& placed : images )
        {
            if ( placed.end() <= from )
                continue;

            if ( placed.position >= end )
                break;

            if ( placed.position < from || placed.end() > length )
            {
                throw std::invalid_argument( std::format(
                    "prefillChunkEnd: positions [{}, {}) of the prompt cut the image at [{}, {})",
                    from, length, placed.position, placed.end() ) );
            }

            if ( placed.end() <= end )
                continue;

            if ( placed.position == from )
            {
                throw std::invalid_argument( std::format(
                    "prefillChunkEnd: an image of {} tokens does not fit a prefill chunk of {}", placed.image.tokens(), chunk ) );
            }

            return placed.position;
        }

        return end;
    }

    /// The furthest position up to `position` that lies inside no image: `position`, or the start of the image it is in.
    export dim_t outsideImages( dim_t position, std::span<const PlacedImage> images ) noexcept
    {
        for ( const PlacedImage& placed : images )
        {
            if ( placed.position < position && position < placed.end() )
                return placed.position;
        }

        return position;
    }

    /**
     * @brief How much of a prefix whose tokens a prompt shares with the caches it shares in images too: all of it, or up
     *        to the first image the caches do not hold at the same place.
     *
     * Every image's tokens are alike, so equal tokens do not say the images are.
     *
     * @param shared The leading tokens the prompt and the caches have in common.
     * @param images The prompt's images.
     * @param cached The images the caches hold.
     */
    export dim_t sharedWithImages( dim_t shared, std::span<const PlacedImage> images, std::span<const PlacedImage> cached ) noexcept
    {
        for ( std::size_t i = 0; i < images.size() && images[ i ].position < shared; ++i )
        {
            if ( i >= cached.size() || !( images[ i ] == cached[ i ] ) )
                return images[ i ].position;
        }

        return shared;
    }
}
