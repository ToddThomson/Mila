/**
 * @file ImageDecoder.ixx
 * @brief A picture's file opened for a message, and its pixels for a model (Messages.md 4).
 */

export module Agents.ImageDecoder;

import std;
import Dnn.TensorTypes;
import Dnn.DecodedImage;
import Dnn.Models.Conversation.ImageContent;

namespace Mila::Agents
{
    using Mila::Dnn::Conversation::ImageContent;

    /// The most pixels a picture may have: 256 MiB of red, green and blue.
    export inline constexpr Mila::Dnn::dim_t kMaximumImagePixels = 89'478'485;

    /// The largest file opened, read before its size is known to be a picture's.
    export inline constexpr std::uintmax_t kMaximumImageFileBytes = std::uintmax_t{ 256 } << 20;

    /**
     * @brief A picture for a message: PNG or JPEG, and WebP or HEIC where the system reads them.
     *
     * Its format is read from its first bytes and never from its name, its size is checked before it is unpacked, and it is
     * decoded once to know that it can be.
     *
     * @param file The picture's file.
     * @param name What the person knows it by, where that is not the file's own name; may be empty.
     * @throws std::runtime_error in words for the person when the file cannot be read, is no picture Mila opens, is damaged,
     *         or is larger than the limits above.
     */
    export [[nodiscard]] ImageContent openImage( const std::filesystem::path& file, std::optional<std::string> name = std::nullopt );

    /**
     * @brief openImage, of a file already in memory.
     *
     * @param file The file's bytes.
     * @param name What the person knows it by; may be empty.
     */
    export [[nodiscard]] ImageContent openImage( std::shared_ptr<const std::vector<std::uint8_t>> file, std::string name );

    /**
     * @brief The picture's pixels, upright, as HuggingFace's loader gives them to a model: the values the file stores, whatever
     *        color profile it carries, without its transparency.
     *
     * @param image A picture openImage gave.
     * @throws std::runtime_error as openImage.
     */
    export [[nodiscard]] Mila::Dnn::DecodedImage decodeImage( const ImageContent& image );

    /// The width and height a decoder reports, as it gives the pixels.
    struct StoredSize
    {
        Mila::Dnn::dim_t width;
        Mila::Dnn::dim_t height;

        /// The turn a HEIC's pixels still need, as orientationOf numbers it: macOS leaves it, and Windows has made it already.
        int heic_turn{ 1 };
    };

    /// A print color's cyan, magenta, yellow and black as red, green and blue, by the formula of HuggingFace's loader.
    void convertInks( const std::uint8_t* inks, std::uint8_t* colors ) noexcept;

    // The system's decoder, in one of three implementation units that CMake chooses between. Each throws std::runtime_error with
    // the end of a sentence that begins with the picture's name, such as "is damaged, so it cannot be opened".

    StoredSize readStoredSize( std::span<const std::uint8_t> file, ImageContent::Format format );

    /// Red, green and blue of each pixel in the file's own order, `size` having been checked.
    std::vector<std::uint8_t> decodeStored( std::span<const std::uint8_t> file, ImageContent::Format format, const StoredSize& size );
}
