/**
 * @file Conversation.ImageContent.ixx
 * @brief A picture as a message holds it: the file, and what a prompt is measured with.
 */

export module Dnn.Models.Conversation.ImageContent;

import std;
import Dnn.TensorTypes;

namespace Mila::Dnn::Conversation
{
    /**
     * @brief The file of a picture, shared and never copied, and its size once turned upright.
     *
     * Each model resizes a picture in its own way, so the message keeps the file and not the pixels one model read. The
     * width and height give the positions of a prompt it takes, so a prompt is measured without decoding anything.
     */
    export struct ImageContent
    {
        enum class Format
        {
            Png,
            Jpeg,
            WebP,
            Heic,
        };

        std::shared_ptr<const std::vector<std::uint8_t>> file;
        Format format{ Format::Png };

        /// What the person knows it by, such as receipt.jpg. Empty when it has no name.
        std::string name;

        dim_t width{ 0 };
        dim_t height{ 0 };

        [[nodiscard]] std::span<const std::uint8_t> bytes() const noexcept
        {
            return file ? std::span<const std::uint8_t>( *file ) : std::span<const std::uint8_t>{};
        }

        /// The same file, whatever it is called.
        [[nodiscard]] bool operator==( const ImageContent& other ) const noexcept
        {
            return file == other.file || std::ranges::equal( bytes(), other.bytes() );
        }
    };
}
