/**
 * @file ImageDetails.ixx
 * @brief What a picture's file holds beside the picture: which way up it is, and the place, time and camera a phone writes.
 */

export module Agents.ImageDetails;

import std;
import Dnn.Models.Conversation.ImageContent;

namespace Mila::Agents
{
    using Mila::Dnn::Conversation::ImageContent;

    /**
     * @brief The turn a picture's file asks for, as Exif numbers it: 1 as stored, 3 upside down, 6 and 8 on its side, 2, 4,
     *        5 and 7 mirrored too.
     *
     * 1 for a HEIC, whose decoder says its turn, and for a file that says nothing that can be read.
     */
    export [[nodiscard]] int orientationOf( std::span<const std::uint8_t> file, ImageContent::Format format );

    /**
     * @brief The picture's file without its details: no place, time, camera, comment, preview or maker's notes (Messages.md 8.3).
     *
     * The picture is not touched, and its color profile and the turn it needs stay. What follows the picture in the file
     * goes too, since a phone puts a video there.
     *
     * @throws std::runtime_error when the details cannot be found, saying so with the picture's name. It never returns a
     *         file that may still hold them.
     */
    export [[nodiscard]] ImageContent withoutDetails( const ImageContent& image );
}
