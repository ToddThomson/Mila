/**
 * @file ImageDecoder.Absent.cpp
 * @brief The decoder of a system this build has none for: every picture is refused.
 */

module Agents.ImageDecoder;

import std;

namespace Mila::Agents
{
    using Mila::Dnn::Conversation::ImageContent;
    StoredSize readStoredSize( std::span<const std::uint8_t>, ImageContent::Format )
    {
        throw std::runtime_error( "cannot be opened, because this build of Mila has no picture decoder for this system" );
    }

    std::vector<std::uint8_t> decodeStored( std::span<const std::uint8_t>, ImageContent::Format, const StoredSize& )
    {
        throw std::runtime_error( "cannot be opened, because this build of Mila has no picture decoder for this system" );
    }
}
