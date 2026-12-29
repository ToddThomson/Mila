/**
 * @file ChatPictures.cpp
 * @brief Assistant.ChatPictures' bodies.
 */

module Assistant.ChatPictures;

import std;
import Assistant.StoreFile;

import Mila;

namespace Mila::Assistant
{
    using Mila::Dnn::Conversation::ImageContent;
    using Format = ImageContent::Format;

    namespace
    {
        constexpr std::size_t kHashCharacters = 64;

        constexpr std::array<std::pair<Format, std::string_view>, 4> kExtensions{ { { Format::Png, ".png" }, { Format::Jpeg, ".jpg" },
            { Format::WebP, ".webp" }, { Format::Heic, ".heic" } } };
    }

    ChatPictures::ChatPictures( std::filesystem::path chats )
        : chats_( std::move( chats ) )
    {
    }

    bool ChatPictures::isPictureFile( std::string_view file )
    {
        if ( file.size() <= kHashCharacters )
        {
            return false;
        }

        const bool hash = std::ranges::all_of( file.substr( 0, kHashCharacters ), []( char character )
            {
                return ( character >= '0' && character <= '9' ) || ( character >= 'a' && character <= 'f' );
            } );

        return hash && std::ranges::contains( kExtensions, file.substr( kHashCharacters ), &std::pair<Format, std::string_view>::second );
    }

    std::string ChatPictures::nameOf( const ImageContent& picture )
    {
        std::erase_if( names_, []( const auto& known ) { return known.first.expired(); } );

        for ( const auto& [bytes, name] : names_ )
        {
            if ( bytes.lock() == picture.file )
            {
                return name;
            }
        }

        const auto extension = std::ranges::find( kExtensions, picture.format, &std::pair<Format, std::string_view>::first );
        std::string name = Mila::Distribution::sha256Hex( picture.bytes().data(), picture.bytes().size() );
        name += extension->second;
        names_.emplace_back( picture.file, name );

        return name;
    }

    std::string ChatPictures::keep( const std::string& chat, const ImageContent& picture )
    {
        if ( !isStoreIdentifier( chat ) )
        {
            throw std::runtime_error( std::format( "'{}' is not a conversation id this store gives", chat ) );
        }

        const std::string name = nameOf( picture );
        const std::filesystem::path file = chats_ / chat / name;
        std::error_code missing;

        if ( std::filesystem::file_size( file, missing ) != picture.bytes().size() || missing )
        {
            writeStoreFile( file, std::string_view( reinterpret_cast<const char*>( picture.bytes().data() ), picture.bytes().size() ) );
        }

        return name;
    }

    std::optional<ImageContent> ChatPictures::load( const std::string& chat, const std::string& file, std::string name,
        Mila::Dnn::dim_t width, Mila::Dnn::dim_t height ) const
    {
        if ( !isStoreIdentifier( chat ) || !isPictureFile( file ) || width < 1 || height < 1 )
        {
            return std::nullopt;
        }

        const std::filesystem::path path = chats_ / chat / file;
        std::error_code missing;
        const std::uintmax_t size = std::filesystem::file_size( path, missing );

        if ( missing || size == 0 || size > Mila::Agents::kMaximumImageFileBytes )
        {
            return std::nullopt;
        }

        std::vector<std::uint8_t> bytes( static_cast<std::size_t>( size ) );
        std::ifstream in( path, std::ios::binary );

        if ( !in.read( reinterpret_cast<char*>( bytes.data() ), static_cast<std::streamsize>( bytes.size() ) )
            || Mila::Distribution::sha256Hex( bytes.data(), bytes.size() ) != std::string_view( file ).substr( 0, kHashCharacters ) )
        {
            return std::nullopt;
        }

        const auto format = std::ranges::find( kExtensions, std::string_view( file ).substr( kHashCharacters ),
            &std::pair<Format, std::string_view>::second );

        return ImageContent{ std::make_shared<const std::vector<std::uint8_t>>( std::move( bytes ) ), format->first,
            std::move( name ), width, height };
    }
}
