/**
 * @file AttachedPictures.cpp
 * @brief Assistant.AttachedPictures' bodies.
 */

module Assistant.AttachedPictures;

import std;
import Assistant.FilePlace;

import Mila;

namespace Mila::Assistant
{
    using Mila::Dnn::Conversation::Content;
    using Mila::Dnn::Conversation::ContentSource;

    std::expected<Mila::Dnn::Conversation::ImageContent, std::string> AttachedPictures::attach( const std::string& id,
        const std::filesystem::path& file, std::string name, ContentSource source )
    {
        if ( const std::optional<std::string> elsewhere = whyFileIsElsewhere( file, name ) )
        {
            return std::unexpected( *elsewhere );
        }

        try
        {
            const Mila::Dnn::Conversation::ImageContent picture = Mila::Agents::withoutDetails( Mila::Agents::openImage( file, std::move( name ) ) );
            const std::lock_guard<std::mutex> lock( mutex_ );
            held_.insert_or_assign( id, Content::Image( picture, broughtFromOutside( source ) ? source : ContentSource::Pasted ) );

            return picture;
        }
        catch ( const std::exception& refused )
        {
            return std::unexpected( std::string( refused.what() ) );
        }
    }

    std::optional<Content::Image> AttachedPictures::find( const std::string& id ) const
    {
        const std::lock_guard<std::mutex> lock( mutex_ );
        const auto held = held_.find( id );

        return held == held_.end() ? std::nullopt : std::optional<Content::Image>( held->second );
    }

    void AttachedPictures::remove( const std::string& id )
    {
        const std::lock_guard<std::mutex> lock( mutex_ );
        held_.erase( id );
    }
}
