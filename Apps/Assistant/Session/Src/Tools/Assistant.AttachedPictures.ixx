/**
 * @file Assistant.AttachedPictures.ixx
 * @brief The pictures waiting in the message box, opened and checked as each is attached (Messages.md 8.1).
 */

export module Assistant.AttachedPictures;

import std;

import Mila;

namespace Mila::Assistant
{
    using Mila::Dnn::Conversation::Content;
    using Mila::Dnn::Conversation::ContentSource;

    /**
     * @brief Holds each picture from when the page attaches it until its message is sent or the person takes it out.
     *
     * Nothing is written to the disk here. What it holds is already without the photo's place, time and camera. Its functions
     * may be called from any thread: a picture is attached while a reply is written.
     */
    export class AttachedPictures
    {
    public:

        /**
         * @brief Open a picture's file and hold it, or say why not, for the person to read.
         *
         * @param source Pasted, Dropped or Attached. Any other counts as pasted.
         * @param name What the person knows it by, or empty for a pasted one, whose file Mila named.
         */
        std::expected<Mila::Dnn::Conversation::ImageContent, std::string> attach( const std::string& id, const std::filesystem::path& file,
            std::string name, ContentSource source );

        /// The picture held under an id, as a part of a message, or nothing.
        std::optional<Content::Image> find( const std::string& id ) const;

        void remove( const std::string& id );

    private:

        mutable std::mutex mutex_;
        std::map<std::string, Content::Image> held_;
    };
}
