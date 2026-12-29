/**
 * @file Assistant.ChatPictures.ixx
 * @brief The pictures of the stored chats, each chat's in a folder beside it (Specifications/Agents/Messages.md 8.3).
 */

export module Assistant.ChatPictures;

import std;

import Mila;

namespace Mila::Assistant
{
    /**
     * @brief Keeps a chat's pictures in `<chats>/<chat id>/`, each named by its content's SHA-256, so one sent twice is kept
     *        once.
     *
     * What it is given is what it keeps: the photo's place, time and camera are taken out as the picture is attached
     * (Mila::Agents::withoutDetails).
     */
    export class ChatPictures
    {
    public:

        explicit ChatPictures( std::filesystem::path chats );

        /**
         * @brief Keep the picture with the chat, and give the name its file has there.
         *
         * @throws std::runtime_error when the id is no chat's, or the file cannot be written.
         */
        std::string keep( const std::string& chat, const Mila::Dnn::Conversation::ImageContent& picture );

        /**
         * @brief A picture kept earlier, its `width` and `height` as the chat stored them, or nothing when its file has gone
         *        or is no longer what its name says.
         */
        std::optional<Mila::Dnn::Conversation::ImageContent> load( const std::string& chat, const std::string& file, std::string name,
            Mila::Dnn::dim_t width, Mila::Dnn::dim_t height ) const;

        /// Whether a name is one this gives a file, so a name from the page or a stored chat can never lead outside.
        static bool isPictureFile( std::string_view file );

    private:

        std::string nameOf( const Mila::Dnn::Conversation::ImageContent& picture );

        std::filesystem::path chats_;

        /// The names worked out so far, by the file's bytes: a chat is stored whole at each message.
        std::vector<std::pair<std::weak_ptr<const std::vector<std::uint8_t>>, std::string>> names_;
    };
}
