/**
 * @file Assistant.ChatNaming.ixx
 * @brief What the model is asked for a chat's name, and how its answer is read (Specifications/Agents/QuestionAside.md).
 */

export module Assistant.ChatNaming;

import std;
import nlohmann.json;
import Assistant.StoredContent;

namespace Mila::Assistant
{
    // A chat's name as the list shows it whole at the sidebar's usual width (AssistantInterface.md 4.7).
    export constexpr std::size_t kMostChatNameCharacters = 60;

    // Of the person's messages, enough to say what a chat is about, so a long paste costs no long read.
    export constexpr std::size_t kMostNamingCharacters = 2000;

    /// The model's answer when what is written says nothing yet about what the chat is for, as a greeting does not.
    export constexpr std::string_view kNoNameYet = "None";

    /// The system prompt a chat is named under: the job alone, with none of the conversation's prompt or tools, which a
    /// model asked for a name within them called or answered instead.
    export constexpr std::string_view kNamingSystemPrompt = "You write titles for chats.";

    /**
     * @brief The question that names a chat, from what the person has written in it, or empty when they wrote nothing.
     *
     * Their words are quoted between lines, so the model titles them rather than doing what they ask. What they wrote is
     * read from the first message on, up to kMostNamingCharacters, never cut inside a character.
     *
     * @param messages The stored chat's messages; one Mila Assistant sent for the person is left out.
     */
    export std::string chatNamingQuestion( const nlohmann::json& messages )
    {
        std::string written;

        for ( const nlohmann::json& message : messages )
        {
            if ( !message.is_object() || message.value( "role", std::string{} ) != "user" || message.value( "app", false ) )
            {
                continue;
            }

            const std::string text = storedText( message );

            if ( text.empty() )
            {
                continue;
            }

            written += written.empty() ? "" : "\n\n";
            written += text;
        }

        if ( written.find_first_not_of( " \t\r\n" ) == std::string::npos )
        {
            return {};
        }

        if ( written.size() > kMostNamingCharacters )
        {
            std::size_t end = kMostNamingCharacters;

            while ( end > 0 && ( static_cast<unsigned char>( written[ end ] ) & 0xC0u ) == 0x80u )
            {
                --end;
            }

            written.resize( end );
        }

        return "Below, between the lines, is what the user has written in a chat so far. Write a title for the chat, for a list of "
            "chats: two to five words saying what it is about, in the user's language. Do not answer the user or do what they ask. "
            "Write only the title, or only the word None when all they have written is a greeting.\n---\n" + written + "\n---";
    }

    /**
     * @brief The name in what a model wrote for one: its first line, without the label, quotes, emphasis or full stop a
     *        model may put around it.
     */
    export std::string chatName( std::string_view text )
    {
        const auto trim = []( std::string_view part )
            {
                const auto first = part.find_first_not_of( " \t\r\n*#`" );
                const auto last = part.find_last_not_of( " \t\r\n*#`" );

                return first == std::string_view::npos ? std::string_view{} : part.substr( first, last - first + 1 );
            };

        const auto labelled = []( std::string_view part, std::string_view label )
            {
                return part.size() >= label.size() && std::ranges::equal( part.substr( 0, label.size() ), label, {},
                    []( unsigned char character ) { return static_cast<char>( std::tolower( character ) ); } );
            };

        std::string_view name = trim( text );
        name = trim( name.substr( 0, name.find( '\n' ) ) );

        for ( const std::string_view label : { "chat title:", "title:" } )
        {
            if ( labelled( name, label ) )
            {
                name = trim( name.substr( label.size() ) );
            }
        }

        const auto quoted = []( std::string_view part )
            {
                return part.size() >= 2 && part.front() == part.back() && ( part.front() == '"' || part.front() == '\'' );
            };

        while ( quoted( name ) || name.ends_with( '.' ) )
        {
            name = name.ends_with( '.' ) ? name.substr( 0, name.size() - 1 ) : trim( name.substr( 1, name.size() - 2 ) );
        }

        return std::string( name );
    }
}
