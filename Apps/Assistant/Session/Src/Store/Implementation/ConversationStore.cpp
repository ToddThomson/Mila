/**
 * @file ConversationStore.cpp
 * @brief The bodies of ConversationStore's members; the interface is Assistant.ConversationStore.ixx.
 */

module Assistant.ConversationStore;

import std;
import nlohmann.json;
import Assistant.ConversationSummary;
import Assistant.StoreFile;
import Assistant.RoundRecord;

namespace Mila::Assistant
{
    ConversationStore::ConversationStore( std::filesystem::path directory )
        : directory_( std::move( directory ) )
    {
    }

    std::string ConversationStore::newIdentifier() const
    {
        return newStoreIdentifier( "conversation" );
    }

    nlohmann::json ConversationStore::list() const
    {
        nlohmann::json items = nlohmann::json::array();

        std::error_code missing;

        if ( !std::filesystem::is_directory( directory_, missing ) )
        {
            return items;
        }

        for ( const auto& entry : std::filesystem::directory_iterator( directory_, missing ) )
        {
            if ( entry.path().extension() != ".json" )
            {
                continue;
            }

            const std::optional<nlohmann::json> conversation = read( entry.path() );

            if ( !conversation.has_value() )
            {
                continue;
            }

            // A chat's activity, which conversations stored before AssistantInterface.md phase 3 carry, is not read. One
            // stored before projects is in none.
            nlohmann::json item = {
                { "id", conversation->value( "id", std::string{} ) },
                { "title", conversation->value( "title", std::string{} ) },
                { "created", conversation->value( "created", std::string{} ) },
                { "updated", conversation->value( "updated", std::string{} ) },
                { "model", conversation->value( "model", std::string{} ) },
                { "folder", conversation->value( "folder", nlohmann::json( nullptr ) ) },
                { "project", conversation->value( "project", nlohmann::json( nullptr ) ) },
                { "folder_from_project", conversation->value( "folder_from_project", false ) },
                { "ended", conversation->value( "ended", nlohmann::json( nullptr ) ) },
                { "named", conversation->value( "named", true ) },
                { "named_by", conversation->value( "named_by", nlohmann::json( nullptr ) ) } };

            item.update( summarizeConversation( *conversation ) );
            items.push_back( std::move( item ) );
        }

        // ISO 8601 in UTC sorts as text. A JSON array's iterators are not a std::ranges range.
        std::sort( items.begin(), items.end(), []( const nlohmann::json& left, const nlohmann::json& right )
            {
                return left[ "updated" ].get<std::string>() > right[ "updated" ].get<std::string>();
            } );

        return items;
    }

    std::vector<nlohmann::json> ConversationStore::loadAll() const
    {
        std::vector<nlohmann::json> conversations;
        std::error_code missing;

        if ( !std::filesystem::is_directory( directory_, missing ) )
        {
            return conversations;
        }

        for ( const auto& entry : std::filesystem::directory_iterator( directory_, missing ) )
        {
            if ( entry.path().extension() != ".json" )
            {
                continue;
            }

            if ( std::optional<nlohmann::json> conversation = read( entry.path() ) )
            {
                conversations.push_back( std::move( *conversation ) );
            }
        }

        return conversations;
    }

    std::optional<nlohmann::json> ConversationStore::load( const std::string& id ) const
    {
        if ( !isStoreIdentifier( id ) )
        {
            return std::nullopt;
        }

        return read( pathOf( id ) );
    }

    void ConversationStore::save( const nlohmann::json& conversation ) const
    {
        const std::string id = conversation.value( "id", std::string{} );

        if ( !isStoreIdentifier( id ) )
        {
            throw std::runtime_error( std::format( "'{}' is not a conversation id this store gives", id ) );
        }

        const std::string text = conversation.dump( 2 ) + "\n";
        std::lock_guard<std::mutex> lock( files_mutex_ );
        writeStoreFile( pathOf( id ), text );
    }

    bool ConversationStore::rename( const std::string& id, const std::string& title, std::string_view by ) const
    {
        std::optional<nlohmann::json> conversation = load( id );

        if ( !conversation.has_value() )
        {
            return false;
        }

        ( *conversation )[ "title" ] = title;
        ( *conversation )[ "named" ] = true;
        ( *conversation )[ "named_by" ] = by;
        save( *conversation );

        return true;
    }

    bool ConversationStore::titleTaken( std::string_view title, std::string_view except ) const
    {
        const auto folded = []( std::string_view text )
            {
                std::string lower( text );
                std::ranges::transform( lower, lower.begin(), []( unsigned char character ) { return static_cast<char>( std::tolower( character ) ); } );

                return lower;
            };

        const std::string wanted = folded( title );
        std::error_code missing;

        if ( !std::filesystem::is_directory( directory_, missing ) )
        {
            return false;
        }

        for ( const auto& entry : std::filesystem::directory_iterator( directory_, missing ) )
        {
            if ( entry.path().extension() != ".json" )
            {
                continue;
            }

            const std::optional<nlohmann::json> conversation = read( entry.path() );

            if ( conversation.has_value() && conversation->value( "id", std::string{} ) != except
                && folded( conversation->value( "title", std::string{} ) ) == wanted )
            {
                return true;
            }
        }

        return false;
    }

    bool ConversationStore::remove( const std::string& id ) const
    {
        if ( !isStoreIdentifier( id ) )
        {
            return false;
        }

        std::error_code failed;
        std::lock_guard<std::mutex> lock( files_mutex_ );

        // Its round record goes with it: it holds all the conversation held (ToolCalling.md 4.1).
        std::filesystem::remove( RoundRecord::pathFor( directory_, id ), failed );

        // And its pictures (Messages.md 8.3).
        std::filesystem::remove_all( directory_ / id, failed );

        return std::filesystem::remove( pathOf( id ), failed );
    }

    bool ConversationStore::holds( const std::string& id ) const
    {
        if ( !isStoreIdentifier( id ) )
        {
            return false;
        }

        std::error_code failed;
        std::lock_guard<std::mutex> lock( files_mutex_ );

        return std::filesystem::is_regular_file( pathOf( id ), failed );
    }

    std::filesystem::path ConversationStore::pathOf( const std::string& id ) const
    {
        return directory_ / ( id + ".json" );
    }

    std::optional<nlohmann::json> ConversationStore::read( const std::filesystem::path& path ) const
    {
        std::optional<nlohmann::json> conversation;

        {
            std::lock_guard<std::mutex> lock( files_mutex_ );
            conversation = readStoreObject( path );
        }

        if ( !conversation.has_value() || !conversation->contains( "id" ) )
        {
            return std::nullopt;
        }

        return conversation;
    }
}
