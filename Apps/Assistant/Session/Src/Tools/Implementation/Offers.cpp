/**
 * @file Offers.cpp
 * @brief Checking what make_project and move_to_project would do, and finding the records kept on a chat's calls.
 */

module Assistant.Offers;

import std;
import nlohmann.json;
import Assistant.Places;

namespace Mila::Assistant
{
    namespace
    {
        // The most other chats one project gathers, and the most names a refusal lists.
        constexpr std::size_t kMostChatsGathered = 20;

        std::string text( const nlohmann::json& object, std::string_view key )
        {
            if ( !object.is_object() )
            {
                return {};
            }

            const auto value = object.find( key );

            return value != object.end() && value->is_string() ? value->get<std::string>() : std::string{};
        }

        std::string trimmed( std::string_view line )
        {
            const auto first = line.find_first_not_of( " \t\r\n" );

            if ( first == std::string_view::npos )
            {
                return {};
            }

            const auto last = line.find_last_not_of( " \t\r\n" );

            return std::string( line.substr( first, last - first + 1 ) );
        }

        std::string folded( std::string_view words )
        {
            std::string lower( words );

            std::ranges::transform( lower, lower.begin(), []( unsigned char character )
                {
                    return static_cast<char>( std::tolower( character ) );
                } );

            return lower;
        }

        /// A line of `chats` as the model may write it: a bullet, a number or quotes around the title are not part of it.
        std::string chatWords( std::string_view line )
        {
            std::string words = trimmed( line );

            if ( words.starts_with( "- " ) || words.starts_with( "* " ) )
            {
                words = trimmed( std::string_view( words ).substr( 2 ) );
            }

            // A list's number, *2.* or *2)*, but not a title that begins with one, such as *2026 taxes*.
            const auto digits = words.find_first_not_of( "0123456789" );

            if ( digits != std::string::npos && digits > 0 && digits + 1 < words.size()
                && ( words[ digits ] == '.' || words[ digits ] == ')' ) && words[ digits + 1 ] == ' ' )
            {
                words = trimmed( std::string_view( words ).substr( digits + 1 ) );
            }

            while ( words.size() >= 2 && ( ( words.front() == '"' && words.back() == '"' ) || ( words.front() == '\'' && words.back() == '\'' ) ) )
            {
                words = trimmed( std::string_view( words ).substr( 1, words.size() - 2 ) );
            }

            return words;
        }

        const nlohmann::json* chatNamed( const nlohmann::json& chats, std::string_view id )
        {
            if ( !chats.is_array() )
            {
                return nullptr;
            }

            for ( const nlohmann::json& chat : chats )
            {
                if ( text( chat, "id" ) == id )
                {
                    return &chat;
                }
            }

            return nullptr;
        }

        bool inProject( const nlohmann::json& chat )
        {
            return !text( chat, "project" ).empty();
        }

        std::string quotedList( const std::vector<std::string>& names )
        {
            std::string joined;

            for ( const std::string& name : names )
            {
                joined += joined.empty() ? "" : "; ";
                joined += name;
            }

            return joined;
        }
    }

    nlohmann::json projectProposal( std::string_view arguments, std::string_view folder )
    {
        const nlohmann::json parsed = nlohmann::json::parse( arguments, nullptr, false );
        const nlohmann::json wants = parsed.is_object() ? parsed.value( "folder", nlohmann::json( nullptr ) ) : nlohmann::json( nullptr );

        // A call that does not say works in its folder, as makeSuggestedProject takes it.
        return { { "name", trimmed( text( parsed, "name" ) ) }, { "purpose", trimmed( text( parsed, "purpose" ) ) },
            { "folder", std::string( folder ) }, { "files", !wants.is_boolean() || wants.get<bool>() } };
    }

    std::optional<std::string> projectUnexplained( std::string_view answered )
    {
        if ( !trimmed( answered ).empty() )
        {
            return std::nullopt;
        }

        return "Nothing was made, and the user was not asked: they have not been told why. Now write to them, in a "
            "sentence or two, why what they asked for needs a project of its own. Then, in this same "
            "reply, call make_project again with the same name, purpose and folder; the user answers on its card. Do not "
            "start on their request before that call, and do not end your reply without it.";
    }

    nlohmann::json projectToMake( std::string_view arguments, const nlohmann::json& chats,
        std::span<const nlohmann::json> projects, std::string_view open_chat, bool names_allowed )
    {
        const auto refused = []( std::string result ) -> nlohmann::json
            {
                return { { "offer", nullptr }, { "result", std::move( result ) } };
            };

        const nlohmann::json parsed = nlohmann::json::parse( arguments, nullptr, false );
        const std::string name = trimmed( text( parsed, "name" ) );
        const std::string purpose = trimmed( text( parsed, "purpose" ) );

        if ( name.empty() )
        {
            return refused( "Give make_project the project's name; nothing was made." );
        }

        for ( const nlohmann::json& project : projects )
        {
            if ( folded( text( project, "name" ) ) == folded( name ) )
            {
                return refused( std::format( "There is already a project called {}, so nothing was made; "
                    "move_to_project moves this chat into it.", text( project, "name" ) ) );
            }
        }

        const nlohmann::json* asking = chatNamed( chats, open_chat );

        if ( asking == nullptr )
        {
            return refused( "This chat is not stored yet, so nothing was made." );
        }

        if ( inProject( *asking ) )
        {
            return refused( "This chat is already in a project, so nothing was made." );
        }

        nlohmann::json gathered = nlohmann::json::array( { { { "id", open_chat }, { "title", text( *asking, "title" ) } } } );
        std::vector<std::string> problems;

        // A list of titles, as the schema asks and Gemma 4 26B-A4B wrote it (Todd's walk, 2026-11-27), or one a line.
        std::vector<std::string> named;
        const nlohmann::json listed = parsed.is_object() ? parsed.value( "chats", nlohmann::json( nullptr ) ) : nlohmann::json( nullptr );

        if ( listed.is_array() )
        {
            for ( const nlohmann::json& title : listed )
            {
                if ( title.is_string() )
                {
                    named.push_back( title.get<std::string>() );
                }
            }
        }
        else
        {
            std::istringstream lines( text( parsed, "chats" ) );

            for ( std::string line; std::getline( lines, line ); )
            {
                named.push_back( line );
            }
        }

        for ( const std::string& line : named )
        {
            if ( gathered.size() > kMostChatsGathered )
            {
                break;
            }

            const std::string words = chatWords( line );

            if ( words.empty() )
            {
                continue;
            }

            nlohmann::json fit = nlohmann::json::array();

            for ( const nlohmann::json& place : findPlaces( words, {}, chats, open_chat ) )
            {
                if ( place[ "view" ] == "chat" )
                {
                    fit.push_back( place );
                }
            }

            if ( fit.empty() )
            {
                problems.push_back( std::format( "\"{}\" names no chat", words ) );

                continue;
            }

            if ( fit.size() > 1 )
            {
                std::vector<std::string> titles;

                for ( const nlohmann::json& place : fit )
                {
                    titles.push_back( text( place, "name" ) );
                }

                problems.push_back( names_allowed
                    ? std::format( "\"{}\" fits several chats: {}", words, quotedList( titles ) )
                    : std::format( "\"{}\" fits {} chats", words, fit.size() ) );

                continue;
            }

            const std::string id = text( fit[ 0 ], "id" );
            const nlohmann::json* chat = chatNamed( chats, id );

            if ( chat == nullptr || inProject( *chat ) )
            {
                problems.push_back( std::format( "\"{}\" is in a project, so it stays there", words ) );

                continue;
            }

            const bool already = std::ranges::any_of( gathered, [&id]( const nlohmann::json& held ) { return held[ "id" ] == id; } );

            if ( !already )
            {
                gathered.push_back( { { "id", id }, { "title", text( *chat, "title" ) } } );
            }
        }

        nlohmann::json offer = { { "kind", "project" }, { "name", name }, { "purpose", purpose }, { "chats", gathered } };

        const std::size_t others = gathered.size() - 1;
        std::string gathers = others == 0 ? std::string( "this chat" )
            : std::format( "this chat and {} other{}", others, others == 1 ? "" : "s" );

        if ( names_allowed && others > 0 )
        {
            std::vector<std::string> titles;

            for ( std::size_t index = 1; index < gathered.size(); ++index )
            {
                titles.push_back( text( gathered[ index ], "title" ) );
            }

            gathers += ": " + quotedList( titles );
        }

        return { { "offer", std::move( offer ) }, { "gathers", std::move( gathers ) },
            { "not_gathered", problems.empty() ? std::string{} : quotedList( problems ) } };
    }

    nlohmann::json projectForMove( std::string_view arguments, std::span<const nlohmann::json> projects, bool names_allowed )
    {
        const nlohmann::json parsed = nlohmann::json::parse( arguments, nullptr, false );
        const std::string words = trimmed( text( parsed, "project" ) );

        nlohmann::json fit = nlohmann::json::array();

        if ( !words.empty() )
        {
            for ( const nlohmann::json& place : findPlaces( words, projects, nlohmann::json::array() ) )
            {
                if ( place[ "view" ] == "project" )
                {
                    fit.push_back( place );
                }
            }
        }

        if ( fit.size() == 1 )
        {
            return { { "project", { { "id", fit[ 0 ][ "id" ] }, { "name", fit[ 0 ][ "name" ] } } } };
        }

        std::vector<std::string> names;

        if ( fit.empty() )
        {
            for ( const nlohmann::json& project : projects )
            {
                if ( names.size() < kMostNamesListed )
                {
                    names.push_back( text( project, "name" ) );
                }
            }

            if ( !names_allowed || names.empty() )
            {
                return { { "result", "No project is called that, and nothing was moved." } };
            }

            return { { "result", std::format( "No project is called that, and nothing was moved. The projects are: {}.",
                quotedList( names ) ) } };
        }

        if ( !names_allowed )
        {
            return { { "result", std::format( "{} projects fit, and nothing was moved.", fit.size() ) } };
        }

        for ( const nlohmann::json& place : fit )
        {
            names.push_back( text( place, "name" ) );
        }

        return { { "result", std::format( "Several projects fit: {}. Nothing was moved; ask the user which they meant.",
            quotedList( names ) ) } };
    }

    nlohmann::json offersIn( const nlohmann::json& messages )
    {
        nlohmann::json offers = nlohmann::json::array();

        if ( !messages.is_array() )
        {
            return offers;
        }

        for ( std::size_t index = 0; index < messages.size(); ++index )
        {
            const nlohmann::json calls = messages[ index ].is_object()
                ? messages[ index ].value( "tool_calls", nlohmann::json( nullptr ) ) : nlohmann::json( nullptr );

            if ( !calls.is_array() )
            {
                continue;
            }

            for ( const nlohmann::json& call : calls )
            {
                if ( !call.is_object() || !call.value( "offer", nlohmann::json( nullptr ) ).is_object() )
                {
                    continue;
                }

                nlohmann::json offer = call[ "offer" ];
                offer[ "message" ] = index;
                offer[ "call_id" ] = call.value( "call_id", nlohmann::json( nullptr ) );
                offers.push_back( std::move( offer ) );
            }
        }

        return offers;
    }

    nlohmann::json* offerOnCall( nlohmann::json& messages, std::string_view call_id )
    {
        if ( !messages.is_array() || call_id.empty() )
        {
            return nullptr;
        }

        for ( nlohmann::json& message : messages )
        {
            if ( !message.is_object() || !message.contains( "tool_calls" ) || !message[ "tool_calls" ].is_array() )
            {
                continue;
            }

            for ( nlohmann::json& call : message[ "tool_calls" ] )
            {
                if ( call.is_object() && text( call, "call_id" ) == call_id && call.contains( "offer" ) && call[ "offer" ].is_object() )
                {
                    return &call[ "offer" ];
                }
            }
        }

        return nullptr;
    }

    bool projectUndoable( const nlohmann::json& project, std::span<const nlohmann::json> history,
        std::span<const nlohmann::json> projects )
    {
        if ( !project.is_object() || !project.value( "suggested", nlohmann::json( nullptr ) ).is_object() )
        {
            return false;
        }

        const std::string created = text( project, "created" );
        const std::string id = text( project, "id" );

        const bool made_since = std::ranges::any_of( projects, [&]( const nlohmann::json& other )
            {
                return text( other, "id" ) != id && text( other, "created" ) > created;
            } );

        if ( made_since )
        {
            return false;
        }

        return std::ranges::all_of( history, []( const nlohmann::json& event )
            {
                const std::string kind = text( event, "kind" );

                // Mila's offers are not the person's changes; a chat gathered into it is the making itself, and so is the
                // folder that chat held, which became the project's as it was made.
                return kind == "project.made" || kind == "suggestion.made" || kind == "suggestion.declined"
                    || ( ( kind == "chat.moved" || kind == "project.folder_added" ) && text( event, "suggested" ) == "project" );
            } );
    }
}
