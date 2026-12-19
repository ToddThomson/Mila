/**
 * @file ConversationSummary.cpp
 * @brief Reading a stored conversation's plan, last reply and written files.
 *
 * Every field is derived from the stored messages and plan, so a conversation written before a field existed has it.
 */

module Assistant.ConversationSummary;

import std;
import nlohmann.json;
import Assistant.Creations;
import Assistant.Offers;
import Assistant.SetupSteps;

namespace Mila::Assistant
{
    namespace
    {
        constexpr std::size_t kMostFilesWritten = 20;
        constexpr std::size_t kMostThingsSent = 50;
        constexpr std::size_t kReplyStartBytes = 160;

        nlohmann::json planProgress( const nlohmann::json& plan )
        {
            if ( !plan.is_array() || plan.empty() )
            {
                return nullptr;
            }

            std::int64_t finished = 0;
            nlohmann::json in_progress = nullptr;
            nlohmann::json first_pending = nullptr;

            for ( const nlohmann::json& step : plan )
            {
                if ( !step.is_object() )
                {
                    continue;
                }

                const std::string status = step.value( "status", std::string( "pending" ) );
                const nlohmann::json text = step.value( "text", nlohmann::json( nullptr ) );

                if ( status == "done" || status == "skipped" )
                {
                    ++finished;
                }
                else if ( status == "in_progress" && in_progress.is_null() )
                {
                    in_progress = text;
                }
                else if ( status == "pending" && first_pending.is_null() )
                {
                    first_pending = text;
                }
            }

            const nlohmann::json current = in_progress.is_null() ? first_pending : in_progress;

            return { { "steps", plan.size() }, { "finished", finished }, { "current", current } };
        }

        nlohmann::json planSteps( const nlohmann::json& plan )
        {
            if ( !plan.is_array() || plan.empty() )
            {
                return nullptr;
            }

            nlohmann::json steps = nlohmann::json::array();

            for ( const nlohmann::json& step : plan )
            {
                if ( step.is_object() && step.value( "text", nlohmann::json( nullptr ) ).is_string() )
                {
                    steps.push_back( { { "text", step[ "text" ] }, { "status", step.value( "status", std::string( "pending" ) ) } } );
                }
            }

            return steps;
        }

        nlohmann::json lastFinish( const nlohmann::json& messages )
        {
            for ( auto message = messages.rbegin(); message != messages.rend(); ++message )
            {
                if ( !message->is_object() || message->value( "role", std::string{} ) != "assistant" )
                {
                    continue;
                }

                const nlohmann::json stats = message->value( "stats", nlohmann::json( nullptr ) );

                if ( stats.is_object() && stats.value( "finish", nlohmann::json( nullptr ) ).is_string() )
                {
                    return stats[ "finish" ];
                }

                return nullptr;
            }

            return nullptr;
        }

        /// Runs of white space become one space, so a reply's paragraphs read as one line.
        std::string flattened( std::string_view text, std::size_t most_bytes )
        {
            std::string line;
            bool space = false;

            for ( const char c : text )
            {
                if ( line.size() >= most_bytes )
                {
                    break;
                }

                if ( c == ' ' || c == '\t' || c == '\r' || c == '\n' )
                {
                    space = !line.empty();

                    continue;
                }

                if ( space )
                {
                    line.push_back( ' ' );
                    space = false;
                }

                line.push_back( c );
            }

            // A UTF-8 character's continuation bytes are 10xxxxxx: one cut among them takes its lead byte too.
            if ( line.size() > most_bytes )
            {
                line.resize( most_bytes );
            }

            if ( !line.empty() && ( static_cast<unsigned char>( line.back() ) & 0x80u ) != 0 )
            {
                std::size_t lead = line.size() - 1;

                while ( lead > 0 && ( static_cast<unsigned char>( line[ lead ] ) & 0xC0u ) == 0x80u )
                {
                    --lead;
                }

                const unsigned char first = static_cast<unsigned char>( line[ lead ] );
                const std::size_t length = first >= 0xF0u ? 4 : first >= 0xE0u ? 3 : first >= 0xC0u ? 2 : 1;

                if ( lead + length > line.size() )
                {
                    line.resize( lead );
                }
            }

            return line;
        }

        /// What the last reply failed at (ConversationSummary's `failure`), so a person sees why work stopped without
        /// opening the chat (Todd, 2026-12-19: "The work failed Claude. The user has no indication").
        nlohmann::json lastFailure( const nlohmann::json& messages )
        {
            for ( auto message = messages.rbegin(); message != messages.rend(); ++message )
            {
                if ( !message->is_object() || message->value( "role", std::string{} ) != "assistant" )
                {
                    continue;
                }

                const nlohmann::json found = message->value( "tool_calls", nlohmann::json( nullptr ) );
                const nlohmann::json calls = found.is_array() ? found : nlohmann::json::array();

                for ( auto call = calls.rbegin(); call != calls.rend(); ++call )
                {
                    if ( !call->is_object() || !call->value( "is_error", false ) || call->value( "decision", nlohmann::json( nullptr ) ) == "deny" )
                    {
                        continue;
                    }

                    const std::string name = call->value( "name", std::string{} );
                    const nlohmann::json arguments = nlohmann::json::parse( call->value( "arguments", std::string( "{}" ) ), nullptr, false );

                    if ( name == "run_command" && arguments.is_object() && arguments.value( "command", nlohmann::json( nullptr ) ).is_string() )
                    {
                        return "Failed: " + flattened( arguments[ "command" ].get<std::string>(), 120 );
                    }

                    const nlohmann::json summary = call->value( "summary", nlohmann::json( nullptr ) );

                    return "Failed: " + ( summary.is_string() ? flattened( summary.get<std::string>(), 120 ) : name );
                }

                const std::string content = message->value( "content", std::string{} );

                if ( content.find_first_not_of( " \t\r\n" ) == std::string::npos )
                {
                    return "Mila stopped without finishing.";
                }

                return nullptr;
            }

            return nullptr;
        }

        nlohmann::json replyStart( const nlohmann::json& messages )
        {
            for ( auto message = messages.rbegin(); message != messages.rend(); ++message )
            {
                if ( !message->is_object() || message->value( "role", std::string{} ) != "assistant" )
                {
                    continue;
                }

                const nlohmann::json content = message->value( "content", nlohmann::json( nullptr ) );

                if ( !content.is_string() )
                {
                    return nullptr;
                }

                const std::string line = flattened( content.get<std::string>(), kReplyStartBytes );

                return line.empty() ? nlohmann::json( nullptr ) : nlohmann::json( line );
            }

            return nullptr;
        }

        nlohmann::json filesWritten( const nlohmann::json& messages )
        {
            struct Written
            {
                std::string path;
                std::string tool;
                nlohmann::json time;
                nlohmann::json record;
            };

            std::vector<Written> written;

            for ( const nlohmann::json& message : messages )
            {
                if ( !message.is_object() || !message.value( "tool_calls", nlohmann::json( nullptr ) ).is_array() )
                {
                    continue;
                }

                for ( const nlohmann::json& call : message[ "tool_calls" ] )
                {
                    const std::optional<std::string> path = writtenPath( call );

                    if ( !path.has_value() )
                    {
                        continue;
                    }

                    // A file written again moves to the end, where the most recent writes are.
                    std::erase_if( written, [ & ]( const Written& entry ) { return entry.path == *path; } );
                    written.push_back( { *path, call[ "name" ].get<std::string>(), call.value( "time", nlohmann::json( nullptr ) ),
                        call.value( "written", nlohmann::json( nullptr ) ) } );
                }
            }

            const std::size_t first = written.size() > kMostFilesWritten ? written.size() - kMostFilesWritten : 0;
            nlohmann::json files = nlohmann::json::array();

            for ( std::size_t index = first; index < written.size(); ++index )
            {
                files.push_back( { { "path", written[ index ].path }, { "tool", written[ index ].tool },
                    { "time", written[ index ].time }, { "written", written[ index ].record } } );
            }

            return files;
        }

        /// The chats of each project the chat talked in: one Mila, one conversation, routed to the project in focus, so a
        /// chat joins a project from its first message there, reading included (Todd, 2026-12-15: "Chats" is correct now).
        nlohmann::json projectSessions( const nlohmann::json& conversation, const nlohmann::json& messages )
        {
            struct ProjectWork
            {
                std::string project;
                nlohmann::json started;
                nlohmann::json updated;
                nlohmann::json calls = nlohmann::json::array();
                std::int64_t commands = 0;
                bool app = false;
                bool plan = false;
            };

            std::vector<ProjectWork> sessions;

            const auto joined = [&sessions]( const std::string& project )
                {
                    auto found = std::ranges::find( sessions, project, &ProjectWork::project );

                    if ( found == sessions.end() )
                    {
                        sessions.push_back( { project } );
                        found = sessions.end() - 1;
                    }

                    return found;
                };

            for ( const nlohmann::json& message : messages )
            {
                // A message the person wrote with a project in focus joins it, before any call does.
                const nlohmann::json focus = message.is_object() ? message.value( "focus", nlohmann::json( nullptr ) ) : nlohmann::json( nullptr );

                if ( focus.is_string() && !focus.get<std::string>().empty() )
                {
                    joined( focus.get<std::string>() );
                }

                const nlohmann::json calls = message.is_object() ? message.value( "tool_calls", nlohmann::json( nullptr ) ) : nlohmann::json( nullptr );

                for ( const nlohmann::json& call : calls.is_array() ? calls : nlohmann::json::array() )
                {
                    const std::string name = call.is_object() ? call.value( "name", std::string{} ) : std::string{};
                    const nlohmann::json project = call.is_object() ? call.value( "project", nlohmann::json( nullptr ) ) : nlohmann::json( nullptr );

                    // A call declined, stopped before it ran or failed changed nothing; a command that failed still ran.
                    const bool ran = call.is_object() && call.value( "result", nlohmann::json( nullptr ) ).is_string()
                        && call.value( "decision", nlohmann::json( nullptr ) ) != "deny"
                        && ( name == "run_command" || !call.value( "is_error", false ) );

                    if ( !project.is_string() || !ran )
                    {
                        continue;
                    }

                    const auto found = joined( project.get<std::string>() );

                    if ( found->started.is_null() )
                    {
                        found->started = call.value( "time", nlohmann::json( nullptr ) );
                    }

                    found->updated = call.value( "time", nlohmann::json( nullptr ) );
                    found->calls.push_back( call );
                    found->commands += name == "run_command" ? 1 : 0;
                    found->app = found->app || name == "write_app";
                    found->plan = found->plan || name == "make_plan" || name == "update_step";
                }
            }

            const nlohmann::json stored = conversation.value( "project_sessions", nlohmann::json( nullptr ) );
            const nlohmann::json plan = conversation.value( "plan", nlohmann::json( nullptr ) );
            nlohmann::json listed = nlohmann::json::array();

            for ( const ProjectWork& session : sessions )
            {
                const nlohmann::json kept = stored.is_object() ? stored.value( session.project, nlohmann::json( nullptr ) ) : nlohmann::json( nullptr );
                const nlohmann::json summary = kept.is_object() ? kept.value( "summary", nlohmann::json( nullptr ) ) : nlohmann::json( nullptr );

                listed.push_back( { { "project", session.project }, { "started", session.started }, { "updated", session.updated },
                    { "wrote", filesWritten( nlohmann::json::array( { { { "tool_calls", session.calls } } } ) ) },
                    { "commands", session.commands }, { "app", session.app },
                    { "progress", session.plan ? planProgress( plan ) : nlohmann::json( nullptr ) },
                    { "summary", summary.is_string() ? summary : nlohmann::json( nullptr ) },
                    { "summary_exposed", kept.is_object() && kept.value( "exposed", false ) } } );
            }

            return listed;
        }

        /// The host of a web address, for saying where something went; the address itself when it has none.
        std::string hostIn( const std::string& address )
        {
            const std::size_t scheme = address.find( "://" );

            if ( scheme == std::string::npos )
            {
                return address;
            }

            const std::size_t start = scheme + 3;
            std::string authority = address.substr( start, address.find_first_of( "/?#", start ) - start );
            const std::size_t user = authority.rfind( '@' );

            return user == std::string::npos ? authority : authority.substr( user + 1 );
        }

        /// What a call sent and where, or null for a call that sends nothing.
        nlohmann::json sentByCall( const nlohmann::json& call )
        {
            if ( !call.is_object() )
            {
                return nullptr;
            }

            const nlohmann::json decision = call.value( "decision", nlohmann::json( nullptr ) );
            const bool answered = call.value( "result", nlohmann::json( nullptr ) ).is_string();
            const nlohmann::json arguments_text = call.value( "arguments", nlohmann::json( nullptr ) );

            // Declined, or stopped before it ran. A failed call still went out.
            if ( decision == "deny" || !answered || !arguments_text.is_string() )
            {
                return nullptr;
            }

            const nlohmann::json arguments = nlohmann::json::parse( arguments_text.get<std::string>(), nullptr, false );

            if ( !arguments.is_object() )
            {
                return nullptr;
            }

            const std::string name = call.value( "name", std::string{} );
            const auto text = [ &arguments ]( const char* key ) { return arguments.value( key, std::string{} ); };
            nlohmann::json time = call.value( "time", nlohmann::json( nullptr ) );

            if ( name == "read_web_page" && arguments.value( "url", nlohmann::json( nullptr ) ).is_string() )
            {
                return { { "kind", "page" }, { "what", text( "url" ) }, { "where", hostIn( text( "url" ) ) }, { "time", std::move( time ) } };
            }

            if ( name == "web_search" && arguments.value( "query", nlohmann::json( nullptr ) ).is_string() )
            {
                return { { "kind", "search" }, { "what", text( "query" ) }, { "where", "your search provider" }, { "time", std::move( time ) } };
            }

            if ( name == "run_command" && arguments.value( "network", nlohmann::json( false ) ) == true
                && arguments.value( "command", nlohmann::json( nullptr ) ).is_string() )
            {
                return { { "kind", "command" }, { "what", text( "command" ) }, { "where", "the internet" }, { "time", std::move( time ) } };
            }

            return nullptr;
        }

        nlohmann::json whatWasSent( const nlohmann::json& conversation, const nlohmann::json& messages )
        {
            std::vector<nlohmann::json> sent;

            for ( const nlohmann::json& message : messages )
            {
                if ( !message.is_object() || !message.value( "tool_calls", nlohmann::json( nullptr ) ).is_array() )
                {
                    continue;
                }

                for ( const nlohmann::json& call : message[ "tool_calls" ] )
                {
                    if ( nlohmann::json entry = sentByCall( call ); !entry.is_null() )
                    {
                        sent.push_back( std::move( entry ) );
                    }
                }
            }

            const nlohmann::json links = conversation.value( "links_opened", nlohmann::json( nullptr ) );

            if ( links.is_array() )
            {
                for ( const nlohmann::json& link : links )
                {
                    if ( link.is_object() && link.value( "url", nlohmann::json( nullptr ) ).is_string() )
                    {
                        const std::string url = link[ "url" ].get<std::string>();

                        sent.push_back( { { "kind", "link" }, { "what", url }, { "where", hostIn( url ) },
                            { "time", link.value( "time", nlohmann::json( nullptr ) ) } } );
                    }
                }
            }

            // ISO 8601 in UTC sorts as text; a call stored with no time keeps its place before those that have one.
            std::ranges::stable_sort( sent, {}, []( const nlohmann::json& entry )
                {
                    return entry[ "time" ].is_string() ? entry[ "time" ].get<std::string>() : std::string{};
                } );

            const std::size_t first = sent.size() > kMostThingsSent ? sent.size() - kMostThingsSent : 0;
            nlohmann::json kept = nlohmann::json::array();

            for ( std::size_t index = first; index < sent.size(); ++index )
            {
                kept.push_back( std::move( sent[ index ] ) );
            }

            return kept;
        }
    }

    nlohmann::json summarizeConversation( const nlohmann::json& conversation )
    {
        const nlohmann::json plan = conversation.value( "plan", nlohmann::json( nullptr ) );
        const nlohmann::json stored = conversation.value( "messages", nlohmann::json( nullptr ) );
        const nlohmann::json messages = stored.is_array() ? stored : nlohmann::json::array();

        return { { "progress", planProgress( plan ) }, { "plan", planSteps( plan ) }, { "finish", lastFinish( messages ) },
            { "reply_start", replyStart( messages ) }, { "failure", lastFailure( messages ) }, { "wrote", filesWritten( messages ) },
            { "sent", whatWasSent( conversation, messages ) }, { "offers", offersIn( messages ) },
            { "sessions", projectSessions( conversation, messages ) },
            { "setup", SetupSteps::outstandingIn( conversation.value( "setup", nlohmann::json( nullptr ) ) ) } };
    }

    nlohmann::json viewedConversation( const nlohmann::json& conversation )
    {
        const auto textOrNull = [&conversation]( std::string_view key )
            {
                const nlohmann::json value = conversation.value( key, nlohmann::json( nullptr ) );

                return value.is_string() && !value.get<std::string>().empty() ? value : nlohmann::json( nullptr );
            };

        const nlohmann::json stored = conversation.value( "messages", nlohmann::json( nullptr ) );

        return { { "id", textOrNull( "id" ) }, { "title", conversation.value( "title", std::string{} ) },
            { "model", conversation.value( "model", std::string{} ) }, { "folder", textOrNull( "folder" ) },
            { "project", textOrNull( "project" ) }, { "messages", stored.is_array() ? stored : nlohmann::json::array() },
            { "ended", textOrNull( "ended" ).is_string() }, { "view", true } };
    }
}
