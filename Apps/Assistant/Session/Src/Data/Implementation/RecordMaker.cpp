/**
 * @file RecordMaker.cpp
 * @brief A project's originals against its records: read what changed, write what the page's reader made of it, remove
 *        what is gone.
 */

module Assistant.RecordMaker;

import std;
import nlohmann.json;
import Mila;
import Assistant.Connector;
import Assistant.FilesConnector;
import Assistant.ProjectApp;
import Assistant.ProjectData;

namespace Mila::Assistant
{
    namespace
    {
        std::string text( const nlohmann::json& request, const char* key )
        {
            const auto found = request.find( key );

            return found != request.end() && found->is_string() ? found->get<std::string>() : std::string();
        }

        /// What a reader made, if it has the record's shape: a short lowercase kind, a title, a summary and a time.
        bool isShaped( const nlohmann::json& made )
        {
            if ( !made.is_object() || !made.contains( "kind" ) || !made[ "kind" ].is_string() )
            {
                return false;
            }

            const std::string kind = made[ "kind" ].get<std::string>();
            const bool kind_is_word = !kind.empty() && kind.size() <= 40
                && std::ranges::all_of( kind, []( char character ) { return ( character >= 'a' && character <= 'z' ) || character == '-'; } );
            const auto optional_is = [ & ]( const char* key, auto test )
                {
                    return !made.contains( key ) || made[ key ].is_null() || test( made[ key ] );
                };

            return kind_is_word && optional_is( "title", []( const nlohmann::json& value ) { return value.is_string(); } )
                && optional_is( "summary", []( const nlohmann::json& value ) { return value.is_object(); } )
                && optional_is( "when", []( const nlohmann::json& value ) { return value.is_object(); } );
        }
    }

    std::string base64Of( std::string_view bytes )
    {
        static constexpr std::string_view kAlphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string encoded;

        encoded.reserve( ( bytes.size() + 2 ) / 3 * 4 );

        for ( std::size_t at = 0; at < bytes.size(); at += 3 )
        {
            const std::size_t left = bytes.size() - at;
            const std::uint32_t group = ( static_cast<std::uint32_t>( static_cast<unsigned char>( bytes[ at ] ) ) << 16 )
                | ( left > 1 ? static_cast<std::uint32_t>( static_cast<unsigned char>( bytes[ at + 1 ] ) ) << 8 : 0u )
                | ( left > 2 ? static_cast<std::uint32_t>( static_cast<unsigned char>( bytes[ at + 2 ] ) ) : 0u );

            encoded.push_back( kAlphabet[ ( group >> 18 ) & 63 ] );
            encoded.push_back( kAlphabet[ ( group >> 12 ) & 63 ] );
            encoded.push_back( left > 1 ? kAlphabet[ ( group >> 6 ) & 63 ] : '=' );
            encoded.push_back( left > 2 ? kAlphabet[ group & 63 ] : '=' );
        }

        return encoded;
    }

    RecordMaker::RecordMaker( Send send )
        : send_( std::move( send ) ), worker_( [this]( std::stop_token stop ) { work( stop ); } )
    {
    }

    RecordMaker::~RecordMaker()
    {
        worker_.request_stop();
        wake_.notify_all();
    }

    void RecordMaker::setRoots( Roots roots )
    {
        std::lock_guard<std::mutex> lock( mutex_ );
        roots_ = std::move( roots );
    }

    bool RecordMaker::handle( const nlohmann::json& request )
    {
        const std::string type = text( request, "type" );

        if ( type == "data.readers" )
        {
            std::map<std::string, Reader, std::less<>> readers;

            if ( request.contains( "readers" ) && request[ "readers" ].is_array() )
            {
                for ( const nlohmann::json& reader : request[ "readers" ] )
                {
                    if ( !reader.is_object() || !reader.contains( "extensions" ) || !reader[ "extensions" ].is_array() )
                    {
                        continue;
                    }

                    for ( const nlohmann::json& extension : reader[ "extensions" ] )
                    {
                        if ( extension.is_string() && !extension.get<std::string>().empty() )
                        {
                            readers.insert_or_assign( extension.get<std::string>(), Reader{ text( reader, "name" ), reader.value( "version", 0 ) } );
                        }
                    }
                }
            }

            {
                std::lock_guard<std::mutex> lock( mutex_ );
                readers_ = std::move( readers );
                readers_known_ = true;

                for ( const std::string& project : waiting_for_readers_ )
                {
                    jobs_.push_back( { { "type", "data.scan" }, { "project", project } } );
                }

                waiting_for_readers_.clear();
            }

            wake_.notify_one();

            return true;
        }

        if ( type != "data.scan" && type != "data.read_result" && type != "app.open" )
        {
            return false;
        }

        {
            std::lock_guard<std::mutex> lock( mutex_ );
            jobs_.push_back( request );
        }

        wake_.notify_one();

        return true;
    }

    void RecordMaker::work( std::stop_token stop )
    {
        while ( !stop.stop_requested() )
        {
            nlohmann::json job;

            {
                std::unique_lock<std::mutex> lock( mutex_ );

                if ( !wake_.wait( lock, stop, [this] { return !jobs_.empty(); } ) )
                {
                    return;
                }

                job = std::move( jobs_.front() );
                jobs_.pop_front();
            }

            const std::string type = text( job, "type" );

            try
            {
                if ( type == "data.read_result" )
                {
                    finish( job );
                }
                else if ( type == "app.open" )
                {
                    const std::string project = text( job, "project" );
                    std::optional<std::filesystem::path> root;

                    {
                        std::lock_guard<std::mutex> lock( mutex_ );
                        const auto found = roots_.find( project );

                        if ( found != roots_.end() )
                        {
                            root = found->second.first;
                        }
                    }

                    send_( "app.loaded", { { "project", project }, { "app", root.has_value() ? readProjectApp( *root ) : nlohmann::json( nullptr ) } } );
                    scan( project );
                }
                else
                {
                    scan( text( job, "project" ) );
                }
            }
            catch ( const std::exception& error )
            {
                std::cerr << std::format( "Records: {} failed: {}\n", type, error.what() );
            }
        }
    }

    void RecordMaker::scan( const std::string& project )
    {
        std::filesystem::path root;
        std::map<std::string, Reader, std::less<>> readers;

        {
            std::lock_guard<std::mutex> lock( mutex_ );
            const auto found = roots_.find( project );

            // A project held to read only cannot be given a Data folder.
            if ( found == roots_.end() || !found->second.second )
            {
                return;
            }

            if ( !readers_known_ )
            {
                waiting_for_readers_.insert( project );

                return;
            }

            root = found->second.first;
            readers = readers_;
        }

        std::set<std::string, std::less<>> extensions;

        for ( const auto& [ extension, reader ] : readers )
        {
            extensions.insert( extension );
        }

        const FilesConnector files( root );
        const ProjectData data( root );
        const std::vector<Connector::Original> originals = files.originals( extensions );
        std::map<std::string, ProjectData::Source, std::less<>> held = data.held();
        std::set<std::string, std::less<>> waiting;
        bool changed = false;

        for ( const auto& [ id, pending ] : pending_ )
        {
            if ( pending.project == project )
            {
                waiting.insert( pending.source.path );
            }
        }

        for ( const Connector::Original& original : originals )
        {
            const std::size_t dot = original.path.rfind( '.' );
            const std::string extension = [ & ]
                {
                    std::string lower = original.path.substr( dot + 1 );
                    std::ranges::transform( lower, lower.begin(), []( unsigned char character ) { return static_cast<char>( std::tolower( character ) ); } );

                    return lower;
                }();
            const Reader& reader = readers.at( extension );
            const auto record = held.find( original.path );
            const bool same_reader = record != held.end() && record->second.reader == reader.name && record->second.version == reader.version;

            if ( same_reader && record->second.bytes == original.bytes && record->second.modified == original.modified )
            {
                continue;
            }

            if ( waiting.contains( original.path ) )
            {
                continue;
            }

            const std::optional<std::string> bytes = files.bytesOf( original.path );

            if ( !bytes.has_value() )
            {
                continue;
            }

            const std::string sha256 = Mila::Distribution::sha256Hex( bytes->data(), bytes->size() );

            // Touched and not changed: the record stays, its time brought up to date.
            if ( same_reader && record->second.sha256 == sha256 )
            {
                data.touch( original.path, original.modified );
                continue;
            }

            const std::string id = std::format( "read-{}", next_read_++ );

            pending_.insert_or_assign( id, Pending{ project, root,
                ProjectData::Source{ original.path, sha256, original.bytes, original.modified, reader.name, reader.version } } );
            send_( "data.read", { { "id", id }, { "project", project }, { "path", original.path }, { "reader", reader.name },
                { "bytes", base64Of( *bytes ) } } );
        }

        // What is gone, or no longer has a reader, has no record.
        for ( const auto& [ path, source ] : held )
        {
            const bool still_there = std::ranges::any_of( originals, [ & ]( const Connector::Original& original ) { return original.path == path; } );

            if ( !still_there )
            {
                data.remove( path );
                changed = true;
            }
        }

        if ( changed )
        {
            send_( "data.changed", { { "project", project } } );
        }
    }

    void RecordMaker::finish( const nlohmann::json& result )
    {
        const auto found = pending_.find( text( result, "id" ) );

        if ( found == pending_.end() )
        {
            return;
        }

        const Pending pending = std::move( found->second );
        pending_.erase( found );

        {
            std::lock_guard<std::mutex> lock( mutex_ );
            const auto root = roots_.find( pending.project );

            // The project went, moved or was held to read only while its file was being read.
            if ( root == roots_.end() || root->second.first != pending.root || !root->second.second )
            {
                return;
            }
        }

        const std::u8string file_name = std::filesystem::path( std::u8string( pending.source.path.begin(), pending.source.path.end() ) ).filename().u8string();
        const std::string name( file_name.begin(), file_name.end() );
        nlohmann::json made;

        if ( result.contains( "record" ) && isShaped( result[ "record" ] ) )
        {
            made = result[ "record" ];
        }
        else
        {
            const std::string problem = result.contains( "problem" ) && result[ "problem" ].is_string() ? result[ "problem" ].get<std::string>()
                : std::string( "The reader's record was not in the shape a record has." );

            made = { { "kind", "unread" }, { "title", name }, { "summary", { { "problem", problem } } } };
        }

        const FilesConnector files( pending.root );

        ProjectData( pending.root ).write( pending.source, files.labelsFor( made[ "kind" ].get<std::string>() ), made );
        send_( "data.changed", { { "project", pending.project } } );
    }
}
