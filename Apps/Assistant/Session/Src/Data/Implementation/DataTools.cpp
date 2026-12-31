/**
 * @file DataTools.cpp
 * @brief The data tools' answers, read from a project's records on disk.
 */

module Assistant.DataTools;

import std;
import nlohmann.json;
import Assistant.StoreFile;

namespace Mila::Assistant
{
    namespace
    {
        constexpr int kRecordFormat = 1;
        constexpr std::string_view kContentSuffix = ".content.json";

        // Enough for a month of activities a page at a time, and few enough that a list stays a small answer.
        constexpr std::size_t kListDefault = 50;
        constexpr std::size_t kListMost = 1000;
        constexpr std::size_t kSearchDefault = 20;
        constexpr std::size_t kSearchMost = 200;

        // Content larger than this is not searched: its title and summary still are.
        constexpr std::uintmax_t kLargestSearchedContent = 2ull * 1024 * 1024;

        // The most of a record's content an app is given whole, as a reader may make it (Ui/reader-frames.js).
        constexpr std::uintmax_t kLargestContent = 16ull * 1024 * 1024;

        // Characters either side of a match in a search's passage.
        constexpr std::size_t kPassageSide = 80;

        // An app's call id is echoed back, so it is kept short.
        constexpr std::size_t kLongestCallId = 200;

        struct Held
        {
            std::string id;
            nlohmann::json record;
        };

        bool isRecordId( std::string_view id )
        {
            return id.size() == 32 && std::ranges::all_of( id, []( char c ) { return ( c >= '0' && c <= '9' ) || ( c >= 'a' && c <= 'f' ); } );
        }

        std::string folded( std::string_view text )
        {
            std::string result( text );
            std::ranges::transform( result, result.begin(), []( char c ) { return static_cast<char>( std::tolower( static_cast<unsigned char>( c ) ) ); } );

            return result;
        }

        std::vector<std::string> wordsOf( std::string_view text )
        {
            std::vector<std::string> words;
            std::string current;

            for ( const char c : text )
            {
                if ( std::isspace( static_cast<unsigned char>( c ) ) != 0 )
                {
                    if ( !current.empty() )
                        words.push_back( folded( std::exchange( current, {} ) ) );

                    continue;
                }

                current.push_back( c );
            }

            if ( !current.empty() )
                words.push_back( folded( current ) );

            return words;
        }

        bool holdsAll( std::string_view haystack, const std::vector<std::string>& words )
        {
            return std::ranges::all_of( words, [ & ]( const std::string& word ) { return haystack.find( word ) != std::string_view::npos; } );
        }

        /// The nearest place at or before @p at that does not cut a UTF-8 character in two.
        std::size_t characterStart( std::string_view text, std::size_t at )
        {
            at = std::min( at, text.size() );

            while ( at > 0 && at < text.size() && ( static_cast<unsigned char>( text[ at ] ) & 0xC0 ) == 0x80 )
                --at;

            return at;
        }

        std::string startOf( const nlohmann::json& record )
        {
            const nlohmann::json when = record.value( "when", nlohmann::json( nullptr ) );

            if ( when.is_object() && when.value( "start", nlohmann::json( nullptr ) ).is_string() )
                return when[ "start" ].get<std::string>();

            return {};
        }

        std::string originalOf( const nlohmann::json& record )
        {
            const nlohmann::json original = record.value( "original", nlohmann::json::object() );

            return original.is_object() ? original.value( "path", std::string{} ) : std::string{};
        }

        /// Every record in a project's `Data/Records`, newest first, those with no time last by their original's path.
        std::vector<Held> recordsOf( const std::filesystem::path& root )
        {
            std::vector<Held> found;
            std::error_code error;

            for ( const std::filesystem::directory_entry& entry : std::filesystem::directory_iterator( root / "Data" / "Records", error ) )
            {
                const std::string name = entry.path().filename().string();

                if ( !name.ends_with( ".json" ) || name.ends_with( kContentSuffix ) )
                    continue;

                const std::string id = name.substr( 0, name.size() - 5 );
                std::optional<nlohmann::json> record = readStoreObject( entry.path() );

                if ( !isRecordId( id ) || !record.has_value() || record->value( "mila_record", 0 ) != kRecordFormat )
                    continue;

                found.push_back( Held{ id, std::move( *record ) } );
            }

            std::ranges::sort( found, []( const Held& a, const Held& b )
                {
                    const std::string start_a = startOf( a.record );
                    const std::string start_b = startOf( b.record );

                    if ( start_a != start_b )
                        return start_a > start_b;

                    return originalOf( a.record ) < originalOf( b.record );
                } );

            return found;
        }

        bool fromOutside( const nlohmann::json& record )
        {
            const nlohmann::json labels = record.value( "labels", nlohmann::json::object() );

            return labels.is_object() && labels.value( "from_outside", false );
        }

        /// A record as a list names it: what it is, without its header's detail or its content.
        nlohmann::ordered_json listed( const Held& held )
        {
            return { { "id", held.id }, { "original", originalOf( held.record ) }, { "kind", held.record.value( "kind", std::string{} ) },
                { "title", held.record.value( "title", std::string{} ) }, { "when", held.record.value( "when", nlohmann::json( nullptr ) ) },
                { "summary", held.record.value( "summary", nlohmann::json::object() ) }, { "from_outside", fromOutside( held.record ) } };
        }

        std::string textArgument( const nlohmann::json& arguments, const char* name )
        {
            const auto found = arguments.find( name );

            if ( found == arguments.end() || found->is_null() )
                return {};

            if ( !found->is_string() )
                throw std::invalid_argument( std::format( "{} is text.", name ) );

            return found->get<std::string>();
        }

        std::size_t countArgument( const nlohmann::json& arguments, const char* name, std::size_t otherwise, std::size_t most )
        {
            const auto found = arguments.find( name );

            if ( found == arguments.end() || found->is_null() )
                return otherwise;

            if ( !found->is_number_integer() || found->get<std::int64_t>() < 1 )
                throw std::invalid_argument( std::format( "{} is a whole number from 1.", name ) );

            return static_cast<std::size_t>( std::min<std::int64_t>( found->get<std::int64_t>(), static_cast<std::int64_t>( most ) ) );
        }

        std::filesystem::path contentFile( const std::filesystem::path& root, std::string_view id )
        {
            return root / "Data" / "Records" / ( std::string( id ) + std::string( kContentSuffix ) );
        }

        std::optional<std::string> readText( const std::filesystem::path& file, std::uintmax_t most )
        {
            std::error_code error;
            const std::uintmax_t size = std::filesystem::file_size( file, error );

            if ( error || size > most )
                return std::nullopt;

            std::ifstream stream( file, std::ios::binary );

            if ( !stream )
                return std::nullopt;

            return std::string( std::istreambuf_iterator<char>( stream ), {} );
        }

        Held recordNamed( const std::filesystem::path& root, const nlohmann::json& arguments )
        {
            const std::string id = textArgument( arguments, "id" );

            if ( !isRecordId( id ) )
                throw std::invalid_argument( "id is a record's id, as list_records gives it." );

            std::optional<nlohmann::json> record = readStoreObject( root / "Data" / "Records" / ( id + ".json" ) );

            if ( !record.has_value() || record->value( "mila_record", 0 ) != kRecordFormat )
                throw std::invalid_argument( std::format( "There is no record {} in this project.", id ) );

            return Held{ id, std::move( *record ) };
        }

        nlohmann::ordered_json listRecords( const std::string& name, const std::filesystem::path& root, const nlohmann::json& arguments )
        {
            const std::string kind = textArgument( arguments, "kind" );
            const std::string from = textArgument( arguments, "from" );
            const std::string to = textArgument( arguments, "to" );
            const std::vector<std::string> words = wordsOf( textArgument( arguments, "words" ) );
            const std::size_t limit = countArgument( arguments, "limit", kListDefault, kListMost );

            nlohmann::ordered_json records = nlohmann::ordered_json::array();
            std::size_t more = 0;

            for ( const Held& held : recordsOf( root ) )
            {
                const std::string start = startOf( held.record );

                if ( !kind.empty() && held.record.value( "kind", std::string{} ) != kind )
                    continue;

                // Times are ISO 8601 as the readers write them, so text order is time order; a date alone as `to` takes
                // in the whole of that day.
                if ( ( !from.empty() || !to.empty() ) && start.empty() )
                    continue;

                if ( !from.empty() && start < from )
                    continue;

                if ( !to.empty() && start.substr( 0, to.size() ) > to )
                    continue;

                if ( !words.empty() && !holdsAll( folded( held.record.value( "title", std::string{} ) + " " + originalOf( held.record ) ), words ) )
                    continue;

                if ( records.size() < limit )
                    records.push_back( listed( held ) );
                else
                    ++more;
            }

            return { { "project", name }, { "records", std::move( records ) }, { "more", more } };
        }

        nlohmann::ordered_json describeRecord( const std::string& name, const std::filesystem::path& root, const nlohmann::json& arguments )
        {
            const Held held = recordNamed( root, arguments );
            nlohmann::ordered_json described = { { "project", name }, { "id", held.id } };

            for ( auto field = held.record.begin(); field != held.record.end(); ++field )
            {
                if ( field.key() != "content" )
                    described[ field.key() ] = *field;
            }

            std::error_code error;
            const std::uintmax_t size = std::filesystem::file_size( contentFile( root, held.id ), error );
            described[ "content_characters" ] = error ? nlohmann::ordered_json( nullptr ) : nlohmann::ordered_json( size );

            return described;
        }

        nlohmann::ordered_json readRecord( const std::filesystem::path& root, const nlohmann::json& arguments, DataTools::Caller caller )
        {
            const Held held = recordNamed( root, arguments );

            if ( !held.record.value( "content", nlohmann::json( nullptr ) ).is_string() )
                return { { "id", held.id }, { "content", nullptr } };

            const std::optional<std::string> text = readText( contentFile( root, held.id ), kLargestContent );

            if ( !text.has_value() )
                throw std::invalid_argument( std::format( "The content of record {} cannot be read.", held.id ) );

            if ( caller == DataTools::Caller::App || text->size() <= DataTools::kModelPart )
            {
                const nlohmann::json content = nlohmann::json::parse( *text, nullptr, false );

                if ( content.is_discarded() )
                    throw std::invalid_argument( std::format( "The content of record {} is not JSON.", held.id ) );

                return { { "id", held.id }, { "content", content } };
            }

            // The model reads a large one a part at a time, each cut where no character is cut in two.
            std::vector<std::size_t> starts{ 0 };

            while ( starts.back() < text->size() )
            {
                const std::size_t end = characterStart( *text, starts.back() + DataTools::kModelPart );

                starts.push_back( end > starts.back() ? end : text->size() );
            }

            const std::size_t parts = starts.size() - 1;
            const std::size_t part = countArgument( arguments, "part", 1, parts + 1 );

            if ( part > parts )
                throw std::invalid_argument( std::format( "Record {} has {} parts.", held.id, parts ) );

            return { { "id", held.id }, { "part", part }, { "parts", parts },
                { "text", text->substr( starts[ part - 1 ], starts[ part ] - starts[ part - 1 ] ) } };
        }

        /// JSON with a space in place of each escape, so that a word after a written line break is not read as *nword*.
        std::string withoutEscapes( std::string text )
        {
            for ( std::size_t at = text.find( '\\' ); at != std::string::npos && at + 1 < text.size(); at = text.find( '\\', at ) )
            {
                const std::size_t length = text[ at + 1 ] == 'u' ? 6 : 2;
                const std::size_t end = std::min( at + length, text.size() );

                std::fill( text.begin() + static_cast<std::ptrdiff_t>( at ), text.begin() + static_cast<std::ptrdiff_t>( end ), ' ' );
                at = end;
            }

            return text;
        }

        /// Up to kPassageSide characters either side of the first of @p words in @p text, or empty when none is in it.
        std::string passageOf( std::string_view text, const std::vector<std::string>& words )
        {
            const std::string lower = folded( text );
            std::size_t at = std::string::npos;

            for ( const std::string& word : words )
                at = std::min( at, lower.find( word ) );

            if ( at == std::string::npos )
                return {};

            const std::size_t begin = characterStart( text, at > kPassageSide ? at - kPassageSide : 0 );
            const std::size_t end = characterStart( text, at + kPassageSide );

            return std::string( text.substr( begin, end - begin ) );
        }
    }

    void DataTools::lookThrough( std::string_view project, const std::function<void( const Searched& )>& look ) const
    {
        const Projects held_projects = projects();
        const auto found = held_projects.find( project );

        if ( found == held_projects.end() )
            return;

        for ( const Held& held : recordsOf( found->second.root ) )
        {
            Searched searched{ .id = held.id, .when = startOf( held.record ) };
            searched.text = held.record.value( "title", std::string{} ) + "\n" + originalOf( held.record ) + "\n"
                + withoutEscapes( held.record.value( "summary", nlohmann::json::object() ).dump() );

            if ( held.record.value( "content", nlohmann::json( nullptr ) ).is_string() )
            {
                const std::optional<std::string> content = readText( contentFile( found->second.root, held.id ), kLargestSearchedContent );

                searched.whole = content.has_value();
                searched.text += "\n" + withoutEscapes( content.value_or( std::string{} ) );
            }

            look( searched );
        }
    }

    DataTools::DataTools( Send send )
        : send_( std::move( send ) )
    {
    }

    void DataTools::setProjects( Projects projects )
    {
        std::scoped_lock lock( mutex_ );
        projects_ = std::move( projects );
    }

    bool DataTools::isDataTool( std::string_view name )
    {
        return name == kListName || name == kDescribeName || name == kReadName || name == kSearchName;
    }

    DataTools::Project DataTools::projectOf( std::string_view id ) const
    {
        std::scoped_lock lock( mutex_ );
        const auto found = projects_.find( id );

        if ( found == projects_.end() )
            throw std::invalid_argument( "No such project." );

        return found->second;
    }

    DataTools::Projects DataTools::projects() const
    {
        std::scoped_lock lock( mutex_ );

        return projects_;
    }

    nlohmann::ordered_json DataTools::answer( std::string_view project, std::string_view tool, const nlohmann::json& arguments, Caller caller ) const
    {
        if ( !arguments.is_object() )
            throw std::invalid_argument( "The arguments are an object." );

        const Project asked = projectOf( project );

        if ( tool == kListName )
            return listRecords( asked.name, asked.root, arguments );

        if ( tool == kDescribeName )
            return describeRecord( asked.name, asked.root, arguments );

        if ( tool == kReadName )
            return readRecord( asked.root, arguments, caller );

        if ( tool != kSearchName )
            throw std::invalid_argument( std::format( "{} is not one of the project's data tools.", tool ) );

        const std::vector<std::string> words = wordsOf( textArgument( arguments, "words" ) );
        const std::string scope = textArgument( arguments, "scope" );
        const std::size_t limit = countArgument( arguments, "limit", kSearchDefault, kSearchMost );

        if ( words.empty() )
            throw std::invalid_argument( "words names what to look for." );

        if ( !scope.empty() && scope != "project" && scope != "workspace" )
            throw std::invalid_argument( "scope is project or workspace." );

        Projects searched;

        if ( scope == "workspace" )
            searched = projects();
        else
            searched.emplace( std::string( project ), asked );

        struct Found
        {
            std::string start;
            nlohmann::ordered_json match;
        };

        std::vector<Found> found;

        for ( const auto& [ id, each ] : searched )
        {
            for ( const Held& held : recordsOf( each.root ) )
            {
                const std::string title = held.record.value( "title", std::string{} );
                const std::string about = title + " " + originalOf( held.record ) + " " + held.record.value( "summary", nlohmann::json::object() ).dump();
                std::string content;

                if ( held.record.value( "content", nlohmann::json( nullptr ) ).is_string() )
                    content = readText( contentFile( each.root, held.id ), kLargestSearchedContent ).value_or( std::string{} );

                if ( !holdsAll( folded( about + " " + content ), words ) )
                    continue;

                std::string passage = passageOf( content, words );

                if ( passage.empty() )
                    passage = passageOf( about, words );

                nlohmann::ordered_json match = listed( held );
                match.erase( "summary" );
                match[ "project" ] = each.name;
                match[ "passage" ] = std::move( passage );
                found.push_back( Found{ startOf( held.record ), std::move( match ) } );
            }
        }

        std::ranges::stable_sort( found, []( const Found& a, const Found& b ) { return a.start > b.start; } );

        nlohmann::ordered_json matches = nlohmann::ordered_json::array();

        for ( std::size_t index = 0; index < found.size() && index < limit; ++index )
            matches.push_back( std::move( found[ index ].match ) );

        return { { "matches", std::move( matches ) }, { "more", found.size() > limit ? found.size() - limit : 0 } };
    }

    bool DataTools::handle( const nlohmann::json& request )
    {
        if ( request.value( "type", std::string{} ) != "app.call" )
            return false;

        const nlohmann::json id = request.value( "id", nlohmann::json( nullptr ) );

        if ( !( id.is_string() && !id.get<std::string>().empty() && id.get<std::string>().size() <= kLongestCallId ) && !id.is_number_integer() )
        {
            std::cerr << "Ignored an app's call with no id.\n";

            return true;
        }

        const auto refuse = [ & ]( std::string problem )
            {
                send_( "app.result", { { "id", id }, { "problem", std::move( problem ) } } );
            };

        const std::string project = request.value( "project", std::string{} );
        const std::string tool = request.value( "tool", std::string{} );

        try
        {
            const Project asked = projectOf( project );

            // Only what the app says it uses (4.2): an app is Mila's writing, and what it reads is named where the
            // person can see it. A version being checked (AppChanges) is not on disk yet, so the page gives the tools
            // its app.json would name.
            const nlohmann::json about = request.contains( "tools" ) ? nlohmann::json{ { "tools", request[ "tools" ] } }
                : readStoreObject( asked.root / "App" / "app.json" ).value_or( nlohmann::json::object() );
            const nlohmann::json named = about.value( "tools", nlohmann::json::array() );
            const bool named_by_app = named.is_array() && std::ranges::any_of( named, [ & ]( const nlohmann::json& entry ) { return entry.is_string() && entry.get<std::string>() == tool; } );

            if ( !isDataTool( tool ) )
            {
                refuse( std::format( "{} is not a tool Mila offers an app.", tool ) );

                return true;
            }

            if ( !named_by_app )
            {
                refuse( std::format( "The app's app.json does not name {} in its tools.", tool ) );

                return true;
            }

            nlohmann::ordered_json result = answer( project, tool, request.value( "arguments", nlohmann::json::object() ), Caller::App );
            send_( "app.result", { { "id", id }, { "result", std::move( result ) } } );
        }
        catch ( const std::exception& error )
        {
            refuse( error.what() );
        }

        return true;
    }
}
