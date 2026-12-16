/**
 * @file AppChanges.cpp
 * @brief A project's app read for the model, and a new version checked by the window before it is written.
 */

module Assistant.AppChanges;

import std;
import nlohmann.json;
import Assistant.DataTools;
import Assistant.ProjectApp;
import Assistant.StoreFile;

namespace Mila::Assistant
{
    namespace
    {
        // The most the page may say of the kit, and of what went wrong in a check: a page of text, a few lines.
        constexpr std::size_t kLongestDescription = 64 * 1024;
        constexpr std::size_t kMostProblems = 10;
        constexpr std::size_t kLongestProblem = 500;

        std::optional<std::string> readText( const std::filesystem::path& file )
        {
            std::error_code error;

            if ( !std::filesystem::is_regular_file( file, error ) || std::filesystem::file_size( file, error ) > kLargestAppDocument || error )
                return std::nullopt;

            std::ifstream stream( file, std::ios::binary );

            if ( !stream )
                return std::nullopt;

            return std::string( std::istreambuf_iterator<char>( stream ), {} );
        }

        std::string folderName( const std::filesystem::path& root )
        {
            const std::u8string name = root.filename().u8string();

            return std::string( name.begin(), name.end() );
        }

        std::vector<std::string> toolsOf( const nlohmann::json& about )
        {
            std::vector<std::string> tools;
            const nlohmann::json named = about.value( "tools", nlohmann::json::array() );

            if ( named.is_array() )
            {
                for ( const nlohmann::json& tool : named )
                {
                    if ( tool.is_string() )
                        tools.push_back( tool.get<std::string>() );
                }
            }

            return tools;
        }

        /// Whether @p html opens more script elements than it closes.
        bool unclosedScript( const std::string& html )
        {
            static const std::regex opened( R"(<script\b)", std::regex::icase );
            static const std::regex closed( R"(</script\s*>)", std::regex::icase );

            const auto count = []( const std::string& text, const std::regex& pattern )
                {
                    return std::distance( std::sregex_iterator( text.begin(), text.end(), pattern ), std::sregex_iterator() );
                };

            return count( html, opened ) > count( html, closed );
        }

        /// The first address a script, stylesheet, image or frame in @p html loads from the web, or nothing.
        std::optional<std::string> loadedFromOutside( const std::string& html )
        {
            static const std::regex loads( R"(<(script|link|img|iframe|source|video|audio)\b[^>]*\b(src|href)\s*=\s*["']?\s*((https?:)?//[^"'\s>]+))",
                std::regex::icase );
            std::smatch found;

            if ( !std::regex_search( html, found, loads ) )
                return std::nullopt;

            return found[ 3 ].str();
        }

        /// @p html with each of @p edits made in turn, each `old` found exactly once in the text as it then is.
        std::string edited( std::string html, const nlohmann::json& edits )
        {
            if ( !edits.is_array() || edits.empty() )
                throw std::invalid_argument( "edits is a list of { old, new }, at least one." );

            for ( std::size_t index = 0; index < edits.size(); ++index )
            {
                const nlohmann::json& edit = edits[ index ];

                if ( !edit.is_object() || !edit.value( "old", nlohmann::json( nullptr ) ).is_string() || !edit.value( "new", nlohmann::json( nullptr ) ).is_string() )
                    throw std::invalid_argument( std::format( "Edit {} is not {{ old, new }}, both text.", index + 1 ) );

                const std::string old_text = edit[ "old" ].get<std::string>();
                const std::size_t at = old_text.empty() ? std::string::npos : html.find( old_text );

                if ( at == std::string::npos )
                    throw std::invalid_argument( std::format( "Edit {}'s old text is not in app.html as it is; read it again with read_app.", index + 1 ) );

                if ( html.find( old_text, at + 1 ) != std::string::npos )
                    throw std::invalid_argument( std::format( "Edit {}'s old text is in app.html more than once; give more of the text around it.", index + 1 ) );

                html.replace( at, old_text.size(), edit[ "new" ].get<std::string>() );
            }

            return html;
        }

        std::string lowered( std::u8string text )
        {
            std::string result( text.begin(), text.end() );

            std::ranges::transform( result, result.begin(), []( unsigned char character ) { return static_cast<char>( std::tolower( character ) ); } );

            return result;
        }

        /// Whether @p given, as a file tool names a path in @p root, is @p root's `App/app.html`.
        bool namesProjectApp( const std::string& given, const std::filesystem::path& root )
        {
            const std::filesystem::path named( std::u8string( given.begin(), given.end() ) );
            const std::filesystem::path full = ( named.is_absolute() ? named : root / named ).lexically_normal();
            const std::filesystem::path app = ( root / "App" / "app.html" ).lexically_normal();
            std::error_code error;

            if ( std::filesystem::equivalent( full, app, error ) && !error )
                return true;

            // A first version is not there yet to compare with; Windows and macOS name files without regard to case.
            return lowered( full.generic_u8string() ) == lowered( app.generic_u8string() );
        }

        std::string replaceEvery( std::string text, std::string_view from, std::string_view to )
        {
            for ( std::size_t at = text.find( from ); at != std::string::npos; at = text.find( from, at + to.size() ) )
                text.replace( at, from.size(), to );

            return text;
        }
    }

    std::optional<nlohmann::json> AppChanges::fromFileTool( std::string_view tool, const nlohmann::json& arguments, const std::filesystem::path& root )
    {
        if ( ( tool != "write_file" && tool != "edit_file" ) || !arguments.is_object() || !arguments.value( "path", nlohmann::json( nullptr ) ).is_string()
            || !namesProjectApp( arguments[ "path" ].get<std::string>(), root ) )
        {
            return std::nullopt;
        }

        // Arguments the file tool itself would refuse are left to it, which says so in its own words.
        if ( tool == "write_file" )
        {
            return arguments.value( "content", nlohmann::json( nullptr ) ).is_string()
                ? std::optional<nlohmann::json>( nlohmann::json{ { "html", arguments[ "content" ] } } ) : std::nullopt;
        }

        if ( !arguments.value( "old_text", nlohmann::json( nullptr ) ).is_string() || !arguments.value( "new_text", nlohmann::json( nullptr ) ).is_string() )
            return std::nullopt;

        std::string old_text = arguments.value( "old_text", std::string{} );
        std::string new_text = arguments.value( "new_text", std::string{} );

        // As edit_file matches it: a model writes its lines with \n, and a file kept with \r\n is edited in its own endings.
        const std::optional<std::string> current = readText( root / "App" / "app.html" );

        if ( current.has_value() && current->find( "\r\n" ) != std::string::npos && old_text.find( "\r\n" ) == std::string::npos )
        {
            old_text = replaceEvery( old_text, "\n", "\r\n" );
            new_text = replaceEvery( new_text, "\n", "\r\n" );
        }

        return nlohmann::json{ { "edits", nlohmann::json::array( { { { "old", old_text }, { "new", new_text } } } ) } };
    }

    AppChanges::AppChanges( Send send, std::chrono::milliseconds wait )
        : send_( std::move( send ) ), wait_( wait )
    {
    }

    bool AppChanges::handle( const nlohmann::json& request )
    {
        const std::string type = request.value( "type", std::string{} );

        if ( type == "app.kit" )
        {
            const nlohmann::json version = request.value( "version", nlohmann::json( nullptr ) );
            const nlohmann::json description = request.value( "description", nlohmann::json( nullptr ) );

            if ( !version.is_number_integer() || version.get<int>() < 1 || !description.is_string() || description.get<std::string>().size() > kLongestDescription )
            {
                std::cerr << "Ignored a kit the page described wrongly.\n";

                return true;
            }

            std::scoped_lock lock( mutex_ );
            kit_version_ = version.get<int>();
            kit_description_ = description.get<std::string>();

            return true;
        }

        if ( type != "app.checked" )
            return false;

        const nlohmann::json problems = request.value( "problems", nlohmann::json( nullptr ) );

        if ( !problems.is_array() )
        {
            std::cerr << "Ignored a check of an app with no list of problems.\n";

            return true;
        }

        std::vector<std::string> said;

        for ( const nlohmann::json& problem : problems )
        {
            if ( said.size() == kMostProblems )
                break;

            if ( problem.is_string() )
                said.push_back( problem.get<std::string>().substr( 0, kLongestProblem ) );
        }

        {
            std::scoped_lock lock( mutex_ );

            if ( waiting_.empty() || request.value( "id", std::string{} ) != waiting_ )
            {
                std::cerr << "Ignored a check of an app that no change waits on.\n";

                return true;
            }

            problems_ = std::move( said );
        }

        answered_.notify_all();

        return true;
    }

    nlohmann::ordered_json AppChanges::read( const std::filesystem::path& root ) const
    {
        const std::optional<std::string> html = readText( root / "App" / "app.html" );
        const nlohmann::json about = readStoreObject( root / "App" / "app.json" ).value_or( nlohmann::json::object() );
        nlohmann::ordered_json result;

        result[ "app_html" ] = html.has_value() ? nlohmann::ordered_json( *html ) : nlohmann::ordered_json( nullptr );
        result[ "app_json" ] = html.has_value() ? nlohmann::ordered_json( about ) : nlohmann::ordered_json( nullptr );

        {
            std::scoped_lock lock( mutex_ );
            result[ "kit_version" ] = kit_version_ == 0 ? nlohmann::ordered_json( nullptr ) : nlohmann::ordered_json( kit_version_ );
            result[ "kit_description" ] = kit_version_ == 0 ? nlohmann::ordered_json( nullptr ) : nlohmann::ordered_json( kit_description_ );
        }

        std::vector<std::string> notes;

        if ( !html.has_value() )
            notes.emplace_back( "This project has no app yet: write one with write_app." );

        if ( result[ "kit_version" ].is_null() )
            notes.emplace_back( "Mila Assistant's window has not given the kit yet, so the app cannot be changed now." );

        if ( !notes.empty() )
            result[ "note" ] = std::accumulate( std::next( notes.begin() ), notes.end(), notes.front(),
                []( std::string joined, const std::string& next ) { return joined + " " + next; } );

        return result;
    }

    AppChanges::Outcome AppChanges::change( std::string_view project, const std::filesystem::path& root, const nlohmann::json& arguments,
        std::stop_token stop )
    {
        if ( !arguments.is_object() )
            throw std::invalid_argument( "The arguments are an object." );

        const auto given = [ & ]( const char* name ) { return arguments.contains( name ) && !arguments[ name ].is_null(); };
        const std::optional<std::string> current = readText( root / "App" / "app.html" );
        nlohmann::json about = readStoreObject( root / "App" / "app.json" ).value_or( nlohmann::json::object() );

        if ( given( "html" ) && given( "edits" ) )
            throw std::invalid_argument( "Give html for the whole document or edits to the one there, not both." );

        std::string html;

        if ( given( "html" ) )
        {
            if ( !arguments[ "html" ].is_string() )
                throw std::invalid_argument( "html is the whole of app.html, as text." );

            html = arguments[ "html" ].get<std::string>();
        }
        else if ( given( "edits" ) )
        {
            if ( !current.has_value() )
                throw std::invalid_argument( "This project has no app to edit yet: give the whole document as html." );

            html = edited( *current, arguments[ "edits" ] );
        }
        else
        {
            if ( !current.has_value() )
                throw std::invalid_argument( "This project has no app yet: give the whole document as html." );

            html = *current;
        }

        if ( html.find_first_not_of( " \t\r\n" ) == std::string::npos )
            throw std::invalid_argument( "app.html would be empty." );

        if ( html.size() > kLargestAppDocument )
            throw std::invalid_argument( std::format( "app.html would be {} bytes, more than an app may be ({}); its data belongs in the project's records.",
                html.size(), kLargestAppDocument ) );

        // What the window's check would find, said at once and in words that point to the fix (Todd's first run,
        // 2026-12-12: the model wrote an app over a stylesheet from the web, with no kit).
        if ( const std::optional<std::string> outside = loadedFromOutside( html ) )
            throw std::invalid_argument( std::format( "The app loads {} from the web, which its frame cannot reach: an app loads nothing, and draws with "
                "the kit's parts and its own script, as the kit's description says.", *outside ) );

        if ( html.find( "kit.start(" ) == std::string::npos )
            throw std::invalid_argument( "The app does not call kit.start, so it would never start: an app is written with the kit, which the window "
                "puts into it. Write it with the kit's parts, as the kit's description says." );

        // A browser runs none of a script the document never closes, so the check could say only that the app never
        // started (Claude's first-run drive, 2026-12-12: a version ending in "</code>" instead of "</script>").
        if ( unclosedScript( html ) )
            throw std::invalid_argument( "A <script> in the app is never closed with </script>, so the browser would run none of it: end each script "
                "with </script>, and the document with </body></html>." );

        std::string name = about.contains( "name" ) && about[ "name" ].is_string() && !about[ "name" ].get<std::string>().empty()
            ? about[ "name" ].get<std::string>() : folderName( root );

        if ( given( "name" ) )
        {
            if ( !arguments[ "name" ].is_string() || arguments[ "name" ].get<std::string>().empty() )
                throw std::invalid_argument( "name is the app's name, as text." );

            name = arguments[ "name" ].get<std::string>();
        }

        // The icon the Workspace's launcher shows, one the window draws.
        if ( given( "icon" ) )
        {
            const bool known = arguments[ "icon" ].is_string()
                && std::ranges::find( kAppIcons, std::string_view( arguments[ "icon" ].get_ref<const std::string&>() ) ) != kAppIcons.end();

            if ( !known )
            {
                std::string names;

                for ( const std::string_view each : kAppIcons )
                    names += ( names.empty() ? "" : ", " ) + std::string( each );

                throw std::invalid_argument( std::format( "icon is one of: {}.", names ) );
            }

            about[ "icon" ] = arguments[ "icon" ];
        }

        std::vector<std::string> tools = toolsOf( about );

        if ( given( "tools" ) )
        {
            if ( !arguments[ "tools" ].is_array() || !std::ranges::all_of( arguments[ "tools" ], []( const nlohmann::json& tool ) { return tool.is_string(); } ) )
                throw std::invalid_argument( "tools is a list of the data tools' names the app calls." );

            tools = toolsOf( nlohmann::json{ { "tools", arguments[ "tools" ] } } );
        }

        for ( const std::string& tool : tools )
        {
            if ( !DataTools::isDataTool( tool ) )
                throw std::invalid_argument( std::format( "{} is not a tool an app may call: it may call list_records, describe_record, read_record and search_records.", tool ) );
        }

        // The window checks it: with none, nothing is changed.
        std::unique_lock lock( mutex_ );

        if ( kit_version_ == 0 )
            return Outcome{ false, "Mila Assistant's window has not given the kit yet, so the new version cannot be checked and the app is unchanged.", nullptr };

        const int kit = kit_version_;
        const std::string id = std::format( "check-{}", next_check_++ );

        waiting_ = id;
        problems_.reset();
        lock.unlock();

        send_( "app.check", { { "id", id }, { "project", project }, { "app", { { "name", name }, { "html", html }, { "kit", kit } } }, { "tools", tools } } );

        lock.lock();

        const bool came = answered_.wait_for( lock, stop, wait_, [ this ] { return problems_.has_value(); } );
        std::optional<std::vector<std::string>> problems = std::exchange( problems_, std::nullopt );

        waiting_.clear();
        lock.unlock();

        if ( stop.stop_requested() )
            return Outcome{ false, "Stopped before the new version was checked; the app is unchanged.", nullptr };

        if ( !came || !problems.has_value() )
            return Outcome{ false, "The window did not check the new version in time, so the app is unchanged.", nullptr };

        if ( !problems->empty() )
        {
            std::string text = "The new version was not kept, since it does not load as it should:";

            for ( const std::string& problem : *problems )
                text += "\n- " + problem;

            return Outcome{ false, text + "\nThe app is as it was. Fix these and call write_app again.", nullptr };
        }

        about[ "name" ] = name;
        about[ "kit" ] = kit;
        about[ "tools" ] = tools;

        // The document first, so an app.json never names a version that is not there.
        std::filesystem::create_directories( root / "App" );
        writeStoreFile( root / "App" / "app.html", html );
        writeStoreFile( root / "App" / "app.json", about.dump( 2 ) );

        return Outcome{ true, "Changed the app: the new version loaded with no problem reported, and the user sees it now.", readProjectApp( root ) };
    }
}
