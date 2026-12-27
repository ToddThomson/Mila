/**
 * @file IgnoreRules.cpp
 * @brief The `.gitignore` patterns, read as git's gitignore documentation describes them.
 */

module Assistant.IgnoreRules;

import std;

namespace Mila::Assistant
{
    namespace
    {
        // What a project makes and nobody browses (AssistantProjects.md 4.2): folders, then files.
        constexpr std::string_view kDefaults = "node_modules/\nout/\nbuild/\n.vs/\n__pycache__/\n.venv/\ntarget/\n.DS_Store\nThumbs.db\n";

        // A .gitignore larger than this is not read: the rules are for people to write, and a huge one is not that.
        constexpr std::uintmax_t kMostIgnoreBytes = 1024 * 1024;

        char folded( char c, bool fold_case )
        {
            return fold_case && c >= 'A' && c <= 'Z' ? static_cast<char>( c - 'A' + 'a' ) : c;
        }

        /// The class starting at @p pattern[0] == '[': whether @p c is in it, and where the class ends; nothing for a
        /// `[` with no `]`, which is then the character itself.
        std::optional<std::pair<bool, std::size_t>> inClass( std::string_view pattern, char c, bool fold_case )
        {
            std::size_t at = 1;
            bool negated = false;

            if ( at < pattern.size() && ( pattern[ at ] == '!' || pattern[ at ] == '^' ) )
            {
                negated = true;
                ++at;
            }

            const char target = folded( c, fold_case );
            bool matched = false;
            bool first = true;

            while ( at < pattern.size() && ( pattern[ at ] != ']' || first ) )
            {
                char low = pattern[ at ];

                if ( low == '\\' && at + 1 < pattern.size() )
                {
                    low = pattern[ ++at ];
                }

                char high = low;

                if ( at + 2 < pattern.size() && pattern[ at + 1 ] == '-' && pattern[ at + 2 ] != ']' )
                {
                    high = pattern[ at + 2 ];
                    at += 2;
                }

                if ( folded( low, fold_case ) <= target && target <= folded( high, fold_case ) )
                {
                    matched = true;
                }

                first = false;
                ++at;
            }

            if ( at >= pattern.size() )
            {
                return std::nullopt;
            }

            return std::pair{ matched != negated, at + 1 };
        }

        /// @p at_start: the path is at the start of one of its parts, where a whole-part `**` may stand.
        bool matchFrom( std::string_view pattern, std::string_view path, bool fold_case, bool at_start )
        {
            if ( pattern.empty() )
            {
                return path.empty();
            }

            if ( pattern[ 0 ] == '*' )
            {
                const bool whole_part = pattern.size() >= 2 && pattern[ 1 ] == '*' && at_start
                    && ( pattern.size() == 2 || pattern[ 2 ] == '/' );

                if ( whole_part )
                {
                    if ( pattern.size() == 2 )
                    {
                        return true;
                    }

                    const std::string_view rest = pattern.substr( 3 );

                    if ( matchFrom( rest, path, fold_case, true ) )
                    {
                        return true;
                    }

                    for ( std::size_t index = 0; index < path.size(); ++index )
                    {
                        if ( path[ index ] == '/' && matchFrom( rest, path.substr( index + 1 ), fold_case, true ) )
                        {
                            return true;
                        }
                    }

                    return false;
                }

                std::size_t stars = 1;

                while ( stars < pattern.size() && pattern[ stars ] == '*' )
                {
                    ++stars;
                }

                const std::string_view rest = pattern.substr( stars );

                for ( std::size_t index = 0;; ++index )
                {
                    if ( matchFrom( rest, path.substr( index ), fold_case, false ) )
                    {
                        return true;
                    }

                    if ( index >= path.size() || path[ index ] == '/' )
                    {
                        return false;
                    }
                }
            }

            if ( path.empty() )
            {
                return false;
            }

            if ( pattern[ 0 ] == '?' )
            {
                return path[ 0 ] != '/' && matchFrom( pattern.substr( 1 ), path.substr( 1 ), fold_case, false );
            }

            if ( pattern[ 0 ] == '[' && path[ 0 ] != '/' )
            {
                if ( const auto member = inClass( pattern, path[ 0 ], fold_case ) )
                {
                    return member->first && matchFrom( pattern.substr( member->second ), path.substr( 1 ), fold_case, false );
                }
            }

            char expected = pattern[ 0 ];
            std::size_t used = 1;

            if ( expected == '\\' && pattern.size() > 1 )
            {
                expected = pattern[ 1 ];
                used = 2;
            }

            if ( folded( expected, fold_case ) != folded( path[ 0 ], fold_case ) )
            {
                return false;
            }

            return matchFrom( pattern.substr( used ), path.substr( 1 ), fold_case, expected == '/' );
        }

        std::string_view lastPart( std::string_view path )
        {
            const std::size_t slash = path.rfind( '/' );

            return slash == std::string_view::npos ? path : path.substr( slash + 1 );
        }

        bool sameName( std::string_view left, std::string_view right )
        {
            return std::ranges::equal( left, right, []( char a, char b ) { return folded( a, true ) == folded( b, true ); } );
        }
    }

    bool globMatches( std::string_view pattern, std::string_view path, bool fold_case )
    {
        return matchFrom( pattern, path, fold_case, true );
    }

    IgnoreRules::IgnoreRules()
#if defined( _WIN32 ) || defined( __APPLE__ )
        : fold_case_( true )
#else
        : fold_case_( false )
#endif
    {
    }

    IgnoreRules IgnoreRules::defaults()
    {
        IgnoreRules rules;
        rules.add( kDefaults, "" );

        return rules;
    }

    IgnoreRules IgnoreRules::forFolder( const std::filesystem::path& root, std::string_view folder )
    {
        IgnoreRules rules = defaults();

        std::vector<std::string> bases{ std::string() };

        for ( std::size_t at = 0; !folder.empty() && at <= folder.size(); ++at )
        {
            if ( at == folder.size() || folder[ at ] == '/' )
            {
                bases.emplace_back( folder.substr( 0, at ) );
            }
        }

        for ( const std::string& base : bases )
        {
            const std::filesystem::path file = root / std::filesystem::path( std::u8string( base.begin(), base.end() ) ) / ".gitignore";
            std::error_code error;

            if ( !std::filesystem::is_regular_file( file, error ) || std::filesystem::file_size( file, error ) > kMostIgnoreBytes || error )
            {
                continue;
            }

            std::ifstream in( file, std::ios::binary );
            const std::string text( ( std::istreambuf_iterator<char>( in ) ), std::istreambuf_iterator<char>() );

            rules.add( text, base );
        }

        return rules;
    }

    void IgnoreRules::add( std::string_view text, std::string_view base )
    {
        std::size_t start = 0;

        while ( start <= text.size() )
        {
            std::size_t end = text.find( '\n', start );

            if ( end == std::string_view::npos )
            {
                end = text.size();
            }

            std::string line( text.substr( start, end - start ) );
            start = end + 1;

            if ( !line.empty() && line.back() == '\r' )
            {
                line.pop_back();
            }

            // Trailing spaces are dropped unless a backslash keeps one.
            while ( !line.empty() && line.back() == ' ' && !( line.size() >= 2 && line[ line.size() - 2 ] == '\\' ) )
            {
                line.pop_back();
            }

            if ( line.empty() || line.front() == '#' )
            {
                continue;
            }

            Rule rule;
            rule.base = std::string( base );

            if ( line.front() == '!' )
            {
                rule.negated = true;
                line.erase( 0, 1 );
            }

            if ( !line.empty() && line.back() == '/' )
            {
                rule.folders_only = true;
                line.pop_back();
            }

            // A slash at the start or in the middle ties the pattern to the .gitignore's own folder.
            rule.anchored = line.find( '/' ) != std::string::npos;

            if ( !line.empty() && line.front() == '/' )
            {
                line.erase( 0, 1 );
            }

            if ( line.empty() )
            {
                continue;
            }

            rule.pattern = std::move( line );
            rules_.push_back( std::move( rule ) );
        }
    }

    bool IgnoreRules::ignores( std::string_view path, bool is_folder ) const
    {
        bool ignored = false;

        for ( const Rule& rule : rules_ )
        {
            std::string_view below = path;

            if ( !rule.base.empty() )
            {
                if ( path.size() <= rule.base.size() || !path.starts_with( rule.base ) || path[ rule.base.size() ] != '/' )
                {
                    continue;
                }

                below = path.substr( rule.base.size() + 1 );
            }

            if ( rule.folders_only && !is_folder )
            {
                continue;
            }

            const bool matched = rule.anchored ? globMatches( rule.pattern, below, fold_case_ )
                : globMatches( rule.pattern, lastPart( below ), fold_case_ );

            if ( matched )
            {
                ignored = !rule.negated;
            }
        }

        return ignored;
    }

    bool IgnoreRules::ignoresWithin( std::string_view path, bool is_folder ) const
    {
        for ( std::size_t at = 0; at < path.size(); ++at )
        {
            if ( path[ at ] == '/' && ignores( path.substr( 0, at ), true ) )
            {
                return true;
            }
        }

        return ignores( path, is_folder );
    }

    bool IgnoreRules::alwaysHidden( std::string_view name )
    {
        return sameName( name, ".git" ) || sameName( name, ".mila" );
    }

    std::vector<std::string> foldersToReread( std::string_view path, bool named, const std::set<std::string>& open )
    {
        const std::size_t slash = path.rfind( '/' );
        const std::string folder( slash == std::string_view::npos ? std::string_view() : path.substr( 0, slash ) );
        const std::string_view name = slash == std::string_view::npos ? path : path.substr( slash + 1 );

        std::vector<std::string> folders;

        if ( named && open.contains( folder ) )
        {
            folders.push_back( folder );
        }

        if ( sameName( name, ".gitignore" ) )
        {
            for ( const std::string& each : open )
            {
                const bool below = folder.empty() || each == folder || ( each.size() > folder.size() && each.starts_with( folder )
                    && each[ folder.size() ] == '/' );

                if ( below && std::ranges::find( folders, each ) == folders.end() )
                {
                    folders.push_back( each );
                }
            }
        }

        return folders;
    }

    std::vector<std::string> ignoredOf( const std::filesystem::path& root, std::span<const std::string> written )
    {
        std::vector<std::string> ignored;

        for ( const std::string& given : written )
        {
            std::string path = given;
            std::ranges::replace( path, '\\', '/' );

            while ( path.starts_with( "./" ) )
            {
                path.erase( 0, 2 );
            }

            if ( path.empty() || path.starts_with( '/' ) || std::ranges::find( ignored, path ) != ignored.end() )
            {
                continue;
            }

            const std::size_t slash = path.rfind( '/' );
            const std::string folder = slash == std::string::npos ? std::string() : path.substr( 0, slash );

            if ( IgnoreRules::forFolder( root, folder ).ignoresWithin( path, false ) )
            {
                ignored.push_back( std::move( path ) );
            }
        }

        return ignored;
    }
}
