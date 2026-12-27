/**
 * @file ProjectHistory.cpp
 * @brief A project's versions as commits on one line of a bare git repository, written with libgit2.
 */

module;

#include <git2.h>

module Assistant.ProjectHistory;

import std;
import Mila;
import Assistant.FileChange;
import Assistant.HistoryVersion;
import Assistant.IgnoreRules;
import Assistant.MilaFolder;
import Assistant.VersionOrigin;

namespace Mila::Assistant
{
    namespace
    {
        namespace fs = std::filesystem;

        constexpr const char* kLine = "history";

        // A version's write holds a lock for milliseconds, so an older one was left by a crash.
        constexpr std::chrono::minutes kStaleLock{ 1 };

        // A file changed this recently may change again without its time moving, on a file system whose times are this
        // coarse, so it is read again at the next record.
        constexpr std::chrono::seconds kTooRecent{ 2 };

        template <auto Free>
        struct Freer
        {
            template <typename T>
            void operator()( T* object ) const
            {
                Free( object );
            }
        };

        using Repository = std::unique_ptr<git_repository, Freer<git_repository_free>>;
        using Index = std::unique_ptr<git_index, Freer<git_index_free>>;
        using Commit = std::unique_ptr<git_commit, Freer<git_commit_free>>;
        using Tree = std::unique_ptr<git_tree, Freer<git_tree_free>>;
        using TreeEntry = std::unique_ptr<git_tree_entry, Freer<git_tree_entry_free>>;
        using Blob = std::unique_ptr<git_blob, Freer<git_blob_free>>;
        using Diff = std::unique_ptr<git_diff, Freer<git_diff_free>>;
        using Signature = std::unique_ptr<git_signature, Freer<git_signature_free>>;

        int require( int result, std::string_view what )
        {
            if ( result < 0 )
            {
                const git_error* error = git_error_last();

                throw std::runtime_error( std::format( "{}: {}", what, error != nullptr && error->message != nullptr ? error->message : "no reason given" ) );
            }

            return result;
        }

        std::string utf8Of( const fs::path& path )
        {
            const std::u8string text = path.generic_u8string();

            return std::string( text.begin(), text.end() );
        }

        /// With the platform's own separators, the only ones Windows takes in an extended path.
        fs::path pathOf( std::string_view text )
        {
            return fs::path( std::u8string( text.begin(), text.end() ) ).make_preferred();
        }

        /// The folder in the form that reaches paths over 260 characters on Windows.
        fs::path extended( const fs::path& path )
        {
#if defined( _WIN32 )
            const std::wstring text = fs::absolute( path ).lexically_normal().make_preferred().wstring();

            if ( text.starts_with( L"\\\\?\\" ) )
            {
                return path;
            }

            return text.starts_with( L"\\\\" ) ? fs::path( L"\\\\?\\UNC\\" + text.substr( 2 ) ) : fs::path( L"\\\\?\\" + text );
#else
            return fs::absolute( path ).lexically_normal();
#endif
        }

        fs::file_type typeOf( const fs::path& path )
        {
            std::error_code error;

            return fs::symlink_status( path, error ).type();
        }

        /// libgit2 for this process: none of the person's git configuration is read, and each write is on the disk before
        /// the next depends on it, so a power cut leaves the versions before it readable.
        void startLibrary()
        {
            static const bool started = []
            {
                require( git_libgit2_init(), "history could not be started" );

                for ( const int level : { GIT_CONFIG_LEVEL_PROGRAMDATA, GIT_CONFIG_LEVEL_SYSTEM, GIT_CONFIG_LEVEL_XDG, GIT_CONFIG_LEVEL_GLOBAL } )
                {
                    require( git_libgit2_opts( GIT_OPT_SET_SEARCH_PATH, level, "" ), "history could not be started" );
                }

                // A project on a removable or shared drive belongs to another user, and nothing here runs what a
                // repository names.
                require( git_libgit2_opts( GIT_OPT_SET_OWNER_VALIDATION, 0 ), "history could not be started" );
                require( git_libgit2_opts( GIT_OPT_ENABLE_FSYNC_GITDIR, 1 ), "history could not be started" );

                return true;
            }();

            static_cast<void>( started );
        }

        void clearStaleLocks( const fs::path& directory )
        {
            for ( const fs::path& lock : { directory / "index.lock", directory / "HEAD.lock", directory / "config.lock",
                directory / "refs" / "heads" / ( std::string( kLine ) + ".lock" ) } )
            {
                std::error_code error;
                const auto written = fs::last_write_time( lock, error );

                if ( !error && fs::file_time_type::clock::now() - written > kStaleLock )
                {
                    fs::remove( lock, error );
                }
            }
        }

        fs::path directoryOf( const fs::path& root )
        {
            return extended( root ) / ".mila" / "History";
        }

        /// The history's repository, or null when the project has none yet and it is not to be made.
        Repository open( const fs::path& root, bool make )
        {
            startLibrary();

            const fs::path mila = extended( root ) / MilaFolder::kName;
            const fs::path directory = directoryOf( root );

            for ( const fs::path& each : { mila, directory } )
            {
                const fs::file_type type = typeOf( each );

                if ( type != fs::file_type::not_found && type != fs::file_type::directory )
                {
                    throw std::runtime_error( std::format( "'{}' is not a folder of the project's own, so no history is kept there", utf8Of( each.filename() ) ) );
                }
            }

            // libgit2 takes no extended path, and its own files are never deep.
            const std::string name = utf8Of( fs::absolute( root ).lexically_normal() / ".mila" / "History" );
            git_repository* opened = nullptr;

            if ( fs::exists( directory / "HEAD" ) )
            {
                clearStaleLocks( directory );
                require( git_repository_open_bare( &opened, name.c_str() ), "the project's history could not be opened" );

                return Repository( opened );
            }

            if ( !make )
            {
                return nullptr;
            }

            if ( typeOf( extended( root ) ) != fs::file_type::directory )
            {
                throw std::runtime_error( "the project's folder is not there" );
            }

            fs::create_directories( MilaFolder::make( extended( root ) ) / "History" );

            git_repository_init_options options;
            require( git_repository_init_options_init( &options, GIT_REPOSITORY_INIT_OPTIONS_VERSION ), "the project's history could not be made" );
            options.flags = GIT_REPOSITORY_INIT_BARE | GIT_REPOSITORY_INIT_MKPATH;
            options.initial_head = kLine;
            require( git_repository_init_ext( &opened, name.c_str(), &options ), "the project's history could not be made" );

            return Repository( opened );
        }

        std::string textOf( const git_oid& id )
        {
            std::array<char, GIT_OID_MAX_HEXSIZE + 1> text{};
            git_oid_tostr( text.data(), text.size(), &id );

            return text.data();
        }

        std::optional<git_oid> latest( git_repository* repository )
        {
            git_oid id;
            const int found = git_reference_name_to_id( &id, repository, "HEAD" );

            if ( found == GIT_ENOTFOUND || found == GIT_EUNBORNBRANCH )
            {
                return std::nullopt;
            }

            require( found, "the project's latest version could not be read" );

            return id;
        }

        Commit commitOf( git_repository* repository, const git_oid& id )
        {
            git_commit* commit = nullptr;
            require( git_commit_lookup( &commit, repository, &id ), "a version of the project could not be read" );

            return Commit( commit );
        }

        Commit commitOf( git_repository* repository, std::string_view id )
        {
            git_oid oid;
            git_commit* commit = nullptr;

            // The whole id: a shortened one could come to name another version.
            if ( id.size() != GIT_OID_SHA1_HEXSIZE || git_oid_fromstrn( &oid, id.data(), id.size() ) != 0
                || git_commit_lookup( &commit, repository, &oid ) == GIT_ENOTFOUND )
            {
                throw std::runtime_error( std::format( "the project's history has no version '{}'", id ) );
            }

            git_commit_free( commit );

            return commitOf( repository, oid );
        }

        Tree treeOf( const git_commit* commit )
        {
            git_tree* tree = nullptr;
            require( git_commit_tree( &tree, commit ), "a version's files could not be read" );

            return Tree( tree );
        }

        Diff differences( git_repository* repository, git_tree* from, git_tree* to )
        {
            git_diff_options options;
            require( git_diff_options_init( &options, GIT_DIFF_OPTIONS_VERSION ), "two versions could not be compared" );
            options.flags = GIT_DIFF_INCLUDE_TYPECHANGE | GIT_DIFF_SKIP_BINARY_CHECK;

            git_diff* diff = nullptr;
            require( git_diff_tree_to_tree( &diff, repository, from, to, &options ), "two versions could not be compared" );

            return Diff( diff );
        }

        FileChange changeOf( const git_diff_delta& delta )
        {
            switch ( delta.status )
            {
                case GIT_DELTA_ADDED:
                    return { delta.new_file.path, FileChange::Kind::Added };
                case GIT_DELTA_DELETED:
                    return { delta.old_file.path, FileChange::Kind::Removed };
                default:
                    return { delta.new_file.path, FileChange::Kind::Changed };
            }
        }

        // ---- What a version says of itself ----

        void addField( std::string& message, std::string_view name, std::string_view value )
        {
            if ( value.empty() )
            {
                return;
            }

            std::string line( value );
            std::ranges::replace_if( line, []( char c ) { return static_cast<unsigned char>( c ) < 32; }, ' ' );
            message += std::format( "Mila-{}: {}\n", name, line );
        }

        std::string messageOf( const VersionOrigin& origin, std::string_view restored_from )
        {
            std::string message = restored_from.empty() ? "Change\n\n" : "Restore\n\n";
            addField( message, "By", origin.by_mila ? "mila" : "person" );
            addField( message, "Chat", origin.chat );
            addField( message, "Call", origin.call );
            addField( message, "Model", origin.model );
            addField( message, "Step", origin.step );
            addField( message, "Restored", restored_from );

            return message;
        }

        HistoryVersion versionOf( const git_commit* commit )
        {
            HistoryVersion version;
            version.id = textOf( *git_commit_id( commit ) );
            version.time = std::chrono::sys_seconds( std::chrono::seconds( git_commit_time( commit ) ) );

            if ( git_commit_parentcount( commit ) > 0 )
            {
                version.parent = textOf( *git_commit_parent_id( commit, 0 ) );
            }

            for ( const auto part : std::views::split( std::string_view( git_commit_message_raw( commit ) ), '\n' ) )
            {
                const std::string_view line( part.begin(), part.end() );

                for ( const auto& [ name, field ] : { std::pair{ std::string_view( "Mila-Chat: " ), &version.origin.chat },
                    std::pair{ std::string_view( "Mila-Call: " ), &version.origin.call },
                    std::pair{ std::string_view( "Mila-Model: " ), &version.origin.model },
                    std::pair{ std::string_view( "Mila-Step: " ), &version.origin.step },
                    std::pair{ std::string_view( "Mila-Restored: " ), &version.restored_from } } )
                {
                    if ( line.starts_with( name ) )
                    {
                        *field = line.substr( name.size() );
                    }
                }

                version.origin.by_mila = version.origin.by_mila || line == "Mila-By: mila";
            }

            return version;
        }

        // ---- The project's files as they are ----

        /// A file as the folder shows it, before its contents are read.
        struct Seen
        {
            fs::path file;
            std::uint64_t bytes{ 0 };
            git_index_time time{};
            bool link{ false };
            bool runnable{ false };
        };

        using Files = std::map<std::string, Seen, std::less<>>;
        using Reasons = std::map<std::string, std::string, std::less<>>;

        std::optional<Seen> seenAt( const fs::path& file, fs::file_time_type now )
        {
            std::error_code error;
            const fs::file_status status = fs::symlink_status( file, error );
            Seen seen{ .file = file };

            if ( status.type() == fs::file_type::symlink )
            {
                seen.link = true;

                return seen;
            }

            if ( status.type() != fs::file_type::regular )
            {
                return std::nullopt;
            }

            seen.bytes = fs::file_size( file, error );
            const auto written = fs::last_write_time( file, error );

            // A zero time matches no file's, so this one is read again whatever it shows.
            if ( !error && now - written > kTooRecent )
            {
                const auto since = written.time_since_epoch();
                const auto seconds = std::chrono::floor<std::chrono::seconds>( since );
                seen.time.seconds = static_cast<std::int32_t>( static_cast<std::uint32_t>( seconds.count() ) );
                seen.time.nanoseconds = static_cast<std::uint32_t>( std::chrono::duration_cast<std::chrono::nanoseconds>( since - seconds ).count() );
            }

            seen.runnable = ( status.permissions() & fs::perms::owner_exec ) != fs::perms::none;

            return seen;
        }

        void walk( const fs::path& root, const fs::path& folder, const std::string& under, fs::file_time_type now, Files& files, Reasons& left_out,
            const std::stop_token& stop )
        {
            const IgnoreRules rules = IgnoreRules::forFolder( root, under );
            std::error_code error;
            fs::directory_iterator entry( folder, error );

            for ( const fs::directory_iterator end; !error && entry != end && !stop.stop_requested(); entry.increment( error ) )
            {
                const std::string name = utf8Of( entry->path().filename() );
                const std::string path = under.empty() ? name : under + "/" + name;

                // A junction or a mounted folder is neither a folder nor a file here, so nothing outside is entered.
                const bool is_folder = typeOf( entry->path() ) == fs::file_type::directory;

                if ( IgnoreRules::alwaysHidden( name ) || rules.ignores( path, is_folder ) )
                {
                    continue;
                }

                if ( is_folder )
                {
                    walk( root, entry->path(), path, now, files, left_out, stop );
                }
                else if ( auto seen = seenAt( entry->path(), now ) )
                {
                    files.emplace( path, std::move( *seen ) );
                }
            }

            if ( error )
            {
                left_out.emplace( under.empty() ? "." : under, "the folder could not be read" );
            }
        }

        /// Whether a recorded path the walk did not come to is still there under that very name: an ignored file is, and
        /// one whose name changed only in case, or that a link now leads to, is not.
        bool isStillThere( const fs::path& root, const std::string& path, bool link )
        {
            const fs::path file = root / pathOf( path );
            const fs::path real = link ? file.parent_path() : file;
            std::error_code error;
            const fs::path found = fs::canonical( real, error );

            return !error && typeOf( file ) != fs::file_type::not_found && utf8Of( found ) == utf8Of( fs::canonical( root, error ) / real.lexically_relative( root ) );
        }

        std::optional<std::string> bytesOf( const Seen& seen )
        {
            if ( seen.link )
            {
                std::error_code error;
                const fs::path target = fs::read_symlink( seen.file, error );

                return error ? std::nullopt : std::optional( utf8Of( target ) );
            }

            std::ifstream in( seen.file, std::ios::binary );

            if ( !in )
            {
                return std::nullopt;
            }

            std::string bytes( static_cast<std::size_t>( seen.bytes ), '\0' );
            in.read( bytes.data(), static_cast<std::streamsize>( bytes.size() ) );

            // Shorter or longer than it was a moment ago: it is being written.
            if ( static_cast<std::size_t>( in.gcount() ) != bytes.size() || in.bad() || in.peek() != std::ifstream::traits_type::eof() )
            {
                return std::nullopt;
            }

            return bytes;
        }

        /// The index, the last version's files when it is missing or cannot be read.
        Index indexOf( git_repository* repository, const fs::path& directory )
        {
            git_index* opened = nullptr;
            std::error_code error;
            const bool there = fs::exists( directory / "index", error );
            const int result = git_repository_index( &opened, repository );

            if ( there && result == 0 )
            {
                return Index( opened );
            }

            git_index_free( opened );
            fs::remove( directory / "index", error );
            require( git_repository_index( &opened, repository ), "the project's history could not be read" );
            Index index( opened );

            if ( const auto head = latest( repository ) )
            {
                const Commit commit = commitOf( repository, *head );
                const Tree tree = treeOf( commit.get() );
                require( git_index_read_tree( index.get(), tree.get() ), "the project's latest version could not be read" );
            }

            return index;
        }

        /// The most a version may take: of each file, and of the drive's free space.
        struct Limits
        {
            std::uint64_t file_bytes;
            std::uint64_t free_space_parts;
        };

        ProjectHistory::Recorded recordInto( git_repository* repository, const fs::path& root, const Limits& limits,
            const VersionOrigin& origin, std::string_view restored_from, const std::stop_token& stop = {} )
        {
            ProjectHistory::Recorded recorded;
            const fs::path base = extended( root );
            const auto now = fs::file_time_type::clock::now();

            Files files;
            walk( base, base, {}, now, files, recorded.left_out, stop );

            if ( stop.stop_requested() )
            {
                recorded.stopped = true;

                return recorded;
            }

            const Index index = indexOf( repository, directoryOf( root ) );
            std::vector<std::string> gone;

            for ( std::size_t at = 0; at < git_index_entrycount( index.get() ); ++at )
            {
                const git_index_entry* entry = git_index_get_byindex( index.get(), at );

                if ( files.contains( std::string_view( entry->path ) ) )
                {
                    continue;
                }

                if ( !isStillThere( base, entry->path, entry->mode == GIT_FILEMODE_LINK ) )
                {
                    gone.emplace_back( entry->path );
                }
                else if ( auto seen = seenAt( base / pathOf( entry->path ), now ) )
                {
                    files.emplace( entry->path, std::move( *seen ) );
                }
                else
                {
                    gone.emplace_back( entry->path );
                }
            }

            // Removed first, so a file that became a folder, or the other way, leaves its name free.
            for ( const std::string& path : gone )
            {
                require( git_index_remove( index.get(), path.c_str(), 0 ), "a removed file could not be recorded" );
            }

            struct Differing
            {
                const Seen* seen;
                git_index_entry entry;
            };

            std::vector<Differing> differing;
            std::uint64_t bytes_to_keep = 0;

            for ( const auto& [ path, seen ] : files )
            {
                if ( seen.bytes > limits.file_bytes )
                {
                    recorded.left_out.emplace( path, std::format( "it is larger than {} MB", limits.file_bytes / ( 1024 * 1024 ) ) );

                    continue;
                }

                const git_index_entry* had = git_index_get_bypath( index.get(), path.c_str(), 0 );
                git_index_entry entry{};
                entry.path = path.c_str();
                entry.file_size = static_cast<std::uint32_t>( seen.bytes );
                entry.mtime = seen.time;

#if defined( _WIN32 )
                const bool runnable = had != nullptr && had->mode == GIT_FILEMODE_BLOB_EXECUTABLE;
#else
                const bool runnable = seen.runnable;
#endif
                entry.mode = seen.link ? GIT_FILEMODE_LINK : runnable ? GIT_FILEMODE_BLOB_EXECUTABLE : GIT_FILEMODE_BLOB;

                if ( had != nullptr && !seen.link && entry.mtime.seconds != 0 && had->file_size == entry.file_size && had->mode == entry.mode
                    && had->mtime.seconds == entry.mtime.seconds && had->mtime.nanoseconds == entry.mtime.nanoseconds )
                {
                    continue;
                }

                differing.push_back( { &seen, entry } );
                bytes_to_keep += seen.bytes;
            }

            std::error_code unread;
            const fs::space_info drive = fs::space( base, unread );

            if ( !unread && bytes_to_keep > drive.available / limits.free_space_parts )
            {
                throw std::runtime_error( "the drive has too little free space for it" );
            }

            for ( auto& [ seen, entry ] : differing )
            {
                // The files kept so far stay in the index, so the next record goes on from them.
                if ( stop.stop_requested() )
                {
                    recorded.stopped = true;

                    break;
                }

                const std::string path = entry.path;
                const std::optional<std::string> bytes = bytesOf( *seen );

                if ( !bytes )
                {
                    recorded.left_out.emplace( path, "another program is using it, or it could not be read" );

                    continue;
                }

                require( git_blob_create_from_buffer( &entry.id, repository, bytes->data(), bytes->size() ), "a file could not be recorded" );

                if ( git_index_add( index.get(), &entry ) != 0 )
                {
                    recorded.left_out.emplace( path, "its name cannot be recorded" );
                }
            }

            require( git_index_write( index.get() ), "the project's version could not be written" );

            if ( recorded.stopped )
            {
                return recorded;
            }

            git_oid tree_id;
            require( git_index_write_tree( &tree_id, index.get() ), "the project's version could not be written" );

            const auto head = latest( repository );
            Commit parent;

            if ( head )
            {
                parent = commitOf( repository, *head );

                if ( git_oid_equal( git_commit_tree_id( parent.get() ), &tree_id ) != 0 )
                {
                    return recorded;
                }
            }

            git_tree* tree = nullptr;
            require( git_tree_lookup( &tree, repository, &tree_id ), "the project's version could not be written" );
            const Tree held( tree );

            const auto time = std::chrono::duration_cast<std::chrono::seconds>( std::chrono::system_clock::now().time_since_epoch() ).count();
            git_signature* signature = nullptr;
            require( git_signature_new( &signature, origin.by_mila ? "Mila" : "You", "history@mila.invalid", time, 0 ), "the project's version could not be written" );
            const Signature signed_by( signature );

            git_oid id;
            const git_commit* parents[] = { parent.get() };
            require( git_commit_create( &id, repository, "HEAD", signature, signature, nullptr, messageOf( origin, restored_from ).c_str(), tree,
                parent ? 1 : 0, parents ), "the project's version could not be written" );
            recorded.version = textOf( id );

            return recorded;
        }

        // ---- Putting files back ----

        /// Whether a path from the history names a file of the project's: the history lies in a folder others may have
        /// written, so its paths are checked as any other input is.
        bool isProjectPath( std::string_view path )
        {
            for ( const auto part : std::views::split( path, '/' ) )
            {
                const std::string_view name( part.begin(), part.end() );

                if ( name.empty() || name == "." || name == ".." || IgnoreRules::alwaysHidden( name )
#if defined( _WIN32 )
                    || name.find_first_of( "\\:" ) != std::string_view::npos
#endif
                )
                {
                    return false;
                }
            }

            return true;
        }

        bool isAsked( std::string_view path, std::span<const std::string> asked )
        {
            return asked.empty() || std::ranges::any_of( asked, [ path ]( std::string_view each )
                {
                    while ( each.ends_with( '/' ) )
                    {
                        each.remove_suffix( 1 );
                    }

                    return path == each || ( path.starts_with( each ) && path.size() > each.size() && path[ each.size() ] == '/' );
                } );
        }

        /// Whether a version's own ignore rules leave @p path out, so that its not holding the file does not say the file
        /// was not there.
        bool isLeftOutBy( git_repository* repository, const git_tree* files, const std::string& path )
        {
            IgnoreRules rules = IgnoreRules::defaults();

            for ( std::size_t slash = 0;; )
            {
                const std::string base = path.substr( 0, slash );
                git_tree_entry* entry = nullptr;

                if ( git_tree_entry_bypath( &entry, files, ( base.empty() ? ".gitignore" : base + "/.gitignore" ).c_str() ) == 0 )
                {
                    const TreeEntry owned( entry );
                    git_blob* found = nullptr;

                    if ( git_blob_lookup( &found, repository, git_tree_entry_id( entry ) ) == 0 )
                    {
                        const Blob blob( found );
                        rules.add( { static_cast<const char*>( git_blob_rawcontent( found ) ), static_cast<std::size_t>( git_blob_rawsize( found ) ) }, base );
                    }
                }

                slash = path.find( '/', slash == 0 ? 0 : slash + 1 );

                if ( slash == std::string::npos )
                {
                    return rules.ignoresWithin( path, false );
                }
            }
        }

        /// Whether every folder above @p path, those that exist, is a folder of the project's own and no link.
        bool foldersAreOwn( const fs::path& root, const fs::path& path )
        {
            for ( fs::path folder = path.parent_path(); folder != root && folder.has_relative_path(); folder = folder.parent_path() )
            {
                const fs::file_type type = typeOf( folder );

                if ( type != fs::file_type::directory && type != fs::file_type::not_found )
                {
                    return false;
                }
            }

            return true;
        }

        void removeFile( const fs::path& root, const fs::path& file )
        {
            if ( !fs::remove( file ) )
            {
                throw std::runtime_error( "it could not be removed" );
            }

            // The folders this left empty go too: the version being put back did not have them.
            std::error_code error;

            for ( fs::path folder = file.parent_path(); folder != root && fs::is_empty( folder, error ) && !error; folder = folder.parent_path() )
            {
                if ( !fs::remove( folder, error ) )
                {
                    break;
                }
            }
        }

        void writeFile( git_repository* repository, const Mila::Agents::ToolGrant& grant, const fs::path& file, const git_diff_file& wanted )
        {
            git_blob* found = nullptr;
            require( git_blob_lookup( &found, repository, &wanted.id ), "its contents could not be read" );
            const Blob blob( found );
            const std::string_view bytes( static_cast<const char*>( git_blob_rawcontent( found ) ), static_cast<std::size_t>( git_blob_rawsize( found ) ) );

            // Written through, a link would change the file it leads to.
            if ( typeOf( file ) == fs::file_type::symlink )
            {
                fs::remove( file );
            }

            if ( wanted.mode == GIT_FILEMODE_LINK )
            {
                fs::create_directories( file.parent_path() );
                fs::remove( file );
                const fs::path target = pathOf( bytes );
                std::error_code error;

                if ( fs::is_directory( file.parent_path() / target, error ) )
                {
                    fs::create_directory_symlink( target, file );
                }
                else
                {
                    fs::create_symlink( target, file );
                }

                return;
            }

            grant.openFileToWrite( wanted.path, true ).replace( bytes );

#if !defined( _WIN32 )
            const fs::perms may_run = fs::perms::owner_exec | fs::perms::group_exec | fs::perms::others_exec;
            const fs::perms now = fs::status( file ).permissions();

            if ( wanted.mode != GIT_FILEMODE_BLOB_EXECUTABLE )
            {
                fs::permissions( file, now & ~may_run );
            }
            else
            {
                // Whoever may read it may run it, as git sets it.
                fs::permissions( file, now | static_cast<fs::perms>( ( static_cast<unsigned>( now ) & 0444U ) >> 2 ) );
            }
#endif
        }
    }

    ProjectHistory::ProjectHistory( std::filesystem::path root, std::uint64_t most_file_bytes, std::uint64_t free_space_parts )
        : root_( std::filesystem::absolute( root ).lexically_normal() ), most_file_bytes_( most_file_bytes ), free_space_parts_( free_space_parts )
    {
        // Without a separator at its end, so it compares equal to the parent of what is in it.
        if ( !root_.has_filename() && root_.has_relative_path() )
        {
            root_ = root_.parent_path();
        }
    }

    ProjectHistory::Recorded ProjectHistory::record( const VersionOrigin& origin, std::stop_token stop )
    {
        const std::scoped_lock lock( mutex_ );
        const Repository repository = open( root_, true );

        return recordInto( repository.get(), root_, { most_file_bytes_, free_space_parts_ }, origin, {}, stop );
    }

    ProjectHistory::Restored ProjectHistory::restore( std::string_view version, std::span<const std::string> paths, const VersionOrigin& origin )
    {
        const std::scoped_lock lock( mutex_ );
        const Repository repository = open( root_, false );

        if ( !repository )
        {
            throw std::runtime_error( "the project has no history yet" );
        }

        const Commit wanted = commitOf( repository.get(), version );
        Restored restored;
        const Recorded before = recordInto( repository.get(), root_, { most_file_bytes_, free_space_parts_ }, {}, {} );
        restored.saved_first = before.version;

        const Commit now = commitOf( repository.get(), latest( repository.get() ).value() );
        const Tree now_files = treeOf( now.get() );
        const Tree wanted_files = treeOf( wanted.get() );
        const Diff diff = differences( repository.get(), now_files.get(), wanted_files.get() );
        const fs::path root = extended( root_ );
        const Mila::Agents::ToolGrant grant( { { root_, Mila::Agents::FolderAccess::ReadWrite } }, false );

        // Files are removed before any is written, so a name that is a file in one version and a folder in the other,
        // or that differs only in case, is free when it is needed.
        for ( const bool removing : { true, false } )
        {
            for ( std::size_t at = 0; at < git_diff_num_deltas( diff.get() ); ++at )
            {
                const git_diff_delta& delta = *git_diff_get_delta( diff.get(), at );
                const FileChange change = changeOf( delta );

                if ( ( change.kind == FileChange::Kind::Removed ) != removing || !isAsked( change.path, paths ) )
                {
                    continue;
                }

                const fs::path file = root / pathOf( change.path );

                if ( const auto reason = before.left_out.find( change.path ); reason != before.left_out.end() )
                {
                    restored.not_restored.emplace( change.path, reason->second );

                    continue;
                }

                if ( !isProjectPath( change.path ) || !foldersAreOwn( root, file ) )
                {
                    restored.not_restored.emplace( change.path, "it would lie outside the project" );

                    continue;
                }

                if ( removing && isLeftOutBy( repository.get(), wanted_files.get(), change.path ) )
                {
                    continue;
                }

                if ( change.kind == FileChange::Kind::Added && typeOf( file ) != fs::file_type::not_found )
                {
                    restored.not_restored.emplace( change.path, "a file the history does not hold is there now" );

                    continue;
                }

                try
                {
                    if ( removing )
                    {
                        removeFile( root, file );
                    }
                    else
                    {
                        writeFile( repository.get(), grant, file, delta.new_file );
                    }

                    restored.files.push_back( change );
                }
                catch ( const std::exception& error )
                {
                    restored.not_restored.emplace( change.path, error.what() );
                }
            }
        }

        std::ranges::sort( restored.files, {}, &FileChange::path );
        restored.version = recordInto( repository.get(), root_, { most_file_bytes_, free_space_parts_ }, origin, textOf( *git_commit_id( wanted.get() ) ) ).version;

        return restored;
    }

    std::vector<HistoryVersion> ProjectHistory::versions( std::size_t most, std::string_view path ) const
    {
        const std::scoped_lock lock( mutex_ );
        std::vector<HistoryVersion> versions;
        const Repository repository = open( root_, false );
        std::optional<git_oid> next = repository ? latest( repository.get() ) : std::nullopt;

        // The file as a version holds it: its contents and its mode, or nothing.
        const auto held = [ name = std::string( path ) ]( const git_commit* commit ) -> std::optional<std::pair<std::string, int>>
        {
            const Tree tree = treeOf( commit );
            git_tree_entry* entry = nullptr;

            if ( git_tree_entry_bypath( &entry, tree.get(), name.c_str() ) != 0 )
            {
                return std::nullopt;
            }

            const TreeEntry owned( entry );

            return std::pair{ textOf( *git_tree_entry_id( entry ) ), static_cast<int>( git_tree_entry_filemode( entry ) ) };
        };

        while ( next && versions.size() < most )
        {
            const Commit commit = commitOf( repository.get(), *next );
            const Commit parent = git_commit_parentcount( commit.get() ) > 0 ? commitOf( repository.get(), *git_commit_parent_id( commit.get(), 0 ) ) : nullptr;

            if ( path.empty() || held( commit.get() ) != ( parent ? held( parent.get() ) : std::nullopt ) )
            {
                versions.push_back( versionOf( commit.get() ) );
            }

            next = parent ? std::optional( *git_commit_id( parent.get() ) ) : std::nullopt;
        }

        return versions;
    }

    std::vector<FileChange> ProjectHistory::changes( std::string_view version ) const
    {
        const std::scoped_lock lock( mutex_ );
        const Repository repository = open( root_, false );

        if ( !repository )
        {
            throw std::runtime_error( "the project has no history yet" );
        }

        const Commit commit = commitOf( repository.get(), version );
        const Tree files = treeOf( commit.get() );
        const Tree before = git_commit_parentcount( commit.get() ) > 0
            ? treeOf( commitOf( repository.get(), *git_commit_parent_id( commit.get(), 0 ) ).get() ) : nullptr;
        const Diff diff = differences( repository.get(), before.get(), files.get() );
        std::vector<FileChange> changes;

        for ( std::size_t at = 0; at < git_diff_num_deltas( diff.get() ); ++at )
        {
            changes.push_back( changeOf( *git_diff_get_delta( diff.get(), at ) ) );
        }

        return changes;
    }
}
