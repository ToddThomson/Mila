/**
 * @file MxcProgramContainer.Apple.cpp
 * @brief Agents.MxcProgramContainer's bodies on macOS.
 */

module;

#include <crt_externs.h>
#include <errno.h>
#include <fcntl.h>
#include <fts.h>
#include <poll.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

module Agents.MxcProgramContainer;

import std;
import nlohmann.json;
import Agents.ContainedRun;
import Agents.FolderAccess;
import Agents.GrantFolder;
import Agents.ProgramContainer;
import Agents.ProgramResult;
import Networking.PublicProxy;

namespace Mila::Agents
{
    namespace
    {
        // The only version whose layouts mila-program-host mirrors.
        constexpr std::string_view kVersion = "1.3.0";

        constexpr std::string_view kHostName = "mila-program-host";

        class Descriptor
        {
        public:

            Descriptor() = default;

            explicit Descriptor( int value ) : value_( value )
            {
            }

            Descriptor( Descriptor&& other ) noexcept : value_( std::exchange( other.value_, -1 ) )
            {
            }

            Descriptor& operator=( Descriptor&& other ) noexcept
            {
                if ( this != &other )
                {
                    close();
                    value_ = std::exchange( other.value_, -1 );
                }

                return *this;
            }

            Descriptor( const Descriptor& ) = delete;
            Descriptor& operator=( const Descriptor& ) = delete;

            ~Descriptor()
            {
                close();
            }

            void close() noexcept
            {
                if ( value_ >= 0 )
                {
                    ::close( std::exchange( value_, -1 ) );
                }
            }

            [[nodiscard]] int get() const noexcept
            {
                return value_;
            }

        private:

            int value_{ -1 };
        };

        struct Pipe
        {
            Descriptor read;
            Descriptor write;
        };

        std::string systemMessage( int error )
        {
            return std::generic_category().message( error );
        }

        /// A pipe whose ends no other program this process starts inherits: the host's life line must have one holder.
        Pipe makePipe()
        {
            int ends[ 2 ]{ -1, -1 };

            if ( ::pipe( ends ) != 0 )
            {
                throw std::runtime_error( std::format( "the program could not be started: {}", systemMessage( errno ) ) );
            }

            fcntl( ends[ 0 ], F_SETFD, FD_CLOEXEC );
            fcntl( ends[ 1 ], F_SETFD, FD_CLOEXEC );

            return Pipe{ Descriptor( ends[ 0 ] ), Descriptor( ends[ 1 ] ) };
        }

        struct HostProcess
        {
            pid_t process{ -1 };
            Descriptor input;
            Descriptor output;
            Descriptor errors;
            Descriptor result;
        };

        /// Starts mila-program-host with nothing of this process's but the four pipes, and an empty environment.
        HostProcess startHost( const std::filesystem::path& host, const std::vector<std::string>& arguments )
        {
            Pipe input = makePipe();
            Pipe output = makePipe();
            Pipe errors = makePipe();
            Pipe result = makePipe();

            // A write to a host that has ended is an error to read, never a signal that ends Mila.
            fcntl( input.write.get(), F_SETNOSIGPIPE, 1 );

            posix_spawn_file_actions_t actions{};
            posix_spawnattr_t attributes{};
            posix_spawn_file_actions_init( &actions );
            posix_spawnattr_init( &attributes );
            posix_spawnattr_setflags( &attributes, POSIX_SPAWN_CLOEXEC_DEFAULT );
            posix_spawn_file_actions_adddup2( &actions, input.read.get(), 0 );
            posix_spawn_file_actions_adddup2( &actions, output.write.get(), 1 );
            posix_spawn_file_actions_adddup2( &actions, errors.write.get(), 2 );
            posix_spawn_file_actions_adddup2( &actions, result.write.get(), 3 );

            std::vector<char*> argv;
            argv.push_back( const_cast<char*>( host.c_str() ) );

            for ( const std::string& argument : arguments )
            {
                argv.push_back( const_cast<char*>( argument.c_str() ) );
            }

            argv.push_back( nullptr );

            char* environment[] = { nullptr };
            HostProcess started;
            const int failed = posix_spawn( &started.process, host.c_str(), &actions, &attributes, argv.data(), environment );
            posix_spawn_file_actions_destroy( &actions );
            posix_spawnattr_destroy( &attributes );

            if ( failed != 0 )
            {
                throw std::runtime_error( std::format( "the program could not be started: {}", systemMessage( failed ) ) );
            }

            started.input = std::move( input.write );
            started.output = std::move( output.read );
            started.errors = std::move( errors.read );
            started.result = std::move( result.read );

            return started;
        }

        int reap( pid_t process )
        {
            int status = 0;

            while ( waitpid( process, &status, 0 ) < 0 && errno == EINTR )
            {
            }

            return WIFEXITED( status ) ? WEXITSTATUS( status ) : -1;
        }

        void writeAll( int descriptor, std::string_view bytes )
        {
            while ( !bytes.empty() )
            {
                const ssize_t written = write( descriptor, bytes.data(), bytes.size() );

                if ( written < 0 && errno == EINTR )
                {
                    continue;
                }

                if ( written <= 0 )
                {
                    return;
                }

                bytes.remove_prefix( static_cast<std::size_t>( written ) );
            }
        }

        struct Drained
        {
            std::string kept;
            std::uint64_t dropped{ 0 };
        };

        /// Read to the end and kept up to a cap, the rest read and dropped so the program never blocks on a full pipe.
        void drain( int descriptor, std::size_t cap, Drained& drained )
        {
            std::array<char, 16 * 1024> buffer{};

            for ( ;; )
            {
                const ssize_t count = read( descriptor, buffer.data(), buffer.size() );

                if ( count < 0 && errno == EINTR )
                {
                    continue;
                }

                if ( count <= 0 )
                {
                    return;
                }

                const std::size_t room = cap > drained.kept.size() ? cap - drained.kept.size() : 0;
                const std::size_t kept = std::min( room, static_cast<std::size_t>( count ) );
                drained.kept.append( buffer.data(), kept );
                drained.dropped += static_cast<std::uint64_t>( count ) - kept;
            }
        }

        struct HeldFolder
        {
            std::string path;
            FolderAccess access;
        };

        bool holds( const std::string& folder, const std::string& path )
        {
            return path == folder || ( path.size() > folder.size() && path.starts_with( folder )
                && ( folder.back() == '/' || path[ folder.size() ] == '/' ) );
        }

        /**
         * @brief Every name a run is denied this time: of a file with a name outside the held folders, or in one held to
         *        read where this one is written, or in a folder off limits to it (ContainedPrograms.md 11.3).
         *
         * macOS lists no file's names, so they are counted: each folder is walked, and a file whose names found are as many
         * as its link count has every name inside. A name in an off-limits folder counts as outside, and is not listed,
         * since its folder is denied whole.
         *
         * @return False when the deadline passed or stop was requested first.
         */
        bool findSecondNames( const std::vector<HeldFolder>& held, const std::vector<std::string>& off_limits, std::chrono::steady_clock::time_point deadline,
            const std::stop_token& stop, std::vector<std::string>& denied )
        {
            struct Names
            {
                nlink_t links{ 0 };
                std::vector<std::string> paths;
            };

            std::map<std::pair<dev_t, ino_t>, Names> files;
            std::vector<std::string> walked;

            // A folder within another is walked with it, so each name is counted once.
            for ( const HeldFolder& folder : held )
            {
                const bool within = std::ranges::any_of( held, [&folder]( const HeldFolder& other )
                    {
                        return other.path != folder.path && holds( other.path, folder.path );
                    } );

                if ( !within && std::ranges::find( walked, folder.path ) == walked.end() )
                {
                    walked.push_back( folder.path );
                }
            }

            std::vector<char*> roots;

            for ( std::string& folder : walked )
            {
                roots.push_back( folder.data() );
            }

            roots.push_back( nullptr );

            FTS* walk = fts_open( roots.data(), FTS_PHYSICAL | FTS_NOCHDIR, nullptr );

            if ( walk == nullptr )
            {
                throw std::runtime_error( std::format( "the granted folders could not be checked: {}", systemMessage( errno ) ) );
            }

            const std::unique_ptr<FTS, int ( * )( FTS* )> closing( walk, fts_close );
            std::size_t seen = 0;

            for ( FTSENT* entry = fts_read( walk ); entry != nullptr; entry = fts_read( walk ) )
            {
                if ( ++seen % 1024 == 0 && ( stop.stop_requested() || std::chrono::steady_clock::now() >= deadline ) )
                {
                    return false;
                }

                if ( entry->fts_info != FTS_F || !S_ISREG( entry->fts_statp->st_mode ) || entry->fts_statp->st_nlink < 2 )
                {
                    continue;
                }

                if ( std::ranges::any_of( off_limits, [entry]( const std::string& folder ) { return holds( folder, entry->fts_path ); } ) )
                {
                    continue;
                }

                Names& names = files[ { entry->fts_statp->st_dev, entry->fts_statp->st_ino } ];
                names.links = entry->fts_statp->st_nlink;
                names.paths.emplace_back( entry->fts_path );
            }

            // The deepest folder's access is the one MXC's profile gives a path.
            const auto access = [&held]( const std::string& path )
                {
                    const HeldFolder* deepest = nullptr;

                    for ( const HeldFolder& folder : held )
                    {
                        if ( holds( folder.path, path ) && ( deepest == nullptr || folder.path.size() > deepest->path.size() ) )
                        {
                            deepest = &folder;
                        }
                    }

                    return deepest == nullptr ? FolderAccess::Read : deepest->access;
                };

            for ( const auto& [file, names] : files )
            {
                const bool every_name_inside = names.paths.size() == static_cast<std::size_t>( names.links );
                const bool every_name_written = std::ranges::all_of( names.paths, [&access]( const std::string& path )
                    {
                        return access( path ) == FolderAccess::ReadWrite;
                    } );

                for ( const std::string& path : names.paths )
                {
                    if ( !every_name_inside || ( access( path ) == FolderAccess::ReadWrite && !every_name_written ) )
                    {
                        denied.push_back( path );
                    }
                }
            }

            return true;
        }

        /// The run's own temporary folder, in its home, removed with what is in it once the run has ended.
        class TemporaryFolder
        {
        public:

            explicit TemporaryFolder( const std::filesystem::path& home )
            {
                const std::filesystem::path parent = home / "Temporary";
                std::filesystem::create_directories( parent );
                std::string pattern = ( parent / "run-XXXXXX" ).string();

                if ( mkdtemp( pattern.data() ) == nullptr )
                {
                    throw std::runtime_error( std::format( "the program's temporary folder could not be made: {}", systemMessage( errno ) ) );
                }

                path_ = pattern;
            }

            TemporaryFolder( const TemporaryFolder& ) = delete;
            TemporaryFolder& operator=( const TemporaryFolder& ) = delete;

            ~TemporaryFolder()
            {
                std::error_code ignored;
                std::filesystem::remove_all( path_, ignored );
            }

            [[nodiscard]] const std::filesystem::path& path() const noexcept
            {
                return path_;
            }

        private:

            std::filesystem::path path_;
        };

        std::vector<std::string> offLimits( const ContainedRun& run )
        {
            std::vector<std::string> folders;

            for ( const auto& folder : run.off_limits )
            {
                folders.push_back( folder.string() );
            }

            return folders;
        }

        /// The MXC request for one run, in contract 1.1.0-alpha, the one every platform sends (ContainedPrograms.md 11.2,
        /// 4.10); with a proxy, its port is the run's only way to the network (11.4). With no time left given, the run
        /// has no limit.
        nlohmann::json makeRequest( const ContainedRun& run, const std::vector<std::string>& denied, const std::filesystem::path& temporary,
            std::optional<std::chrono::milliseconds> left, const Mila::Networking::PublicProxy* proxy )
        {
            nlohmann::json read_write = nlohmann::json::array();
            nlohmann::json read_only = nlohmann::json::array();

            for ( const GrantFolder& granted : run.folders )
            {
                ( granted.access == FolderAccess::ReadWrite ? read_write : read_only ).push_back( granted.folder.string() );
            }

            read_write.push_back( run.home.string() );

            std::vector<std::string> denied_paths = offLimits( run );
            denied_paths.insert( denied_paths.end(), denied.begin(), denied.end() );

            // The person's own tools before the system's, as their own PATH has them.
            std::string path;

            for ( const auto& folder : run.program_folders )
            {
                read_only.push_back( folder.string() );
                path += folder.string() + ":";
            }

            const std::filesystem::path home = run.home / "Home";
            std::filesystem::create_directories( home );

            nlohmann::json environment = nlohmann::json::array( {
                "PATH=" + path + "/usr/bin:/bin:/usr/sbin:/sbin",
                "HOME=" + home.string(),
                "TMPDIR=" + temporary.string(),
                "LANG=en_US.UTF-8",
                "SHELL=/bin/zsh" } );

            for ( const std::string& variable : run.environment )
            {
                environment.push_back( variable );
            }

            nlohmann::json request = {
                { "version", "1.1.0-alpha" },
                { "containment", "seatbelt" },
                { "process", {
                    { "commandLine", run.command_line },
                    { "cwd", run.start_folder.string() },
                    { "env", std::move( environment ) } } },
                { "filesystem", { { "readwritePaths", read_write }, { "readonlyPaths", read_only }, { "deniedPaths", denied_paths } } },
                { "network", { { "egress", { { "default", "deny" } } }, { "ingress", { { "default", "deny" }, { "hostLoopback", "deny" } } } } },
                { "ui", { { "disable", true }, { "clipboard", "none" }, { "injection", false } } },
                { "telemetry", { { "enabled", false } } },
            };

            if ( left.has_value() )
            {
                request[ "process" ][ "timeout" ] = left->count();
            }

            if ( proxy != nullptr )
            {
                request[ "runtimeConfig" ] = { { "networkProxy", std::format( "http://127.0.0.1:{}", proxy->port() ) } };
            }

            return request;
        }

        /// The folders a run is held to, for the check of second names: the granted ones, the home it writes, and each
        /// program folder the person can write to.
        std::vector<HeldFolder> heldFolders( const ContainedRun& run )
        {
            std::vector<HeldFolder> held;

            for ( const GrantFolder& granted : run.folders )
            {
                held.push_back( { granted.folder.string(), granted.access } );
            }

            // The home is written by the run, so a cache there that links into the project (pnpm's store) is held.
            held.push_back( { run.home.string(), FolderAccess::ReadWrite } );

            for ( const auto& folder : run.program_folders )
            {
                // A program folder only an administrator can write to cannot be given a second name inside.
                if ( access( folder.c_str(), W_OK ) == 0 )
                {
                    held.push_back( { folder.string(), FolderAccess::Read } );
                }
            }

            return held;
        }

        /// @p text as one word of a POSIX shell, whatever it holds.
        std::string shellWord( std::string_view text )
        {
            std::string word = "'";

            for ( const char character : text )
            {
                word += character == '\'' ? std::string( "'\\''" ) : std::string( 1, character );
            }

            return word + "'";
        }

        /// A file only this user can read or write, made new under @p name; false when it could not be made whole.
        bool writeNewFile( const std::filesystem::path& name, std::string_view bytes, mode_t mode )
        {
            const Descriptor file( ::open( name.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, mode ) );

            if ( file.get() < 0 )
            {
                return false;
            }

            while ( !bytes.empty() )
            {
                const ssize_t written = write( file.get(), bytes.data(), bytes.size() );

                if ( written < 0 && errno == EINTR )
                {
                    continue;
                }

                if ( written <= 0 )
                {
                    return false;
                }

                bytes.remove_prefix( static_cast<std::size_t>( written ) );
            }

            return true;
        }
    }

    MxcProgramContainer::MxcProgramContainer( std::filesystem::path library, std::filesystem::path host )
        : library_( std::move( library ) ), host_( std::move( host ) )
    {
    }

    std::expected<std::shared_ptr<const MxcProgramContainer>, std::string> MxcProgramContainer::open( const std::filesystem::path& library )
    {
        try
        {
            const std::filesystem::path file = std::filesystem::absolute( library );
            const std::filesystem::path host = file.parent_path() / kHostName;

            for ( const std::filesystem::path& needed : { file, host } )
            {
                if ( !std::filesystem::exists( needed ) )
                {
                    throw std::runtime_error( std::format( "'{}' is not there", needed.string() ) );
                }
            }

            HostProcess checking = startHost( host, { "--check", file.string() } );
            checking.input.close();

            Drained reply;
            Drained errors;
            drain( checking.output.get(), 64 * 1024, reply );
            drain( checking.errors.get(), 4 * 1024, errors );

            if ( reap( checking.process ) != 0 )
            {
                throw std::runtime_error( std::format( "MXC's library '{}' could not be loaded: {}", file.string(), errors.kept ) );
            }

            const std::size_t line = reply.kept.find( '\n' );
            const std::string version = reply.kept.substr( 0, line );

            if ( version != kVersion )
            {
                throw std::runtime_error( std::format( "MXC's library is version {}, and this build runs only {}", version, kVersion ) );
            }

            const auto report = nlohmann::json::parse( line == std::string::npos ? std::string( "{}" ) : reply.kept.substr( line + 1 ), nullptr, false );

            const bool has_container = report.is_object() && report.value( "isSupported", false ) && report.contains( "availableMethods" )
                && report[ "availableMethods" ].is_array()
                && std::ranges::count( report[ "availableMethods" ], nlohmann::json( "seatbelt" ) ) > 0;

            if ( !has_container )
            {
                const auto reason = report.is_object() && report.contains( "reason" ) && report[ "reason" ].is_string()
                    ? report[ "reason" ].get<std::string>() : std::string( "it names no reason" );

                throw std::runtime_error( std::format( "this Mac does not run MXC's container: {}", reason ) );
            }

            return std::shared_ptr<const MxcProgramContainer>( new MxcProgramContainer( file, host ) );
        } catch ( const std::exception& error ) {
            return std::unexpected( std::string( error.what() ) );
        }
    }

    ProgramResult MxcProgramContainer::run( const ContainedRun& run, std::stop_token stop ) const
    {
        if ( run.home.empty() )
        {
            throw std::runtime_error( "a program runs only with a home the application gives, where its settings and caches go" );
        }

        const auto deadline = std::chrono::steady_clock::now() + run.time;
        ProgramResult result;

        if ( !findSecondNames( heldFolders( run ), offLimits( run ), deadline, stop, result.withheld ) )
        {
            if ( stop.stop_requested() )
            {
                result.stopped = true;

                return result;
            }

            throw std::runtime_error( "the folders granted are too large to check for files with a second name in the time "
                "the run was given; give it more time" );
        }

        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>( deadline - std::chrono::steady_clock::now() );

        if ( left.count() <= 0 )
        {
            throw std::runtime_error( "checking the folders took all the time the run was given; give it more time" );
        }

        const TemporaryFolder temporary( run.home );
        std::optional<Mila::Networking::PublicProxy> proxy;

        if ( run.network )
        {
            proxy.emplace();
        }

        HostProcess host = startHost( host_, { library_.string() } );

        Drained out;
        Drained errors;
        std::thread out_reader( [&] { drain( host.output.get(), run.output_bytes, out ); } );
        std::thread error_reader( [&] { drain( host.errors.get(), run.output_bytes, errors ); } );

        writeAll( host.input.get(), makeRequest( run, result.withheld, temporary.path(), left, proxy ? &*proxy : nullptr ).dump() + "\n" );

        // The host's word comes once the run has ended and everything it started with it; until then its life line is
        // closed on stop or at the deadline, which asks it to end the run.
        std::string word;
        std::array<char, 1024> buffer{};

        for ( ;; )
        {
            pollfd waiting{ host.result.get(), POLLIN, 0 };
            const int ready = poll( &waiting, 1, 20 );

            if ( ready > 0 )
            {
                const ssize_t count = read( host.result.get(), buffer.data(), buffer.size() );

                if ( count == 0 || ( count < 0 && errno != EINTR ) )
                {
                    break;
                }

                if ( count > 0 )
                {
                    word.append( buffer.data(), static_cast<std::size_t>( count ) );
                }
            }

            if ( host.input.get() < 0 )
            {
                continue;
            }

            if ( stop.stop_requested() )
            {
                result.stopped = true;
                host.input.close();
            }
            else if ( std::chrono::steady_clock::now() >= deadline )
            {
                result.timed_out = true;
                host.input.close();
            }
        }

        out_reader.join();
        error_reader.join();
        host.input.close();
        reap( host.process );

        if ( word.starts_with( "exit " ) )
        {
            std::from_chars( word.data() + 5, word.data() + word.size(), result.exit_code );
        }
        else
        {
            throw std::runtime_error( std::format( "the program could not be started: {}",
                word.starts_with( "error " ) ? word.substr( 6 ) : std::string( "the program that runs it ended early" ) ) );
        }

        result.output = std::move( out.kept );
        result.output_dropped = out.dropped;
        result.errors = std::move( errors.kept );
        result.errors_dropped = errors.dropped;

        if ( proxy )
        {
            result.refused_hosts = proxy->refused();
        }

        return result;
    }

    std::expected<void, std::string> MxcProgramContainer::runInConsole( const ContainedRun& run, std::string_view title ) const
    {
        if ( run.home.empty() )
        {
            return std::unexpected( std::string( "a program runs only with a home the application gives, where its settings and caches go" ) );
        }

        // Its proxy would end with this call, long before the program.
        if ( run.network )
        {
            return std::unexpected( std::string( "a program in a window of its own is given no network" ) );
        }

        try
        {
            std::vector<std::string> denied;

            if ( !findSecondNames( heldFolders( run ), offLimits( run ), std::chrono::steady_clock::now() + run.time, {}, denied ) )
            {
                return std::unexpected( std::string( "the program's folders are too large to check for files with a second name in time" ) );
            }

            // The host removes it once the run has ended; the run cannot outlive this call's view of it otherwise.
            const std::filesystem::path parent = run.home / "Temporary";
            std::filesystem::create_directories( parent );
            std::string pattern = ( parent / "run-XXXXXX" ).string();

            if ( mkdtemp( pattern.data() ) == nullptr )
            {
                return std::unexpected( std::format( "the program's temporary folder could not be made: {}", systemMessage( errno ) ) );
            }

            const std::filesystem::path temporary = pattern;

            // In the person's own temporary folder, which no run reaches (Notebooks/MxcConformance.md 7.8), and never the
            // run's home: a program running there could rewrite the next run's policy before its host read it.
            static std::atomic<unsigned> made{ 0 };
            const unsigned number = made++;
            const std::filesystem::path folder = std::filesystem::temp_directory_path();
            const std::filesystem::path request_file = folder / std::format( "mila-run-{}-{}.json", getpid(), number );
            const std::filesystem::path launcher = folder / std::format( "mila-run-{}-{}.command", getpid(), number );

            // A file's name can hold a terminal's control characters, which the window's title must not carry.
            std::string shown;

            for ( const char character : title )
            {
                const unsigned char code = static_cast<unsigned char>( character );
                shown += code < 0x20 || code == 0x7f ? '?' : character;
            }

            const std::string script = std::format( "#!/bin/sh\nrm -f -- \"$0\"\nexec {} --console {} {} {} {}\n", shellWord( host_.string() ),
                shellWord( request_file.string() ), shellWord( library_.string() ), shellWord( shown ), shellWord( temporary.string() ) );

            std::error_code ignored;

            if ( !writeNewFile( request_file, makeRequest( run, denied, temporary, std::nullopt, nullptr ).dump(), 0600 )
                || !writeNewFile( launcher, script, 0700 ) )
            {
                std::filesystem::remove( request_file, ignored );
                std::filesystem::remove( launcher, ignored );
                std::filesystem::remove_all( temporary, ignored );

                return std::unexpected( std::string( "the program's container could not be described to its host" ) );
            }

            // Terminal runs a .command file in a window of its own, with the person's own terminal settings.
            const char* argv[] = { "open", "-a", "Terminal", launcher.c_str(), nullptr };
            pid_t opener = -1;
            const int failed = posix_spawn( &opener, "/usr/bin/open", nullptr, nullptr, const_cast<char* const*>( argv ), *_NSGetEnviron() );

            if ( failed != 0 || reap( opener ) != 0 )
            {
                std::filesystem::remove( request_file, ignored );
                std::filesystem::remove( launcher, ignored );
                std::filesystem::remove_all( temporary, ignored );

                return std::unexpected( failed != 0
                    ? std::format( "Terminal could not be asked to open the program's window: {}", systemMessage( failed ) )
                    : std::string( "Terminal did not open the program's window" ) );
            }

            return {};
        } catch ( const std::exception& error ) {
            return std::unexpected( std::string( error.what() ) );
        }
    }
}
