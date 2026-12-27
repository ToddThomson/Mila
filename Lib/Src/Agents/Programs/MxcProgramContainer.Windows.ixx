/**
 * @file MxcProgramContainer.Windows.ixx
 * @brief A grant's program container on Windows, through Microsoft eXecution Container's C library, loaded at run
 *        time (ContainedPrograms.md 4).
 *
 * One of three candidate files for Agents.MxcProgramContainer; CMake compiles this one on Windows.
 */

module;

#ifndef WIN32_LEAN_AND_MEAN
#  define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#  define NOMINMAX
#endif
#include <windows.h>
#include <shlobj.h>

export module Agents.MxcProgramContainer;

import std;
import nlohmann.json;
import Agents.ContainedRun;
import Agents.FolderAccess;
import Agents.GrantFolder;
import Agents.ProgramContainer;
import Agents.ProgramResult;
import Agents.SecondNameWatch;
import Agents.ToolDesktop;
import Networking.PublicAddress;

namespace Mila::Agents
{
    // Of module linkage rather than internal, since the exported class's members use them.
    namespace MxcDetail
    {
        // The only version whose layouts are mirrored here: MXC publishes no C header (microsoft/mxc#1449).
        inline constexpr std::string_view kVersion = "1.3.0";

        // Layouts mirror src/ffi/mxc_ffi/src/error_detail.rs and streaming.rs at microsoft/mxc v1.3.0 (#[repr(C)]).
        struct ErrorDetail
        {
            char* message_utf8;
            char* operation_utf8;
            char* native_code_utf8;
            char* remediation_utf8;
        };

        struct Sandbox;
        struct ReadStream;

        using VersionFunction = const char* (*)();
        using PlatformSupportFunction = char* (*)();
        using StringFreeFunction = void (*)( char* );
        using SpawnFunction = std::int32_t (*)( const char*, std::int32_t, Sandbox**, ErrorDetail* );
        using TakeStreamFunction = ReadStream* (*)( Sandbox* );
        using StreamReadFunction = std::int32_t (*)( ReadStream*, std::uint8_t*, std::size_t, std::size_t* );
        using TryWaitFunction = std::int32_t (*)( Sandbox*, std::int32_t*, std::int32_t*, std::int32_t* );
        using KillFunction = std::int32_t (*)( Sandbox* );
        using SandboxFreeFunction = void (*)( Sandbox* );
        using ReadStreamFreeFunction = void (*)( ReadStream* );
        using ErrorDetailFreeFunction = void (*)( ErrorDetail* );

        struct Library
        {
            HMODULE module{ nullptr };
            SpawnFunction spawn{};
            TakeStreamFunction take_stdout{};
            TakeStreamFunction take_stderr{};
            StreamReadFunction stream_read{};
            TryWaitFunction try_wait{};
            KillFunction kill{};
            KillFunction kill_for_timeout{};
            SandboxFreeFunction sandbox_free{};
            ReadStreamFreeFunction stream_free{};
            ErrorDetailFreeFunction error_free{};
        };

        template <typename TFunction>
        TFunction resolve( HMODULE module, const char* name )
        {
            const auto address = GetProcAddress( module, name );

            if ( address == nullptr )
            {
                throw std::runtime_error( std::format( "MXC's library has no function {}", name ) );
            }

            return reinterpret_cast<TFunction>( address );
        }

        inline std::string utf8( const std::filesystem::path& path )
        {
            const std::u8string text = path.u8string();

            return std::string( text.begin(), text.end() );
        }

        /// A final path in the form MXC's policy takes: a drive-letter or UNC path, never the \\?\ form.
        inline std::wstring plain( const std::filesystem::path& path )
        {
            std::wstring text = path.native();

            if ( text.starts_with( LR"(\\?\UNC\)" ) )
            {
                return LR"(\\)" + text.substr( 8 );
            }

            if ( text.starts_with( LR"(\\?\)" ) )
            {
                return text.substr( 4 );
            }

            return text;
        }

        inline bool holds( const std::wstring& folder, const std::wstring& path )
        {
            return path == folder || ( path.size() > folder.size() && path.starts_with( folder )
                && ( folder.back() == L'\\' || path[ folder.size() ] == L'\\' ) );
        }

        /// Whether the person can make a name in a folder, and so a second name for a file inside it.
        inline bool personCanWrite( const std::wstring& folder )
        {
            const HANDLE handle = CreateFileW( ( LR"(\\?\)" + folder ).c_str(), FILE_ADD_FILE | FILE_ADD_SUBDIRECTORY,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr );

            if ( handle == INVALID_HANDLE_VALUE )
            {
                return false;
            }

            CloseHandle( handle );

            return true;
        }

        inline std::string environmentValue( const wchar_t* name )
        {
            std::wstring value( 32767, L'\0' );
            const DWORD length = GetEnvironmentVariableW( name, value.data(), static_cast<DWORD>( value.size() ) );
            value.resize( length );

            return utf8( std::filesystem::path( value ) );
        }

        /// The person's local application data folder as the shell knows it, where Windows makes a run's profile,
        /// whatever this process's LOCALAPPDATA says; empty when the shell cannot say.
        inline std::string localApplicationData()
        {
            PWSTR folder = nullptr;
            std::string result;

            if ( SUCCEEDED( SHGetKnownFolderPath( FOLDERID_LocalAppData, 0, nullptr, &folder ) ) )
            {
                result = utf8( std::filesystem::path( folder ) );
            }

            CoTaskMemFree( folder );

            return result;
        }

        /// Bytes the host wrote in hexadecimal, so a program's output that is not UTF-8 arrives as written.
        inline std::string fromHex( const std::string& text )
        {
            std::string bytes;
            bytes.reserve( text.size() / 2 );

            for ( std::size_t index = 0; index + 1 < text.size(); index += 2 )
            {
                const std::string_view pair( text.data() + index, 2 );
                unsigned value = 0;
                std::from_chars( pair.data(), pair.data() + pair.size(), value, 16 );
                bytes.push_back( static_cast<char>( value ) );
            }

            return bytes;
        }

        /// A pipe's two ends, closed when it goes.
        struct Pipe
        {
            HANDLE read{ nullptr };
            HANDLE write{ nullptr };

            Pipe() = default;
            Pipe( const Pipe& ) = delete;
            Pipe& operator=( const Pipe& ) = delete;

            ~Pipe()
            {
                closeRead();
                closeWrite();
            }

            void closeRead()
            {
                if ( read != nullptr )
                {
                    CloseHandle( read );
                    read = nullptr;
                }
            }

            void closeWrite()
            {
                if ( write != nullptr )
                {
                    CloseHandle( write );
                    write = nullptr;
                }
            }
        };

        /// A folder removed with everything in it when it goes.
        struct ScratchFolder
        {
            std::filesystem::path folder;

            ~ScratchFolder()
            {
                std::error_code ignored;
                std::filesystem::remove_all( folder, ignored );
            }
        };

        /// Standard output or error read to the end, kept up to a cap, the rest read and dropped so the program never
        /// blocks on a full pipe.
        struct Drained
        {
            std::string kept;
            std::uint64_t dropped{ 0 };
        };

        inline void drain( const Library& library, ReadStream* stream, std::size_t cap, Drained& drained )
        {
            std::array<std::uint8_t, 16 * 1024> buffer{};

            for ( ;; )
            {
                std::size_t read = 0;

                if ( library.stream_read( stream, buffer.data(), buffer.size(), &read ) != 0 || read == 0 )
                {
                    return;
                }

                const std::size_t room = cap > drained.kept.size() ? cap - drained.kept.size() : 0;
                const std::size_t kept = std::min( room, read );
                drained.kept.append( reinterpret_cast<const char*>( buffer.data() ), kept );
                drained.dropped += read - kept;
            }
        }
    }

    /**
     * @brief Runs a program in an MXC process container held to the run's folders and network
     *        (ContainedPrograms.md 4.2), on a desktop of Mila's own (4.4).
     *
     * Before each run the granted folders, the run's home, and any program folder the person can write to, are
     * brought up to date by their SecondNameWatch: a file with a name outside them, or in a folder granted less, is
     * denied to that run by its name inside and named in the result (4.3). That check counts against the run's time,
     * and a run whose check does not finish within it is refused.
     *
     * The run is given an environment of Mila's writing (4.7), never the person's, with the application's own
     * variables after it: its home and settings lie in the home the application gave, never in a granted folder,
     * and its temporary files in the run's own profile, gone after it. Telemetry is off in every request (4.10).
     */
    export class MxcProgramContainer final : public ProgramContainer
    {
    public:

        /**
         * @brief Loads MXC's library from a file and checks it is the version this build mirrors and that this
         *        machine runs its process container.
         *
         * @return The container, or why there is none.
         */
        static std::expected<std::shared_ptr<const MxcProgramContainer>, std::string> open( const std::filesystem::path& library )
        {
            const HMODULE module = LoadLibraryExW( std::filesystem::absolute( library ).c_str(), nullptr,
                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS );

            if ( module == nullptr )
            {
                return std::unexpected( std::format( "MXC's library '{}' could not be loaded (error {})", MxcDetail::utf8( library ), GetLastError() ) );
            }

            try
            {
                const std::string_view version = MxcDetail::resolve<MxcDetail::VersionFunction>( module, "mxc_version" )();

                if ( version != MxcDetail::kVersion )
                {
                    throw std::runtime_error( std::format( "MXC's library is version {}, and this build runs only {}", version, MxcDetail::kVersion ) );
                }

                const auto string_free = MxcDetail::resolve<MxcDetail::StringFreeFunction>( module, "mxc_string_free" );
                char* support = MxcDetail::resolve<MxcDetail::PlatformSupportFunction>( module, "mxc_platform_support_json" )();
                const auto report = nlohmann::json::parse( support == nullptr ? "{}" : support, nullptr, false );
                string_free( support );

                const bool has_container = report.is_object() && report.value( "isSupported", false ) && report.contains( "availableMethods" )
                    && report[ "availableMethods" ].is_array()
                    && std::ranges::count( report[ "availableMethods" ], nlohmann::json( "processcontainer" ) ) > 0;

                if ( !has_container )
                {
                    const auto reason = report.is_object() && report.contains( "reason" ) && report[ "reason" ].is_string()
                        ? report[ "reason" ].get<std::string>() : std::string( "it names no reason" );

                    throw std::runtime_error( std::format( "this machine does not run MXC's process container: {}", reason ) );
                }

                MxcDetail::Library functions;
                functions.module = module;
                functions.spawn = MxcDetail::resolve<MxcDetail::SpawnFunction>( module, "mxc_spawn_json" );
                functions.take_stdout = MxcDetail::resolve<MxcDetail::TakeStreamFunction>( module, "mxc_sandbox_take_stdout" );
                functions.take_stderr = MxcDetail::resolve<MxcDetail::TakeStreamFunction>( module, "mxc_sandbox_take_stderr" );
                functions.stream_read = MxcDetail::resolve<MxcDetail::StreamReadFunction>( module, "mxc_stream_read" );
                functions.try_wait = MxcDetail::resolve<MxcDetail::TryWaitFunction>( module, "mxc_sandbox_try_wait" );
                functions.kill = MxcDetail::resolve<MxcDetail::KillFunction>( module, "mxc_sandbox_kill" );
                functions.kill_for_timeout = MxcDetail::resolve<MxcDetail::KillFunction>( module, "mxc_sandbox_kill_for_timeout" );
                functions.sandbox_free = MxcDetail::resolve<MxcDetail::SandboxFreeFunction>( module, "mxc_sandbox_free" );
                functions.stream_free = MxcDetail::resolve<MxcDetail::ReadStreamFreeFunction>( module, "mxc_read_stream_free" );
                functions.error_free = MxcDetail::resolve<MxcDetail::ErrorDetailFreeFunction>( module, "mxc_error_detail_free" );

                return std::shared_ptr<const MxcProgramContainer>( new MxcProgramContainer( functions, std::filesystem::absolute( library ) ) );
            } catch ( const std::exception& error ) {
                FreeLibrary( module );

                return std::unexpected( std::string( error.what() ) );
            }
        }

        MxcProgramContainer( const MxcProgramContainer& ) = delete;
        MxcProgramContainer& operator=( const MxcProgramContainer& ) = delete;

        ~MxcProgramContainer() override
        {
            watches_.clear();
            desktop_.reset();
            FreeLibrary( library_.module );
        }

        ProgramResult run( const ContainedRun& run, std::stop_token stop ) const override
        {
            if ( run.home.empty() )
            {
                throw std::runtime_error( "a program runs only with a home the application gives, where its settings and caches go" );
            }

            const auto deadline = std::chrono::steady_clock::now() + run.time;

            ProgramResult result;
            std::vector<std::wstring> denied;

            if ( !withhold( run, deadline, stop, denied, result.withheld ) )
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

            const std::string request = makeRequest( run, denied, left ).dump();

            std::exception_ptr failure;
            std::thread runner( [&]
                {
                    try
                    {
                        // A thread of its own, which owns no window, so it can take the desktop the program lands on.
                        desktop_->useOnThisThread();
                        runOnThisThread( request, run.output_bytes, deadline, stop, result );
                    } catch ( ... ) {
                        failure = std::current_exception();
                    }
                } );

            runner.join();

            if ( failure )
            {
                std::rethrow_exception( failure );
            }

            return result;
        }

        /**
         * @brief Starts the program in a console window of its own through mila-program-host, which lies beside MXC's
         *        library: the host makes a desktop of Mila's own for the run, as a command's run has (4.4), starts it
         *        sharing the host's console, so the person reads and types into it on their desktop while the program
         *        sees no more of it than its console (Notebooks/MxcConformance.md 7.4), and keeps the window open once
         *        it ends. The policy is a command's, with no time limit.
         */
        std::expected<void, std::string> runInConsole( const ContainedRun& run, std::string_view title ) const override
        {
            if ( run.home.empty() )
            {
                return std::unexpected( std::string( "a program runs only with a home the application gives, where its settings and caches go" ) );
            }

            const std::filesystem::path host = library_path_.parent_path() / L"mila-program-host.exe";

            if ( !std::filesystem::is_regular_file( host ) )
            {
                return std::unexpected( std::string( "mila-program-host.exe is not beside MXC's library" ) );
            }

            ProgramResult checked;
            std::vector<std::wstring> denied;

            if ( !withhold( run, std::chrono::steady_clock::now() + run.time, {}, denied, checked.withheld ) )
            {
                return std::unexpected( std::string( "the program's folders are too large to check for files with a second name in time" ) );
            }

            // In this process's temporary folder, which no run reaches, and never the run's home: a program running there
            // could rewrite the next run's policy before its host read it.
            static std::atomic<unsigned> made{ 0 };
            const std::filesystem::path request_file = std::filesystem::temp_directory_path()
                / std::format( L"mila-run-{}-{}.json", GetCurrentProcessId(), made++ );

            {
                std::ofstream out( request_file, std::ios::binary | std::ios::trunc );
                out << makeRequest( run, denied, std::nullopt ).dump();

                if ( !out )
                {
                    return std::unexpected( std::string( "the program's container could not be described to its host" ) );
                }
            }

            // No name in Windows holds a quote, so each argument is quoted whole.
            const std::wstring title_text = std::filesystem::path( std::u8string( title.begin(), title.end() ) ).wstring();
            std::wstring command_line = std::format( L"\"{}\" --console \"{}\" \"{}\" \"{}\"", host.wstring(), request_file.wstring(),
                library_path_.wstring(), title_text );

            STARTUPINFOW startup{};
            startup.cb = sizeof( startup );
            PROCESS_INFORMATION process{};
            const std::wstring start_folder = MxcDetail::plain( run.start_folder );

            if ( !CreateProcessW( host.c_str(), command_line.data(), nullptr, nullptr, FALSE, CREATE_NEW_CONSOLE | CREATE_UNICODE_ENVIRONMENT,
                nullptr, start_folder.c_str(), &startup, &process ) )
            {
                const DWORD error = GetLastError();
                std::error_code ignored;
                std::filesystem::remove( request_file, ignored );

                return std::unexpected( std::format( "the program's window could not be opened (error {})", error ) );
            }

            CloseHandle( process.hThread );
            CloseHandle( process.hProcess );

            return {};
        }

        bool runsWindowPrograms() const noexcept override
        {
            std::error_code missing;

            return std::filesystem::is_regular_file( hostPath(), missing );
        }

        /**
         * @brief Runs a program with a window beside Mila through mila-program-host's window mode (Host/Beside.Windows.cpp),
         *        on the person's own desktop, and waits for its result on a pipe.
         *
         * The run's folders are given to read only, its home is a scratch folder inside the one the application gave,
         * removed when the run ends, and it has no network: it can read the screen (Notebooks/MxcConformance.md 7.5),
         * so what it reads must have nowhere to go (Apps/Assistant/AssistantWindowPrograms.md 6). The host is told "end" on stop
         * and ends the run when its pipe from Mila breaks or Mila's process ends, so the run ends with Mila. The host is
         * not put in a job of Mila's: a job of its own would nest with MXC's, which is not measured; the pipe and
         * Mila's process are the watchdogs.
         */
        std::expected<ProgramResult, std::string> runBeside( const ContainedRun& run, std::string_view title,
            std::stop_token stop ) const override
        {
            if ( run.home.empty() )
            {
                return std::unexpected( std::string( "a program runs only with a home the application gives, where its settings and caches go" ) );
            }

            const std::filesystem::path host = hostPath();

            if ( !std::filesystem::is_regular_file( host ) )
            {
                return std::unexpected( std::string( "mila-program-host.exe is not beside MXC's library" ) );
            }

            static std::atomic<unsigned> made{ 0 };
            const unsigned number = made++;
            const std::wstring scratch_name = std::format( L"Window-{}-{}", GetCurrentProcessId(), number );

            ContainedRun beside = run;
            beside.network = false;
            beside.home = run.home / scratch_name;

            for ( GrantFolder& folder : beside.folders )
            {
                folder.access = FolderAccess::Read;
            }

            std::error_code made_error;
            std::filesystem::create_directories( beside.home, made_error );

            if ( made_error )
            {
                return std::unexpected( std::string( "a scratch folder could not be made for the program" ) );
            }

            MxcDetail::ScratchFolder scratch;
            scratch.folder = beside.home;

            ProgramResult result;
            std::vector<std::wstring> denied;
            const auto deadline = std::chrono::steady_clock::now() + run.time;
            const bool checked = withhold( beside, deadline, stop, denied, result.withheld );
            forget( beside.home );

            if ( !checked )
            {
                if ( stop.stop_requested() )
                {
                    result.stopped = true;

                    return result;
                }

                return std::unexpected( std::string( "the program's folders are too large to check for files with a second name in time" ) );
            }

            // In this process's temporary folder, which no run reaches, as runInConsole's request is.
            const std::filesystem::path request_file = std::filesystem::temp_directory_path()
                / std::format( L"mila-run-{}-window-{}.json", GetCurrentProcessId(), number );

            {
                const std::string request = makeRequest( beside, denied, std::nullopt ).dump();
                std::ofstream out( request_file, std::ios::binary | std::ios::trunc );
                out << request;

                if ( !out )
                {
                    return std::unexpected( std::string( "the program's container could not be described to its host" ) );
                }
            }

            std::expected<std::string, std::string> answer = startHost( host, library_path_, request_file, title, beside.start_folder, stop );
            std::error_code ignored;
            std::filesystem::remove( request_file, ignored );

            if ( !answer )
            {
                return std::unexpected( answer.error() );
            }

            return readResult( *answer, std::move( result ) );
        }

    private:

        std::filesystem::path hostPath() const
        {
            return library_path_.parent_path() / L"mila-program-host.exe";
        }

        /// Forgets a folder's watch once its run has ended and the folder is gone.
        void forget( const std::filesystem::path& folder ) const
        {
            const std::lock_guard lock( mutex_ );
            watches_.erase( MxcDetail::plain( folder ) );
        }

        /// Starts the host's window mode with a pipe each way and returns what it writes, once it ends.
        static std::expected<std::string, std::string> startHost( const std::filesystem::path& host,
            const std::filesystem::path& library, const std::filesystem::path& request_file, std::string_view title, const std::filesystem::path& start_folder,
            std::stop_token stop )
        {
            MxcDetail::Pipe to_host;
            MxcDetail::Pipe from_host;

            if ( !CreatePipe( &to_host.read, &to_host.write, nullptr, 0 ) || !CreatePipe( &from_host.read, &from_host.write, nullptr, 0 ) )
            {
                return std::unexpected( std::format( "the program's host could not be given its pipes (error {})", GetLastError() ) );
            }

            // Mila's own ends are never inheritable, so a process another thread starts meanwhile cannot keep the pipe
            // from breaking when Mila ends; only the host's ends are, for as long as it takes to start it.
            SetHandleInformation( to_host.read, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT );
            SetHandleInformation( from_host.write, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT );

            // Only the host's two ends are inherited, never another handle this process happens to hold.
            std::array<HANDLE, 2> handed{ to_host.read, from_host.write };
            SIZE_T list_size = 0;
            InitializeProcThreadAttributeList( nullptr, 1, 0, &list_size );
            std::vector<std::byte> list_memory( list_size );
            const auto attributes = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>( list_memory.data() );

            if ( !InitializeProcThreadAttributeList( attributes, 1, 0, &list_size ) )
            {
                return std::unexpected( std::format( "the program's host could not be started (error {})", GetLastError() ) );
            }

            const SIZE_T handed_size = handed.size() * sizeof( HANDLE );
            UpdateProcThreadAttribute( attributes, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, handed.data(), handed_size, nullptr, nullptr );

            STARTUPINFOEXW startup{};
            startup.StartupInfo.cb = sizeof( startup );
            startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
            startup.StartupInfo.hStdInput = to_host.read;
            startup.StartupInfo.hStdOutput = from_host.write;
            startup.StartupInfo.hStdError = nullptr;
            startup.lpAttributeList = attributes;

            // No name in Windows holds a quote, so each argument is quoted whole.
            const std::wstring title_text = std::filesystem::path( std::u8string( title.begin(), title.end() ) ).wstring();
            std::wstring command_line = std::format( L"\"{}\" --beside \"{}\" \"{}\" \"{}\" {}", host.wstring(), request_file.wstring(),
                library.wstring(), title_text, GetCurrentProcessId() );
            const std::wstring folder = MxcDetail::plain( start_folder );

            PROCESS_INFORMATION process{};
            const DWORD creation = CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT;
            const BOOL started = CreateProcessW( host.c_str(), command_line.data(), nullptr, nullptr, TRUE, creation, nullptr,
                folder.c_str(), &startup.StartupInfo, &process );
            const DWORD start_error = GetLastError();
            DeleteProcThreadAttributeList( attributes );

            // The host's ends are its own now; closing Mila's copies lets the pipes break when either side goes.
            to_host.closeRead();
            from_host.closeWrite();

            if ( !started )
            {
                return std::unexpected( std::format( "the program's window could not be opened (error {})", start_error ) );
            }

            CloseHandle( process.hThread );
            std::string answer;

            {
                const HANDLE told = to_host.write;
                const std::stop_callback on_stop( stop, [told] { writeEnd( told ); } );
                std::array<char, 16 * 1024> buffer{};

                for ( ;; )
                {
                    DWORD read = 0;
                    const BOOL done = ReadFile( from_host.read, buffer.data(), static_cast<DWORD>( buffer.size() ), &read, nullptr );

                    if ( !done || read == 0 )
                    {
                        break;
                    }

                    answer.append( buffer.data(), read );
                }

                WaitForSingleObject( process.hProcess, INFINITE );
            }

            CloseHandle( process.hProcess );

            return answer;
        }

        static void writeEnd( HANDLE pipe )
        {
            constexpr std::string_view kEnd = "end\n";
            DWORD written = 0;
            WriteFile( pipe, kEnd.data(), static_cast<DWORD>( kEnd.size() ), &written, nullptr );
        }

        /// The host's one line, its result or why it could not start the run.
        static std::expected<ProgramResult, std::string> readResult( const std::string& answer, ProgramResult result )
        {
            const auto line = nlohmann::json::parse( answer, nullptr, false );

            if ( !line.is_object() )
            {
                return std::unexpected( std::string( "the program's host ended without saying how the program ran" ) );
            }

            if ( !line.value( "started", false ) )
            {
                return std::unexpected( line.value( "problem", std::string( "the program's host gave no reason" ) ) );
            }

            result.exit_code = line.value( "exit_code", 0 );
            result.output = MxcDetail::fromHex( line.value( "output_hex", std::string() ) );
            result.output_dropped = line.value( "output_dropped", std::uint64_t{ 0 } );
            result.errors = MxcDetail::fromHex( line.value( "errors_hex", std::string() ) );
            result.errors_dropped = line.value( "errors_dropped", std::uint64_t{ 0 } );
            result.stopped = line.value( "ended", false );
            result.foreground_taken = line.value( "foreground_taken", std::uint32_t{ 0 } );

            return result;
        }

        MxcProgramContainer( const MxcDetail::Library& library, std::filesystem::path library_path )
            : library_( library ), library_path_( std::move( library_path ) ), desktop_( std::make_unique<ToolDesktop>() )
        {
        }

        /// Brings each folder's watch up to date and lists the names to deny this run, as MXC's policy and as the
        /// result shows them. @return False when the deadline passed or stop was requested first.
        bool withhold( const ContainedRun& run, std::chrono::steady_clock::time_point deadline, std::stop_token stop,
            std::vector<std::wstring>& denied, std::vector<std::string>& withheld ) const
        {
            struct Held
            {
                std::wstring folder;
                FolderAccess access;
            };

            std::vector<Held> held;

            for ( const GrantFolder& granted : run.folders )
            {
                held.push_back( { MxcDetail::plain( granted.folder ), granted.access } );
            }

            // The home is written by the run, so a cache there that links into the project (pnpm's store) is held.
            if ( !run.home.empty() )
            {
                held.push_back( { MxcDetail::plain( run.home ), FolderAccess::ReadWrite } );
            }

            const std::size_t granted_count = held.size();

            for ( const auto& folder : run.program_folders )
            {
                held.push_back( { MxcDetail::plain( folder ), FolderAccess::Read } );
            }

            std::vector<std::wstring> off_limits;

            for ( const auto& folder : run.off_limits )
            {
                off_limits.push_back( MxcDetail::plain( folder ) );
            }

            // The most a name is given: ReadWrite when a folder granted to write holds it, nothing when it is off limits.
            const auto access = [&held, &off_limits]( const std::wstring& path ) -> std::optional<FolderAccess>
                {
                    if ( std::ranges::any_of( off_limits, [&path]( const std::wstring& folder ) { return MxcDetail::holds( folder, path ); } ) )
                    {
                        return std::nullopt;
                    }

                    std::optional<FolderAccess> best;

                    for ( const Held& folder : held )
                    {
                        if ( MxcDetail::holds( folder.folder, path ) && ( !best || folder.access == FolderAccess::ReadWrite ) )
                        {
                            best = folder.access;
                        }
                    }

                    return best;
                };

            const std::lock_guard lock( mutex_ );

            for ( std::size_t index = 0; index < held.size(); ++index )
            {
                const std::wstring& folder = held[ index ].folder;

                // A program folder only an administrator can write to cannot be given a second name inside.
                if ( index >= granted_count && !MxcDetail::personCanWrite( folder ) )
                {
                    continue;
                }

                auto found = watches_.find( folder );

                if ( found == watches_.end() )
                {
                    found = watches_.emplace( folder, std::make_unique<SecondNameWatch>( std::filesystem::path( folder ) ) ).first;
                }

                if ( !found->second->refresh( deadline, stop ) )
                {
                    return false;
                }

                for ( const auto& [name, names] : found->second->files() )
                {
                    const auto given = access( name.native() );

                    if ( !given )
                    {
                        continue;
                    }

                    const bool every_name_held = std::ranges::all_of( names, [&]( const std::filesystem::path& other )
                        {
                            const auto other_given = access( other.native() );

                            return other_given && ( *given == FolderAccess::Read || *other_given == FolderAccess::ReadWrite );
                        } );

                    if ( !every_name_held && std::ranges::find( denied, name.native() ) == denied.end() )
                    {
                        denied.push_back( name.native() );
                        withheld.push_back( MxcDetail::utf8( name ) );
                    }
                }
            }

            return true;
        }

        /// The MXC request for one run, in contract 1.1.0-alpha, the one every platform sends (ContainedPrograms.md 4.2, 4.10).
        static nlohmann::json makeRequest( const ContainedRun& run, const std::vector<std::wstring>& denied,
            std::optional<std::chrono::milliseconds> left )
        {
            nlohmann::json read_write = nlohmann::json::array();
            nlohmann::json read_only = nlohmann::json::array();

            for ( const GrantFolder& granted : run.folders )
            {
                const std::filesystem::path folder( MxcDetail::plain( granted.folder ) );

                if ( granted.access == FolderAccess::ReadWrite )
                {
                    read_write.push_back( MxcDetail::utf8( folder ) );
                }
                else
                {
                    read_only.push_back( MxcDetail::utf8( folder ) );
                }
            }

            const std::filesystem::path own_folder( MxcDetail::plain( run.home ) );
            read_write.push_back( MxcDetail::utf8( own_folder ) );

            std::string path = MxcDetail::environmentValue( L"SystemRoot" ) + "\\System32;"
                + MxcDetail::environmentValue( L"SystemRoot" ) + "\\System32\\WindowsPowerShell\\v1.0";

            for ( const auto& folder : run.program_folders )
            {
                const std::string text = MxcDetail::utf8( std::filesystem::path( MxcDetail::plain( folder ) ) );
                read_only.push_back( text );
                path += ";" + text;
            }

            nlohmann::json denied_paths = nlohmann::json::array();

            for ( const auto& folder : run.off_limits )
            {
                denied_paths.push_back( MxcDetail::utf8( std::filesystem::path( MxcDetail::plain( folder ) ) ) );
            }

            for ( const std::wstring& name : denied )
            {
                denied_paths.push_back( MxcDetail::utf8( std::filesystem::path( name ) ) );
            }

            const std::filesystem::path home = own_folder / "Home";
            const std::filesystem::path roaming = own_folder / "Roaming";
            std::filesystem::create_directories( home );
            std::filesystem::create_directories( roaming );

            const std::string system_root = MxcDetail::environmentValue( L"SystemRoot" );

            // MXC puts LOCALAPPDATA, TEMP and TMP in the run's own AppContainer profile under the LOCALAPPDATA given,
            // and Windows makes that profile only under the person's own folder, so that folder is given, as the
            // shell knows it, and the other two are left to MXC (MxcConformance.md 7.1). Home and settings lie in
            // the application's home for the run, never the person's profile or a granted folder.
            const std::string local = MxcDetail::localApplicationData();

            if ( local.empty() )
            {
                throw std::runtime_error( "the program could not be started: Windows did not say where this person's local application data is" );
            }

            nlohmann::json environment = nlohmann::json::array( {
                "SystemRoot=" + system_root,
                "windir=" + system_root,
                "ComSpec=" + system_root + "\\System32\\cmd.exe",
                "PATHEXT=.COM;.EXE;.BAT;.CMD;.VBS;.VBE;.JS;.JSE;.WSF;.WSH;.MSC",
                "PATH=" + path,
                "LOCALAPPDATA=" + local,
                "USERPROFILE=" + MxcDetail::utf8( home ),
                "HOME=" + MxcDetail::utf8( home ),
                "APPDATA=" + MxcDetail::utf8( roaming ) } );

            // Names of the system's folders, which tools read to find their own; naming one grants nothing.
            for ( const wchar_t* name : { L"SystemDrive", L"ProgramFiles", L"ProgramFiles(x86)", L"CommonProgramFiles", L"ProgramData", L"ALLUSERSPROFILE" } )
            {
                if ( const std::string value = MxcDetail::environmentValue( name ); !value.empty() )
                {
                    environment.push_back( MxcDetail::utf8( std::filesystem::path( name ) ) + "=" + value );
                }
            }

            for ( const std::string& variable : run.environment )
            {
                environment.push_back( variable );
            }

            nlohmann::json egress = { { "default", run.network ? "allow" : "deny" } };

            if ( run.network )
            {
                nlohmann::json to = nlohmann::json::array();

                for ( const std::string& range : Mila::Networking::nonPublicRanges() )
                {
                    to.push_back( { { "cidr", range } } );
                }

                egress[ "deny" ] = nlohmann::json::array( { { { "to", to } } } );
            }

            nlohmann::json process = {
                { "commandLine", run.command_line },
                { "cwd", MxcDetail::utf8( std::filesystem::path( MxcDetail::plain( run.start_folder ) ) ) },
                { "env", std::move( environment ) } };

            if ( left.has_value() )
            {
                process[ "timeout" ] = left->count();
            }

            return {
                { "version", "1.1.0-alpha" },
                { "containment", "processcontainer" },
                { "lifecycle", { { "destroyOnExit", true } } },
                { "process", std::move( process ) },
                { "filesystem", { { "readwritePaths", read_write }, { "readonlyPaths", read_only }, { "deniedPaths", denied_paths } } },
                { "network", { { "egress", egress }, { "ingress", { { "default", "deny" }, { "hostLoopback", "deny" } } } } },
                { "ui", { { "disable", false }, { "clipboard", "none" }, { "injection", false } } },
                { "telemetry", { { "enabled", false } } },
            };
        }

        /// Starts the run, reads its output on two threads, and ends it on stop or its deadline -- polling and ending
        /// from this one thread, as MXC's concurrency contract asks (streaming.rs).
        void runOnThisThread( const std::string& request, std::size_t cap, std::chrono::steady_clock::time_point deadline,
            std::stop_token stop, ProgramResult& result ) const
        {
            MxcDetail::Sandbox* sandbox = nullptr;
            MxcDetail::ErrorDetail error{};

            if ( library_.spawn( request.c_str(), 0, &sandbox, &error ) != 0 || sandbox == nullptr )
            {
                const std::string message = error.message_utf8 != nullptr ? error.message_utf8 : "MXC gave no reason";
                library_.error_free( &error );

                throw std::runtime_error( std::format( "the program could not be started: {}", message ) );
            }

            MxcDetail::ReadStream* out_stream = library_.take_stdout( sandbox );
            MxcDetail::ReadStream* err_stream = library_.take_stderr( sandbox );
            MxcDetail::Drained out;
            MxcDetail::Drained err;
            std::thread out_reader( [&] { if ( out_stream != nullptr ) MxcDetail::drain( library_, out_stream, cap, out ); } );
            std::thread err_reader( [&] { if ( err_stream != nullptr ) MxcDetail::drain( library_, err_stream, cap, err ); } );

            std::int32_t exit_code = 0;
            std::int32_t running = 1;
            std::int32_t timed_out = 0;
            bool ended = false;

            while ( running != 0 )
            {
                if ( library_.try_wait( sandbox, &exit_code, &running, &timed_out ) != 0 )
                {
                    // Its state cannot be read: end it rather than wait on what cannot be seen.
                    library_.kill( sandbox );
                    running = 0;
                }

                if ( running != 0 && !ended )
                {
                    if ( stop.stop_requested() )
                    {
                        library_.kill( sandbox );
                        result.stopped = true;
                        ended = true;
                    }
                    else if ( std::chrono::steady_clock::now() >= deadline )
                    {
                        library_.kill_for_timeout( sandbox );
                        result.timed_out = true;
                        ended = true;
                    }
                }

                if ( running != 0 )
                {
                    std::this_thread::sleep_for( std::chrono::milliseconds( 20 ) );
                }
            }

            out_reader.join();
            err_reader.join();

            if ( out_stream != nullptr )
            {
                library_.stream_free( out_stream );
            }

            if ( err_stream != nullptr )
            {
                library_.stream_free( err_stream );
            }

            library_.sandbox_free( sandbox );

            result.exit_code = exit_code;
            result.timed_out = result.timed_out || timed_out != 0;
            result.output = std::move( out.kept );
            result.output_dropped = out.dropped;
            result.errors = std::move( err.kept );
            result.errors_dropped = err.dropped;
        }

        MxcDetail::Library library_;
        std::filesystem::path library_path_;
        std::unique_ptr<ToolDesktop> desktop_;

        // One watch per folder, kept across runs; refreshed one run at a time.
        mutable std::mutex mutex_;
        mutable std::map<std::wstring, std::unique_ptr<SecondNameWatch>> watches_;
    };
}
