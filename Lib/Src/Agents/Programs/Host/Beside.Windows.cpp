/**
 * @file Beside.Windows.cpp
 * @brief mila-program-host's window mode on Windows: the run started on the person's own desktop, its windows kept
 *        from staying on top and outlined in Mila's blue, and the run ended when Mila asks or Mila ends.
 *
 * Apps/Assistant/AssistantWindowPrograms.md 5; measured by hand by Notebooks/MxcConformance.md 7.9.
 */

#ifndef WIN32_LEAN_AND_MEAN
#  define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#  define NOMINMAX
#endif
#include <windows.h>
#include <dwmapi.h>
#include <tlhelp32.h>

#include "Beside.Windows.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <future>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace
{
    // Layouts mirror src/ffi/mxc_ffi/src/error_detail.rs and streaming.rs at microsoft/mxc v1.3.0 (#[repr(C)]), as
    // MxcProgramContainer.Windows.ixx mirrors them; MXC publishes no C header (microsoft/mxc#1449).
    struct ErrorDetail
    {
        char* message_utf8;
        char* operation_utf8;
        char* native_code_utf8;
        char* remediation_utf8;
    };

    struct Sandbox;
    struct ReadStream;

    using SpawnFunction = std::int32_t ( * )( const char*, std::int32_t, Sandbox**, ErrorDetail* );
    using TakeStreamFunction = ReadStream* ( * )( Sandbox* );
    using StreamReadFunction = std::int32_t ( * )( ReadStream*, std::uint8_t*, std::size_t, std::size_t* );
    using TryWaitFunction = std::int32_t ( * )( Sandbox*, std::int32_t*, std::int32_t*, std::int32_t* );
    using KillFunction = std::int32_t ( * )( Sandbox* );
    using SandboxFreeFunction = void ( * )( Sandbox* );
    using ReadStreamFreeFunction = void ( * )( ReadStream* );
    using ErrorDetailFreeFunction = void ( * )( ErrorDetail* );

    struct Library
    {
        SpawnFunction spawn{};
        TakeStreamFunction take_stdout{};
        TakeStreamFunction take_stderr{};
        StreamReadFunction stream_read{};
        TryWaitFunction try_wait{};
        KillFunction kill{};
        SandboxFreeFunction sandbox_free{};
        ReadStreamFreeFunction stream_free{};
        ErrorDetailFreeFunction error_free{};

        bool complete() const
        {
            return spawn != nullptr && take_stdout != nullptr && take_stderr != nullptr && stream_read != nullptr
                && try_wait != nullptr && kill != nullptr && sandbox_free != nullptr && stream_free != nullptr
                && error_free != nullptr;
        }
    };

    template <typename TFunction>
    TFunction resolve( HMODULE module, const char* name )
    {
        return reinterpret_cast<TFunction>( GetProcAddress( module, name ) );
    }

    Library load( const wchar_t* path )
    {
        Library library;
        const HMODULE module = LoadLibraryExW( path, nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS );

        if ( module == nullptr )
        {
            return library;
        }

        library.spawn = resolve<SpawnFunction>( module, "mxc_spawn_json" );
        library.take_stdout = resolve<TakeStreamFunction>( module, "mxc_sandbox_take_stdout" );
        library.take_stderr = resolve<TakeStreamFunction>( module, "mxc_sandbox_take_stderr" );
        library.stream_read = resolve<StreamReadFunction>( module, "mxc_stream_read" );
        library.try_wait = resolve<TryWaitFunction>( module, "mxc_sandbox_try_wait" );
        library.kill = resolve<KillFunction>( module, "mxc_sandbox_kill" );
        library.sandbox_free = resolve<SandboxFreeFunction>( module, "mxc_sandbox_free" );
        library.stream_free = resolve<ReadStreamFreeFunction>( module, "mxc_read_stream_free" );
        library.error_free = resolve<ErrorDetailFreeFunction>( module, "mxc_error_detail_free" );

        return library;
    }

    // A command's output cap (Agents.ProgramRequest), so the model is told no more of a window program than of a command.
    constexpr std::size_t kOutputCap = 64 * 1024;

    // Mila's blue (Apps/Assistant/Ui/styles.css, --accent), so the outline reads as Mila's and not the program's.
    constexpr COLORREF kBorderColour = RGB( 0x0a, 0x40, 0xc2 );
    constexpr int kBorderThickness = 3;

    // How often the program's windows are looked at besides on their own events, which can be missed.
    constexpr UINT kSweepMilliseconds = 100;

    // A window shown by the program in its first seconds is the person's doing: they asked for it to run.
    constexpr auto kStartingTime = std::chrono::seconds( 2 );

    // The foreground taken with no key or click from the person this long before was taken by the program.
    constexpr DWORD kPersonIdleMilliseconds = 500;

    struct Drained
    {
        std::string kept;
        std::uint64_t dropped{ 0 };
    };

    /// Reads a stream to its end, keeping up to the cap and dropping the rest so the program never blocks on a full pipe.
    void drain( const Library& library, ReadStream* stream, Drained& drained )
    {
        if ( stream == nullptr )
        {
            return;
        }

        std::array<std::uint8_t, 16 * 1024> buffer{};

        for ( ;; )
        {
            std::size_t read = 0;
            const std::int32_t failed = library.stream_read( stream, buffer.data(), buffer.size(), &read );

            if ( failed != 0 || read == 0 )
            {
                return;
            }

            const std::size_t room = kOutputCap > drained.kept.size() ? kOutputCap - drained.kept.size() : 0;
            const std::size_t kept = std::min( room, read );
            const char* start = reinterpret_cast<const char*>( buffer.data() );
            drained.kept.append( start, kept );
            drained.dropped += read - kept;
        }
    }

    std::string utf8( const std::wstring& text )
    {
        const int text_length = static_cast<int>( text.size() );
        const int length = WideCharToMultiByte( CP_UTF8, 0, text.data(), text_length, nullptr, 0, nullptr, nullptr );
        std::string result( static_cast<std::size_t>( length ), '\0' );
        WideCharToMultiByte( CP_UTF8, 0, text.data(), text_length, result.data(), length, nullptr, nullptr );

        return result;
    }

    /// A program's output in hexadecimal, so bytes that are not UTF-8 reach Mila as they were written.
    std::string hex( const std::string& bytes )
    {
        constexpr std::string_view kDigits = "0123456789abcdef";
        std::string result;
        result.reserve( bytes.size() * 2 );

        for ( const char byte : bytes )
        {
            const auto value = static_cast<unsigned char>( byte );
            result.push_back( kDigits[ value >> 4 ] );
            result.push_back( kDigits[ value & 0x0f ] );
        }

        return result;
    }

    /// Text inside a JSON string: our own words and MXC's, which are UTF-8.
    std::string escaped( const std::string& text )
    {
        constexpr std::string_view kDigits = "0123456789abcdef";
        std::string result;

        for ( const char character : text )
        {
            const auto value = static_cast<unsigned char>( character );

            if ( character == '"' || character == '\\' )
            {
                result.push_back( '\\' );
                result.push_back( character );
            }
            else if ( value < 0x20 )
            {
                result += "\\u00";
                result.push_back( kDigits[ value >> 4 ] );
                result.push_back( kDigits[ value & 0x0f ] );
            }
            else
            {
                result.push_back( character );
            }
        }

        return result;
    }

    void writeLine( const std::string& line )
    {
        const std::string text = line + "\n";
        DWORD written = 0;
        WriteFile( GetStdHandle( STD_OUTPUT_HANDLE ), text.data(), static_cast<DWORD>( text.size() ), &written, nullptr );
    }

    int refuse( const std::wstring& problem )
    {
        const std::string words = escaped( utf8( problem ) );
        writeLine( "{\"started\":false,\"problem\":\"" + words + "\"}" );

        return 0;
    }

    std::string readAndDelete( const wchar_t* request_file )
    {
        std::string request;

        {
            std::ifstream in( request_file, std::ios::binary );
            request.assign( std::istreambuf_iterator<char>( in ), std::istreambuf_iterator<char>() );
        }

        DeleteFileW( request_file );

        return request;
    }

    // Set once Mila says "end", or its end of the pipe closes because Mila ended. At namespace scope, since the thread
    // that sets it is left blocked in a read when the run ends on its own.
    std::atomic<bool> endAsked{ false };

    /// Waits on standard input, Mila's end of a pipe, for "end" or for the pipe to close. Started with no pipe, the
    /// read fails at once and the run ends: a run beside the person's windows is never left without Mila watching it.
    void listen()
    {
        const HANDLE input = GetStdHandle( STD_INPUT_HANDLE );
        std::string heard;
        std::array<char, 64> buffer{};

        for ( ;; )
        {
            DWORD read = 0;
            const BOOL done = ReadFile( input, buffer.data(), static_cast<DWORD>( buffer.size() ), &read, nullptr );

            if ( !done || read == 0 )
            {
                break;
            }

            heard.append( buffer.data(), read );

            if ( heard.find( "end" ) != std::string::npos )
            {
                break;
            }
        }

        endAsked.store( true );
    }

    struct Border
    {
        HWND window{ nullptr };
        RECT placed{};
    };

    /// When a process began, in 100 ns ticks, or nothing when it cannot be asked.
    std::optional<std::uint64_t> createdAt( DWORD process_id )
    {
        const HANDLE process = OpenProcess( PROCESS_QUERY_LIMITED_INFORMATION, FALSE, process_id );

        if ( process == nullptr )
        {
            return std::nullopt;
        }

        FILETIME created{};
        FILETIME exited{};
        FILETIME kernel{};
        FILETIME user{};
        const BOOL read = GetProcessTimes( process, &created, &exited, &kernel, &user );
        CloseHandle( process );

        if ( !read )
        {
            return std::nullopt;
        }

        return ( static_cast<std::uint64_t>( created.dwHighDateTime ) << 32 ) | created.dwLowDateTime;
    }

    /// A process of the run's, known by its id and when it began, since Windows gives an ended process's id to another.
    struct KnownProcess
    {
        // 0 when it could not be read.
        std::uint64_t created{ 0 };

        // When the process that took this id once it ended began; 0 while the id is still the run's.
        std::uint64_t replaced_by{ 0 };
    };

    BOOL CALLBACK collectWindow( HWND window, LPARAM windows )
    {
        reinterpret_cast<std::vector<HWND>*>( windows )->push_back( window );

        return TRUE;
    }

    LRESULT CALLBACK borderProcedure( HWND window, UINT message, WPARAM first, LPARAM second )
    {
        // Never activated and never hit: a click on the outline goes to the window under it.
        if ( message == WM_NCHITTEST )
        {
            return HTTRANSPARENT;
        }

        if ( message == WM_MOUSEACTIVATE )
        {
            return MA_NOACTIVATE;
        }

        return DefWindowProcW( window, message, first, second );
    }

    /**
     * The program's windows watched from outside the container, on a thread of its own with a message loop: each
     * visible top-level window of a process the run started has topmost cleared and an outline of Mila's kept just
     * above it in the z-order, and the times the program took the foreground by itself are counted.
     */
    class WindowWatch
    {
    public:

        WindowWatch( DWORD host, std::chrono::steady_clock::time_point started )
            : host_( host ), started_( started )
        {
            processes_.emplace( host, KnownProcess{ createdAt( host ).value_or( 0 ) } );
        }

        /// Runs the message loop until WM_QUIT is posted to this thread; says the thread's id once it can be posted to.
        void run( std::promise<DWORD>& ready )
        {
            MSG message{};

            // Makes this thread's message queue, so a WM_QUIT posted as soon as the id is known is not lost.
            PeekMessageW( &message, nullptr, WM_USER, WM_USER, PM_NOREMOVE );
            watching_ = this;

            const DWORD flags = WINEVENT_OUTOFCONTEXT | WINEVENT_SKIPOWNPROCESS;
            const HWINEVENTHOOK system_hook = SetWinEventHook( EVENT_SYSTEM_FOREGROUND, EVENT_SYSTEM_MINIMIZEEND, nullptr, onEvent, 0, 0, flags );
            const HWINEVENTHOOK object_hook = SetWinEventHook( EVENT_OBJECT_CREATE, EVENT_OBJECT_LOCATIONCHANGE, nullptr, onEvent, 0, 0, flags );
            const UINT_PTR timer = SetTimer( nullptr, 0, kSweepMilliseconds, onTimer );
            ready.set_value( GetCurrentThreadId() );

            while ( GetMessageW( &message, nullptr, 0, 0 ) > 0 )
            {
                TranslateMessage( &message );
                DispatchMessageW( &message );
            }

            KillTimer( nullptr, timer );

            if ( object_hook != nullptr )
            {
                UnhookWinEvent( object_hook );
            }

            if ( system_hook != nullptr )
            {
                UnhookWinEvent( system_hook );
            }

            for ( const auto& [program_window, border] : borders_ )
            {
                DestroyWindow( border.window );
            }

            borders_.clear();
            watching_ = nullptr;
        }

        /// Read once the watch's thread has ended.
        std::uint32_t foregroundTaken() const
        {
            return foreground_taken_;
        }

    private:

        static void CALLBACK onEvent( HWINEVENTHOOK, DWORD event, HWND window, LONG object, LONG, DWORD, DWORD )
        {
            if ( watching_ == nullptr || object != OBJID_WINDOW || window == nullptr )
            {
                return;
            }

            if ( event == EVENT_SYSTEM_FOREGROUND )
            {
                watching_->noteForeground( window );
            }

            if ( watching_->ours( window ) )
            {
                watching_->sweepWindows();
            }
        }

        static void CALLBACK onTimer( HWND, UINT, UINT_PTR, DWORD )
        {
            if ( watching_ == nullptr )
            {
                return;
            }

            watching_->findProcesses();
            watching_->sweepWindows();
        }

        /// Adds every process descended from the host: MXC starts the run from this process, and the run's own
        /// children from it. An id Windows has given to another process since is kept as a parent, for children made
        /// before its own process ended, and never taken for the run again: the person's windows are never outlined.
        void findProcesses()
        {
            for ( auto& [process_id, known] : processes_ )
            {
                if ( process_id == host_ || known.created == 0 || known.replaced_by != 0 )
                {
                    continue;
                }

                const std::optional<std::uint64_t> now = createdAt( process_id );

                if ( now.has_value() && *now != known.created )
                {
                    known.replaced_by = *now;
                }
            }

            const HANDLE snapshot = CreateToolhelp32Snapshot( TH32CS_SNAPPROCESS, 0 );

            if ( snapshot == INVALID_HANDLE_VALUE )
            {
                return;
            }

            std::vector<PROCESSENTRY32W> entries;
            PROCESSENTRY32W entry{};
            entry.dwSize = sizeof( entry );

            for ( BOOL more = Process32FirstW( snapshot, &entry ); more; more = Process32NextW( snapshot, &entry ) )
            {
                entries.push_back( entry );
            }

            CloseHandle( snapshot );

            // A child can be listed before its parent, so the list is walked until nothing more is added.
            bool added = true;

            while ( added )
            {
                added = false;

                for ( const PROCESSENTRY32W& listed : entries )
                {
                    const auto parent = processes_.find( listed.th32ParentProcessID );

                    if ( parent == processes_.end() || listed.th32ProcessID == 0 || processes_.contains( listed.th32ProcessID ) )
                    {
                        continue;
                    }

                    const std::optional<std::uint64_t> created = createdAt( listed.th32ProcessID );

                    if ( !childOf( parent->second, created ) )
                    {
                        continue;
                    }

                    processes_.emplace( listed.th32ProcessID, KnownProcess{ created.value_or( 0 ) } );
                    added = true;
                }
            }
        }

        /// Whether a process listed under this parent's id is its child: begun after the parent, and before another
        /// process took the parent's id. One whose start cannot be read is taken as a child, since a window of the run's
        /// left without its outline is worse than one of the person's outlined.
        static bool childOf( const KnownProcess& parent, std::optional<std::uint64_t> created )
        {
            if ( !created.has_value() )
            {
                return true;
            }

            if ( parent.created != 0 && *created < parent.created )
            {
                return false;
            }

            return parent.replaced_by == 0 || *created < parent.replaced_by;
        }

        /// A window of the run's, never the host's own outlines, nor a window of a process that has the id of one of the
        /// run's that ended.
        bool ours( HWND window ) const
        {
            DWORD process = 0;
            GetWindowThreadProcessId( window, &process );
            const auto found = processes_.find( process );

            if ( process == host_ || found == processes_.end() || found->second.replaced_by != 0 )
            {
                return false;
            }

            if ( found->second.created == 0 )
            {
                return true;
            }

            const std::optional<std::uint64_t> now = createdAt( process );

            return !now.has_value() || *now == found->second.created;
        }

        void sweepWindows()
        {
            std::vector<HWND> windows;
            EnumWindows( collectWindow, reinterpret_cast<LPARAM>( &windows ) );
            std::set<HWND> shown;

            for ( const HWND window : windows )
            {
                if ( !ours( window ) || !IsWindowVisible( window ) || IsIconic( window ) )
                {
                    continue;
                }

                shown.insert( window );
                hold( window );
            }

            for ( auto found = borders_.begin(); found != borders_.end(); )
            {
                if ( shown.contains( found->first ) )
                {
                    ++found;

                    continue;
                }

                DestroyWindow( found->second.window );
                found = borders_.erase( found );
            }
        }

        void hold( HWND window )
        {
            const LONG_PTR style = GetWindowLongPtrW( window, GWL_EXSTYLE );

            // A window kept on top could cover Mila's own and pose as it; the person's windows stay where they put them.
            if ( ( style & WS_EX_TOPMOST ) != 0 )
            {
                const UINT flags = SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_NOOWNERZORDER;
                SetWindowPos( window, HWND_NOTOPMOST, 0, 0, 0, 0, flags );
            }

            outline( window );
        }

        void outline( HWND window )
        {
            RECT bounds{};
            const HRESULT framed = DwmGetWindowAttribute( window, DWMWA_EXTENDED_FRAME_BOUNDS, &bounds, sizeof( bounds ) );

            // Without the visible frame's bounds, the window's own, which include its invisible resize borders.
            if ( FAILED( framed ) )
            {
                GetWindowRect( window, &bounds );
            }

            RECT outer{};
            outer.left = bounds.left - kBorderThickness;
            outer.top = bounds.top - kBorderThickness;
            outer.right = bounds.right + kBorderThickness;
            outer.bottom = bounds.bottom + kBorderThickness;

            auto found = borders_.find( window );

            if ( found == borders_.end() )
            {
                const HWND made = makeBorder();

                if ( made == nullptr )
                {
                    return;
                }

                Border border;
                border.window = made;
                found = borders_.emplace( window, border ).first;
            }

            Border& border = found->second;
            const HWND above = GetWindow( window, GW_HWNDPREV );
            const bool placed_above = above == border.window;
            const bool moved = !EqualRect( &border.placed, &outer );

            if ( !moved && placed_above )
            {
                return;
            }

            const int width = outer.right - outer.left;
            const int height = outer.bottom - outer.top;
            const int placed_width = border.placed.right - border.placed.left;
            const int placed_height = border.placed.bottom - border.placed.top;

            if ( width != placed_width || height != placed_height )
            {
                shape( border.window, width, height );
            }

            // Just above the program's window, so the outline shows where the window does and is covered where it is.
            // Inserted after a topmost window it would become topmost itself, so then at the top of the others.
            HWND insert_after = HWND_TOP;
            const bool above_topmost = above != nullptr && ( GetWindowLongPtrW( above, GWL_EXSTYLE ) & WS_EX_TOPMOST ) != 0;

            if ( above != nullptr && !placed_above && !above_topmost )
            {
                insert_after = above;
            }

            UINT flags = SWP_NOACTIVATE | SWP_SHOWWINDOW | SWP_NOOWNERZORDER;

            if ( placed_above )
            {
                flags |= SWP_NOZORDER;
            }

            SetWindowPos( border.window, insert_after, outer.left, outer.top, width, height, flags );
            border.placed = outer;
        }

        static HWND makeBorder()
        {
            static const wchar_t* const kClass = L"MilaProgramOutline";
            static const ATOM registered = registerBorder( kClass );

            if ( registered == 0 )
            {
                return nullptr;
            }

            const DWORD extended = WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE;
            const HWND border = CreateWindowExW( extended, kClass, L"", WS_POPUP, 0, 0, 0, 0, nullptr, nullptr,
                GetModuleHandleW( nullptr ), nullptr );

            if ( border != nullptr )
            {
                SetLayeredWindowAttributes( border, 0, 255, LWA_ALPHA );
            }

            return border;
        }

        static ATOM registerBorder( const wchar_t* name )
        {
            WNDCLASSEXW border_class{};
            border_class.cbSize = sizeof( border_class );
            border_class.lpfnWndProc = borderProcedure;
            border_class.hInstance = GetModuleHandleW( nullptr );
            border_class.hbrBackground = CreateSolidBrush( kBorderColour );
            border_class.lpszClassName = name;

            return RegisterClassExW( &border_class );
        }

        /// The outline's shape: its rectangle less the inside, so it never covers the program's own window.
        static void shape( HWND border, int width, int height )
        {
            const HRGN outer = CreateRectRgn( 0, 0, width, height );
            const int inner_right = width - kBorderThickness;
            const int inner_bottom = height - kBorderThickness;
            const HRGN inner = CreateRectRgn( kBorderThickness, kBorderThickness, inner_right, inner_bottom );
            CombineRgn( outer, outer, inner, RGN_DIFF );
            DeleteObject( inner );

            // The window owns the region from here.
            SetWindowRgn( border, outer, TRUE );
        }

        void noteForeground( HWND window )
        {
            const bool program = ours( window );

            if ( program && !foreground_ours_ && tookItself() )
            {
                ++foreground_taken_;
            }

            foreground_ours_ = program;
        }

        /// Whether the foreground came to the program with no key or click from the person just before it, after the
        /// run's first seconds.
        bool tookItself() const
        {
            if ( std::chrono::steady_clock::now() - started_ < kStartingTime )
            {
                return false;
            }

            LASTINPUTINFO input{};
            input.cbSize = sizeof( input );

            if ( !GetLastInputInfo( &input ) )
            {
                return false;
            }

            const DWORD idle = GetTickCount() - input.dwTime;

            return idle > kPersonIdleMilliseconds;
        }

        // The callbacks Windows calls carry no context; the one watch of this process, used on its own thread only.
        static inline WindowWatch* watching_ = nullptr;

        DWORD host_;
        std::chrono::steady_clock::time_point started_;
        std::map<DWORD, KnownProcess> processes_;
        std::map<HWND, Border> borders_;
        bool foreground_ours_{ false };
        std::uint32_t foreground_taken_{ 0 };
    };

    void watchWindows( WindowWatch& watch, std::promise<DWORD>& ready )
    {
        watch.run( ready );
    }
}

namespace Mila::ProgramHost
{
    int runBeside( const wchar_t* request_file, const wchar_t* library_path, const wchar_t* title, unsigned long mila_process )
    {
        // The outlines are placed in the same coordinates as the windows they follow, on every monitor.
        SetProcessDpiAwarenessContext( DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 );

        const std::wstring name = title;
        const std::string request = readAndDelete( request_file );

        if ( request.empty() )
        {
            return refuse( L"Mila could not start " + name + L": its container was not described." );
        }

        const Library library = load( library_path );

        if ( !library.complete() )
        {
            return refuse( L"Mila could not start " + name + L": its container's library could not be loaded." );
        }

        // Opened while Mila waits on this host, so the handle is Mila's own and not a later process given its id. The
        // pipe from Mila is the first watchdog; this one holds even if another process was handed Mila's end of it.
        const HANDLE mila = OpenProcess( SYNCHRONIZE, FALSE, static_cast<DWORD>( mila_process ) );

        if ( mila == nullptr )
        {
            return refuse( L"Mila could not start " + name + L": Mila could not watch it." );
        }

        // From this thread, on the person's own desktop, which this process was started on: the program's windows
        // open beside Mila's.
        Sandbox* sandbox = nullptr;
        ErrorDetail error{};
        const std::int32_t spawned = library.spawn( request.c_str(), 0, &sandbox, &error );

        if ( spawned != 0 || sandbox == nullptr )
        {
            const std::string reason = error.message_utf8 != nullptr ? error.message_utf8 : "its container gave no reason";
            library.error_free( &error );
            const std::string words = escaped( utf8( L"Mila could not start " + name + L": " ) + reason );
            writeLine( "{\"started\":false,\"problem\":\"" + words + "\"}" );
            CloseHandle( mila );

            return 0;
        }

        const auto started = std::chrono::steady_clock::now();
        ReadStream* out_stream = library.take_stdout( sandbox );
        ReadStream* err_stream = library.take_stderr( sandbox );
        Drained out;
        Drained err;
        std::thread out_reader( [&] { drain( library, out_stream, out ); } );
        std::thread err_reader( [&] { drain( library, err_stream, err ); } );

        WindowWatch watch( GetCurrentProcessId(), started );
        std::promise<DWORD> ready;
        std::future<DWORD> watch_started = ready.get_future();
        std::thread watcher( [&] { watchWindows( watch, ready ); } );
        const DWORD watch_thread = watch_started.get();

        // Left blocked in its read when the run ends on its own; the process ends soon after.
        std::thread listener( listen );
        listener.detach();

        std::int32_t exit_code = 0;
        std::int32_t running = 1;
        std::int32_t timed_out = 0;
        bool ended = false;

        // Polled and ended from this one thread, as MXC's concurrency contract asks (streaming.rs).
        while ( running != 0 )
        {
            const std::int32_t unreadable = library.try_wait( sandbox, &exit_code, &running, &timed_out );

            if ( unreadable != 0 )
            {
                // Its state cannot be read: end it rather than leave it beside the person's windows unwatched.
                library.kill( sandbox );
                running = 0;
            }

            const bool mila_gone = WaitForSingleObject( mila, 0 ) == WAIT_OBJECT_0;

            if ( running != 0 && !ended && ( endAsked.load() || mila_gone ) )
            {
                library.kill( sandbox );
                ended = true;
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
            library.stream_free( out_stream );
        }

        if ( err_stream != nullptr )
        {
            library.stream_free( err_stream );
        }

        library.sandbox_free( sandbox );
        CloseHandle( mila );
        PostThreadMessageW( watch_thread, WM_QUIT, 0, 0 );
        watcher.join();

        std::string line = "{\"started\":true";
        line += ",\"exit_code\":" + std::to_string( exit_code );
        line += ",\"output_hex\":\"" + hex( out.kept ) + "\"";
        line += ",\"output_dropped\":" + std::to_string( out.dropped );
        line += ",\"errors_hex\":\"" + hex( err.kept ) + "\"";
        line += ",\"errors_dropped\":" + std::to_string( err.dropped );
        line += std::string( ",\"ended\":" ) + ( ended ? "true" : "false" );
        line += ",\"foreground_taken\":" + std::to_string( watch.foregroundTaken() );
        line += "}";
        writeLine( line );

        return 0;
    }
}
