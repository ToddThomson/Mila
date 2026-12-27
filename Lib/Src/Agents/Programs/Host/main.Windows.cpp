/**
 * @file main.Windows.cpp
 * @brief mila-program-host on Windows: runs one program Mila built, contained, in this console window, which the
 *        person reads and types into, and keeps the window open once it ends (Apps/Assistant/AssistantProjects.md 4.6.1).
 *
 *     mila-program-host --console <request file> <library> <title>
 *     mila-program-host --beside <request file> <library> <title> <Mila's process id>
 *
 * The request is MXC's, written by MxcProgramContainer, and is deleted once read. With --console the run is started
 * from a thread on a desktop of the host's own, as a command's run is (ContainedPrograms.md 4.4): it shares this
 * console, and sees nothing else of the person's screen (Notebooks/MxcConformance.md 7.4). With --beside the run is a
 * program with a window, opened beside Mila on the person's own desktop (Beside.Windows.cpp).
 */

#ifndef WIN32_LEAN_AND_MEAN
#  define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#  define NOMINMAX
#endif
#include <windows.h>
#include <sddl.h>

#include "Beside.Windows.h"

#include <cstdint>
#include <cstdio>
#include <cwchar>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

namespace
{
    // Layouts mirror src/ffi/mxc_ffi/src/error_detail.rs and lib.rs at microsoft/mxc v1.3.0 (#[repr(C)]), as
    // MxcProgramContainer.Windows.ixx mirrors them; MXC publishes no C header (microsoft/mxc#1449).
    struct ErrorDetail
    {
        char* message_utf8;
        char* operation_utf8;
        char* native_code_utf8;
        char* remediation_utf8;
    };

    struct Sandbox;

    // MXC_SPAWN_STDIO_INHERIT: the run uses this process's own console.
    constexpr std::int32_t kInheritStandardStreams = 1;

    using SpawnExtendedFunction = std::int32_t ( * )( const char*, std::int32_t, std::int32_t, Sandbox**, ErrorDetail* );
    using WaitFunction = std::int32_t ( * )( Sandbox*, std::int32_t*, std::int32_t* );
    using SandboxFreeFunction = void ( * )( Sandbox* );
    using ErrorDetailFreeFunction = void ( * )( ErrorDetail* );

    void say( const std::wstring& text )
    {
        DWORD written = 0;
        WriteConsoleW( GetStdHandle( STD_OUTPUT_HANDLE ), text.data(), static_cast<DWORD>( text.size() ), &written, nullptr );
    }

    std::wstring wide( const std::string& text )
    {
        const int length = MultiByteToWideChar( CP_UTF8, 0, text.data(), static_cast<int>( text.size() ), nullptr, 0 );
        std::wstring result( static_cast<std::size_t>( length ), L'\0' );
        MultiByteToWideChar( CP_UTF8, 0, text.data(), static_cast<int>( text.size() ), result.data(), length );

        return result;
    }

    bool isModifier( WORD key )
    {
        return key == VK_SHIFT || key == VK_CONTROL || key == VK_MENU || key == VK_LWIN || key == VK_RWIN || key == VK_CAPITAL
            || key == VK_NUMLOCK || key == VK_SCROLL;
    }

    /// Waits for a key, so what the program printed stays to be read; the person may also close the window. Keys typed
    /// before the prompt, which the program left unread, do not count.
    int closeWhenAsked( int code )
    {
        say( L"Press any key to close this window.\r\n" );

        const HANDLE input = GetStdHandle( STD_INPUT_HANDLE );
        FlushConsoleInputBuffer( input );

        for ( ;; )
        {
            INPUT_RECORD record{};
            DWORD read = 0;

            if ( !ReadConsoleInputW( input, &record, 1, &read ) || read == 0 )
            {
                break;
            }

            if ( record.EventType == KEY_EVENT && record.Event.KeyEvent.bKeyDown && !isModifier( record.Event.KeyEvent.wVirtualKeyCode ) )
            {
                break;
            }
        }

        return code;
    }

    /// The person's own user, as an SDDL SID string; empty when it cannot be read.
    std::wstring userSid()
    {
        HANDLE token = nullptr;

        if ( !OpenProcessToken( GetCurrentProcess(), TOKEN_QUERY, &token ) )
        {
            return {};
        }

        DWORD length = 0;
        GetTokenInformation( token, TokenUser, nullptr, 0, &length );
        std::vector<unsigned char> buffer( length );
        const BOOL read = GetTokenInformation( token, TokenUser, buffer.data(), length, &length );
        CloseHandle( token );
        wchar_t* text = nullptr;

        if ( !read || !ConvertSidToStringSidW( reinterpret_cast<TOKEN_USER*>( buffer.data() )->User.Sid, &text ) )
        {
            return {};
        }

        std::wstring sid( text );
        LocalFree( text );

        return sid;
    }

    /// A desktop of the host's own, made as Agents.ToolDesktop makes one: what user32 needs to start in an AppContainer,
    /// and nothing of the person's.
    HDESK makeDesktop()
    {
        const std::wstring sid = userSid();

        if ( sid.empty() )
        {
            return nullptr;
        }

        const std::wstring sddl = L"D:(A;;GA;;;SY)(A;;GA;;;" + sid + L")(A;;GA;;;AC)(A;;GA;;;S-1-15-2-2)S:(ML;;NW;;;LW)";
        PSECURITY_DESCRIPTOR descriptor = nullptr;

        if ( !ConvertStringSecurityDescriptorToSecurityDescriptorW( sddl.c_str(), SDDL_REVISION_1, &descriptor, nullptr ) )
        {
            return nullptr;
        }

        SECURITY_ATTRIBUTES attributes{ sizeof( attributes ), descriptor, FALSE };
        const std::wstring name = L"Mila-run-" + std::to_wstring( GetCurrentProcessId() );
        const HDESK desktop = CreateDesktopW( name.c_str(), nullptr, nullptr, 0, GENERIC_ALL, &attributes );
        LocalFree( descriptor );

        return desktop;
    }

    // Ctrl+C reaches every process on the console: it is the program's to answer, and must not end the host, which
    // holds the run. A handler, unlike ignoring the signal, is not passed on to the program.
    BOOL WINAPI keepRunning( DWORD signal )
    {
        return signal == CTRL_C_EVENT || signal == CTRL_BREAK_EVENT;
    }
}

int wmain( int count, wchar_t** arguments )
{
    if ( count == 6 && std::wstring( arguments[ 1 ] ) == L"--beside" )
    {
        const unsigned long mila = std::wcstoul( arguments[ 5 ], nullptr, 10 );

        return Mila::ProgramHost::runBeside( arguments[ 2 ], arguments[ 3 ], arguments[ 4 ], mila );
    }

    if ( count != 5 || std::wstring( arguments[ 1 ] ) != L"--console" )
    {
        std::fwprintf( stderr, L"mila-program-host is started by Mila to run a program.\n" );

        return 2;
    }

    const std::wstring title = arguments[ 4 ];
    SetConsoleTitleW( title.c_str() );
    SetConsoleCtrlHandler( keepRunning, TRUE );

    std::string request;

    {
        std::ifstream in( arguments[ 2 ], std::ios::binary );
        request.assign( std::istreambuf_iterator<char>( in ), std::istreambuf_iterator<char>() );
    }

    DeleteFileW( arguments[ 2 ] );

    if ( request.empty() )
    {
        say( L"Mila could not start " + title + L": its container was not described.\r\n" );

        return closeWhenAsked( 1 );
    }

    const HMODULE library = LoadLibraryExW( arguments[ 3 ], nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS );
    const auto spawn = library != nullptr ? reinterpret_cast<SpawnExtendedFunction>( GetProcAddress( library, "mxc_spawn_extended_json" ) ) : nullptr;
    const auto wait = library != nullptr ? reinterpret_cast<WaitFunction>( GetProcAddress( library, "mxc_sandbox_wait" ) ) : nullptr;
    const auto sandbox_free = library != nullptr ? reinterpret_cast<SandboxFreeFunction>( GetProcAddress( library, "mxc_sandbox_free" ) ) : nullptr;
    const auto error_free = library != nullptr ? reinterpret_cast<ErrorDetailFreeFunction>( GetProcAddress( library, "mxc_error_detail_free" ) ) : nullptr;

    if ( spawn == nullptr || wait == nullptr || sandbox_free == nullptr || error_free == nullptr )
    {
        say( L"Mila could not start " + title + L": its container's library could not be loaded.\r\n" );

        return closeWhenAsked( 1 );
    }

    const HDESK desktop = makeDesktop();

    if ( desktop == nullptr )
    {
        say( L"Mila could not start " + title + L": a desktop of its own could not be made for it.\r\n" );

        return closeWhenAsked( 1 );
    }

    // What the run can reach was said when it was granted, so the window holds only the program's own output.
    std::wstring outcome;

    // A thread of its own, which owns no window, so it can take the desktop the program lands on.
    std::thread runner( [&]
        {
            if ( !SetThreadDesktop( desktop ) )
            {
                outcome = L"Mila could not start " + title + L": its desktop could not be used.";

                return;
            }

            Sandbox* sandbox = nullptr;
            ErrorDetail error{};

            if ( spawn( request.c_str(), 0, kInheritStandardStreams, &sandbox, &error ) != 0 || sandbox == nullptr )
            {
                outcome = L"Mila could not start " + title + L": " + wide( error.message_utf8 != nullptr ? error.message_utf8 : "its container gave no reason" );
                error_free( &error );

                return;
            }

            std::int32_t code = 0;
            std::int32_t timed_out = 0;
            wait( sandbox, &code, &timed_out );
            sandbox_free( sandbox );
            outcome = title + L" exited with code " + std::to_wstring( code ) + L".";
        } );

    runner.join();
    CloseDesktop( desktop );
    say( L"\r\n" + outcome + L"\r\n" );

    return closeWhenAsked( 0 );
}
