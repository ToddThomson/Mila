/**
 * @file main.cpp
 * @brief mila-program-host: starts one contained run through MXC's library and ends it, with everything it started,
 *        when the program that asked for it is gone (ContainedPrograms.md 11.1).
 *
 * macOS gives no process tree that ends with its starter, and MXC ends a run's processes only from the process that
 * started it. So the run is started here, and this program's standard input is its life line: it closes when Mila
 * asks for the run to end, and the system closes it when Mila dies, however it dies.
 *
 *     mila-program-host --check <library>    MXC's version and what it supports here, a line each
 *     mila-program-host <library>            the request, one line of JSON, then the life line, on standard input;
 *                                            the run's output on 1 and 2; "exit <code>" or "error <why>" on 3
 *     mila-program-host --console <request file> <library> <title> <temporary folder>
 *                                            a program the person runs, in the terminal window Terminal opened for
 *                                            it, sharing that terminal (Apps/Assistant/AssistantProjects.md 4.6.1); the window
 *                                            stays until a key is pressed, and the run's temporary folder is removed
 */

#include <dlfcn.h>
#include <errno.h>
#include <signal.h>
#include <termios.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <system_error>
#include <thread>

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

    constexpr int kResult = 3;

    void writeAll( int descriptor, const char* bytes, std::size_t count )
    {
        while ( count > 0 )
        {
            const ssize_t written = write( descriptor, bytes, count );

            if ( written <= 0 )
            {
                return;
            }

            bytes += written;
            count -= static_cast<std::size_t>( written );
        }
    }

    int finish( const std::string& result )
    {
        writeAll( kResult, result.data(), result.size() );

        return 0;
    }

    template <typename TFunction>
    TFunction resolve( void* library, const char* name )
    {
        return reinterpret_cast<TFunction>( dlsym( library, name ) );
    }

    int check( void* library )
    {
        const auto version = resolve<const char* ( * )()>( library, "mxc_version" );
        const auto support = resolve<char* ( * )()>( library, "mxc_platform_support_json" );
        const auto string_free = resolve<void ( * )( char* )>( library, "mxc_string_free" );

        if ( version == nullptr || support == nullptr || string_free == nullptr )
        {
            return 1;
        }

        char* report = support();
        std::printf( "%s\n%s\n", version(), report == nullptr ? "{}" : report );
        string_free( report );

        return 0;
    }

    void say( const std::string& text )
    {
        writeAll( STDOUT_FILENO, text.data(), text.size() );
    }

    /// Waits for a key, so what the program printed stays to be read; the person may also close the window. Keys typed
    /// before the prompt, which the program left unread, do not count.
    int closeWhenAsked( int code )
    {
        say( "Press any key to close this window.\n" );

        termios kept{};

        if ( tcgetattr( STDIN_FILENO, &kept ) != 0 )
        {
            return code;
        }

        termios raw = kept;
        raw.c_lflag &= ~static_cast<tcflag_t>( ICANON | ECHO | ISIG );
        raw.c_cc[ VMIN ] = 1;
        raw.c_cc[ VTIME ] = 0;
        tcsetattr( STDIN_FILENO, TCSAFLUSH, &raw );

        char key = 0;

        while ( read( STDIN_FILENO, &key, 1 ) < 0 && errno == EINTR )
        {
        }

        tcsetattr( STDIN_FILENO, TCSAFLUSH, &kept );

        return code;
    }

    // Ctrl+C and Ctrl+\ reach every process in the terminal's foreground: they are the program's to answer, and must
    // not end the host, which holds the run. A handler, unlike ignoring the signal, is not passed on to the program.
    void keepRunning( int )
    {
    }

    int console( const char* request_file, void* library, const std::string& title, const std::filesystem::path& temporary )
    {
        // The window's title, as a terminal takes it.
        say( "\033]0;" + title + "\007" );

        struct sigaction keeping{};
        keeping.sa_handler = keepRunning;
        sigaction( SIGINT, &keeping, nullptr );
        sigaction( SIGQUIT, &keeping, nullptr );

        std::string request;

        {
            std::ifstream in( request_file, std::ios::binary );
            request.assign( std::istreambuf_iterator<char>( in ), std::istreambuf_iterator<char>() );
        }

        std::error_code ignored;
        std::filesystem::remove( request_file, ignored );

        const auto spawn = resolve<std::int32_t ( * )( const char*, std::int32_t, std::int32_t, Sandbox**, ErrorDetail* )>( library, "mxc_spawn_extended_json" );
        const auto wait = resolve<std::int32_t ( * )( Sandbox*, std::int32_t*, std::int32_t* )>( library, "mxc_sandbox_wait" );
        const auto sandbox_free = resolve<void ( * )( Sandbox* )>( library, "mxc_sandbox_free" );
        const auto error_free = resolve<void ( * )( ErrorDetail* )>( library, "mxc_error_detail_free" );
        std::string outcome;

        if ( request.empty() )
        {
            outcome = "Mila could not start " + title + ": its container was not described.";
        }
        else if ( spawn == nullptr || wait == nullptr || sandbox_free == nullptr || error_free == nullptr )
        {
            outcome = "Mila could not start " + title + ": its container's library lacks a function this build needs.";
        }
        else
        {
            // MXC_SPAWN_STDIO_INHERIT: the run shares this terminal, in its foreground (Notebooks/MxcConformance.md 7.8).
            constexpr std::int32_t kInheritStandardStreams = 1;
            Sandbox* sandbox = nullptr;
            ErrorDetail error{};

            if ( spawn( request.c_str(), 0, kInheritStandardStreams, &sandbox, &error ) != 0 || sandbox == nullptr )
            {
                outcome = "Mila could not start " + title + ": " + ( error.message_utf8 != nullptr ? error.message_utf8 : "its container gave no reason" );
                error_free( &error );
            }
            else
            {
                std::int32_t code = 0;
                std::int32_t timed_out = 0;
                wait( sandbox, &code, &timed_out );
                sandbox_free( sandbox );
                outcome = title + " exited with code " + std::to_string( code ) + ".";
            }
        }

        std::filesystem::remove_all( temporary, ignored );
        say( "\n" + outcome + "\n" );

        return closeWhenAsked( 0 );
    }
}

int main( int count, char** arguments )
{
    // A reader that has gone must not end this program before the run it holds is ended.
    signal( SIGPIPE, SIG_IGN );

    if ( count == 6 && std::string( arguments[ 1 ] ) == "--console" )
    {
        void* library = dlopen( arguments[ 3 ], RTLD_NOW | RTLD_LOCAL );

        if ( library == nullptr )
        {
            say( std::string( "Mila could not start " ) + arguments[ 4 ] + ": its container's library could not be loaded.\n" );
            std::error_code ignored;
            std::filesystem::remove( arguments[ 2 ], ignored );
            std::filesystem::remove_all( arguments[ 5 ], ignored );

            return closeWhenAsked( 1 );
        }

        return console( arguments[ 2 ], library, arguments[ 4 ], arguments[ 5 ] );
    }

    const bool checking = count == 3 && std::string( arguments[ 1 ] ) == "--check";

    if ( !checking && count != 2 )
    {
        std::fprintf( stderr, "mila-program-host is started by Mila to run a command.\n" );

        return 2;
    }

    void* library = dlopen( arguments[ count - 1 ], RTLD_NOW | RTLD_LOCAL );

    if ( library == nullptr )
    {
        std::fprintf( stderr, "%s\n", dlerror() );

        return 1;
    }

    if ( checking )
    {
        return check( library );
    }

    const auto spawn = resolve<std::int32_t ( * )( const char*, std::int32_t, Sandbox**, ErrorDetail* )>( library, "mxc_spawn_json" );
    const auto take_stdout = resolve<ReadStream* ( * )( Sandbox* )>( library, "mxc_sandbox_take_stdout" );
    const auto take_stderr = resolve<ReadStream* ( * )( Sandbox* )>( library, "mxc_sandbox_take_stderr" );
    const auto stream_read = resolve<std::int32_t ( * )( ReadStream*, std::uint8_t*, std::size_t, std::size_t* )>( library, "mxc_stream_read" );
    const auto try_wait = resolve<std::int32_t ( * )( Sandbox*, std::int32_t*, std::int32_t*, std::int32_t* )>( library, "mxc_sandbox_try_wait" );
    const auto wait = resolve<std::int32_t ( * )( Sandbox*, std::int32_t*, std::int32_t* )>( library, "mxc_sandbox_wait" );
    const auto kill = resolve<std::int32_t ( * )( Sandbox* )>( library, "mxc_sandbox_kill" );
    const auto sandbox_free = resolve<void ( * )( Sandbox* )>( library, "mxc_sandbox_free" );
    const auto stream_free = resolve<void ( * )( ReadStream* )>( library, "mxc_read_stream_free" );

    if ( spawn == nullptr || take_stdout == nullptr || take_stderr == nullptr || stream_read == nullptr || try_wait == nullptr
        || wait == nullptr || kill == nullptr || sandbox_free == nullptr || stream_free == nullptr )
    {
        return finish( "error MXC's library lacks a function this build needs" );
    }

    std::string request;

    for ( ;; )
    {
        char character = 0;

        if ( read( STDIN_FILENO, &character, 1 ) != 1 )
        {
            // Mila was gone before the request was whole: there is nothing to run.
            return 1;
        }

        if ( character == '\n' )
        {
            break;
        }

        request.push_back( character );
    }

    Sandbox* sandbox = nullptr;
    ErrorDetail error{};

    if ( spawn( request.c_str(), 0, &sandbox, &error ) != 0 || sandbox == nullptr )
    {
        return finish( std::string( "error " ) + ( error.message_utf8 != nullptr ? error.message_utf8 : "MXC gave no reason" ) );
    }

    std::atomic<bool> gone{ false };

    // Detached: it waits on a read nothing else can end, and the program ends with main.
    std::thread( [&gone]
        {
            char byte = 0;

            while ( read( STDIN_FILENO, &byte, 1 ) > 0 )
            {
            }

            gone.store( true );
        } ).detach();

    const auto forward = [stream_read]( ReadStream* stream, int descriptor )
        {
            std::uint8_t buffer[ 16 * 1024 ];
            std::size_t taken = 0;

            while ( stream != nullptr && stream_read( stream, buffer, sizeof( buffer ), &taken ) == 0 && taken > 0 )
            {
                writeAll( descriptor, reinterpret_cast<const char*>( buffer ), taken );
            }
        };

    ReadStream* out_stream = take_stdout( sandbox );
    ReadStream* error_stream = take_stderr( sandbox );
    std::thread out_reader( forward, out_stream, STDOUT_FILENO );
    std::thread error_reader( forward, error_stream, STDERR_FILENO );

    std::int32_t exit_code = 0;
    std::int32_t running = 1;
    std::int32_t timed_out = 0;
    bool ended = false;

    while ( running != 0 )
    {
        if ( try_wait( sandbox, &exit_code, &running, &timed_out ) != 0 )
        {
            // Its state cannot be read: end it rather than wait on what cannot be seen.
            kill( sandbox );
            running = 0;
        }

        if ( running != 0 && !ended && gone.load() )
        {
            kill( sandbox );
            ended = true;
        }

        if ( running != 0 )
        {
            std::this_thread::sleep_for( std::chrono::milliseconds( 10 ) );
        }
    }

    // try_wait only reports the exit. This ends what the run left behind, which would otherwise hold the streams open
    // and keep the readers below waiting (MxcConformance.md 7.2).
    std::int32_t waited_code = 0;
    wait( sandbox, &waited_code, &timed_out );

    out_reader.join();
    error_reader.join();

    if ( out_stream != nullptr )
    {
        stream_free( out_stream );
    }

    if ( error_stream != nullptr )
    {
        stream_free( error_stream );
    }

    sandbox_free( sandbox );

    return finish( "exit " + std::to_string( exit_code ) );
}
