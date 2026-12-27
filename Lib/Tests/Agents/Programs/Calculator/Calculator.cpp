/**
 * @file Calculator.cpp
 * @brief The test program for a program with a window run beside Mila (Apps/Assistant/AssistantWindowPrograms.md 9): a plain
 *        Win32 calculator that prints what it shows as it closes.
 *
 * As the person uses it, it is the calculator a chat might build. For the tests it takes:
 *   --press <keys>       keys pressed as it opens, such as "12+30=", so a run has a known result;
 *   --close-after <ms>   closes itself after that long, so a run ends without a person;
 *   --write <path>       writes a file there as it opens and prints whether it could, so a test sees what the
 *                        container lets it write;
 *   --write-temp         the same in its temporary folder, which MXC puts in the run's own profile, removed as the
 *                        run ends.
 * On close it prints "result: <what it shows>" to its standard output, which the host returns.
 */

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <shellapi.h>

#include <array>
#include <cstdio>
#include <cwchar>
#include <string>
#include <string_view>

namespace
{
    constexpr int kDisplayId = 100;
    constexpr int kFirstKeyId = 200;
    constexpr UINT_PTR kCloseTimer = 1;

    constexpr int kKeyWidth = 56;
    constexpr int kKeyHeight = 44;
    constexpr int kMargin = 8;

    // The keys in rows as they are drawn; each key's id is its place here.
    constexpr std::array<std::wstring_view, 16> kKeys = {
        L"7", L"8", L"9", L"/",
        L"4", L"5", L"6", L"*",
        L"1", L"2", L"3", L"-",
        L"C", L"0", L"=", L"+"
    };

    /// What the calculator holds: the number being typed, the one before it and the operation between them.
    struct Calculation
    {
        std::wstring shown{ L"0" };
        double held{ 0.0 };
        wchar_t operation{ 0 };
        bool fresh{ true };
    };

    Calculation calculation;
    HWND display = nullptr;

    void writeOut( std::string_view text )
    {
        // A program with a window has standard output only when its parent gave it one, as the host does.
        const HANDLE output = GetStdHandle( STD_OUTPUT_HANDLE );

        if ( output == nullptr || output == INVALID_HANDLE_VALUE )
        {
            return;
        }

        DWORD written = 0;
        const DWORD size = static_cast<DWORD>( text.size() );
        WriteFile( output, text.data(), size, &written, nullptr );
    }

    std::string narrow( std::wstring_view text )
    {
        if ( text.empty() )
        {
            return {};
        }

        const int length = static_cast<int>( text.size() );
        const int needed = WideCharToMultiByte( CP_UTF8, 0, text.data(), length, nullptr, 0, nullptr, nullptr );
        std::string result( static_cast<std::size_t>( needed ), '\0' );
        WideCharToMultiByte( CP_UTF8, 0, text.data(), length, result.data(), needed, nullptr, nullptr );

        return result;
    }

    std::wstring formatNumber( double value )
    {
        std::array<wchar_t, 64> buffer{};
        std::swprintf( buffer.data(), buffer.size(), L"%.12g", value );

        return std::wstring( buffer.data() );
    }

    double apply( double left, wchar_t operation, double right )
    {
        if ( operation == L'+' )
        {
            return left + right;
        }

        if ( operation == L'-' )
        {
            return left - right;
        }

        if ( operation == L'*' )
        {
            return left * right;
        }

        if ( operation == L'/' )
        {
            return left / right;
        }

        return right;
    }

    void show()
    {
        if ( display != nullptr )
        {
            SetWindowTextW( display, calculation.shown.c_str() );
        }
    }

    void press( wchar_t key )
    {
        if ( key >= L'0' && key <= L'9' )
        {
            if ( calculation.fresh )
            {
                calculation.shown.clear();
                calculation.fresh = false;
            }

            if ( calculation.shown == L"0" )
            {
                calculation.shown.clear();
            }

            calculation.shown.push_back( key );
            show();

            return;
        }

        if ( key == L'C' || key == L'c' )
        {
            calculation = Calculation{};
            show();

            return;
        }

        const double current = std::wcstod( calculation.shown.c_str(), nullptr );
        const double result = apply( calculation.held, calculation.operation, current );

        if ( key == L'=' )
        {
            calculation.shown = formatNumber( result );
            calculation.held = 0.0;
            calculation.operation = 0;
            calculation.fresh = true;
            show();

            return;
        }

        if ( key == L'+' || key == L'-' || key == L'*' || key == L'/' )
        {
            calculation.held = calculation.operation == 0 ? current : result;
            calculation.operation = key;
            calculation.shown = formatNumber( calculation.held );
            calculation.fresh = true;
            show();
        }
    }

    void writeFile( const std::wstring& path )
    {
        const HANDLE file = CreateFileW( path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr );
        const std::string named = narrow( path );

        if ( file == INVALID_HANDLE_VALUE )
        {
            writeOut( "could not write " + named + "\n" );

            return;
        }

        const std::string_view content = "written by the calculator\n";
        DWORD written = 0;
        const DWORD size = static_cast<DWORD>( content.size() );
        WriteFile( file, content.data(), size, &written, nullptr );
        CloseHandle( file );
        writeOut( "wrote " + named + "\n" );
    }

    void layout( HWND window )
    {
        const HINSTANCE instance = reinterpret_cast<HINSTANCE>( GetWindowLongPtrW( window, GWLP_HINSTANCE ) );
        const int display_width = 4 * kKeyWidth + 3 * kMargin;
        const HMENU display_id = reinterpret_cast<HMENU>( static_cast<INT_PTR>( kDisplayId ) );
        display = CreateWindowExW( WS_EX_CLIENTEDGE, L"STATIC", L"0", WS_CHILD | WS_VISIBLE | SS_RIGHT, kMargin, kMargin,
            display_width, kKeyHeight, window, display_id, instance, nullptr );

        for ( std::size_t index = 0; index < kKeys.size(); ++index )
        {
            const int column = static_cast<int>( index % 4 );
            const int row = static_cast<int>( index / 4 );
            const int left = kMargin + column * ( kKeyWidth + kMargin );
            const int top = 2 * kMargin + kKeyHeight + row * ( kKeyHeight + kMargin );
            const int id = kFirstKeyId + static_cast<int>( index );
            const HMENU key_id = reinterpret_cast<HMENU>( static_cast<INT_PTR>( id ) );
            const std::wstring label( kKeys[ index ] );
            CreateWindowExW( 0, L"BUTTON", label.c_str(), WS_CHILD | WS_VISIBLE | BS_PUSHBUTTON, left, top, kKeyWidth, kKeyHeight,
                window, key_id, instance, nullptr );
        }
    }

    LRESULT CALLBACK windowProcedure( HWND window, UINT message, WPARAM wparam, LPARAM lparam )
    {
        if ( message == WM_CREATE )
        {
            layout( window );

            return 0;
        }

        if ( message == WM_COMMAND )
        {
            const int id = LOWORD( wparam );
            const int index = id - kFirstKeyId;

            if ( index >= 0 && index < static_cast<int>( kKeys.size() ) )
            {
                press( kKeys[ static_cast<std::size_t>( index ) ].front() );
            }

            return 0;
        }

        if ( message == WM_CHAR )
        {
            press( static_cast<wchar_t>( wparam ) );

            return 0;
        }

        if ( message == WM_TIMER && wparam == kCloseTimer )
        {
            KillTimer( window, kCloseTimer );
            PostMessageW( window, WM_CLOSE, 0, 0 );

            return 0;
        }

        if ( message == WM_DESTROY )
        {
            // What it shows is its result, printed as it closes so the run that started it has it.
            writeOut( "result: " + narrow( calculation.shown ) + "\n" );
            PostQuitMessage( 0 );

            return 0;
        }

        return DefWindowProcW( window, message, wparam, lparam );
    }

    bool hasOption( int count, wchar_t** arguments, std::wstring_view option )
    {
        for ( int index = 1; index < count; ++index )
        {
            if ( option == arguments[ index ] )
            {
                return true;
            }
        }

        return false;
    }

    std::wstring temporaryFile()
    {
        std::array<wchar_t, MAX_PATH + 1> folder{};
        const DWORD length = GetTempPathW( static_cast<DWORD>( folder.size() ), folder.data() );

        return std::wstring( folder.data(), length ) + L"calculator.txt";
    }

    /// The value after @p option on the command line, or empty.
    std::wstring optionValue( int count, wchar_t** arguments, std::wstring_view option )
    {
        for ( int index = 1; index + 1 < count; ++index )
        {
            if ( option == arguments[ index ] )
            {
                return arguments[ index + 1 ];
            }
        }

        return {};
    }
}

int WINAPI wWinMain( HINSTANCE instance, HINSTANCE, PWSTR, int show_command )
{
    int count = 0;
    wchar_t** arguments = CommandLineToArgvW( GetCommandLineW(), &count );
    const std::wstring keys = optionValue( count, arguments, L"--press" );
    const std::wstring close_after = optionValue( count, arguments, L"--close-after" );
    const std::wstring write_to = optionValue( count, arguments, L"--write" );
    const bool write_temporary = hasOption( count, arguments, L"--write-temp" );
    LocalFree( arguments );

    if ( !write_to.empty() )
    {
        writeFile( write_to );
    }

    if ( write_temporary )
    {
        writeFile( temporaryFile() );
    }

    WNDCLASSEXW window_class{};
    window_class.cbSize = sizeof( window_class );
    window_class.lpfnWndProc = windowProcedure;
    window_class.hInstance = instance;
    window_class.hCursor = LoadCursorW( nullptr, IDC_ARROW );
    window_class.hbrBackground = reinterpret_cast<HBRUSH>( COLOR_BTNFACE + 1 );
    window_class.lpszClassName = L"MilaTestCalculator";
    RegisterClassExW( &window_class );

    const int width = 4 * kKeyWidth + 5 * kMargin + 16;
    const int height = 5 * kKeyHeight + 7 * kMargin + 40;
    const DWORD style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
    const HWND window = CreateWindowExW( 0, L"MilaTestCalculator", L"Calculator", style, CW_USEDEFAULT, CW_USEDEFAULT, width, height,
        nullptr, nullptr, instance, nullptr );

    if ( window == nullptr )
    {
        writeOut( "could not open its window\n" );

        return 2;
    }

    ShowWindow( window, show_command );
    UpdateWindow( window );

    for ( const wchar_t key : keys )
    {
        press( key );
    }

    if ( !close_after.empty() )
    {
        const UINT milliseconds = static_cast<UINT>( std::wcstoul( close_after.c_str(), nullptr, 10 ) );
        SetTimer( window, kCloseTimer, milliseconds, nullptr );
    }

    MSG message{};

    while ( GetMessageW( &message, nullptr, 0, 0 ) > 0 )
    {
        TranslateMessage( &message );
        DispatchMessageW( &message );
    }

    return 0;
}
