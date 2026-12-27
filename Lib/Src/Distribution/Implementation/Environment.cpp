/**
 * @file Environment.cpp
 * @brief Reading the process's environment on each platform.
 */

module;
#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <cstdlib>
#endif

module Distribution.Environment;

import std;
import Core.FilePath;

namespace Mila::Distribution
{
    std::optional<std::string> readEnvironmentVariable( const char* name )
    {
#ifdef _WIN32
        const std::string_view narrow_name( name );
        const std::wstring wide_name( narrow_name.begin(), narrow_name.end() );
        std::wstring value;

        // The size asked for counts the terminator and the size returned does not. Asked again if the value grew.
        for ( DWORD needed = ::GetEnvironmentVariableW( wide_name.c_str(), nullptr, 0 ); needed > value.size(); )
        {
            value.resize( needed );
            needed = ::GetEnvironmentVariableW( wide_name.c_str(), value.data(), static_cast<DWORD>( value.size() ) );

            if ( needed < value.size() )
            {
                value.resize( needed );

                break;
            }
        }

        if ( value.empty() )
        {
            return std::nullopt;
        }

        const int bytes = ::WideCharToMultiByte( CP_UTF8, 0, value.data(), static_cast<int>( value.size() ), nullptr, 0,
            nullptr, nullptr );
        std::string text( static_cast<std::size_t>( bytes ), '\0' );
        ::WideCharToMultiByte( CP_UTF8, 0, value.data(), static_cast<int>( value.size() ), text.data(), bytes, nullptr,
            nullptr );

        return text;
#else
        const char* const value = std::getenv( name );

        if ( value == nullptr || *value == '\0' )
        {
            return std::nullopt;
        }

        return std::string( value );
#endif
    }

    std::optional<std::filesystem::path> readEnvironmentPath( const char* name )
    {
        const std::optional<std::string> value = readEnvironmentVariable( name );

        if ( !value )
        {
            return std::nullopt;
        }

        return Core::pathFromUtf8( *value );
    }
}
