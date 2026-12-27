/**
 * @file FilePath.cpp
 * @brief The bodies of Core.FilePath, whose one platform difference is how a file is opened by name.
 */

module;
#include <cstdio>
#include <stdio.h>

module Core.FilePath;

import std;

namespace Mila::Core
{
    std::string utf8FromPath( const std::filesystem::path& path )
    {
        const std::u8string text = path.u8string();

        return std::string( text.begin(), text.end() );
    }

    std::filesystem::path pathFromUtf8( std::string_view text )
    {
        return std::filesystem::path( std::u8string( text.begin(), text.end() ) );
    }

    FileHandle openFile( const std::filesystem::path& path, std::string_view mode )
    {
#ifdef _WIN32
        const std::wstring wide_mode( mode.begin(), mode.end() );

        // Deprecated by the MSVC CRT in favour of _wfopen_s, which opens the file for this process alone.
#ifdef _MSC_VER
#pragma warning( suppress : 4996 )
#endif
        return FileHandle( ::_wfopen( path.c_str(), wide_mode.c_str() ), &std::fclose );
#else
        return FileHandle( std::fopen( path.c_str(), std::string( mode ).c_str() ), &std::fclose );
#endif
    }
}
