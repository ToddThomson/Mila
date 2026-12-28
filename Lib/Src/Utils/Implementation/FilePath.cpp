/**
 * @file FilePath.cpp
 * @brief The bodies of Core.FilePath, whose one platform difference is how a file is opened by name.
 */

module;
#include <cstdio>
#include <stdio.h>

#ifdef _WIN32
#include <share.h>
#endif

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

        // Shared as fopen shares it: _wfopen_s would open the file for this process alone.
        return FileHandle( ::_wfsopen( path.c_str(), wide_mode.c_str(), _SH_DENYNO ), &std::fclose );
#else
        return FileHandle( std::fopen( path.c_str(), std::string( mode ).c_str() ), &std::fclose );
#endif
    }
}
