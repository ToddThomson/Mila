/**
 * @file Assistant.FilePlace.Windows.ixx
 * @brief Whether a file the person attaches is on this computer, asked of Windows without opening it.
 *
 * One of three candidate files for Assistant.FilePlace; CMake compiles this one on Windows.
 */

module;

#ifndef WIN32_LEAN_AND_MEAN
#  define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#  define NOMINMAX
#endif
#include <windows.h>

export module Assistant.FilePlace;

import std;

namespace Mila::Assistant
{
    /**
     * @brief Why a file is not opened for being somewhere else, for the person to read, or nothing when it is on this computer.
     *
     * Opening one that OneDrive keeps online, or one on a network drive, makes the system fetch it (Messages.md 8.1).
     */
    export std::optional<std::string> whyFileIsElsewhere( const std::filesystem::path& file, std::string_view name )
    {
        std::error_code ignored;
        const std::filesystem::path whole = std::filesystem::absolute( file, ignored );
        const std::wstring root = whole.root_path().wstring();
        const std::string called = name.empty() ? std::string( "The picture" ) : std::string( name );

        // \\server\share, however it is written, and a drive letter mapped to one. \\?\C:\ is this computer's.
        const bool local_long_path = root.starts_with( L"\\\\?\\" ) && !root.starts_with( L"\\\\?\\UNC" );

        if ( ( root.starts_with( L"\\\\" ) && !local_long_path ) || ::GetDriveTypeW( root.c_str() ) == DRIVE_REMOTE )
        {
            return std::format( "{} is on a network drive. Copy it to this computer, then attach it.", called );
        }

        const DWORD attributes = ::GetFileAttributesW( whole.c_str() );

        if ( attributes == INVALID_FILE_ATTRIBUTES )
        {
            return std::format( "{} could not be read.", called );
        }

        if ( ( attributes & ( FILE_ATTRIBUTE_OFFLINE | FILE_ATTRIBUTE_RECALL_ON_OPEN | FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS ) ) != 0 )
        {
            const bool one_drive = whole.wstring().contains( L"OneDrive" );

            return std::format( "{} is still {}. Download it, then attach it.", called, one_drive ? "in OneDrive" : "online" );
        }

        return std::nullopt;
    }
}
