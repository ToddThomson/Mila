/**
 * @file FilePath.ixx
 * @brief A path as UTF-8 text and back, and a file opened by its path, for any name the file system holds.
 */

export module Core.FilePath;

import std;

namespace Mila::Core
{
    /// A C stream that closes itself. Null when the file could not be opened.
    export using FileHandle = std::unique_ptr<std::FILE, int( * )( std::FILE* )>;

    /**
     * @brief The path as UTF-8 text, for a message, a record or another library.
     *
     * `path::string()` converts to the ANSI code page on Windows and throws for a character that page lacks, so a
     * message about such a path would fail in place of what it reports.
     */
    export [[nodiscard]] std::string utf8FromPath( const std::filesystem::path& path );

    /// The path UTF-8 text names. A path made from a std::string is read in the ANSI code page on Windows.
    export [[nodiscard]] std::filesystem::path pathFromUtf8( std::string_view text );

    /// std::fopen, by the path's own characters rather than its ANSI text on Windows. `mode` is fopen's.
    export [[nodiscard]] FileHandle openFile( const std::filesystem::path& path, std::string_view mode );
}
