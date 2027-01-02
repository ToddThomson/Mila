/**
 * @file Assistant.FilePlace.Absent.ixx
 * @brief Assistant.FilePlace where this build cannot ask the system whether a file is on this computer: no file is taken.
 *
 * One of three candidate files for Assistant.FilePlace; CMake compiles this one on Linux, whose own is not written.
 */

export module Assistant.FilePlace;

import std;

namespace Mila::Assistant
{
    /// Why a file is not opened, for the person to read. Always a reason here, since opening one could fetch it.
    export std::optional<std::string> whyFileIsElsewhere( const std::filesystem::path&, std::string_view name )
    {
        return std::format( "{} cannot be attached, because this version of Mila cannot open pictures on this system.",
            name.empty() ? std::string_view( "The picture" ) : name );
    }
}
