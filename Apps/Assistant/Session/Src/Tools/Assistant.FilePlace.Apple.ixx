/**
 * @file Assistant.FilePlace.Apple.ixx
 * @brief Whether a file the person attaches is on this Mac, asked of macOS without opening it.
 *
 * One of three candidate files for Assistant.FilePlace; CMake compiles this one on macOS.
 */

module;

#include <errno.h>
#include <sys/mount.h>
#include <sys/param.h>
#include <sys/resource.h>
#include <sys/stat.h>

export module Assistant.FilePlace;

import std;

namespace Mila::Assistant
{
    /// While this lives, nothing this thread does makes macOS fetch a file it keeps online: the call fails with EDEADLK.
    class WithoutFetching
    {
    public:

        WithoutFetching()
            : before_( ::getiopolicy_np( IOPOL_TYPE_VFS_MATERIALIZE_DATALESS_FILES, IOPOL_SCOPE_THREAD ) )
        {
            ::setiopolicy_np( IOPOL_TYPE_VFS_MATERIALIZE_DATALESS_FILES, IOPOL_SCOPE_THREAD, IOPOL_MATERIALIZE_DATALESS_FILES_OFF );
        }

        ~WithoutFetching()
        {
            ::setiopolicy_np( IOPOL_TYPE_VFS_MATERIALIZE_DATALESS_FILES, IOPOL_SCOPE_THREAD,
                before_ < 0 ? IOPOL_MATERIALIZE_DATALESS_FILES_DEFAULT : before_ );
        }

        WithoutFetching( const WithoutFetching& ) = delete;
        WithoutFetching& operator=( const WithoutFetching& ) = delete;

    private:

        int before_;
    };

    /**
     * @brief Why a file is not opened for being somewhere else, for the person to read, or nothing when it is on this Mac.
     *
     * Opening one that iCloud or another service keeps online, or one on a network drive, makes the system fetch it (Messages.md 8.1).
     */
    export std::optional<std::string> whyFileIsElsewhere( const std::filesystem::path& file, std::string_view name )
    {
        const std::string called = name.empty() ? std::string( "The picture" ) : std::string( name );
        const std::string path = file.string();
        const WithoutFetching without_fetching;

        struct ::statfs drive{};
        struct ::stat about{};
        const bool read = ::statfs( path.c_str(), &drive ) == 0 && ::stat( path.c_str(), &about ) == 0;

        // EDEADLK: a folder on the way to it is itself kept online.
        if ( !read && errno != EDEADLK )
        {
            return std::format( "{} could not be read.", called );
        }

        if ( read && ( drive.f_flags & MNT_LOCAL ) == 0 )
        {
            return std::format( "{} is on a network drive. Copy it to this computer, then attach it.", called );
        }

        if ( !read || ( about.st_flags & SF_DATALESS ) != 0 )
        {
            const std::string_view where = path.contains( "/Mobile Documents/" ) ? "in iCloud" : path.contains( "OneDrive" ) ? "in OneDrive" : "online";

            return std::format( "{} is still {}. Download it, then attach it.", called, where );
        }

        return std::nullopt;
    }
}
