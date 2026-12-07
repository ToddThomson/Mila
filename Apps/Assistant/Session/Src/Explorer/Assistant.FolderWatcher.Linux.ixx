/**
 * @file Assistant.FolderWatcher.Linux.ixx
 * @brief Assistant.FolderWatcher on Linux: inotify, one watch per open folder (AssistantProjects.md 4.4).
 *
 * One of three candidate files for Assistant.FolderWatcher, one per platform. Watches are per folder and limited per
 * user, so only the folders open in the tree are watched; one refused is read again when the tree next shows.
 */

module;

#include <cerrno>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/inotify.h>
#include <unistd.h>

export module Assistant.FolderWatcher;

import std;
import Assistant.IgnoreRules;

namespace Mila::Assistant
{
    /**
     * @brief Watches a root while the Project Explorer shows it, and says which of its open folders changed: an entry
     *        added, removed or renamed in one, and, for a `.gitignore` changed in any way, every open folder below it.
     *        Changes that arrive together are said once, a short moment after the last; a queue that overflowed says
     *        every open folder.
     *
     * The callback runs on the watcher's own thread, and must not wait on anything that destroys the watcher.
     */
    export class FolderWatcher
    {
    public:

        /// The folders that changed, relative to the root in UTF-8 with `/` between their parts, `""` for the root.
        using Changed = std::function<void( std::vector<std::string> )>;

        /// @throws std::runtime_error when nothing can be watched here.
        FolderWatcher( const std::filesystem::path& root, Changed changed )
            : root_( root ), changed_( std::move( changed ) )
        {
            notify_ = ::inotify_init1( IN_NONBLOCK | IN_CLOEXEC );
            wake_ = ::eventfd( 0, EFD_NONBLOCK | EFD_CLOEXEC );

            if ( notify_ < 0 || wake_ < 0 )
            {
                close();

                throw std::runtime_error( "The folder cannot be watched." );
            }

            thread_ = std::thread( [this] { run(); } );
        }

        ~FolderWatcher()
        {
            const std::uint64_t one = 1;
            [[maybe_unused]] const auto written = ::write( wake_, &one, sizeof( one ) );

            if ( thread_.joinable() )
            {
                thread_.join();
            }

            close();
        }

        FolderWatcher( const FolderWatcher& ) = delete;
        FolderWatcher& operator=( const FolderWatcher& ) = delete;

        /// The folders open in the tree: each is watched, and only their changes are said.
        void watch( std::vector<std::string> folders )
        {
            std::lock_guard<std::mutex> lock( mutex_ );
            const std::set<std::string> wanted( folders.begin(), folders.end() );

            for ( auto watched = folders_.begin(); watched != folders_.end(); )
            {
                if ( !wanted.contains( watched->second ) )
                {
                    ::inotify_rm_watch( notify_, watched->first );
                    watched = folders_.erase( watched );
                }
                else
                {
                    ++watched;
                }
            }

            for ( const std::string& folder : wanted )
            {
                const bool held = std::ranges::any_of( folders_, [ & ]( const auto& entry ) { return entry.second == folder; } );

                if ( held )
                {
                    continue;
                }

                const std::filesystem::path path = root_ / std::filesystem::path( std::u8string( folder.begin(), folder.end() ) );
                // A finished write is watched too, for a .gitignore rewritten in place, which changes what the tree leaves out.
                const int descriptor = ::inotify_add_watch( notify_, path.c_str(),
                    IN_CREATE | IN_DELETE | IN_MOVED_FROM | IN_MOVED_TO | IN_CLOSE_WRITE | IN_DELETE_SELF | IN_MOVE_SELF | IN_ONLYDIR
                        | IN_DONT_FOLLOW );

                if ( descriptor >= 0 )
                {
                    folders_[ descriptor ] = folder;
                }
            }
        }

    private:

        static constexpr int kQuietMilliseconds = 150;

        void close()
        {
            if ( notify_ >= 0 )
            {
                ::close( notify_ );
                notify_ = -1;
            }

            if ( wake_ >= 0 )
            {
                ::close( wake_ );
                wake_ = -1;
            }
        }

        static std::string parentOf( const std::string& folder )
        {
            const std::size_t slash = folder.rfind( '/' );

            return slash == std::string::npos ? std::string() : folder.substr( 0, slash );
        }

        /// What one read of the queue says, the folders it names kept until the queue is quiet.
        void readEvents()
        {
            alignas( inotify_event ) char buffer[ 16 * 1024 ];

            for ( ;; )
            {
                const ssize_t length = ::read( notify_, buffer, sizeof( buffer ) );

                if ( length <= 0 )
                {
                    return;
                }

                std::lock_guard<std::mutex> lock( mutex_ );

                for ( char* at = buffer; at < buffer + length; )
                {
                    const auto* event = reinterpret_cast<const inotify_event*>( at );

                    at += sizeof( inotify_event ) + event->len;

                    if ( ( event->mask & IN_Q_OVERFLOW ) != 0 )
                    {
                        for ( const auto& entry : folders_ )
                        {
                            pending_.insert( entry.second );
                        }

                        continue;
                    }

                    const auto found = folders_.find( event->wd );

                    if ( found == folders_.end() )
                    {
                        continue;
                    }

                    if ( ( event->mask & IN_IGNORED ) != 0 )
                    {
                        folders_.erase( found );

                        continue;
                    }

                    // A folder that went is said by the folder above it, which listed it.
                    if ( ( event->mask & ( IN_DELETE_SELF | IN_MOVE_SELF ) ) != 0 || event->len == 0 )
                    {
                        pending_.insert( ( event->mask & ( IN_DELETE_SELF | IN_MOVE_SELF ) ) != 0 ? parentOf( found->second ) : found->second );

                        continue;
                    }

                    // An entry in a watched folder: what it asks to be read again (Assistant.IgnoreRules' foldersToReread).
                    const std::string name( event->name );
                    const std::string path = found->second.empty() ? name : found->second + "/" + name;
                    std::set<std::string> open;

                    for ( const auto& entry : folders_ )
                    {
                        open.insert( entry.second );
                    }

                    for ( std::string& folder : foldersToReread( path, ( event->mask & IN_CLOSE_WRITE ) == 0, open ) )
                    {
                        pending_.insert( std::move( folder ) );
                    }
                }
            }
        }

        void flush()
        {
            std::vector<std::string> folders;

            {
                std::lock_guard<std::mutex> lock( mutex_ );
                folders.assign( pending_.begin(), pending_.end() );
                pending_.clear();
            }

            if ( !folders.empty() )
            {
                changed_( std::move( folders ) );
            }
        }

        void run()
        {
            bool waiting = false;

            for ( ;; )
            {
                pollfd watched[] = { { wake_, POLLIN, 0 }, { notify_, POLLIN, 0 } };
                const int woke = ::poll( watched, 2, waiting ? kQuietMilliseconds : -1 );

                if ( woke < 0 && errno == EINTR )
                {
                    continue;
                }

                if ( woke < 0 || ( watched[ 0 ].revents & POLLIN ) != 0 )
                {
                    return;
                }

                if ( woke == 0 )
                {
                    waiting = false;
                    flush();

                    continue;
                }

                readEvents();
                waiting = true;
            }
        }

        std::filesystem::path root_;
        Changed changed_;
        int notify_{ -1 };
        int wake_{ -1 };

        std::mutex mutex_;

        // Each watch's descriptor and the folder it watches.
        std::map<int, std::string> folders_;
        std::set<std::string> pending_;

        // Last, so it ends before what it uses.
        std::thread thread_;
    };
}
