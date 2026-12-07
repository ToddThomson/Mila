/**
 * @file Assistant.FolderWatcher.Apple.ixx
 * @brief Assistant.FolderWatcher on macOS: FSEvents on the root, delivered on a queue of its own
 *        (AssistantProjects.md 4.4).
 *
 * One of three candidate files for Assistant.FolderWatcher, one per platform. FSEvents says which entries changed,
 * coalescing what arrives within its latency, so the folders that list them are said as it gives them.
 */

module;

#include <CoreServices/CoreServices.h>
#include <dispatch/dispatch.h>

export module Assistant.FolderWatcher;

import std;
import Assistant.IgnoreRules;

namespace Mila::Assistant
{
    /**
     * @brief Watches a root while the Project Explorer shows it, and says which of its open folders changed: an entry
     *        added, removed or renamed in one, and, for a `.gitignore` changed in any way, every open folder below it. A
     *        history FSEvents could not keep, or a change to the root itself, says every open folder.
     *
     * The callback runs on the watcher's own queue, and must not wait on anything that destroys the watcher.
     */
    export class FolderWatcher
    {
    public:

        /// The folders that changed, relative to the root in UTF-8 with `/` between their parts, `""` for the root.
        using Changed = std::function<void( std::vector<std::string> )>;

        /// @throws std::runtime_error when the root cannot be watched.
        FolderWatcher( const std::filesystem::path& root, Changed changed )
            : changed_( std::move( changed ) )
        {
            std::error_code error;

            // FSEvents names folders by their real path: /private/var, not /var.
            const std::filesystem::path real = std::filesystem::canonical( root, error );
            const std::u8string text = ( error ? root : real ).u8string();

            root_ = std::string( text.begin(), text.end() );

            while ( root_.size() > 1 && root_.back() == '/' )
            {
                root_.pop_back();
            }

            CFStringRef path = ::CFStringCreateWithCString( nullptr, root_.c_str(), kCFStringEncodingUTF8 );
            const void* values[] = { path };
            CFArrayRef paths = ::CFArrayCreate( nullptr, values, 1, &kCFTypeArrayCallBacks );
            FSEventStreamContext context{ 0, this, nullptr, nullptr, nullptr };

            // Item events, each naming its entry, so a .gitignore rewritten in place is told from any other write.
            stream_ = ::FSEventStreamCreate( nullptr, &FolderWatcher::onEvents, &context, paths, kFSEventStreamEventIdSinceNow, 0.15,
                kFSEventStreamCreateFlagWatchRoot | kFSEventStreamCreateFlagNoDefer | kFSEventStreamCreateFlagFileEvents );
            ::CFRelease( paths );
            ::CFRelease( path );

            if ( stream_ == nullptr )
            {
                throw std::runtime_error( "The folder cannot be watched." );
            }

            queue_ = ::dispatch_queue_create( "mila.assistant.folder-watcher", DISPATCH_QUEUE_SERIAL );
            ::FSEventStreamSetDispatchQueue( stream_, queue_ );

            if ( !::FSEventStreamStart( stream_ ) )
            {
                ::FSEventStreamInvalidate( stream_ );
                ::FSEventStreamRelease( stream_ );
                ::dispatch_release( queue_ );

                throw std::runtime_error( "The folder cannot be watched." );
            }
        }

        ~FolderWatcher()
        {
            ::FSEventStreamStop( stream_ );
            ::FSEventStreamInvalidate( stream_ );

            // Whatever the queue already holds runs before the watcher goes.
            ::dispatch_sync_f( queue_, nullptr, []( void* ) {} );
            ::FSEventStreamRelease( stream_ );
            ::dispatch_release( queue_ );
        }

        FolderWatcher( const FolderWatcher& ) = delete;
        FolderWatcher& operator=( const FolderWatcher& ) = delete;

        /// The folders open in the tree: only their changes are said.
        void watch( std::vector<std::string> folders )
        {
            std::lock_guard<std::mutex> lock( mutex_ );

            open_ = std::set<std::string>( std::make_move_iterator( folders.begin() ), std::make_move_iterator( folders.end() ) );
        }

    private:

        static void onEvents( ConstFSEventStreamRef, void* information, std::size_t count, void* event_paths,
            const FSEventStreamEventFlags flags[], const FSEventStreamEventId[] )
        {
            static_cast<FolderWatcher*>( information )->noteEvents( count, static_cast<char**>( event_paths ), flags );
        }

        void noteEvents( std::size_t count, char** paths, const FSEventStreamEventFlags flags[] )
        {
            std::vector<std::string> folders;

            {
                std::lock_guard<std::mutex> lock( mutex_ );
                std::set<std::string> changed;

                for ( std::size_t index = 0; index < count; ++index )
                {
                    if ( ( flags[ index ] & ( kFSEventStreamEventFlagMustScanSubDirs | kFSEventStreamEventFlagRootChanged
                        | kFSEventStreamEventFlagUserDropped | kFSEventStreamEventFlagKernelDropped ) ) != 0 )
                    {
                        changed.insert( open_.begin(), open_.end() );

                        continue;
                    }

                    std::string path( paths[ index ] );

                    while ( path.size() > 1 && path.back() == '/' )
                    {
                        path.pop_back();
                    }

                    // An entry of the root, relative to it; the root itself is said by its own flag above.
                    if ( !path.starts_with( root_ + "/" ) )
                    {
                        continue;
                    }

                    const std::string entry = path.substr( root_.size() + 1 );
                    const bool named = ( flags[ index ] & ( kFSEventStreamEventFlagItemCreated | kFSEventStreamEventFlagItemRemoved
                        | kFSEventStreamEventFlagItemRenamed ) ) != 0;

                    // What it asks to be read again (Assistant.IgnoreRules' foldersToReread).
                    for ( std::string& folder : foldersToReread( entry, named, open_ ) )
                    {
                        changed.insert( std::move( folder ) );
                    }
                }

                folders.assign( changed.begin(), changed.end() );
            }

            if ( !folders.empty() )
            {
                changed_( std::move( folders ) );
            }
        }

        Changed changed_;
        std::string root_;
        FSEventStreamRef stream_{ nullptr };
        dispatch_queue_t queue_{ nullptr };

        std::mutex mutex_;
        std::set<std::string> open_;
    };
}
