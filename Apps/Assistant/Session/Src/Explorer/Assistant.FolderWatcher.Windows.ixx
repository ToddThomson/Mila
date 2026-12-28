/**
 * @file Assistant.FolderWatcher.Windows.ixx
 * @brief Assistant.FolderWatcher on Windows: ReadDirectoryChangesW on the root, recursive (AssistantProjects.md 4.4).
 *
 * One of three candidate files for Assistant.FolderWatcher, one per platform.
 */

module;

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

export module Assistant.FolderWatcher;

import std;
import Assistant.IgnoreRules;

namespace Mila::Assistant
{
    /**
     * @brief Watches a root while the Project Explorer shows it, and says which of its open folders changed: an entry
     *        added, removed or renamed in one, and, for a `.gitignore` changed in any way, every open folder below it.
     *        Changes that arrive together are said once, a short moment after the last; a buffer that overflowed says
     *        every open folder.
     *
     * The callback runs on the watcher's own thread, and must not wait on anything that destroys the watcher.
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
            directory_ = ::CreateFileW( root.c_str(), FILE_LIST_DIRECTORY, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OVERLAPPED, nullptr );

            if ( directory_ == INVALID_HANDLE_VALUE )
            {
                throw std::runtime_error( "The folder cannot be watched." );
            }

            ready_ = ::CreateEventW( nullptr, TRUE, FALSE, nullptr );
            stop_ = ::CreateEventW( nullptr, TRUE, FALSE, nullptr );

            if ( ready_ == nullptr || stop_ == nullptr )
            {
                close();

                throw std::runtime_error( "The folder cannot be watched." );
            }

            // The watcher's thread asks, since Windows cancels a request when the thread that made it ends. Waited for here,
            // so a change made as soon as the watcher is made is said.
            std::promise<bool> asked;
            std::future<bool> watching = asked.get_future();

            thread_ = std::thread( [this, asked = std::move( asked )]() mutable { run( std::move( asked ) ); } );

            if ( !watching.get() )
            {
                thread_.join();
                close();

                throw std::runtime_error( "The folder cannot be watched." );
            }
        }

        ~FolderWatcher()
        {
            ::SetEvent( stop_ );

            if ( thread_.joinable() )
            {
                thread_.join();
            }

            close();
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

        static constexpr DWORD kQuietMilliseconds = 150;

        void close()
        {
            if ( directory_ != INVALID_HANDLE_VALUE )
            {
                ::CloseHandle( directory_ );
                directory_ = INVALID_HANDLE_VALUE;
            }

            if ( ready_ != nullptr )
            {
                ::CloseHandle( ready_ );
                ready_ = nullptr;
            }

            if ( stop_ != nullptr )
            {
                ::CloseHandle( stop_ );
                stop_ = nullptr;
            }
        }

        bool issue( OVERLAPPED& overlapped )
        {
            ::ResetEvent( ready_ );
            overlapped = {};
            overlapped.hEvent = ready_;

            // A write is watched too, for a .gitignore rewritten in place, which changes what the tree leaves out.
            return ::ReadDirectoryChangesW( directory_, buffer_.data(), static_cast<DWORD>( buffer_.size() * sizeof( DWORD ) ), TRUE,
                FILE_NOTIFY_CHANGE_FILE_NAME | FILE_NOTIFY_CHANGE_DIR_NAME | FILE_NOTIFY_CHANGE_LAST_WRITE, nullptr, &overlapped,
                nullptr ) != FALSE;
        }

        /// The open folders a changed entry asks to be read again (Assistant.IgnoreRules' foldersToReread).
        void noteEntry( std::wstring_view name, DWORD action )
        {
            const std::u8string text = std::filesystem::path( name ).generic_u8string();
            const std::string path( text.begin(), text.end() );

            std::lock_guard<std::mutex> lock( mutex_ );

            for ( std::string& folder : foldersToReread( path, action != FILE_ACTION_MODIFIED, open_ ) )
            {
                pending_.insert( std::move( folder ) );
            }
        }

        void noteEverything()
        {
            std::lock_guard<std::mutex> lock( mutex_ );

            pending_.insert( open_.begin(), open_.end() );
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

        /// @param asked Told whether the first request was made.
        void run( std::promise<bool> asked )
        {
            OVERLAPPED overlapped{};
            const bool watching = issue( overlapped );

            asked.set_value( watching );

            if ( !watching )
            {
                return;
            }

            bool waiting = false;

            for ( ;; )
            {
                const HANDLE handles[] = { stop_, ready_ };
                const DWORD woke = ::WaitForMultipleObjects( 2, handles, FALSE, waiting ? kQuietMilliseconds : INFINITE );

                if ( woke == WAIT_OBJECT_0 || woke == WAIT_FAILED )
                {
                    break;
                }

                if ( woke == WAIT_TIMEOUT )
                {
                    waiting = false;
                    flush();

                    continue;
                }

                DWORD bytes = 0;

                if ( !::GetOverlappedResult( directory_, &overlapped, &bytes, FALSE ) )
                {
                    // The root itself went: every open folder is read again, and says so.
                    noteEverything();
                    flush();

                    return;
                }

                if ( bytes == 0 )
                {
                    noteEverything();
                }
                else
                {
                    const std::byte* at = reinterpret_cast<const std::byte*>( buffer_.data() );

                    for ( ;; )
                    {
                        const auto* information = reinterpret_cast<const FILE_NOTIFY_INFORMATION*>( at );

                        noteEntry( std::wstring_view( information->FileName, information->FileNameLength / sizeof( wchar_t ) ),
                            information->Action );

                        if ( information->NextEntryOffset == 0 )
                        {
                            break;
                        }

                        at += information->NextEntryOffset;
                    }
                }

                waiting = true;

                if ( !issue( overlapped ) )
                {
                    noteEverything();
                    flush();

                    return;
                }
            }

            ::CancelIoEx( directory_, &overlapped );

            DWORD ignored = 0;
            ::GetOverlappedResult( directory_, &overlapped, &ignored, TRUE );
        }

        Changed changed_;
        HANDLE directory_{ INVALID_HANDLE_VALUE };
        HANDLE ready_{ nullptr };
        HANDLE stop_{ nullptr };

        // DWORD-aligned, as ReadDirectoryChangesW requires.
        std::vector<DWORD> buffer_ = std::vector<DWORD>( 16 * 1024 );

        std::mutex mutex_;
        std::set<std::string> open_;
        std::set<std::string> pending_;

        // Last, so it ends before what it uses.
        std::thread thread_;
    };
}
