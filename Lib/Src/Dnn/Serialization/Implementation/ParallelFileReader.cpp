/**
 * @file ParallelFileReader.cpp
 * @brief ParallelFileReader's threads, and a positioned read on each platform.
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
#  include <cerrno>
#  include <fcntl.h>
#  include <unistd.h>
#endif

module Serialization.ParallelFileReader;

import std;
import Core.FilePath;

namespace Mila::Dnn::Serialization
{
    ParallelFileReader::ParallelFileReader( const std::filesystem::path& path )
        : path_( path )
    {
        try
        {
#ifdef _WIN32
            for ( std::size_t thread = 0; thread < kThreads; ++thread )
            {
                const HANDLE file = ::CreateFileW( path_.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                    FILE_ATTRIBUTE_NORMAL, nullptr );

                if ( file == INVALID_HANDLE_VALUE )
                {
                    throw std::runtime_error( std::format( "Cannot open {}: error {}", Core::utf8FromPath( path_ ), ::GetLastError() ) );
                }

                files_.push_back( reinterpret_cast<std::intptr_t>( file ) );
            }
#else
            const int file = ::open( path_.c_str(), O_RDONLY );

            if ( file < 0 )
            {
                throw std::runtime_error( std::format( "Cannot open {}: error {}", Core::utf8FromPath( path_ ), errno ) );
            }

            files_.push_back( file );
#endif

            for ( std::size_t thread = 0; thread < kThreads; ++thread )
            {
                threads_.emplace_back( &ParallelFileReader::run, this, files_[ thread % files_.size() ] );
            }
        }
        catch ( ... )
        {
            stop();
            throw;
        }
    }

    ParallelFileReader::~ParallelFileReader()
    {
        stop();
    }

    void ParallelFileReader::read( std::span<const Piece> pieces )
    {
        std::unique_lock<std::mutex> lock( mutex_ );

        for ( const Piece& piece : pieces )
        {
            for ( std::size_t done = 0; done < piece.bytes; done += kRequestBytes )
            {
                requests_.push_back( {
                    .offset = piece.offset + done,
                    .destination = static_cast<std::byte*>( piece.destination ) + done,
                    .bytes = std::min( kRequestBytes, piece.bytes - done ) } );
            }
        }

        work_ready_.notify_all();
        work_done_.wait( lock, [this] { return requests_.empty() && running_ == 0; } );

        if ( failure_ )
        {
            std::rethrow_exception( std::exchange( failure_, nullptr ) );
        }
    }

    void ParallelFileReader::run( std::intptr_t file )
    {
        std::unique_lock<std::mutex> lock( mutex_ );

        while ( true )
        {
            work_ready_.wait( lock, [this] { return stopping_ || !requests_.empty(); } );

            if ( stopping_ )
            {
                return;
            }

            const Piece request = requests_.front();
            requests_.pop_front();
            ++running_;
            lock.unlock();

            std::exception_ptr failure;

            try
            {
                readPiece( file, request );
            }
            catch ( ... )
            {
                failure = std::current_exception();
            }

            lock.lock();
            --running_;

            if ( failure )
            {
                failure_ = failure;
                requests_.clear();
            }

            if ( requests_.empty() && running_ == 0 )
            {
                work_done_.notify_all();
            }
        }
    }

    void ParallelFileReader::readPiece( std::intptr_t file, const Piece& piece ) const
    {
        auto* destination = static_cast<std::byte*>( piece.destination );
        std::size_t done = 0;

        while ( done < piece.bytes )
        {
            const std::uint64_t position = piece.offset + done;

#ifdef _WIN32
            // A synchronous handle takes the position from here and still completes before it returns.
            OVERLAPPED at{};
            at.Offset = static_cast<DWORD>( position & 0xFFFFFFFFull );
            at.OffsetHigh = static_cast<DWORD>( position >> 32 );

            DWORD got = 0;
            const bool read = ::ReadFile( reinterpret_cast<HANDLE>( file ), destination + done,
                static_cast<DWORD>( piece.bytes - done ), &got, &at ) != 0;
#else
            const ssize_t got = ::pread( static_cast<int>( file ), destination + done, piece.bytes - done,
                static_cast<off_t>( position ) );

            if ( got < 0 && errno == EINTR )
            {
                continue;
            }

            const bool read = got >= 0;
#endif

            if ( !read || got == 0 )
            {
                throw std::runtime_error( std::format( "Read failed at offset {} ({} of {} bytes) in {}", position, done,
                    piece.bytes, Core::utf8FromPath( path_ ) ) );
            }

            done += static_cast<std::size_t>( got );
        }
    }

    void ParallelFileReader::stop() noexcept
    {
        {
            std::lock_guard<std::mutex> lock( mutex_ );
            stopping_ = true;
        }

        work_ready_.notify_all();

        for ( std::thread& thread : threads_ )
        {
            thread.join();
        }

        for ( const std::intptr_t file : files_ )
        {
#ifdef _WIN32
            ::CloseHandle( reinterpret_cast<HANDLE>( file ) );
#else
            ::close( static_cast<int>( file ) );
#endif
        }
    }
}
