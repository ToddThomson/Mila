/**
 * @file MappedFilePrefetch.cpp
 * @brief prefetchMappedRanges() on each platform.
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
#  include <sys/mman.h>
#  include <unistd.h>
#endif

module Serialization.MappedFilePrefetch;

import std;

namespace Mila::Dnn::Serialization
{
    void prefetchMappedRanges( std::span<const std::span<const std::byte>> ranges )
    {
#ifdef _WIN32
        std::vector<WIN32_MEMORY_RANGE_ENTRY> entries;
        entries.reserve( ranges.size() );

        for ( const auto& range : ranges )
        {
            if ( !range.empty() )
                entries.push_back( { const_cast<std::byte*>( range.data() ), range.size() } );
        }

        if ( !entries.empty() )
            ( void )::PrefetchVirtualMemory( ::GetCurrentProcess(), entries.size(), entries.data(), 0 );
#else
        const auto page = static_cast<std::uintptr_t>( ::sysconf( _SC_PAGESIZE ) );

        for ( const auto& range : ranges )
        {
            if ( range.empty() )
                continue;

            // madvise takes a page-aligned start.
            const auto begin = reinterpret_cast<std::uintptr_t>( range.data() );
            const std::uintptr_t first = begin & ~( page - 1 );

            ( void )::madvise( reinterpret_cast<void*>( first ), begin + range.size() - first, MADV_WILLNEED );
        }
#endif
    }
}
