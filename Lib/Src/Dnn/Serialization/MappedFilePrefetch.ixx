/**
 * @file MappedFilePrefetch.ixx
 * @brief Asks the operating system for many scattered pieces of a mapped file at once.
 */

export module Serialization.MappedFilePrefetch;

import std;

namespace Mila::Dnn::Serialization
{
    /**
     * @brief Start reading the pages that hold @p ranges of a mapped file, all of them queued to the drive together.
     *
     * Reading scattered rows by touching them faults one page after another, each a wait for the drive, and on Windows
     * each fault reads 64 KB. This names only the pages the rows are in. Call it, then read the rows: on Windows the
     * pages are resident when it returns, on Linux and the Mac they may still be arriving and a read waits for its own.
     *
     * Advice, not a guarantee: where the system declines it, the reads that follow fault as they would have without it.
     *
     * @param ranges Pieces of one or more live file mappings, in any order; empty ones are skipped.
     */
    export void prefetchMappedRanges( std::span<const std::span<const std::byte>> ranges );
}
