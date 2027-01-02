/**
 * @file ModelStore.Cpu.cpp
 * @brief SHA-256 known answers, the store's fetch/resume/verify contract, and its records.
 *
 * The store takes its fetcher as a callable, so every case here runs offline and
 * deterministically -- including the ones that would be awkward to provoke against a real
 * server: a resumed transfer, a server that ignores the Range header, and a peer process
 * already transferring the same blob.
 *
 * C stdio rather than fstream throughout: MSVC C++23 raises C2079 on basic_istream::sentry
 * when stream I/O meets `import Mila;` in a .cpp.
 *
 * CPU only, so this rides the MILA_ENABLE_CUDA=OFF CI gate.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

import Mila;

namespace Mila::Tests::Distribution
{
    using namespace Mila::Distribution;

    namespace
    {
        using FilePointer = std::unique_ptr<std::FILE, int( * )( std::FILE* )>;

        FilePointer openFile( const std::filesystem::path& path, const char* mode )
        {
            return FilePointer( std::fopen( path.string().c_str(), mode ), &std::fclose );
        }

        std::string readWholeFile( const std::filesystem::path& path )
        {
            auto file = openFile( path, "rb" );

            if ( file == nullptr )
            {
                return {};
            }

            std::string contents;
            char buffer[ 4096 ];

            for ( ;; )
            {
                const size_t read = std::fread( buffer, 1, sizeof( buffer ), file.get() );

                if ( read == 0 )
                {
                    break;
                }

                contents.append( buffer, read );
            }

            return contents;
        }

        void writeWholeFile( const std::filesystem::path& path, std::string_view contents )
        {
            std::filesystem::create_directories( path.parent_path() );

            auto file = openFile( path, "wb" );
            ASSERT_NE( file.get(), nullptr );
            std::fwrite( contents.data(), 1, contents.size(), file.get() );
        }

        /**
         * @brief A store root under the temp directory, removed on destruction.
         */
        class ScratchStoreRoot
        {
        public:

            ScratchStoreRoot()
            {
                static int counter = 0;

                path_ = std::filesystem::temp_directory_path()
                    / std::format( "mila_store_test_{}", counter++ );

                std::error_code ignored;
                std::filesystem::remove_all( path_, ignored );
            }

            ~ScratchStoreRoot()
            {
                std::error_code ignored;
                std::filesystem::remove_all( path_, ignored );
            }

            const std::filesystem::path& path() const { return path_; }

        private:

            std::filesystem::path path_;
        };

        /// A fetcher that serves `payload`, honouring resume_from.
        BlobFetcher servingFetcher( std::string payload, int* call_count = nullptr )
        {
            return [payload = std::move( payload ), call_count](
                uint64_t resume_from,
                const std::function<bool( const char*, size_t )>& sink ) -> FetchReport
                {
                    if ( call_count != nullptr )
                    {
                        ++( *call_count );
                    }

                    if ( resume_from > payload.size() )
                    {
                        return { FetchOutcome::Failed, "resume past end" };
                    }

                    const std::string remainder = payload.substr( static_cast<size_t>( resume_from ) );

                    if ( !sink( remainder.data(), remainder.size() ) )
                    {
                        return { FetchOutcome::Failed, "sink refused" };
                    }

                    return { FetchOutcome::Complete, {} };
                };
        }

        /// Put `payload` in the store and return its digest, bypassing the fetch path.
        std::string seedBlob( ModelStore& store, const std::string& payload )
        {
            const std::string digest = sha256Hex( payload.data(), payload.size() );
            writeWholeFile( store.blobPath( digest ), payload );

            return digest;
        }

        ModelFile makeFile(
            std::string role, std::string path, std::string digest, uint64_t bytes )
        {
            ModelFile file;
            file.role = std::move( role );
            file.path = std::move( path );
            file.sha256 = std::move( digest );
            file.bytes = bytes;

            return file;
        }
    }

    // ================================================================
    // SHA-256 known answers
    // ================================================================

    TEST( Sha256, MatchesTheNistVectors )
    {
        EXPECT_EQ( sha256Hex( "", 0 ),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" );

        EXPECT_EQ( sha256Hex( "abc", 3 ),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" );

        // 56 bytes: exercises the padding path where the length does not fit the final block.
        const std::string fifty_six =
            "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        EXPECT_EQ( sha256Hex( fifty_six.data(), fifty_six.size() ),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1" );
    }

    TEST( Sha256, IsIndifferentToChunkBoundaries )
    {
        const std::string message( 1000, 'x' );
        const std::string expected = sha256Hex( message.data(), message.size() );

        // Chunk sizes chosen to straddle the 64-byte block boundary in different phases.
        for ( size_t chunk : { size_t( 1 ), size_t( 7 ), size_t( 63 ), size_t( 64 ), size_t( 65 ), size_t( 999 ) } )
        {
            Sha256 hash;

            for ( size_t offset = 0; offset < message.size(); offset += chunk )
            {
                hash.update( message.data() + offset, std::min( chunk, message.size() - offset ) );
            }

            EXPECT_EQ( hash.finish(), expected ) << "chunk size " << chunk;
        }
    }

    // ================================================================
    // Layout
    // ================================================================

    TEST( ModelStore, HonoursAnExplicitStoreRoot )
    {
        ScratchStoreRoot scratch;
        ModelStore store( scratch.path() );

        EXPECT_EQ( store.root(), scratch.path() );
        EXPECT_EQ( store.blobPath( "abcd" ).filename().string(), "sha256-abcd" );

        // One level, and the name is the key. The root holds models/, blobs/ and tmp/, so it
        // must not itself end in "models" -- that produced the Mila\models\models tree.
        EXPECT_EQ( store.recordPath( "gemma-4-12b-it-fp4" ),
            scratch.path() / "models" / "gemma-4-12b-it-fp4.json" );
    }

    TEST( ModelStore, ResolvesARootThatDoesNotDoubleTheModelsSegment )
    {
        // The default root holds models/ rather than being it.
        const auto root = resolveStoreRoot();

        EXPECT_NE( root.filename().string(), "models" );
    }

    TEST( ModelStore, DefaultRootIsTheStoreAreaOfTheMilaFolder )
    {
        // The suite names a store of its own (main.cpp), so the variable is taken away for the reading.
        const std::optional<std::string> named = readEnvironmentVariable( "MILA_CACHE_DIR" );
        const auto name = []( const std::string& value )
        {
#ifdef _WIN32
            _putenv_s( "MILA_CACHE_DIR", value.c_str() );
#else
            value.empty() ? unsetenv( "MILA_CACHE_DIR" ) : setenv( "MILA_CACHE_DIR", value.c_str(), 1 );
#endif
        };

        name( "" );
        const std::filesystem::path root = resolveStoreRoot();
        name( named.value_or( "" ) );

        EXPECT_EQ( root, resolveMilaFolder() / milaArea( {}, "Store" ) );
    }

    TEST( ModelStore, AnAreaIsNamedAsThePlatformNamesItsFolders )
    {
#if defined( _WIN32 ) || defined( __APPLE__ )
        EXPECT_EQ( milaArea( "root", "Assistant" ), std::filesystem::path( "root" ) / "Assistant" );
#else
        EXPECT_EQ( milaArea( "root", "Assistant" ), std::filesystem::path( "root" ) / "assistant" );
#endif
    }

    // ================================================================
    // Fetch, verify, publish
    // ================================================================

    TEST( ModelStore, FetchesVerifiesAndPublishesABlob )
    {
        ScratchStoreRoot scratch;
        ModelStore store( scratch.path() );

        const std::string payload = "the quick brown fox jumps over the lazy dog";
        const std::string digest = sha256Hex( payload.data(), payload.size() );

        const auto path = store.ensureBlob( "model.safetensors", digest, servingFetcher( payload ) );

        EXPECT_TRUE( std::filesystem::exists( path ) );
        EXPECT_EQ( path, store.blobPath( digest ) );
        EXPECT_EQ( readWholeFile( path ), payload );
        EXPECT_TRUE( store.contains( digest ) );
    }

    TEST( ModelStore, SecondRequestHitsTheStoreAndDoesNotFetch )
    {
        ScratchStoreRoot scratch;
        ModelStore store( scratch.path() );

        const std::string payload = "cached payload";
        const std::string digest = sha256Hex( payload.data(), payload.size() );

        int calls = 0;
        auto fetcher = servingFetcher( payload, &calls );

        store.ensureBlob( "model.safetensors", digest, fetcher );
        ASSERT_EQ( calls, 1 );

        store.ensureBlob( "model.safetensors", digest, fetcher );

        // The whole point of content-addressing: a present blob is a verified blob.
        EXPECT_EQ( calls, 1 );
    }

    TEST( ModelStore, ResumesFromAnExistingPartial )
    {
        ScratchStoreRoot scratch;
        ModelStore store( scratch.path() );

        const std::string payload = "0123456789abcdefghijklmnopqrstuvwxyz";
        const std::string digest = sha256Hex( payload.data(), payload.size() );

        // Leave a prefix where a previous attempt would have left it.
        const auto partial = scratch.path() / "tmp" / ( "sha256-" + digest + ".partial" );
        writeWholeFile( partial, payload.substr( 0, 10 ) );

        uint64_t observed_offset = 0;

        auto fetcher = [&]( uint64_t resume_from,
            const std::function<bool( const char*, size_t )>& sink ) -> FetchReport
            {
                observed_offset = resume_from;
                const std::string remainder = payload.substr( static_cast<size_t>( resume_from ) );
                sink( remainder.data(), remainder.size() );

                return { FetchOutcome::Complete, {} };
            };

        const auto path = store.ensureBlob( "model.safetensors", digest, fetcher );

        // The prefix was replayed through the hash, not re-downloaded.
        EXPECT_EQ( observed_offset, 10u );
        EXPECT_EQ( readWholeFile( path ), payload );
    }

    TEST( ModelStore, ReportsThePartialItChecksBeforeResuming )
    {
        ScratchStoreRoot scratch;
        ModelStore store( scratch.path() );

        const std::string payload = "0123456789abcdefghijklmnopqrstuvwxyz";
        const std::string digest = sha256Hex( payload.data(), payload.size() );
        writeWholeFile( scratch.path() / "tmp" / ( "sha256-" + digest + ".partial" ), payload.substr( 0, 10 ) );

        uint64_t checked = 0;
        const auto path = store.ensureBlob( "model.safetensors", digest, servingFetcher( payload ),
            [&checked]( uint64_t so_far ) { checked = so_far; return true; } );

        // The count the fetch's own progress then continues from.
        EXPECT_EQ( checked, 10u );
        EXPECT_EQ( readWholeFile( path ), payload );
    }

    TEST( ModelStore, StopsWhileCheckingThePartialAndKeepsIt )
    {
        ScratchStoreRoot scratch;
        ModelStore store( scratch.path() );

        const std::string payload = "0123456789abcdefghijklmnopqrstuvwxyz";
        const std::string digest = sha256Hex( payload.data(), payload.size() );
        const auto partial = scratch.path() / "tmp" / ( "sha256-" + digest + ".partial" );
        writeWholeFile( partial, payload.substr( 0, 10 ) );

        int calls = 0;

        EXPECT_THROW( store.ensureBlob( "model.safetensors", digest, servingFetcher( payload, &calls ),
            []( uint64_t ) { return false; } ), std::runtime_error );

        EXPECT_EQ( calls, 0 ) << "a stop while checking fetches nothing";
        EXPECT_EQ( readWholeFile( partial ), payload.substr( 0, 10 ) );
        EXPECT_FALSE( store.contains( digest ) );
    }

    TEST( ModelStore, PublishesACompletePartialWhenTheRangeIsNotSatisfiable )
    {
        // A process killed between the last write and the rename leaves a partial holding every
        // byte. Resuming from its end draws a 416, and treating that as a failure wedged the
        // store forever: the retry replayed to the same offset and never consulted the digest.
        ScratchStoreRoot scratch;
        ModelStore store( scratch.path() );

        const std::string payload = "0123456789abcdef";
        const std::string digest = sha256Hex( payload.data(), payload.size() );

        const auto partial = scratch.path() / "tmp" / ( "sha256-" + digest + ".partial" );
        writeWholeFile( partial, payload );

        uint64_t observed_offset = 0;

        auto fetcher = [&observed_offset]( uint64_t resume_from,
            const std::function<bool( const char*, size_t )>& ) -> FetchReport
            {
                observed_offset = resume_from;

                return { FetchOutcome::RangeNotSatisfiable, "offset is at or past the end" };
            };

        const auto path = store.ensureBlob( "model.safetensors", digest, fetcher );

        EXPECT_EQ( observed_offset, payload.size() );
        EXPECT_TRUE( store.contains( digest ) );
        EXPECT_EQ( readWholeFile( path ), payload );
        EXPECT_FALSE( std::filesystem::exists( partial ) );
    }

    TEST( ModelStore, RejectsAnOverlongPartialWhenTheRangeIsNotSatisfiable )
    {
        // The other half of 416: the offset can be past the end because the partial holds more
        // bytes than the file does. Falling through to the digest is what catches that, and the
        // rejected copy keeps the byte count that says which of the two happened.
        ScratchStoreRoot scratch;
        ModelStore store( scratch.path() );

        const std::string payload = "0123456789abcdef";
        const std::string digest = sha256Hex( payload.data(), payload.size() );

        const auto partial = scratch.path() / "tmp" / ( "sha256-" + digest + ".partial" );
        writeWholeFile( partial, payload + "trailing garbage" );

        auto fetcher = []( uint64_t,
            const std::function<bool( const char*, size_t )>& ) -> FetchReport
            {
                return { FetchOutcome::RangeNotSatisfiable, "offset is at or past the end" };
            };

        EXPECT_THROW(
            store.ensureBlob( "model.safetensors", digest, fetcher ),
            std::runtime_error );

        EXPECT_FALSE( store.contains( digest ) );
        EXPECT_TRUE( std::filesystem::exists( partial.string() + ".rejected" ) );
    }

    TEST( ModelStore, DiscardsThePartialWhenTheServerIgnoresTheRange )
    {
        ScratchStoreRoot scratch;
        ModelStore store( scratch.path() );

        const std::string payload = "0123456789abcdef";
        const std::string digest = sha256Hex( payload.data(), payload.size() );

        const auto partial = scratch.path() / "tmp" / ( "sha256-" + digest + ".partial" );
        writeWholeFile( partial, payload.substr( 0, 8 ) );

        auto fetcher = []( uint64_t,
            const std::function<bool( const char*, size_t )>& ) -> FetchReport
            {
                return { FetchOutcome::RangeIgnored, "sent the whole file" };
            };

        // Appending a from-zero response onto a partial would concatenate. The partial must
        // be destroyed rather than left for the next attempt to resume onto.
        EXPECT_THROW(
            store.ensureBlob( "model.safetensors", digest, fetcher ),
            std::runtime_error );

        EXPECT_FALSE( std::filesystem::exists( partial ) );
        EXPECT_FALSE( store.contains( digest ) );
    }

    TEST( ModelStore, KeepsAMismatchedBlobForInspection )
    {
        ScratchStoreRoot scratch;
        ModelStore store( scratch.path() );

        const std::string claimed = sha256Hex( "what was promised", 17 );
        const std::string served = "something else entirely";

        EXPECT_THROW(
            store.ensureBlob( "model.safetensors", claimed, servingFetcher( served ) ),
            std::runtime_error );

        EXPECT_FALSE( store.contains( claimed ) );

        // Not resumable -- it no longer occupies the .partial path -- but kept, because the
        // byte count is what separates "altered in flight" from "a length bug".
        const auto partial = scratch.path() / "tmp" / ( "sha256-" + claimed + ".partial" );
        EXPECT_FALSE( std::filesystem::exists( partial ) );

        const auto rejected = std::filesystem::path( partial.string() + ".rejected" );
        ASSERT_TRUE( std::filesystem::exists( rejected ) );
        EXPECT_EQ( readWholeFile( rejected ), served );
    }

    TEST( ModelStore, KeepsThePartialWhenAFetchFailsMidTransfer )
    {
        ScratchStoreRoot scratch;
        ModelStore store( scratch.path() );

        const std::string payload = "0123456789abcdefghij";
        const std::string digest = sha256Hex( payload.data(), payload.size() );

        auto failing = [&]( uint64_t,
            const std::function<bool( const char*, size_t )>& sink ) -> FetchReport
            {
                sink( payload.data(), 6 );

                return { FetchOutcome::Failed, "connection reset" };
            };

        EXPECT_THROW(
            store.ensureBlob( "model.safetensors", digest, failing ),
            std::runtime_error );

        // Kept on purpose: those six bytes are good, and the next attempt resumes onto them.
        const auto partial = scratch.path() / "tmp" / ( "sha256-" + digest + ".partial" );
        ASSERT_TRUE( std::filesystem::exists( partial ) );
        EXPECT_EQ( readWholeFile( partial ), payload.substr( 0, 6 ) );

        // And the retry completes.
        const auto path = store.ensureBlob( "model.safetensors", digest, servingFetcher( payload ) );
        EXPECT_EQ( readWholeFile( path ), payload );
    }

    TEST( ModelStore, PublishesNothingUntilTheDigestIsVerified )
    {
        ScratchStoreRoot scratch;
        ModelStore store( scratch.path() );

        const std::string payload = "atomicity matters";
        const std::string digest = sha256Hex( payload.data(), payload.size() );
        const auto final_path = store.blobPath( digest );

        auto observing = [&]( uint64_t,
            const std::function<bool( const char*, size_t )>& sink ) -> FetchReport
            {
                sink( payload.data(), payload.size() );

                // Mid-transfer the final path must not exist: a reader that sees it is
                // entitled to assume the bytes are complete and verified.
                EXPECT_FALSE( std::filesystem::exists( final_path ) );

                return { FetchOutcome::Complete, {} };
            };

        store.ensureBlob( "model.safetensors", digest, observing );

        EXPECT_TRUE( std::filesystem::exists( final_path ) );
    }

    TEST( ModelStore, RefusesToTransferABlobATransferInProgressHolds )
    {
        ScratchStoreRoot scratch;
        ModelStore store( scratch.path() );

        const std::string payload = "one writer at a time";
        const std::string digest = sha256Hex( payload.data(), payload.size() );
        const auto lock = scratch.path() / "tmp" / ( "sha256-" + digest + ".lock" );

        // A second transfer of the same blob started while the first holds its lock stands in for a peer process:
        // the lock is the operating system's, and refuses a second open in this process as in another. Without it
        // both would append into one deterministic .partial and interleave.
        int inner_calls = 0;
        bool refused = false;

        const BlobFetcher holding = [&]( std::uint64_t resume_from, const std::function<bool( const char*, std::size_t )>& sink )
            {
                EXPECT_TRUE( std::filesystem::exists( lock ) );

                try
                {
                    store.ensureBlob( "model.safetensors", digest, servingFetcher( payload, &inner_calls ) );
                }
                catch ( const TransferInProgressError& error )
                {
                    refused = true;
                    EXPECT_EQ( error.description(), "model.safetensors" );
                }

                return servingFetcher( payload )( resume_from, sink );
            };

        store.ensureBlob( "model.safetensors", digest, holding );

        EXPECT_TRUE( refused );
        EXPECT_EQ( inner_calls, 0 );
        EXPECT_TRUE( store.contains( digest ) );
        EXPECT_FALSE( std::filesystem::exists( lock ) ) << "the lock does not outlive its transfer";
    }

    TEST( ModelStore, ALockFileNoProcessHoldsDoesNotRefuseATransfer )
    {
        ScratchStoreRoot scratch;
        ModelStore store( scratch.path() );

        const std::string payload = "left by a process that was killed";
        const std::string digest = sha256Hex( payload.data(), payload.size() );

        // What a process killed mid-transfer left behind, and what an earlier Mila's lock was: the file alone.
        const auto lock = scratch.path() / "tmp" / ( "sha256-" + digest + ".lock" );
        writeWholeFile( lock, "" );

        store.ensureBlob( "model.safetensors", digest, servingFetcher( payload ) );

        EXPECT_TRUE( store.contains( digest ) );
        EXPECT_FALSE( std::filesystem::exists( lock ) );
    }

    TEST( ModelStore, CleanRemovesALockFileNoProcessHolds )
    {
        ScratchStoreRoot scratch;
        ModelStore store( scratch.path() );

        const auto lock = scratch.path() / "tmp" / "sha256-0000.lock";
        writeWholeFile( lock, "" );

        const RemovalReport report = store.clean();

        EXPECT_FALSE( std::filesystem::exists( lock ) );
        EXPECT_EQ( report.files_removed, 1 );
    }

    // ================================================================
    // Records -- the index that makes a store a store
    // ================================================================

    TEST( ModelStore, WritesAndReadsBackARecord )
    {
        ScratchStoreRoot scratch;
        ModelStore store( scratch.path() );

        ModelRecord record;
        record.name = "gemma-4-12b-it-fp4";
        record.architecture = "gemma";
        record.weight_quantization = "per_group_fp4_128";
        record.minimum_mila_version = "0.20.0";
        record.hub = "huggingface";
        record.revision = "570dbe0e";
        record.files.push_back( makeFile( "weights", "gemma.safetensors", "aaaa", 42 ) );

        store.writeRecord( record );

        const auto read_back = store.readRecord( "gemma-4-12b-it-fp4" );

        ASSERT_TRUE( read_back.has_value() );
        EXPECT_EQ( read_back->name, "gemma-4-12b-it-fp4" );
        EXPECT_EQ( read_back->architecture, "gemma" );
        EXPECT_EQ( read_back->weight_quantization, "per_group_fp4_128" );
        EXPECT_EQ( read_back->revision, "570dbe0e" );
        ASSERT_EQ( read_back->files.size(), 1u );
        EXPECT_EQ( read_back->files[ 0 ].sha256, "aaaa" );
        EXPECT_EQ( read_back->files[ 0 ].bytes, 42u );

        // Stamped by the store, not by the caller -- a record must say when it arrived.
        EXPECT_FALSE( read_back->installed_at.empty() );
    }

    // A model name is a filename, so before folding the store inherited the filesystem's
    // opinion of case: this resolved on Windows and failed on Linux, and the platform that
    // resolved it is the one development happens on -- so the failure only ever reached
    // someone else. The published Llama coordinates are mixed case, which is what makes it live.
    TEST( ModelStore, LocatesAModelWhateverCaseTheNameIsTypedIn )
    {
        ScratchStoreRoot scratch;
        ModelStore store( scratch.path() );

        ModelRecord record;
        record.name = "Llama-3.1-8B-Instruct-fp4";
        record.architecture = "llama";
        record.minimum_mila_version = "0.20.0";
        record.files.push_back( makeFile( "weights", "llama.safetensors", "aaaa", 42 ) );

        store.writeRecord( record );

        for ( const char* typed : { "Llama-3.1-8B-Instruct-fp4",
                                    "llama-3.1-8b-instruct-fp4",
                                    "LLAMA-3.1-8B-INSTRUCT-FP4" } )
        {
            const auto read_back = store.readRecord( typed );

            ASSERT_TRUE( read_back.has_value() ) << typed;

            // Folding keys the record, it does not rewrite the label: what comes back is the
            // name as published, whatever the caller typed to reach it.
            EXPECT_EQ( read_back->name, "Llama-3.1-8B-Instruct-fp4" ) << typed;
        }
    }

    TEST( ModelStore, TreatsTwoCasingsOfOneNameAsOneModel )
    {
        ScratchStoreRoot scratch;
        ModelStore store( scratch.path() );

        ModelRecord record;
        record.name = "Llama-3.2-3B-Instruct";
        record.architecture = "llama";
        record.minimum_mila_version = "0.20.0";
        record.files.push_back( makeFile( "weights", "llama.safetensors", "aaaa", 42 ) );

        store.writeRecord( record );

        ModelRecord shouting = record;
        shouting.name = "LLAMA-3.2-3B-INSTRUCT";

        store.writeRecord( shouting );

        // One record on disk, not two: the store's own invariant is that one name is one
        // model, and case was the one way to get around it.
        EXPECT_EQ( store.list().size(), 1u );
    }

    // The guard on rename's removal step. A change of case alone keys to the same file, so
    // writing the new record and then removing the old path is writing and deleting the same
    // thing -- the model would be gone.
    TEST( ModelStore, RenamingByCaseAloneRelabelsWithoutDestroyingTheModel )
    {
        ScratchStoreRoot scratch;
        ModelStore store( scratch.path() );

        ModelRecord record;
        record.name = "llama-3.2-3b-instruct";
        record.architecture = "llama";
        record.minimum_mila_version = "0.20.0";
        record.files.push_back( makeFile( "weights", "llama.safetensors", "aaaa", 42 ) );

        store.writeRecord( record );

        EXPECT_TRUE( store.rename( "llama-3.2-3b-instruct", "Llama-3.2-3B-Instruct" ) );

        const auto read_back = store.readRecord( "llama-3.2-3b-instruct" );

        ASSERT_TRUE( read_back.has_value() );
        EXPECT_EQ( read_back->name, "Llama-3.2-3B-Instruct" );
        ASSERT_EQ( read_back->files.size(), 1u );
        EXPECT_EQ( store.list().size(), 1u );
    }

    TEST( ModelStore, ListsEveryInstalledModel )
    {
        ScratchStoreRoot scratch;
        ModelStore store( scratch.path() );

        const std::string weights_digest = seedBlob( store, "gemma weights" );
        const std::string tokenizer_digest = seedBlob( store, "gemma tokenizer" );

        for ( const char* variant : { "fp4", "fp8" } )
        {
            ModelRecord record;
            record.name = std::string( "gemma-4-12b-it-" ) + variant;
            record.hub = "huggingface";
            record.owner = "mila-llm";
            record.repository = record.name;
            record.files.push_back( makeFile( "weights", "w.safetensors", weights_digest, 13 ) );
            record.files.push_back( makeFile( "tokenizer", "t.bin", tokenizer_digest, 15 ) );

            store.writeRecord( record );
        }

        ModelRecord local;
        local.name = "llama-3.2-3b-instruct-bf16";
        local.files.push_back( makeFile( "weights", "l.safetensors", weights_digest, 13 ) );

        store.writeRecord( local );

        const auto models = store.list();

        ASSERT_EQ( models.size(), 3u );

        // A locally published model is listed exactly like a fetched one. Origin is a field
        // on the record, never a namespace in the path.
        const bool has_local = std::any_of( models.begin(), models.end(),
            []( const StoredModel& model ) { return model.record.isLocal(); } );

        EXPECT_TRUE( has_local );

        for ( const auto& model : models )
        {
            EXPECT_TRUE( model.complete ) << model.record.name;
        }
    }

    TEST( ModelStore, LocatesAnInstalledModelAndNothingElse )
    {
        ScratchStoreRoot scratch;
        ModelStore store( scratch.path() );

        const std::string weights_digest = seedBlob( store, "the weights" );
        const std::string tokenizer_digest = seedBlob( store, "the tokenizer" );

        ModelRecord record;
        record.name = "gemma-4-12b-it-fp4";
        record.files.push_back( makeFile( "weights", "w.safetensors", weights_digest, 11 ) );
        record.files.push_back( makeFile( "tokenizer", "t.bin", tokenizer_digest, 13 ) );

        store.writeRecord( record );

        const auto located = store.locate( "gemma-4-12b-it-fp4" );

        ASSERT_TRUE( located.has_value() );
        EXPECT_EQ( located->weights_path, store.blobPath( weights_digest ) );
        EXPECT_EQ( located->tokenizer_path, store.blobPath( tokenizer_digest ) );
        EXPECT_TRUE( located->complete );

        EXPECT_FALSE( store.locate( "gemma-4-12b-it-fp8" ).has_value() );
        EXPECT_FALSE( store.locate( "not-a-model" ).has_value() );
    }

    TEST( ModelStore, RefusesToLocateAModelWhoseBlobsAreMissing )
    {
        ScratchStoreRoot scratch;
        ModelStore store( scratch.path() );

        ModelRecord record;
        record.name = "gemma-4-12b-it-fp4";
        record.files.push_back( makeFile( "weights", "w.safetensors", "deadbeef", 11 ) );

        store.writeRecord( record );

        // A caller receiving a path is entitled to bytes behind it.
        EXPECT_FALSE( store.locate( "gemma-4-12b-it-fp4" ).has_value() );

        // But the broken record is still listed, so its owner can see and repair it.
        const auto models = store.list();
        ASSERT_EQ( models.size(), 1u );
        EXPECT_FALSE( models[ 0 ].complete );
    }

    // ================================================================
    // Removal -- refcounted, because deduplication is not free
    // ================================================================

    TEST( ModelStore, RemovingOneModelKeepsTheTokenizerAnotherShares )
    {
        ScratchStoreRoot scratch;
        ModelStore store( scratch.path() );

        const std::string fp4_digest = seedBlob( store, "fp4 weights" );
        const std::string fp8_digest = seedBlob( store, "fp8 weights" );
        const std::string tokenizer_digest = seedBlob( store, "the shared tokenizer" );

        for ( const auto& [variant, digest] : std::vector<std::pair<std::string, std::string>>{
            { "fp4", fp4_digest }, { "fp8", fp8_digest } } )
        {
            ModelRecord record;
            record.name = std::string( "gemma-4-12b-it-" ) + variant;
            record.files.push_back( makeFile( "weights", "w.safetensors", digest, 11 ) );
            record.files.push_back( makeFile( "tokenizer", "t.bin", tokenizer_digest, 20 ) );

            store.writeRecord( record );
        }

        const RemovalReport report = store.remove( "gemma-4-12b-it-fp4" );

        EXPECT_EQ( report.records_removed, 1 );
        EXPECT_EQ( report.blobs_removed, 1 );

        // The removed model's own weights are gone...
        EXPECT_FALSE( store.contains( fp4_digest ) );

        // ...and the tokenizer is not, because fp8 still names it. This is the failure the
        // reference check exists to prevent, and it is silent if it is ever got wrong.
        EXPECT_TRUE( store.contains( tokenizer_digest ) );
        EXPECT_TRUE( store.contains( fp8_digest ) );
        EXPECT_TRUE( store.locate( "gemma-4-12b-it-fp8" ).has_value() );
    }

    TEST( ModelStore, RemovingTheLastModelReclaimsEverything )
    {
        ScratchStoreRoot scratch;
        ModelStore store( scratch.path() );

        const std::string weights_digest = seedBlob( store, "only weights" );
        const std::string tokenizer_digest = seedBlob( store, "only tokenizer" );

        ModelRecord record;
        record.name = "my-model-bf16";
        record.files.push_back( makeFile( "weights", "w.safetensors", weights_digest, 12 ) );
        record.files.push_back( makeFile( "tokenizer", "t.bin", tokenizer_digest, 14 ) );

        store.writeRecord( record );

        const RemovalReport report = store.remove( "my-model-bf16" );

        EXPECT_EQ( report.records_removed, 1 );
        EXPECT_EQ( report.blobs_removed, 2 );
        EXPECT_GT( report.bytes_reclaimed, 0u );
        EXPECT_FALSE( store.contains( weights_digest ) );
        EXPECT_FALSE( store.contains( tokenizer_digest ) );
        EXPECT_TRUE( store.list().empty() );
    }

    TEST( ModelStore, RemovingAModelThatIsNotInstalledIsANoOp )
    {
        ScratchStoreRoot scratch;
        ModelStore store( scratch.path() );

        const std::string digest = seedBlob( store, "unreferenced but not ours to judge" );

        ModelRecord record;
        record.name = "kept-bf16";
        record.files.push_back( makeFile( "weights", "w.safetensors", digest, 34 ) );

        store.writeRecord( record );

        const RemovalReport report = store.remove( "absent" );

        EXPECT_EQ( report.records_removed, 0 );
        EXPECT_EQ( report.blobs_removed, 0 );

        // A missing target must not trigger a sweep that reclaims a live model's blobs.
        EXPECT_TRUE( store.contains( digest ) );
    }

    // The data loss this guards against: a sweep for blobs no readable record names deleted every
    // model in a store that predates records. Removal now deletes only what the removed model named.
    TEST( ModelStore, RemovingAModelLeavesABlobNoRecordNames )
    {
        ScratchStoreRoot scratch;
        ModelStore store( scratch.path() );

        const std::string removed_digest = seedBlob( store, "the removed model's weights" );
        const std::string unnamed_digest = seedBlob( store, "a model installed before records existed" );

        ModelRecord record;
        record.name = "removed-bf16";
        record.files.push_back( makeFile( "weights", "w.safetensors", removed_digest, 27 ) );

        store.writeRecord( record );

        const RemovalReport report = store.remove( "removed-bf16" );

        EXPECT_EQ( report.records_removed, 1 );
        EXPECT_EQ( report.blobs_removed, 1 );
        EXPECT_FALSE( store.contains( removed_digest ) );
        EXPECT_TRUE( store.contains( unnamed_digest ) );
    }

    // A cancelled install: one file finished, one partway, and a tokenizer an installed model shares.
    TEST( ModelStore, DiscardingTransfersDeletesTheirPartialsAndTheBlobsNoRecordNames )
    {
        ScratchStoreRoot scratch;
        ModelStore store( scratch.path() );

        const std::string shared_digest = seedBlob( store, "the shared tokenizer" );
        const std::string finished_digest = seedBlob( store, "the cancelled model's config" );
        const std::string partway = "the cancelled model's weights";
        const std::string partway_digest = sha256Hex( partway.data(), partway.size() );
        const auto partial = scratch.path() / "tmp" / ( "sha256-" + partway_digest + ".partial" );
        writeWholeFile( partial, partway.substr( 0, 8 ) );

        ModelRecord installed;
        installed.name = "installed-fp4";
        installed.files.push_back( makeFile( "tokenizer", "t.bin", shared_digest, 20 ) );
        store.writeRecord( installed );

        const RemovalReport report = store.discardTransfers( {
            makeFile( "tokenizer", "t.bin", shared_digest, 20 ),
            makeFile( "config", "c.json", finished_digest, 28 ),
            makeFile( "weights", "w.safetensors", partway_digest, partway.size() ) } );

        EXPECT_EQ( report.blobs_removed, 1 );
        EXPECT_EQ( report.files_removed, 1 );
        EXPECT_FALSE( store.contains( finished_digest ) );
        EXPECT_FALSE( std::filesystem::exists( partial ) );
        EXPECT_TRUE( store.contains( shared_digest ) ) << "a blob an installed model names stays";
    }

    TEST( ModelStore, RemovingAModelKeepsItsBlobsWhileAnotherRecordCannotBeRead )
    {
        ScratchStoreRoot scratch;
        ModelStore store( scratch.path() );

        const std::string shared_digest = seedBlob( store, "weights the unreadable record may name" );

        ModelRecord record;
        record.name = "removed-bf16";
        record.files.push_back( makeFile( "weights", "w.safetensors", shared_digest, 38 ) );

        store.writeRecord( record );

        const auto unreadable = scratch.path() / "models" / "damaged.json";
        writeWholeFile( unreadable, "{ this is not a record" );

        // A record from a layout this store does not read is unknown in the same way.
        const auto nested = scratch.path() / "models" / "owner" / "repository" / "variant.json";
        writeWholeFile( nested, "{}" );

        const RemovalReport report = store.remove( "removed-bf16" );

        EXPECT_EQ( report.records_removed, 1 );
        EXPECT_EQ( report.blobs_removed, 0 );
        EXPECT_EQ( report.unreadable_records.size(), 2u );
        EXPECT_TRUE( store.contains( shared_digest ) );
    }

    TEST( ModelStore, WritingARecordOverAnotherDeletesTheBlobsOnlyTheReplacedOneNamed )
    {
        ScratchStoreRoot scratch;
        ModelStore store( scratch.path() );

        const std::string old_weights = seedBlob( store, "revision one weights" );
        const std::string new_weights = seedBlob( store, "revision two weights" );
        const std::string tokenizer = seedBlob( store, "the tokenizer both revisions carry" );
        const std::string shared = seedBlob( store, "a file another model also names" );
        const std::string other_tokenizer = seedBlob( store, "the other model's own tokenizer" );

        ModelRecord first;
        first.name = "refreshed-fp4";
        first.files.push_back( makeFile( "weights", "w.safetensors", old_weights, 20 ) );
        first.files.push_back( makeFile( "tokenizer", "t.bin", tokenizer, 34 ) );
        first.files.push_back( makeFile( "extra", "e.bin", shared, 31 ) );

        store.writeRecord( first );

        ModelRecord other;
        other.name = "other-fp4";
        other.files.push_back( makeFile( "weights", "w.safetensors", shared, 31 ) );
        other.files.push_back( makeFile( "tokenizer", "t.bin", other_tokenizer, 31 ) );

        store.writeRecord( other );

        ModelRecord second;
        second.name = "refreshed-fp4";
        second.files.push_back( makeFile( "weights", "w.safetensors", new_weights, 20 ) );
        second.files.push_back( makeFile( "tokenizer", "t.bin", tokenizer, 34 ) );

        store.writeRecord( second );

        EXPECT_FALSE( store.contains( old_weights ) );
        EXPECT_TRUE( store.contains( new_weights ) );
        EXPECT_TRUE( store.contains( tokenizer ) );
        EXPECT_TRUE( store.contains( shared ) );
        EXPECT_TRUE( store.locate( "refreshed-fp4" ).has_value() );
        EXPECT_TRUE( store.locate( "other-fp4" ).has_value() );
    }

    TEST( ModelStore, CleanReclaimsRejectedTransfersAndNeverTouchesBlobs )
    {
        ScratchStoreRoot scratch;
        ModelStore store( scratch.path() );

        const std::string unnamed_digest = seedBlob( store, "referenced by nothing" );

        const auto rejected = scratch.path() / "tmp" / "sha256-whatever.partial.rejected";
        writeWholeFile( rejected, "bytes that failed their digest" );

        const auto partial = scratch.path() / "tmp" / "sha256-inflight.partial";
        writeWholeFile( partial, "a resumable prefix" );

        const RemovalReport report = store.clean();

        EXPECT_EQ( report.blobs_removed, 0 );
        EXPECT_EQ( report.files_removed, 1 );
        EXPECT_TRUE( store.contains( unnamed_digest ) );
        EXPECT_FALSE( std::filesystem::exists( rejected ) );

        // A partial is good bytes a retry resumes onto, so cleaning must not silently turn a
        // cheap retry into a full re-download.
        EXPECT_TRUE( std::filesystem::exists( partial ) );

        CleanOptions discard;
        discard.discard_partials = true;

        store.clean( discard );

        EXPECT_FALSE( std::filesystem::exists( partial ) );
        EXPECT_TRUE( store.contains( unnamed_digest ) );
    }

    TEST( ModelStore, ReportsWhatItHoldsAndWhatCanBeReclaimed )
    {
        ScratchStoreRoot scratch;
        ModelStore store( scratch.path() );

        const std::string kept_digest = seedBlob( store, "referenced" );
        seedBlob( store, "unnamed" );

        ModelRecord record;
        record.name = "kept-bf16";
        record.files.push_back( makeFile( "weights", "w.safetensors", kept_digest, 10 ) );

        store.writeRecord( record );

        writeWholeFile( scratch.path() / "tmp" / "sha256-x.partial", "partial bytes" );
        writeWholeFile( scratch.path() / "tmp" / "sha256-y.partial.rejected", "rejected bytes" );

        const StoreUsage usage = store.usage();

        EXPECT_EQ( usage.model_count, 1 );
        EXPECT_EQ( usage.blob_count, 2 );
        EXPECT_EQ( usage.blob_bytes, std::string( "referenced" ).size()
            + std::string( "unnamed" ).size() );

        // Only what clean() would free. A blob no record names is not reclaimable, because nothing
        // can tell it from a model whose record is missing.
        EXPECT_EQ( usage.reclaimable_bytes, std::string( "rejected bytes" ).size() );
        EXPECT_EQ( usage.partial_bytes, std::string( "partial bytes" ).size() );
    }
}
