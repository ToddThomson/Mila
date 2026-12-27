/**
 * @file ModelStore.ixx
 * @brief The local store of installed models: content-addressed blobs plus the records that name them.
 *
 * A blob's path is its digest, so a file present in the store has been verified and an interrupted
 * transfer cannot be mistaken for a complete one. Records are what make the store listable, and what
 * removal is refcounted against. See Specifications/Distribution/ModelDistribution.md.
 */

export module Distribution.ModelStore;

import std;
import Core.FilePath;
export import Distribution.FetchReport;
export import Distribution.ModelRecord;
export import Distribution.StoredModel;
export import Distribution.RemovalReport;
export import Distribution.StoreUsage;
export import Distribution.InstallOptions;
export import Distribution.CleanOptions;
export import Distribution.TransferInProgressError;

import nlohmann.json;
import Distribution.TransferLock;
import Distribution.Sha256;
import Distribution.Environment;
import Distribution.MilaFolder;
import Distribution.ModelManifest;
import Distribution.ModelPackage;

namespace Mila::Distribution
{
    /**
     * @brief Resolve the store root, first match wins.
     *
     * MILA_CACHE_DIR, then the `Store` area of the person's Mila folder (`resolveMilaArea`). An explicit
     * override exists because a multi-gigabyte store often does not belong on the same volume as the user
     * profile.
     *
     * The root holds models/, blobs/ and tmp/, so it does NOT end in "models" -- appending it
     * here as well as in recordPath() is what produced the `Mila\models\models` tree.
     */
    export inline std::filesystem::path resolveStoreRoot()
    {
        if ( const auto explicit_root = readEnvironmentPath( "MILA_CACHE_DIR" ) )
        {
            return *explicit_root;
        }

        return resolveMilaArea( "Store" );
    }

    /**
     * @brief The local store of installed models.
     *
     * Layout:
     * @verbatim
     *   models/<name>.json      the records -- the index, keyed by the folded name
     *   blobs/sha256-<hex>      the content
     *   tmp/                    in-flight transfers and their locks
     *   headers/                the start of published weights, read to plan them (PublishedModel)
     * @endverbatim
     *
     * A blob is deleted only by the operation that retires the record naming it: removing that
     * model, or installing over it. Nothing sweeps `blobs/` for files no record names, because a
     * store that predates records, or holds a record that no longer parses, looks exactly like one
     * full of garbage.
     */
    export class ModelStore
    {
    public:

        explicit ModelStore( std::filesystem::path root = resolveStoreRoot() )
            : root_( std::move( root ) )
        {}

        const std::filesystem::path& root() const noexcept { return root_; }

        std::filesystem::path blobPath( const std::string& sha256_hex ) const
        {
            return root_ / "blobs" / ( "sha256-" + sha256_hex );
        }

        /**
         * @brief The case-folded form of a model name, which is what keys the store.
         *
         * A name is a filename, so without folding the store inherits the filesystem's opinion
         * of case: `/install Llama-3.1-8B` resolves on Windows and fails on Linux, and the
         * developer's platform is the forgiving one -- so the failure only ever appears for
         * someone else. Folding makes one name mean one model on both.
         *
         * ASCII by hand rather than std::tolower, which is locale-dependent (a Turkish locale
         * maps 'I' to a dotless form and would key the same model two ways). requireUsableName
         * already restricts names to [A-Za-z0-9._-], so ASCII is the whole domain.
         *
         * The record keeps the name as it was published -- this folds the key, never the label.
         */
        static std::string foldName( std::string_view name )
        {
            std::string folded( name );

            for ( char& character : folded )
            {
                if ( character >= 'A' && character <= 'Z' )
                {
                    character = static_cast<char>( character - 'A' + 'a' );
                }
            }

            return folded;
        }

        std::filesystem::path recordPath( const std::string& name ) const
        {
            return root_ / "models" / ( foldName( name ) + ".json" );
        }

        bool contains( const std::string& sha256_hex ) const
        {
            std::error_code ignored;

            return std::filesystem::exists( blobPath( sha256_hex ), ignored );
        }

        // -------------------------------------------------------------------
        // Content
        // -------------------------------------------------------------------

        /**
         * @brief Ensure a blob is present, fetching it if it is not.
         *
         * Resumes from whatever a previous attempt left in tmp/, which is why the partial is named
         * after the digest rather than randomly -- a retry must be able to find it. The hash is
         * recomputed over the resumed prefix before appending, because SHA-256 is sequential and
         * cannot be restored from a byte offset alone.
         *
         * A transfer lock arbitrates between processes. Chat and the inference server share one
         * store, and the deterministic partial name that makes resume possible would otherwise let
         * two of them append into a single file and interleave. The operating system holds it
         * (TransferLock), so a process that ended mid-transfer, killed or crashed, leaves nothing that
         * refuses the next.
         *
         * On a digest mismatch the partial is kept under a rejected name rather than destroyed:
         * the bytes are known bad, but the byte count is the evidence that separates "altered in
         * flight" from "a length bug", and destroying it destroys the diagnosis.
         *
         * @param description What the blob is, for messages only -- typically the file's path in
         *        the repository it came from. The store never interprets it.
         * @param expected_sha256_hex The blob's digest, which is also its name under blobs/.
         * @param fetcher Supplies the bytes when the blob is absent, resuming from any partial.
         * @param checking Called with the bytes of the partial read back so far, as they are hashed again before the
         *        transfer resumes, which takes seconds for a large one; returning false stops it there and keeps the
         *        partial. The fetcher's own progress then continues from the same count.
         *
         * @return Path to the verified blob.
         * @throws TransferInProgressError when a live process is writing the same blob.
         * @throws std::runtime_error on fetch failure, digest mismatch, or a stop asked for while checking.
         */
        std::filesystem::path ensureBlob(
            const std::string& description,
            const std::string& expected_sha256_hex,
            const BlobFetcher& fetcher,
            const std::function<bool( std::uint64_t checked )>& checking = {} )
        {
            const auto final_path = blobPath( expected_sha256_hex );

            std::error_code ignored;

            if ( std::filesystem::exists( final_path, ignored ) )
            {
                return final_path;
            }

            std::filesystem::create_directories( final_path.parent_path() );
            std::filesystem::create_directories( root_ / "tmp" );

            const auto partial_path =
                root_ / "tmp" / ( "sha256-" + expected_sha256_hex + ".partial" );

            TransferLock lock( root_ / "tmp" / ( "sha256-" + expected_sha256_hex + ".lock" ) );

            if ( !lock.held() )
            {
                throw TransferInProgressError( description );
            }

            // Re-check under the lock: the process that held it may have been fetching exactly
            // this blob and finished while this one waited on the open.
            if ( std::filesystem::exists( final_path, ignored ) )
            {
                return final_path;
            }

            Sha256 hash;
            std::uint64_t resume_from = 0;

            if ( std::filesystem::exists( partial_path, ignored ) )
            {
                const std::optional<std::uint64_t> replayed = replayPartialIntoHash( partial_path, hash, checking );

                if ( !replayed.has_value() )
                {
                    throw std::runtime_error( std::format(
                        "ModelStore: stopped while checking the bytes already received for {}", description ) );
                }

                resume_from = *replayed;
            }

            // Append so a resumed transfer extends the partial rather than truncating it.
            std::ofstream output( partial_path, std::ios::binary
                | ( resume_from > 0 ? std::ios::app : std::ios::trunc ) );

            if ( !output.is_open() )
            {
                throw std::runtime_error(
                    "ModelStore: cannot open " + Core::utf8FromPath( partial_path ) + " for writing" );
            }

            auto sink = [&]( const char* data, std::size_t length ) -> bool
                {
                    output.write( data, static_cast<std::streamsize>( length ) );

                    if ( !output )
                    {
                        return false;
                    }

                    hash.update( data, length );

                    return true;
                };

            FetchReport report = fetcher( resume_from, sink );

            // Closed before the digest is judged: a buffered tail still in the stream would
            // make the file on disk shorter than the bytes that were hashed.
            output.close();

            if ( report.outcome == FetchOutcome::RangeIgnored )
            {
                // The server sent the whole file despite the Range header, so the partial now
                // holds a prefix followed by a second copy from byte zero. Nothing salvageable.
                std::filesystem::remove( partial_path, ignored );

                throw std::runtime_error( std::format(
                    "ModelStore: server ignored the resume request for {}; "
                    "discarded the partial, retry from the start", description ) );
            }

            // RangeNotSatisfiable is not a failure to recover from but a transfer that is already
            // over: nothing was appended because there was nothing left to send. Falling through
            // to the digest is what settles it -- a match publishes, and a partial longer than the
            // file mismatches and is kept with its byte count, which is the evidence either way.
            // Throwing here instead wedged the store forever, since every retry replayed to the
            // same offset and drew the same 416 without the digest ever being consulted.
            if ( report.outcome != FetchOutcome::Complete
                && report.outcome != FetchOutcome::RangeNotSatisfiable )
            {
                // Kept, not deleted: the bytes so far are good and a retry can resume onto them.
                throw std::runtime_error( std::format(
                    "ModelStore: fetch of {} failed: {}", description, report.message ) );
            }

            const std::string actual = hash.finish();

            if ( actual != expected_sha256_hex )
            {
                std::error_code size_error;
                const auto received = std::filesystem::file_size( partial_path, size_error );

                std::filesystem::path rejected_path = partial_path;
                rejected_path += ".rejected";
                std::filesystem::remove( rejected_path, ignored );
                std::filesystem::rename( partial_path, rejected_path, ignored );

                throw std::runtime_error( std::format(
                    "ModelStore: digest mismatch for {}\n"
                    "  expected sha256 {}\n"
                    "  actual   sha256 {}\n"
                    "  bytes received  {}\n"
                    "  kept for inspection at {}",
                    description, expected_sha256_hex, actual,
                    size_error ? 0 : received, Core::utf8FromPath( rejected_path ) ) );
            }

            // The rename is what publishes the blob. Until it lands, no reader can see a path
            // that implies verification.
            std::error_code rename_error;
            std::filesystem::rename( partial_path, final_path, rename_error );

            if ( rename_error )
            {
                // A concurrent fetch of the same digest may have won the race; its bytes are
                // equally verified, so an existing target is success rather than failure.
                if ( std::filesystem::exists( final_path, ignored ) )
                {
                    std::filesystem::remove( partial_path, ignored );

                    return final_path;
                }

                throw std::runtime_error( std::format(
                    "ModelStore: cannot publish blob {}: {}",
                    Core::utf8FromPath( final_path ), rename_error.message() ) );
            }

            return final_path;
        }

        /**
         * @brief Take a file that is already on disk into the store, verifying it on the way.
         *
         * The counterpart to ensureBlob for bytes that need no transfer. It hashes rather than
         * trusting the caller, because the store's whole guarantee is that a path names its
         * content -- a blob adopted unverified would poison every later cache hit.
         *
         * A move publishes by rename when the package and the store share a volume, which costs
         * nothing whatever the file's size. Across volumes there is no atomic move, so the bytes
         * go through tmp/ and are renamed from there: a partial copy must never occupy a path
         * that implies verification.
         *
         * @return Path to the verified blob.
         * @throws TransferInProgressError when a live process is writing the same blob.
         * @throws std::runtime_error on a digest mismatch.
         */
        std::filesystem::path adoptBlob(
            const std::string& description,
            const std::filesystem::path& source,
            const std::string& expected_sha256_hex,
            bool move_file = true )
        {
            const auto final_path = blobPath( expected_sha256_hex );

            std::error_code ignored;

            if ( std::filesystem::exists( final_path, ignored ) )
            {
                return final_path;
            }

            std::filesystem::create_directories( final_path.parent_path() );
            std::filesystem::create_directories( root_ / "tmp" );

            TransferLock lock( root_ / "tmp" / ( "sha256-" + expected_sha256_hex + ".lock" ) );

            if ( !lock.held() )
            {
                throw TransferInProgressError( description );
            }

            if ( std::filesystem::exists( final_path, ignored ) )
            {
                return final_path;
            }

            const std::string actual = sha256OfFile( source );

            if ( actual != expected_sha256_hex )
            {
                // The source is the caller's file and is left exactly as it was: unlike a
                // download, these bytes are not the store's to quarantine.
                throw std::runtime_error( std::format(
                    "ModelStore: digest mismatch for {}\n"
                    "  file            {}\n"
                    "  expected sha256 {}\n"
                    "  actual   sha256 {}",
                    description, Core::utf8FromPath( source ), expected_sha256_hex, actual ) );
            }

            if ( move_file )
            {
                std::error_code move_error;
                std::filesystem::rename( source, final_path, move_error );

                if ( !move_error )
                {
                    return final_path;
                }
            }

            const auto staging =
                root_ / "tmp" / ( "sha256-" + expected_sha256_hex + ".partial" );

            std::error_code copy_error;
            std::filesystem::copy_file( source, staging,
                std::filesystem::copy_options::overwrite_existing, copy_error );

            if ( copy_error )
            {
                throw std::runtime_error( std::format(
                    "ModelStore: cannot stage {}: {}", Core::utf8FromPath( source ), copy_error.message() ) );
            }

            std::error_code rename_error;
            std::filesystem::rename( staging, final_path, rename_error );

            if ( rename_error )
            {
                if ( !std::filesystem::exists( final_path, ignored ) )
                {
                    std::filesystem::remove( staging, ignored );

                    throw std::runtime_error( std::format(
                        "ModelStore: cannot publish blob {}: {}",
                        Core::utf8FromPath( final_path ), rename_error.message() ) );
                }

                std::filesystem::remove( staging, ignored );
            }

            if ( move_file )
            {
                std::filesystem::remove( source, ignored );
            }

            return final_path;
        }

        // -------------------------------------------------------------------
        // Installation
        // -------------------------------------------------------------------

        /**
         * @brief Install one variant of a package, and record it.
         *
         * Publishing to the local store and publishing to a hub take the same directory: what
         * differs is only where the bytes go. The record is written last, after every file has
         * verified, so a failed install leaves nothing that looks installed.
         *
         * The package is not validated first on purpose. Adoption hashes each file as it takes
         * it, so a separate validate() pass would read every byte a second time -- at 6.8 GB
         * that is not a cost worth paying for a check that already happened.
         *
         * @throws std::runtime_error if the variant does not exist, if it needs a newer Mila, if
         *         a file's digest disagrees with the manifest, or if the names do not form a
         *         coordinate.
         */
        StoredModel install( const ModelPackage& package, const InstallOptions& options = {} )
        {
            const ModelManifest& manifest = package.manifest();
            const std::string source = Core::utf8FromPath( package.directory() );

            requireCompatibleMilaVersion( manifest, source );

            ModelRecord record;
            record.name = firstNonEmpty(
                options.name, manifest.name, Core::utf8FromPath( package.directory().filename() ) );
            record.display_name = manifest.display_name;
            record.architecture = manifest.architecture;
            record.architecture_version = manifest.architecture_version;
            record.variant = manifest.variant;
            record.weight_quantization = manifest.weight_quantization;
            record.minimum_mila_version = manifest.minimum_mila_version;
            record.base_model = manifest.base_model;
            record.license = manifest.license;
            record.superseded_by = manifest.superseded_by;
            record.capabilities = manifest.capabilities;
            record.sampling = manifest.sampling;

            // hub, owner, repository and revision stay empty: nothing served this, and a record
            // naming a hub it did not come from would make a local build look published.

            const ModelFile* weights = manifest.file( kWeightsRole );

            requireUsableName( record.name );
            requireNameIsFree( record.name, record,
                weights == nullptr ? std::string{} : weights->sha256, options.replace );

            for ( const auto& file : manifest.files )
            {
                adoptBlob(
                    std::format( "{} ({})", file.path, record.name ),
                    package.pathOf( file ),
                    file.sha256,
                    options.move_files );

                record.files.push_back( file );
            }

            return describe( writeRecord( std::move( record ) ) );
        }

        // -------------------------------------------------------------------
        // Records
        // -------------------------------------------------------------------

        /**
         * @brief Persist a record, stamping the install time, and hand back what was written.
         *
         * Written to tmp/ and renamed, because a peer process may be listing the store while this
         * one installs, and a half-written record must never be readable. Returns the record
         * rather than void because the install time is stamped here: a caller that kept its own
         * copy would hold one that disagrees with the store.
         *
         * A record written over another -- a refresh, or an install with replace -- deletes the
         * blobs the replaced record named that neither the new record nor any other names.
         */
        ModelRecord writeRecord( ModelRecord record )
        {
            requireUsableName( record.name );

            if ( record.installed_at.empty() )
            {
                record.installed_at = utcTimestamp();
            }

            const auto destination = recordPath( record.name );
            const std::optional<ModelRecord> replaced = readRecordFile( destination );

            std::filesystem::create_directories( destination.parent_path() );
            std::filesystem::create_directories( root_ / "tmp" );

            const std::string text = toJson( record ).dump( 2 );

            // Folded like the destination, so two casings of one name contend for the same
            // staging file rather than both appearing to succeed into the same record.
            const auto staging =
                root_ / "tmp" / std::format( "record-{}.json", foldName( record.name ) );

            {
                std::ofstream output( staging, std::ios::binary | std::ios::trunc );

                if ( !output.is_open() )
                {
                    throw std::runtime_error(
                        "ModelStore: cannot open " + Core::utf8FromPath( staging ) + " for writing" );
                }

                output.write( text.data(), static_cast<std::streamsize>( text.size() ) );
                output.close();

                if ( !output )
                {
                    throw std::runtime_error(
                        "ModelStore: short write for " + Core::utf8FromPath( staging ) );
                }
            }

            std::error_code rename_error;
            std::filesystem::remove( destination, rename_error );
            std::filesystem::rename( staging, destination, rename_error );

            if ( rename_error )
            {
                std::error_code ignored;
                std::filesystem::remove( staging, ignored );

                throw std::runtime_error( std::format(
                    "ModelStore: cannot publish record {}: {}",
                    Core::utf8FromPath( destination ), rename_error.message() ) );
            }

            if ( replaced.has_value() )
            {
                // The new record sits at the path the walk excludes, so its blobs are taken out of the
                // replaced set here. A blob left behind only costs disk; the record is already in place.
                ModelRecord retired = *replaced;

                std::erase_if( retired.files, [&record]( const ModelFile& file )
                {
                    return std::any_of( record.files.begin(), record.files.end(),
                        [&file]( const ModelFile& kept ) { return kept.sha256 == file.sha256; } );
                } );

                RemovalReport discarded;
                reclaimBlobsOnlyNamedBy( retired, destination, discarded );
            }

            return record;
        }

        std::optional<ModelRecord> readRecord( const std::string& name ) const
        {
            return readRecordFile( recordPath( name ) );
        }

        /**
         * @brief Every installed model, in directory order.
         *
         * A record whose blobs have gone missing is reported with `complete` false rather than
         * omitted: a store that silently hides a broken entry cannot be repaired by its owner.
         */
        std::vector<StoredModel> list() const
        {
            std::vector<StoredModel> models;

            const auto models_root = root_ / "models";

            std::error_code ignored;

            if ( !std::filesystem::exists( models_root, ignored ) )
            {
                return models;
            }

            // One level: the name is the key, so the record tree is flat and a walk is a single
            // directory read.
            for ( const auto& entry :
                std::filesystem::directory_iterator( models_root, ignored ) )
            {
                if ( !entry.is_regular_file() || entry.path().extension() != ".json" )
                {
                    continue;
                }

                if ( auto record = readRecordFile( entry.path() ) )
                {
                    models.push_back( describe( *record ) );
                }
            }

            return models;
        }

        /**
         * @brief Where an installed model's files are, or nothing.
         *
         * Never consults a hub and never accepts a path: the store is the only thing a load reads
         * from. A record whose blobs are incomplete resolves to nothing, because a caller that
         * receives a path expects bytes behind it.
         */
        std::optional<StoredModel> locate( const std::string& name ) const
        {
            auto record = readRecord( name );

            if ( !record.has_value() )
            {
                return std::nullopt;
            }

            StoredModel model = describe( *record );

            if ( !model.complete )
            {
                return std::nullopt;
            }

            return model;
        }

        /**
         * @brief Resolve a record against the blob store without requiring it to be complete.
         */
        StoredModel describe( const ModelRecord& record ) const
        {
            StoredModel model;
            model.record = record;
            model.complete = !record.files.empty();

            std::error_code ignored;

            for ( const auto& file : record.files )
            {
                const auto path = blobPath( file.sha256 );

                if ( std::filesystem::exists( path, ignored ) )
                {
                    model.bytes_on_disk += std::filesystem::file_size( path, ignored );
                }
                else
                {
                    model.complete = false;

                    continue;
                }

                model.file_paths[ file.path ] = path;

                if ( file.role == kWeightsRole )
                {
                    model.weights_path = path;
                }
                else if ( file.role == kTokenizerRole )
                {
                    model.tokenizer_path = path;
                }
                else if ( file.role == kDrafterRole )
                {
                    model.drafter_path = path;
                }
            }

            if ( model.weights_path.empty() )
            {
                model.complete = false;
            }

            return model;
        }

        /**
         * @brief Rename an installed model.
         *
         * One record is rewritten and nothing else moves. The blobs are content-addressed, so
         * what a model is called here has no bearing on where its bytes live; and origin is a
         * field rather than a path segment, so a renamed model still says where it came from.
         *
         * The install time is carried over: renaming is not reinstalling.
         *
         * @return False when no model of that name is installed.
         * @throws std::runtime_error if the new name is unusable or already taken.
         */
        bool rename( const std::string& from, const std::string& to )
        {
            requireUsableName( to );

            auto record = readRecord( from );

            if ( !record.has_value() )
            {
                return false;
            }

            if ( from == to )
            {
                return true;
            }

            // A change of case alone is the same record under a new label: it keys to the same
            // file, so it is neither a collision with itself nor something to delete afterwards.
            // Without this the write below would land on recordPath( from ) and the removal
            // would then take the model with it.
            const bool relabel_in_place = ( foldName( from ) == foldName( to ) );

            if ( !relabel_in_place && readRecord( to ).has_value() )
            {
                throw std::runtime_error( std::format(
                    "ModelStore: a model named '{}' is already installed. One name is one model.",
                    to ) );
            }

            record->name = to;

            writeRecord( *record );

            if ( !relabel_in_place )
            {
                std::error_code ignored;
                std::filesystem::remove( recordPath( from ), ignored );
            }

            return true;
        }

        // -------------------------------------------------------------------
        // Removal
        // -------------------------------------------------------------------

        /**
         * @brief Remove one installed model and the blobs only it named.
         *
         * Touches nothing the model did not name. Deduplication means a tokenizer blob may back
         * several models, so a blob another record names stays. The blobs go before the record: an
         * interrupted removal leaves a record listed as incomplete, which removing again finishes,
         * rather than blobs nothing names.
         *
         * A record that cannot be read is unlinked and its blobs stay, because nothing says which
         * they are. A blob that cannot be deleted keeps the record, so the removal can be retried.
         */
        RemovalReport remove( const std::string& name )
        {
            RemovalReport report;

            const auto record_path = recordPath( name );

            std::error_code ignored;

            if ( !std::filesystem::exists( record_path, ignored ) )
            {
                return report;
            }

            if ( const std::optional<ModelRecord> record = readRecordFile( record_path ) )
            {
                reclaimBlobsOnlyNamedBy( *record, record_path, report );

                if ( !report.retained.empty() )
                {
                    return report;
                }
            } else {
                report.unreadable_records.push_back( Core::utf8FromPath( record_path ) );
            }

            std::error_code remove_error;
            std::filesystem::remove( record_path, remove_error );

            if ( remove_error )
            {
                report.retained.push_back( Core::utf8FromPath( record_path ) );

                return report;
            }

            report.records_removed = 1;

            return report;
        }

        /**
         * @brief Reclaim rejected transfers and locks no process holds, and on request partials.
         *
         * Never touches `blobs/`: a blob is deleted only with the record that named it (see
         * remove and writeRecord).
         */
        RemovalReport clean( const CleanOptions& options = {} )
        {
            RemovalReport report;

            std::error_code ignored;

            const auto tmp_root = root_ / "tmp";

            if ( std::filesystem::exists( tmp_root, ignored ) )
            {
                for ( const auto& entry :
                    std::filesystem::directory_iterator( tmp_root, ignored ) )
                {
                    if ( !entry.is_regular_file() )
                    {
                        continue;
                    }

                    const std::string name = Core::utf8FromPath( entry.path().filename() );

                    if ( name.ends_with( ".rejected" ) )
                    {
                        reclaim( entry.path(), report, report.files_removed );
                    }
                    else if ( name.ends_with( ".lock" ) )
                    {
                        // A lock file no live process holds is taken, which removes it as it is released; one a
                        // transfer holds is refused and left.
                        const std::filesystem::path path = entry.path();
                        bool released = false;

                        {
                            TransferLock abandoned( path );
                            released = abandoned.held();
                        }

                        if ( released && !std::filesystem::exists( path, ignored ) )
                        {
                            report.files_removed += 1;
                        }
                    }
                    else if ( name.ends_with( ".partial" ) && options.discard_partials )
                    {
                        reclaim( entry.path(), report, report.files_removed );
                    }
                }
            }

            return report;
        }

        /**
         * @brief Delete what an install that was given up left of these files: each one's partial,
         *        and each one's blob that no record names.
         *
         * For an install the person cancelled, whose files are therefore unwanted. A blob another
         * installed model names stays, and so does a file some other process is still writing.
         * As with remove, no blob is deleted while a record cannot be read, since it may name it.
         * A blob that another install still under way has finished, and has not yet recorded, is
         * deleted too: that model then lists as incomplete, and installing it again fetches it.
         */
        RemovalReport discardTransfers( const std::vector<ModelFile>& files )
        {
            RemovalReport report;

            std::error_code ignored;

            for ( const auto& file : files )
            {
                const auto tmp_root = root_ / "tmp";
                const auto partial_path = tmp_root / ( "sha256-" + file.sha256 + ".partial" );

                if ( !std::filesystem::exists( partial_path, ignored ) )
                {
                    continue;
                }

                TransferLock lock( tmp_root / ( "sha256-" + file.sha256 + ".lock" ) );

                if ( lock.held() )
                {
                    reclaim( partial_path, report, report.files_removed );
                }
            }

            ModelRecord abandoned;
            abandoned.files = files;
            reclaimBlobsOnlyNamedBy( abandoned, {}, report );

            return report;
        }

        /**
         * @brief What the store holds and what could be reclaimed.
         */
        StoreUsage usage() const
        {
            StoreUsage totals;

            totals.model_count = static_cast<int>( list().size() );

            std::error_code ignored;

            const auto blobs_root = root_ / "blobs";

            if ( std::filesystem::exists( blobs_root, ignored ) )
            {
                for ( const auto& entry :
                    std::filesystem::directory_iterator( blobs_root, ignored ) )
                {
                    if ( !entry.is_regular_file() )
                    {
                        continue;
                    }

                    const std::string name = Core::utf8FromPath( entry.path().filename() );

                    if ( !name.starts_with( "sha256-" ) )
                    {
                        continue;
                    }

                    const std::uint64_t bytes = std::filesystem::file_size( entry.path(), ignored );

                    ++totals.blob_count;
                    totals.blob_bytes += bytes;
                }
            }

            const auto tmp_root = root_ / "tmp";

            if ( std::filesystem::exists( tmp_root, ignored ) )
            {
                for ( const auto& entry :
                    std::filesystem::directory_iterator( tmp_root, ignored ) )
                {
                    if ( !entry.is_regular_file() )
                    {
                        continue;
                    }

                    const std::string name = Core::utf8FromPath( entry.path().filename() );
                    const std::uint64_t bytes = std::filesystem::file_size( entry.path(), ignored );

                    if ( name.ends_with( ".partial" ) )
                    {
                        totals.partial_bytes += bytes;
                    }
                    else if ( name.ends_with( ".rejected" ) )
                    {
                        totals.reclaimable_bytes += bytes;
                    }
                }
            }

            return totals;
        }

    private:

        static std::string utcTimestamp()
        {
            const auto now = std::chrono::time_point_cast<std::chrono::seconds>(
                std::chrono::system_clock::now() );

            return std::format( "{:%Y-%m-%dT%H:%M:%SZ}", now );
        }

        /**
         * @brief Delete the blobs a retired record named that no other record names.
         *
         * `retired_path` is excluded from the walk, so the record being removed or replaced does
         * not protect its own blobs. When any other record cannot be read, nothing is deleted: it
         * may name any of these blobs.
         */
        void reclaimBlobsOnlyNamedBy(
            const ModelRecord& retired, const std::filesystem::path& retired_path, RemovalReport& report ) const
        {
            std::set<std::string> referenced;

            const auto models_root = root_ / "models";

            std::error_code ignored;

            if ( std::filesystem::exists( models_root, ignored ) )
            {
                for ( const auto& entry :
                    std::filesystem::recursive_directory_iterator( models_root, ignored ) )
                {
                    if ( !entry.is_regular_file() || entry.path().extension() != ".json" )
                    {
                        continue;
                    }

                    if ( std::filesystem::equivalent( entry.path(), retired_path, ignored ) )
                    {
                        continue;
                    }

                    // A record below the top level is from a layout this store does not read, so it
                    // counts as unreadable rather than as absent.
                    const std::optional<ModelRecord> other = entry.path().parent_path() == models_root
                        ? readRecordFile( entry.path() )
                        : std::optional<ModelRecord>{};

                    if ( !other.has_value() )
                    {
                        report.unreadable_records.push_back( Core::utf8FromPath( entry.path() ) );

                        continue;
                    }

                    for ( const auto& file : other->files )
                    {
                        referenced.insert( file.sha256 );
                    }
                }
            }

            if ( !report.unreadable_records.empty() )
            {
                return;
            }

            std::set<std::string> reclaimed;

            for ( const auto& file : retired.files )
            {
                if ( referenced.contains( file.sha256 ) || !reclaimed.insert( file.sha256 ).second )
                {
                    continue;
                }

                const auto path = blobPath( file.sha256 );

                if ( std::filesystem::exists( path, ignored ) )
                {
                    reclaim( path, report, report.blobs_removed );
                }
            }
        }

        static void reclaim(
            const std::filesystem::path& path, RemovalReport& report, int& counter )
        {
            std::error_code size_error;
            const std::uint64_t bytes = std::filesystem::file_size( path, size_error );

            std::error_code remove_error;
            std::filesystem::remove( path, remove_error );

            if ( remove_error )
            {
                // Windows refuses to delete a mapped file and POSIX does not; reporting the
                // platform's answer beats pretending both behave the same.
                report.retained.push_back( Core::utf8FromPath( path ) );

                return;
            }

            ++counter;

            if ( !size_error )
            {
                report.bytes_reclaimed += bytes;
            }
        }

        static const std::string& firstNonEmpty(
            const std::string& first, const std::string& second, const std::string& third )
        {
            if ( !first.empty() )
            {
                return first;
            }

            return second.empty() ? third : second;
        }

        /**
         * @brief Refuse a name that cannot be a filename or cannot be typed back.
         *
         * The name is the record's filename, so anything path-shaped would escape the store, and
         * a name a user cannot retype is not a name. The permitted set matches what a hub allows
         * in a repository, which is what these names come from.
         */
        static void requireUsableName( const std::string& name )
        {
            const bool usable = !name.empty() && std::all_of( name.begin(), name.end(),
                []( char character )
                {
                    return ( character >= 'A' && character <= 'Z' )
                        || ( character >= 'a' && character <= 'z' )
                        || ( character >= '0' && character <= '9' )
                        || character == '.' || character == '_' || character == '-';
                } );

            if ( !usable )
            {
                throw std::runtime_error( std::format(
                    "ModelStore: '{}' is not a usable model name. Letters, digits, '.', '_' and "
                    "'-' only.", name ) );
            }
        }

        /**
         * @brief Enforce that one name means one model.
         *
         * A collision is refused rather than namespaced, because a store where one name means
         * two things is the state this layout exists to make impossible. Silently replacing
         * would be worse than refusing: writing the new record deletes the displaced model's
         * blobs.
         *
         * Two cases are not collisions. A hub model reinstalled from the same repository is a
         * refresh, possibly at a newer revision. And identical content under the same name is
         * the same model, which is what keeps a local re-install idempotent -- a locally
         * published model has no origin to compare, so content is the only evidence there is.
         */
        void requireNameIsFree(
            const std::string& name,
            const ModelRecord& incoming,
            const std::string& incoming_weights_digest,
            bool replace ) const
        {
            auto existing = readRecord( name );

            if ( !existing.has_value() || replace )
            {
                return;
            }

            if ( !incoming.hub.empty() && existing->hub == incoming.hub
                && existing->owner == incoming.owner
                && existing->repository == incoming.repository )
            {
                return;
            }

            const ModelFile* existing_weights = existing->file( kWeightsRole );

            if ( existing_weights != nullptr
                && existing_weights->sha256 == incoming_weights_digest )
            {
                return;
            }

            throw std::runtime_error( std::format(
                "ModelStore: a model named '{}' is already installed, from {}. One name is one "
                "model: install this under a different name, remove that one first, or pass "
                "replace to overwrite it.",
                name, existing->origin() ) );
        }

        static std::optional<ModelRecord> readRecordFile( const std::filesystem::path& path )
        {
            std::ifstream input( path, std::ios::binary );

            if ( !input.is_open() )
            {
                return std::nullopt;
            }

            std::string text;
            char buffer[ 4096 ];

            for ( ;; )
            {
                input.read( buffer, sizeof( buffer ) );

                const auto read = static_cast<std::size_t>( input.gcount() );

                if ( read == 0 )
                {
                    break;
                }

                text.append( buffer, read );
            }

            nlohmann::json json = nlohmann::json::parse( text, nullptr, false );

            if ( json.is_discarded() || !json.is_object() )
            {
                return std::nullopt;
            }

            return fromJson( json );
        }

        static nlohmann::json toJson( const ModelRecord& record )
        {
            nlohmann::json files = nlohmann::json::object();

            for ( const auto& file : record.files )
            {
                files[ file.role ] = {
                    { "path", file.path },
                    { "sha256", file.sha256 },
                    { "bytes", file.bytes } };
            }

            // The published half of the record is the manifest verbatim; `installed` is the half
            // the store writes and never publishes.
            nlohmann::json document = {
                { "manifest_version", 1 },
                { "name", record.name },
                { "architecture", record.architecture },
                { "variant", record.variant },
                { "weight_quantization", record.weight_quantization },
                { "minimum_mila_version", record.minimum_mila_version },
                { "base_model", record.base_model },
                { "license", record.license } };

            if ( !record.display_name.empty() )
            {
                document[ "display_name" ] = record.display_name;
            }

            if ( !record.architecture_version.empty() )
            {
                document[ "architecture_version" ] = record.architecture_version;
            }

            if ( !record.superseded_by.empty() )
            {
                document[ "superseded_by" ] = record.superseded_by;
            }

            writeCapabilities( document, record.capabilities );
            writeSampling( document, std::span<const SamplingRecommendation>( record.sampling ) );

            document[ "files" ] = files;
            document[ "installed" ] = {
                { "hub", record.hub },
                { "owner", record.owner },
                { "repository", record.repository },
                { "revision", record.revision },
                { "installed_at", record.installed_at } };

            return document;
        }

        static std::optional<ModelRecord> fromJson( const nlohmann::json& json )
        {
            ModelRecord record;

            record.name = json.value( "name", std::string{} );
            record.display_name = json.value( "display_name", std::string{} );
            record.architecture = json.value( "architecture", std::string{} );
            record.architecture_version = json.value( "architecture_version", std::string{} );
            record.variant = json.value( "variant", std::string{} );
            record.weight_quantization = json.value( "weight_quantization", std::string{} );
            record.minimum_mila_version = json.value( "minimum_mila_version", std::string{} );
            record.base_model = json.value( "base_model", std::string{} );
            record.license = json.value( "license", std::string{} );
            record.superseded_by = json.value( "superseded_by", std::string{} );
            record.capabilities = readCapabilities( json );
            record.sampling = readSampling( json );

            if ( json.contains( "installed" ) && json[ "installed" ].is_object() )
            {
                const nlohmann::json& installed = json[ "installed" ];

                record.hub = installed.value( "hub", std::string{} );
                record.owner = installed.value( "owner", std::string{} );
                record.repository = installed.value( "repository", std::string{} );
                record.revision = installed.value( "revision", std::string{} );
                record.installed_at = installed.value( "installed_at", std::string{} );
            }

            if ( json.contains( "files" ) && json[ "files" ].is_object() )
            {
                for ( const auto& entry : json[ "files" ].items() )
                {
                    const nlohmann::json& value = entry.value();

                    if ( !value.is_object() || !value.contains( "sha256" ) )
                    {
                        continue;
                    }

                    ModelFile file;
                    file.role = entry.key();
                    file.path = value.value( "path", std::string{} );
                    file.sha256 = value.value( "sha256", std::string{} );
                    file.bytes = value.value( "bytes", std::uint64_t{ 0 } );

                    record.files.push_back( std::move( file ) );
                }
            }

            if ( record.name.empty() )
            {
                return std::nullopt;
            }

            return record;
        }

        /**
         * @brief Feed an existing partial through the hash and return its length, or nothing when
         *        `checking` asked to stop.
         *
         * SHA-256 is sequential, so resuming a transfer means re-reading the prefix. That is
         * disk-local and far cheaper than re-downloading it.
         */
        static std::optional<std::uint64_t> replayPartialIntoHash(
            const std::filesystem::path& partial_path, Sha256& hash,
            const std::function<bool( std::uint64_t checked )>& checking )
        {
            std::ifstream input( partial_path, std::ios::binary );

            if ( !input.is_open() )
            {
                return 0;
            }

            std::string buffer( 1u << 20, '\0' );
            std::uint64_t total = 0;

            for ( ;; )
            {
                input.read( buffer.data(), static_cast<std::streamsize>( buffer.size() ) );

                const auto read = static_cast<std::size_t>( input.gcount() );

                if ( read == 0 )
                {
                    break;
                }

                hash.update( buffer.data(), read );
                total += read;

                if ( checking && !checking( total ) )
                {
                    return std::nullopt;
                }
            }

            return total;
        }

        std::filesystem::path root_;
    };
}
