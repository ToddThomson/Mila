/**
 * @file ExportArtifact.ixx
 * @brief Load a Mila model at a chosen quantization and write it back as safetensors.
 *
 * Quantization is a load-time policy, so quantized weights exist nowhere until a model has
 * been built with one. Producing a pre-quantized artifact therefore means loading the BF16
 * source and writing out what ended up on the device.
 */

export module Tools.ExportArtifact;

import std;
export import Tools.ExportArtifact.ExportOptions;
export import Tools.ExportArtifact.InstallRequest;
export import Tools.ExportArtifact.PackageArtifactRequest;

import Mila;
import nlohmann.json;

namespace Mila::Tools
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;

    /**
     * @brief The variant tag a plan's artifact carries, in a coordinate and in a manifest.
     *
     * A plan is per-role, so no single format names it and the tag has to name the
     * allocation instead: Qwen 3.8 spends 2 and 3 bits across its codebook roles, which is
     * what "cb2-3" says. Stated here for the reason `weightQuantizationName` states the
     * scheme here -- one family has a plan today, and a second one is what forces both
     * behind a family accessor.
     */
    inline constexpr const char* kPlanVariantName = "cb2-3";

    /// The tag of the second designed allocation: FP4 with three-bit codebook roles (Qwen3.8.md section 5).
    inline constexpr const char* kFp4Codebook3VariantName = "fp4-cb3";

    /**
     * @brief Bytes as gibibytes -- the unit every size this tool prints is divided by.
     *
     * The divisor was written out at six call sites and the result labelled GB, so every
     * figure read 7% low against the same file measured in GB. One helper, and the label
     * beside it says GiB.
     */
    inline double gibibytes( std::uint64_t bytes )
    {
        return static_cast<double>( bytes ) / ( 1024.0 * 1024.0 * 1024.0 );
    }

    /**
     * @brief Short variant key used in a coordinate and as the manifest variant name.
     */
    std::string weightQuantizationVariantName( WeightQuantization quantization )
    {
        switch ( quantization )
        {
            case WeightQuantization::FP4:  return "fp4";
            case WeightQuantization::FP8:  return "fp8";
            case WeightQuantization::Q4_0: return "q4_0";
            case WeightQuantization::Q4_0Q8_0: return "q4_0-q8_0";
            case WeightQuantization::Plan: return kPlanVariantName;
            case WeightQuantization::Fp4Codebook3: return kFp4Codebook3VariantName;
            default:                       return "bf16";
        }
    }

    /**
     * @brief Parse a quantization name, or report the accepted set.
     *
     * The plan is spellable two ways on purpose. "plan" is what the enumerator means -- the
     * family's own per-role allocation, whichever family is being exported -- and "cb2-3" is
     * what the resulting artifact is called, so a command line reads back as the thing it
     * produced. Both resolve to the same load.
     */
    export bool parseQuantization( std::string_view text, WeightQuantization& out )
    {
        if ( text == "plan" || text == kPlanVariantName )
        {
            out = WeightQuantization::Plan;

            return true;
        }

        if ( text == kFp4Codebook3VariantName )
        {
            out = WeightQuantization::Fp4Codebook3;

            return true;
        }

        if ( text == "fp4" )
        {
            out = WeightQuantization::FP4;

            return true;
        }

        if ( text == "fp8" )
        {
            out = WeightQuantization::FP8;

            return true;
        }

        if ( text == "q4_0-q8_0" )
        {
            out = WeightQuantization::Q4_0Q8_0;

            return true;
        }

        if ( text == "q4_0" )
        {
            out = WeightQuantization::Q4_0;

            return true;
        }

        if ( text == "none" || text == "bf16" )
        {
            out = WeightQuantization::None;

            return true;
        }

        return false;
    }

    /**
     * @brief Replay bytes already on disk into the hash, and report how many there were.
     *
     * SHA-256 is sequential and cannot be restored from a byte offset alone, so a resumed
     * transfer has to re-read what it already holds. Mirrors ModelStore's own replay so the
     * probe exercises the real protocol rather than an approximation of it.
     */
    std::uint64_t replayIntoHash(
        const std::filesystem::path& path, Mila::Distribution::Sha256& hash )
    {
        std::unique_ptr<std::FILE, int( * )( std::FILE* )> input(
            std::fopen( path.string().c_str(), "rb" ), &std::fclose );

        if ( input == nullptr )
        {
            return 0;
        }

        std::vector<char> buffer( 1u << 20 );
        std::uint64_t total = 0;

        for ( ;; )
        {
            const std::size_t read = std::fread( buffer.data(), 1, buffer.size(), input.get() );

            if ( read == 0 )
            {
                break;
            }

            hash.update( buffer.data(), read );
            total += read;
        }

        return total;
    }

    /**
     * @brief Fetch one URL through Mila's own HTTP transport and report what arrived.
     *
     * Exists because a corrupted 6.33 GB download is an intolerable debugging loop. Pointed
     * at a small file from the same repository it reproduces the transport in seconds, and
     * reports the byte count and digest so the result can be diffed against a known-good
     * local copy.
     *
     * Works in URLs rather than coordinates deliberately: what it diagnoses is the transport,
     * below the level at which a hub knows anything. In a build with no HTTP client the
     * transport says so and this reports that, which is the honest answer.
     *
     * With resume set, the offset comes from the destination's own size rather than from an
     * argument: that is the only offset the store can ever produce, so an arbitrary one would
     * exercise a path the real code cannot reach. Truncate a verified copy and re-run to drive
     * the Range branch, and point it at a server that ignores Range to drive the other one.
     *
     * @return Process exit code.
     */
    export int runFetch(
        const std::string& url, const std::filesystem::path& destination, bool resume )
    {
        Mila::Distribution::Sha256 hash;
        std::uint64_t resume_from = 0;

        if ( resume )
        {
            resume_from = replayIntoHash( destination, hash );

            if ( resume_from == 0 )
            {
                std::cerr << std::format(
                    "Nothing to resume from: {} is missing or empty\n", destination.string() );

                return 2;
            }
        }

        // Append so a resumed transfer extends the prefix rather than truncating it.
        std::unique_ptr<std::FILE, int( * )( std::FILE* )> output(
            std::fopen( destination.string().c_str(), resume_from > 0 ? "ab" : "wb" ),
            &std::fclose );

        if ( output == nullptr )
        {
            std::cerr << "Cannot open " << destination.string() << " for writing\n";

            return 2;
        }

        std::uint64_t written = 0;

        Mila::Networking::HttpRequest request;
        request.url = url;
        request.token = Mila::Distribution::discoverHuggingFaceToken();
        request.resume_from = resume_from;

        if ( resume_from > 0 )
        {
            std::cout << std::format( "Resuming {} from byte {}\n", url, resume_from );
        }
        else
        {
            std::cout << std::format( "Fetching {}\n", url );
        }

        // A client, not a raw transport: --fetch is meant to reproduce what a real pull does,
        // which includes following the CDN redirect and dropping the token on the way.
        const Mila::Networking::HttpClient client(
            Mila::Networking::makeDefaultHttpTransport() );

        const auto result = client.fetch( request,
            [&]( const char* data, std::size_t length ) -> bool
            {
                if ( std::fwrite( data, 1, length, output.get() ) != length )
                {
                    return false;
                }

                hash.update( data, length );
                written += length;

                return true;
            } );

        output.reset();

        std::cout << std::format( "  transport      {}\n", client.transportName() );
        std::cout << std::format( "  status         {}\n", toString( result.status ) );
        std::cout << std::format( "  http code      {}\n", result.http_code );
        std::cout << std::format( "  final url      {}\n", result.final_url );
        std::cout << std::format( "  content-length {}\n", result.content_length );

        if ( resume_from > 0 )
        {
            std::cout << std::format( "  resumed from   {}\n", resume_from );
            std::cout << std::format( "  bytes appended {}\n", written );
            std::cout << std::format( "  total bytes    {}\n", resume_from + written );
        }
        else
        {
            std::cout << std::format( "  bytes written  {}\n", written );
        }

        std::cout << std::format( "  sha256         {}\n", hash.finish() );

        if ( !result.message.empty() )
        {
            std::cout << std::format( "  message        {}\n", result.message );
        }

        // The store discards the partial here, because a prefix followed by a second copy from
        // byte zero is not salvageable. The probe keeps it: inspecting the wreck is the point.
        if ( result.status == Mila::Networking::HttpStatus::RangeIgnored )
        {
            std::cout << std::format(
                "\n  The server ignored the Range header and sent the whole file, so {} now holds\n"
                "  a prefix followed by a full copy and the digest above means nothing. ModelStore\n"
                "  deletes the partial at this point and restarts; this kept it for inspection.\n",
                destination.string() );
        }

        return result.ok() ? 0 : 1;
    }

    /**
     * @brief The oldest Mila that can read what this build writes.
     *
     * Stamped into every variant it packages. It tracks the weights format, not the build, so
     * it is a constant here rather than the running version, and it moves only when this build
     * writes something an older Mila cannot read. 0.21.0: Gemma's feed-forward tensors moved under
     * `ffn`, and its tied embedding and head are six-bit codes per 32, which no 0.20 reads.
     */
    inline constexpr const char* kArtifactMinimumMilaVersion = "0.21.0";

    /**
     * @brief Assemble the package around the artifact.
     *
     * Derived, never hand-written: the digests must track the bytes, and a manifest edited by
     * hand after a re-export is a repository that fails verification on every download.
     */
    int writePackage( const ExportOptions& options, const std::string& architecture )
    {
        std::cout << std::format( "Packaging into {}\n", options.package_directory.string() );

        Mila::Distribution::PackageRequest request;
        request.directory = options.package_directory;
        request.architecture = architecture;
        request.variant = weightQuantizationVariantName( options.quantization );
        // What the artifact records rather than what was requested: an FP4 model's group is its own.
        const std::string stored_quantization =
            Serialization::WeightsReader( options.destination ).getWeightQuantization();
        request.weight_quantization = stored_quantization.empty()
            ? weightQuantizationName( WeightQuantization::None )
            : stored_quantization;
        request.minimum_mila_version = kArtifactMinimumMilaVersion;
        request.weights = options.destination;
        request.tokenizer = options.tokenizer;
        request.license = options.license;
        request.notice = options.notice;
        request.model_card = options.model_card;
        request.replace = options.replace_package;

        const auto package = Mila::Distribution::buildPackage( request );

        std::cout << std::format( "Wrote {}\n",
            ( package.directory() / Mila::Distribution::kManifestFileName ).string() );

        for ( const auto& file : package.manifest().files )
        {
            std::cout << std::format( "  {:<10} {} ({} bytes)\n",
                file.role, file.sha256, file.bytes );
        }

        // Warnings only: a package missing its license is still self-consistent, and saying so
        // at export time is what stops it reaching a hub that way.
        const auto validation = package.validate();

        for ( const auto& warning : validation.warnings )
        {
            std::cout << std::format( "  warning: {}\n", warning );
        }

        return 0;
    }

    /**
     * @brief Report whether a package agrees with its own manifest.
     *
     * @return Process exit code.
     */
    export int runValidate( const std::filesystem::path& directory )
    {
        try
        {
            const auto package = Mila::Distribution::ModelPackage::open( directory );

            std::cout << std::format(
                "Package {}\n  name         {}\n  architecture {}\n  variant      {}\n",
                package.directory().string(),
                package.manifest().name,
                package.manifest().architecture,
                package.manifest().variant );

            const auto validation = package.validate();

            for ( const auto& problem : validation.problems )
            {
                std::cerr << std::format( "  PROBLEM: {}\n", problem );
            }

            for ( const auto& warning : validation.warnings )
            {
                std::cout << std::format( "  warning: {}\n", warning );
            }

            std::cout << std::format( "  verified {} file(s), {:.2f} GiB\n",
                validation.files_verified,
                gibibytes( validation.bytes_verified ) );

            if ( !validation.ok() )
            {
                std::cerr << "Package is not self-consistent and must not be published.\n";

                return 3;
            }

            std::cout << "Package is self-consistent.\n";

            return 0;
        }
        catch ( const std::exception& error )
        {
            std::cerr << std::format( "Validation failed: {}\n", error.what() );

            return 1;
        }
    }

    /**
     * @brief Install a package into the local store.
     *
     * The move is the default because it is free on one volume and leaves one copy of a file
     * that may be several gigabytes. --keep is for the case where the same directory still has
     * to be uploaded.
     *
     * @return Process exit code.
     */
    export int runInstall( const InstallRequest& request )
    {
        try
        {
            const auto package =
                Mila::Distribution::ModelPackage::open( request.package_directory );

            Mila::Distribution::ModelStore store;

            Mila::Distribution::InstallOptions options;

            options.name = request.name;
            options.replace = request.replace;
            options.move_files = !request.keep_package;

            std::cout << std::format( "Installing {} into {}\n",
                request.package_directory.string(), store.root().string() );

            const auto installed = store.install( package, options );

            std::cout << std::format(
                "Installed {}\n  architecture  {}\n  quantization  {}\n  origin        {}\n"
                "  weights       {}\n",
                installed.record.name,
                installed.record.architecture,
                installed.record.weight_quantization,
                installed.record.origin(),
                installed.weights_path.string() );

            if ( !installed.tokenizer_path.empty() )
            {
                std::cout << std::format( "  tokenizer     {}\n",
                    installed.tokenizer_path.string() );
            }

            std::cout << std::format( "  on disk       {:.2f} GiB\n",
                gibibytes( installed.bytes_on_disk ) );

            return installed.complete ? 0 : 3;
        }
        catch ( const std::exception& error )
        {
            std::cerr << std::format( "Install failed: {}\n", error.what() );

            return 1;
        }
    }

    /**
     * @brief Require the artifact to carry every tensor the source carried, and no strays.
     *
     * The structural checks a reopen performs -- header parses, spans tile the data region,
     * every offset in range -- all passed on an export that had silently dropped 48 tensors
     * and duplicated a 0.94 GB table. None of them compare the artifact against what it was
     * made from, which is the only question that catches an omission.
     *
     * Two directions, both fatal:
     *   missing  a source tensor absent from the artifact -- a component that owns parameters
     *            and does not emit them, which loads as an initialized-but-untrained weight
     *   extra    anything beyond the scale companions quantization legitimately adds, e.g. a
     *            tied head written as its own copy instead of borrowing the donor's
     *
     * @return 0 when the sets reconcile, 3 otherwise.
     */
    int compareAgainstSource(
        const std::filesystem::path& source_path,
        Serialization::WeightsReader& artifact )
    {
        Serialization::WeightsReader source( source_path );

        const auto source_names = source.getTensorNames();
        const auto artifact_names = artifact.getTensorNames();

        std::set<std::string> in_artifact( artifact_names.begin(), artifact_names.end() );
        std::set<std::string> in_source( source_names.begin(), source_names.end() );

        std::vector<std::string> missing;

        for ( const auto& name : in_source )
        {
            if ( !in_artifact.contains( name ) )
            {
                missing.push_back( name );
            }
        }

        std::vector<std::string> extra;

        for ( const auto& name : in_artifact )
        {
            if ( in_source.contains( name ) || name.ends_with( "_scale" ) )
            {
                continue;
            }

            extra.push_back( name );
        }

        if ( missing.empty() && extra.empty() )
        {
            std::cout << std::format(
                "Reconciled against source: {} source tensors, {} artifact tensors "
                "({} scale companions added)\n",
                in_source.size(), in_artifact.size(),
                in_artifact.size() - in_source.size() );

            return 0;
        }

        std::cerr << std::format( "Artifact does not reconcile with {}\n", source_path.string() );

        if ( !missing.empty() )
        {
            std::cerr << std::format( "  {} tensor(s) MISSING from the artifact:\n", missing.size() );

            for ( std::size_t index = 0; index < missing.size() && index < 8; ++index )
            {
                std::cerr << std::format( "    {}\n", missing[ index ] );
            }

            if ( missing.size() > 8 )
            {
                std::cerr << std::format( "    ... and {} more\n", missing.size() - 8 );
            }
        }

        if ( !extra.empty() )
        {
            std::cerr << std::format(
                "  {} unexpected tensor(s) in the artifact:\n", extra.size() );

            for ( std::size_t index = 0; index < extra.size() && index < 8; ++index )
            {
                std::cerr << std::format( "    {}\n", extra[ index ] );
            }
        }

        return 3;
    }

    /**
     * @brief Report what the artifact spends its bytes on, by storage type.
     *
     * The reconciliation above compares tensor NAMES, so an artifact carrying every tensor it
     * owes while holding half of them at BF16 passes it -- which is the exact defect a plan
     * export exists to remove. One line per storage type answers it: a finished artifact
     * spends its bulk on packed codes, and the BF16 that remains should be only the tensors
     * no policy quantizes.
     */
    void reportStorageCensus( Serialization::WeightsReader& reader )
    {
        std::map<std::string, std::pair<std::uint64_t, std::uint64_t>> by_storage_type;

        reader.streamTensorBlobs(
            [&by_storage_type]( const std::string&, const Serialization::ITensorBlob& blob )
            {
                auto& entry = by_storage_type[
                    tensorDataTypeToString( blob.getMetadata().dtype ) ];

                entry.first += 1;
                entry.second += blob.sizeBytes();
            } );

        std::cout << "Storage census\n";

        for ( const auto& [ storage_type, entry ] : by_storage_type )
        {
            std::cout << std::format( "  {:<6} {:>5} tensors  {:>7.2f} GiB\n",
                storage_type, entry.first, gibibytes( entry.second ) );
        }
    }

    /**
     * @brief Rewrite a model file as a safetensors artifact, tensor for tensor.
     *
     * Family-agnostic on purpose, and the reason it can be: an unquantized export changes the
     * container, never the numbers. Nothing here builds a model, so no GPU is involved, no
     * architecture is named, and every family the reader can open transcodes the same way --
     * where runExport must name a chassis per architecture and so covers only the three it
     * lists.
     *
     * Two passes because safetensors records byte ranges in its header: everything is declared,
     * the header is emitted, then bodies stream in declaration order. Both passes walk the
     * reader's offset-ordered index, so the orders agree by construction. The first touches
     * only each blob's metadata and never dereferences the mapped bytes, so it costs no I/O.
     *
     * @return Process exit code.
     */
    export int runTranscode(
        const std::filesystem::path& source, const std::filesystem::path& destination )
    {
        if ( !std::filesystem::exists( source ) )
        {
            std::cerr << std::format( "Source not found: {}\n", source.string() );

            return 2;
        }

        try
        {
            std::cout << std::format( "Reading {}\n", source.string() );

            Serialization::WeightsReader reader( source );

            const auto& metadata = reader.getWeightsMetadata();

            std::cout << std::format( "  architecture {}\n  tensors      {}\n",
                metadata.architecture, reader.getTensorNames().size() );

            Serialization::SafeTensorsWriter writer( destination );

            writer.setMetadata(
                Serialization::kMilaConfigMetadataKey,
                Serialization::toMetadataJSON( metadata ) );

            // Carried verbatim rather than assumed absent: a .bin reports empty, but a
            // safetensors source may already be pre-quantized, and re-containering it must
            // not silently drop the policy that says how to read its bytes.
            if ( !reader.getWeightQuantization().empty() )
            {
                writer.setMetadata(
                    Serialization::kMilaQuantizationMetadataKey, reader.getWeightQuantization() );
            }

            reader.streamTensorBlobs(
                [&writer]( const std::string& name, const Serialization::ITensorBlob& blob )
                {
                    const auto& tensor = blob.getMetadata();

                    writer.declareTensor( name, tensor.dtype, tensor.shape );
                } );

            writer.beginData();

            std::uint64_t written = 0;

            reader.streamTensorBlobs(
                [&writer, &written]( const std::string& name, const Serialization::ITensorBlob& blob )
                {
                    writer.writeTensorData( name, blob.data(), blob.sizeBytes() );

                    written += blob.sizeBytes();
                } );

            writer.close();

            std::cout << std::format( "Wrote {} ({:.2f} GiB)\n",
                destination.string(), gibibytes( written ) );

            // Reopening is the only check that the header agrees with the data region, and the
            // reconciliation is what catches a tensor quietly dropped or duplicated.
            Serialization::WeightsReader verify( destination );

            return compareAgainstSource( source, verify );
        }
        catch ( const std::exception& error )
        {
            std::cerr << std::format( "Transcode failed: {}\n", error.what() );

            return 1;
        }
    }

    /**
     * @brief Rename an installed model.
     *
     * @return Process exit code.
     */
    export int runRename( const std::string& from, const std::string& to )
    {
        try
        {
            Mila::Distribution::ModelStore store;

            if ( !store.rename( from, to ) )
            {
                std::cerr << std::format( "No model named '{}' is installed.\n", from );

                return 3;
            }

            std::cout << std::format( "Renamed {} -> {}\n", from, to );

            return 0;
        }
        catch ( const std::exception& error )
        {
            std::cerr << std::format( "Rename failed: {}\n", error.what() );

            return 1;
        }
    }

    /**
     * @brief Compare two model files tensor by tensor, bytes included.
     *
     * `compareAgainstSource` reconciles tensor *names*, which is what catches a dropped or
     * duplicated tensor. It says nothing about the contents, so "the transcode changes the
     * container, never the numbers" was until now an argument rather than a measurement. This
     * is the measurement.
     *
     * Streams both files in offset order and holds one tensor from each at a time, so it costs
     * two sequential reads and no more memory than the largest tensor.
     *
     * @return Process exit code.
     */
    export int runCompare(
        const std::filesystem::path& left_path, const std::filesystem::path& right_path )
    {
        try
        {
            Serialization::WeightsReader left( left_path );
            Serialization::WeightsReader right( right_path );

            const auto left_names = left.getTensorNames();

            std::cout << std::format( "Comparing {} tensors\n  {}\n  {}\n",
                left_names.size(), left_path.string(), right_path.string() );

            int mismatched = 0;
            int compared = 0;
            std::uint64_t bytes = 0;

            for ( const auto& name : left_names )
            {
                if ( !right.hasTensor( name ) )
                {
                    std::cerr << std::format( "  MISSING  {}\n", name );
                    ++mismatched;

                    continue;
                }

                const auto left_blob = left.readTensorBlob( name );
                const auto right_blob = right.readTensorBlob( name );

                const auto& left_meta = left_blob.getMetadata();
                const auto& right_meta = right_blob.getMetadata();

                if ( left_meta.dtype != right_meta.dtype
                    || left_meta.shape != right_meta.shape
                    || left_blob.sizeBytes() != right_blob.sizeBytes() )
                {
                    std::cerr << std::format( "  SHAPE    {} ({} vs {} bytes)\n",
                        name, left_blob.sizeBytes(), right_blob.sizeBytes() );
                    ++mismatched;

                    continue;
                }

                if ( std::memcmp( left_blob.data(), right_blob.data(),
                    left_blob.sizeBytes() ) != 0 )
                {
                    std::cerr << std::format( "  BYTES    {}\n", name );
                    ++mismatched;

                    continue;
                }

                ++compared;
                bytes += left_blob.sizeBytes();
            }

            std::cout << std::format( "  {} identical, {} mismatched, {:.2f} GiB compared\n",
                compared, mismatched, gibibytes( bytes ) );

            if ( mismatched > 0 )
            {
                return 3;
            }

            std::cout << "Every tensor is byte-identical.\n";

            return 0;
        }
        catch ( const std::exception& error )
        {
            std::cerr << std::format( "Compare failed: {}\n", error.what() );

            return 1;
        }
    }

    /**
     * @brief The variant an artifact is, according to the artifact.
     *
     * A pre-quantized file names its policy in metadata, which is decisive. An unquantized one
     * does not, so the variant is its weight dtype -- taken from the largest tensor, because
     * that is the token embedding in every family here and it is unambiguously a weight, where
     * the first tensor in file order is whatever the converter happened to write first.
     *
     * The schemes are compared through weightQuantizationName rather than spelled out, so the
     * scheme a model writes and the scheme this reads back are one string. A codebook artifact
     * spelled here by hand is how it came to derive as "bf16": its largest tensor is the
     * unquantized embedding table, and a scheme this does not recognize falls through to it.
     */
    std::string deriveVariantName( Serialization::WeightsReader& reader )
    {
        const std::string& quantization = reader.getWeightQuantization();

        for ( const auto candidate : { WeightQuantization::FP4, WeightQuantization::FP8,
            WeightQuantization::Q4_0, WeightQuantization::Q4_0Q8_0, WeightQuantization::Plan, WeightQuantization::Fp4Codebook3 } )
        {
            // FP4 is one variant at either group a family builds it at.
            for ( const int fp4_group_size : { 128, 64 } )
            {
                if ( quantization == weightQuantizationName( candidate, fp4_group_size ) )
                {
                    return weightQuantizationVariantName( candidate );
                }
            }
        }

        TensorDataType widest{ TensorDataType::FP32 };
        std::size_t widest_bytes = 0;

        reader.streamTensorBlobs(
            [&widest, &widest_bytes]( const std::string&, const Serialization::ITensorBlob& blob )
            {
                if ( blob.sizeBytes() > widest_bytes )
                {
                    widest_bytes = blob.sizeBytes();
                    widest = blob.getMetadata().dtype;
                }
            } );

        std::string name = tensorDataTypeToString( widest );

        for ( char& character : name )
        {
            character = static_cast<char>( std::tolower( static_cast<unsigned char>( character ) ) );
        }

        return name;
    }

    /**
     * @brief The publisher's sampling settings, as a model card's sampling.json transcribes them.
     *
     * `{ "source": "<where the numbers were read>", "settings": [ <the manifest's sampling entries> ] }`. Strict
     * where the manifest reader is lenient: this is the one writer, so a key it does not know or a value out of
     * range is a mistake in the transcription, refused by name rather than dropped from the package.
     *
     * @throws std::runtime_error naming the file and what is wrong with it.
     */
    std::vector<Mila::Distribution::SamplingRecommendation> readSamplingFile( const std::filesystem::path& path )
    {
        std::ifstream file( path, std::ios::binary );

        if ( !file )
        {
            throw std::runtime_error( std::format( "sampling file not found: {}", path.string() ) );
        }

        const std::string text( ( std::istreambuf_iterator<char>( file ) ), std::istreambuf_iterator<char>() );
        const nlohmann::json json = nlohmann::json::parse( text, nullptr, false );

        const auto refuse = [&path]( std::string_view problem )
            {
                return std::runtime_error( std::format( "{}: {}", path.string(), problem ) );
            };

        if ( json.is_discarded() || !json.is_object() )
        {
            throw refuse( "not a JSON object" );
        }

        if ( !json.contains( "source" ) || !json[ "source" ].is_string() || json[ "source" ].get<std::string>().empty() )
        {
            throw refuse( "names no \"source\": say where the settings were read, so a reviewer can check them" );
        }

        if ( !json.contains( "settings" ) || !json[ "settings" ].is_array() || json[ "settings" ].empty() )
        {
            throw refuse( "has no \"settings\" array" );
        }

        for ( const auto& entry : json.items() )
        {
            if ( entry.key() != "source" && entry.key() != "settings" )
            {
                throw refuse( std::format( "'{}' is not a key of a sampling file", entry.key() ) );
            }
        }

        constexpr std::array<std::string_view, 5> known{ "when", "temperature", "top_p", "top_k", "presence_penalty" };

        for ( const auto& setting : json[ "settings" ] )
        {
            if ( !setting.is_object() )
            {
                throw refuse( "a setting is not an object" );
            }

            for ( const auto& entry : setting.items() )
            {
                if ( std::ranges::find( known, entry.key() ) == known.end() )
                {
                    throw refuse( std::format( "'{}' is not a sampling knob Mila has", entry.key() ) );
                }
            }
        }

        const nlohmann::json manifest = { { "sampling", json[ "settings" ] } };
        auto settings = Mila::Distribution::readSampling( manifest );

        // The manifest reader drops a malformed setting whole; here a dropped one is a value out of range.
        if ( settings.size() != json[ "settings" ].size() )
        {
            throw refuse( "a setting has a value out of range or of the wrong type, or a condition other than "
                "\"when\": { \"thinking\": true|false }" );
        }

        return settings;
    }

    /**
     * @brief Assemble a package around an artifact that already exists.
     *
     * @return Process exit code.
     */
    export int runPackageArtifact( const PackageArtifactRequest& request )
    {
        if ( !std::filesystem::exists( request.weights ) )
        {
            std::cerr << std::format( "Weights not found: {}\n", request.weights.string() );

            return 2;
        }

        try
        {
            Serialization::WeightsReader reader( request.weights );

            const std::string architecture = reader.getWeightsMetadata().architecture;

            // A manifest names only the modalities Mila runs, and pictures only with the weights that read them.
            for ( const auto& modality : request.capabilities.modalities )
            {
                const auto images = std::ranges::find( request.other_files, Mila::Distribution::kImageRole,
                    []( const auto& file ) { return std::string_view( file.first ); } );

                const bool runs = modality == Mila::Deployment::kImageModality && images != request.other_files.end()
                    && Mila::Deployment::readsImageWeights(
                        architecture, Serialization::WeightsReader( images->second ).getWeightsMetadata().architecture );

                if ( !runs )
                {
                    std::cerr << std::format( "This build of Mila does not run the '{}' modality with '{}' models and the files given"
                        " (--file image=<path> gives a model's image weights).\n", modality, architecture );

                    return 2;
                }
            }

            const std::string variant = request.variant.empty()
                ? deriveVariantName( reader ) : request.variant;

            const std::string quantization = reader.getWeightQuantization().empty()
                ? std::string( "none" ) : reader.getWeightQuantization();

            std::cout << std::format(
                "Packaging {}\n  architecture {}\n  variant      {}\n  quantization {}\n",
                request.weights.string(), architecture, variant, quantization );

            Mila::Distribution::PackageRequest package_request;
            package_request.directory = request.directory;
            package_request.name = request.name;
            package_request.architecture = architecture;
            package_request.architecture_version = request.architecture_version;
            package_request.variant = variant;
            package_request.weight_quantization = quantization;
            package_request.minimum_mila_version = kArtifactMinimumMilaVersion;
            package_request.display_name = request.display_name;
            package_request.base_model = request.base_model;
            package_request.license_id = request.license_id;
            package_request.capabilities = request.capabilities;

            if ( !request.sampling.empty() )
            {
                package_request.sampling = readSamplingFile( request.sampling );
            }

            package_request.drafter = request.drafter;
            package_request.other_files = request.other_files;
            package_request.weights = request.weights;
            package_request.tokenizer = request.tokenizer;
            package_request.license = request.license;
            package_request.notice = request.notice;
            package_request.model_card = request.model_card;
            package_request.replace = request.replace;

            const auto package = Mila::Distribution::buildPackage( package_request );

            std::cout << std::format( "Wrote {}\n  name         {}\n",
                ( package.directory() / Mila::Distribution::kManifestFileName ).string(),
                package.manifest().name );

            const auto validation = package.validate();

            for ( const auto& warning : validation.warnings )
            {
                std::cout << std::format( "  warning: {}\n", warning );
            }

            for ( const auto& problem : validation.problems )
            {
                std::cerr << std::format( "  PROBLEM: {}\n", problem );
            }

            return validation.ok() ? 0 : 3;
        }
        catch ( const std::exception& error )
        {
            std::cerr << std::format( "Packaging failed: {}\n", error.what() );

            return 1;
        }
    }

    /**
     * @brief Build context length used for the load, and deliberately not a CLI option.
     *
     * It cannot affect the artifact: the weights are what they are, and the architectural
     * max_seq_length travels in the source metadata. Its only effect is the KV cache the
     * build allocates before weights load, which the export never touches -- so the right
     * value is the smallest one that builds, always.
     */
    inline constexpr std::int64_t kExportContextLength = 512;

    /**
     * @brief Logits fingerprint for a fixed prompt, for comparing two loads of one model.
     *
     * Two loads can hold byte-identical parameters and still compute differently, and only
     * the activations show where they diverge. This runs one real generation step and reports
     * what the model actually computed: a per-component NaN and range summary, the first
     * component to produce a NaN, and a digest of the resulting logit row.
     *
     * Written against LanguageModel rather than a family. Everything it needs -- attach an
     * observer, run a pass, read a published tensor -- is on the base, so this works for
     * every chassis without the library carrying a diagnostic of its own.
     *
     * The digest covers the head's output as FP32, so two fingerprints are comparable when
     * they come from the same build of this tool. It is not a stable identity for a model.
     */
    template<DeviceType TDeviceType, TensorDataType TPrecision>
    std::string fingerprintModel( LanguageModel<TDeviceType, TPrecision>& model,
        const std::vector<std::int32_t>& probe )
    {
        using DeviceTensor =
            Tensor<TPrecision, typename DeviceTypeTraits<TDeviceType>::memory_resource>;

        std::string stages;
        std::optional<std::string> first_nan_path;
        std::vector<float> logits;

        // The head is the last component of the prefill, so its first publication both IS
        // the logit row this digests and marks the end of the pass worth summarizing --
        // everything published after it belongs to a decode step.
        bool recording = true;

        const std::size_t observed = model.observe( "*", ComputePassMask::inference(),
            [&]( std::string_view path, ComputePass, std::string_view stage,
                const ITensor& value )
            {
                if ( !recording || stage != "output" )
                {
                    return;
                }

                // Reading VALUES needs the concrete type back, since the sink is handed an
                // erased ITensor. A component publishing anything other than the model's
                // compute precision is skipped rather than guessed at.
                const auto* typed = dynamic_cast<const DeviceTensor*>( &value );

                if ( typed == nullptr )
                {
                    return;
                }

                const auto host = toHost<TensorDataType::FP32>( *typed );
                const float* elements = host.data();
                const dim_t count = host.size();

                std::int64_t nan_count = 0;
                float lowest = std::numeric_limits<float>::infinity();
                float highest = -std::numeric_limits<float>::infinity();

                for ( dim_t i = 0; i < count; ++i )
                {
                    if ( std::isnan( elements[ i ] ) )
                    {
                        ++nan_count;
                        continue;
                    }

                    lowest = std::min( lowest, elements[ i ] );
                    highest = std::max( highest, elements[ i ] );
                }

                // Only the transition matters: report the first component reached, then
                // every one carrying a NaN, and nothing in between.
                if ( stages.empty() || nan_count > 0 )
                {
                    stages += std::format(
                        "  {:<44} elements {:>8} | NaN {:>8} | range [{:.4f}, {:.4f}]\n",
                        path, count, nan_count, lowest, highest );
                }

                if ( nan_count > 0 && !first_nan_path.has_value() )
                {
                    first_nan_path = std::string( path );
                }

                if ( path.ends_with( ".lm_head" ) )
                {
                    logits.assign( elements, elements + count );
                    recording = false;
                }
            } );

        // A pattern matching nothing is, downstream, indistinguishable from a run with
        // nothing to report -- the false negative a NaN hunt must not have.
        if ( observed == 0 )
        {
            model.stopObserving();

            throw std::runtime_error(
                "fingerprintModel: observation selected no components, so nothing would be "
                "summarized." );
        }

        // One token, greedily: the prefill is what produces the row, and sampling shape must
        // not enter a diagnostic meant to be identical across two loads.
        GenerateParams params;
        params.max_new_tokens = 1;
        params.sampling.temperature = 0.0f;

        // The sink holds references to locals of this call, so detachment cannot be left to
        // the happy path.
        try
        {
            [[maybe_unused]] const GenerateStatus status =
                model.generate( probe, []( std::int32_t ) {}, params ).status;
        }
        catch ( ... )
        {
            model.stopObserving();

            throw;
        }

        model.stopObserving();

        if ( logits.empty() )
        {
            throw std::runtime_error(
                "fingerprintModel: the model's head published no output, so there is no "
                "logit row to digest. See componentPaths() for what the tree offers." );
        }

        // FNV-1a rather than a real digest: this only has to distinguish two runs, and a
        // model diagnostic should not depend on the model-download feature being compiled in.
        std::uint64_t digest = 1469598103934665603ull;
        const auto* bytes = reinterpret_cast<const std::uint8_t*>( logits.data() );

        for ( std::size_t i = 0; i < logits.size() * sizeof( float ); ++i )
        {
            digest ^= bytes[ i ];
            digest *= 1099511628211ull;
        }

        const auto best = std::max_element( logits.begin(), logits.end() );
        const auto best_index = std::distance( logits.begin(), best );

        const std::string origin = first_nan_path.has_value()
            ? std::format( "  FIRST NaN AT: {}\n", *first_nan_path )
            : std::string( "  no NaN in any observed component\n" );

        return std::format(
            "\n  observing {} components\n{}{}"
            "  logits      fnv1a {:016x} | elements {} | argmax {} = {:.6f}",
            observed, stages, origin, digest, logits.size(), best_index, *best );
    }

    /**
     * @brief Load one family at the requested quantization and write the artifact.
     *
     * Templated rather than branched inline because the two chassis differ only in the pair
     * of types: everything after the load is the same operation on the same base-class method.
     */
    template<typename TModel, typename TModelConfig>
    int loadAndWriteArtifact( const ExportOptions& options )
    {
        // Built in place rather than chained off a temporary: the fluent setters
        // return an lvalue reference to *this.
        TModelConfig model_config;
        model_config.withContextLength( kExportContextLength )
            .withWeightQuantization( options.quantization )
            .withKvCacheCompression( KvCacheCompression::None );

        auto model = TModel::load(
            options.source, model_config, DeviceId{ DeviceType::Cuda, 0 } );

        if ( options.fingerprint_only )
        {
            // Fixed, arbitrary token ids: no tokenizer is involved, so two runs over
            // different files are comparable by construction. Their meaning is irrelevant --
            // only that both loads see the same input.
            const std::vector<std::int32_t> probe{ 2, 1000, 2000, 3000, 4000, 5000, 6000, 7000 };

            std::cout << std::format( "Fingerprint of {}\n", options.source.string() );
            std::cout << "  " << fingerprintModel( *model, probe ) << "\n";

            return 0;
        }

        std::cout << std::format( "Writing {}\n", options.destination.string() );

        model->save( options.destination );

        return 0;
    }

    export int runExport( const ExportOptions& options )
    {
        if ( !std::filesystem::exists( options.source ) )
        {
            std::cerr << std::format( "Source not found: {}\n", options.source.string() );

            return 2;
        }

        try
        {
            // The model load path logs, and the logger is not implicitly created; without
            // this the load throws before reading a byte.
            Mila::initialize();

            // Which chassis can load this is the source's own answer, and reading it costs a
            // header rather than a load. Without this the export built a Gemma config for
            // every file and a Llama failed inside GemmaConfig's validation, naming a field
            // rather than the mismatch.
            const std::string architecture = Serialization::WeightsReader(
                options.source ).getWeightsMetadata().architecture;

            std::cout << std::format( "Loading {} ({})\n",
                options.source.string(), architecture );

            int written = 0;

            if ( architecture == "gemma" )
            {
                written = loadAndWriteArtifact<
                    GemmaModel<DeviceType::Cuda, TensorDataType::BF16>, GemmaModelConfig>(
                        options );
            }
            else if ( architecture == "llama" )
            {
                written = loadAndWriteArtifact<
                    LlamaModel<DeviceType::Cuda, TensorDataType::BF16>, LlamaModelConfig>(
                        options );
            }
            else if ( architecture == "qwen" )
            {
                // --quantization plan takes a FITTED source and finishes it. The codebooks
                // are the one thing no load can produce -- they are chosen offline against
                // calibration data -- so the packer emits them and leaves the rest of the
                // model at BF16, and this pass quantizes those roles and writes an artifact
                // that holds what its policy deploys. The packer is a fitter, not a second
                // writer: every published artifact is written here.
                written = loadAndWriteArtifact<
                    QwenModel<DeviceType::Cuda, TensorDataType::BF16>, QwenModelConfig>(
                        options );
            }
            else if ( architecture == "qwen4" )
            {
                // Q4_0 experts, everything else at BF16. On a 16 GB card the plan holds most experts in pinned host
                // memory; a split bank saves every expert in order, so the file is the one a larger card would write.
                // The n-gram tables stay in their own files beside the source, which the package carries.
                written = loadAndWriteArtifact<
                    Qwen4Model<DeviceType::Cuda, TensorDataType::BF16>, Qwen4ModelConfig>(
                        options );
            }
            else
            {
                std::cerr << std::format(
                    "No chassis exports architecture '{}'. Supported: gemma, llama, qwen, qwen4.\n",
                    architecture.empty() ? "<unnamed>" : architecture );

                return 2;
            }

            if ( written != 0 || options.fingerprint_only )
            {
                return written;
            }

            const auto bytes = std::filesystem::file_size( options.destination );

            std::cout << std::format( "Wrote {:.2f} GiB\n", gibibytes( bytes ) );

            // Reopening is the only check that the header agrees with the data region; a
            // writer bug produces a file that looks finished and fails at load.
            Serialization::WeightsReader verify( options.destination );

            std::cout << std::format( "Verified {} tensors, architecture '{}'\n",
                verify.getTensorNames().size(),
                verify.getWeightsMetadata().architecture );

            const int reconciled = compareAgainstSource( options.source, verify );

            if ( reconciled != 0 )
            {
                return reconciled;
            }

            reportStorageCensus( verify );

            if ( !options.package_directory.empty() )
            {
                return writePackage( options, verify.getWeightsMetadata().architecture );
            }

            return 0;
        }
        catch ( const std::exception& error )
        {
            std::cerr << std::format( "Export failed: {}\n", error.what() );

            return 1;
        }
    }
}
