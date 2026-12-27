/**
 * @file ModelPackage.ixx
 * @brief A package directory: the manifest, the files it declares, and whether they agree.
 *
 * The same directory installs locally and uploads to a hub, so a package that is not
 * self-consistent must never be emitted. See Specifications/Distribution/ModelDistribution.md.
 */

export module Distribution.ModelPackage;

import std;
import Core.FilePath;
export import Distribution.PackageValidation;
export import Distribution.PackageRequest;

import Distribution.Sha256;
import Distribution.ModelManifest;

namespace Mila::Distribution
{
    /// The manifest's name at a package root and at a hub repository root. One name, both places.
    export inline constexpr std::string_view kManifestFileName = "mila.json";

    /**
     * @brief Digest a file on disk.
     *
     * Exposed because everything that produces a manifest entry needs it, and a digest computed
     * two different ways is a digest that disagrees with itself eventually.
     */
    export std::string sha256OfFile( const std::filesystem::path& path )
    {
        std::ifstream input( path, std::ios::binary );

        if ( !input.is_open() )
        {
            throw std::runtime_error( "cannot open for hashing: " + Core::utf8FromPath( path ) );
        }

        Sha256 hash;
        std::string buffer( 4u << 20, '\0' );

        for ( ;; )
        {
            input.read( buffer.data(), static_cast<std::streamsize>( buffer.size() ) );

            const auto read = static_cast<std::size_t>( input.gcount() );

            if ( read == 0 )
            {
                break;
            }

            hash.update( buffer.data(), read );
        }

        return hash.finish();
    }

    /**
     * @brief Everything a published or installable model is, as a directory.
     *
     * ```
     * <package>/
     *   mila.json              the manifest
     *   <weights>.safetensors  the weights
     *   <tokenizer>.bin
     *   LICENSE                the source model's license text
     *   NOTICE                 attribution the source license requires be carried verbatim
     *   README.md              model card, including the statement that changes were made
     * ```
     */
    export class ModelPackage
    {
    public:

        /**
         * @brief Read a package's manifest. Hashes nothing -- that is validate()'s job.
         *
         * @throws std::runtime_error if the directory holds no manifest, or a malformed one.
         */
        static ModelPackage open( const std::filesystem::path& directory )
        {
            const auto manifest_path = directory / kManifestFileName;

            std::error_code ignored;

            if ( !std::filesystem::exists( manifest_path, ignored ) )
            {
                throw std::runtime_error( std::format(
                    "{}: not a model package -- no {}",
                    Core::utf8FromPath( directory ), kManifestFileName ) );
            }

            return ModelPackage( directory,
                parseModelManifest( readWholeFile( manifest_path ), Core::utf8FromPath( directory ) ) );
        }

        const std::filesystem::path& directory() const noexcept { return directory_; }
        const ModelManifest& manifest() const noexcept { return manifest_; }

        /**
         * @brief Where a declared file lives in this package.
         *
         * @throws std::runtime_error if the declared path would leave the package directory. A
         *         manifest can arrive from a hub, so a path is untrusted input and a `..` in one
         *         is an attempt to write or read outside the package.
         */
        std::filesystem::path pathOf( const ModelFile& file ) const
        {
            const std::filesystem::path relative( file.path );

            if ( relative.is_absolute() || relative.has_root_name() )
            {
                throw std::runtime_error( std::format(
                    "{}: declared path '{}' is absolute", Core::utf8FromPath( directory_ ), file.path ) );
            }

            for ( const auto& component : relative )
            {
                if ( component == ".." )
                {
                    throw std::runtime_error( std::format(
                        "{}: declared path '{}' escapes the package",
                        Core::utf8FromPath( directory_ ), file.path ) );
                }
            }

            return directory_ / relative;
        }

        /**
         * @brief Check the package against its own manifest, reading every declared byte.
         *
         * The byte count is checked before the digest so a truncated file reports its length
         * rather than an opaque mismatch, which is the difference between "the transfer stopped"
         * and "the bytes are wrong".
         */
        PackageValidation validate() const
        {
            PackageValidation validation;

            std::error_code ignored;

            for ( const auto& file : manifest_.files )
            {
                validateFile( file, validation );
            }

            if ( manifest_.architecture.empty() )
            {
                validation.problems.push_back( "the manifest declares no architecture" );
            }

            if ( !std::filesystem::exists( directory_ / "LICENSE", ignored ) )
            {
                validation.warnings.push_back(
                    "no LICENSE -- every source license Mila republishes requires the text to "
                    "travel with the model" );
            }

            // Keyed on the license rather than warned unconditionally: most licenses ask for
            // nothing beyond LICENSE, and a warning that fires on every package is one nobody
            // reads. The Llama Community License is explicit that the attribution is retained
            // "within a 'Notice' text file distributed as a part of such copies".
            if ( manifest_.license.starts_with( "llama" )
                && !std::filesystem::exists( directory_ / "NOTICE", ignored ) )
            {
                validation.warnings.push_back( std::format(
                    "no NOTICE -- the {} license requires its attribution to travel in a file of "
                    "that name", manifest_.license ) );
            }

            if ( !std::filesystem::exists( directory_ / "README.md", ignored ) )
            {
                validation.warnings.push_back(
                    "no README.md -- the model card carries the statement that the weights were "
                    "modified, which quantization makes true" );
            }

            return validation;
        }

    private:

        ModelPackage( std::filesystem::path directory, ModelManifest manifest )
            : directory_( std::move( directory ) ), manifest_( std::move( manifest ) )
        {}

        void validateFile( const ModelFile& file, PackageValidation& validation ) const
        {
            std::filesystem::path path;

            try
            {
                path = pathOf( file );
            }
            catch ( const std::exception& error )
            {
                validation.problems.push_back( error.what() );

                return;
            }

            std::error_code ignored;

            if ( !std::filesystem::exists( path, ignored ) )
            {
                validation.problems.push_back( std::format(
                    "'{}' declares {}, which is not in the package", file.role, file.path ) );

                return;
            }

            const std::uint64_t bytes = std::filesystem::file_size( path, ignored );

            if ( file.bytes != 0 && bytes != file.bytes )
            {
                validation.problems.push_back( std::format(
                    "'{}' is {} bytes, the manifest declares {}", file.path, bytes, file.bytes ) );

                return;
            }

            const std::string digest = sha256OfFile( path );

            if ( digest != file.sha256 )
            {
                validation.problems.push_back( std::format(
                    "'{}' hashes to {}, the manifest declares {}",
                    file.path, digest, file.sha256 ) );

                return;
            }

            validation.bytes_verified += bytes;
            ++validation.files_verified;
        }

        static std::string readWholeFile( const std::filesystem::path& path )
        {
            std::ifstream input( path, std::ios::binary );

            if ( !input.is_open() )
            {
                throw std::runtime_error( "cannot open " + Core::utf8FromPath( path ) );
            }

            std::string contents;
            char buffer[ 4096 ];

            for ( ;; )
            {
                input.read( buffer, sizeof( buffer ) );

                const auto read = static_cast<std::size_t>( input.gcount() );

                if ( read == 0 )
                {
                    break;
                }

                contents.append( buffer, read );
            }

            return contents;
        }

        std::filesystem::path directory_;
        ModelManifest manifest_;
    };

    namespace
    {
        /**
         * @brief Refuse to build over a directory that already describes a model.
         *
         * The manifest is the package's identity, and buildPackage derives it fresh rather than
         * merging: writing one over another silently discards a description of bytes that may
         * still be sitting beside it. Naming both models is the useful part of the refusal --
         * it separates the rebuild the caller meant from the directory they misremembered.
         */
        void requireDirectoryIsFree(
            const std::filesystem::path& directory,
            const std::string& incoming_name,
            bool replace )
        {
            if ( replace )
            {
                return;
            }

            std::error_code ignored;
            const auto manifest_path = directory / kManifestFileName;

            if ( !std::filesystem::exists( manifest_path, ignored ) )
            {
                return;
            }

            std::string existing = "an unreadable manifest";

            try
            {
                existing = std::format(
                    "\"{}\"", ModelPackage::open( directory ).manifest().name );
            }
            catch ( const std::exception& )
            {
                // Unreadable is still a manifest, and still not this call's to destroy.
            }

            throw std::runtime_error( std::format(
                "ModelPackage: {} already describes {}\n"
                "  packaging \"{}\" here would overwrite it, and one package is one model.\n"
                "  Use a separate directory, or set replace to rebuild over it deliberately.",
                Core::utf8FromPath( manifest_path ), existing, incoming_name ) );
        }

        /**
         * @brief Bring a file into the package under a given name, and describe it.
         *
         * The name is separate from the source's own because the legal files have conventional
         * ones: a recipient looks for LICENSE and NOTICE, not for whatever the file was called
         * where it came from.
         */
        ModelFile adoptIntoPackageAs(
            const std::filesystem::path& directory,
            const std::filesystem::path& source,
            const std::filesystem::path& name,
            std::string role )
        {
            const auto destination = directory / name;

            std::error_code ignored;

            if ( !std::filesystem::equivalent( source, destination, ignored ) )
            {
                std::filesystem::copy_file( source, destination,
                    std::filesystem::copy_options::overwrite_existing );
            }

            ModelFile file;
            file.role = std::move( role );
            file.path = Core::utf8FromPath( destination.filename() );
            file.bytes = std::filesystem::file_size( destination, ignored );
            file.sha256 = sha256OfFile( destination );

            return file;
        }

        /**
         * @brief Bring a file into the package if it is not already there, and describe it.
         */
        ModelFile adoptIntoPackage(
            const std::filesystem::path& directory,
            const std::filesystem::path& source,
            std::string role )
        {
            return adoptIntoPackageAs( directory, source, source.filename(), std::move( role ) );
        }

        /**
         * @brief Place a supporting file under its conventional package name.
         */
        void copyIfOutside(
            const std::filesystem::path& directory,
            const std::filesystem::path& source,
            const char* name )
        {
            if ( source.empty() )
            {
                return;
            }

            std::error_code ignored;

            if ( !std::filesystem::exists( source, ignored ) )
            {
                throw std::runtime_error( std::format( "not found: {}", Core::utf8FromPath( source ) ) );
            }

            const auto destination = directory / name;

            if ( std::filesystem::equivalent( source, destination, ignored ) )
            {
                return;
            }

            std::filesystem::copy_file( source, destination,
                std::filesystem::copy_options::overwrite_existing );
        }

        void writeWholeFile( const std::filesystem::path& path, const std::string& text )
        {
            std::ofstream output( path, std::ios::binary | std::ios::trunc );

            if ( !output.is_open() )
            {
                throw std::runtime_error( "cannot open " + Core::utf8FromPath( path ) + " for writing" );
            }

            output.write( text.data(), static_cast<std::streamsize>( text.size() ) );
            output.close();

            if ( !output )
            {
                throw std::runtime_error( "short write for " + Core::utf8FromPath( path ) );
            }
        }
    }

    /**
     * @brief Assemble a package.
     *
     * The manifest is rewritten rather than merged: one package is one model at one precision, so
     * a re-export replaces what was there instead of leaving stale digests beside fresh ones. The
     * digests are computed here and never authored -- a manifest edited by hand after a re-export
     * is a repository that fails verification on every download.
     *
     * @throws std::runtime_error if a required input is missing.
     */
    export ModelPackage buildPackage( const PackageRequest& request )
    {
        if ( request.architecture.empty() )
        {
            throw std::runtime_error( "a package needs an architecture" );
        }

        std::error_code ignored;

        if ( !std::filesystem::exists( request.weights, ignored ) )
        {
            throw std::runtime_error( std::format(
                "weights not found: {}", Core::utf8FromPath( request.weights ) ) );
        }

        std::filesystem::create_directories( request.directory );

        ModelManifest manifest;
        manifest.name = request.name.empty()
            ? Core::utf8FromPath( request.directory.filename() ) : request.name;

        // Refused before anything is adopted: adoptIntoPackage moves multi-gigabyte weights in,
        // and a refusal that fires after that has already rearranged the caller's disk.
        requireDirectoryIsFree( request.directory, manifest.name, request.replace );

        manifest.display_name = request.display_name;
        manifest.architecture = request.architecture;
        manifest.architecture_version = request.architecture_version;
        manifest.variant = request.variant;
        manifest.weight_quantization = request.weight_quantization;
        manifest.minimum_mila_version = request.minimum_mila_version;
        manifest.base_model = request.base_model;
        manifest.license = request.license_id;
        manifest.capabilities = request.capabilities;
        manifest.sampling = request.sampling;

        manifest.files.push_back(
            adoptIntoPackage( request.directory, request.weights, std::string( kWeightsRole ) ) );

        if ( !request.tokenizer.empty() )
        {
            if ( !std::filesystem::exists( request.tokenizer, ignored ) )
            {
                throw std::runtime_error( std::format(
                    "tokenizer not found: {}", Core::utf8FromPath( request.tokenizer ) ) );
            }

            manifest.files.push_back( adoptIntoPackage(
                request.directory, request.tokenizer, std::string( kTokenizerRole ) ) );
        }

        if ( !request.drafter.empty() )
        {
            if ( !std::filesystem::exists( request.drafter, ignored ) )
            {
                throw std::runtime_error( std::format(
                    "drafter not found: {}", Core::utf8FromPath( request.drafter ) ) );
            }

            manifest.files.push_back( adoptIntoPackage(
                request.directory, request.drafter, std::string( kDrafterRole ) ) );
        }

        for ( const auto& [ role, path ] : request.other_files )
        {
            if ( !std::filesystem::exists( path, ignored ) )
            {
                throw std::runtime_error( std::format( "{} not found: {}", role, Core::utf8FromPath( path ) ) );
            }

            manifest.files.push_back( adoptIntoPackage( request.directory, path, role ) );
        }

        // Declared, not merely copied. A pull fetches what the manifest declares and nothing
        // else, so a license left undeclared reaches the hub repository and never reaches the
        // recipient's disk -- which is precisely the copy the license travels with. See
        // kLicenseRole. The model card is not declared: its duty is to be read where the model
        // is presented, which the hub page and the chat harness both discharge.
        if ( !request.license.empty() )
        {
            if ( !std::filesystem::exists( request.license, ignored ) )
            {
                throw std::runtime_error( std::format(
                    "license not found: {}", Core::utf8FromPath( request.license ) ) );
            }

            manifest.files.push_back( adoptIntoPackageAs(
                request.directory, request.license, "LICENSE", std::string( kLicenseRole ) ) );
        }

        if ( !request.notice.empty() )
        {
            if ( !std::filesystem::exists( request.notice, ignored ) )
            {
                throw std::runtime_error( std::format(
                    "notice not found: {}", Core::utf8FromPath( request.notice ) ) );
            }

            manifest.files.push_back( adoptIntoPackageAs(
                request.directory, request.notice, "NOTICE", std::string( kNoticeRole ) ) );
        }

        copyIfOutside( request.directory, request.model_card, "README.md" );

        writeWholeFile( request.directory / kManifestFileName, toJsonText( manifest ) );

        return ModelPackage::open( request.directory );
    }
}
