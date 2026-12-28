/**
 * @file ModelResolver.ixx
 * @brief Pulls a published model into the store: manifest, variant selection, blobs, record.
 *
 * Composes a hub with a store and knows neither one's internals -- no URL appears here, and no
 * filesystem layout. The hub is an interface, so every case runs offline against a fake.
 * See Specifications/Distribution/ModelDistribution.md.
 */

export module Distribution.ModelResolver;

import std;
import Distribution.ModelCoordinate;
import Distribution.ModelManifest;
import Distribution.ModelStore;
import Distribution.ModelHub;
import Distribution.InstallableBuild;

namespace Mila::Distribution
{
    /**
     * @brief Pulls a published model into the store.
     *
     * Pull and load are separate verbs: this is the only thing that touches a hub, and what it
     * leaves behind is a store record that every later operation reads.
     */
    export class ModelResolver
    {
    public:

        /**
         * @param store The store the model is pulled into; it outlives the resolver.
         * @param hub Where the model is published; it outlives the resolver.
         * @param checking Called as the bytes a stopped install kept of a file are read back before it continues,
         *        with how many have been and the file's size; returning false stops the pull. It has the hub's
         *        progress callback's shape, and the hub's reports for that file go on from the same count.
         */
        ModelResolver( ModelStore& store, const IModelHub& hub,
            std::function<bool( std::uint64_t received, std::uint64_t total )> checking = {} )
            : store_( store ), hub_( hub ), checking_( std::move( checking ) )
        {}

        /**
         * @brief Pull a model by name.
         *
         * The name is all a user gives: the hub and the owner are supplied by the caller, because
         * a store that serves one publisher makes them a constant rather than a decision. A path
         * is refused -- installing is the operation that takes one, and a load reads only the
         * store, where an undescribed file is a model nothing knows the quantization, the
         * architecture or the integrity of.
         *
         * @throws std::runtime_error if the name is path-shaped, if the manifest is malformed, or
         *         if the artifact requires a newer Mila.
         */
        StoredModel pull( const std::string& name, const std::string& owner )
        {
            std::error_code ignored;

            if ( std::filesystem::exists( name, ignored ) )
            {
                throw std::runtime_error( std::format(
                    "'{}' is a path, and a path cannot be pulled. Install it into the store "
                    "instead; only installed models load.", name ) );
            }

            // Checked before it reaches a URL: a path-shaped name would otherwise become a
            // request against a repository that cannot exist, and the 404 would say nothing
            // about the actual mistake.
            if ( !parseCoordinate( owner + "/" + name ).has_value() )
            {
                throw std::runtime_error( std::format(
                    "'{}' is not a model name. Letters, digits, '.', '_' and '-' only.", name ) );
            }

            ModelCoordinate coordinate;
            coordinate.organization = owner;
            coordinate.repository = name;

            return pull( coordinate );
        }

        /**
         * @brief Pull an explicit coordinate, writing its record on success.
         *
         * When its newest build needs a newer Mila, the newest one this Mila can read is pulled instead
         * (findInstallableBuild). The record holds the commit pulled, never the branch.
         *
         * The record is keyed by the repository name alone -- the owner is provenance, kept in the
         * record and never in the path, so what a user types to pull is what they type to load.
         *
         * The record is written last. Until every blob has verified there is nothing worth
         * recording, and a record naming a blob that never arrived would make a broken model
         * look installed.
         */
        StoredModel pull( const ModelCoordinate& requested )
        {
            const InstallableBuild build = findInstallableBuild( hub_, requested );
            const ModelCoordinate& coordinate = build.coordinate;
            const ModelManifest& manifest = build.manifest;

            attempted_ = manifest.files;

            ModelRecord record;
            record.name = coordinate.repository;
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
            record.hub = hub_.name();
            record.owner = coordinate.organization;
            record.repository = coordinate.repository;
            record.revision = coordinate.revision;

            // Every declared file, not a fixed pair of roles: what composes the model is the
            // manifest's statement, and a role this build does not recognize is still part of it.
            for ( const auto& file : manifest.files )
            {
                fetchDeclaredFile( coordinate, file );

                record.files.push_back( file );
            }

            return store_.describe( store_.writeRecord( std::move( record ) ) );
        }

        /**
         * @brief Delete what the last pull left when it did not finish, as for an install the person
         *        cancelled: its files' partials, and those of its blobs no installed model names.
         *
         * Reads nothing from the hub: the files are the ones the last pull's manifest declared. Before
         * any pull has read a manifest there is nothing to delete.
         */
        RemovalReport discardUnfinished()
        {
            return store_.discardTransfers( attempted_ );
        }

    private:

        /**
         * @brief Fetch one declared file into the store.
         */
        void fetchDeclaredFile( const ModelCoordinate& coordinate, const ModelFile& file )
        {
            const IModelHub& hub = hub_;
            const ModelCoordinate& source = coordinate;
            const std::string path = file.path;

            std::function<bool( std::uint64_t )> checking;

            if ( checking_ )
            {
                checking = [this, &file]( std::uint64_t checked ) { return checking_( checked, file.bytes ); };
            }

            store_.ensureBlob(
                std::format( "{} ({})", path, coordinate.toString() ),
                file.sha256,
                [&hub, &source, path]( std::uint64_t resume_from,
                    const std::function<bool( const char*, std::size_t )>& sink ) -> FetchReport
                {
                    return hub.fetchFile( source, path, resume_from, sink );
                },
                checking );
        }

        ModelStore& store_;
        const IModelHub& hub_;
        std::function<bool( std::uint64_t received, std::uint64_t total )> checking_;
        std::vector<ModelFile> attempted_;
    };
}
