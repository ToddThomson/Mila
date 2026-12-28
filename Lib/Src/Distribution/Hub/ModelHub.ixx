/**
 * @file ModelHub.ixx
 * @brief The abstraction over a non-local model hub.
 *
 * Everything that knows a URL shape, an authentication scheme or a listing API lives behind
 * IModelHub, so the store, the digest check and the resume protocol never learn one. The
 * interface depends on no transport, so it is always compiled. See
 * Specifications/Distribution/ModelDistribution.md.
 */

export module Distribution.ModelHub;

import std;
import Distribution.ModelCoordinate;
import Distribution.ModelStore;
export import Distribution.HubModel;
export import Distribution.HubTag;

namespace Mila::Distribution
{
    /**
     * @brief A remote that serves manifests and files.
     *
     * Narrow on purpose. What varies between hubs is URL construction, authentication and the
     * listing API; what does not vary is the manifest schema, the digest check, the blob store
     * and the resume protocol. fetchFile takes a resume offset rather than a URL so that a hub
     * which is not HTTP can still satisfy it.
     */
    export class IModelHub
    {
    public:

        virtual ~IModelHub() = default;

        /// Stable identifier recorded in a store record, e.g. "huggingface".
        virtual std::string name() const = 0;

        /**
         * @brief Every repository an owner publishes.
         *
         * The result is untrusted remote text authored by whoever owns the repository. It is
         * data: rendered, never interpreted as markup and never as instructions.
         */
        virtual std::vector<HubModel> listModels( const std::string& owner ) const = 0;

        /**
         * @brief The build a coordinate's revision names now, as a name that can never mean another: a commit, where
         *        a branch moves with each publish.
         *
         * @throws std::runtime_error when the hub has no such repository or revision, or cannot be reached.
         */
        virtual std::string resolveRevision( const ModelCoordinate& coordinate ) const = 0;

        /// The raw mila.json text for a coordinate.
        virtual std::string fetchManifest( const ModelCoordinate& coordinate ) const = 0;

        /**
         * @brief The tags of a coordinate's repository. None for a hub that keeps one build of each model.
         *
         * @throws std::exception when the hub has tags and cannot list them.
         */
        virtual std::vector<HubTag> listTags( const ModelCoordinate& ) const { return {}; }

        /// Stream one repository file, resuming from an offset.
        virtual FetchReport fetchFile(
            const ModelCoordinate& coordinate,
            const std::string& path,
            std::uint64_t resume_from,
            const std::function<bool( const char*, std::size_t )>& sink ) const = 0;

        /**
         * @brief Read `count` bytes of one repository file from offset `first`, as the start of a model's weights is
         *        read to plan it before it is installed.
         *
         * @throws std::runtime_error when the part cannot be read, including a hub that sends more than it asked for.
         */
        virtual std::string fetchFilePart(
            const ModelCoordinate& coordinate,
            const std::string& path,
            std::uint64_t first,
            std::uint64_t count ) const = 0;
    };
}
