/**
 * @file HubModel.ixx
 * @brief One repository of a hub's listing. See Specifications/Distribution/ModelDistribution.md.
 */

export module Distribution.HubModel;

import std;

namespace Mila::Distribution
{
    /**
     * @brief One repository as a hub reports it, before any manifest is fetched.
     *
     * Everything here comes from the hub's own listing API. Variants are deliberately absent:
     * only mila.json knows them, and knowing that costs a further request per repository.
     */
    export struct HubModel
    {
        std::string owner;
        std::string repository;

        /// True when the terms must be accepted before the files can be fetched.
        bool gated{ false };

        /// The build the default branch is at, as IModelHub::resolveRevision names it.
        std::string revision;

        std::string last_modified;

        /// The hub's library attribution. "mila" for a model this runtime can load.
        std::string library;

        std::vector<std::string> tags;
        std::vector<std::string> files;

        /// A repository is loadable by Mila only if it publishes a manifest.
        bool hasManifest() const
        {
            for ( const auto& file : files )
            {
                if ( file == "mila.json" )
                {
                    return true;
                }
            }

            return false;
        }

        std::string coordinate() const
        {
            return owner + "/" + repository;
        }
    };
}
