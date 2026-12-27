/**
 * @file HubTag.ixx
 * @brief A name a repository's owner gave one of its commits.
 */

export module Distribution.HubTag;

import std;

namespace Mila::Distribution
{
    /**
     * @brief One tag of a repository on a hub, and the commit it names.
     */
    export struct HubTag
    {
        std::string name;
        std::string commit;
    };
}
