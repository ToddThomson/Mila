/**
 * @file Version.cpp
 * @brief The library's own version, which the build reads from Version.txt and defines for this file alone.
 */

module Mila.Version;

import std;

namespace Mila
{
    Version getAPIVersion()
    {
        return Version{
            MILA_VERSION_MAJOR,
            MILA_VERSION_MINOR,
            MILA_VERSION_PATCH,
            MILA_VERSION_PRERELEASE_TAG };
    }
}
