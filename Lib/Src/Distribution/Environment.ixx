/**
 * @file Environment.ixx
 * @brief Reading an environment variable, once, safely.
 *
 * The only place in the library that reads the environment. Callers receive an owned value or nothing, so no borrowed
 * pointer into the environment escapes.
 */

export module Distribution.Environment;

import std;

namespace Mila::Distribution
{
    /**
     * @brief The value of an environment variable as UTF-8, or nothing.
     *
     * An empty value reads as absent. Every caller here is choosing a path or a credential from
     * a first-match-wins list, and an exported-but-empty variable means "not configured" in that
     * setting rather than "configured to the empty string".
     */
    export std::optional<std::string> readEnvironmentVariable( const char* name );

    /// A variable that names a file or a folder, in whatever characters the name has; nothing when it is unset or empty.
    export std::optional<std::filesystem::path> readEnvironmentPath( const char* name );
}
