/**
 * @file Assistant.StoredTime.ixx
 * @brief Reading a time as the store keeps it, and saying it on the person's own clock.
 */

export module Assistant.StoredTime;

import std;

namespace Mila::Assistant
{
    /// A stored time, `2026-11-19T14:10:25.123Z` with the fraction optional, or nothing for any other text.
    export std::optional<std::chrono::sys_time<std::chrono::milliseconds>> parseStoredTime( std::string_view text );

    /**
     * @brief A stored time as the person's clock had it, `2026-11-19 09:10`, or empty when it is none.
     *
     * A date alone, or a time with no zone, as a file's reader may write one, is given as it stands.
     */
    export std::string localTime( std::string_view stored );
}
