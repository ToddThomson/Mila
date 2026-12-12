/**
 * @file Assistant.Connector.ixx
 * @brief What brings a project its data (AssistantProjectApps.md 6): one abstraction, the person's files the first
 *        behind it, mail, calendar and contacts and the MCP client later.
 */

export module Assistant.Connector;

import std;
import nlohmann.json;

namespace Mila::Assistant
{
    /**
     * @brief A source of a project's originals: which there are, each one's bytes, and how what is read from them is
     *        labelled. A record's labels are the connector's and the session's, never a reader's.
     */
    export class Connector
    {
    public:

        /// One original as the connector sees it: its path in the project, its size and when it last changed.
        struct Original
        {
            std::string path;
            std::uintmax_t bytes{ 0 };
            std::int64_t modified{ 0 };
        };

        virtual ~Connector() = default;

        /// The connector's name, as a record's labels give it.
        [[nodiscard]] virtual std::string name() const = 0;

        /// The originals there are now that a reader takes, by @p extensions (lowercase, without the dot).
        [[nodiscard]] virtual std::vector<Original> originals( const std::set<std::string, std::less<>>& extensions ) const = 0;

        /// An original's bytes, or nothing when it is gone or cannot be read.
        [[nodiscard]] virtual std::optional<std::string> bytesOf( std::string_view path ) const = 0;

        /// The labels of a record its reader read as @p kind (AssistantProjectApps.md 5, *How data is labelled*).
        [[nodiscard]] virtual nlohmann::ordered_json labelsFor( std::string_view kind ) const = 0;
    };
}
