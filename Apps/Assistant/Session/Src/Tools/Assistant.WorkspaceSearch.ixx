/**
 * @file Assistant.WorkspaceSearch.ixx
 * @brief `search_workspace` and `read_found`: one search by words over the workspace, and one way to open what it finds
 *        (AssistantWhatTheModelIsTold.md 5).
 */

export module Assistant.WorkspaceSearch;

import std;
import nlohmann.json;
import Assistant.ConversationStore;
import Assistant.DataTools;
import Assistant.PersonRecord;
import Assistant.ProjectStore;
import Assistant.SearchedFrom;
import Assistant.SearchItem;
import Assistant.SearchReach;
import Assistant.SearchResults;

namespace Mila::Assistant
{
    /**
     * @brief Looks through the stored projects, notes, plans, conversations and records, and opens what it found by id.
     *
     * The files are read at each call and no index is kept, so what the person deletes is gone from the next search. The
     * ids belong to the model's conversation, which goes on through several chats; what is kept of a result is where it is
     * and none of its words.
     *
     * Both tools answer with `text`, what the model reads; `outside`, whether that is content from outside; and `given`,
     * what the call is stored with, so a note written after it rests on the same chats (Assistant.Understanding).
     */
    export class WorkspaceSearch
    {
    public:

        /// The most results the ids of one conversation are kept for, the earliest let go first.
        static constexpr std::size_t kMostKept = 400;

        /// The stores are held by reference, and outlive this.
        WorkspaceSearch( const ConversationStore& conversations, const ProjectStore& projects, const DataTools& records,
            const PersonRecord& person );

        /// `search_workspace`'s answer. It holds no word from outside, so it marks nothing.
        [[nodiscard]] nlohmann::json search( std::string_view arguments, const SearchedFrom& from );

        /// `read_found`'s answer: one result whole, a long one in parts, as it stands now.
        [[nodiscard]] nlohmann::json open( std::string_view arguments, const SearchedFrom& from ) const;

        /// Whether the call would read anything but the place in focus. One that can answer nothing reaches nothing.
        [[nodiscard]] bool reachesBeyondFocus( std::string_view tool, std::string_view arguments, const SearchedFrom& from ) const;

        /**
         * @brief What the person is shown when they are asked about the call: for a search `words`, and `places`, the
         *        projects looked in by name, null for the whole workspace; for a result `opens`, with its `kind`, `name` and `project`.
         */
        [[nodiscard]] nlohmann::json asked( std::string_view tool, std::string_view arguments, const SearchedFrom& from ) const;

        /// The ids given, to store with the chat.
        [[nodiscard]] nlohmann::json found() const;

        void restoreFound( const nlohmann::json& stored );

        void forgetFound();

    private:

        using Look = std::function<void( const SearchItem& )>;

        /// All of @p kind, or of every kind where it is empty, that is within @p reach and holds any of the words.
        SearchResults gather( const std::string& words, std::string_view kind, const SearchReach& reach, const std::vector<nlohmann::json>& projects,
            const std::string& open_chat ) const;

        [[nodiscard]] SearchReach reachOf( const nlohmann::json& arguments, const SearchedFrom& from,
            const std::vector<nlohmann::json>& projects ) const;

        [[nodiscard]] SearchItem projectItem( const nlohmann::json& project, const std::vector<nlohmann::json>& projects,
            const SearchReach& reach ) const;

        void lookThroughNotes( const nlohmann::json& project, const Look& look ) const;

        void lookThroughPlan( const nlohmann::json& project, const Look& look ) const;

        /// @return How many records were too large to be looked through whole.
        std::size_t lookThroughRecords( const nlohmann::json& project, const Look& look ) const;

        void lookThroughConversation( const nlohmann::json& conversation, const std::vector<nlohmann::json>& projects,
            const SearchReach& reach, const std::vector<nlohmann::json>& entries, const Look& look ) const;

        /// The result as `kind`, `project` (its id, empty for the Workspace) and `name`, where it is now; nothing once it is gone.
        [[nodiscard]] std::optional<nlohmann::json> placeOf( const nlohmann::json& reference ) const;

        [[nodiscard]] nlohmann::json openConversation( const nlohmann::json& reference ) const;

        [[nodiscard]] nlohmann::json openNotes( const nlohmann::json& reference ) const;

        [[nodiscard]] nlohmann::json openPlan( const nlohmann::json& reference, const SearchedFrom& from ) const;

        [[nodiscard]] nlohmann::json openRecord( const nlohmann::json& reference, std::size_t part ) const;

        [[nodiscard]] std::string idFor( const nlohmann::json& reference );

        [[nodiscard]] const nlohmann::json* referenceOf( const nlohmann::json& arguments ) const;

        const ConversationStore& conversations_;
        const ProjectStore& projects_;
        const DataTools& records_;
        const PersonRecord& person_;

        /// Each result by its id's number, in the order given.
        std::map<std::size_t, nlohmann::json> found_;
        std::size_t last_number_{ 0 };
    };
}
