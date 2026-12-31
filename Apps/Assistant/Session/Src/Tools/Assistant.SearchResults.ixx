/**
 * @file Assistant.SearchResults.ixx
 * @brief The results of one search of the workspace, ranked, and what the model is told of them
 *        (AssistantWhatTheModelIsTold.md 5 and 5.3).
 */

export module Assistant.SearchResults;

import std;
import nlohmann.json;
import Assistant.SearchItem;
import Assistant.SoughtWords;

namespace Mila::Assistant
{
    /**
     * @brief Takes each thing a search covers in turn, keeping only the passages it would show, and answers.
     *
     * With words, the results that hold any come best first: by how many of the words each holds, a rare word counting for
     * more, then by how many as typed, then the newest. With none, everything is listed, the newest first. The answer holds
     * no word from outside: of a marked piece it says only that it is there and how many of the words it holds.
     */
    export class SearchResults
    {
    public:

        /// The most results one answer gives, and the most a list without words does.
        static constexpr std::size_t kMostFound = 8;
        static constexpr std::size_t kMostListed = 40;

        /// About how many bytes of a piece the passage around a match keeps.
        static constexpr std::size_t kPassageBytes = 300;

        /// The same in a list without words, which holds many more.
        static constexpr std::size_t kListedBytes = 120;

        /// @param place What is looked in, as SearchReach names it.
        SearchResults( std::string_view words, std::string place );

        void add( const SearchItem& item );

        /// Whether nothing matched, what is left out included.
        [[nodiscard]] bool empty() const
        {
            return results_.empty() && left_out_.empty();
        }

        /// Something was there and could not be looked through whole.
        void passedOver() noexcept { ++passed_over_; }

        /**
         * @brief What the model reads.
         *
         * @param idFor Gives the id of a result by its reference; asked only for the results the answer names.
         */
        [[nodiscard]] std::string answer( const std::function<std::string( const nlohmann::json& )>& idFor );

        /// The chats whose words the answer showed, once it was made.
        [[nodiscard]] const std::vector<std::string>& restsOn() const noexcept { return rests_on_; }

    private:

        struct Result
        {
            nlohmann::json reference;
            std::string heading;
            std::string time;

            /// The passages shown, each after whose words they are, and what is only said to be there, with the words it holds.
            std::vector<std::pair<std::string, std::string>> shown;
            std::vector<std::pair<std::string, std::uint32_t>> hidden;

            std::uint32_t held{ 0 };
            std::uint32_t as_typed{ 0 };

            /// The words of which a marked piece holds another form, and the forms the clean pieces hold.
            std::uint32_t marked_forms{ 0 };
            std::vector<std::string> forms;
            std::vector<std::string> rests_on;

            /// Whether opening it gives more than is shown here.
            bool has_more{ false };
            double score{ 0.0 };
        };

        [[nodiscard]] std::string wordsJoined() const;

        [[nodiscard]] std::string aboutTheWords() const;

        [[nodiscard]] std::string aboutWhatIsMissing() const;

        SoughtWords words_;
        std::string place_;
        std::vector<Result> results_;
        std::map<std::string, std::size_t> left_out_;
        std::uint32_t left_out_held_{ 0 };
        std::size_t passed_over_{ 0 };
        std::vector<std::string> rests_on_;
    };
}
