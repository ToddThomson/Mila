/**
 * @file SearchResults.cpp
 * @brief Matching, ranking and wording one search's results.
 */

module Assistant.SearchResults;

import std;
import nlohmann.json;
import Assistant.SearchItem;
import Assistant.SearchPiece;
import Assistant.SoughtWords;
import Assistant.StoredTime;
import Assistant.WordsFound;

namespace Mila::Assistant
{
    namespace
    {
        bool isSpace( char character )
        {
            return std::isspace( static_cast<unsigned char>( character ) ) != 0;
        }

        bool continuationByte( char byte )
        {
            return ( static_cast<unsigned char>( byte ) & 0xC0 ) == 0x80;
        }

        /// The text around @p at, about @p bytes long, never cut inside a character, on one line.
        std::string passageAround( const std::string& text, std::size_t at, std::size_t bytes )
        {
            const std::size_t half = bytes / 2;
            std::size_t first = at > half ? at - half : 0;
            std::size_t last = std::min( text.size(), first + bytes );

            // In to a word's edge where one is between the cut and the match, then off any byte inside a character.
            if ( first > 0 && !isSpace( text[ first - 1 ] ) )
            {
                for ( std::size_t edge = first; edge < at; ++edge )
                {
                    if ( isSpace( text[ edge ] ) )
                    {
                        first = edge + 1;

                        break;
                    }
                }
            }

            if ( last < text.size() && !isSpace( text[ last ] ) )
            {
                for ( std::size_t edge = last; edge > at + 1; --edge )
                {
                    if ( isSpace( text[ edge - 1 ] ) )
                    {
                        last = edge - 1;

                        break;
                    }
                }
            }

            while ( first > 0 && continuationByte( text[ first ] ) )
            {
                --first;
            }

            while ( last < text.size() && continuationByte( text[ last ] ) )
            {
                ++last;
            }

            std::string passage = text.substr( first, last - first );
            std::ranges::replace_if( passage, isSpace, ' ' );

            return std::format( "{}{}{}", first > 0 ? "..." : "", passage, last < text.size() ? "..." : "" );
        }

        std::string counted( std::size_t count, std::string_view one, std::string_view many )
        {
            return std::format( "{} {}", count, count == 1 ? one : many );
        }

        std::string headingOf( const SearchItem& item )
        {
            std::string heading = item.kind;

            if ( !item.name.empty() )
            {
                heading += std::format( " \"{}\"", item.name );
            }

            if ( item.project_name )
            {
                heading += item.project_name->empty() ? std::string( ", in the Workspace" ) : std::format( ", in the project \"{}\"", *item.project_name );
            }

            if ( const std::string when = localTime( item.time ); !when.empty() )
            {
                heading += std::format( "{}{}", item.time_is_the_chats ? ", in a chat last changed " : ", ", when );
            }

            return heading;
        }
    }

    SearchResults::SearchResults( std::string_view words, std::string place )
        : words_( words ), place_( std::move( place ) )
    {
    }

    void SearchResults::add( const SearchItem& item )
    {
        const bool listing = words_.typed().empty();

        std::vector<WordsFound> found;
        std::uint32_t held = 0;

        for ( const SearchPiece& piece : item.pieces )
        {
            found.push_back( words_.in( piece.text ) );
            held |= found.back().held();
        }

        if ( !listing && held == 0 )
        {
            return;
        }

        if ( !item.left_out.empty() )
        {
            ++left_out_[ item.left_out ];
            left_out_held_ |= held;

            return;
        }

        Result result;
        result.reference = item.reference;
        result.heading = headingOf( item );
        result.time = item.time;
        result.held = held;
        result.forms.resize( words_.typed().size() );
        result.has_more = item.opens_to_more;

        // Of the pieces in one voice, the one that holds the most of the words, or the first, is the one spoken of.
        std::vector<std::size_t> spoken;

        for ( std::size_t index = 0; index < item.pieces.size(); ++index )
        {
            const SearchPiece& piece = item.pieces[ index ];
            result.as_typed |= found[ index ].as_typed;

            for ( std::size_t word = 0; word < result.forms.size(); ++word )
            {
                const std::string& form = found[ index ].forms[ word ];

                if ( form.empty() )
                {
                    continue;
                }

                if ( piece.marked )
                {
                    result.marked_forms |= 1u << word;
                }
                else if ( result.forms[ word ].empty() )
                {
                    result.forms[ word ] = form;
                }
            }

            const auto same = std::ranges::find_if( spoken, [&]( std::size_t other )
                {
                    return item.pieces[ other ].named == piece.named && item.pieces[ other ].marked == piece.marked;
                } );

            if ( same == spoken.end() )
            {
                spoken.push_back( index );

                continue;
            }

            result.has_more = true;

            if ( std::popcount( found[ index ].held() ) > std::popcount( found[ *same ].held() ) )
            {
                *same = index;
            }
        }

        for ( const std::size_t index : spoken )
        {
            const SearchPiece& piece = item.pieces[ index ];

            const std::size_t most = listing ? kListedBytes : kPassageBytes;

            if ( piece.marked )
            {
                result.hidden.emplace_back( piece.named, found[ index ].held() );
            }
            else
            {
                const std::size_t at = found[ index ].first;
                result.has_more = result.has_more || piece.text.size() > most;

                result.shown.emplace_back( piece.said, passageAround( piece.text, at == std::string::npos ? 0 : at, most ) );
            }
        }

        if ( !result.shown.empty() )
        {
            result.rests_on = item.rests_on;
        }

        results_.push_back( std::move( result ) );
    }

    std::string SearchResults::wordsJoined() const
    {
        std::string joined;

        for ( const std::string& word : words_.typed() )
        {
            joined += ( joined.empty() ? "" : " " ) + word;
        }

        return joined;
    }

    std::string SearchResults::aboutTheWords() const
    {
        std::string about;

        for ( std::size_t index = 0; index < words_.typed().size(); ++index )
        {
            const std::uint32_t bit = 1u << index;
            const std::string& word = words_.typed()[ index ];

            if ( std::ranges::any_of( results_, [bit]( const Result& result ) { return ( result.as_typed & bit ) != 0; } ) )
            {
                continue;
            }

            const auto form = std::ranges::find_if( results_, [index]( const Result& result ) { return !result.forms[ index ].empty(); } );

            if ( form != results_.end() )
            {
                about += std::format( "\n\"{}\" was not found, but \"{}\" was.", word, form->forms[ index ] );
            }
            else if ( std::ranges::any_of( results_, [bit]( const Result& result ) { return ( result.marked_forms & bit ) != 0; } ) )
            {
                about += std::format( "\n\"{}\" was not found, but another form of it is in something from outside.", word );
            }
            else if ( ( left_out_held_ & bit ) == 0 )
            {
                // One held only by what is left out is not called absent.
                about += std::format( "\nNo form of \"{}\" was found.", word );
            }
        }

        return about;
    }

    std::string SearchResults::aboutWhatIsMissing() const
    {
        std::string about;

        for ( const auto& [ why, count ] : left_out_ )
        {
            about += std::format( "\n{} left out, because {}. Tell the user so.", counted( count, "result was", "results were" ), why );
        }

        if ( passed_over_ > 0 )
        {
            about += std::format( "\n{} too large to be looked through whole. Tell the user so if nothing here answers.",
                counted( passed_over_, "file's record was", "files' records were" ) );
        }

        return about;
    }

    std::string SearchResults::answer( const std::function<std::string( const nlohmann::json& )>& idFor )
    {
        rests_on_.clear();

        const bool listing = words_.typed().empty();
        const std::string sought = listing ? std::string{} : std::format( " for \"{}\"", wordsJoined() );

        if ( results_.empty() )
        {
            if ( !left_out_.empty() )
            {
                return std::format( "There is nothing to show{} in {}.{}", sought, place_, aboutWhatIsMissing() );
            }

            return listing ? std::format( "There is nothing in {}.{}", place_, aboutWhatIsMissing() )
                : std::format( "Nothing was found{} in {}, nor any other form of these words. Say that it was not found there; do not "
                    "guess.{}", sought, place_, aboutWhatIsMissing() );
        }

        for ( std::size_t index = 0; index < words_.typed().size(); ++index )
        {
            const std::uint32_t bit = 1u << index;
            const auto holding = std::ranges::count_if( results_, [bit]( const Result& result ) { return ( result.held & bit ) != 0; } );

            if ( holding == 0 )
            {
                continue;
            }

            // Rare among the results, which are all that hold any of the words.
            const double weight = std::log( 1.0 + static_cast<double>( results_.size() ) / static_cast<double>( holding ) );

            for ( Result& result : results_ )
            {
                result.score += ( result.held & bit ) != 0 ? weight : 0.0;
            }
        }

        std::ranges::stable_sort( results_, []( const Result& left, const Result& right )
            {
                return std::tuple( left.score, std::popcount( left.as_typed ), std::string_view( left.time ) )
                    > std::tuple( right.score, std::popcount( right.as_typed ), std::string_view( right.time ) );
            } );

        const std::size_t named = std::min( results_.size(), listing ? kMostListed : kMostFound );
        const std::string_view order = listing ? "the newest first" : "the best first";

        std::string text = named < results_.size()
            ? std::format( "{} of {} results{} in {}, {}:", named, results_.size(), sought, place_, order )
            : std::format( "{}{} in {}, {}:", counted( named, "result", "results" ), sought, place_, order );

        bool any_hidden = false;
        bool any_has_more = false;

        for ( std::size_t index = 0; index < named; ++index )
        {
            const Result& result = results_[ index ];
            std::string_view before = ": ";

            text += std::format( "\n{}. {}", idFor( result.reference ), result.heading );
            any_has_more = any_has_more || result.has_more;

            for ( const auto& [ said, passage ] : result.shown )
            {
                text += std::format( "{}{}{}\"{}\"", before, said, said.empty() ? "" : ": ", passage );
                before = "; ";
            }

            for ( const auto& [ what, held ] : result.hidden )
            {
                const std::string holds = listing ? std::string{}
                    : std::format( " holds {} of the {}", std::popcount( held ), counted( words_.typed().size(), "word", "words" ) );

                text += std::format( "{}{} (from outside, not shown){}", before, what, holds );
                before = "; ";
                any_hidden = true;
            }

            for ( const std::string& chat : result.rests_on )
            {
                if ( !std::ranges::contains( rests_on_, chat ) )
                {
                    rests_on_.push_back( chat );
                }
            }
        }

        // Said only where there is more to read: told it every time, a model opened again what it had been shown whole.
        if ( any_hidden || any_has_more )
        {
            text += "\nread_found opens one whole, by its id.";
        }

        if ( any_hidden )
        {
            text += " Open one that is not shown only when the answer is not in what is.";
        }

        return text + aboutTheWords() + aboutWhatIsMissing();
    }
}
