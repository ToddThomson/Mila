/**
 * @file SoughtWords.cpp
 * @brief Splitting a text into words with their places, folding case and accents, and the forms of a word.
 */

module Assistant.SoughtWords;

import std;
import Assistant.WordsFound;

namespace Mila::Assistant
{
    namespace
    {
        // Words every text may hold, which narrow nothing: a search for *the invoice from June* looks for the rest.
        constexpr std::array<std::string_view, 12> kCommonWords = {
            "the", "a", "an", "and", "or", "of", "to", "in", "on", "my", "from", "for" };

        // The letter each accented Latin letter is without its accents, from U+00C0 and from U+1E00; a dot for one that is
        // no accented letter, which stays itself.
        constexpr std::string_view kLatinFrom00C0 =
            "aaaaaa.ceeeeiiiidnooooo.ouuuuy..aaaaaa.ceeeeiiiidnooooo.ouuuuy.y"
            "aaaaaaccccccccddddeeeeeeeeeegggggggghhhhiiiiiiiiii..jjkk.llllll."
            ".llnnnnnn...oooooo..rrrrrrssssssssttttttuuuuuuuuuuuuwwyyyzzzzzz.";

        constexpr std::string_view kLatinFrom1E00 =
            "aabbbbbbccddddddddddeeeeeeeeeeffgghhhhhhhhhhiiiikkkkkkllllllllmm"
            "mmmmnnnnnnnnoooooooopppprrrrrrrrssssssssssttttttttuuuuuuuuuuvvvv"
            "wwwwwwwwwwxxxxyyzzzzzzhtwy......aaaaaaaaaaaaaaaaaaaaaaaaeeeeeeee"
            "eeeeeeeeiiiioooooooooooooooooooooooouuuuuuuuuuuuuuyyyyyyyy......";

        constexpr std::size_t kShortestWithForms = 3;
        constexpr std::size_t kLongestEnding = 3;
        constexpr std::size_t kShortestStem = 4;

        /// A word of a text: its folded letters and its place, in bytes. A character of writing with no spaces is one alone.
        struct Token
        {
            std::u32string letters;
            std::size_t begin{ 0 };
            std::size_t end{ 0 };
            bool spaceless{ false };
        };

        /// The character at @p at, which is moved past it. A byte that begins none is taken as a separator.
        char32_t nextCharacter( std::string_view text, std::size_t& at )
        {
            const auto first = static_cast<unsigned char>( text[ at ] );
            const std::size_t length = first < 0x80 ? 1 : ( first & 0xE0 ) == 0xC0 ? 2 : ( first & 0xF0 ) == 0xE0 ? 3 : ( first & 0xF8 ) == 0xF0 ? 4 : 0;

            if ( length == 0 || at + length > text.size() )
            {
                ++at;

                return U' ';
            }

            char32_t character = length == 1 ? first : first & ( 0xFF >> ( length + 1 ) );

            for ( std::size_t index = 1; index < length; ++index )
            {
                const auto next = static_cast<unsigned char>( text[ at + index ] );

                if ( ( next & 0xC0 ) != 0x80 )
                {
                    ++at;

                    return U' ';
                }

                character = ( character << 6 ) | ( next & 0x3F );
            }

            at += length;

            return character;
        }

        constexpr bool within( char32_t character, char32_t first, char32_t last )
        {
            return character >= first && character <= last;
        }

        bool isDigit( char32_t character )
        {
            return within( character, U'0', U'9' );
        }

        /// Chinese, Japanese, Thai, Lao, Burmese and Khmer, which put no spaces between words.
        bool isSpaceless( char32_t character )
        {
            return within( character, 0x0E01, 0x0EFF ) || within( character, 0x1000, 0x109F ) || within( character, 0x1780, 0x17FF )
                || within( character, 0x3005, 0x3007 ) || within( character, 0x3040, 0x30FF ) || within( character, 0x3400, 0x4DBF )
                || within( character, 0x4E00, 0x9FFF ) || within( character, 0xF900, 0xFAFF ) || within( character, 0x20000, 0x3FFFF );
        }

        bool isAccent( char32_t character )
        {
            return within( character, 0x0300, 0x036F );
        }

        bool isLetter( char32_t character )
        {
            if ( character < 0x80 )
            {
                return isDigit( character ) || within( character, U'a', U'z' ) || within( character, U'A', U'Z' );
            }

            // Past ASCII all but the marks, signs, punctuation and pictures.
            return !( within( character, 0x0080, 0x00BF ) && character != 0x00AA && character != 0x00B5 && character != 0x00BA )
                && character != 0x00D7 && character != 0x00F7 && !within( character, 0x2000, 0x2BFF ) && !within( character, 0x3000, 0x3004 )
                && !within( character, 0x3008, 0x303F ) && character != 0x30FB && !within( character, 0xFE00, 0xFE6F )
                && !within( character, 0xFF00, 0xFF0F ) && !within( character, 0xFF1A, 0xFF20 ) && !within( character, 0xFFE0, 0xFFFF )
                && !within( character, 0x1F000, 0x1FAFF );
        }

        void addFolded( std::u32string& letters, char32_t character )
        {
            const auto plain = [&letters]( std::string_view table, std::size_t index, char32_t otherwise )
                {
                    letters += table[ index ] == '.' ? otherwise : static_cast<char32_t>( table[ index ] );
                };

            if ( within( character, U'A', U'Z' ) )
            {
                letters += character + 0x20;
            }
            else if ( character == 0x00DF || character == 0x1E9E )
            {
                letters += U"ss";
            }
            else if ( character == 0x00C6 || character == 0x00E6 )
            {
                letters += U"ae";
            }
            else if ( character == 0x0152 || character == 0x0153 )
            {
                letters += U"oe";
            }
            else if ( character == 0x00DE )
            {
                letters += char32_t{ 0x00FE };
            }
            else if ( within( character, 0x00C0, 0x017F ) )
            {
                plain( kLatinFrom00C0, character - 0x00C0, character );
            }
            else if ( within( character, 0x1E00, 0x1EFF ) )
            {
                plain( kLatinFrom1E00, character - 0x1E00, character );
            }
            else if ( within( character, 0x0386, 0x03CE ) )
            {
                // Greek: the vowels without their accents, capitals small, and the final sigma as any other.
                static constexpr std::array<std::pair<char32_t, char32_t>, 19> kGreek = { {
                    { 0x0386, 0x03B1 }, { 0x0388, 0x03B5 }, { 0x0389, 0x03B7 }, { 0x038A, 0x03B9 }, { 0x038C, 0x03BF }, { 0x038E, 0x03C5 },
                    { 0x038F, 0x03C9 }, { 0x0390, 0x03B9 }, { 0x03AA, 0x03B9 }, { 0x03AB, 0x03C5 }, { 0x03AC, 0x03B1 }, { 0x03AD, 0x03B5 },
                    { 0x03AE, 0x03B7 }, { 0x03AF, 0x03B9 }, { 0x03B0, 0x03C5 }, { 0x03C2, 0x03C3 }, { 0x03CA, 0x03B9 }, { 0x03CB, 0x03C5 },
                    { 0x03CC, 0x03BF } } };
                const auto known = std::ranges::find( kGreek, character, &std::pair<char32_t, char32_t>::first );

                letters += known != kGreek.end() ? known->second : character == 0x03CD ? char32_t{ 0x03C5 } : character == 0x03CE ? char32_t{ 0x03C9 }
                    : within( character, 0x0391, 0x03A9 ) ? character + 0x20 : character;
            }
            else if ( within( character, 0x0410, 0x042F ) )
            {
                letters += character + 0x20;
            }
            else if ( within( character, 0x0400, 0x040F ) )
            {
                letters += character + 0x50;
            }
            else
            {
                letters += character;
            }
        }

        std::vector<Token> tokensOf( std::string_view text )
        {
            std::vector<Token> tokens;
            Token word;
            bool after_apostrophe = false;

            const auto finish = [&]
                {
                    // What an apostrophe leaves of *Todd's* or *don't* is no word.
                    if ( !word.letters.empty() && !( after_apostrophe && word.letters.size() == 1 ) )
                    {
                        tokens.push_back( std::move( word ) );
                    }

                    word = {};
                };

            for ( std::size_t at = 0; at < text.size(); )
            {
                const std::size_t begin = at;
                const char32_t character = nextCharacter( text, at );

                if ( isSpaceless( character ) )
                {
                    finish();
                    tokens.push_back( { std::u32string( 1, character ), begin, at, true } );
                    after_apostrophe = false;

                    continue;
                }

                if ( isAccent( character ) && !word.letters.empty() )
                {
                    word.end = at;

                    continue;
                }

                if ( !isLetter( character ) || isAccent( character ) )
                {
                    const bool joined = !word.letters.empty() && ( character == U'\'' || character == 0x2019 );
                    finish();
                    after_apostrophe = joined;

                    continue;
                }

                if ( word.letters.empty() )
                {
                    word.begin = begin;
                }

                addFolded( word.letters, character );
                word.end = at;
            }

            finish();

            return tokens;
        }

        bool isNumber( const std::u32string& letters )
        {
            return std::ranges::all_of( letters, isDigit );
        }

        /// Whether @p held is another form of @p sought, which are not the same.
        bool isFormOf( const std::u32string& held, const std::u32string& sought )
        {
            if ( sought.size() < kShortestWithForms || isNumber( sought ) || isNumber( held ) )
            {
                return false;
            }

            if ( held.starts_with( sought ) )
            {
                return true;
            }

            if ( !sought.starts_with( held ) )
            {
                return false;
            }

            const std::size_t ending = sought.size() - held.size();

            return ( held.size() >= kShortestStem && ending <= kLongestEnding ) || ( held.size() == kShortestStem - 1 && ending == 1 );
        }

        /// Whether the run @p sought of writing with no spaces stands at @p at.
        bool runStandsAt( const std::vector<Token>& tokens, std::size_t at, const std::u32string& sought )
        {
            if ( at + sought.size() > tokens.size() )
            {
                return false;
            }

            for ( std::size_t index = 0; index < sought.size(); ++index )
            {
                const Token& token = tokens[ at + index ];

                if ( !token.spaceless || token.letters.front() != sought[ index ] || ( index > 0 && token.begin != tokens[ at + index - 1 ].end ) )
                {
                    return false;
                }
            }

            return true;
        }
    }

    SoughtWords::SoughtWords( std::string_view words )
    {
        const std::vector<Token> tokens = tokensOf( words );

        const auto take = [&]( bool common_too )
            {
                for ( std::size_t at = 0; at < tokens.size() && folded_.size() < kMost; )
                {
                    std::size_t end = at + 1;
                    std::u32string letters = tokens[ at ].letters;

                    while ( tokens[ at ].spaceless && end < tokens.size() && tokens[ end ].spaceless && tokens[ end ].begin == tokens[ end - 1 ].end )
                    {
                        letters += tokens[ end++ ].letters;
                    }

                    const std::string_view typed = words.substr( tokens[ at ].begin, tokens[ end - 1 ].end - tokens[ at ].begin );
                    const bool common = std::ranges::any_of( kCommonWords, [&letters]( std::string_view word )
                        {
                            return std::ranges::equal( word, letters, []( char left, char32_t right ) { return static_cast<char32_t>( left ) == right; } );
                        } );

                    if ( ( common_too || !common ) && !std::ranges::contains( folded_, letters ) )
                    {
                        typed_.emplace_back( typed );
                        folded_.push_back( std::move( letters ) );
                    }

                    at = end;
                }
            };

        take( false );

        if ( folded_.empty() )
        {
            take( true );
        }
    }

    WordsFound SoughtWords::in( std::string_view text ) const
    {
        WordsFound found;
        found.forms.resize( folded_.size() );

        const std::vector<Token> tokens = tokensOf( text );
        std::size_t first_form = std::string::npos;

        for ( std::size_t at = 0; at < tokens.size(); ++at )
        {
            const Token& token = tokens[ at ];

            for ( std::size_t index = 0; index < folded_.size(); ++index )
            {
                const std::u32string& sought = folded_[ index ];
                const std::uint32_t bit = 1u << index;

                if ( token.spaceless ? runStandsAt( tokens, at, sought ) : token.letters == sought )
                {
                    found.as_typed |= bit;
                    found.first = std::min( found.first, token.begin );
                }
                else if ( !token.spaceless && isFormOf( token.letters, sought ) )
                {
                    found.as_form |= bit;
                    first_form = std::min( first_form, token.begin );

                    if ( found.forms[ index ].empty() )
                    {
                        found.forms[ index ] = std::string( text.substr( token.begin, token.end - token.begin ) );
                    }
                }
            }
        }

        found.as_form &= ~found.as_typed;

        if ( found.first == std::string::npos )
        {
            found.first = first_form;
        }

        return found;
    }
}
