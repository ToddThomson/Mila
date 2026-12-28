/**
 * @file BpePreTokenizer.cpp
 * @brief The scanner behind BpePreTokenizer.
 */

module Data.BpePreTokenizer;

import std;
import Data.BpePreTokenizationMode;
import Data.UnicodeClass;

namespace Mila::Data
{
    namespace
    {
        struct Character
        {
            char32_t code_point;
            std::size_t offset;
            UnicodeClass value;

            bool is( UnicodeClass other ) const noexcept
            {
                return value == other;
            }

            bool isLineBreak() const noexcept
            {
                return code_point == U'\r' || code_point == U'\n';
            }
        };

        /// The characters of a text and one past its end, which holds the text's length and is in no class.
        std::vector<Character> charactersOf( std::string_view text )
        {
            std::vector<Character> characters;
            characters.reserve( text.size() + 1 );

            const auto byteAt = [&]( std::size_t index ) { return static_cast<unsigned char>( text[ index ] ); };

            for ( std::size_t offset = 0; offset < text.size(); )
            {
                const unsigned char first = byteAt( offset );
                const std::size_t length = first < 0x80 ? 1 : first >= 0xC2 && first < 0xE0 ? 2
                    : first >= 0xE0 && first < 0xF0 ? 3 : first >= 0xF0 && first < 0xF5 ? 4 : 0;
                char32_t code_point = length < 2 ? first : first & ( 0x7F >> length );
                bool valid = length > 0 && offset + length <= text.size();

                for ( std::size_t index = 1; valid && index < length; ++index )
                {
                    valid = ( byteAt( offset + index ) & 0xC0 ) == 0x80;
                    code_point = ( code_point << 6 ) | ( byteAt( offset + index ) & 0x3F );
                }

                if ( valid )
                {
                    characters.push_back( { code_point, offset, unicodeClass( code_point ) } );
                    offset += length;
                }
                else
                {
                    characters.push_back( { 0xFFFD, offset, UnicodeClass::Other } );
                    ++offset;
                }
            }

            characters.push_back( { 0, text.size(), UnicodeClass::Other } );

            return characters;
        }

        /// One family's pattern over a text's characters.
        class Scanner
        {
        public:

            Scanner( PreTokenizationMode mode, const std::vector<Character>& characters )
                : characters_( characters ), count_( characters.size() - 1 ), gpt2_( mode == PreTokenizationMode::Gpt2Regex ),
                  marks_are_letters_( mode == PreTokenizationMode::Qwen3Regex ),
                  most_digits_( mode == PreTokenizationMode::Llama3Regex ? 3 : mode == PreTokenizationMode::Qwen3Regex ? 1 : characters.size() )
            {}

            /// Where the pre-token that starts at @p start ends: the first alternative of the pattern that matches there.
            std::size_t endOf( std::size_t start ) const
            {
                if ( const std::size_t end = endOfContraction( start ); end > start )
                {
                    return end;
                }

                const Character& first = characters_[ start ];
                const std::size_t after_space = first.code_point == U' ' ? start + 1 : start;

                // ` ?\p{L}+` in GPT-2; `[^\r\n\p{L}\p{N}]?\p{L}+` in the others, whose prefix may be any other character.
                const bool may_lead = gpt2_ ? after_space > start
                    : !first.isLineBreak() && !first.is( UnicodeClass::Letter ) && !first.is( UnicodeClass::Number );

                if ( may_lead && isLetter( start + 1 ) )
                {
                    return endOfLetters( start + 1 );
                }

                if ( isLetter( start ) )
                {
                    return endOfLetters( start );
                }

                if ( const std::size_t digits = gpt2_ ? after_space : start; isNumber( digits ) )
                {
                    std::size_t end = digits + 1;

                    while ( isNumber( end ) && end - digits < most_digits_ )
                    {
                        ++end;
                    }

                    return end;
                }

                if ( isSymbol( after_space ) )
                {
                    std::size_t end = after_space + 1;

                    while ( isSymbol( end ) )
                    {
                        ++end;
                    }

                    while ( !gpt2_ && end < count_ && characters_[ end ].isLineBreak() )
                    {
                        ++end;
                    }

                    return end;
                }

                return endOfSpace( start );
            }

        private:

            bool isLetter( std::size_t index ) const
            {
                return index < count_ && ( characters_[ index ].is( UnicodeClass::Letter )
                    || ( marks_are_letters_ && characters_[ index ].is( UnicodeClass::Mark ) ) );
            }

            bool isNumber( std::size_t index ) const
            {
                return index < count_ && characters_[ index ].is( UnicodeClass::Number );
            }

            bool isSpace( std::size_t index ) const
            {
                return index < count_ && characters_[ index ].is( UnicodeClass::Space );
            }

            bool isSymbol( std::size_t index ) const
            {
                return index < count_ && !isLetter( index ) && !isNumber( index ) && !isSpace( index );
            }

            std::size_t endOfLetters( std::size_t index ) const
            {
                while ( isLetter( index ) )
                {
                    ++index;
                }

                return index;
            }

            /// `'s|'t|'re|'ve|'m|'ll|'d`, in any case except in GPT-2's pattern; @p start when none is there.
            std::size_t endOfContraction( std::size_t start ) const
            {
                if ( characters_[ start ].code_point != U'\'' || start + 1 >= count_ )
                {
                    return start;
                }

                const char32_t first = letterOf( start + 1 );

                if ( first == U's' || first == U't' || first == U'm' || first == U'd' )
                {
                    return start + 2;
                }

                const char32_t second = start + 2 < count_ ? letterOf( start + 2 ) : 0;
                const bool pair = ( first == U'r' && second == U'e' ) || ( first == U'v' && second == U'e' ) || ( first == U'l' && second == U'l' );

                return pair ? start + 3 : start;
            }

            /// The character as a contraction compares it: in lower case unless the pattern heeds case. The long s folds to an s.
            char32_t letterOf( std::size_t index ) const
            {
                const char32_t code_point = characters_[ index ].code_point;

                if ( gpt2_ )
                {
                    return code_point;
                }

                return code_point >= U'A' && code_point <= U'Z' ? code_point + 32 : code_point == U'\u017F' ? U's' : code_point;
            }

            /// `\s*[\r\n]+` where the pattern has it, then `\s+(?!\S)|\s+`.
            std::size_t endOfSpace( std::size_t start ) const
            {
                std::size_t end = start;
                std::size_t after_line_break = start;

                while ( isSpace( end ) )
                {
                    after_line_break = characters_[ end ].isLineBreak() ? end + 1 : after_line_break;
                    ++end;
                }

                if ( !gpt2_ && after_line_break > start )
                {
                    return after_line_break;
                }

                // The last space of a run belongs to what follows it, unless it is the run or ends the text.
                return end < count_ && end - start > 1 ? end - 1 : end;
            }

            const std::vector<Character>& characters_;
            std::size_t count_;
            bool gpt2_;
            bool marks_are_letters_;
            std::size_t most_digits_;
        };
    }

    BpePreTokenizer::BpePreTokenizer( PreTokenizationMode mode )
        : mode_( mode )
    {
        if ( patternOf( mode ).empty() )
        {
            throw std::invalid_argument( "BpePreTokenizer: the pre-tokenization mode has no split pattern" );
        }
    }

    std::vector<std::string> BpePreTokenizer::split( std::string_view text ) const
    {
        const std::vector<Character> characters = charactersOf( text );
        const Scanner scanner( mode_, characters );
        std::vector<std::string> words;

        for ( std::size_t start = 0; start + 1 < characters.size(); )
        {
            const std::size_t end = scanner.endOf( start );

            words.emplace_back( text.substr( characters[ start ].offset, characters[ end ].offset - characters[ start ].offset ) );
            start = end;
        }

        return words;
    }

    std::string_view BpePreTokenizer::patternOf( PreTokenizationMode mode ) noexcept
    {
        switch ( mode )
        {
            case PreTokenizationMode::Gpt2Regex:
                return GPT2_PRETOKENIZATION_PATTERN;

            case PreTokenizationMode::Llama3Regex:
                return LLAMA3_PRETOKENIZATION_PATTERN;

            case PreTokenizationMode::Qwen3Regex:
                return QWEN3_PRETOKENIZATION_PATTERN;

            default:
                return {};
        }
    }
}
