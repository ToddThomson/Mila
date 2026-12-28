/**
 * @file BpePreTokenizer.cpp
 * @brief The split patterns' scanner against HuggingFace's: the same pre-tokens for text outside ASCII.
 *
 * The expected pieces are what HuggingFace `tokenizers` 0.22.2 splits each text into by the pattern itself.
 */

#include <gtest/gtest.h>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

import Mila;

namespace Mila::Data::Tests
{
    struct SplitCase
    {
        const char* what;
        std::string text;
        std::vector<std::string> gpt2;
        std::vector<std::string> llama3;
        std::vector<std::string> qwen3;
    };

    static const std::vector<SplitCase>& splitCases()
    {
        static const std::vector<SplitCase> cases = {
            {
                "Curly quotes, a dash, accents, a fraction, a no-break space, Chinese, Russian, Hindi, Thai, an emoji, Arabic digits.",
                "She said \342\200\234It\342\200\231s na\303\257ve\342\200\235 \342\200\224 the caf\303\251\342\200\231s 3\302\275\302\240\342\202\254 cr\303\252pe\342\200\246\n\344\275\240\345\245\275\357\274\214\344\270\226\347\225\214\343\200\202 \320\237\321\200\320\270\320\262\320\265\321\202! \340\244\250\340\244\256\340\244\270\340\245\215\340\244\244\340\245\207 \340\270\252\340\270\247\340\270\261\340\270\252\340\270\224\340\270\265 cafe\314\201 \360\237\221\215\360\237\217\275 \342\206\222 \331\243\331\244\n",
                {
                    "She", " said", " \342\200\234", "It", "\342\200\231", "s", " na\303\257ve", "\342\200\235",
                    " \342\200\224", " the", " caf\303\251", "\342\200\231", "s", " 3\302\275", "\302\240", "\342\202\254",
                    " cr\303\252pe", "\342\200\246", "\n", "\344\275\240\345\245\275", "\357\274\214",
                    "\344\270\226\347\225\214", "\343\200\202", " \320\237\321\200\320\270\320\262\320\265\321\202", "!",
                    " \340\244\250\340\244\256\340\244\270", "\340\245\215", "\340\244\244", "\340\245\207",
                    " \340\270\252\340\270\247", "\340\270\261", "\340\270\252\340\270\224", "\340\270\265", " cafe",
                    "\314\201", " \360\237\221\215\360\237\217\275", " \342\206\222", " \331\243\331\244", "\n"
                },
                {
                    "She", " said", " \342\200\234", "It", "\342\200\231s", " na\303\257ve", "\342\200\235",
                    " \342\200\224", " the", " caf\303\251", "\342\200\231s", " ", "3\302\275", "\302\240", "\342\202\254",
                    " cr\303\252pe", "\342\200\246\n", "\344\275\240\345\245\275", "\357\274\214\344\270\226\347\225\214",
                    "\343\200\202", " \320\237\321\200\320\270\320\262\320\265\321\202", "!",
                    " \340\244\250\340\244\256\340\244\270", "\340\245\215\340\244\244", "\340\245\207",
                    " \340\270\252\340\270\247", "\340\270\261\340\270\252\340\270\224", "\340\270\265", " cafe",
                    "\314\201", " \360\237\221\215\360\237\217\275", " \342\206\222", " ", "\331\243\331\244", "\n"
                },
                {
                    "She", " said", " \342\200\234", "It", "\342\200\231s", " na\303\257ve", "\342\200\235",
                    " \342\200\224", " the", " caf\303\251", "\342\200\231s", " ", "3", "\302\275", "\302\240",
                    "\342\202\254", " cr\303\252pe", "\342\200\246\n", "\344\275\240\345\245\275",
                    "\357\274\214\344\270\226\347\225\214", "\343\200\202",
                    " \320\237\321\200\320\270\320\262\320\265\321\202", "!",
                    " \340\244\250\340\244\256\340\244\270\340\245\215\340\244\244\340\245\207",
                    " \340\270\252\340\270\247\340\270\261\340\270\252\340\270\224\340\270\265", " cafe\314\201",
                    " \360\237\221\215\360\237\217\275", " \342\206\222", " ", "\331\243", "\331\244", "\n"
                }
            },
            {
                "A contraction in either case; the long s folds to an s.",
                "it's IT'S we'LL they'Re '\305\277o I'd",
                {
                    "it", "'s", " IT", "'", "S", " we", "'", "LL", " they", "'", "Re", " '", "\305\277o", " I", "'d"
                },
                {
                    "it", "'s", " IT", "'S", " we", "'LL", " they", "'Re", " '", "\305\277o", " I", "'d"
                },
                {
                    "it", "'s", " IT", "'S", " we", "'LL", " they", "'Re", " '", "\305\277o", " I", "'d"
                }
            },
            {
                "Unicode's spaces and line breaks.",
                "a\343\200\200\343\200\200b  \342\200\203c\342\200\250d \n\302\240 \nx  ",
                {
                    "a", "\343\200\200", "\343\200\200", "b", "  ", "\342\200\203", "c", "\342\200\250", "d",
                    " \n\302\240 ", "\n", "x", "  "
                },
                {
                    "a", "\343\200\200", "\343\200\200b", "  ", "\342\200\203c", "\342\200\250d", " \n\302\240 \n", "x",
                    "  "
                },
                {
                    "a", "\343\200\200", "\343\200\200b", "  ", "\342\200\203c", "\342\200\250d", " \n\302\240 \n", "x",
                    "  "
                }
            },
            {
                "A mark that starts a word, follows a space, and follows punctuation.",
                "\314\201a \314\201 b!\314\201?",
                {
                    "\314\201", "a", " \314\201", " b", "!\314\201?"
                },
                {
                    "\314\201a", " \314\201", " b", "!\314\201?"
                },
                {
                    "\314\201a", " \314\201", " b", "!\314\201", "?"
                }
            },
            {
                "Numbers of other scripts, and a run of them.",
                "\331\241\331\242\331\243\331\244\302\262 12345 \331\243",
                {
                    "\331\241\331\242\331\243\331\244\302\262", " 12345", " \331\243"
                },
                {
                    "\331\241\331\242\331\243", "\331\244\302\262", " ", "123", "45", " ", "\331\243"
                },
                {
                    "\331\241", "\331\242", "\331\243", "\331\244", "\302\262", " ", "1", "2", "3", "4", "5", " ",
                    "\331\243"
                }
            }
        };

        return cases;
    }

    TEST( BpePreTokenizerTest, TextOutsideAsciiSplitsAsHuggingFaceSplitsIt )
    {
        const BpePreTokenizer gpt2( PreTokenizationMode::Gpt2Regex );
        const BpePreTokenizer llama3( PreTokenizationMode::Llama3Regex );
        const BpePreTokenizer qwen3( PreTokenizationMode::Qwen3Regex );

        for ( const SplitCase& split_case : splitCases() )
        {
            EXPECT_EQ( gpt2.split( split_case.text ), split_case.gpt2 ) << split_case.what;
            EXPECT_EQ( llama3.split( split_case.text ), split_case.llama3 ) << split_case.what;
            EXPECT_EQ( qwen3.split( split_case.text ), split_case.qwen3 ) << split_case.what;
        }
    }

    // No pre-token is lost and none is empty, whatever the bytes: a cut character, a stray continuation byte, a
    // surrogate and a byte UTF-8 never uses.
    TEST( BpePreTokenizerTest, ThePiecesOfAnyBytesAreTheWholeOfThem )
    {
        std::vector<std::string> texts = { "", "\303", "a\342\200", "\200\200b", "\355\240\200", "\377 x", "\360\237\221" };
        std::uint32_t state = 12345;

        for ( int text = 0; text < 200; ++text )
        {
            std::string bytes;

            for ( int index = 0; index < 64; ++index )
            {
                state = state * 1664525u + 1013904223u;
                bytes.push_back( static_cast<char>( state >> 24 ) );
            }

            texts.push_back( bytes );
        }

        for ( const PreTokenizationMode mode : { PreTokenizationMode::Gpt2Regex, PreTokenizationMode::Llama3Regex, PreTokenizationMode::Qwen3Regex } )
        {
            const BpePreTokenizer splitter( mode );

            for ( const std::string& text : texts )
            {
                std::string joined;

                for ( const std::string& piece : splitter.split( text ) )
                {
                    EXPECT_FALSE( piece.empty() );
                    joined += piece;
                }

                EXPECT_EQ( joined, text );
            }
        }
    }

    TEST( BpePreTokenizerTest, AModeWithNoPatternIsRefused )
    {
        EXPECT_THROW( BpePreTokenizer{ PreTokenizationMode::None }, std::invalid_argument );
        EXPECT_THROW( BpePreTokenizer{ PreTokenizationMode::SentencePiece }, std::invalid_argument );
    }

    TEST( UnicodeClassTest, EachClassHoldsItsEdgesAndNotTheirNeighbours )
    {
        EXPECT_EQ( unicodeClass( U'z' ), UnicodeClass::Letter );
        EXPECT_EQ( unicodeClass( U'{' ), UnicodeClass::Other );
        EXPECT_EQ( unicodeClass( 0x4E00 ), UnicodeClass::Letter );
        EXPECT_EQ( unicodeClass( 0x3000 ), UnicodeClass::Space );
        EXPECT_EQ( unicodeClass( 0x3001 ), UnicodeClass::Other );
        EXPECT_EQ( unicodeClass( 0x0300 ), UnicodeClass::Mark );
        EXPECT_EQ( unicodeClass( 0x036F ), UnicodeClass::Mark );
        EXPECT_EQ( unicodeClass( 0x0370 ), UnicodeClass::Letter );
        EXPECT_EQ( unicodeClass( 0x00BD ), UnicodeClass::Number );
        EXPECT_EQ( unicodeClass( 0x200B ), UnicodeClass::Other );
        EXPECT_EQ( unicodeClass( 0x10FFFF ), UnicodeClass::Other );
    }
}
