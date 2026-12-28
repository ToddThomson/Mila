#include <gtest/gtest.h>
#include <filesystem>
#include <vector>
#include <string>
#include <sstream>
#include <iomanip>

import Mila;

namespace Data::Tokenizers::BpeTokenizer_Gpt2Loader_Tests
{
    using namespace Mila::Data;
    namespace fs = std::filesystem;

    // Helper: path to GPT-2 tokenizer under TEST_DATA_DIR (set via CMake target_compile_definitions)
    static fs::path gpt2_tokenizer_path()
    {
        fs::path dataDir = TEST_DATA_DIR;
        return dataDir / "models" / "gpt2" / "gpt2_tokenizer.bin";
    }

    static std::string escape_for_debug( const std::string& s )
    {
        std::ostringstream oss;
        for ( unsigned char c : s ) {
            if ( c == ' ' ) {
                oss << "<sp>";
            }
            else if ( std::isprint( c ) ) {
                oss << c;
            }
            else {
                oss << "\\x" << std::hex << std::setw(2) << std::setfill('0') << static_cast<int>(c)
                    << std::dec << std::setfill(' ');
            }
        }
        return oss.str();
    }

    TEST( BpeTokenizerGpt2, SkipWhenTokenizerMissing )
    {
        auto p = gpt2_tokenizer_path();
        if ( !fs::exists( p ) ) {
            GTEST_SKIP() << "GPT-2 tokenizer binary not present at: " << p.string();
        }

        // If present, just ensure the file is readable
        ASSERT_TRUE( fs::is_regular_file( p ) );
        ASSERT_GT( fs::file_size( p ), 0u );
    }

    TEST( BpeTokenizerGpt2, LoadGpt2_SucceedsAndHasLargeVocab )
    {
        auto p = gpt2_tokenizer_path();
        
        if ( !fs::exists( p ) ) {
            GTEST_SKIP() << "GPT-2 tokenizer binary not present at: " << p.string();
        }

        // Act
        ASSERT_NO_THROW( {
            std::shared_ptr<BpeTokenizer> tokenizer = BpeTokenizer::loadGpt2( p );

            // Basic expectations for GPT-2 style vocabularies: very large (>50k)
            size_t vsz = tokenizer->getVocabSize();
            EXPECT_GT( vsz, 50000u );

            // A few token ids should be valid (beginning and end of range)
            EXPECT_TRUE( tokenizer->isValidToken( static_cast<Mila::Data::TokenId>(0u) ) );
            EXPECT_TRUE( tokenizer->isValidToken( static_cast<Mila::Data::TokenId>(vsz - 1) ) );
        } );
    }

    TEST( BpeTokenizerGpt2, EncodeDecode_SinglePrintableToken )
    {
        auto p = gpt2_tokenizer_path();
        if ( !fs::exists( p ) ) {
            GTEST_SKIP() << "GPT-2 tokenizer binary not present at: " << p.string();
        }

        std::shared_ptr<BpeTokenizer> tokenizer = BpeTokenizer::loadGpt2( p );

        std::string piece = "!";
        auto enc = tokenizer->encode( piece );

        // Expect at least one token produced; tokenToString of first id should match piece
        ASSERT_GE( enc.size(), 1u );
        auto firstId = enc.front();
        EXPECT_EQ( tokenizer->tokenToString( firstId ), piece );

        // Decode roundtrip should equal original for byte-level GPT-2 tokenizer
        std::string decoded = tokenizer->decode( enc );
        EXPECT_EQ( decoded, piece );
    }

    TEST( BpeTokenizerGpt2, EncodeDecode_Roundtrip_ShortText )
    {
        auto p = gpt2_tokenizer_path();
        if ( !fs::exists( p ) ) {
            GTEST_SKIP() << "GPT-2 tokenizer binary not present at: " << p.string();
        }

        std::shared_ptr<BpeTokenizer> tokenizer = BpeTokenizer::loadGpt2( p );

        std::string text = "Hello, world!";
        auto enc = tokenizer->encode( text );

        // Ensure encoding produced tokens and all token ids are valid
        ASSERT_FALSE( enc.empty() );
        for ( auto id : enc ) {
            EXPECT_TRUE( tokenizer->isValidToken( id ) );
        }

        // Decode should reconstruct the original text for byte-level BPE
        std::string decoded = tokenizer->decode( enc );
        EXPECT_EQ( decoded, text );
    }

    // Curly quotes, a dash, accents, a fraction, a no-break space, four scripts, an emoji and Arabic digits.
    TEST( BpeTokenizerGpt2, Encode_TextOutsideAscii_MatchesHuggingFaceIds )
    {
        auto p = gpt2_tokenizer_path();

        if ( !fs::exists( p ) )
        {
            GTEST_SKIP() << "GPT-2 tokenizer binary not present at: " << p.string();
        }

        std::shared_ptr<BpeTokenizer> tokenizer = BpeTokenizer::loadGpt2( p );

        const std::string text =
            "She said \342\200\234It\342\200\231s na\303\257ve\342\200\235 \342\200\224 the caf\303\251\342\200\231s 3\302\275\302\240\342\202\254 cr\303\252pe\342\200\246\n"
            "\344\275\240\345\245\275\357\274\214\344\270\226\347\225\214\343\200\202 \320\237\321\200\320\270\320\262\320\265\321\202! \340\244\250\340\244\256\340\244\270\340\245\215\340\244\244\340\245\207 \340\270\252\340\270\247\340\270\261\340\270\252\340\270\224\340\270\265 cafe\314\201 \360\237\221\215\360\237\217\275 \342\206\222 \331\243\331\244\n";
        const std::vector<TokenId> expected = {
            3347, 531, 564, 250, 1026, 447, 247, 82, 41492, 447, 251, 851, 262, 40304, 447, 247,
            82, 513, 23141, 1849, 26391, 1067, 25792, 431, 1399, 198, 19526, 254, 25001, 121, 171, 120,
            234, 10310, 244, 45911, 234, 16764, 12466, 253, 21169, 18849, 38857, 16843, 20375, 0, 28225, 101,
            11976, 106, 11976, 116, 24231, 235, 11976, 97, 24231, 229, 220, 19567, 103, 19567, 100, 19567,
            109, 19567, 103, 19567, 242, 19567, 113, 26725, 136, 223, 50169, 235, 8582, 237, 121, 15168,
            18923, 96, 149, 97, 198 };

        const auto ids = tokenizer->encode( text );

        EXPECT_EQ( ids, expected );
        EXPECT_EQ( tokenizer->decode( ids ), text );
    }

    TEST( BpeTokenizerGpt2, LoadGpt2_InvalidPath_Throws )
    {
        // Use a clearly invalid path and ensure loadGpt2 throws
        fs::path bad = fs::path( "nonexistent" ) / "file" / "gpt2_tokenizer.bin";
        EXPECT_THROW( BpeTokenizer::loadGpt2( bad ), std::runtime_error );
    }

    TEST( BpeTokenizerGpt2, EncodeDecode_Roundtrip_ShortText_Diagnostic )
    {
        auto p = gpt2_tokenizer_path();
        if ( !fs::exists( p ) ) {
            GTEST_SKIP() << "GPT-2 tokenizer binary not present at: " << p.string();
        }

        std::shared_ptr<BpeTokenizer> tokenizer = BpeTokenizer::loadGpt2( p );

        std::string text = "Hello, world!";

        auto enc = tokenizer->encode( text );

        ASSERT_FALSE( enc.empty() );

        for ( auto id : enc ) {
            EXPECT_TRUE( tokenizer->isValidToken( id ) );
        }

        std::string decoded = tokenizer->decode( enc );

        if ( decoded != text ) {
            std::ostringstream msg;

            msg << "Roundtrip mismatch\n";
            msg << "  original      : \"" << text << "\"\n";
            msg << "  original (esc): \"" << escape_for_debug( text ) << "\"\n";
            msg << "  decoded       : \"" << decoded << "\"\n";
            msg << "  decoded (esc) : \"" << escape_for_debug( decoded ) << "\"\n";
            msg << "  token ids (" << enc.size() << "):";
            for ( size_t i = 0; i < enc.size(); ++i ) {
                msg << (i ? "," : "") << enc[i];
            }
            msg << "\n";

            msg << "  tokens:\n";
            for ( size_t i = 0; i < enc.size(); ++i ) {
                auto id = enc[i];
                auto tokstr = tokenizer->tokenToString( id );
                msg << "    [" << i << "] id=" << id << " raw=\"" << tokstr
                    << "\" esc=\"" << escape_for_debug( tokstr ) << "\"\n";
            }

            // Also include raw bytes hex of original to rule out weird characters
            msg << "  original bytes: ";
            for ( unsigned char c : text ) {
                msg << std::hex << std::setw(2) << std::setfill('0') << static_cast<int>(c) << " ";
            }
            msg << std::dec << "\n";

            // Emit the collected diagnostic info as a failure
            FAIL() << msg.str();
        }

        EXPECT_EQ( decoded, text );
    }
}