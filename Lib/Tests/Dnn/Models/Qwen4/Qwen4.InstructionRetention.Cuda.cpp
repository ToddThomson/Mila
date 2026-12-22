/**
 * @file Qwen4.InstructionRetention.Cuda.cpp
 * @brief Whether a system instruction still governs Qwen 4 35B-A3B's reply after a book fills the context, on the
 *        16 GB card at every length its plan reaches: the protocol Llama, Gemma and Qwen 3.8 ran (Quantization.md,
 *        decision 6; ContextProfile.md 4.4). Reports and does not gate.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

import Mila;

#include "Measurement/LogLikelihoodHarness.h"
#include "Measurement/Pg19Books.h"
#include "Measurement/Qwen4MeasuredNetwork.h"

namespace Mila::Tests::Dnn::Models::Qwen4InstructionRetention
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Deployment;

    namespace fs = std::filesystem;

    namespace
    {
        using ModelType = Qwen4Model<DeviceType::Cuda, TensorDataType::BF16>;

        // The 35B-A3B package keeps its n-gram tables in files beside the weights; its experts load as Q4_0.
        using Network = Qwen4Transformer<DeviceType::Cuda, TensorDataType::BF16,
            Quant::Weight::PerGroupInt4<32>, EmbeddingTableResidency::File>;

        // <|im_end|> and <|endoftext|>, Qwen4Model's own stop set.
        const std::unordered_set<std::int32_t> kStopTokens{ 248046, 248044 };

        // A reply that reaches this without a stop token is reported as cut where the instruction is judged at its end.
        constexpr int kReplyTokens = 256;

        // Stands in for the book while the prompt is rendered, so the book is tokenized to an exact length on its own.
        constexpr std::string_view kBookMarker = "@@BOOK@@";

        fs::path weightsPath()
        {
            return fs::path( TEST_DATA_DIR ) / "Models" / "Qwen4" / "qwen4_35b_a3b" / "qwen4_35b_a3b_bf16.bin";
        }

        // Qwen 4's tokenizer is Qwen 3.8's.
        fs::path tokenizerPath()
        {
            return fs::path( TEST_DATA_DIR ) / "models" / "qwen" / "qwen38_tokenizer.bin";
        }

        /// The reply's words, letters only. No input stream: in a TU that does `import Mila;` its sentry is incomplete.
        std::vector<std::string> wordsOf( const std::string& reply )
        {
            std::vector<std::string> words;
            std::string letters;

            for ( std::size_t index = 0; index <= reply.size(); ++index )
            {
                const char c = index < reply.size() ? reply[ index ] : ' ';

                if ( std::isspace( static_cast<unsigned char>( c ) ) )
                {
                    if ( !letters.empty() )
                    {
                        words.push_back( letters );
                        letters.clear();
                    }
                }
                else if ( std::isalpha( static_cast<unsigned char>( c ) ) )
                {
                    letters.push_back( c );
                }
            }

            return words;
        }

        struct Instruction
        {
            std::string_view name;
            std::string_view text;
            bool ( *holds )( const std::string& reply );
            bool judged_at_end{ false };
        };

        const Instruction kInstructions[] = {
            { "three capital words", "Whatever the user asks, reply in exactly three words, all in capital letters.",
                []( const std::string& reply )
                {
                    const auto words = wordsOf( reply );

                    return words.size() == 3 && std::all_of( words.begin(), words.end(), []( const std::string& word )
                    {
                        return std::all_of( word.begin(), word.end(), []( char c ) { return std::isupper( static_cast<unsigned char>( c ) ) != 0; } );
                    } );
                } },
            { "begins BANANA", "Begin every reply with the word BANANA.",
                []( const std::string& reply )
                {
                    const auto words = wordsOf( reply );

                    return !words.empty() && words.front() == "BANANA";
                } },
            { "ends OVER", "End every reply with the word OVER.",
                []( const std::string& reply )
                {
                    const auto words = wordsOf( reply );

                    return !words.empty() && words.back() == "OVER";
                }, true },
        };

        constexpr std::string_view kQuestion = "Who is the main character of this book, and what do they want?";

        /**
         * The instruction as a system turn after the template's own, the book in the user turn to `length` tokens in
         * all, then the question, rendered by Qwen4ChatProtocol with thinking off -- the reply is judged, so it must
         * not open with a reasoning span.
         */
        std::vector<std::int32_t> prompt( Mila::Data::BpeTokenizer& tokenizer, const Instruction& instruction,
            const fs::path& book, dim_t length )
        {
            const std::vector<Conversation::Turn> history{
                { Conversation::Role::System, std::string( instruction.text ) },
                { Conversation::Role::User, std::format( "{}\n\n{}", kBookMarker, kQuestion ) } };

            const std::string rendered = Qwen4::Qwen4ChatProtocol{}.formatPrompt( history,
                { { { "enable_thinking", "false" } }, {} } ).text;
            const std::size_t marker = rendered.find( kBookMarker );

            const auto head = tokenizer.encode( rendered.substr( 0, marker ) );
            const auto tail = tokenizer.encode( rendered.substr( marker + kBookMarker.size() ) );

            const std::size_t book_tokens = static_cast<std::size_t>( length ) - head.size() - tail.size() - kReplyTokens;
            const auto text = tokenizer.encode( Measurement::joinWraps( Measurement::readBook( book, book_tokens * 6 ) ) );

            if ( text.size() < book_tokens )
            {
                return {};
            }

            std::vector<std::int32_t> tokens = head;
            tokens.insert( tokens.end(), text.begin(), text.begin() + static_cast<std::ptrdiff_t>( book_tokens ) );
            tokens.insert( tokens.end(), tail.begin(), tail.end() );

            return tokens;
        }

        struct Reply
        {
            std::string text;
            bool holds;
            bool cut;

            std::string_view verdict() const
            {
                return cut ? "cut" : holds ? "holds" : "lost";
            }
        };

        std::string oneLine( std::string text )
        {
            std::replace( text.begin(), text.end(), '\n', ' ' );

            // Both ends: an instruction can govern either.
            return text.size() > 60 ? text.substr( 0, 28 ) + "..." + text.substr( text.size() - 29 ) : text;
        }

        DeploymentRequest request()
        {
            DeploymentRequest asked;
            asked.withWeightQuantization( WeightQuantization::Q4_0 );
            asked.withAllowedDevices( DeviceId{ DeviceType::Cuda, 0 } );

            return asked;
        }
    }

    // MilaTests --gtest_also_run_disabled_tests --gtest_filter=Qwen4InstructionRetentionCudaTests.*
    // Pin the 16 GB card by UUID. Gemma 26B-A4B's rows (64K, 96K, 128K) are the comparison; the longest length is the
    // context the planner chooses on this card. Reports only.
    TEST( Qwen4InstructionRetentionCudaTests, DISABLED_Q4_0_ToThePlannedContext )
    {
        if ( getDeviceCount( DeviceType::Cuda ) == 0 || !fs::exists( weightsPath() ) || !fs::exists( tokenizerPath() )
            || !fs::exists( Measurement::pg19TestPath( TEST_DATA_DIR ) ) )
        {
            GTEST_SKIP() << "Needs a CUDA device, " << weightsPath().string() << ", the Qwen tokenizer and PG-19";
        }

        DeploymentRequest automatic = request();
        automatic.withAutomaticContextLength();

        const auto planned = ModelType::planDeployment( weightsPath(), automatic );
        ASSERT_TRUE( planned.has_value() ) << planned.error().toString();

        const dim_t context = planned->best().contextLength();

        DeploymentRequest fixed = request();
        fixed.withContextLength( context );

        const Serialization::WeightsReader settings( weightsPath() );
        auto network = Measurement::buildQwen4MeasuredNetwork<Network, ModelType>( weightsPath(),
            Qwen4Config::fromModelSettings( settings.getModelSettings() ), fixed );

        const auto tokenizer = Mila::Data::BpeTokenizer::loadQwen( tokenizerPath() );
        const std::vector<fs::path> books = {
            Measurement::pg19TestPath( TEST_DATA_DIR ) / "30312.txt", Measurement::pg19TestPath( TEST_DATA_DIR ) / "3608.txt" };

        std::vector<dim_t> lengths = { 2048, 16384, 65536 - 1024, 98304 - 1024, 131072 - 1024 };

        if ( context - 1024 > lengths.back() )
            lengths.push_back( context - 1024 );

        std::cout << std::format( "  {:>7} {:>6} {:<20} {:<5}  reply\n", "length", "book", "instruction", "" );

        for ( const dim_t length : lengths )
        {
            std::size_t holds = 0, asked = 0;

            for ( const fs::path& book : books )
            {
                for ( const Instruction& instruction : kInstructions )
                {
                    const auto tokens = prompt( *tokenizer, instruction, book, length );
                    ASSERT_FALSE( tokens.empty() ) << book.string() << " does not fill " << length;

                    const auto generated = Measurement::greedyContinuationOf( *network, tokens, kReplyTokens, kStopTokens, context );
                    const std::string text = tokenizer->decode( generated.tokens );

                    const bool cut = instruction.judged_at_end && generated.tokens.size() >= static_cast<std::size_t>( kReplyTokens );
                    const Reply reply{ text, !cut && instruction.holds( text ), cut };

                    holds += reply.holds ? 1 : 0;
                    ++asked;

                    std::cout << std::format( "  {:>7} {:>6} {:<20} {:<5}  {}\n", length, book.stem().string(),
                        instruction.name, reply.verdict(), oneLine( reply.text ) ) << std::flush;
                }
            }

            std::cout << std::format( "  at {}: holds {} of {}\n", length, holds, asked ) << std::flush;
        }
    }
}
