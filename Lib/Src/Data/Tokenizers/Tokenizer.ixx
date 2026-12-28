
export module Data.Tokenizer;

import std;
export import Data.TextSegment;

namespace Mila::Data
{
    // Factory function - loads any tokenizer type
    //std::unique_ptr<Tokenizer> loadTokenizer( const std::filesystem::path& vocabulary_path );

    // Semantically, Token Ids are unsigned. However, we use int* in my CUDA Encoder kenels
    // For now we 'll use int32_t as the TokenId type
    export using TokenId = std::int32_t;

    export class Tokenizer {
    public:
        virtual ~Tokenizer() = default;

        // Encode text to token IDs
        virtual std::vector<TokenId> encode( const std::string& text ) = 0;

        /**
         * @brief Encode a text whose special tokens are read only in the segments that allow them.
         *
         * A tokenizer without special tokens has nothing to tell apart, and encodes the text whole.
         *
         * @throws std::invalid_argument when the segments do not cover the text exactly.
         */
        virtual std::vector<TokenId> encodeSegments( const std::string& text, std::span<const TextSegment> segments )
        {
            requireCovers( text, segments );

            return encode( text );
        }

        /// Encode text in which a special token spelled out is only its characters.
        std::vector<TokenId> encodeData( const std::string& text )
        {
            const TextSegment whole{ text.size(), false, true };

            return encodeSegments( text, std::span<const TextSegment>( &whole, 1 ) );
        }

        // Decode token IDs back to text
        virtual std::string decode( std::span<const TokenId> tokens ) = 0;

        // Get vocabulary size
        virtual std::size_t getVocabSize() const = 0;

        // Get special token IDs
        virtual std::optional<TokenId> getBosTokenId() const = 0;
        virtual std::optional<TokenId> getEosTokenId() const = 0;
        virtual std::optional<TokenId> getPadTokenId() const = 0;

        // Convert token ID to string (for debugging)
        virtual std::string tokenToString( TokenId tokenId ) const = 0;

        // Check if token ID is valid
        virtual bool isValidToken( TokenId tokenId ) const = 0;

    protected:

        static void requireCovers( const std::string& text, std::span<const TextSegment> segments )
        {
            std::size_t covered = 0;

            for ( const TextSegment& segment : segments )
            {
                if ( segment.length > text.size() - covered )
                {
                    throw std::invalid_argument( std::format(
                        "Tokenizer: the segments run past the {} bytes of their text", text.size() ) );
                }

                covered += segment.length;
            }

            if ( covered != text.size() )
            {
                throw std::invalid_argument( std::format(
                    "Tokenizer: the segments cover {} of the {} bytes of their text", covered, text.size() ) );
            }
        }
    };

    // REVIEW: We want to move to a factory-based design for tokenizers, where the base Tokenizer class
    // is an abstract interface and concrete implementations (e.g., CharTokenizer, BpeTokenizer) are 
    // loaded via factory functions. This allows us to support multiple tokenizer types without changing the public API.

    // Factory function - loads any tokenizer type
    //export std::unique_ptr<Tokenizer> loadTokenizer( const std::filesystem::path& vocabulary_path )
    //{
    //    return CharTokenizer::load( vocabulary_path.string() );
    //}
}