/**
 * @file BpeTokenizer.ixx
 * @brief Unified BPE tokenizer for GPT-2, Llama 3.x, Mistral, and Gemma model families.
 *
 * Encode pipeline:
 *   1. Special token pre-pass: split input on registered special token strings
 *      (longest-first scan) and emit their IDs directly, bypassing BPE entirely.
 *      GPT-2 vocabularies with no registered special tokens skip this via fast path.
 *   2. Pre-tokenize each plain text segment as the configured split pattern does.
 *   3. Byte-encode each pre-token using the GPT-2 style byte encoder.
 *   4a. BPE path (GPT-2 / trained vocabularies): apply explicit merge rules
 *       greedily, lowest priority index first, the leftmost of equal priority.
 *   4b. Rank path (Llama 3.x, Qwen 4 / TikToken): a pre-token held whole is one token;
 *       otherwise adjacent units merge lowest rank first, a token's rank being its
 *       ID. Used when no merge rules are present.
 *   4c. SentencePiece path (Gemma): space -> U+2581 with no split, so a segment between
 *       special tokens is one pre-token, UTF-8 character initial units with <0xNN> byte
 *       fallback, then the merge rules by rank. Selected when the vocabulary uses
 *       PreTokenizationMode::SentencePiece.
 *   5. Map final tokens to IDs; fall back to 0 on a miss.
 *
 * Decode pipeline:
 *   Concatenate token strings and reverse the byte encoding back to UTF-8.
 */

export module Data.BpeTokenizer;

import std;
import Data.BpeVocabulary;
import Data.BpePreTokenizationMode;
import Data.BpePreTokenizer;
import Data.Tokenizer;
import Data.TokenizerVocabulary;

namespace Mila::Data
{
    using Mila::Data::TokenId;
    using Mila::Data::Tokenizer;

    /**
     * @brief Unified BPE tokenizer targeting GPT-2, Llama 3.x, and Mistral model families.
     *
     * Construct from a pre-built vocabulary or via the convenience factory methods:
     *
     * @code
     * // GPT-2
     * auto tok = BpeTokenizer::loadGpt2( "gpt2_tokenizer.bin" );
     * auto ids = tok->encode( "Hello, world!" );
     *
     * // Llama 3.2
     * auto tok = BpeTokenizer::loadLlama32( "llama32_tokenizer.bin" );
     * auto ids = tok->encode( "<|begin_of_text|>Hello, world!" );
     * @endcode
     *
     * The special token pre-pass is enabled whenever the vocabulary registers at least
     * one special token. For GPT-2, this means "<|endoftext|>" is intercepted before
     * BPE runs; for Llama 3.x, the full set of named and extended tokens is intercepted.
     */
    export class BpeTokenizer : public Tokenizer
    {
    public:

        explicit BpeTokenizer( BpeVocabulary vocab )
            : vocab_( std::move( vocab ) )
        {
            is_sentencepiece_ =
                vocab_.getConfig().getPreTokenizationMode() == PreTokenizationMode::SentencePiece;

            initializePreTokenization();
        }

        // ====================================================================
        // Factory Methods
        // ====================================================================

        /**
         * @brief Load a tokenizer from a Mila binary vocabulary file.
         *
         * @param path Path to a vocabulary file written by BpeVocabulary::save().
         * @return Loaded BpeTokenizer instance.
         * @throws std::runtime_error on I/O or format errors.
         */
        static BpeTokenizer load( const std::filesystem::path& path )
        {
            return BpeTokenizer( BpeVocabulary::load( path ) );
        }

        /**
         * @brief Load a GPT-2 tokenizer from the binary produced by convert_gpt2_tokenizer.py.
         *
         * @param path Path to the GPT-2 tokenizer binary.
         * @return Shared tokenizer instance.
         * @throws std::runtime_error on I/O or format errors.
         */
        static std::shared_ptr<BpeTokenizer> loadGpt2( const std::filesystem::path& path )
        {
            return std::make_shared<BpeTokenizer>( BpeVocabulary::loadGpt2( path ) );
        }

        /**
         * @brief Load a Llama 3.2 tokenizer from the binary produced by convert_llama_tokenizer.py.
         *
         * @param path Path to the Llama 3.2 tokenizer binary.
         * @return Shared tokenizer instance.
         * @throws std::runtime_error on I/O or format errors.
         */
        static std::shared_ptr<BpeTokenizer> loadLlama32( const std::filesystem::path& path )
        {
            return std::make_shared<BpeTokenizer>( BpeVocabulary::loadLlama32( path ) );
        }

        /**
         * @brief Load a Gemma 4 tokenizer from the binary produced by convert_tokenizer.py.
         *
         * Gemma uses SentencePiece BPE: byte_level=false (raw UTF-8 pieces, U+2581
         * for spaces, merged across the marks) with byte fallback.
         *
         * @param path Path to the Gemma tokenizer binary.
         * @return Shared tokenizer instance.
         * @throws std::runtime_error on I/O or format errors.
         */
        static std::shared_ptr<BpeTokenizer> loadGemma( const std::filesystem::path& path )
        {
            return std::make_shared<BpeTokenizer>( BpeVocabulary::loadGemma( path ) );
        }

        /**
         * @brief Load a Qwen 3.x tokenizer from the binary produced by Qwen/convert_tokenizer.py.
         *
         * Qwen uses GPT-2 style byte-level BPE with explicit merge ranks and Qwen's
         * own split pattern -- notably one token per digit.
         *
         * @param path Path to the Qwen tokenizer binary.
         * @return Shared tokenizer instance.
         * @throws std::runtime_error on I/O or format errors.
         */
        static std::shared_ptr<BpeTokenizer> loadQwen( const std::filesystem::path& path )
        {
            return std::make_shared<BpeTokenizer>( BpeVocabulary::loadQwen( path ) );
        }

        /**
         * @brief Load a Qwen 4 tokenizer from the binary produced by Qwen/convert_tokenizer.py.
         *
         * The file is Qwen 3.8's. Qwen 4 encodes with it as tiktoken does: a word the vocabulary holds whole is one token.
         *
         * @param path Path to the Qwen tokenizer binary.
         * @return Shared tokenizer instance.
         * @throws std::runtime_error on I/O or format errors.
         */
        static std::shared_ptr<BpeTokenizer> loadQwen4( const std::filesystem::path& path )
        {
            return std::make_shared<BpeTokenizer>( BpeVocabulary::loadQwen4( path ) );
        }

        /**
         * @brief Load a Mistral tokenizer.
         *
         * @note Not yet implemented. Provide a Mila binary produced by save() as a workaround.
         * @throws std::runtime_error always.
         */
        static std::shared_ptr<BpeTokenizer> loadMistral(
            const std::filesystem::path& vocab_path,
            const std::filesystem::path& merges_path )
        {
            return std::make_shared<BpeTokenizer>(
                BpeVocabulary::loadMistral( vocab_path, merges_path ) );
        }

        // ====================================================================
        // Tokenizer Interface
        // ====================================================================

        /**
         * @brief Encode text to a sequence of token IDs.
         *
         * Performs the special token pre-pass first when the vocabulary has registered
         * special tokens. Plain text segments between special tokens are processed
         * through the standard pre-tokenization and BPE merge pipeline.
         *
         * @param text Input text (UTF-8).
         * @return Sequence of token IDs.
         */
        std::vector<TokenId> encode( const std::string& text ) override
        {
            const TextSegment whole{ text.size(), true, true };

            return encodeSegments( text, std::span<const TextSegment>( &whole, 1 ) );
        }

        /**
         * @brief Encode text whose special tokens are read only in the segments that allow them.
         *
         * The plain text between two special tokens is pre-tokenized and merged as one run, across the segments joined
         * to each other, so joined segments give the ids of the whole text except where one that is data spells out a
         * special token. A segment not joined to the one before it starts a run of its own.
         */
        std::vector<TokenId> encodeSegments( const std::string& text, std::span<const TextSegment> segments ) override
        {
            requireCovers( text, segments );

            std::vector<TokenId> out;
            std::size_t run_begin = 0;
            std::size_t segment_begin = 0;

            const auto encodeRunTo = [&]( std::size_t end )
                {
                    encodeSegment( text.substr( run_begin, end - run_begin ), out );
                    run_begin = end;
                };

            for ( const TextSegment& segment : segments )
            {
                const std::size_t segment_end = segment_begin + segment.length;

                if ( !segment.joined )
                {
                    encodeRunTo( segment_begin );
                }

                if ( segment.special_tokens )
                {
                    forEachSpecialToken( std::string_view( text ).substr( segment_begin, segment.length ),
                        [&]( std::size_t position, std::size_t length, TokenId id )
                        {
                            encodeRunTo( segment_begin + position );
                            out.push_back( id );
                            run_begin += length;
                        } );
                }

                segment_begin = segment_end;
            }

            encodeRunTo( text.size() );

            return out;
        }

        /**
         * @brief Decode a sequence of token IDs back to a UTF-8 string.
         *
         * Each token string is byte-decoded using the GPT-2 style byte mapping.
         * IDs with no vocabulary entry emit a '?' placeholder.
         *
         * @param tokens Sequence of token IDs.
         * @return Decoded UTF-8 string.
         */
        std::string decode( std::span<const TokenId> tokens ) override
        {
            std::string out;
            out.reserve( tokens.size() * 4 );

            for ( TokenId id : tokens )
            {
                auto tok_opt = vocab_.idToToken( id );

                if ( tok_opt )
                {
                    decodeToken( *tok_opt, out );
                }
                else
                {
                    out.push_back( '?' );
                }
            }

            return out;
        }

        std::size_t getVocabSize() const override
        {
            return vocab_.getSize();
        }

        std::optional<TokenId> getBosTokenId() const override
        {
            const auto& st = vocab_.getConfig().getSpecialTokens();

            if ( !st.use_bos )
            {
                return std::nullopt;
            }

            return vocab_.getSpecialTokenId( st.bos_token );
        }

        std::optional<TokenId> getEosTokenId() const override
        {
            const auto& st = vocab_.getConfig().getSpecialTokens();

            if ( !st.use_eos )
            {
                return std::nullopt;
            }

            return vocab_.getSpecialTokenId( st.eos_token );
        }

        std::optional<TokenId> getPadTokenId() const override
        {
            const auto& st = vocab_.getConfig().getSpecialTokens();

            if ( !st.use_pad )
            {
                return std::nullopt;
            }

            return vocab_.getSpecialTokenId( st.pad_token );
        }

        std::string tokenToString( TokenId tokenId ) const override
        {
            auto tok = vocab_.idToToken( tokenId );
            return tok ? *tok : std::string{};
        }

        bool isValidToken( TokenId tokenId ) const override
        {
            return static_cast<bool>(vocab_.idToToken( tokenId ));
        }

        const BpeVocabulary& getVocab() const
        {
            return vocab_;
        }

    private:

        BpeVocabulary              vocab_;
        std::optional<BpePreTokenizer> pre_tokenizer_;

        /// For a pattern of the caller's own; a family's is pre_tokenizer_'s.
        std::optional<std::regex>  pre_tokenization_regex_;
        bool                       is_sentencepiece_ = false;

        // ====================================================================
        // Initialization
        // ====================================================================

        /**
         * @brief Choose how plain text is split, from the vocabulary config.
         *
         * A family's own pattern is split by BpePreTokenizer. Any other is compiled as a std::regex, which has no
         * Unicode classes.
         *
         * @throws std::runtime_error for a pattern std::regex cannot compile.
         */
        void initializePreTokenization()
        {
            // SentencePiece does not pre-tokenize with a regex; the Metaspace split
            // is handled directly in preTokenize().
            if ( is_sentencepiece_ )
            {
                return;
            }

            const auto& pattern = vocab_.getConfig().getPreTokenizationPattern();
            const auto mode = vocab_.getConfig().getPreTokenizationMode();

            if ( pattern.empty() )
            {
                return;
            }

            if ( pattern == BpePreTokenizer::patternOf( mode ) )
            {
                pre_tokenizer_.emplace( mode );
                return;
            }

            try
            {
                pre_tokenization_regex_ = std::regex( pattern, std::regex::ECMAScript );
            } catch ( const std::regex_error& error )
            {
                throw std::runtime_error( std::format(
                    "BpeTokenizer: the pre-tokenization pattern does not compile ({}): {}", error.what(), pattern ) );
            }
        }

        // ====================================================================
        // Encode Helpers
        // ====================================================================

        /**
         * @brief Call @p found with the position, length and id of each special token in the text, in order.
         *
         * Of two that start at one place, the longer.
         */
        template<typename TFound>
        void forEachSpecialToken( std::string_view text, const TFound& found ) const
        {
            const auto& special_list = vocab_.getSpecialTokenList();

            // Where each special token next occurs at or after `position`, searched for again only once `position` has
            // passed it: searching every token at every boundary rescans the rest of a long prompt once per token it
            // never contains.
            std::vector<std::size_t> next_found( special_list.size() );

            for ( std::size_t k = 0; k < special_list.size(); ++k )
            {
                next_found[ k ] = text.find( special_list[ k ].first );
            }

            std::size_t position = 0;

            while ( position < text.size() )
            {
                std::size_t nearest = std::string_view::npos;
                std::size_t match = 0;

                for ( std::size_t k = 0; k < special_list.size(); ++k )
                {
                    if ( next_found[ k ] != std::string_view::npos && next_found[ k ] < position )
                    {
                        next_found[ k ] = text.find( special_list[ k ].first, position );
                    }

                    // The list is longest-first, so the first found at a place is the match there.
                    if ( next_found[ k ] < nearest )
                    {
                        nearest = next_found[ k ];
                        match = k;
                    }
                }

                if ( nearest == std::string_view::npos )
                {
                    return;
                }

                const auto& [ token, id ] = special_list[ match ];
                found( nearest, token.size(), id );
                position = nearest + token.size();
            }
        }

        /**
         * @brief Encode a plain text segment (guaranteed to contain no special tokens).
         *
         * Dispatches to the BPE merge path when explicit merge rules are present,
         * or to the rank path for TikToken-style vocabularies (Llama 3.x, Qwen 4).
         *
         * @param text Plain text segment.
         * @param out  Accumulator for output token IDs.
         */
        void encodeSegment( const std::string& text, std::vector<TokenId>& out )
        {
            if ( text.empty() )
            {
                return;
            }

            const std::vector<std::string> words = preTokenize( text );

            if ( is_sentencepiece_ )
            {
                encodeSegmentSentencePiece( words, out );
            }
            else if ( vocab_.getMergeRules().empty() )
            {
                encodeSegmentByRank( words, out );
            }
            else
            {
                encodeSegmentBpe( words, out );
            }
        }

        /**
         * @brief TikToken encode (Llama 3.x, Qwen 4): a pre-token the vocabulary holds whole is one token; otherwise
         *        adjacent units merge by rank, where a token's rank is its id.
         *
         * This is tiktoken's byte-pair merge, and what HuggingFace's `ignore_merges` tokenizer computes from
         * the merge list the ranks were written out as. Falls back to ID 0 for an unrecognised unit.
         *
         * @param words Pre-tokenized segments.
         * @param out   Accumulator for output token IDs.
         */
        void encodeSegmentByRank( const std::vector<std::string>& words, std::vector<TokenId>& out )
        {
            for ( const auto& word : words )
            {
                std::vector<std::string> units;
                units.reserve( word.size() );

                if ( vocab_.isByteLevel() )
                {
                    const auto& byte_encoder = BpeVocabulary::getByteEncoder();

                    for ( unsigned char byte : word )
                    {
                        units.push_back( byte_encoder.at( byte ) );
                    }
                }
                else
                {
                    for ( char c : word )
                    {
                        units.push_back( std::string( 1, c ) );
                    }
                }

                std::string whole;

                for ( const auto& unit : units )
                {
                    whole += unit;
                }

                if ( auto id = vocab_.tokenToId( whole ) )
                {
                    out.push_back( *id );
                    continue;
                }

                applyMerges( units, [this]( const std::string& left, const std::string& right )
                    { return vocab_.tokenToId( left + right ); } );

                for ( const auto& unit : units )
                {
                    auto id = vocab_.tokenToId( unit );
                    out.push_back( id ? *id : 0 );
                }
            }
        }

        /**
         * @brief BPE merge encode for GPT-2 style vocabularies.
         *
         * Byte-encodes each pre-token then applies explicit merge rules greedily
         * (lowest priority index first) until no more merges are possible.
         *
         * @param words Pre-tokenized segments.
         * @param out   Accumulator for output token IDs.
         */
        void encodeSegmentBpe( const std::vector<std::string>& words, std::vector<TokenId>& out )
        {
            for ( const auto& word : words )
            {
                std::vector<std::string> tokens;
                tokens.reserve( word.size() );

                if ( vocab_.isByteLevel() )
                {
                    const auto& byte_encoder = BpeVocabulary::getByteEncoder();

                    for ( unsigned char byte : word )
                    {
                        tokens.push_back( byte_encoder.at( byte ) );
                    }
                }
                else
                {
                    for ( char c : word )
                    {
                        tokens.push_back( std::string( 1, c ) );
                    }
                }

                applyMerges( tokens, [this]( const std::string& left, const std::string& right )
                    { return vocab_.getMergePriority( left, right ); } );

                for ( const auto& token : tokens )
                {
                    auto id = vocab_.tokenToId( token );
                    out.push_back( id ? *id : 0 );
                }
            }
        }

        /**
         * @brief Greedily merge a unit sequence, lowest priority first and, among equal
         *        priorities, leftmost first -- HuggingFace's BPE order, and tiktoken's.
         *
         * Shared by the three encode paths, which differ in the initial units and in what a
         * pair's priority is. Candidate pairs wait in a priority queue and the units in a
         * linked list, so a long pre-token -- a Gemma segment, a page of Chinese without
         * punctuation -- merges in O(n log n) rather than one rescan per merge.
         *
         * @param tokens     In/out unit sequence; merged in place until no pair has a priority.
         * @param priorityOf The priority of merging two adjacent units, or an empty optional when they do not merge.
         */
        template<typename TPriority>
        void applyMerges( std::vector<std::string>& tokens, const TPriority& priorityOf )
        {
            if ( tokens.size() < 2 )
            {
                return;
            }

            constexpr std::size_t kNone = std::numeric_limits<std::size_t>::max();
            const std::size_t count = tokens.size();

            std::vector<std::size_t> next( count );
            std::vector<std::size_t> previous( count );
            std::vector<bool> alive( count, true );

            for ( std::size_t i = 0; i < count; ++i )
            {
                next[ i ] = i + 1 < count ? i + 1 : kNone;
                previous[ i ] = i > 0 ? i - 1 : kNone;
            }

            // (priority, left unit's original index): positions keep their order, so the smallest index of a
            // priority is its leftmost pair.
            using Candidate = std::pair<std::size_t, std::size_t>;
            std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> queue;

            auto enqueue = [&]( std::size_t left )
                {
                    if ( left == kNone || next[ left ] == kNone )
                    {
                        return;
                    }

                    if ( const auto priority = priorityOf( tokens[ left ], tokens[ next[ left ] ] ) )
                    {
                        queue.emplace( static_cast<std::size_t>( *priority ), left );
                    }
                };

            for ( std::size_t i = 0; i < count; ++i )
            {
                enqueue( i );
            }

            while ( !queue.empty() )
            {
                const auto [priority, left] = queue.top();
                queue.pop();

                const std::size_t right = next[ left ];

                if ( !alive[ left ] || right == kNone )
                {
                    continue;
                }

                // A priority names one merged unit, so a candidate whose pair no longer makes it is stale.
                const auto current = priorityOf( tokens[ left ], tokens[ right ] );

                if ( !current || static_cast<std::size_t>( *current ) != priority )
                {
                    continue;
                }

                tokens[ left ] += tokens[ right ];
                tokens[ right ].clear();
                alive[ right ] = false;

                next[ left ] = next[ right ];

                if ( next[ right ] != kNone )
                {
                    previous[ next[ right ] ] = left;
                }

                enqueue( previous[ left ] );
                enqueue( left );
            }

            // Unit 0 is never merged away: a merge removes the right unit of its pair.
            std::vector<std::string> merged;

            for ( std::size_t i = 0; i != kNone; i = next[ i ] )
            {
                merged.push_back( std::move( tokens[ i ] ) );
            }

            tokens = std::move( merged );
        }

        /**
         * @brief SentencePiece BPE encode (Gemma).
         *
         * Initial units are UTF-8 *characters* (not bytes): a character that is a
         * vocabulary piece is used directly; an unknown character decomposes to its
         * SentencePiece byte-fallback pieces (<0xNN> per byte). The shared merge
         * loop then builds up the final pieces by rank.
         *
         * @param words Pre-tokens from preTokenizeSentencePiece (one per segment).
         * @param out   Accumulator for output token IDs.
         */
        void encodeSegmentSentencePiece( const std::vector<std::string>& words, std::vector<TokenId>& out )
        {
            for ( const auto& word : words )
            {
                std::vector<std::string> tokens;
                tokens.reserve( word.size() );

                std::size_t i = 0;

                while ( i < word.size() )
                {
                    const std::size_t char_len = utf8CharLength( static_cast<unsigned char>( word[ i ] ) );
                    const std::string ch = word.substr( i, char_len );

                    if ( vocab_.containsToken( ch ) )
                    {
                        tokens.push_back( ch );
                    }
                    else
                    {
                        // Byte fallback: emit one <0xNN> piece per raw byte.
                        for ( std::size_t b = 0; b < char_len && (i + b) < word.size(); ++b )
                        {
                            tokens.push_back( byteFallbackToken( static_cast<unsigned char>( word[ i + b ] ) ) );
                        }
                    }

                    i += char_len;
                }

                applyMerges( tokens, [this]( const std::string& left, const std::string& right )
                    { return vocab_.getMergePriority( left, right ); } );

                for ( const auto& token : tokens )
                {
                    auto id = vocab_.tokenToId( token );
                    out.push_back( id ? *id : 0 );
                }
            }
        }

        /**
         * @brief SentencePiece byte-fallback piece for a raw byte, e.g. 0x0A -> "<0x0A>".
         */
        static std::string byteFallbackToken( unsigned char byte )
        {
            static const char* hex = "0123456789ABCDEF";
            std::string token = "<0x";
            token.push_back( hex[ (byte >> 4) & 0xF ] );
            token.push_back( hex[ byte & 0xF ] );
            token.push_back( '>' );
            return token;
        }
        /**
         * @brief Split text into pre-tokens as the configured pattern does.
         *
         * Returns the entire text as a single element when no pattern is configured
         * (e.g., vocabularies built with PreTokenizationMode::None).
         *
         * @param text Input text segment.
         * @return Vector of pre-token strings.
         */
        std::vector<std::string> preTokenize( const std::string& text )
        {
            if ( is_sentencepiece_ )
            {
                return preTokenizeSentencePiece( text );
            }

            if ( pre_tokenizer_ )
            {
                return pre_tokenizer_->split( text );
            }

            if ( !pre_tokenization_regex_ )
            {
                return { text };
            }

            std::vector<std::string> words;
            std::sregex_iterator it( text.begin(), text.end(), *pre_tokenization_regex_ );
            std::sregex_iterator end;

            for ( ; it != end; ++it )
            {
                words.push_back( it->str() );
            }

            return words.empty() ? std::vector<std::string>{ text } : words;
        }

        /**
         * @brief SentencePiece pre-tokenization (Gemma): the whole segment as one pre-token.
         *
         * Replaces ASCII spaces with the metaspace mark U+2581 ('lower one eighth
         * block') and does not split, which is what Gemma 4's tokenizer.json computes:
         * its normalizer makes the replacement, and its split on ' ' then has nothing
         * to match. Merges therefore cross the marks, so a run of spaces -- code's
         * indentation -- becomes one piece (four spaces are id 140) where a split
         * before every mark would give one piece per space. No leading mark is
         * prepended (Gemma's tokenizer adds no prefix space: "The capital" ->
         * ["The", "_capital"]).
         *
         * @param text Plain text segment (no special tokens).
         * @return One pre-token, the segment with its spaces marked.
         */
        std::vector<std::string> preTokenizeSentencePiece( const std::string& text ) const
        {
            static const std::string MARK = "\xE2\x96\x81";  // U+2581

            std::string marked;
            marked.reserve( text.size() );

            for ( char c : text )
            {
                if ( c == ' ' )
                {
                    marked += MARK;
                }
                else
                {
                    marked.push_back( c );
                }
            }

            return { std::move( marked ) };
        }

        /**
         * @brief Reverse byte-encode a single token string and append to @p out.
         *
         * For byte-level vocabularies each UTF-8 character in the token string maps
         * back to one raw byte via the GPT-2 byte decoder. Characters without a
         * decoder entry emit '?'.
         *
         * @param token Token string from the vocabulary.
         * @param out   Output UTF-8 string to append to.
         */
        void decodeToken( const std::string& token, std::string& out )
        {
            if ( is_sentencepiece_ )
            {
                decodeTokenSentencePiece( token, out );
                return;
            }

            if ( !vocab_.isByteLevel() )
            {
                out.append( token );
                return;
            }

            const auto& byte_decoder = BpeVocabulary::getByteDecoder();
            std::size_t i = 0;

            while ( i < token.size() )
            {
                const std::size_t char_len = utf8CharLength( static_cast<unsigned char>( token[ i ] ) );
                const std::string utf8_char = token.substr( i, char_len );
                const auto it = byte_decoder.find( utf8_char );

                out.push_back( it != byte_decoder.end()
                    ? static_cast<char>( it->second )
                    : '?' );

                i += char_len;
            }
        }

        /**
         * @brief Decode a SentencePiece piece: U+2581 -> space, <0xNN> -> raw byte.
         *
         * Other characters are appended verbatim. Multi-byte characters that were
         * byte-fallback-encoded come back as consecutive <0xNN> pieces whose raw
         * bytes reassemble into the original UTF-8 sequence.
         */
        void decodeTokenSentencePiece( const std::string& token, std::string& out )
        {
            // Byte-fallback piece "<0xNN>" -> the raw byte.
            if ( token.size() == 6 && token.compare( 0, 3, "<0x" ) == 0 && token[ 5 ] == '>' )
            {
                const int hi = hexValue( token[ 3 ] );
                const int lo = hexValue( token[ 4 ] );

                if ( hi >= 0 && lo >= 0 )
                {
                    out.push_back( static_cast<char>( (hi << 4) | lo ) );
                    return;
                }
            }

            static const std::string MARK = "\xE2\x96\x81";  // U+2581
            std::size_t i = 0;

            while ( i < token.size() )
            {
                if ( token.compare( i, MARK.size(), MARK ) == 0 )
                {
                    out.push_back( ' ' );
                    i += MARK.size();
                }
                else
                {
                    out.push_back( token[ i ] );
                    ++i;
                }
            }
        }

        static int hexValue( char c )
        {
            if ( c >= '0' && c <= '9' ) return c - '0';
            if ( c >= 'A' && c <= 'F' ) return c - 'A' + 10;
            if ( c >= 'a' && c <= 'f' ) return c - 'a' + 10;
            return -1;
        }

        static std::size_t utf8CharLength( unsigned char first_byte )
        {
            if ( (first_byte & 0x80) == 0x00 ) return 1;
            if ( (first_byte & 0xE0) == 0xC0 ) return 2;
            if ( (first_byte & 0xF0) == 0xE0 ) return 3;
            if ( (first_byte & 0xF8) == 0xF0 ) return 4;
            return 1;
        }
    };
}
