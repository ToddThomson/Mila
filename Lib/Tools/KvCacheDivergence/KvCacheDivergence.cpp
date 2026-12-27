/**
 * @file KvCacheDivergence.cpp
 * @brief How far an FP8 or NVFP4 KV cache moves Qwen 4 35B-A3B's next-token distribution from a BF16 cache's, by KL
 *        divergence at depth (Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md 9.9).
 *
 * A format is measured before any kernel reads it: the cache stays BF16 and its values are rounded to what the format
 * would hold. After every prefill chunk, and every few decode steps, the network's state is saved to the host, its new
 * rows rounded there, and put back. A row is read at BF16 only until then, by its own chunk or the decode steps just
 * after it. The last arm is the network built with the FP8 cache, its codes read by the kernels.
 */

#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

import Mila;

#include "../Measurement/Qwen4MeasuredNetwork.h"

namespace
{
    namespace fs = std::filesystem;

    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;

    using Clock = std::chrono::steady_clock;

    using Model = Qwen4Model<DeviceType::Cuda, TensorDataType::BF16>;
    using Network = Qwen4Transformer<DeviceType::Cuda, TensorDataType::BF16, Quant::Weight::PerGroupInt4<32>, EmbeddingTableResidency::File>;
    using Fp8CacheNetwork = Qwen4Transformer<DeviceType::Cuda, TensorDataType::BF16, Quant::Weight::PerGroupInt4<32>, EmbeddingTableResidency::File, Quant::KvCache::PerTokenKvFp8<>>;
    using Tokens = Tensor<TensorDataType::INT32, CudaDeviceMemoryResource>;

    enum class Format
    {
        Bf16,
        Fp8,
        Nvfp4,
    };

    struct Arm
    {
        std::string name;
        Format values{ Format::Bf16 };
        Format indexer_keys{ Format::Bf16 };

        /// Prefilled at half the chunk: the same arithmetic in another order, the measurement's own noise.
        bool half_chunk{ false };
    };

    const std::vector<Arm> kArms{
        { "bf16" },
        { "bf16, half chunk", Format::Bf16, Format::Bf16, true },
        { "fp8", Format::Fp8 },
        { "nvfp4", Format::Nvfp4 },
        { "nvfp4, fp8 indexer keys", Format::Nvfp4, Format::Fp8 },
        { "nvfp4, nvfp4 indexer keys", Format::Nvfp4, Format::Nvfp4 },
    };

    struct Options
    {
        fs::path weights;
        fs::path tokenizer;
        fs::path text;
        fs::path output;
        dim_t depth{ 32768 };
        dim_t scored{ 256 };
        dim_t round_every{ 32 };
    };

    void check( cudaError_t status )
    {
        if ( status != cudaSuccess )
            throw std::runtime_error( std::format( "CUDA: {}", cudaGetErrorString( status ) ) );
    }

    /// Runs `body` for 0 .. count-1 across the machine's threads.
    void parallelFor( std::size_t count, const std::function<void( std::size_t )>& body )
    {
        const std::size_t workers = std::min<std::size_t>( std::max( 1u, std::thread::hardware_concurrency() ), std::max<std::size_t>( count, 1 ) );
        std::vector<std::jthread> threads;

        for ( std::size_t worker = 0; worker < workers; ++worker )
        {
            threads.emplace_back( [&, worker]
                {
                    for ( std::size_t i = count * worker / workers; i < count * ( worker + 1 ) / workers; ++i )
                        body( i );
                } );
        }
    }

    // ---- The formats --------------------------------------------------------

    float fromBf16( std::uint16_t bits )
    {
        return std::bit_cast<float>( static_cast<std::uint32_t>( bits ) << 16 );
    }

    /// The nearest BF16 value, ties to even.
    std::uint16_t toBf16( float value )
    {
        const auto bits = std::bit_cast<std::uint32_t>( value );
        const std::uint32_t remainder = bits & 0xFFFFu;
        std::uint32_t high = bits >> 16;

        if ( remainder > 0x8000u || ( remainder == 0x8000u && ( high & 1u ) ) )
            ++high;

        return static_cast<std::uint16_t>( high );
    }

    /// The nearest value of a small float with `mantissa_bits` and the least normal exponent `least_exponent`, ties to
    /// even, saturating at `largest`.
    float roundToFloat( float value, int mantissa_bits, int least_exponent, float largest )
    {
        const float magnitude = std::fabs( value );

        if ( magnitude == 0.0f )
            return 0.0f;

        const int exponent = std::max( std::ilogb( magnitude ), least_exponent );
        const float step = std::ldexp( 1.0f, exponent - mantissa_bits );

        return std::copysign( std::min( std::nearbyint( magnitude / step ) * step, largest ), value );
    }

    constexpr float kLargestFp8 = 448.0f;
    constexpr float kLargestFp4 = 6.0f;

    float roundToFp8( float value ) { return roundToFloat( value, 3, -6, kLargestFp8 ); }

    /// E2M1: 0, 0.5, 1, 1.5, 2, 3, 4, 6.
    float roundToFp4( float value ) { return roundToFloat( value, 1, 0, kLargestFp4 ); }

    float largestOf( std::span<const std::uint16_t> values )
    {
        float largest = 0.0f;

        for ( const std::uint16_t value : values )
            largest = std::max( largest, std::fabs( fromBf16( value ) ) );

        return largest;
    }

    /// One row, a head at one token, as PerTokenKvFp8 holds it: E4M3 codes and one FP32 scale, the largest value / 448.
    void throughFp8( std::span<std::uint16_t> row )
    {
        const float scale = largestOf( row ) / kLargestFp8;

        if ( scale == 0.0f )
            return;

        for ( std::uint16_t& value : row )
            value = toBf16( roundToFp8( fromBf16( value ) / scale ) * scale );
    }

    /**
     * @brief One row as an NVFP4 cache would hold it: E2M1 codes in blocks of 16, an E4M3 scale a block, and one FP32
     *        scale a row that puts the largest block scale at 448. 4.5 bits a value and the row's scale.
     */
    void throughNvfp4( std::span<std::uint16_t> row )
    {
        constexpr std::size_t kBlock = 16;
        const float row_scale = largestOf( row ) / ( kLargestFp4 * kLargestFp8 );

        if ( row_scale == 0.0f )
            return;

        for ( std::size_t first = 0; first < row.size(); first += kBlock )
        {
            const auto block = row.subspan( first, std::min( kBlock, row.size() - first ) );
            const float scale = roundToFp8( largestOf( block ) / kLargestFp4 / row_scale ) * row_scale;

            for ( std::uint16_t& value : block )
                value = scale == 0.0f ? std::uint16_t{ 0 } : toBf16( roundToFp4( fromBf16( value ) / scale ) * scale );
        }
    }

    /// Rows `first` to `rows` of each of `planes` packed planes of BF16 rows of `width` values.
    void roundPlanes( Format format, std::uint16_t* data, std::size_t planes, std::size_t rows, std::size_t first, std::size_t width )
    {
        if ( format == Format::Bf16 || first >= rows )
            return;

        const std::size_t changed = rows - first;

        parallelFor( planes * changed, [&]( std::size_t i )
            {
                const std::span row( data + ( ( i / changed ) * rows + first + i % changed ) * width, width );
                format == Format::Fp8 ? throughFp8( row ) : throughNvfp4( row );
            } );
    }

    /// The formats checked on values whose rounding is known, and rounding twice changing nothing.
    void checkFormats()
    {
        const auto require = []( bool holds, const char* what )
        {
            if ( !holds )
                throw std::logic_error( std::format( "the formats do not round as specified: {}", what ) );
        };

        const std::vector<std::pair<float, float>> fp4{ { 0.2f, 0.0f }, { 0.3f, 0.5f }, { 1.3f, 1.5f }, { 2.4f, 2.0f }, { 2.6f, 3.0f }, { 5.1f, 6.0f }, { 9.0f, 6.0f }, { -3.6f, -4.0f } };

        for ( const auto& [ value, expected ] : fp4 )
            require( roundToFp4( value ) == expected, "E2M1" );

        require( roundToFp8( 449.0f ) == 448.0f && roundToFp8( 1.05f ) == 1.0f && roundToFp8( 1.07f ) == 1.125f, "E4M3" );

        std::vector<std::uint16_t> row( 256 );

        for ( std::size_t i = 0; i < row.size(); ++i )
            row[ i ] = toBf16( std::sin( static_cast<float>( i * i ) ) * ( i < 128 ? 1.0f : 0.05f ) );

        for ( const bool nvfp4 : { false, true } )
        {
            auto once = row;
            nvfp4 ? throughNvfp4( once ) : throughFp8( once );
            auto twice = once;
            nvfp4 ? throughNvfp4( twice ) : throughFp8( twice );

            double error = 0.0, whole = 0.0;

            for ( std::size_t i = 0; i < row.size(); ++i )
            {
                error += std::pow( fromBf16( once[ i ] ) - fromBf16( row[ i ] ), 2 );
                whole += std::pow( fromBf16( row[ i ] ), 2 );
            }

            const double relative = std::sqrt( error / whole );
            require( once != row && relative < ( nvfp4 ? 0.15 : 0.04 ), "a row's error" );
            require( nvfp4 || once == twice, "rounding twice" );
        }
    }

    // ---- The measurement ----------------------------------------------------

    /// A row of logits as log-probabilities; returns its largest index.
    std::size_t toLogProbabilities( std::span<const std::uint16_t> logits, std::vector<float>& row )
    {
        row.resize( logits.size() );
        std::ranges::transform( logits, row.begin(), fromBf16 );

        const std::size_t top = static_cast<std::size_t>( std::ranges::max_element( row ) - row.begin() );
        const float largest = row[ top ];
        double sum = 0.0;

        for ( const float value : row )
            sum += std::exp( static_cast<double>( value - largest ) );

        const float normalizer = largest + static_cast<float>( std::log( sum ) );

        for ( float& value : row )
            value -= normalizer;

        return top;
    }

    struct Reply
    {
        std::vector<std::vector<std::uint16_t>> logits;
        double prefill_seconds{ 0.0 };
    };

    struct Result
    {
        std::string arm;
        double divergence{ 0.0 };
        double divergence_error{ 0.0 };
        double largest_divergence{ 0.0 };
        double same_top_token{ 0.0 };
        double negative_log_likelihood{ 0.0 };
    };

    class Measurement
    {
    public:
        explicit Measurement( const Options& options )
            : options_( options ), tokens_( readTokens( options ) ), config_( readConfig( options ) )
        {
        }

        void run()
        {
            std::optional<Reply> reference;
            std::vector<Result> results;

            {
                const auto network = build<Network>( KvCacheCompression::None );
                ModelState state;

                for ( const Arm& arm : kArms )
                {
                    const auto start = Clock::now();
                    Reply reply = replyOf( *network, arm.half_chunk ? chunk_ / 2 : chunk_,
                        [&]( dim_t first ) { roundCache( *network, state, arm, first ); } );

                    if ( !reference )
                        reference = std::move( reply );

                    results.push_back( compare( arm.name, *reference, &arm == &kArms.front() ? *reference : reply ) );
                    report( results.back(), start );
                }
            }

            // The two networks do not fit the card together, so the first is gone by here.
            const auto network = build<Fp8CacheNetwork>( KvCacheCompression::FP8 );
            const auto start = Clock::now();
            const Reply reply = replyOf( *network, chunk_, []( dim_t ) {} );

            results.push_back( compare( "fp8, the network's own cache", *reference, reply ) );
            report( results.back(), start );

            write( results );
        }

    private:
        template<typename TNetwork>
        std::unique_ptr<TNetwork> build( KvCacheCompression kv_cache )
        {
            Mila::Deployment::DeploymentRequest request;
            request.withWeightQuantization( WeightQuantization::Q4_0 )
                .withKvCacheCompression( kv_cache )
                .withContextLength( ( options_.depth + options_.scored + 1023 ) / 1024 * 1024 );

            PrefillChunking chunking;
            auto network = Mila::Measurement::buildQwen4MeasuredNetwork<TNetwork, Model>( options_.weights, config_, request, dim_t{ 1024 }, &chunking );
            chunk_ = chunking.chunk_rows;

            return network;
        }

        static void report( const Result& result, Clock::time_point start )
        {
            std::cout << std::format( "  {:<28} KL {:.5f} +- {:.5f}  largest {:.3f}  same top token {:.1f}%  NLL {:.4f}  ({:.0f} s)\n",
                result.arm, result.divergence, result.divergence_error, result.largest_divergence, 100.0 * result.same_top_token,
                result.negative_log_likelihood, std::chrono::duration<double>( Clock::now() - start ).count() ) << std::flush;
        }

        static std::vector<std::int32_t> readTokens( const Options& options )
        {
            std::ifstream in( options.text, std::ios::binary );

            if ( !in )
                throw std::runtime_error( std::format( "cannot read '{}'", options.text.string() ) );

            std::ostringstream text;
            text << in.rdbuf();

            const auto encoded = Mila::Data::BpeTokenizer::loadQwen( options.tokenizer )->encode( text.str() );
            const auto wanted = static_cast<std::size_t>( options.depth + options.scored + 1 );

            if ( encoded.size() < wanted )
                throw std::runtime_error( std::format( "the text has {} tokens, and {} are needed", encoded.size(), wanted ) );

            return { encoded.begin(), encoded.begin() + static_cast<std::ptrdiff_t>( wanted ) };
        }

        static Qwen4Config readConfig( const Options& options )
        {
            Serialization::WeightsReader reader( options.weights );

            return Qwen4Config::fromModelSettings( reader.getModelSettings() );
        }

        std::unique_ptr<Tokens> onDevice( std::span<const std::int32_t> tokens ) const
        {
            auto input = std::make_unique<Tokens>( DeviceId{ DeviceType::Cuda, 0 }, shape_t{ 1, static_cast<dim_t>( tokens.size() ) } );
            check( cudaMemcpy( input->rawData(), tokens.data(), tokens.size_bytes(), cudaMemcpyHostToDevice ) );

            return input;
        }

        /// The scored positions' logits, `round_from( first )` called whenever the rows from `first` on are due.
        template<typename TNetwork, typename TRound>
        Reply replyOf( TNetwork& network, dim_t chunk, TRound&& round_from )
        {
            const auto start = Clock::now();
            dim_t held = 0;

            while ( held < options_.depth )
            {
                const dim_t end = std::min( held + chunk, options_.depth );
                const auto input = onDevice( std::span( tokens_ ).first( static_cast<std::size_t>( end ) ) );

                network.prefillFrom( *input, held );
                round_from( held );
                held = end;
            }

            check( cudaDeviceSynchronize() );

            Reply reply;
            reply.prefill_seconds = std::chrono::duration<double>( Clock::now() - start ).count();

            dim_t rounded = held;

            for ( dim_t step = 0; step < options_.scored; ++step )
            {
                const auto input = onDevice( std::span( tokens_ ).subspan( static_cast<std::size_t>( held ), 1 ) );
                auto& logits = network.decode( *input, held );

                std::vector<std::uint16_t> row( static_cast<std::size_t>( config_.getVocabSize() ) );
                check( cudaDeviceSynchronize() );
                check( cudaMemcpy( row.data(), logits.rawData(), row.size() * sizeof( std::uint16_t ), cudaMemcpyDeviceToHost ) );
                reply.logits.push_back( std::move( row ) );
                ++held;

                if ( held - rounded == options_.round_every )
                {
                    round_from( rounded );
                    rounded = held;
                }
            }

            return reply;
        }

        /// Rounds the rows from `first` on, on the host. The BF16 arm makes the same round trip.
        void roundCache( Network& network, ModelState& state, const Arm& arm, dim_t first )
        {
            network.saveState( state );

            const auto rows = static_cast<std::size_t>( state.cached_length );
            const auto width = static_cast<std::size_t>( config_.getHeadDim() );
            const auto planes = static_cast<std::size_t>( 2 * config_.getNumKVHeads() );
            const auto ratio = static_cast<std::size_t>( config_.getIndexerCompressRatio() );
            const auto from = static_cast<std::size_t>( first );

            for ( dim_t layer = 0; layer < config_.getNumLayers(); ++layer )
            {
                if ( !config_.isFullAttentionLayer( layer ) )
                    continue;

                ITensor& saved = *state.layers[ static_cast<std::size_t>( layer ) ];
                auto* data = static_cast<std::uint16_t*>( saved.rawData() );
                const auto indexer_width = static_cast<std::size_t>( config_.getIndexerHeadDim() );

                if ( saved.getStorageSize() < ( planes * rows * width + rows / ratio * indexer_width ) * sizeof( std::uint16_t ) )
                    throw std::logic_error( std::format( "layer {}'s state is smaller than its cache", layer ) );

                roundPlanes( arm.values, data, planes, rows, from, width );
                roundPlanes( arm.indexer_keys, data + planes * rows * width, 1, rows / ratio, from / ratio, indexer_width );
            }

            network.restoreState( state );
            check( cudaDeviceSynchronize() );
        }

        Result compare( const std::string& arm, const Reply& reference, const Reply& reply ) const
        {
            const std::size_t count = reference.logits.size();
            std::vector<double> divergence( count ), negative_log_likelihood( count );
            std::vector<char> same( count );

            parallelFor( count, [&]( std::size_t i )
                {
                    std::vector<float> expected, actual;
                    same[ i ] = toLogProbabilities( reference.logits[ i ], expected ) == toLogProbabilities( reply.logits[ i ], actual );

                    for ( std::size_t token = 0; token < expected.size(); ++token )
                        divergence[ i ] += std::exp( static_cast<double>( expected[ token ] ) ) * ( expected[ token ] - actual[ token ] );

                    negative_log_likelihood[ i ] = -actual[ static_cast<std::size_t>( tokens_[ static_cast<std::size_t>( options_.depth ) + i + 1 ] ) ];
                } );

            Result result{ arm };
            const auto n = static_cast<double>( count );

            for ( std::size_t i = 0; i < count; ++i )
            {
                result.divergence += divergence[ i ] / n;
                result.negative_log_likelihood += negative_log_likelihood[ i ] / n;
                result.same_top_token += same[ i ] / n;
                result.largest_divergence = std::max( result.largest_divergence, divergence[ i ] );
            }

            double squares = 0.0;

            for ( const double value : divergence )
                squares += ( value - result.divergence ) * ( value - result.divergence );

            result.divergence_error = std::sqrt( squares / std::max( n - 1.0, 1.0 ) / n );

            return result;
        }

        void write( const std::vector<Result>& results ) const
        {
            if ( options_.output.empty() )
                return;

            std::ofstream out( options_.output );
            out << "arm\ttext\tdepth\tscored\tkl\tkl_standard_error\tkl_largest\tsame_top_token\tnll\n";

            for ( const Result& result : results )
            {
                out << std::format( "{}\t{}\t{}\t{}\t{:.6f}\t{:.6f}\t{:.6f}\t{:.6f}\t{:.6f}\n", result.arm, options_.text.filename().string(),
                    options_.depth, options_.scored, result.divergence, result.divergence_error, result.largest_divergence,
                    result.same_top_token, result.negative_log_likelihood );
            }
        }

        Options options_;
        std::vector<std::int32_t> tokens_;
        Qwen4Config config_;
        dim_t chunk_{ 0 };
    };

    Options readOptions( int count, char** arguments )
    {
        Options options;

        for ( int i = 1; i + 1 < count; i += 2 )
        {
            const std::string_view name{ arguments[ i ] };
            const std::string value{ arguments[ i + 1 ] };

            if ( name == "--weights" )
                options.weights = value;
            else if ( name == "--tokenizer" )
                options.tokenizer = value;
            else if ( name == "--text" )
                options.text = value;
            else if ( name == "--output" )
                options.output = value;
            else if ( name == "--depth" )
                options.depth = std::stoll( value );
            else if ( name == "--scored" )
                options.scored = std::stoll( value );
            else
                throw std::invalid_argument( std::format( "unknown option '{}'", name ) );
        }

        if ( options.weights.empty() || options.tokenizer.empty() || options.text.empty() || options.depth < 1 || options.scored < 1 )
        {
            throw std::invalid_argument(
                "usage: mila-kv-cache-divergence --weights <qwen4 Q4_0 .safetensors> --tokenizer <qwen38_tokenizer.bin> --text <file.txt> "
                "[--depth 32768] [--scored 256] [--output <file.tsv>]" );
        }

        return options;
    }
}

int main( int count, char** arguments )
{
    try
    {
        const Options options = readOptions( count, arguments );

        Mila::initialize();
        checkFormats();

        std::cout << std::format( "{} at {} tokens, {} scored\n", options.text.filename().string(), options.depth, options.scored ) << std::flush;
        Measurement( options ).run();

        return 0;
    }
    catch ( const std::exception& error )
    {
        std::cerr << "mila-kv-cache-divergence: " << error.what() << '\n';

        return 1;
    }
}
