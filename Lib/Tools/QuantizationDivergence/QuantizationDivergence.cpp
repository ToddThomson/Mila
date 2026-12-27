/**
 * @file QuantizationDivergence.cpp
 * @brief How far each weight format moves Qwen 4 35B-A3B's next-token distribution from BF16's, by KL divergence
 *        (Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md 9.2).
 *
 * The model at BF16 is larger than the card and the host together, so one layer is resident at a time and every arm's
 * residual streams cross it side by side, from one reading of the weights. BF16's own hidden states are written to a
 * file and read back by later runs: its experts have no batched prefill, so they take most of a first run.
 */

#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

import Mila;

namespace
{
    namespace fs = std::filesystem;

    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Dnn::Serialization;

    using Clock = std::chrono::steady_clock;

    constexpr auto kPrecision = TensorDataType::BF16;

    template<typename TExpertQuantization>
    using NetworkType = Qwen4Transformer<DeviceType::Cuda, kPrecision, TExpertQuantization, EmbeddingTableResidency::File>;

    using FullNetwork = NetworkType<Quant::Weight::NoWeightQuant>;
    using Q4Network = NetworkType<Quant::Weight::PerGroupInt4<32>>;

    using LoadableComponent = Component<DeviceType::Cuda, kPrecision>;
    using CompositeType = CompositeComponent<DeviceType::Cuda, kPrecision>;
    using BlockType = ITransformerBlock<DeviceType::Cuda, kPrecision>;
    using DeviceTensor = Tensor<kPrecision, CudaDeviceMemoryResource>;
    using DeviceFp32 = Tensor<TensorDataType::FP32, CudaDeviceMemoryResource>;
    using TokenTensor = Tensor<TensorDataType::INT32, CudaDeviceMemoryResource>;
    using HostTokenTensor = Tensor<TensorDataType::INT32, CpuMemoryResource>;
    using Workspace = GqaWorkspace<DeviceType::Cuda, kPrecision>;

    /// A host copy of BF16 values, as their bits.
    using Bf16Values = std::vector<std::uint16_t>;

    // The dense weights by what they do. The router, the indexer, the per-layer embedding, the gates' one-row
    // projections, the norms and the convolutions stay at BF16 in every arm: 0.1 GiB together.
    enum Role : unsigned
    {
        kNone = 0,
        kEmbedding = 1,
        kDeltaNet = 2,
        kSharedExpert = 4,
        kResidual = 8,
        kHead = 16,
        kAttention = 32
    };

    constexpr unsigned kMixer = kDeltaNet | kAttention;

    constexpr unsigned kDense = kEmbedding | kMixer | kSharedExpert | kHead;

    /// What the replaced roles of an arm hold in place of BF16.
    enum class StoredFormat
    {
        Fp8,       ///< PerChannelFp8: E4M3, a scale an output row (throughFp8).
        TwelveBit, ///< BF16 packed in 12 bits (throughPacked).
        Q8_0       ///< 8-bit integers, a scale for every 32 weights (throughQ8_0).
    };

    /// Weights beside Q4_0 experts, the format the model ships in.
    struct Arm
    {
        std::string name;
        unsigned replaced_roles{ kNone };

        /// The prefill chunk is halved: BF16's own rounding under another arrangement of the same arithmetic.
        bool half_chunk{ false };

        StoredFormat format{ StoredFormat::Fp8 };
    };

    // Each is compared with BF16 throughout and with the first, which isolates what its other formats add.
    const std::vector<Arm> kAllArms{
        { "Q4_0 experts" },
        { "+ half the chunk", kNone, true },
        { "+ FP8 embedding", kEmbedding },
        { "+ FP8 head", kHead },
        { "+ FP8 DeltaNet", kDeltaNet },
        { "+ FP8 attention", kAttention },
        { "+ FP8 mixers", kMixer },
        { "+ FP8 shared experts", kSharedExpert },
        { "+ FP8 residuals", kResidual },
        { "+ FP8 all but mixers", kEmbedding | kSharedExpert | kResidual | kHead },
        { "+ FP8 dense", kDense },
        { "+ FP8 dense and residuals", kDense | kResidual },
        { "+ 12-bit head", kHead, false, StoredFormat::TwelveBit },
        { "+ 12-bit dense and residuals", kDense | kResidual, false, StoredFormat::TwelveBit },
        { "+ Q8_0 head", kHead, false, StoredFormat::Q8_0 },
        { "+ Q8_0 dense", kDense, false, StoredFormat::Q8_0 },
        { "+ Q8_0 dense and residuals", kDense | kResidual, false, StoredFormat::Q8_0 },
    };

    struct Options
    {
        fs::path weights;
        fs::path prompts;
        fs::path replies;
        fs::path reference;
        fs::path output;
        dim_t chunk{ 1024 };
        dim_t max_tokens{ 8192 };

        /// Run only the first layers, to check the path; the scores then mean nothing. 0 runs every layer.
        dim_t max_layers{ 0 };

        /// The arms to run, by their place in kAllArms; the first always runs. Empty runs them all.
        std::vector<std::size_t> arms;
    };

    /// A prompt and the reply recorded after it. Without a reply every position is scored; with one, the reply's.
    struct Sequence
    {
        std::string name;
        std::vector<std::int32_t> tokens;
        dim_t first_scored{ 0 };
        bool is_reply{ false };
    };

    // ---- Threads ------------------------------------------------------------

    /// @p work( i ) for every i below @p count, over the machine's threads; the first exception is rethrown.
    void parallelFor( std::int64_t count, const std::function<void( std::int64_t )>& work )
    {
        std::atomic<std::int64_t> next{ 0 };
        std::exception_ptr failure;
        std::mutex failure_mutex;

        {
            std::vector<std::jthread> threads;

            for ( unsigned t = 0; t < std::max( 1u, std::thread::hardware_concurrency() ); ++t )
            {
                threads.emplace_back( [&]
                    {
                        try
                        {
                            for ( std::int64_t i = next++; i < count; i = next++ )
                                work( i );
                        }
                        catch ( ... )
                        {
                            const std::scoped_lock lock( failure_mutex );

                            if ( !failure )
                                failure = std::current_exception();
                        }
                    } );
            }
        }

        if ( failure )
            std::rethrow_exception( failure );
    }

    // ---- The FP8 format -----------------------------------------------------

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

    /// The nearest FP8 E4M3 value, ties to even, saturating at 448.
    float roundToFp8( float value )
    {
        const float magnitude = std::fabs( value );

        if ( magnitude == 0.0f )
            return 0.0f;

        // Below 2^-6 the format is subnormal, in steps of 2^-9.
        const int exponent = std::max( std::ilogb( magnitude ), -6 );
        const float step = std::ldexp( 1.0f, exponent - 3 );
        const float rounded = std::min( std::nearbyint( magnitude / step ) * step, 448.0f );

        return std::copysign( rounded, value );
    }

    /**
     * @brief PerChannelFp8's values of a BF16 matrix, at BF16: quantized one scale an output row as Linear's load
     *        does, and expanded as its prefill does. A BF16 layer given them computes what an FP8 one would.
     */
    Bf16Values throughFp8( const Bf16Values& weights, const shape_t& shape )
    {
        const std::int64_t rows = shape[ 0 ];
        const std::int64_t columns = shape[ 1 ];
        Bf16Values result( weights.size() );

        parallelFor( rows, [&]( std::int64_t row )
            {
                const std::uint16_t* source = weights.data() + row * columns;
                std::uint16_t* destination = result.data() + row * columns;
                float largest = 0.0f;

                for ( std::int64_t column = 0; column < columns; ++column )
                    largest = std::max( largest, std::fabs( fromBf16( source[ column ] ) ) );

                const float scale = largest > 0.0f ? largest / 448.0f : 1.0f;
                const float inverse = 1.0f / scale;

                for ( std::int64_t column = 0; column < columns; ++column )
                    destination[ column ] = toBf16( roundToFp8( fromBf16( source[ column ] ) * inverse ) * scale );
            } );

        return result;
    }

    /**
     * @brief The values of a BF16 matrix packed in 12 bits a weight: a sign, the 7-bit mantissa and a 3-bit exponent
     *        step each, and one exponent for eight neighbours. A weight within 6 binades of the largest of its eight
     *        keeps every bit; a smaller one is rounded to the step of the lowest of those binades.
     */
    Bf16Values throughPacked( const Bf16Values& weights )
    {
        constexpr std::int64_t kGroup = 8;
        constexpr int kSteps = 7;

        if ( weights.size() % kGroup != 0 )
            throw std::runtime_error( "a packed matrix is a whole number of groups" );

        Bf16Values result( weights.size() );

        parallelFor( static_cast<std::int64_t>( weights.size() ) / kGroup, [&]( std::int64_t group )
            {
                const std::uint16_t* source = weights.data() + group * kGroup;
                std::uint16_t* destination = result.data() + group * kGroup;
                int largest = 0;

                for ( std::int64_t i = 0; i < kGroup; ++i )
                    largest = std::max( largest, ( source[ i ] >> 7 ) & 0xFF );

                const int lowest = largest - kSteps + 1;

                for ( std::int64_t i = 0; i < kGroup; ++i )
                {
                    if ( ( ( source[ i ] >> 7 ) & 0xFF ) >= lowest )
                    {
                        destination[ i ] = source[ i ];
                        continue;
                    }

                    const float step = std::ldexp( 1.0f, lowest - 127 - 7 );
                    destination[ i ] = toBf16( std::nearbyint( fromBf16( source[ i ] ) / step ) * step );
                }
            } );

        return result;
    }

    /**
     * @brief Q8_0's values of a BF16 matrix, at BF16: 32 neighbours of a row share one FP16 scale, the largest
     *        magnitude over 127, and each is the nearest whole multiple of it.
     */
    Bf16Values throughQ8_0( const Bf16Values& weights )
    {
        constexpr std::int64_t kBlock = 32;

        if ( weights.size() % kBlock != 0 )
            throw std::runtime_error( "a Q8_0 matrix is a whole number of blocks" );

        Bf16Values result( weights.size() );

        parallelFor( static_cast<std::int64_t>( weights.size() ) / kBlock, [&]( std::int64_t block )
            {
                const std::uint16_t* source = weights.data() + block * kBlock;
                std::uint16_t* destination = result.data() + block * kBlock;
                float largest = 0.0f;

                for ( std::int64_t i = 0; i < kBlock; ++i )
                    largest = std::max( largest, std::fabs( fromBf16( source[ i ] ) ) );

                // An FP16 value keeps 11 significant bits, and is a multiple of 2^-24 where it is subnormal.
                const float exact = largest / 127.0f;
                const float step = std::ldexp( 1.0f, std::max( largest > 0.0f ? std::ilogb( exact ) : -14, -14 ) - 10 );
                const float scale = std::nearbyint( exact / step ) * step;

                for ( std::int64_t i = 0; i < kBlock; ++i )
                {
                    const float code = scale > 0.0f ? std::clamp( std::nearbyint( fromBf16( source[ i ] ) / scale ), -127.0f, 127.0f ) : 0.0f;
                    destination[ i ] = toBf16( code * scale );
                }
            } );

        return result;
    }

    Bf16Values through( StoredFormat format, const Bf16Values& weights, const shape_t& shape )
    {
        switch ( format )
        {
            case StoredFormat::TwelveBit: return throughPacked( weights );
            case StoredFormat::Q8_0: return throughQ8_0( weights );
            default: return throughFp8( weights, shape );
        }
    }

    /// The error's root mean square over the weights' own.
    double relativeError( const Bf16Values& weights, const Bf16Values& stored )
    {
        double error = 0.0;
        double power = 0.0;

        for ( std::size_t i = 0; i < weights.size(); ++i )
        {
            const double weight = fromBf16( weights[ i ] );
            const double difference = fromBf16( stored[ i ] ) - weight;
            error += difference * difference;
            power += weight * weight;
        }

        return std::sqrt( error / power );
    }

    // ---- Weights ------------------------------------------------------------

    struct HostWeight
    {
        shape_t shape;
        Bf16Values values;

        /// The same weight through another format, made when an arm first needs it.
        std::map<StoredFormat, Bf16Values> stored;
    };

    HostWeight readWeight( WeightsReader& reader, const std::string& name )
    {
        const auto blob = reader.readTensorBlob<CpuMemoryResource>( name );

        if ( blob.getMetadata().dtype != kPrecision )
            throw std::runtime_error( std::format( "'{}' is not BF16; this tool reads the full-precision weights", name ) );

        HostWeight weight{ blob.getMetadata().shape, Bf16Values( blob.sizeBytes() / sizeof( std::uint16_t ) ), {} };
        std::memcpy( weight.values.data(), blob.data(), blob.sizeBytes() );

        return weight;
    }

    TensorBlobView viewOf( const shape_t& shape, TensorDataType type, const void* values, std::size_t bytes )
    {
        return TensorBlobView( TensorMetadata{ type, shape, bytes }, values, bytes );
    }

    Role roleOf( const std::string& name )
    {
        const auto contains = [&]( std::string_view part ) { return name.find( part ) != std::string::npos; };

        if ( name == "temb.wte" )
            return kEmbedding;

        if ( name == "lm_head.weight" )
            return kHead;

        if ( contains( ".ple." ) || contains( ".indexer." ) )
            return kNone;

        if ( contains( ".ffn.shared.fc_" ) )
            return kSharedExpert;

        if ( contains( "_residual.fc_down." ) || contains( "_residual.fc_up." ) )
            return kResidual;

        for ( const std::string_view part : { ".fc_in_proj_qk.", ".fc_in_proj_v.", ".fc_in_proj_z.", ".fc_out_proj." } )
        {
            if ( contains( part ) )
                return kDeltaNet;
        }

        if ( contains( ".fc_qkv_proj." ) || contains( ".fc_o_proj." ) )
            return kAttention;

        return kNone;
    }

    /// One weight into the component that holds it, finished before the host copy can go.
    void loadInto( LoadableComponent& component, const std::string& name, const ITensorBlob& blob )
    {
        const auto dot = name.rfind( '.' );
        const std::string path = name.substr( 0, dot );
        const std::string parameter = name.substr( dot + 1 );

        if ( path == component.getName() )
        {
            component.loadParameter( parameter, blob );
        }
        else
        {
            auto* composite = dynamic_cast<CompositeType*>( &component );

            if ( composite == nullptr )
                throw std::runtime_error( "a nested weight on a leaf component: " + name );

            composite->findComponent( path )->loadParameter( parameter, blob );
        }

        component.getExecutionContext()->synchronize();
    }

    /// Swaps each role of a loaded component between BF16 and an arm's values, loading only what changes.
    class RoleSwitch
    {
    public:
        RoleSwitch( LoadableComponent& component, std::map<std::string, HostWeight>& weights )
            : component_( component ), weights_( weights )
        {}

        void set( unsigned replaced_roles, StoredFormat format )
        {
            for ( auto& [ name, weight ] : weights_ )
            {
                const Role role = roleOf( name );

                const bool replaced = ( replaced_roles & role ) != 0;

                if ( ( ( replaced_roles ^ current_ ) & role ) == 0 && ( !replaced || format == format_ ) )
                    continue;

                if ( replaced && !weight.stored.contains( format ) )
                    weight.stored.emplace( format, through( format, weight.values, weight.shape ) );

                const Bf16Values& values = replaced ? weight.stored.at( format ) : weight.values;
                loadInto( component_, name, viewOf( weight.shape, kPrecision, values.data(), values.size() * sizeof( std::uint16_t ) ) );
            }

            current_ = replaced_roles;
            format_ = format;
        }

    private:
        LoadableComponent& component_;
        std::map<std::string, HostWeight>& weights_;
        unsigned current_{ kNone };
        StoredFormat format_{ StoredFormat::Fp8 };
    };

    // ---- One layer ----------------------------------------------------------

    /// One decoder block on the device, with the attention workspace its network would give it.
    template<typename TNetwork>
    class ResidentLayer
    {
    public:
        ResidentLayer( const std::string& name, const Qwen4Config& config, dim_t layer, const BuildContext& context, const fs::path& directory )
        {
            const DeviceId device = Device::Cuda( 0 );

            if ( config.isFullAttentionLayer( layer ) )
            {
                using AttentionBlockType = typename TNetwork::AttentionBlockType;

                const bool flash = AttentionBlockType::AttentionType::supportsFlashPrefill( config.getHeadDim() );
                const dim_t length = context.inputShape()[ 1 ];
                const dim_t chunk = static_cast<dim_t>( context.getPrefillSize() );

                auto made = std::make_unique<AttentionBlockType>( name, config, layer, device );
                made->build( context );
                made->setUseFlashPrefill( flash );

                workspace_ = std::make_unique<Workspace>( makeGqaWorkspace<DeviceType::Cuda, kPrecision>( device, 1,
                    config.getNumHeads(), config.getHeadDim(), length, chunk, chunk, flash ? dim_t{ 0 } : length, name + ".gqa_ws." ) );
                made->setState( workspace_->state() );

                per_layer_ = made->perLayerEmbedding().get();
                component_ = made.get();
                block_ = std::move( made );
            }
            else
            {
                auto made = std::make_unique<typename TNetwork::DeltaNetBlockType>( name, config, layer, device );
                made->build( context );

                per_layer_ = made->perLayerEmbedding().get();
                component_ = made.get();
                block_ = std::move( made );
            }

            if ( per_layer_ )
                per_layer_->mapTable( directory / TNetwork::ngramTableFileName( layer ) );
        }

        LoadableComponent& component()
        {
            return *component_;
        }

        const DeviceTensor& prefill( const DeviceTensor& streams, const TokenTensor& tokens, dim_t position )
        {
            const DeviceTensor* input = &streams;

            if ( per_layer_ )
                input = &per_layer_->prefill( streams, tokens, position );

            return block_->prefill( *input, position );
        }

    private:
        std::unique_ptr<Workspace> workspace_;
        std::unique_ptr<BlockType> block_;
        LoadableComponent* component_{ nullptr };
        typename TNetwork::PerLayerEmbeddingType* per_layer_{ nullptr };
    };

    void check( cudaError_t error )
    {
        if ( error != cudaSuccess )
            throw std::runtime_error( std::format( "CUDA: {}", cudaGetErrorString( error ) ) );
    }

    void toDevice( const void* host, ITensor& device, std::size_t bytes )
    {
        check( cudaMemcpy( device.rawData(), host, bytes, cudaMemcpyHostToDevice ) );
    }

    /// Each component computes on its own stream, so the device is drained before its output is read.
    void fromDevice( const ITensor& device, void* host, std::size_t bytes )
    {
        check( cudaDeviceSynchronize() );
        check( cudaMemcpy( host, device.rawData(), bytes, cudaMemcpyDeviceToHost ) );
    }

    TokenTensor deviceTokens( const std::int32_t* ids, dim_t count )
    {
        TokenTensor tokens( Device::Cuda( 0 ), shape_t{ 1, count } );
        toDevice( ids, tokens, static_cast<std::size_t>( count ) * sizeof( std::int32_t ) );

        return tokens;
    }

    // ---- Statistics ---------------------------------------------------------

    double mean( const std::vector<double>& values )
    {
        double sum = 0.0;

        for ( const double value : values )
            sum += value;

        return values.empty() ? 0.0 : sum / static_cast<double>( values.size() );
    }

    double quantile( std::vector<double> values, double fraction )
    {
        if ( values.empty() )
            return 0.0;

        std::ranges::sort( values );

        return values[ static_cast<std::size_t>( fraction * static_cast<double>( values.size() - 1 ) ) ];
    }

    /// One arm's positions of one text.
    struct Tally
    {
        std::vector<double> from_bf16;
        std::vector<double> from_q4_0;
        std::vector<double> negative_log_likelihood;
        std::int64_t same_top_token{ 0 };

        void append( const Tally& other )
        {
            from_bf16.insert( from_bf16.end(), other.from_bf16.begin(), other.from_bf16.end() );
            from_q4_0.insert( from_q4_0.end(), other.from_q4_0.begin(), other.from_q4_0.end() );
            negative_log_likelihood.insert( negative_log_likelihood.end(), other.negative_log_likelihood.begin(), other.negative_log_likelihood.end() );
            same_top_token += other.same_top_token;
        }

        double sameTopToken() const
        {
            return from_bf16.empty() ? 0.0 : static_cast<double>( same_top_token ) / static_cast<double>( from_bf16.size() );
        }
    };

    /// Pinned host memory, which the card copies to at the link's rate.
    class PinnedRows
    {
    public:
        explicit PinnedRows( std::size_t count )
        {
            check( cudaMallocHost( &values_, count * sizeof( float ) ) );
        }

        ~PinnedRows()
        {
            cudaFreeHost( values_ );
        }

        PinnedRows( const PinnedRows& ) = delete;
        PinnedRows& operator=( const PinnedRows& ) = delete;

        float* data() const
        {
            return static_cast<float*>( values_ );
        }

    private:
        void* values_{ nullptr };
    };

    /// A row of logits as log-probabilities, in place; returns its largest index.
    std::int64_t toLogProbabilities( float* row, std::int64_t vocabulary )
    {
        const std::int64_t top = std::max_element( row, row + vocabulary ) - row;
        const float largest = row[ top ];
        double sum = 0.0;

        for ( std::int64_t column = 0; column < vocabulary; ++column )
            sum += std::exp( row[ column ] - largest );

        const float normalizer = largest + static_cast<float>( std::log( sum ) );

        for ( std::int64_t column = 0; column < vocabulary; ++column )
            row[ column ] -= normalizer;

        return top;
    }

    /// KL( reference || arm ) of two rows of log-probabilities, in nats.
    double divergenceOf( const float* reference, const float* arm, std::int64_t vocabulary )
    {
        double divergence = 0.0;

        for ( std::int64_t column = 0; column < vocabulary; ++column )
            divergence += std::exp( reference[ column ] ) * ( reference[ column ] - arm[ column ] );

        return divergence;
    }

    // ---- Input --------------------------------------------------------------

    std::vector<std::int32_t> readIds( std::istream& in )
    {
        std::vector<std::int32_t> ids;
        std::int32_t id = 0;

        while ( in >> id )
            ids.push_back( id );

        return ids;
    }

    /// The recorder's prompts (session, role, ids), each followed by <session>.reply.txt where @p replies has one.
    std::vector<Sequence> readSequences( const Options& options )
    {
        std::ifstream in( options.prompts );

        if ( !in )
            throw std::runtime_error( std::format( "cannot read '{}'", options.prompts.string() ) );

        std::vector<Sequence> sequences;
        std::string line;

        while ( std::getline( in, line ) )
        {
            if ( line.empty() )
                continue;

            const auto first = line.find( '\t' );
            const auto second = line.find( '\t', first + 1 );

            if ( first == std::string::npos || second == std::string::npos )
                throw std::runtime_error( std::format( "'{}': a line without session, role and ids", options.prompts.string() ) );

            Sequence sequence;
            sequence.name = line.substr( 0, first );

            std::istringstream prompt_ids( line.substr( second + 1 ) );
            sequence.tokens = readIds( prompt_ids );

            std::ifstream reply_file( options.replies / ( sequence.name + ".reply.txt" ) );

            if ( !options.replies.empty() && reply_file )
            {
                // The prompt's last position predicts the reply's first token.
                sequence.first_scored = static_cast<dim_t>( sequence.tokens.size() ) - 1;
                sequence.is_reply = true;

                const auto reply = readIds( reply_file );
                sequence.tokens.insert( sequence.tokens.end(), reply.begin(), reply.end() );
            }

            if ( static_cast<dim_t>( sequence.tokens.size() ) > options.max_tokens )
                sequence.tokens.resize( static_cast<std::size_t>( options.max_tokens ) );

            if ( static_cast<dim_t>( sequence.tokens.size() ) < sequence.first_scored + 2 )
                throw std::runtime_error( std::format( "'{}' has no position to score", sequence.name ) );

            sequences.push_back( std::move( sequence ) );
        }

        return sequences;
    }

    Options parse( int argc, char** argv )
    {
        Options options;

        for ( int i = 1; i < argc; ++i )
        {
            const std::string_view argument = argv[ i ];

            auto value = [&]() -> std::string
            {
                if ( i + 1 >= argc )
                    throw std::invalid_argument( std::format( "{} needs a value", argument ) );

                return argv[ ++i ];
            };

            if ( argument == "--weights" )
                options.weights = value();
            else if ( argument == "--prompts" )
                options.prompts = value();
            else if ( argument == "--replies" )
                options.replies = value();
            else if ( argument == "--reference" )
                options.reference = value();
            else if ( argument == "--output" )
                options.output = value();
            else if ( argument == "--chunk" )
                options.chunk = std::stoll( value() );
            else if ( argument == "--max-tokens" )
                options.max_tokens = std::stoll( value() );
            else if ( argument == "--arms" )
            {
                std::istringstream places( value() );
                std::string place;

                while ( std::getline( places, place, ',' ) )
                    options.arms.push_back( std::stoull( place ) );
            }
            else if ( argument == "--max-layers" )
                options.max_layers = std::stoll( value() );
            else
                throw std::invalid_argument( std::format( "unknown argument '{}'", argument ) );
        }

        if ( options.weights.empty() || options.prompts.empty() || options.reference.empty() || options.output.empty() || options.chunk < 2 )
        {
            throw std::invalid_argument(
                "usage: mila-quantization-divergence --weights <qwen4 BF16 .bin> --prompts <prompts.tsv> --reference <file> --output <file.json> "
                "[--replies <dir>] [--chunk 1024] [--max-tokens 8192] [--max-layers <n>] [--arms <places, as 1,11,13>]" );
        }

        return options;
    }

    // ---- The measurement ----------------------------------------------------

    /**
     * @brief Refuse to measure unless throughFp8 is the library's FP8: the identity through an FP8 Linear gives its
     *        expanded weight, which must equal throughFp8's bit for bit.
     */
    void requireTheLibrarysFp8( const HostWeight& weight )
    {
        const DeviceId device = Device::Cuda( 0 );
        const dim_t rows = weight.shape[ 0 ];
        const dim_t columns = weight.shape[ 1 ];

        Linear<DeviceType::Cuda, kPrecision, Quant::Weight::PerChannelFp8<>> linear( "fp8", LinearConfig( columns, rows ).withBias( false ), device );
        linear.build( BuildContext( shape_t{ 1, columns, columns }, RuntimeMode::Inference, false ) );
        linear.loadParameter( "weight", viewOf( weight.shape, kPrecision, weight.values.data(), weight.values.size() * sizeof( std::uint16_t ) ) );
        linear.getExecutionContext()->synchronize();

        Bf16Values identity( static_cast<std::size_t>( columns * columns ), 0 );

        for ( dim_t i = 0; i < columns; ++i )
            identity[ static_cast<std::size_t>( i * columns + i ) ] = toBf16( 1.0f );

        DeviceTensor input( device, shape_t{ 1, columns, columns } );
        toDevice( identity.data(), input, identity.size() * sizeof( std::uint16_t ) );

        Bf16Values transposed( weight.values.size() );
        fromDevice( linear.forward( input ), transposed.data(), transposed.size() * sizeof( std::uint16_t ) );

        const Bf16Values expected = throughFp8( weight.values, weight.shape );
        std::int64_t different = 0;

        for ( dim_t row = 0; row < rows; ++row )
        {
            for ( dim_t column = 0; column < columns; ++column )
            {
                const float got = fromBf16( transposed[ static_cast<std::size_t>( column * rows + row ) ] );
                different += got == fromBf16( expected[ static_cast<std::size_t>( row * columns + column ) ] ) ? 0 : 1;
            }
        }

        if ( different > 0 )
        {
            throw std::runtime_error( std::format(
                "{} of {} weights differ from the library's FP8 values; the FP8 arms would not measure it", different, expected.size() ) );
        }

        std::cout << std::format( "FP8 values equal the library's, {} weights\n", expected.size() ) << std::flush;
    }

    class Measurement
    {
    public:
        explicit Measurement( const Options& options )
            : options_( options ), reader_( options.weights ), config_( Qwen4Config::fromModelSettings( reader_.getModelSettings() ) ),
              sequences_( readSequences( options ) ), names_( reader_.getTensorNames() )
        {
            for ( std::size_t arm = 0; arm < kAllArms.size(); ++arm )
            {
                if ( arm == 0 || options.arms.empty() || std::ranges::contains( options.arms, arm ) )
                    arms_.push_back( kAllArms[ arm ] );
            }

            // Arms that differ in the head alone have the same streams.
            for ( const auto& arm : arms_ )
            {
                const Arm streams{ arm.name, arm.replaced_roles & ~static_cast<unsigned>( kHead ), arm.half_chunk, arm.format };
                const auto same = std::ranges::find_if( stream_arms_, [&]( const Arm& other )
                    { return other.replaced_roles == streams.replaced_roles && other.half_chunk == streams.half_chunk
                        && ( other.format == streams.format || other.replaced_roles == kNone ); } );

                streams_of_arm_.push_back( static_cast<std::size_t>( same - stream_arms_.begin() ) );

                if ( same == stream_arms_.end() )
                    stream_arms_.push_back( streams );
            }

            for ( const auto& sequence : sequences_ )
                longest_ = std::max( longest_, static_cast<dim_t>( sequence.tokens.size() ) );
        }

        int run()
        {
            const auto start = Clock::now();

            std::size_t tokens = 0;

            for ( const auto& sequence : sequences_ )
                tokens += sequence.tokens.size();

            std::cout << std::format( "{} sequences, {} tokens; {} arms over {} sets of streams, {:.1f} GiB of host memory\n",
                sequences_.size(), tokens, arms_.size(), stream_arms_.size(),
                static_cast<double>( tokens * stream_arms_.size() * config_.getStreamWidth() * 2 ) / 1073741824.0 ) << std::flush;

            const bool has_reference = readReference();

            if ( !has_reference )
                std::cout << "no reference for these sequences; BF16 runs too and is written\n" << std::flush;

            embed( has_reference );

            const dim_t layers = options_.max_layers > 0 ? std::min( options_.max_layers, config_.getNumLayers() ) : config_.getNumLayers();

            // A layer's weights are read while the one before it runs; nothing else reads the file meanwhile.
            const auto readLayer = [&]( dim_t layer ) { return readUnder( layerName( layer ) + "." ); };
            auto next = std::async( std::launch::async, readLayer, dim_t{ 0 } );

            for ( dim_t layer = 0; layer < layers; ++layer )
            {
                auto weights = next.get();

                if ( layer + 1 < layers )
                    next = std::async( std::launch::async, readLayer, layer + 1 );

                runLayer( layer, weights, has_reference );
            }

            score( has_reference );
            report();

            std::cout << std::format( "finished in {:.0f} s\n", seconds( start ) );

            return 0;
        }

    private:
        static std::string layerName( dim_t layer )
        {
            return std::format( "tf_layer_{}", layer );
        }

        static double seconds( Clock::time_point start )
        {
            return std::chrono::duration<double>( Clock::now() - start ).count();
        }

        std::map<std::string, HostWeight> readUnder( const std::string& prefix )
        {
            std::map<std::string, HostWeight> weights;

            for ( const auto& name : names_ )
            {
                if ( name.starts_with( prefix ) )
                    weights.emplace( name, readWeight( reader_, name ) );
            }

            if ( weights.empty() )
                throw std::runtime_error( std::format( "'{}' has no '{}'", options_.weights.string(), prefix ) );

            return weights;
        }

        static void loadAll( LoadableComponent& component, const std::map<std::string, HostWeight>& weights )
        {
            for ( const auto& [ name, weight ] : weights )
                loadInto( component, name, viewOf( weight.shape, kPrecision, weight.values.data(), weight.values.size() * sizeof( std::uint16_t ) ) );
        }

        // Every set of streams starts as the token embedding repeated n times.
        void embed( bool has_reference )
        {
            const dim_t model_dim = config_.getModelDim();
            const dim_t width = config_.getStreamWidth();

            auto weights = readUnder( "temb." );

            TokenEmbeddingConfig embedding_config;
            embedding_config.withVocabSize( config_.getVocabSize() ).withEmbeddingDim( static_cast<std::size_t>( model_dim ) );

            FullNetwork::TokenEmbeddingType embedding( "temb", embedding_config, Device::Cuda( 0 ) );
            embedding.build( BuildContext( shape_t{ 1, options_.chunk }, RuntimeMode::Inference, false ) );
            loadAll( embedding, weights );

            RoleSwitch roles( embedding, weights );
            streams_.resize( stream_arms_.size() );

            for ( std::size_t arm = 0; arm < stream_arms_.size(); ++arm )
            {
                roles.set( stream_arms_[ arm ].replaced_roles & kEmbedding, stream_arms_[ arm ].format );

                for ( const auto& sequence : sequences_ )
                {
                    const dim_t length = static_cast<dim_t>( sequence.tokens.size() );
                    Bf16Values values( static_cast<std::size_t>( length * width ) );
                    Bf16Values embedded( static_cast<std::size_t>( options_.chunk * model_dim ) );

                    for ( dim_t offset = 0; offset < length; offset += options_.chunk )
                    {
                        const dim_t rows = std::min( options_.chunk, length - offset );
                        const auto tokens = deviceTokens( sequence.tokens.data() + offset, rows );

                        fromDevice( embedding.forward( tokens ), embedded.data(), static_cast<std::size_t>( rows * model_dim ) * sizeof( std::uint16_t ) );

                        for ( dim_t row = 0; row < rows; ++row )
                        {
                            for ( dim_t stream = 0; stream < width / model_dim; ++stream )
                            {
                                std::memcpy( values.data() + ( offset + row ) * width + stream * model_dim, embedded.data() + row * model_dim,
                                    static_cast<std::size_t>( model_dim ) * sizeof( std::uint16_t ) );
                            }
                        }
                    }

                    streams_[ arm ].push_back( std::move( values ) );
                }
            }

            // The first arm's embedding is BF16.
            if ( !has_reference )
                bf16_streams_ = streams_[ 0 ];
        }

        void runLayer( dim_t layer, std::map<std::string, HostWeight>& weights, bool has_reference )
        {
            const std::string name = layerName( layer );

            if ( layer == 0 )
                requireTheLibrarysFp8( weights.at( name + ".fc_in_proj_qk.weight" ) );

            const auto start = Clock::now();

            if ( !has_reference )
            {
                const auto resident = loadLayer<FullNetwork>( layer, name, weights );

                for ( std::size_t s = 0; s < sequences_.size(); ++s )
                    advance( *resident, sequences_[ s ], bf16_streams_[ s ], options_.chunk );
            }

            const double reference_seconds = seconds( start );
            const auto resident = loadLayer<Q4Network>( layer, name, weights );
            RoleSwitch roles( resident->component(), weights );

            for ( std::size_t arm = 0; arm < stream_arms_.size(); ++arm )
            {
                roles.set( stream_arms_[ arm ].replaced_roles & ~static_cast<unsigned>( kEmbedding ), stream_arms_[ arm ].format );

                for ( std::size_t s = 0; s < sequences_.size(); ++s )
                    advance( *resident, sequences_[ s ], streams_[ arm ][ s ], stream_arms_[ arm ].half_chunk ? options_.chunk / 2 : options_.chunk );
            }

            std::cout << std::format( "layer {:02d}: reference {:.1f} s, arms {:.1f} s\n", layer, reference_seconds,
                seconds( start ) - reference_seconds ) << std::flush;
        }

        template<typename TNetwork>
        std::unique_ptr<ResidentLayer<TNetwork>> loadLayer( dim_t layer, const std::string& name, const std::map<std::string, HostWeight>& weights ) const
        {
            const BuildContext context = BuildContext( shape_t{ 1, longest_, config_.getStreamWidth() }, RuntimeMode::Inference, false )
                .withPrefillSize( options_.chunk );

            auto resident = std::make_unique<ResidentLayer<TNetwork>>( name, config_, layer, context, options_.weights.parent_path() );
            loadAll( resident->component(), weights );
            resident->component().getExecutionContext()->releaseLoadStaging();

            return resident;
        }

        /// One sequence's streams through one layer, in place.
        template<typename TNetwork>
        void advance( ResidentLayer<TNetwork>& resident, const Sequence& sequence, Bf16Values& streams, dim_t chunk ) const
        {
            const dim_t width = config_.getStreamWidth();
            const dim_t length = static_cast<dim_t>( sequence.tokens.size() );

            for ( dim_t offset = 0; offset < length; offset += chunk )
            {
                const dim_t rows = std::min( chunk, length - offset );
                const std::size_t bytes = static_cast<std::size_t>( rows * width ) * sizeof( std::uint16_t );
                std::uint16_t* values = streams.data() + offset * width;

                DeviceTensor input( Device::Cuda( 0 ), shape_t{ 1, rows, width } );
                toDevice( values, input, bytes );

                const auto tokens = deviceTokens( sequence.tokens.data() + offset, rows );

                fromDevice( resident.prefill( input, tokens, offset ), values, bytes );
            }
        }

        // ---- The reference file: what BF16 gave these sequences ---------

        /// What the file must have been made from, as its first bytes.
        std::string referenceKey() const
        {
            std::string key = std::format( "mila qwen4 bf16 hidden states 1; weights {} of {} bytes; chunk {}; layers {}\n",
                options_.weights.filename().string(), fs::file_size( options_.weights ), options_.chunk, options_.max_layers );

            for ( const auto& sequence : sequences_ )
            {
                key += std::format( "{} {}:", sequence.name, sequence.tokens.size() );

                for ( const std::int32_t token : sequence.tokens )
                    key += std::format( " {}", token );

                key += '\n';
            }

            return key;
        }

        /// False when the file is absent; refuses one made from anything else, which no later run could tell apart.
        bool readReference()
        {
            if ( !fs::exists( options_.reference ) )
                return false;

            const std::string key = referenceKey();
            std::string found( key.size(), '\0' );
            std::ifstream in( options_.reference, std::ios::binary );
            in.read( found.data(), static_cast<std::streamsize>( found.size() ) );

            if ( !in || found != key )
                throw std::runtime_error( std::format( "'{}' was made from other weights, sequences or chunk", options_.reference.string() ) );

            for ( const auto& sequence : sequences_ )
            {
                Bf16Values hidden( sequence.tokens.size() * static_cast<std::size_t>( config_.getModelDim() ) );
                in.read( reinterpret_cast<char*>( hidden.data() ), static_cast<std::streamsize>( hidden.size() * sizeof( std::uint16_t ) ) );
                bf16_hidden_.push_back( std::move( hidden ) );
            }

            if ( !in )
                throw std::runtime_error( std::format( "'{}' is cut short", options_.reference.string() ) );

            return true;
        }

        void writeReference() const
        {
            const std::string key = referenceKey();
            std::ofstream out( options_.reference, std::ios::binary );
            out.write( key.data(), static_cast<std::streamsize>( key.size() ) );

            for ( const auto& hidden : bf16_hidden_ )
                out.write( reinterpret_cast<const char*>( hidden.data() ), static_cast<std::streamsize>( hidden.size() * sizeof( std::uint16_t ) ) );

            if ( !out )
                throw std::runtime_error( std::format( "cannot write '{}'", options_.reference.string() ) );
        }

        // The head runs at FP32, so what is measured is the hidden state and the head's weights and not BF16's rounding
        // of a logit, which is the same in every arm.
        void score( bool has_reference )
        {
            using HeadType = Linear<DeviceType::Cuda, TensorDataType::FP32>;

            constexpr dim_t kRows = 128;

            const DeviceId device = Device::Cuda( 0 );
            const dim_t model_dim = config_.getModelDim();
            const dim_t width = config_.getStreamWidth();
            const dim_t vocabulary = config_.getVocabSize();

            FullNetwork::ResidualType mixer( "final_mixer", config_.getFinalMixerConfig(), device );
            mixer.build( BuildContext( shape_t{ 1, kRows, width }, RuntimeMode::Inference, false ) );
            loadAll( mixer, readUnder( "final_mixer." ) );

            const auto mix = [&]( const Bf16Values& streams, dim_t first, dim_t rows, std::uint16_t* hidden )
            {
                DeviceTensor input( device, shape_t{ 1, rows, width } );
                toDevice( streams.data() + first * width, input, static_cast<std::size_t>( rows * width ) * sizeof( std::uint16_t ) );
                fromDevice( mixer.read( input ), hidden, static_cast<std::size_t>( rows * model_dim ) * sizeof( std::uint16_t ) );
            };

            if ( !has_reference )
            {
                for ( const auto& streams : bf16_streams_ )
                {
                    const dim_t length = static_cast<dim_t>( streams.size() ) / width;
                    Bf16Values hidden( static_cast<std::size_t>( length * model_dim ) );

                    for ( dim_t first = 0; first < length; first += kRows )
                        mix( streams, first, std::min( kRows, length - first ), hidden.data() + first * model_dim );

                    bf16_hidden_.push_back( std::move( hidden ) );
                }

                writeReference();
            }

            const HostWeight head_weight = readWeight( reader_, "lm_head.weight" );

            const auto makeHead = [&]( const Bf16Values& values )
            {
                std::vector<float> widened( values.size() );
                std::ranges::transform( values, widened.begin(), fromBf16 );

                auto head = std::make_unique<HeadType>( "lm_head", LinearConfig( model_dim, vocabulary ).withBias( false ), device );
                head->build( BuildContext( shape_t{ 1, kRows, model_dim }, RuntimeMode::Inference, false ) );
                head->loadParameter( "weight", viewOf( head_weight.shape, TensorDataType::FP32, widened.data(), widened.size() * sizeof( float ) ) );
                head->getExecutionContext()->synchronize();

                return head;
            };

            const auto head = makeHead( head_weight.values );
            std::map<StoredFormat, decltype( makeHead( head_weight.values ) )> stored_heads;

            for ( const auto& arm : arms_ )
            {
                if ( ( arm.replaced_roles & kHead ) == 0 || stored_heads.contains( arm.format ) )
                    continue;

                const Bf16Values stored = through( arm.format, head_weight.values, head_weight.shape );
                std::cout << std::format( "{}: the head's weights differ from BF16's by {:.3f}% (root mean square)\n", arm.name,
                    100.0 * relativeError( head_weight.values, stored ) ) << std::flush;
                stored_heads.emplace( arm.format, makeHead( stored ) );
            }

            const PinnedRows bf16( static_cast<std::size_t>( kRows * vocabulary ) );
            const PinnedRows q4_0( static_cast<std::size_t>( kRows * vocabulary ) );
            const PinnedRows other( static_cast<std::size_t>( kRows * vocabulary ) );

            // The rows' log-probabilities, and each row's top token.
            const auto distribution = [&]( HeadType& used, const std::uint16_t* hidden, dim_t rows, const PinnedRows& into )
            {
                std::vector<float> widened( static_cast<std::size_t>( rows * model_dim ) );
                std::transform( hidden, hidden + rows * model_dim, widened.begin(), fromBf16 );

                DeviceFp32 input( device, shape_t{ 1, rows, model_dim } );
                toDevice( widened.data(), input, widened.size() * sizeof( float ) );
                fromDevice( used.forward( input ), into.data(), static_cast<std::size_t>( rows * vocabulary ) * sizeof( float ) );

                std::vector<std::int64_t> top( static_cast<std::size_t>( rows ) );
                parallelFor( rows, [&]( std::int64_t row )
                    { top[ static_cast<std::size_t>( row ) ] = toLogProbabilities( into.data() + row * vocabulary, vocabulary ); } );

                return top;
            };

            bf16_likelihood_.resize( sequences_.size() );
            tallies_.assign( arms_.size(), std::vector<Tally>( sequences_.size() ) );

            for ( std::size_t s = 0; s < sequences_.size(); ++s )
            {
                const auto& sequence = sequences_[ s ];

                // The last token has no successor to score.
                const dim_t end = static_cast<dim_t>( sequence.tokens.size() ) - 1;

                for ( dim_t first = sequence.first_scored; first < end; first += kRows )
                {
                    const dim_t rows = std::min( kRows, end - first );

                    const auto likelihood = [&]( const PinnedRows& of, std::int64_t row )
                    {
                        const std::int32_t next = sequence.tokens[ static_cast<std::size_t>( first + row + 1 ) ];

                        return -static_cast<double>( of.data()[ row * vocabulary + next ] );
                    };

                    const auto bf16_top = distribution( *head, bf16_hidden_[ s ].data() + first * model_dim, rows, bf16 );

                    for ( dim_t row = 0; row < rows; ++row )
                        bf16_likelihood_[ s ].push_back( likelihood( bf16, row ) );

                    for ( std::size_t arm = 0; arm < arms_.size(); ++arm )
                    {
                        Bf16Values hidden( static_cast<std::size_t>( rows * model_dim ) );
                        mix( streams_[ streams_of_arm_[ arm ] ][ s ], first, rows, hidden.data() );

                        const PinnedRows& actual = arm == 0 ? q4_0 : other;
                        const auto top = distribution( ( arms_[ arm ].replaced_roles & kHead ) != 0 ? *stored_heads.at( arms_[ arm ].format ) : *head, hidden.data(), rows, actual );

                        Tally added;
                        added.from_bf16.resize( static_cast<std::size_t>( rows ) );
                        added.from_q4_0.resize( static_cast<std::size_t>( rows ) );

                        parallelFor( rows, [&]( std::int64_t row )
                            {
                                const float* values = actual.data() + row * vocabulary;
                                added.from_bf16[ static_cast<std::size_t>( row ) ] = divergenceOf( bf16.data() + row * vocabulary, values, vocabulary );

                                if ( arm > 0 )
                                    added.from_q4_0[ static_cast<std::size_t>( row ) ] = divergenceOf( q4_0.data() + row * vocabulary, values, vocabulary );
                            } );

                        for ( dim_t row = 0; row < rows; ++row )
                        {
                            const auto index = static_cast<std::size_t>( row );

                            if ( !std::isfinite( added.from_bf16[ index ] ) || !std::isfinite( added.from_q4_0[ index ] ) )
                                throw std::runtime_error( std::format( "'{}' gave a value that is not finite", arms_[ arm ].name ) );

                            added.same_top_token += top[ index ] == bf16_top[ index ] ? 1 : 0;
                            added.negative_log_likelihood.push_back( likelihood( actual, row ) );
                        }

                        tallies_[ arm ][ s ].append( added );
                    }
                }
            }
        }

        void report() const
        {
            for ( const bool replies : { true, false } )
            {
                std::vector<double> bf16_likelihood;

                for ( std::size_t s = 0; s < sequences_.size(); ++s )
                {
                    if ( sequences_[ s ].is_reply == replies )
                        bf16_likelihood.insert( bf16_likelihood.end(), bf16_likelihood_[ s ].begin(), bf16_likelihood_[ s ].end() );
                }

                if ( bf16_likelihood.empty() )
                    continue;

                std::cout << std::format( "\n{}: {} positions, BF16's NLL {:.4f}\n{:<28}{:>12}{:>10}{:>10}{:>14}{:>10}{:>10}\n",
                    replies ? "Replies" : "Reading", bf16_likelihood.size(), mean( bf16_likelihood ),
                    "", "KL to BF16", "median", "99%", "KL to Q4_0", "same top", "NLL" );

                for ( std::size_t arm = 0; arm < arms_.size(); ++arm )
                {
                    Tally all;

                    for ( std::size_t s = 0; s < sequences_.size(); ++s )
                    {
                        if ( sequences_[ s ].is_reply == replies )
                            all.append( tallies_[ arm ][ s ] );
                    }

                    std::cout << std::format( "{:<28}{:>12.5f}{:>10.5f}{:>10.4f}{:>14.5f}{:>9.2f}%{:>10.4f}\n", arms_[ arm ].name,
                        mean( all.from_bf16 ), quantile( all.from_bf16, 0.5 ), quantile( all.from_bf16, 0.99 ), mean( all.from_q4_0 ),
                        100.0 * all.sameTopToken(), mean( all.negative_log_likelihood ) );
                }
            }

            reportByPosition();

            std::string arms;

            for ( std::size_t arm = 0; arm < arms_.size(); ++arm )
            {
                std::string sequences;

                for ( std::size_t s = 0; s < sequences_.size(); ++s )
                {
                    const Tally& tally = tallies_[ arm ][ s ];

                    sequences += std::format( "{}\n      \"{}\": {{\"positions\": {}, \"kl_to_bf16\": {:.6g}, \"kl_to_q4_0\": {:.6g}, "
                        "\"same_top_token\": {:.6g}, \"nll\": {:.6g}, \"bf16_nll\": {:.6g}}}", s == 0 ? "" : ",", sequences_[ s ].name,
                        tally.from_bf16.size(), mean( tally.from_bf16 ), mean( tally.from_q4_0 ), tally.sameTopToken(),
                        mean( tally.negative_log_likelihood ), mean( bf16_likelihood_[ s ] ) );
                }

                arms += std::format( "{}\n    \"{}\": {{{}\n    }}", arm == 0 ? "" : ",", arms_[ arm ].name, sequences );
            }

            std::ofstream out( options_.output );
            out << std::format( "{{\n  \"weights\": \"{}\",\n  \"chunk\": {},\n  \"arms\": {{{}\n  }}\n}}\n",
                options_.weights.filename().string(), options_.chunk, arms );

            if ( !out )
                throw std::runtime_error( std::format( "cannot write '{}'", options_.output.string() ) );
        }

        /// The texts read from their start, a kilotoken a row: selection begins past the indexer's budget, so what it
        /// changes shows as a step in the position.
        void reportByPosition() const
        {
            constexpr std::size_t kSpan = 1024;

            for ( std::size_t s = 0; s < sequences_.size(); ++s )
            {
                if ( sequences_[ s ].is_reply )
                    continue;

                std::cout << std::format( "\n{} by position: BF16's NLL, then each arm's KL to BF16\n", sequences_[ s ].name );

                for ( std::size_t first = 0; first < bf16_likelihood_[ s ].size(); first += kSpan )
                {
                    const auto part = [&]( const std::vector<double>& values )
                    {
                        const auto begin = values.begin() + static_cast<std::ptrdiff_t>( first );

                        return mean( std::vector<double>( begin, values.begin() + static_cast<std::ptrdiff_t>( std::min( first + kSpan, values.size() ) ) ) );
                    };

                    std::cout << std::format( "{:>7}{:>9.3f} |", first, part( bf16_likelihood_[ s ] ) );

                    for ( std::size_t arm = 0; arm < arms_.size(); ++arm )
                        std::cout << std::format( "{:>8.4f}", part( tallies_[ arm ][ s ].from_bf16 ) );

                    std::cout << '\n';
                }
            }
        }

        Options options_;
        WeightsReader reader_;
        Qwen4Config config_;
        std::vector<Sequence> sequences_;
        std::vector<std::string> names_;
        std::vector<Arm> stream_arms_;
        std::vector<std::size_t> streams_of_arm_;
        dim_t longest_{ 0 };

        /// [set of streams][sequence]: the residual state after the last layer run, [T, n * H].
        std::vector<std::vector<Bf16Values>> streams_;

        /// [sequence]: the same at BF16 throughout, held only by a run that writes the reference.
        std::vector<Bf16Values> bf16_streams_;

        /// [sequence]: BF16's final mixer output at every position, [T, H].
        std::vector<Bf16Values> bf16_hidden_;

        /// The arms that run, Q4_0 experts alone first.
        std::vector<Arm> arms_;

        /// [sequence][position scored].
        std::vector<std::vector<double>> bf16_likelihood_;

        /// [arm][sequence].
        std::vector<std::vector<Tally>> tallies_;
    };
}

int main( int argc, char** argv )
{
    try
    {
        const Options options = parse( argc, argv );
        Mila::initialize( 0, std::make_shared<Mila::Logging::ConsoleSink>( Mila::Logging::LogLevel::Warning ) );

        return Measurement( options ).run();
    }
    catch ( const std::exception& error )
    {
        std::cerr << "mila-quantization-divergence: " << error.what() << '\n';

        return 1;
    }
}
