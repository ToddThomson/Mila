/**
 * @file GroupedQueryAttention.Metal.cpp
 * @brief Grouped-query attention on Metal, prefill and decode, against a double-precision reference over the same cache.
 *
 * The bars are the gate's for attention, which are wider than a Linear's: a score's rounding goes through an exponential.
 */

#include <gtest/gtest.h>

import Mila;
import std;
import Compute.GqaState;
import Compute.GqaWorkspace;
import Compute.MetalSharedKvAttentionOp;
import Dnn.Components.Gqa;
import Serialization.Tensor;

#include "../../MetalReference.h"
#include "../../QuantizedReference.h"

namespace Mila::Tests::Dnn::Components
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Dnn::Quant::KvCache;
    using namespace Mila::Tests::Dnn::MetalReference;

    namespace
    {
        template<TensorDataType TPrecision>
        inline constexpr double kAttentionBar = TPrecision == TensorDataType::FP16 ? 2e-3 : 2e-2;

        template<typename TPrecisionConstant>
        class GqaMetal : public ::testing::Test
        {
        };

        TYPED_TEST_SUITE( GqaMetal, Precisions, PrecisionNames );

        struct Geometry
        {
            dim_t batches{ 1 };
            dim_t heads{ 4 };
            dim_t kv_heads{ 2 };
            dim_t head_size{ 16 };
            dim_t context{ 64 };
            dim_t chunk{ 16 };
            dim_t window{ 0 };

            // The most tokens one decode call takes, a speculative round's verify.
            dim_t decode_tokens{ 1 };

            // Query positions the score buffers hold, the block an unfused prefill runs at a time; zero for the chunk's.
            dim_t score_rows{ 0 };

            // The positions a selection has room for; zero when every query attends its whole band.
            dim_t selected_keys{ 0 };

            // Runs of positions [first, end) that attend each other in both directions, each inside one chunk and no longer than the
            // window. With any, every prefill carries key bounds; a run of one position is a causal row.
            std::vector<std::pair<dim_t, dim_t>> spans{};

            /// The last key a prefill's row attends: the end of its run, or itself.
            [[nodiscard]] dim_t lastKey( dim_t position ) const
            {
                for ( const auto& [first, end] : spans )
                {
                    if ( position >= first && position < end )
                    {
                        return end - 1;
                    }
                }

                return position;
            }
        };

        /// A row of the cache as an FP8 cache stores it: E4M3 codes of x * (1 / scale), saturating, with scale max |x| / 448.
        void asFp8Row( std::span<double> row )
        {
            float largest = 0.0f;

            for ( const double x : row )
            {
                largest = std::fmax( largest, std::fabs( static_cast<float>( x ) ) );
            }

            const float scale = largest / 448.0f;
            const float inverse = largest > 0.0f ? 1.0f / scale : 0.0f;

            for ( double& x : row )
            {
                x = QuantizedReference::fp8E4M3Value( QuantizedReference::fp8E4M3Code( static_cast<float>( x ) * inverse ) ) * scale;
            }
        }

        /// A stack of one layer, with what the reference needs: everything the cache was given, as the cache holds it.
        template<TensorDataType TPrecision, typename TKvPolicy = NoKvCompression>
        struct Stack
        {
            using TensorType = Tensor<TPrecision, MetalMemoryResource>;

            static constexpr bool kFp8Cache = std::is_same_v<TKvPolicy, PerTokenKvFp8<>>;

            Geometry shape;
            GroupedQueryAttention<DeviceType::Metal, TPrecision, TKvPolicy> attention;
            GqaWorkspace<DeviceType::Metal, TPrecision> workspace;
            std::vector<double> keys;
            std::vector<double> values;
            std::uint32_t seed{ 71 };
            std::vector<float> last_output;

            /// `fused` prefills through the fused kernel, with a workspace that holds no score buffers, as a transformer sizes it then.
            explicit Stack( const Geometry& geometry, bool fused = false )
                : shape( geometry ),
                  attention( "attention",
                      GqaConfig( geometry.heads * geometry.head_size, geometry.heads, geometry.kv_heads ).withWindow( geometry.window )
                          .withSelectedKeys( geometry.selected_keys ),
                      Device::Metal( 0 ) ),
                  keys( static_cast<std::size_t>( geometry.batches * geometry.kv_heads * geometry.context * geometry.head_size ) ),
                  values( keys.size() )
            {
                const dim_t packed = ( geometry.heads + 2 * geometry.kv_heads ) * geometry.head_size;

                attention.build( BuildContext( shape_t{ geometry.batches, geometry.context, packed }, RuntimeMode::Inference, false )
                    .withPrefillSize( geometry.chunk ).withDecodeTokens( geometry.decode_tokens ) );

                workspace = makeGqaWorkspace<DeviceType::Metal, TPrecision>( Device::Metal( 0 ), geometry.batches, geometry.heads,
                    geometry.head_size, geometry.context, geometry.chunk, geometry.score_rows > 0 ? geometry.score_rows : geometry.chunk,
                    fused ? dim_t{ 0 } : geometry.context, "workspace." );

                attention.setState( workspace.state() );
                attention.setUseFlashPrefill( fused );
            }

            [[nodiscard]] double scale() const
            {
                return static_cast<double>( attention.getConfig().getAttentionScale() );
            }

            /// Keep what this chunk writes to the cache, at the rows the op must write it to.
            void remember( std::span<const double> chunk_keys, std::span<const double> chunk_values, dim_t tokens, dim_t first_position )
            {
                for ( dim_t b = 0; b < shape.batches; ++b )
                {
                    for ( dim_t t = 0; t < tokens; ++t )
                    {
                        for ( dim_t h = 0; h < shape.kv_heads; ++h )
                        {
                            for ( dim_t s = 0; s < shape.head_size; ++s )
                            {
                                const auto from = static_cast<std::size_t>( ( ( b * tokens + t ) * shape.kv_heads + h ) * shape.head_size + s );
                                const auto to = static_cast<std::size_t>(
                                    ( ( b * shape.kv_heads + h ) * shape.context + first_position + t ) * shape.head_size + s );

                                keys[to] = chunk_keys[from];
                                values[to] = chunk_values[from];
                            }

                            if constexpr ( kFp8Cache )
                            {
                                const auto row = static_cast<std::size_t>( ( ( b * shape.kv_heads + h ) * shape.context + first_position + t ) * shape.head_size );

                                asFp8Row( std::span( keys ).subspan( row, static_cast<std::size_t>( shape.head_size ) ) );
                                asFp8Row( std::span( values ).subspan( row, static_cast<std::size_t>( shape.head_size ) ) );
                            }
                        }
                    }
                }
            }

            /// Run a chunk or one decoded token, and return its error against the reference. `zero_rows` gives K and V nothing but zeros.
            double errorOfStep( dim_t tokens, dim_t first_position, bool decode, bool zero_rows = false, std::span<const std::int32_t> selection = {} )
            {
                const auto q_count = static_cast<std::size_t>( shape.batches * tokens * shape.heads * shape.head_size );
                const auto kv_count = static_cast<std::size_t>( shape.batches * tokens * shape.kv_heads * shape.head_size );

                const std::vector<float> q_values = randomValues( q_count, seed++, 0.5f );
                const std::vector<float> k_values = zero_rows ? std::vector<float>( kv_count, 0.0f ) : randomValues( kv_count, seed++, 0.5f );
                const std::vector<float> v_values = zero_rows ? std::vector<float>( kv_count, 0.0f ) : randomValues( kv_count, seed++, 0.5f );

                TensorType q = metalTensor<TPrecision>( q_values, shape_t{ shape.batches, tokens, shape.heads * shape.head_size } );
                TensorType k = metalTensor<TPrecision>( k_values, shape_t{ shape.batches, tokens, shape.kv_heads * shape.head_size } );
                TensorType v = metalTensor<TPrecision>( v_values, shape_t{ shape.batches, tokens, shape.kv_heads * shape.head_size } );

                const std::vector<double> stored_q = asStored<TPrecision>( std::span<const float>( q_values ) );
                const std::vector<double> stored_k = asStored<TPrecision>( std::span<const float>( k_values ) );
                const std::vector<double> stored_v = asStored<TPrecision>( std::span<const float>( v_values ) );

                remember( stored_k, stored_v, tokens, first_position );

                TensorType* output = nullptr;
                std::optional<Tensor<TensorDataType::INT32, MetalMemoryResource>> selected;

                if ( !selection.empty() )
                {
                    selected.emplace( Device::Metal( 0 ), shape_t{ shape.batches, tokens, shape.selected_keys } );
                    fill( *selected, selection );
                }

                if ( !decode && !shape.spans.empty() )
                {
                    std::vector<dim_t> bounds( static_cast<std::size_t>( tokens ) );

                    for ( dim_t t = 0; t < tokens; ++t )
                    {
                        bounds[static_cast<std::size_t>( t )] = shape.lastKey( first_position + t );
                    }

                    attention.getExecutionContext()->setPrefillKeyBounds( first_position, bounds );
                }

                if ( decode )
                {
                    attention.getExecutionContext()->setDecodePosition( first_position );
                    output = selected ? &attention.decode( q, k, v, first_position, *selected ) : &attention.decode( q, k, v, first_position );
                } else if ( selected ) {
                    output = &attention.prefill( q, k, v, first_position, *selected );
                } else {
                    output = &attention.prefill( q, k, v, first_position );
                }

                attention.synchronize();
                attention.getExecutionContext()->clearPrefillKeyBounds();

                last_output = readFloats<TPrecision>( *output );

                return relativeError( last_output, reference( stored_q, tokens, first_position, decode, selection ) );
            }

            [[nodiscard]] std::vector<double> reference( const std::vector<double>& q, dim_t tokens, dim_t first_position, bool decode,
                std::span<const std::int32_t> selection = {} ) const
            {
                const dim_t group_size = shape.heads / shape.kv_heads;

                std::vector<double> result( q.size() );
                std::vector<double> scores( static_cast<std::size_t>( first_position + tokens ) );

                for ( dim_t b = 0; b < shape.batches; ++b )
                {
                    for ( dim_t t = 0; t < tokens; ++t )
                    {
                        const dim_t position = first_position + t;
                        const dim_t last_key = decode ? position : shape.lastKey( position );
                        const dim_t first_key = shape.window > 0 ? std::max( dim_t{ 0 }, position - shape.window + 1 ) : 0;

                        std::vector<dim_t> attended;

                        if ( selection.empty() )
                        {
                            attended.resize( static_cast<std::size_t>( last_key - first_key + 1 ) );
                            std::iota( attended.begin(), attended.end(), first_key );
                        } else {
                            const auto row = selection.subspan( static_cast<std::size_t>( ( b * tokens + t ) * shape.selected_keys ),
                                static_cast<std::size_t>( shape.selected_keys ) );
                            std::ranges::copy_if( row, std::back_inserter( attended ), []( std::int32_t j ) { return j >= 0; } );
                        }

                        for ( dim_t h = 0; h < shape.heads; ++h )
                        {
                            const auto query = static_cast<std::size_t>( ( ( b * tokens + t ) * shape.heads + h ) * shape.head_size );
                            const auto cache = static_cast<std::size_t>( ( b * shape.kv_heads + h / group_size ) * shape.context * shape.head_size );

                            double largest = -std::numeric_limits<double>::infinity();

                            for ( const dim_t j : attended )
                            {
                                double score = 0.0;

                                for ( dim_t s = 0; s < shape.head_size; ++s )
                                {
                                    score += q[query + static_cast<std::size_t>( s )]
                                        * keys[cache + static_cast<std::size_t>( j * shape.head_size + s )];
                                }

                                scores[static_cast<std::size_t>( j )] = score * scale();
                                largest = std::max( largest, scores[static_cast<std::size_t>( j )] );
                            }

                            double total = 0.0;

                            for ( const dim_t j : attended )
                            {
                                total += std::exp( scores[static_cast<std::size_t>( j )] - largest );
                            }

                            for ( dim_t s = 0; s < shape.head_size; ++s )
                            {
                                double sum = 0.0;

                                for ( const dim_t j : attended )
                                {
                                    sum += std::exp( scores[static_cast<std::size_t>( j )] - largest ) / total
                                        * values[cache + static_cast<std::size_t>( j * shape.head_size + s )];
                                }

                                result[query + static_cast<std::size_t>( s )] = sum;
                            }
                        }
                    }
                }

                return result;
            }
        };

        template<TensorDataType TPrecision, typename TKvPolicy = NoKvCompression>
        void expectChunksThenDecodes( const Geometry& geometry, dim_t chunks, dim_t decodes, bool fused = false )
        {
            Stack<TPrecision, TKvPolicy> stack( geometry, fused );

            dim_t position = 0;

            for ( dim_t c = 0; c < chunks; ++c )
            {
                EXPECT_LE( stack.errorOfStep( geometry.chunk, position, false ), kAttentionBar<TPrecision> ) << "chunk " << c;
                position += geometry.chunk;
            }

            for ( dim_t d = 0; d < decodes; ++d )
            {
                EXPECT_LE( stack.errorOfStep( 1, position, true ), kAttentionBar<TPrecision> ) << "decode at " << position;
                ++position;
            }
        }
    }

    TYPED_TEST( GqaMetal, AChunkThenTokensMatchTheReference )
    {
        expectChunksThenDecodes<TypeParam::value>( Geometry{}, 2, 4 );
    }

    TYPED_TEST( GqaMetal, ADecodeWithNothingBeforeItAttendsOnlyToItself )
    {
        expectChunksThenDecodes<TypeParam::value>( Geometry{}, 0, 3 );
    }

    TYPED_TEST( GqaMetal, TilesTakeAWideChunkAndTheOwnKernelTheRest )
    {
        // Two query heads per key head, so that rows are twice the chunk. 72 rows and 136 rows are off the tile.
        expectChunksThenDecodes<TypeParam::value>( Geometry{ .context = 256, .chunk = 36 }, 2, 1 );
        expectChunksThenDecodes<TypeParam::value>( Geometry{ .context = 256, .chunk = 68 }, 2, 1 );
        expectChunksThenDecodes<TypeParam::value>( Geometry{ .context = 256, .chunk = 67 }, 2, 1 );
    }

    TYPED_TEST( GqaMetal, AHeadSizeOffTheTileAndOffAVector )
    {
        expectChunksThenDecodes<TypeParam::value>( Geometry{ .head_size = 24, .context = 64 }, 2, 2 );
        expectChunksThenDecodes<TypeParam::value>( Geometry{ .head_size = 13, .context = 64 }, 2, 2 );
    }

    TYPED_TEST( GqaMetal, AHeadWiderThanOneTileReadsEachTilesOwnChannels )
    {
        expectChunksThenDecodes<TypeParam::value>( Geometry{ .head_size = 32, .context = 64, .chunk = 16 }, 2, 1 );
        expectChunksThenDecodes<TypeParam::value>( Geometry{ .head_size = 48, .context = 128, .chunk = 68 }, 1, 1 );
    }

    TYPED_TEST( GqaMetal, MoreThanOneBatch )
    {
        expectChunksThenDecodes<TypeParam::value>( Geometry{ .batches = 3 }, 2, 2 );
    }

    TYPED_TEST( GqaMetal, EveryKvHeadGrouping )
    {
        expectChunksThenDecodes<TypeParam::value>( Geometry{ .heads = 4, .kv_heads = 4 }, 2, 2 );
        expectChunksThenDecodes<TypeParam::value>( Geometry{ .heads = 4, .kv_heads = 1 }, 2, 2 );
    }

    TYPED_TEST( GqaMetal, AWindowLimitsWhatARowAttendsTo )
    {
        expectChunksThenDecodes<TypeParam::value>( Geometry{ .window = 5 }, 2, 4 );
    }

    TYPED_TEST( GqaMetal, ALaterChunkOverwritesAnEarlierOneFromTheSameOffset )
    {
        constexpr TensorDataType kPrecision = TypeParam::value;

        Stack<kPrecision> stack( Geometry{} );

        EXPECT_LE( stack.errorOfStep( 16, 0, false ), kAttentionBar<kPrecision> );
        EXPECT_LE( stack.errorOfStep( 16, 0, false ), kAttentionBar<kPrecision> );
        EXPECT_LE( stack.errorOfStep( 1, 16, true ), kAttentionBar<kPrecision> );
    }

    TYPED_TEST( GqaMetal, AsksForScratchOnlyForADecodesPartials )
    {
        constexpr TensorDataType kPrecision = TypeParam::value;

        const Geometry geometry{ .batches = 2 };
        Stack<kPrecision> stack( geometry );

        // 32 blocks, each with a head's output and its largest score and sum, in FP32, for every head of every batch.
        const std::size_t partials = static_cast<std::size_t>( geometry.batches * geometry.heads ) * 32
            * static_cast<std::size_t>( geometry.head_size + 2 ) * sizeof( float );

        stack.attention.getExecutionContext()->reserveScratch( partials );

        // After 16 tokens, 3 more are 6 rows over 19 positions: a tile would fit their outputs, and rows of 2 to 7 are left over. Prefill
        // pads nothing, so asks for nothing past the reservation, and a decode asks for no more than it.
        EXPECT_LE( stack.errorOfStep( 16, 0, false ), kAttentionBar<kPrecision> );
        EXPECT_LE( stack.errorOfStep( 3, 16, false ), kAttentionBar<kPrecision> );
        EXPECT_LE( stack.errorOfStep( 1, 19, true ), kAttentionBar<kPrecision> );

        const BuildContext context = BuildContext( shape_t{ geometry.batches, geometry.context, ( geometry.heads + 2 * geometry.kv_heads ) * geometry.head_size },
            RuntimeMode::Inference, false )
            .withPrefillSize( geometry.chunk )
            .withAllocationGranularity( allocationGranularity( Device::Metal( 0 ) ) );

        EXPECT_EQ( stack.attention.getMemoryStats().device_scratch_bytes, occupiedDeviceBytes( partials, allocationGranularity( Device::Metal( 0 ) ) ) );
        EXPECT_EQ( stack.attention.getMemoryStats().device_scratch_bytes, stack.attention.getRequiredMemory( context ).device_scratch_bytes );
    }

    TYPED_TEST( GqaMetal, EveryDepthAroundTheBlockCount )
    {
        // 32 blocks: from one key to one past the count, so that blocks start empty, fill one key at a time, and take a second key.
        expectChunksThenDecodes<TypeParam::value>( Geometry{ .context = 128 }, 0, 34 );
        expectChunksThenDecodes<TypeParam::value>( Geometry{ .head_size = 128, .context = 128 }, 0, 34 );
    }

    TYPED_TEST( GqaMetal, TheHeadSizesTheModelsUseRunTheirOwnKernels )
    {
        for ( const dim_t head_size : { dim_t{ 64 }, dim_t{ 128 }, dim_t{ 256 }, dim_t{ 512 } } )
        {
            SCOPED_TRACE( std::format( "head of {}", head_size ) );
            expectChunksThenDecodes<TypeParam::value>( Geometry{ .head_size = head_size, .context = 256, .chunk = 64 }, 2, 3 );
        }
    }

    TYPED_TEST( GqaMetal, EveryGroupingOnTheModelsKernels )
    {
        expectChunksThenDecodes<TypeParam::value>( Geometry{ .heads = 8, .kv_heads = 2, .head_size = 256, .context = 128, .chunk = 32 }, 2, 2 );
        expectChunksThenDecodes<TypeParam::value>( Geometry{ .heads = 4, .kv_heads = 4, .head_size = 128, .context = 128, .chunk = 32 }, 2, 2 );
        expectChunksThenDecodes<TypeParam::value>( Geometry{ .heads = 8, .kv_heads = 1, .head_size = 128, .context = 128, .chunk = 32 }, 2, 2 );
        expectChunksThenDecodes<TypeParam::value>( Geometry{ .batches = 2, .heads = 6, .kv_heads = 2, .head_size = 128, .context = 128, .chunk = 32 }, 2, 2 );
    }

    TYPED_TEST( GqaMetal, AWindowThatCutsABlock )
    {
        // 37 keys of window over 32 blocks: the first key moves through a block as the position advances.
        expectChunksThenDecodes<TypeParam::value>( Geometry{ .head_size = 128, .context = 160, .chunk = 32, .window = 37 }, 3, 6 );
        expectChunksThenDecodes<TypeParam::value>( Geometry{ .context = 160, .chunk = 32, .window = 37 }, 3, 6 );
    }

    TYPED_TEST( GqaMetal, ADecodeAtTheCachesLastPosition )
    {
        expectChunksThenDecodes<TypeParam::value>( Geometry{ .head_size = 128, .context = 64, .chunk = 16 }, 3, 16 );
        expectChunksThenDecodes<TypeParam::value>( Geometry{ .context = 64, .chunk = 16 }, 3, 16 );
    }

    TYPED_TEST( GqaMetal, AHeadPastWhatADecodeHoldsIsRefused )
    {
        GroupedQueryAttention<DeviceType::Metal, TypeParam::value> attention( "attention", GqaConfig( 4 * 544, 4, 2 ), Device::Metal( 0 ) );

        EXPECT_THROW( attention.build( BuildContext( shape_t{ 1, 64, 8 * 544 }, RuntimeMode::Inference, false ).withPrefillSize( 16 ) ),
            std::invalid_argument );
    }

    TYPED_TEST( GqaMetal, MoreQueryHeadsToAKvHeadThanAThreadgroupHoldsAreRefused )
    {
        // 33 SIMD-groups of 32 is 1056 threads, past the 1024 any Apple GPU's threadgroup takes.
        GroupedQueryAttention<DeviceType::Metal, TypeParam::value> attention( "attention", GqaConfig( 33 * 64, 33, 1 ), Device::Metal( 0 ) );

        EXPECT_THROW( attention.build( BuildContext( shape_t{ 1, 64, 35 * 64 }, RuntimeMode::Inference, false ).withPrefillSize( 16 ) ),
            std::invalid_argument );
    }

    TYPED_TEST( GqaMetal, RefusesWhatItDoesNotCarry )
    {
        constexpr TensorDataType kPrecision = TypeParam::value;
        using TensorType = Tensor<kPrecision, MetalMemoryResource>;

        Stack<kPrecision> stack( Geometry{} );

        TensorType q( Device::Metal( 0 ), shape_t{ 1, 2, 64 } );
        TensorType k( Device::Metal( 0 ), shape_t{ 1, 2, 32 } );
        TensorType v( Device::Metal( 0 ), shape_t{ 1, 2, 32 } );

        stack.attention.getExecutionContext()->setDecodePosition( 0 );

        // Two tokens in one decode are Phase 6's, and a chunk past the cache is never written.
        EXPECT_THROW( stack.attention.decode( q, k, v, 0 ), std::invalid_argument );
        EXPECT_THROW( stack.attention.prefill( q, k, v, 63 ), std::invalid_argument );
    }

    TEST( GqaMetalMemory, ItsPredictionIsWhatABuildAllocates )
    {
        Stack<TensorDataType::FP16> stack( Geometry{} );

        const BuildContext context = BuildContext( shape_t{ 1, 64, 128 }, RuntimeMode::Inference, false )
            .withPrefillSize( 16 )
            .withAllocationGranularity( allocationGranularity( Device::Metal( 0 ) ) );

        EXPECT_EQ( stack.attention.getMemoryStats().device_state_bytes, stack.attention.getRequiredMemory( context ).device_state_bytes );
    }

    TEST( GqaMetalRows, OnlyFp16AndBf16Exist )
    {
        EXPECT_FALSE( ( OperationSupported<OperationType::GroupedQueryAttentionOp, DeviceType::Metal, TensorDataType::FP32, NoKvCompression> ) );
        EXPECT_TRUE( ( OperationSupported<OperationType::GroupedQueryAttentionOp, DeviceType::Metal, TensorDataType::FP16, PerTokenKvFp8<>> ) );
        EXPECT_TRUE( ( OperationSupported<OperationType::GroupedQueryAttentionOp, DeviceType::Metal, TensorDataType::BF16, PerTokenKvFp8<>> ) );
        EXPECT_FALSE( ( OperationSupported<OperationType::GroupedQueryAttentionOp, DeviceType::Metal, TensorDataType::FP32, PerTokenKvFp8<>> ) );
    }

    // -----------------------------------------------------------------------------------------------------------------
    // An FP8 cache: the reference holds each row as the cache stores it, so the bars measure the attention, not the format.
    // -----------------------------------------------------------------------------------------------------------------

    template<typename TPrecisionConstant>
    class GqaMetalFp8 : public ::testing::Test
    {
    };

    TYPED_TEST_SUITE( GqaMetalFp8, Precisions, PrecisionNames );

    TYPED_TEST( GqaMetalFp8, AChunkThenTokensMatchTheReference )
    {
        expectChunksThenDecodes<TypeParam::value, PerTokenKvFp8<>>( Geometry{}, 2, 4 );
    }

    TYPED_TEST( GqaMetalFp8, ADecodeWithNothingBeforeItAttendsOnlyToItself )
    {
        expectChunksThenDecodes<TypeParam::value, PerTokenKvFp8<>>( Geometry{}, 0, 3 );
    }

    TYPED_TEST( GqaMetalFp8, TilesTakeAWideChunkAndTheOwnKernelTheRest )
    {
        expectChunksThenDecodes<TypeParam::value, PerTokenKvFp8<>>( Geometry{ .context = 256, .chunk = 36 }, 2, 1 );
        expectChunksThenDecodes<TypeParam::value, PerTokenKvFp8<>>( Geometry{ .context = 256, .chunk = 67 }, 2, 1 );
    }

    TYPED_TEST( GqaMetalFp8, AHeadSizeOffTheTileAndOffAVector )
    {
        expectChunksThenDecodes<TypeParam::value, PerTokenKvFp8<>>( Geometry{ .head_size = 24, .context = 64 }, 2, 2 );
        expectChunksThenDecodes<TypeParam::value, PerTokenKvFp8<>>( Geometry{ .head_size = 13, .context = 64 }, 2, 2 );
    }

    TYPED_TEST( GqaMetalFp8, TheHeadSizesTheModelsUseRunTheirOwnKernels )
    {
        for ( const dim_t head_size : { dim_t{ 64 }, dim_t{ 128 }, dim_t{ 256 }, dim_t{ 512 } } )
        {
            SCOPED_TRACE( std::format( "head of {}", head_size ) );
            expectChunksThenDecodes<TypeParam::value, PerTokenKvFp8<>>( Geometry{ .head_size = head_size, .context = 256, .chunk = 64 }, 2, 3 );
        }
    }

    TYPED_TEST( GqaMetalFp8, EveryGroupingAndMoreThanOneBatch )
    {
        expectChunksThenDecodes<TypeParam::value, PerTokenKvFp8<>>( Geometry{ .heads = 8, .kv_heads = 2, .head_size = 128, .context = 128, .chunk = 32 }, 2, 2 );
        expectChunksThenDecodes<TypeParam::value, PerTokenKvFp8<>>( Geometry{ .heads = 4, .kv_heads = 4, .head_size = 128, .context = 128, .chunk = 32 }, 2, 2 );
        expectChunksThenDecodes<TypeParam::value, PerTokenKvFp8<>>( Geometry{ .heads = 8, .kv_heads = 1, .head_size = 128, .context = 128, .chunk = 32 }, 2, 2 );
        expectChunksThenDecodes<TypeParam::value, PerTokenKvFp8<>>( Geometry{ .batches = 3 }, 2, 2 );
    }

    TYPED_TEST( GqaMetalFp8, EveryDepthAroundTheBlockCountAndTheLastPosition )
    {
        expectChunksThenDecodes<TypeParam::value, PerTokenKvFp8<>>( Geometry{ .head_size = 128, .context = 128 }, 0, 34 );
        expectChunksThenDecodes<TypeParam::value, PerTokenKvFp8<>>( Geometry{ .head_size = 128, .context = 64, .chunk = 16 }, 3, 16 );
    }

    TYPED_TEST( GqaMetalFp8, AWindowThatCutsABlock )
    {
        expectChunksThenDecodes<TypeParam::value, PerTokenKvFp8<>>( Geometry{ .head_size = 128, .context = 160, .chunk = 32, .window = 37 }, 3, 6 );
    }

    TYPED_TEST( GqaMetalFp8, RowsOfZerosStoreZerosAndAttendAsZeros )
    {
        constexpr TensorDataType kPrecision = TypeParam::value;

        Stack<kPrecision, PerTokenKvFp8<>> stack( Geometry{ .head_size = 128, .context = 64 } );

        EXPECT_LE( stack.errorOfStep( 16, 0, false, true ), kAttentionBar<kPrecision> );
        EXPECT_LE( stack.errorOfStep( 16, 16, false ), kAttentionBar<kPrecision> );
        EXPECT_LE( stack.errorOfStep( 1, 32, true, true ), kAttentionBar<kPrecision> );
        EXPECT_LE( stack.errorOfStep( 1, 33, true ), kAttentionBar<kPrecision> );
    }

    TYPED_TEST( GqaMetalFp8, ALaterChunkOverwritesAnEarlierOneFromTheSameOffset )
    {
        constexpr TensorDataType kPrecision = TypeParam::value;

        Stack<kPrecision, PerTokenKvFp8<>> stack( Geometry{} );

        EXPECT_LE( stack.errorOfStep( 16, 0, false ), kAttentionBar<kPrecision> );
        EXPECT_LE( stack.errorOfStep( 16, 0, false ), kAttentionBar<kPrecision> );
        EXPECT_LE( stack.errorOfStep( 1, 16, true ), kAttentionBar<kPrecision> );
    }

    TYPED_TEST( GqaMetalFp8, AsksForTheScratchItUses )
    {
        constexpr TensorDataType kPrecision = TypeParam::value;

        // A context long enough that one KV head's expanded rows are more than a decode's partials.
        const Geometry geometry{ .batches = 2, .head_size = 128, .context = 1024, .chunk = 64 };
        Stack<kPrecision, PerTokenKvFp8<>> stack( geometry );

        const BuildContext context = BuildContext( shape_t{ geometry.batches, geometry.context, ( geometry.heads + 2 * geometry.kv_heads ) * geometry.head_size },
            RuntimeMode::Inference, false )
            .withPrefillSize( geometry.chunk )
            .withAllocationGranularity( allocationGranularity( Device::Metal( 0 ) ) );

        // One KV head's K and V side by side, as the fused prefill expands them; the unfused pipeline uses the first half.
        const std::size_t expanded = 2 * static_cast<std::size_t>( geometry.context * geometry.head_size ) * 2;

        EXPECT_EQ( stack.attention.getMemoryStats().device_scratch_bytes, occupiedDeviceBytes( expanded, allocationGranularity( Device::Metal( 0 ) ) ) );
        EXPECT_EQ( stack.attention.getMemoryStats().device_scratch_bytes, stack.attention.getRequiredMemory( context ).device_scratch_bytes );

        // A request past the reservation throws, so these hold the footprint to what is asked: the whole cache attended, and a decode.
        stack.attention.getExecutionContext()->reserveScratch( expanded );

        for ( dim_t chunk = 0; chunk < 16; ++chunk )
        {
            EXPECT_LE( stack.errorOfStep( 64, chunk * 64, false ), kAttentionBar<kPrecision> ) << "chunk " << chunk;
        }

        EXPECT_LE( stack.errorOfStep( 1, 1023, true ), kAttentionBar<kPrecision> );
    }

    TEST( GqaMetalFp8Memory, ItsPredictionIsWhatABuildAllocatesAndIsLessThanTheUncompressedCache )
    {
        Stack<TensorDataType::FP16, PerTokenKvFp8<>> fp8( Geometry{ .head_size = 128 } );
        Stack<TensorDataType::FP16> uncompressed( Geometry{ .head_size = 128 } );

        const BuildContext context = BuildContext( shape_t{ 1, 64, 8 * 128 }, RuntimeMode::Inference, false )
            .withPrefillSize( 16 )
            .withAllocationGranularity( allocationGranularity( Device::Metal( 0 ) ) );

        const std::size_t state = fp8.attention.getMemoryStats().device_state_bytes;

        EXPECT_EQ( state, fp8.attention.getRequiredMemory( context ).device_state_bytes );
        EXPECT_LT( state, uncompressed.attention.getMemoryStats().device_state_bytes );
    }

    // -----------------------------------------------------------------------------------------------------------------
    // A sliding window's ring (SlidingWindowKvCache): the reference holds every position, so a row read from the wrong turn of the ring,
    // or a key past the window, misses the bar.
    // -----------------------------------------------------------------------------------------------------------------

    template<typename TPrecisionConstant>
    class GqaMetalRing : public ::testing::Test
    {
    };

    TYPED_TEST_SUITE( GqaMetalRing, Precisions, PrecisionNames );

    TYPED_TEST( GqaMetalRing, ChunksShorterThanTheWindowEqualToItAndPastIt )
    {
        // Rings of 52, 31 and 47 rows in a context of 256: each wraps several times over the chunks and decodes.
        expectChunksThenDecodes<TypeParam::value, SlidingWindowKvCache>( Geometry{ .context = 256, .chunk = 16, .window = 37 }, 6, 40 );
        expectChunksThenDecodes<TypeParam::value, SlidingWindowKvCache>( Geometry{ .context = 256, .chunk = 16, .window = 16 }, 6, 40 );
        expectChunksThenDecodes<TypeParam::value, SlidingWindowKvCache>( Geometry{ .context = 256, .chunk = 32, .window = 16 }, 4, 40 );
    }

    TYPED_TEST( GqaMetalRing, ADecodeBeforeAcrossAndAfterTheWrap )
    {
        // A ring of 20 rows, decoded from the first position on: each step to 60 is before, at or after a wrap.
        expectChunksThenDecodes<TypeParam::value, SlidingWindowKvCache>( Geometry{ .head_size = 128, .context = 128, .chunk = 8, .window = 13 }, 0, 60 );
    }

    TYPED_TEST( GqaMetalRing, TheHeadSizesGemmaUses )
    {
        for ( const dim_t head_size : { dim_t{ 256 }, dim_t{ 512 } } )
        {
            SCOPED_TRACE( std::format( "head of {}", head_size ) );
            expectChunksThenDecodes<TypeParam::value, SlidingWindowKvCache>(
                Geometry{ .heads = 4, .kv_heads = 2, .head_size = head_size, .context = 192, .chunk = 32, .window = 40 }, 4, 12 );
        }
    }

    TYPED_TEST( GqaMetalRing, AContextNoLongerThanTheRingIsTheUncompressedCache )
    {
        // window + chunk - 1 = 79 is past a context of 64, so the ring is the whole context.
        expectChunksThenDecodes<TypeParam::value, SlidingWindowKvCache>( Geometry{ .context = 64, .chunk = 16, .window = 64 }, 3, 16 );
    }

    TYPED_TEST( GqaMetalRing, RefusesAChunkPastTheOneItWasBuiltForAndNoWindow )
    {
        constexpr TensorDataType kPrecision = TypeParam::value;
        using TensorType = Tensor<kPrecision, MetalMemoryResource>;

        Stack<kPrecision, SlidingWindowKvCache> stack( Geometry{ .context = 256, .chunk = 16, .window = 16 } );

        TensorType q( Device::Metal( 0 ), shape_t{ 1, 17, 64 } );
        TensorType k( Device::Metal( 0 ), shape_t{ 1, 17, 32 } );
        TensorType v( Device::Metal( 0 ), shape_t{ 1, 17, 32 } );

        EXPECT_THROW( stack.attention.prefill( q, k, v, 0 ), std::invalid_argument );

        GroupedQueryAttention<DeviceType::Metal, kPrecision, SlidingWindowKvCache> unwindowed( "attention", GqaConfig( 64, 4, 2 ), Device::Metal( 0 ) );

        EXPECT_THROW( unwindowed.build( BuildContext( shape_t{ 1, 64, 128 }, RuntimeMode::Inference, false ).withPrefillSize( 16 ) ), std::invalid_argument );
    }

    TEST( GqaMetalRingMemory, ItsPredictionIsWhatABuildAllocatesAndIsTheRingsRows )
    {
        Stack<TensorDataType::FP16, SlidingWindowKvCache> ring( Geometry{ .head_size = 128, .context = 1024, .chunk = 64, .window = 128 } );
        Stack<TensorDataType::FP16> uncompressed( Geometry{ .head_size = 128, .context = 1024, .chunk = 64, .window = 128 } );

        const BuildContext context = BuildContext( shape_t{ 1, 1024, 8 * 128 }, RuntimeMode::Inference, false )
            .withPrefillSize( 64 )
            .withAllocationGranularity( allocationGranularity( Device::Metal( 0 ) ) );

        const std::size_t state = ring.attention.getMemoryStats().device_state_bytes;

        // The ring is window + chunk - 1 = 191 rows where the whole cache is 1024: K and V, two KV heads, 128 FP16 channels a row. The
        // component's own outputs are the same either way. Both caches are under the size that rounds to the granularity.
        EXPECT_EQ( state, ring.attention.getRequiredMemory( context ).device_state_bytes );
        EXPECT_EQ( uncompressed.attention.getMemoryStats().device_state_bytes - state, std::size_t{ 2 * 2 * ( 1024 - 191 ) * 128 * 2 } );
    }

    // -----------------------------------------------------------------------------------------------------------------
    // The fused prefill (MetalBackend.md section 4.5), held to the same reference and bars as the unfused pipeline, at the geometries
    // of the models and through every cache. Its decodes run the same kernels as an unfused stack's, after a fused prefill wrote the cache.
    // -----------------------------------------------------------------------------------------------------------------

    template<typename TPrecisionConstant>
    class GqaMetalFused : public ::testing::Test
    {
    };

    TYPED_TEST_SUITE( GqaMetalFused, Precisions, PrecisionNames );

    TYPED_TEST( GqaMetalFused, LlamasGeometries )
    {
        // Four query heads to a KV head (3.1 8B), and three (3.2 3B), at a head of 128.
        expectChunksThenDecodes<TypeParam::value>( Geometry{ .heads = 8, .kv_heads = 2, .head_size = 128, .context = 512, .chunk = 64 }, 4, 2, true );
        expectChunksThenDecodes<TypeParam::value>( Geometry{ .heads = 6, .kv_heads = 2, .head_size = 128, .context = 512, .chunk = 64 }, 4, 2, true );
    }

    TYPED_TEST( GqaMetalFused, QwensFullAttention )
    {
        expectChunksThenDecodes<TypeParam::value>( Geometry{ .heads = 6, .kv_heads = 1, .head_size = 256, .context = 256, .chunk = 64 }, 3, 2, true );
    }

    TYPED_TEST( GqaMetalFused, GemmasGlobalLayers )
    {
        expectChunksThenDecodes<TypeParam::value>( Geometry{ .heads = 16, .kv_heads = 1, .head_size = 512, .context = 256, .chunk = 64 }, 3, 2, true );
    }

    TYPED_TEST( GqaMetalFused, GemmasSlidingLayersOnTheRing )
    {
        // Rings of 103 and 71 rows, each wrapped several times over the chunks.
        expectChunksThenDecodes<TypeParam::value, SlidingWindowKvCache>(
            Geometry{ .heads = 4, .kv_heads = 2, .head_size = 256, .context = 384, .chunk = 64, .window = 40 }, 5, 4, true );
        expectChunksThenDecodes<TypeParam::value, SlidingWindowKvCache>(
            Geometry{ .heads = 4, .kv_heads = 2, .head_size = 128, .context = 384, .chunk = 32, .window = 40 }, 9, 4, true );
    }

    TYPED_TEST( GqaMetalFused, AWrappedRingWhoseWindowHoldsWholeTiles )
    {
        // A window of 100 in a ring of 131 rows: once wrapped, some tiles sit inside every row's window and before every row's
        // position by row number, yet hold positions after them; only the ring's own mapping tells them apart.
        expectChunksThenDecodes<TypeParam::value, SlidingWindowKvCache>(
            Geometry{ .heads = 4, .kv_heads = 2, .head_size = 128, .context = 512, .chunk = 32, .window = 100 }, 12, 4, true );
        expectChunksThenDecodes<TypeParam::value, SlidingWindowKvCache>(
            Geometry{ .heads = 4, .kv_heads = 2, .head_size = 256, .context = 512, .chunk = 64, .window = 200 }, 7, 4, true );
    }

    TYPED_TEST( GqaMetalFused, AWindowOverTheWholeCache )
    {
        expectChunksThenDecodes<TypeParam::value>( Geometry{ .heads = 8, .kv_heads = 2, .head_size = 128, .context = 256, .chunk = 32, .window = 37 }, 5, 3, true );
    }

    TYPED_TEST( GqaMetalFused, ChunksOffTheTilesAndShorterThanOne )
    {
        // 67 positions leave a part block of rows; chunks of 5, 3 and 1 attend fewer keys than a tile reads.
        expectChunksThenDecodes<TypeParam::value>( Geometry{ .heads = 8, .kv_heads = 2, .head_size = 128, .context = 256, .chunk = 67 }, 2, 1, true );

        constexpr TensorDataType kPrecision = TypeParam::value;

        Stack<kPrecision> stack( Geometry{ .heads = 8, .kv_heads = 2, .head_size = 128, .context = 128, .chunk = 16 }, true );

        EXPECT_LE( stack.errorOfStep( 5, 0, false ), kAttentionBar<kPrecision> );
        EXPECT_LE( stack.errorOfStep( 3, 5, false ), kAttentionBar<kPrecision> );
        EXPECT_LE( stack.errorOfStep( 1, 8, false ), kAttentionBar<kPrecision> );
        EXPECT_LE( stack.errorOfStep( 16, 9, false ), kAttentionBar<kPrecision> );
        EXPECT_LE( stack.errorOfStep( 1, 25, true ), kAttentionBar<kPrecision> );
    }

    TYPED_TEST( GqaMetalFused, MoreThanOneBatch )
    {
        expectChunksThenDecodes<TypeParam::value>( Geometry{ .batches = 2, .heads = 8, .kv_heads = 2, .head_size = 128, .context = 128, .chunk = 32 }, 2, 2, true );
    }

    TYPED_TEST( GqaMetalFused, APartBlockOfRowsWritesOnlyItsOwnBatch )
    {
        // Five positions leave eleven rows of a 16-row block empty; written, they would land on the next batch's first rows.
        expectChunksThenDecodes<TypeParam::value>( Geometry{ .batches = 3, .heads = 8, .kv_heads = 2, .head_size = 128, .context = 64, .chunk = 5 }, 8, 1, true );
        expectChunksThenDecodes<TypeParam::value>( Geometry{ .batches = 3, .heads = 16, .kv_heads = 1, .head_size = 512, .context = 64, .chunk = 5 }, 4, 1, true );
    }

    TYPED_TEST( GqaMetalFused, AHeldPromptOfFifteenHundredPositions )
    {
        // Three chunks of 512 after a first: the last attends 2048 keys, 64 tiles.
        expectChunksThenDecodes<TypeParam::value>( Geometry{ .heads = 8, .kv_heads = 2, .head_size = 128, .context = 2112, .chunk = 512 }, 4, 1, true );
    }

    TYPED_TEST( GqaMetalFused, AnFp8Cache )
    {
        expectChunksThenDecodes<TypeParam::value, PerTokenKvFp8<>>(
            Geometry{ .heads = 8, .kv_heads = 2, .head_size = 128, .context = 256, .chunk = 64 }, 3, 2, true );
        expectChunksThenDecodes<TypeParam::value, PerTokenKvFp8<>>(
            Geometry{ .batches = 2, .heads = 16, .kv_heads = 1, .head_size = 512, .context = 128, .chunk = 32 }, 3, 2, true );
    }

    TYPED_TEST( GqaMetalFused, ALaterChunkOverwritesAnEarlierOneFromTheSameOffset )
    {
        constexpr TensorDataType kPrecision = TypeParam::value;

        Stack<kPrecision> stack( Geometry{ .heads = 8, .kv_heads = 2, .head_size = 128, .context = 128, .chunk = 32 }, true );

        EXPECT_LE( stack.errorOfStep( 32, 0, false ), kAttentionBar<kPrecision> );
        EXPECT_LE( stack.errorOfStep( 32, 32, false ), kAttentionBar<kPrecision> );
        EXPECT_LE( stack.errorOfStep( 32, 0, false ), kAttentionBar<kPrecision> );
        EXPECT_LE( stack.errorOfStep( 1, 32, true ), kAttentionBar<kPrecision> );
    }

    TYPED_TEST( GqaMetalFused, RefusesWhatItDoesNotServe )
    {
        constexpr TensorDataType kPrecision = TypeParam::value;
        using TensorType = Tensor<kPrecision, MetalMemoryResource>;

        EXPECT_TRUE( ( GroupedQueryAttention<DeviceType::Metal, kPrecision>::supportsFlashPrefill( 128 ) ) );
        EXPECT_TRUE( ( GroupedQueryAttention<DeviceType::Metal, kPrecision>::supportsFlashPrefill( 512 ) ) );
        EXPECT_FALSE( ( GroupedQueryAttention<DeviceType::Metal, kPrecision>::supportsFlashPrefill( 64 ) ) );

        // A head the kernel has no instance for, and an unfused prefill with no score buffers.
        Stack<kPrecision> small_head( Geometry{}, true );
        Stack<kPrecision> unsized( Geometry{ .heads = 8, .kv_heads = 2, .head_size = 128, .context = 64, .chunk = 16 }, true );

        unsized.attention.setUseFlashPrefill( false );

        TensorType q( Device::Metal( 0 ), shape_t{ 1, 4, 64 } );
        TensorType k( Device::Metal( 0 ), shape_t{ 1, 4, 32 } );
        TensorType v( Device::Metal( 0 ), shape_t{ 1, 4, 32 } );

        TensorType wide_q( Device::Metal( 0 ), shape_t{ 1, 4, 8 * 128 } );
        TensorType wide_k( Device::Metal( 0 ), shape_t{ 1, 4, 2 * 128 } );
        TensorType wide_v( Device::Metal( 0 ), shape_t{ 1, 4, 2 * 128 } );

        EXPECT_THROW( small_head.attention.prefill( q, k, v, 0 ), std::logic_error );
        EXPECT_THROW( unsized.attention.prefill( wide_q, wide_k, wide_v, 0 ), std::logic_error );
    }

    TYPED_TEST( GqaMetalFused, AContextShorterThanATile )
    {
        // A tile reads 64 rows; contexts of 16 and 32, each head size, the cache built a tile long and only the context's rows written.
        for ( const dim_t head_size : { dim_t{ 128 }, dim_t{ 256 }, dim_t{ 512 } } )
        {
            SCOPED_TRACE( std::format( "head of {}", head_size ) );
            expectChunksThenDecodes<TypeParam::value>( Geometry{ .heads = 4, .kv_heads = 2, .head_size = head_size, .context = 16, .chunk = 8 }, 2, 0, true );
            expectChunksThenDecodes<TypeParam::value>( Geometry{ .heads = 4, .kv_heads = 2, .head_size = head_size, .context = 32, .chunk = 16 }, 1, 16, true );
        }

        expectChunksThenDecodes<TypeParam::value, SlidingWindowKvCache>(
            Geometry{ .heads = 4, .kv_heads = 2, .head_size = 256, .context = 32, .chunk = 8, .window = 12 }, 3, 8, true );
    }

    // -----------------------------------------------------------------------------------------------------------------
    // The unfused prefill a block of query positions at a time (Archived/Dnn/Compute/Devices/Metal/MetalGlobalAttentionPrefill.md section 7): score buffers
    // that hold fewer rows than the chunk, held to the same reference and bars. A block that reads another block's rows of Q, writes
    // another's rows of the output, or attends from another's offset misses them.
    // -----------------------------------------------------------------------------------------------------------------

    template<typename TPrecisionConstant>
    class GqaMetalBlocks : public ::testing::Test
    {
    };

    TYPED_TEST_SUITE( GqaMetalBlocks, Precisions, PrecisionNames );

    TYPED_TEST( GqaMetalBlocks, GemmasGlobalLayersAtTheFloorAndAWholeChunk )
    {
        // Two blocks of 32 a chunk, the floor a plan gives, then one block that is the chunk.
        expectChunksThenDecodes<TypeParam::value>(
            Geometry{ .heads = 16, .kv_heads = 1, .head_size = 512, .context = 256, .chunk = 64, .score_rows = 32 }, 3, 2 );
        expectChunksThenDecodes<TypeParam::value>(
            Geometry{ .heads = 16, .kv_heads = 1, .head_size = 512, .context = 256, .chunk = 64, .score_rows = 64 }, 3, 2 );
    }

    TYPED_TEST( GqaMetalBlocks, ABlockThatDoesNotDivideTheChunk )
    {
        // 67 positions in blocks of 24 leave a last block of 19; in blocks of 5, rows off every tile.
        expectChunksThenDecodes<TypeParam::value>( Geometry{ .context = 256, .chunk = 67, .score_rows = 24 }, 3, 1 );
        expectChunksThenDecodes<TypeParam::value>( Geometry{ .head_size = 128, .context = 256, .chunk = 67, .score_rows = 5 }, 3, 1 );
    }

    TYPED_TEST( GqaMetalBlocks, MoreThanOneBatchAndMoreThanOneKvHead )
    {
        expectChunksThenDecodes<TypeParam::value>( Geometry{ .batches = 3, .chunk = 16, .score_rows = 8 }, 3, 2 );
        expectChunksThenDecodes<TypeParam::value>(
            Geometry{ .batches = 2, .heads = 16, .kv_heads = 1, .head_size = 512, .context = 128, .chunk = 32, .score_rows = 8 }, 3, 1 );
        expectChunksThenDecodes<TypeParam::value>(
            Geometry{ .batches = 2, .heads = 6, .kv_heads = 2, .head_size = 128, .context = 128, .chunk = 32, .score_rows = 12 }, 3, 1 );
    }

    TYPED_TEST( GqaMetalBlocks, AChunkShorterThanABlockAndOneLonger )
    {
        constexpr TensorDataType kPrecision = TypeParam::value;

        Stack<kPrecision> stack( Geometry{ .heads = 8, .kv_heads = 2, .head_size = 128, .context = 128, .chunk = 32, .score_rows = 8 } );

        EXPECT_LE( stack.errorOfStep( 5, 0, false ), kAttentionBar<kPrecision> );
        EXPECT_LE( stack.errorOfStep( 8, 5, false ), kAttentionBar<kPrecision> );
        EXPECT_LE( stack.errorOfStep( 9, 13, false ), kAttentionBar<kPrecision> );
        EXPECT_LE( stack.errorOfStep( 32, 22, false ), kAttentionBar<kPrecision> );
        EXPECT_LE( stack.errorOfStep( 1, 54, true ), kAttentionBar<kPrecision> );
    }

    TYPED_TEST( GqaMetalBlocks, AWindowAndTheRing )
    {
        // The whole chunk is in the ring before its first block attends: a block must not take a row a later block's position holds.
        expectChunksThenDecodes<TypeParam::value>( Geometry{ .context = 160, .chunk = 32, .window = 37, .score_rows = 8 }, 4, 3 );
        expectChunksThenDecodes<TypeParam::value, SlidingWindowKvCache>(
            Geometry{ .context = 256, .chunk = 32, .window = 16, .score_rows = 8 }, 6, 8 );
        expectChunksThenDecodes<TypeParam::value, SlidingWindowKvCache>(
            Geometry{ .heads = 4, .kv_heads = 2, .head_size = 256, .context = 192, .chunk = 32, .window = 40, .score_rows = 12 }, 5, 4 );
    }

    TYPED_TEST( GqaMetalBlocks, AnFp8Cache )
    {
        expectChunksThenDecodes<TypeParam::value, PerTokenKvFp8<>>(
            Geometry{ .batches = 2, .heads = 8, .kv_heads = 2, .head_size = 128, .context = 128, .chunk = 32, .score_rows = 8 }, 3, 2 );
    }

    TYPED_TEST( GqaMetalBlocks, PrefersUnfusedOnlyAtAHeadOf512OverAnUncompressedCache )
    {
        constexpr TensorDataType kPrecision = TypeParam::value;

        EXPECT_TRUE( ( GroupedQueryAttention<DeviceType::Metal, kPrecision>::prefersUnfusedPrefill( 512 ) ) );
        EXPECT_FALSE( ( GroupedQueryAttention<DeviceType::Metal, kPrecision>::prefersUnfusedPrefill( 256 ) ) );
        EXPECT_FALSE( ( GroupedQueryAttention<DeviceType::Metal, kPrecision>::prefersUnfusedPrefill( 128 ) ) );
        EXPECT_FALSE( ( GroupedQueryAttention<DeviceType::Metal, kPrecision, PerTokenKvFp8<>>::prefersUnfusedPrefill( 512 ) ) );
        EXPECT_TRUE( ( GroupedQueryAttention<DeviceType::Metal, kPrecision>::supportsFlashPrefill( 512 ) ) );
    }

    TYPED_TEST( GqaMetalBlocks, RefusesScoreBuffersNarrowerThanTheContext )
    {
        constexpr TensorDataType kPrecision = TypeParam::value;
        using TensorType = Tensor<kPrecision, MetalMemoryResource>;

        const Geometry geometry{};
        Stack<kPrecision> stack( geometry );

        // The same stack over score buffers half the context wide, whose rows the op would stride past.
        auto narrow = makeGqaWorkspace<DeviceType::Metal, kPrecision>( Device::Metal( 0 ), geometry.batches, geometry.heads,
            geometry.head_size, geometry.context, geometry.chunk, geometry.chunk, geometry.context / 2, "narrow." );

        stack.attention.setState( narrow.state() );

        TensorType q( Device::Metal( 0 ), shape_t{ 1, 4, 64 } );
        TensorType k( Device::Metal( 0 ), shape_t{ 1, 4, 32 } );
        TensorType v( Device::Metal( 0 ), shape_t{ 1, 4, 32 } );

        EXPECT_THROW( stack.attention.prefill( q, k, v, 0 ), std::logic_error );
    }

    TYPED_TEST( GqaMetalBlocks, TheSoftmaxInPlaceGivesTheValuesOfTwoBuffersToTheBit )
    {
        constexpr TensorDataType kPrecision = TypeParam::value;
        using TensorType = Tensor<kPrecision, MetalMemoryResource>;

        for ( const Geometry& geometry : {
            Geometry{ .batches = 2, .context = 128, .chunk = 36, .window = 0, .score_rows = 12 },
            Geometry{ .heads = 16, .kv_heads = 1, .head_size = 512, .context = 256, .chunk = 64, .score_rows = 32 },
            Geometry{ .context = 160, .chunk = 32, .window = 37 } } )
        {
            SCOPED_TRACE( std::format( "head of {}, chunk of {}", geometry.head_size, geometry.chunk ) );

            Stack<kPrecision> in_place( geometry );
            Stack<kPrecision> two_buffers( geometry );

            ASSERT_EQ( in_place.workspace.att, nullptr );

            // A second buffer of the scores' shape for the attention, as before the softmax ran in place.
            TensorType attention( Device::Metal( 0 ), in_place.workspace.preatt->shape(), "attention" );
            GqaState second;
            second.att = &attention;
            two_buffers.attention.setState( second );

            const dim_t tokens = geometry.chunk;
            const auto q_count = static_cast<std::size_t>( geometry.batches * tokens * geometry.heads * geometry.head_size );
            const auto kv_count = static_cast<std::size_t>( geometry.batches * tokens * geometry.kv_heads * geometry.head_size );

            for ( dim_t chunk = 0; chunk < 3; ++chunk )
            {
                const std::vector<float> q_values = randomValues( q_count, 901 + 3 * static_cast<std::uint32_t>( chunk ), 0.5f );
                const std::vector<float> k_values = randomValues( kv_count, 902 + 3 * static_cast<std::uint32_t>( chunk ), 0.5f );
                const std::vector<float> v_values = randomValues( kv_count, 903 + 3 * static_cast<std::uint32_t>( chunk ), 0.5f );

                std::array<std::vector<float>, 2> outputs;
                std::size_t which = 0;

                for ( Stack<kPrecision>* const stack : { &in_place, &two_buffers } )
                {
                    TensorType q = metalTensor<kPrecision>( q_values, shape_t{ geometry.batches, tokens, geometry.heads * geometry.head_size } );
                    TensorType k = metalTensor<kPrecision>( k_values, shape_t{ geometry.batches, tokens, geometry.kv_heads * geometry.head_size } );
                    TensorType v = metalTensor<kPrecision>( v_values, shape_t{ geometry.batches, tokens, geometry.kv_heads * geometry.head_size } );

                    auto& output = stack->attention.prefill( q, k, v, chunk * tokens );

                    stack->attention.synchronize();
                    outputs[which++] = readFloats<kPrecision>( output );
                }

                ASSERT_EQ( outputs[0].size(), outputs[1].size() );

                std::size_t differing = 0;
                double magnitude = 0.0;

                for ( std::size_t i = 0; i < outputs[0].size(); ++i )
                {
                    differing += outputs[0][i] != outputs[1][i] ? 1 : 0;
                    magnitude += std::fabs( static_cast<double>( outputs[0][i] ) );
                }

                EXPECT_EQ( differing, 0u ) << "of " << outputs[0].size() << " outputs, chunk " << chunk;
                EXPECT_GT( magnitude, 0.0 ) << "chunk " << chunk << " wrote nothing";
            }
        }
    }

    TEST( GqaMetalBlocksWorkspace, HoldsTheBlocksRowsAndRefusesABlockThatIsNotOneOfTheChunk )
    {
        const auto workspace = makeGqaWorkspace<DeviceType::Metal, TensorDataType::FP16>( Device::Metal( 0 ), 1, 4, 16, 64, 16, 8, 64, "blocks." );

        EXPECT_EQ( workspace.preatt->shape(), ( shape_t{ 1, 4, 8, 64 } ) );
        EXPECT_EQ( workspace.q_permute->shape(), ( shape_t{ 1, 4, 16, 16 } ) );
        EXPECT_EQ( workspace.deviceStorageBytes(),
            ( gqaWorkspaceDeviceBytes<DeviceType::Metal, TensorDataType::FP16>( allocationGranularity( Device::Metal( 0 ) ), 1, 4, 16, 64, 16, 8, 64 ) ) );

        // One score buffer: the softmax runs in place.
        EXPECT_EQ( workspace.att, nullptr );

        EXPECT_THROW( ( makeGqaWorkspace<DeviceType::Metal, TensorDataType::FP16>( Device::Metal( 0 ), 1, 4, 16, 64, 16, 17, 64, "long." ) ),
            std::invalid_argument );
        EXPECT_THROW( ( makeGqaWorkspace<DeviceType::Metal, TensorDataType::FP16>( Device::Metal( 0 ), 1, 4, 16, 64, 16, 0, 64, "none." ) ),
            std::invalid_argument );
    }

    TEST( GqaMetalRingRows, TheRingExistsAtFp16AndBf16Only )
    {
        EXPECT_TRUE( ( OperationSupported<OperationType::GroupedQueryAttentionOp, DeviceType::Metal, TensorDataType::FP16, SlidingWindowKvCache> ) );
        EXPECT_TRUE( ( OperationSupported<OperationType::GroupedQueryAttentionOp, DeviceType::Metal, TensorDataType::BF16, SlidingWindowKvCache> ) );
        EXPECT_FALSE( ( OperationSupported<OperationType::GroupedQueryAttentionOp, DeviceType::Metal, TensorDataType::FP32, SlidingWindowKvCache> ) );
    }

    // -----------------------------------------------------------------------------------------------------------------
    // A decode of several tokens in a row (MetalBackend.md section 4.6, Gemma4Mtp.md 4.7): each token at its own position, against the
    // reference, and equal to the bit to the same tokens decoded one at a time, since each token's sums run as its own decode's do.
    // -----------------------------------------------------------------------------------------------------------------

    namespace
    {
        /// Rows [first, first + count) of each batch of a [B, T, width] tensor's values.
        std::vector<float> tokenRows( std::span<const float> values, dim_t batches, dim_t tokens, dim_t width, dim_t first, dim_t count )
        {
            std::vector<float> rows;

            for ( dim_t b = 0; b < batches; ++b )
            {
                const auto start = values.begin() + static_cast<std::ptrdiff_t>( ( b * tokens + first ) * width );

                rows.insert( rows.end(), start, start + static_cast<std::ptrdiff_t>( count * width ) );
            }

            return rows;
        }

        /// One decode call of `count` of `tokens` tokens from `first`, its output as floats.
        template<TensorDataType TPrecision, typename TKvPolicy>
        std::vector<float> decodeCall( Stack<TPrecision, TKvPolicy>& stack, std::span<const float> q, std::span<const float> k,
            std::span<const float> v, dim_t tokens, dim_t position, dim_t first, dim_t count )
        {
            const Geometry& g = stack.shape;
            const auto qs = tokenRows( q, g.batches, tokens, g.heads * g.head_size, first, count );
            const auto ks = tokenRows( k, g.batches, tokens, g.kv_heads * g.head_size, first, count );
            const auto vs = tokenRows( v, g.batches, tokens, g.kv_heads * g.head_size, first, count );

            auto q_tensor = metalTensor<TPrecision>( qs, shape_t{ g.batches, count, g.heads * g.head_size } );
            auto k_tensor = metalTensor<TPrecision>( ks, shape_t{ g.batches, count, g.kv_heads * g.head_size } );
            auto v_tensor = metalTensor<TPrecision>( vs, shape_t{ g.batches, count, g.kv_heads * g.head_size } );

            stack.attention.getExecutionContext()->setDecodePosition( position + first );

            auto& output = stack.attention.decode( q_tensor, k_tensor, v_tensor, position + first );

            stack.attention.synchronize();

            return readFloats<TPrecision>( output );
        }

        /**
         * Two stacks given the same chunks, then `tokens` tokens from `position`: one at a time into the first, in one call into the
         * second. Every output equal, the one call's within the reference's bar, and a decode after them in each equal, which reads the
         * rows the one call wrote.
         */
        template<TensorDataType TPrecision, typename TKvPolicy = NoKvCompression>
        void expectOneCallEqualsOneAtATime( Geometry geometry, dim_t chunks, dim_t tokens )
        {
            geometry.decode_tokens = tokens;

            Stack<TPrecision, TKvPolicy> one_at_a_time( geometry );
            Stack<TPrecision, TKvPolicy> one_call( geometry );

            dim_t position = 0;

            // The chunks that write the history are held to the reference too, so a wrong cache cannot pass as two equal ones.
            for ( dim_t c = 0; c < chunks; ++c )
            {
                EXPECT_LE( one_at_a_time.errorOfStep( geometry.chunk, position, false ), kAttentionBar<TPrecision> ) << "chunk " << c;
                EXPECT_LE( one_call.errorOfStep( geometry.chunk, position, false ), kAttentionBar<TPrecision> ) << "chunk " << c;
                position += geometry.chunk;
            }

            const auto q_count = static_cast<std::size_t>( geometry.batches * tokens * geometry.heads * geometry.head_size );
            const auto kv_count = static_cast<std::size_t>( geometry.batches * tokens * geometry.kv_heads * geometry.head_size );
            const std::vector<float> q = randomValues( q_count, 501, 0.5f );
            const std::vector<float> k = randomValues( kv_count, 502, 0.5f );
            const std::vector<float> v = randomValues( kv_count, 503, 0.5f );

            const auto stored_k = asStored<TPrecision>( std::span<const float>( k ) );
            const auto stored_v = asStored<TPrecision>( std::span<const float>( v ) );

            one_at_a_time.remember( stored_k, stored_v, tokens, position );
            one_call.remember( stored_k, stored_v, tokens, position );

            const dim_t width = geometry.heads * geometry.head_size;
            std::vector<float> expected( q_count );

            for ( dim_t t = 0; t < tokens; ++t )
            {
                const std::vector<float> row = decodeCall( one_at_a_time, q, k, v, tokens, position, t, 1 );

                for ( dim_t b = 0; b < geometry.batches; ++b )
                {
                    std::copy_n( row.begin() + static_cast<std::ptrdiff_t>( b * width ), width,
                        expected.begin() + static_cast<std::ptrdiff_t>( ( b * tokens + t ) * width ) );
                }
            }

            const std::vector<float> produced = decodeCall( one_call, q, k, v, tokens, position, 0, tokens );

            ASSERT_EQ( produced.size(), expected.size() );

            std::size_t differing = 0;

            for ( std::size_t i = 0; i < expected.size(); ++i )
            {
                differing += produced[i] != expected[i] ? 1 : 0;
            }

            EXPECT_EQ( differing, 0u ) << "of " << expected.size() << " outputs";

            const auto stored_q = asStored<TPrecision>( std::span<const float>( q ) );

            EXPECT_LE( relativeError( produced, one_call.reference( stored_q, tokens, position, true ) ), kAttentionBar<TPrecision> );

            const double after_one_at_a_time = one_at_a_time.errorOfStep( 1, position + tokens, true );
            const double after_one_call = one_call.errorOfStep( 1, position + tokens, true );

            EXPECT_EQ( after_one_call, after_one_at_a_time ) << "the decode after them read other rows";
            EXPECT_LE( after_one_call, kAttentionBar<TPrecision> );
        }
    }

    template<typename TPrecisionConstant>
    class GqaMetalDecodeTokens : public ::testing::Test
    {
    };

    TYPED_TEST_SUITE( GqaMetalDecodeTokens, Precisions, PrecisionNames );

    TYPED_TEST( GqaMetalDecodeTokens, ARoundOfEveryLengthUpToEight )
    {
        for ( const dim_t tokens : { dim_t{ 1 }, dim_t{ 2 }, dim_t{ 5 }, dim_t{ 8 } } )
        {
            SCOPED_TRACE( std::format( "{} tokens", tokens ) );
            expectOneCallEqualsOneAtATime<TypeParam::value>( Geometry{ .context = 128 }, 3, tokens );
        }
    }

    TYPED_TEST( GqaMetalDecodeTokens, TheModelsHeadSizesAndGroupings )
    {
        // Gemma 4's global layer, 16 query heads to one KV head at 512 channels; its sliding layer, 2 to a KV head at 256; Llama's 128.
        expectOneCallEqualsOneAtATime<TypeParam::value>( Geometry{ .heads = 16, .kv_heads = 1, .head_size = 512, .context = 96, .chunk = 32 }, 2, 5 );
        expectOneCallEqualsOneAtATime<TypeParam::value>( Geometry{ .heads = 4, .kv_heads = 2, .head_size = 256, .context = 96, .chunk = 32 }, 2, 5 );
        expectOneCallEqualsOneAtATime<TypeParam::value>( Geometry{ .heads = 8, .kv_heads = 2, .head_size = 128, .context = 96, .chunk = 32 }, 2, 8 );
    }

    TYPED_TEST( GqaMetalDecodeTokens, MoreThanOneBatch )
    {
        expectOneCallEqualsOneAtATime<TypeParam::value>( Geometry{ .batches = 2, .context = 96 }, 2, 4 );
    }

    TYPED_TEST( GqaMetalDecodeTokens, AWindowEachTokenCutsAtItsOwnPosition )
    {
        expectOneCallEqualsOneAtATime<TypeParam::value>( Geometry{ .context = 96, .window = 7 }, 3, 6 );
    }

    TYPED_TEST( GqaMetalDecodeTokens, TheRingBeforeAcrossAndAfterItsWrap )
    {
        // The ring holds one fused tile, 64 rows, past its 13 + 16 - 1: a round from 16 sits before the wrap, from 64 at it, from 96 after.
        for ( const dim_t chunks : { dim_t{ 1 }, dim_t{ 4 }, dim_t{ 6 } } )
        {
            SCOPED_TRACE( std::format( "after {} chunks", chunks ) );
            expectOneCallEqualsOneAtATime<TypeParam::value, SlidingWindowKvCache>(
                Geometry{ .heads = 4, .kv_heads = 2, .head_size = 256, .context = 128, .chunk = 16, .window = 13 }, chunks, 8 );
        }
    }

    TYPED_TEST( GqaMetalDecodeTokens, AnFp8Cache )
    {
        expectOneCallEqualsOneAtATime<TypeParam::value, PerTokenKvFp8<>>( Geometry{ .heads = 16, .kv_heads = 1, .head_size = 512, .context = 96, .chunk = 32 }, 2, 4 );
    }

    TYPED_TEST( GqaMetalDecodeTokens, RefusesMoreTokensThanBuiltForOrTheRingKeeps )
    {
        constexpr TensorDataType kPrecision = TypeParam::value;
        using TensorType = Tensor<kPrecision, MetalMemoryResource>;

        Stack<kPrecision> stack( Geometry{ .decode_tokens = 4 } );

        stack.errorOfStep( 16, 0, false );

        TensorType q( Device::Metal( 0 ), shape_t{ 1, 5, 64 } );
        TensorType k( Device::Metal( 0 ), shape_t{ 1, 5, 32 } );
        TensorType v( Device::Metal( 0 ), shape_t{ 1, 5, 32 } );

        stack.attention.getExecutionContext()->setDecodePosition( 16 );

        EXPECT_THROW( stack.attention.decode( q, k, v, 16 ), std::invalid_argument );

        // A ring of 4 + 4 - 1 = 7 rows keeps a window of 4 for 4 tokens; 5 would write over a key the first still attends.
        Stack<kPrecision, SlidingWindowKvCache> ring( Geometry{ .context = 64, .chunk = 4, .window = 4, .decode_tokens = 5 } );

        ring.errorOfStep( 4, 0, false );
        ring.attention.getExecutionContext()->setDecodePosition( 4 );

        EXPECT_THROW( ring.attention.decode( q, k, v, 4 ), std::invalid_argument );
    }

    TYPED_TEST( GqaMetalDecodeTokens, AsksForScratchForEveryTokensPartials )
    {
        constexpr TensorDataType kPrecision = TypeParam::value;

        const Geometry geometry{ .batches = 2, .decode_tokens = 5 };
        Stack<kPrecision> stack( geometry );

        const std::size_t partials = static_cast<std::size_t>( geometry.batches * geometry.decode_tokens * geometry.heads ) * 32
            * static_cast<std::size_t>( geometry.head_size + 2 ) * sizeof( float );

        EXPECT_EQ( stack.attention.getMemoryStats().device_scratch_bytes, occupiedDeviceBytes( partials, allocationGranularity( Device::Metal( 0 ) ) ) );
    }

    TYPED_TEST( GqaMetalDecodeTokens, ARingRewindsOnlyAsFarAsItsRowsStillHoldTheWindow )
    {
        constexpr TensorDataType kPrecision = TypeParam::value;

        // 16 + 16 - 1 = 31 rows in a context of 256: 15 positions past the window may be dropped, not 16.
        Stack<kPrecision, SlidingWindowKvCache> ring( Geometry{ .context = 256, .chunk = 16, .window = 16 } );

        ring.errorOfStep( 16, 0, false );
        ring.errorOfStep( 16, 16, false );

        EXPECT_TRUE( ring.attention.rewindKvCache( 17, 32 ) );
        EXPECT_FALSE( ring.attention.rewindKvCache( 16, 32 ) );

        // A ring as long as the context holds every position.
        Stack<kPrecision, SlidingWindowKvCache> whole( Geometry{ .context = 64, .chunk = 16, .window = 64 } );

        whole.errorOfStep( 16, 0, false );
        whole.errorOfStep( 16, 16, false );

        EXPECT_TRUE( whole.attention.rewindKvCache( 0, 32 ) );
    }

    // -----------------------------------------------------------------------------------------------------------------
    // A reader of another layer's cache (MetalBackend.md section 4.6, Gemma4Mtp.md 4.3): a query at position p over the keys through
    // p - 1, as the reference computes for that query at p - 1, and nothing written.
    // -----------------------------------------------------------------------------------------------------------------

    namespace
    {
        template<TensorDataType TPrecision, typename TKvPolicy = NoKvCompression>
        void expectAReaderAttendsTheKeysBeforeIt( const Geometry& geometry, dim_t chunks, dim_t decodes )
        {
            using TensorType = Tensor<TPrecision, MetalMemoryResource>;
            using ReaderType = Metal::Gqa::MetalSharedKvAttentionOp<TPrecision>;

            Stack<TPrecision, TKvPolicy> stack( geometry );

            dim_t position = 0;

            for ( dim_t c = 0; c < chunks; ++c )
            {
                EXPECT_LE( stack.errorOfStep( geometry.chunk, position, false ), kAttentionBar<TPrecision> ) << "chunk " << c;
                position += geometry.chunk;
            }

            for ( dim_t d = 0; d < decodes; ++d )
            {
                EXPECT_LE( stack.errorOfStep( 1, position, true ), kAttentionBar<TPrecision> ) << "decode at " << position;
                ++position;
            }

            const dim_t width = geometry.heads * geometry.head_size;
            const GqaConfig config = GqaConfig( width, geometry.heads, geometry.kv_heads ).withWindow( geometry.window );

            ReaderType reader( stack.attention.getExecutionContext(), config );
            reader.build( BuildContext( shape_t{ geometry.batches, geometry.context, width }, RuntimeMode::Inference, false ) );

            const auto q_count = static_cast<std::size_t>( geometry.batches * width );
            const std::vector<float> q = randomValues( q_count, 601, 0.5f );

            TensorType q_tensor = metalTensor<TPrecision>( q, shape_t{ geometry.batches, 1, width } );
            TensorType output( Device::Metal( 0 ), shape_t{ geometry.batches, 1, width } );

            // The reader's query sits at the next position, which holds no key yet.
            stack.attention.getExecutionContext()->setDecodePosition( position );
            reader.decode( q_tensor, stack.attention.getKvCacheView(), output );
            stack.attention.synchronize();

            const auto stored_q = asStored<TPrecision>( std::span<const float>( q ) );

            EXPECT_LE( relativeError( readFloats<TPrecision>( output ), stack.reference( stored_q, 1, position - 1, true ) ), kAttentionBar<TPrecision> );

            // It wrote nothing: the next decode of the layer that owns the cache still matches the reference.
            EXPECT_LE( stack.errorOfStep( 1, position, true ), kAttentionBar<TPrecision> );
        }
    }

    template<typename TPrecisionConstant>
    class GqaMetalSharedKv : public ::testing::Test
    {
    };

    TYPED_TEST_SUITE( GqaMetalSharedKv, Precisions, PrecisionNames );

    TYPED_TEST( GqaMetalSharedKv, AttendsTheKeysBeforeItsPosition )
    {
        expectAReaderAttendsTheKeysBeforeIt<TypeParam::value>( Geometry{ .context = 96 }, 2, 3 );
    }

    TYPED_TEST( GqaMetalSharedKv, TheDrafterOfGemmasLayers )
    {
        // The drafter's global layer: 16 query heads over the target's one KV head at 512; its sliding layers, 2 to a KV head at 256,
        // over the ring before and after it wraps.
        expectAReaderAttendsTheKeysBeforeIt<TypeParam::value>( Geometry{ .heads = 16, .kv_heads = 1, .head_size = 512, .context = 96, .chunk = 32 }, 2, 1 );
        expectAReaderAttendsTheKeysBeforeIt<TypeParam::value, SlidingWindowKvCache>(
            Geometry{ .heads = 4, .kv_heads = 2, .head_size = 256, .context = 128, .chunk = 16, .window = 13 }, 1, 2 );
        expectAReaderAttendsTheKeysBeforeIt<TypeParam::value, SlidingWindowKvCache>(
            Geometry{ .heads = 4, .kv_heads = 2, .head_size = 256, .context = 128, .chunk = 16, .window = 13 }, 4, 3 );
    }

    TYPED_TEST( GqaMetalSharedKv, AnFp8Cache )
    {
        expectAReaderAttendsTheKeysBeforeIt<TypeParam::value, PerTokenKvFp8<>>( Geometry{ .heads = 16, .kv_heads = 1, .head_size = 512, .context = 96, .chunk = 32 }, 2, 2 );
    }

    TYPED_TEST( GqaMetalSharedKv, RefusesACacheOfAnotherGeometry )
    {
        constexpr TensorDataType kPrecision = TypeParam::value;
        using TensorType = Tensor<kPrecision, MetalMemoryResource>;

        Stack<kPrecision> stack( Geometry{} );

        stack.errorOfStep( 16, 0, false );

        Metal::Gqa::MetalSharedKvAttentionOp<kPrecision> reader( stack.attention.getExecutionContext(), GqaConfig( 64, 4, 4 ) );
        reader.build( BuildContext( shape_t{ 1, 64, 64 }, RuntimeMode::Inference, false ) );

        TensorType q( Device::Metal( 0 ), shape_t{ 1, 1, 64 } );
        TensorType output( Device::Metal( 0 ), shape_t{ 1, 1, 64 } );

        EXPECT_THROW( reader.decode( q, stack.attention.getKvCacheView(), output ), std::invalid_argument );
    }

    TEST( GqaMetalSharedKvRows, TheReaderExistsAtFp16AndBf16Only )
    {
        EXPECT_TRUE( ( OperationSupported<OperationType::SharedKvAttentionOp, DeviceType::Metal, TensorDataType::FP16, void> ) );
        EXPECT_TRUE( ( OperationSupported<OperationType::SharedKvAttentionOp, DeviceType::Metal, TensorDataType::BF16, void> ) );
        EXPECT_FALSE( ( OperationSupported<OperationType::SharedKvAttentionOp, DeviceType::Metal, TensorDataType::FP32, void> ) );
    }

    // -----------------------------------------------------------------------------------------------------------------
    // Attention over a selection (Qwen4.md 3.3): each query reads only the positions its own row names, against the reference over
    // exactly those, and to the bit what an ordinary decode gives when the row names them all.
    // -----------------------------------------------------------------------------------------------------------------

    namespace
    {
        /// A row a query: some of the positions before its own, a different some each time, then its own, then -1.
        std::vector<std::int32_t> randomSelection( const Geometry& g, dim_t tokens, dim_t first_position, std::uint32_t seed )
        {
            std::mt19937 engine( seed );
            std::vector<std::int32_t> rows( static_cast<std::size_t>( g.batches * tokens * g.selected_keys ), -1 );

            for ( dim_t row = 0; row < g.batches * tokens; ++row )
            {
                const dim_t position = first_position + row % tokens;
                std::vector<std::int32_t> before( static_cast<std::size_t>( position ) );
                std::iota( before.begin(), before.end(), 0 );

                const dim_t most = std::min( position, g.selected_keys - 1 );
                const dim_t taken = most - static_cast<dim_t>( engine() % 3 ) * ( most / 3 );

                std::vector<std::int32_t> chosen;
                std::ranges::sample( before, std::back_inserter( chosen ), taken, engine );
                chosen.push_back( static_cast<std::int32_t>( position ) );
                std::ranges::copy( chosen, rows.begin() + static_cast<std::ptrdiff_t>( row * g.selected_keys ) );
            }

            return rows;
        }

        /// Chunks, then decodes of one token and of several, each query given its own selection.
        template<TensorDataType TPrecision, typename TKvPolicy = NoKvCompression>
        void expectOnlyTheSelectedRowsAreAttended( Geometry geometry, dim_t chunks, dim_t decodes, bool fused = false )
        {
            geometry.decode_tokens = 3;

            Stack<TPrecision, TKvPolicy> stack( geometry, fused );
            dim_t position = 0;
            std::uint32_t seed = 900;

            for ( dim_t c = 0; c < chunks; ++c )
            {
                // A chunk every one of whose queries sees no more than a selection holds is given them all, as an indexer gives it.
                std::vector<std::int32_t> selection = randomSelection( geometry, geometry.chunk, position, seed++ );

                if ( position + geometry.chunk <= geometry.selected_keys )
                {
                    for ( std::size_t i = 0; i < selection.size(); ++i )
                    {
                        const dim_t slot = static_cast<dim_t>( i ) % geometry.selected_keys;
                        const dim_t token = static_cast<dim_t>( i ) / geometry.selected_keys % geometry.chunk;

                        selection[i] = slot <= position + token ? static_cast<std::int32_t>( slot ) : -1;
                    }
                }

                EXPECT_LE( stack.errorOfStep( geometry.chunk, position, false, false, selection ), kAttentionBar<TPrecision> ) << "chunk " << c;
                position += geometry.chunk;
            }

            for ( dim_t d = 0; d < decodes; ++d )
            {
                for ( const dim_t tokens : { dim_t{ 1 }, geometry.decode_tokens } )
                {
                    const auto selection = randomSelection( geometry, tokens, position, seed++ );

                    EXPECT_LE( stack.errorOfStep( tokens, position, true, false, selection ), kAttentionBar<TPrecision> )
                        << tokens << " decoded at " << position;
                    position += tokens;
                }
            }
        }
    }

    template<typename TPrecisionConstant>
    class GqaMetalSelected : public ::testing::Test
    {
    };

    TYPED_TEST_SUITE( GqaMetalSelected, Precisions, PrecisionNames );

    TYPED_TEST( GqaMetalSelected, Qwen4sHeads )
    {
        // 16 query heads over 2 KV heads of 256; a chunk that ends on the last position a selection holds, then ones past it.
        expectOnlyTheSelectedRowsAreAttended<TypeParam::value>(
            Geometry{ .heads = 16, .kv_heads = 2, .head_size = 256, .context = 160, .chunk = 32, .selected_keys = 64 }, 4, 3, true );
    }

    TYPED_TEST( GqaMetalSelected, TheOtherHeadSizesAndGroupings )
    {
        for ( const dim_t head_size : { 64, 128, 512, 48 } )
        {
            SCOPED_TRACE( std::format( "head size {}", head_size ) );
            expectOnlyTheSelectedRowsAreAttended<TypeParam::value>(
                Geometry{ .heads = 6, .kv_heads = 2, .head_size = head_size, .context = 96, .chunk = 16, .selected_keys = 11 }, 3, 3 );
        }
    }

    TYPED_TEST( GqaMetalSelected, MoreThanOneBatch )
    {
        expectOnlyTheSelectedRowsAreAttended<TypeParam::value>(
            Geometry{ .batches = 3, .heads = 8, .kv_heads = 2, .head_size = 128, .context = 96, .chunk = 16, .selected_keys = 11 }, 3, 2 );
    }

    TYPED_TEST( GqaMetalSelected, AnFp8Cache )
    {
        expectOnlyTheSelectedRowsAreAttended<TypeParam::value, PerTokenKvFp8<>>(
            Geometry{ .batches = 2, .heads = 16, .kv_heads = 2, .head_size = 256, .context = 128, .chunk = 32, .selected_keys = 40 }, 3, 2, true );
        expectOnlyTheSelectedRowsAreAttended<TypeParam::value, PerTokenKvFp8<>>(
            Geometry{ .head_size = 48, .context = 96, .chunk = 16, .selected_keys = 11 }, 3, 2 );
    }

    TYPED_TEST( GqaMetalSelected, ASelectionOfEveryPositionIsTheOrdinaryDecodeToTheBit )
    {
        constexpr TensorDataType kPrecision = TypeParam::value;

        const Geometry geometry{ .batches = 2, .heads = 8, .kv_heads = 2, .head_size = 128, .context = 96, .chunk = 32, .decode_tokens = 3, .selected_keys = 70 };
        Stack<kPrecision> whole( geometry );
        Stack<kPrecision> selecting( geometry );

        for ( const dim_t position : { dim_t{ 0 }, dim_t{ 32 } } )
        {
            ( void )whole.errorOfStep( 32, position, false );
            ( void )selecting.errorOfStep( 32, position, false );
        }

        dim_t position = 64;

        for ( const dim_t tokens : { dim_t{ 1 }, dim_t{ 3 } } )
        {
            std::vector<std::int32_t> all( static_cast<std::size_t>( 2 * tokens * 70 ), -1 );

            for ( dim_t row = 0; row < 2 * tokens; ++row )
            {
                const auto start = all.begin() + static_cast<std::ptrdiff_t>( row * 70 );
                std::iota( start, start + static_cast<std::ptrdiff_t>( position + row % tokens + 1 ), 0 );
            }

            ( void )whole.errorOfStep( tokens, position, true );
            ( void )selecting.errorOfStep( tokens, position, true, false, all );

            EXPECT_EQ( selecting.last_output, whole.last_output ) << tokens << " tokens";
            position += tokens;
        }
    }

    TYPED_TEST( GqaMetalSelected, SeveralTokensAreTheirOneTokenDecodesToTheBit )
    {
        constexpr TensorDataType kPrecision = TypeParam::value;
        using TensorType = Tensor<kPrecision, MetalMemoryResource>;

        const Geometry geometry{ .heads = 16, .kv_heads = 2, .head_size = 256, .context = 96, .chunk = 64, .decode_tokens = 5, .selected_keys = 20 };
        Stack<kPrecision> together( geometry, true );
        Stack<kPrecision> alone( geometry, true );

        ( void )together.errorOfStep( 64, 0, false );
        ( void )alone.errorOfStep( 64, 0, false );

        const auto q = randomValues( 5 * 16 * 256, 41, 0.5f );
        const auto k = randomValues( 5 * 2 * 256, 42, 0.5f );
        const auto v = randomValues( 5 * 2 * 256, 43, 0.5f );
        const auto selection = randomSelection( geometry, 5, 64, 44 );

        const auto decode = [&]( Stack<kPrecision>& stack, std::size_t first, std::size_t count )
        {
            const auto rows = [&]( const std::vector<float>& values, dim_t width )
            {
                const auto w = static_cast<std::size_t>( width );

                return metalTensor<kPrecision>( std::span( values ).subspan( first * w, count * w ), shape_t{ 1, static_cast<dim_t>( count ), width } );
            };

            const TensorType q_rows = rows( q, 16 * 256 );
            const TensorType k_rows = rows( k, 2 * 256 );
            const TensorType v_rows = rows( v, 2 * 256 );
            Tensor<TensorDataType::INT32, MetalMemoryResource> selected( Device::Metal( 0 ), shape_t{ 1, static_cast<dim_t>( count ), 20 } );
            fill( selected, std::span<const std::int32_t>( selection ).subspan( first * 20, count * 20 ) );

            const dim_t position = 64 + static_cast<dim_t>( first );
            stack.attention.getExecutionContext()->setDecodePosition( position );
            const auto& output = stack.attention.decode( q_rows, k_rows, v_rows, position, selected );
            stack.attention.synchronize();

            return readFloats<kPrecision>( output );
        };

        std::vector<float> one_at_a_time;

        for ( std::size_t t = 0; t < 5; ++t )
        {
            const auto one = decode( alone, t, 1 );
            one_at_a_time.insert( one_at_a_time.end(), one.begin(), one.end() );
        }

        EXPECT_EQ( decode( together, 0, 5 ), one_at_a_time );
    }

    // Tokens whose own output nothing reads: written and not attended, then attended by the ones after them.
    TYPED_TEST( GqaMetalSelected, KeysWrittenAloneAreAttendedAsAPrefillsAre )
    {
        constexpr TensorDataType kPrecision = TypeParam::value;

        const Geometry geometry{ .batches = 2, .selected_keys = 11 };
        Stack<kPrecision> stack( geometry );

        const auto k = randomValues( 2 * 16 * 2 * 16, 51, 0.5f );
        const auto v = randomValues( 2 * 16 * 2 * 16, 52, 0.5f );
        const auto k_tensor = metalTensor<kPrecision>( k, shape_t{ 2, 16, 32 } );
        const auto v_tensor = metalTensor<kPrecision>( v, shape_t{ 2, 16, 32 } );

        stack.attention.writeKeysValues( k_tensor, v_tensor, 0 );
        stack.remember( asStored<kPrecision>( std::span<const float>( k ) ), asStored<kPrecision>( std::span<const float>( v ) ), 16, 0 );

        EXPECT_LE( stack.errorOfStep( 16, 16, false, false, randomSelection( geometry, 16, 16, 53 ) ), kAttentionBar<kPrecision> );
        EXPECT_LE( stack.errorOfStep( 1, 32, true ), kAttentionBar<kPrecision> );
        EXPECT_THROW( stack.attention.writeKeysValues( k_tensor, v_tensor, 49 ), std::invalid_argument );
    }

    TYPED_TEST( GqaMetalSelected, RefusesASelectionItWasNotBuiltForOrOfAnotherShape )
    {
        constexpr TensorDataType kPrecision = TypeParam::value;
        using TensorType = Tensor<kPrecision, MetalMemoryResource>;
        using IdTensor = Tensor<TensorDataType::INT32, MetalMemoryResource>;

        Stack<kPrecision> without( Geometry{} );
        Stack<kPrecision> with( Geometry{ .selected_keys = 11 } );

        const TensorType q( Device::Metal( 0 ), shape_t{ 1, 1, 64 } );
        const TensorType kv( Device::Metal( 0 ), shape_t{ 1, 1, 32 } );
        IdTensor selected( Device::Metal( 0 ), shape_t{ 1, 1, 11 } );
        const IdTensor narrower( Device::Metal( 0 ), shape_t{ 1, 1, 10 } );

        fill( selected, std::span<const std::int32_t>( std::vector<std::int32_t>{ 0, 5, 16, -1, -1, -1, -1, -1, -1, -1, -1 } ) );

        for ( auto* stack : { &without, &with } )
        {
            ( void )stack->errorOfStep( 16, 0, false );
            stack->attention.getExecutionContext()->setDecodePosition( 16 );
        }

        EXPECT_THROW( without.attention.decode( q, kv, kv, 16, selected ), std::logic_error );
        EXPECT_THROW( without.attention.prefill( q, kv, kv, 16, selected ), std::logic_error );
        EXPECT_THROW( with.attention.decode( q, kv, kv, 16, narrower ), std::invalid_argument );
        EXPECT_THROW( with.attention.prefill( q, kv, kv, 16, narrower ), std::invalid_argument );
        EXPECT_NO_THROW( with.attention.decode( q, kv, kv, 16, selected ) );
    }

    // -----------------------------------------------------------------------------------------------------------------
    // Key bounds of each row's own (Gemma4Modality.md 5.4), at the head sizes Gemma 4's layers have, in both prefills.
    // -----------------------------------------------------------------------------------------------------------------

    namespace
    {
        // What CudaGqaOp.KeyBounds.Cuda.cpp holds CUDA's to: bounded attention as close to its exact reference as causal is to its own.
        constexpr double kErrorRatioBound = 1.25;

        template<TensorDataType TPrecision, typename TKvPolicy = NoKvCompression>
        void expectBoundedAsExactAsCausal( const Geometry& geometry, dim_t chunks, bool fused )
        {
            Geometry causal_geometry = geometry;
            causal_geometry.spans.clear();

            Stack<TPrecision, TKvPolicy> bounded( geometry, fused );
            Stack<TPrecision, TKvPolicy> causal( causal_geometry, fused );

            double bounded_error = 0.0;
            double causal_error = 0.0;

            for ( dim_t c = 0; c < chunks; ++c )
            {
                const double error = bounded.errorOfStep( geometry.chunk, c * geometry.chunk, false );

                EXPECT_LE( error, kAttentionBar<TPrecision> ) << "chunk " << c;

                bounded_error += error;
                causal_error += causal.errorOfStep( geometry.chunk, c * geometry.chunk, false );
            }

            EXPECT_LE( bounded_error, kErrorRatioBound * causal_error );

            // The bounds were the prefill's alone.
            EXPECT_LE( bounded.errorOfStep( 1, chunks * geometry.chunk, true ), kAttentionBar<TPrecision> );
        }

        /// Runs at a chunk's start, across its middle and up to its end, with one row between two of them.
        const std::vector<std::pair<dim_t, dim_t>> kRuns{ { 3, 40 }, { 64, 90 }, { 91, 128 }, { 150, 192 }, { 200, 231 } };
    }

    template<typename TPrecisionConstant>
    class GqaMetalKeyBounds : public ::testing::Test
    {
    };

    TYPED_TEST_SUITE( GqaMetalKeyBounds, Precisions, PrecisionNames );

    TYPED_TEST( GqaMetalKeyBounds, AGlobalLayer )
    {
        const Geometry geometry{ .heads = 4, .kv_heads = 1, .head_size = 512, .context = 320, .chunk = 64, .spans = kRuns };

        expectBoundedAsExactAsCausal<TypeParam::value>( geometry, 4, true );
        expectBoundedAsExactAsCausal<TypeParam::value>( geometry, 4, false );
    }

    TYPED_TEST( GqaMetalKeyBounds, ASlidingLayerOnTheRing )
    {
        // Rings of 105 and 135 rows, wrapped over the chunks: a row's later keys then sit before its earlier ones.
        for ( const dim_t window : { dim_t{ 42 }, dim_t{ 72 } } )
        {
            const Geometry geometry{ .heads = 4, .kv_heads = 2, .head_size = 256, .context = 384, .chunk = 64, .window = window, .spans = kRuns };

            expectBoundedAsExactAsCausal<TypeParam::value, SlidingWindowKvCache>( geometry, 5, true );
            expectBoundedAsExactAsCausal<TypeParam::value, SlidingWindowKvCache>( geometry, 5, false );
        }
    }

    TYPED_TEST( GqaMetalKeyBounds, ABlockOfScoreRowsThatEndsInsideARun )
    {
        expectBoundedAsExactAsCausal<TypeParam::value>(
            Geometry{ .heads = 4, .kv_heads = 1, .head_size = 512, .context = 320, .chunk = 64, .score_rows = 16, .spans = kRuns }, 4, false );
        expectBoundedAsExactAsCausal<TypeParam::value, SlidingWindowKvCache>(
            Geometry{ .heads = 4, .kv_heads = 2, .head_size = 256, .context = 384, .chunk = 64, .window = 72, .score_rows = 16, .spans = kRuns },
            5, false );
    }

    TYPED_TEST( GqaMetalKeyBounds, AnFp8CacheAndMoreThanOneBatch )
    {
        for ( const bool fused : { true, false } )
        {
            expectBoundedAsExactAsCausal<TypeParam::value, PerTokenKvFp8<>>(
                Geometry{ .batches = 2, .heads = 4, .kv_heads = 1, .head_size = 512, .context = 320, .chunk = 64, .spans = kRuns }, 4, fused );
        }
    }

    // Bounds that are each row's own position ask for causal attention, through the kernels that read bounds.
    TYPED_TEST( GqaMetalKeyBounds, CausalBoundsGiveTheCausalPrefillsBits )
    {
        for ( const bool fused : { true, false } )
        {
            const Geometry causal{ .heads = 4, .kv_heads = 2, .head_size = 256, .context = 384, .chunk = 64, .window = 72 };
            Geometry bounded = causal;
            bounded.spans = { { 0, 1 } };

            Stack<TypeParam::value, SlidingWindowKvCache> causal_stack( causal, fused );
            Stack<TypeParam::value, SlidingWindowKvCache> bounded_stack( bounded, fused );

            for ( dim_t chunk = 0; chunk < 5; ++chunk )
            {
                (void)causal_stack.errorOfStep( 64, chunk * 64, false );
                (void)bounded_stack.errorOfStep( 64, chunk * 64, false );

                EXPECT_EQ( causal_stack.last_output, bounded_stack.last_output ) << "chunk " << chunk << ( fused ? ", fused" : ", unfused" );
            }
        }
    }

    TYPED_TEST( GqaMetalKeyBounds, RefusesAHeadWithNoBoundedKernelAnotherChunksBoundsAndASelection )
    {
        constexpr TensorDataType kPrecision = TypeParam::value;
        using TensorType = Tensor<kPrecision, MetalMemoryResource>;

        Stack<kPrecision> small_head( Geometry{ .heads = 8, .kv_heads = 2, .head_size = 128, .context = 64, .spans = { { 0, 4 } } }, true );
        EXPECT_THROW( (void)small_head.errorOfStep( 16, 0, false ), std::logic_error );

        // Two keys a row, so that a chunk of four takes the selection's own path.
        Stack<kPrecision> stack( Geometry{ .selected_keys = 2 } );
        const TensorType q( Device::Metal( 0 ), shape_t{ 1, 4, 64 } );
        const TensorType k( Device::Metal( 0 ), shape_t{ 1, 4, 32 } );
        const TensorType v( Device::Metal( 0 ), shape_t{ 1, 4, 32 } );
        Tensor<TensorDataType::INT32, MetalMemoryResource> selection( Device::Metal( 0 ), shape_t{ 1, 4, 2 } );
        fill( selection, std::vector<std::int32_t>{ 0, -1, 0, 1, 0, 1, 0, 1 } );

        stack.attention.getExecutionContext()->setPrefillKeyBounds( 0, std::vector<dim_t>{ 3, 3, 3, 3 } );
        EXPECT_THROW( (void)stack.attention.prefill( q, k, v, 4 ), std::logic_error );
        EXPECT_THROW( (void)stack.attention.prefill( q, k, v, 0, selection ), std::logic_error );
        EXPECT_NO_THROW( (void)stack.attention.prefill( q, k, v, 0 ) );
        stack.attention.synchronize();
    }
}
