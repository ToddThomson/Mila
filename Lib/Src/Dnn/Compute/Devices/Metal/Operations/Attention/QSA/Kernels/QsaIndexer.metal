// The sparse attention's indexer past its projection and query norm (Qwen4.md 3.3): the queries' rotation, the compressed keys, the
// scores and each query's selection. A decode step's kernels read the first token's position from memory, so that the block that
// completes, the blocks scored and the tail all follow it (CLAUDE.md, DecodeGraph.md).

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;

struct QsaShape
{
    int batch;
    int tokens;
    int heads;
    int head_dim;
    int ratio;
    int block_budget;
    int width;
    int max_blocks;
    int rotary_dim;
    float theta;
    float epsilon;

    // A prefill's first position.
    int position;

    // The queries one pass scores, and the blocks to a row of its scores.
    int first_query;
    int queries;
    int stride;
};

// The cosine and sine that turn one channel pair at one position.
inline float2 qsa_turn( int pair, int position, constant QsaShape& shape )
{
    const float angle = float( position ) * precise::pow( shape.theta, -2.0f * float( pair ) / float( shape.rotary_dim ) );

    return float2( precise::cos( angle ), precise::sin( angle ) );
}

// ---------------------------------------------------------------------------------------------------------------------
// One thread for each channel pair of each head of each query, in place.
// ---------------------------------------------------------------------------------------------------------------------

template<typename TElement>
inline void qsa_rotate_query( device TElement* query, constant QsaShape& shape, int first, uint index )
{
    const int pairs = shape.rotary_dim / 2;
    const int pair = int( index ) % pairs;
    const int head_of_row = int( index ) / pairs;
    const int row = head_of_row / shape.heads;

    device TElement* const channel = query + size_t( head_of_row ) * shape.head_dim + pair;
    const float2 turn = qsa_turn( pair, first + row % shape.tokens, shape );
    const float x = float( channel[0] );
    const float y = float( channel[pairs] );

    channel[0] = TElement( x * turn.x - y * turn.y );
    channel[pairs] = TElement( y * turn.x + x * turn.y );
}

// ---------------------------------------------------------------------------------------------------------------------
// The compressed key of a block that completes in the call: the mean of its raw keys, normed, and rotated at the block's first
// position. One SIMD-group a block. The mean and the norm are each rounded to the stored type, as the layers they stand for are.
// ---------------------------------------------------------------------------------------------------------------------

template<typename TElement>
struct QsaBlock
{
    device const TElement* open_block;
    device const TElement* keys;
    device const TElement* norm_weight;
    int first;
    int start;

    float mean( int channel, constant QsaShape& shape ) const
    {
        float sum = 0.0f;

        for ( int i = 0; i < shape.ratio; ++i )
        {
            const int at = start + i;

            sum += float( at < first ? open_block[i * shape.head_dim + channel] : keys[( at - first ) * shape.head_dim + channel] );
        }

        return float( TElement( sum / float( shape.ratio ) ) );
    }

    float normed( int channel, float scale, constant QsaShape& shape ) const
    {
        return float( TElement( mean( channel, shape ) * scale * ( 1.0f + float( norm_weight[channel] ) ) ) );
    }
};

template<typename TElement>
inline void qsa_compress_block(
    device TElement* cache, device const TElement* open_block, device const TElement* keys, device const TElement* norm_weight,
    constant QsaShape& shape, int first, uint group, uint lane, uint lanes )
{
    const int candidates = shape.tokens / shape.ratio + 1;
    const int sequence = int( group ) / candidates;
    const int block = first / shape.ratio + int( group ) % candidates;
    const int last = block * shape.ratio + shape.ratio - 1;

    if ( last >= first + shape.tokens || block >= shape.max_blocks )
    {
        return;
    }

    const QsaBlock<TElement> raw{ open_block + size_t( sequence * shape.ratio ) * shape.head_dim,
        keys + size_t( sequence * shape.tokens ) * shape.head_dim, norm_weight, first, block * shape.ratio };

    float squares = 0.0f;

    for ( int c = int( lane ); c < shape.head_dim; c += int( lanes ) )
    {
        const float value = raw.mean( c, shape );
        squares += value * value;
    }

    const float scale = 1.0f / precise::sqrt( simd_sum( squares ) / float( shape.head_dim ) + shape.epsilon );
    const int pairs = shape.rotary_dim / 2;

    device TElement* const row = cache + ( size_t( sequence ) * shape.max_blocks + block ) * shape.head_dim;

    for ( int c = int( lane ); c < shape.head_dim; c += int( lanes ) )
    {
        float value = raw.normed( c, scale, shape );

        if ( c < shape.rotary_dim )
        {
            const float2 turn = qsa_turn( c % pairs, block * shape.ratio, shape );

            value = c < pairs
                ? value * turn.x - raw.normed( c + pairs, scale, shape ) * turn.y
                : value * turn.x + raw.normed( c - pairs, scale, shape ) * turn.y;
        }

        row[c] = TElement( value );
    }
}

// The raw keys of the block the call leaves open, each at its position modulo the ratio. The slots of tokens before the call stay.
template<typename TElement>
inline void qsa_store_open_element( device TElement* open_block, device const TElement* keys, constant QsaShape& shape, int first, uint index )
{
    const int channel = int( index ) % shape.head_dim;
    const int slot_of_sequence = int( index ) / shape.head_dim;
    const int slot = slot_of_sequence % shape.ratio;
    const int sequence = slot_of_sequence / shape.ratio;
    const int end = first + shape.tokens;
    const int at = end / shape.ratio * shape.ratio + slot;

    if ( at >= first && at < end )
    {
        open_block[index] = keys[( size_t( sequence ) * shape.tokens + ( at - first ) ) * shape.head_dim + channel];
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// score[b] = sum over heads of relu( q_h . kc[b] ) / sqrt( head_dim ), in 32 bits. One thread for each query and block; a block the
// query does not see yet is left as it was, and the selection does not read it.
// ---------------------------------------------------------------------------------------------------------------------

template<typename TElement>
inline void qsa_score_block( device float* scores, device const TElement* query, device const TElement* cache, constant QsaShape& shape,
    int first, uint index )
{
    const int block = int( index % uint( shape.stride ) );
    const int row = int( index / uint( shape.stride ) );
    const int sequence = row / shape.queries;
    const int token = shape.first_query + row % shape.queries;

    if ( block >= ( first + token + 1 ) / shape.ratio )
    {
        return;
    }

    device const TElement* const key = cache + ( size_t( sequence ) * shape.max_blocks + block ) * shape.head_dim;
    device const TElement* q = query + ( size_t( sequence ) * shape.tokens + token ) * shape.heads * shape.head_dim;
    float total = 0.0f;

    for ( int h = 0; h < shape.heads; ++h )
    {
        float product = 0.0f;
        int c = 0;

        for ( ; c + 4 <= shape.head_dim; c += 4 )
        {
            product += dot( float4( float( q[c] ), float( q[c + 1] ), float( q[c + 2] ), float( q[c + 3] ) ),
                float4( float( key[c] ), float( key[c + 1] ), float( key[c + 2] ), float( key[c + 3] ) ) );
        }

        for ( ; c < shape.head_dim; ++c )
        {
            product += float( q[c] ) * float( key[c] );
        }

        total += max( product, 0.0f );
        q += shape.head_dim;
    }

    scores[index] = total / precise::sqrt( float( shape.head_dim ) );
}

// The same scores a tile of queries by blocks at a time, one SIMD-group each, a head's products as one TensorOp into FP32. A tile past the
// last query or block starts earlier and stores only its own, so a read never passes the tensors: the call has at least a tile of each.
template<typename TElement, int TRows, int TBlocks>
kernel void qsa_score_tiles(
    device float* scores [[buffer(0)]],
    device const TElement* query [[buffer(1)]],
    device const TElement* cache [[buffer(2)]],
    constant QsaShape& shape [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]] )
{
    const int rows = shape.batch * shape.queries;
    const int sequence = int( tile.y ) / ( ( shape.queries + TRows - 1 ) / TRows );
    const int own_row = int( tile.y ) % ( ( shape.queries + TRows - 1 ) / TRows ) * TRows;
    const int own_block = int( tile.x ) * TBlocks;
    const int first_row = min( own_row, shape.queries - TRows );
    const int first_block = min( own_block, shape.stride - TBlocks );

    // The blocks the tile's last query sees.
    if ( sequence * shape.queries >= rows || own_block >= ( shape.position + shape.first_query + first_row + TRows ) / shape.ratio )
    {
        return;
    }

    using Rows = tensor<device TElement, dextents<int, 2>, tensor_inline>;

    constexpr auto descriptor = mpp::tensor_ops::matmul2d_descriptor(
        TRows, TBlocks, static_cast<int>( dynamic_extent ), false, true, false );
    mpp::tensor_ops::matmul2d<descriptor, execution_simdgroup> product;

    device TElement* const keys = const_cast<device TElement*>( cache ) + ( size_t( sequence ) * shape.max_blocks + first_block ) * shape.head_dim;
    device TElement* const queries = const_cast<device TElement*>( query )
        + ( size_t( sequence ) * shape.tokens + shape.first_query + first_row ) * shape.heads * shape.head_dim;

    Rows k( keys, dextents<int, 2>( shape.head_dim, TBlocks ), array<int, 2>{ 1, shape.head_dim } );

    auto total = product.template get_destination_cooperative_tensor<Rows, Rows, float>();
    auto head = product.template get_destination_cooperative_tensor<Rows, Rows, float>();

    for ( uint16_t i = 0; i < total.get_capacity(); ++i )
    {
        total[i] = 0.0f;
    }

    for ( int h = 0; h < shape.heads; ++h )
    {
        Rows q( queries + h * shape.head_dim, dextents<int, 2>( shape.head_dim, TRows ), array<int, 2>{ 1, shape.heads * shape.head_dim } );

        product.run( q, k, head );

        for ( uint16_t i = 0; i < total.get_capacity(); ++i )
        {
            total[i] += max( head[i], 0.0f );
        }
    }

    const float scale = 1.0f / precise::sqrt( float( shape.head_dim ) );

    for ( uint16_t i = 0; i < total.get_capacity(); ++i )
    {
        if ( !total.is_valid_element( i ) )
        {
            continue;
        }

        const auto at = total.get_multidimensional_index( i );
        const int block = first_block + int( at[0] );
        const int row = first_row + int( at[1] );

        if ( block >= own_block && row >= own_row )
        {
            scores[( size_t( sequence ) * shape.queries + row ) * shape.stride + block] = total[i] * scale;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// One threadgroup a query. The score at the budget's edge is found a byte at a time from the highest, by counting; then each thread
// counts the blocks it keeps of its own run, and writes them after those of the threads before it, which leaves them ascending. Blocks
// that score the same at the edge are kept from the lowest.
// ---------------------------------------------------------------------------------------------------------------------

constant constexpr uint kQsaMostThreads = 256;
constant constexpr uint kQsaBins = 256;

struct QsaSelection
{
    atomic_uint bins[kQsaBins];

    // The blocks each thread keeps above the edge's score, and those it holds at it; then the sums before it.
    uint2 kept[kQsaMostThreads];

    // The edge's score, as the bits that order it, and how many blocks at exactly that score are kept.
    uint edge;
    uint at_edge;
};

// No score is negative, so their bits order as they do.
inline uint qsa_order( float score )
{
    return score > 0.0f ? as_type<uint>( score ) : 0;
}

inline void qsa_select_row( device int* selected, device const float* scores, constant QsaShape& shape, int first, uint group, uint thread_index,
    uint threads, threadgroup QsaSelection& shared )
{
    const int sequence = int( group ) / shape.queries;
    const int token = shape.first_query + int( group ) % shape.queries;
    const int at = first + token;
    const int visible = ( at + 1 ) / shape.ratio;

    device int* const row = selected + ( size_t( sequence ) * shape.tokens + token ) * shape.width;

    if ( visible <= shape.block_budget )
    {
        for ( int i = int( thread_index ); i < shape.width; i += int( threads ) )
        {
            row[i] = i <= at ? i : -1;
        }

        return;
    }

    device const float* const score = scores + size_t( group ) * shape.stride;

    if ( thread_index == 0 )
    {
        shared.edge = 0;
        shared.at_edge = uint( shape.block_budget );
    }

    for ( uint pass = 0; pass < 4; ++pass )
    {
        const uint shift = 24 - 8 * pass;

        for ( uint b = thread_index; b < kQsaBins; b += threads )
        {
            atomic_store_explicit( &shared.bins[b], 0, memory_order_relaxed );
        }

        threadgroup_barrier( mem_flags::mem_threadgroup );

        const uint edge = shared.edge;

        for ( uint b = thread_index; b < uint( visible ); b += threads )
        {
            const uint order = qsa_order( score[b] );

            if ( pass == 0 || ( order >> ( shift + 8 ) ) == ( edge >> ( shift + 8 ) ) )
            {
                atomic_fetch_add_explicit( &shared.bins[( order >> shift ) & 0xFF], 1, memory_order_relaxed );
            }
        }

        threadgroup_barrier( mem_flags::mem_threadgroup );

        if ( thread_index == 0 )
        {
            uint wanted = shared.at_edge;
            uint bin = kQsaBins - 1;

            for ( ; bin > 0; --bin )
            {
                const uint count = atomic_load_explicit( &shared.bins[bin], memory_order_relaxed );

                if ( count >= wanted )
                {
                    break;
                }

                wanted -= count;
            }

            shared.edge = edge | ( bin << shift );
            shared.at_edge = wanted;
        }

        threadgroup_barrier( mem_flags::mem_threadgroup );
    }

    const uint edge = shared.edge;
    const uint at_edge = shared.at_edge;
    const uint run = ( uint( visible ) + threads - 1 ) / threads;
    const uint begin = min( thread_index * run, uint( visible ) );
    const uint end = min( begin + run, uint( visible ) );

    uint2 kept = uint2( 0 );

    for ( uint b = begin; b < end; ++b )
    {
        const uint order = qsa_order( score[b] );

        kept += uint2( order > edge ? 1 : 0, order == edge ? 1 : 0 );
    }

    shared.kept[thread_index] = kept;

    threadgroup_barrier( mem_flags::mem_threadgroup );

    if ( thread_index == 0 )
    {
        uint2 before = uint2( 0 );

        for ( uint t = 0; t < threads; ++t )
        {
            const uint2 own = shared.kept[t];

            shared.kept[t] = before;
            before += own;
        }
    }

    threadgroup_barrier( mem_flags::mem_threadgroup );

    uint2 before = shared.kept[thread_index];

    for ( uint b = begin; b < end; ++b )
    {
        const uint order = qsa_order( score[b] );

        if ( order > edge || ( order == edge && before.y < at_edge ) )
        {
            const uint rank = before.x + min( before.y, at_edge );

            for ( int i = 0; i < shape.ratio; ++i )
            {
                row[int( rank ) * shape.ratio + i] = int( b ) * shape.ratio + i;
            }
        }

        before += uint2( order > edge ? 1 : 0, order == edge ? 1 : 0 );
    }

    const int budget = shape.block_budget * shape.ratio;

    for ( int i = int( thread_index ); i < shape.width - budget; i += int( threads ) )
    {
        const int position = visible * shape.ratio + i;

        row[budget + i] = position <= at ? position : -1;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The kernels: a prefill's position is in its shape, and a decode's in memory.
// ---------------------------------------------------------------------------------------------------------------------

template<typename TElement>
kernel void qsa_rotate_prefill( device TElement* query [[buffer(0)]], constant QsaShape& shape [[buffer(1)]], uint index [[thread_position_in_grid]] )
{
    qsa_rotate_query<TElement>( query, shape, shape.position, index );
}

template<typename TElement>
kernel void qsa_rotate_decode( device TElement* query [[buffer(0)]], device const int* decode_position [[buffer(1)]],
    constant QsaShape& shape [[buffer(2)]], uint index [[thread_position_in_grid]] )
{
    qsa_rotate_query<TElement>( query, shape, *decode_position, index );
}

template<typename TElement>
kernel void qsa_compress_prefill(
    device TElement* cache [[buffer(0)]],
    device const TElement* open_block [[buffer(1)]],
    device const TElement* keys [[buffer(2)]],
    device const TElement* norm_weight [[buffer(3)]],
    constant QsaShape& shape [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint lanes [[threads_per_simdgroup]] )
{
    qsa_compress_block<TElement>( cache, open_block, keys, norm_weight, shape, shape.position, group, lane, lanes );
}

template<typename TElement>
kernel void qsa_compress_decode(
    device TElement* cache [[buffer(0)]],
    device const TElement* open_block [[buffer(1)]],
    device const TElement* keys [[buffer(2)]],
    device const TElement* norm_weight [[buffer(3)]],
    device const int* decode_position [[buffer(4)]],
    constant QsaShape& shape [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint lanes [[threads_per_simdgroup]] )
{
    qsa_compress_block<TElement>( cache, open_block, keys, norm_weight, shape, *decode_position, group, lane, lanes );
}

template<typename TElement>
kernel void qsa_store_open_prefill( device TElement* open_block [[buffer(0)]], device const TElement* keys [[buffer(1)]],
    constant QsaShape& shape [[buffer(2)]], uint index [[thread_position_in_grid]] )
{
    qsa_store_open_element<TElement>( open_block, keys, shape, shape.position, index );
}

template<typename TElement>
kernel void qsa_store_open_decode( device TElement* open_block [[buffer(0)]], device const TElement* keys [[buffer(1)]],
    device const int* decode_position [[buffer(2)]], constant QsaShape& shape [[buffer(3)]], uint index [[thread_position_in_grid]] )
{
    qsa_store_open_element<TElement>( open_block, keys, shape, *decode_position, index );
}

template<typename TElement>
kernel void qsa_score_prefill( device float* scores [[buffer(0)]], device const TElement* query [[buffer(1)]],
    device const TElement* cache [[buffer(2)]], constant QsaShape& shape [[buffer(3)]], uint index [[thread_position_in_grid]] )
{
    qsa_score_block<TElement>( scores, query, cache, shape, shape.position, index );
}

template<typename TElement>
kernel void qsa_score_decode( device float* scores [[buffer(0)]], device const TElement* query [[buffer(1)]],
    device const TElement* cache [[buffer(2)]], device const int* decode_position [[buffer(3)]], constant QsaShape& shape [[buffer(4)]],
    uint index [[thread_position_in_grid]] )
{
    qsa_score_block<TElement>( scores, query, cache, shape, *decode_position, index );
}

kernel void qsa_select_prefill(
    device int* selected [[buffer(0)]],
    device const float* scores [[buffer(1)]],
    constant QsaShape& shape [[buffer(2)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint3 threads [[threads_per_threadgroup]] )
{
    threadgroup QsaSelection shared;

    qsa_select_row( selected, scores, shape, shape.position, group.x, thread_index, threads.x, shared );
}

kernel void qsa_select_decode(
    device int* selected [[buffer(0)]],
    device const float* scores [[buffer(1)]],
    device const int* decode_position [[buffer(2)]],
    constant QsaShape& shape [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint3 threads [[threads_per_threadgroup]] )
{
    threadgroup QsaSelection shared;

    qsa_select_row( selected, scores, shape, *decode_position, group.x, thread_index, threads.x, shared );
}

#define MILA_QSA_INDEXER( element ) \
    template [[host_name( "qsa_rotate_prefill_" #element )]] kernel void qsa_rotate_prefill<element>( device element*, constant QsaShape&, uint ); \
    template [[host_name( "qsa_rotate_decode_" #element )]] kernel void qsa_rotate_decode<element>( \
        device element*, device const int*, constant QsaShape&, uint ); \
    template [[host_name( "qsa_compress_prefill_" #element )]] kernel void qsa_compress_prefill<element>( \
        device element*, device const element*, device const element*, device const element*, constant QsaShape&, uint, uint, uint ); \
    template [[host_name( "qsa_compress_decode_" #element )]] kernel void qsa_compress_decode<element>( \
        device element*, device const element*, device const element*, device const element*, device const int*, constant QsaShape&, uint, uint, uint ); \
    template [[host_name( "qsa_store_open_prefill_" #element )]] kernel void qsa_store_open_prefill<element>( \
        device element*, device const element*, constant QsaShape&, uint ); \
    template [[host_name( "qsa_store_open_decode_" #element )]] kernel void qsa_store_open_decode<element>( \
        device element*, device const element*, device const int*, constant QsaShape&, uint ); \
    template [[host_name( "qsa_score_prefill_" #element )]] kernel void qsa_score_prefill<element>( \
        device float*, device const element*, device const element*, constant QsaShape&, uint ); \
    template [[host_name( "qsa_score_tiles_" #element )]] kernel void qsa_score_tiles<element, 16, 64>( \
        device float*, device const element*, device const element*, constant QsaShape&, uint2 ); \
    template [[host_name( "qsa_score_decode_" #element )]] kernel void qsa_score_decode<element>( \
        device float*, device const element*, device const element*, device const int*, constant QsaShape&, uint );

MILA_QSA_INDEXER( half )
MILA_QSA_INDEXER( bfloat )
