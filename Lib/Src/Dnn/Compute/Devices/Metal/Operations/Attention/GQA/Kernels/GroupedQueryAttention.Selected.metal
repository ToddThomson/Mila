// Attention in which each query reads only the cache positions an indexer selected for it (Qwen4.md 3.3). Follows
// GroupedQueryAttention.metal, whose cache rows, channels and walk over a query's keys it uses. A selection is a row of positions, ascending, then
// -1; it reads a cache of every position, so a position is its row.

struct GqaSelectedConstants
{
    GqaGeometry geometry;

    // The positions a selection has room for.
    uint selected_keys;
};

struct GqaSelectedKeys
{
    device const int* positions;
    uint width;

    uint first( uint key ) const { return key; }
    bool holds( uint slot ) const { return slot < width && positions[slot] >= 0; }
    uint row( uint slot ) const { return uint( positions[slot] ); }
};

struct GqaSelections
{
    device const int* selected;
    uint width;

    GqaSelectedKeys keysOf( uint batch, uint token, constant GqaGeometry& geometry ) const
    {
        return GqaSelectedKeys{ selected + size_t( batch * geometry.tokens + token ) * width, width };
    }
};

// One threadgroup a query and KV head, one SIMD-group each of that KV head's query heads, which so read the same rows together. A chunk
// has queries enough to fill the device, so each head walks its whole selection.
template<uint kPerLane, typename TCache, typename TElement, typename TChannels>
inline void gqa_selected_prefill_head( device const TElement* query, TCache cache, device TElement* output, device const int* selected,
    constant GqaSelectedConstants& constants, uint2 group, uint simd, TChannels channels )
{
    constant GqaGeometry& geometry = constants.geometry;

    const uint batch = group.x / geometry.tokens;
    const uint head = group.x * geometry.heads + group.y * ( geometry.heads / geometry.kv_heads ) + simd;
    const uint head_size = geometry.head_size;

    const TCache rows = cache.atKvHead( batch * geometry.kv_heads + group.y, geometry.capacity, head_size );
    const GqaSelectedKeys keys = GqaSelections{ selected, constants.selected_keys }.keysOf( batch, group.x % geometry.tokens, geometry );

    GqaAttended<kPerLane> attended;
    gqa_attend_keys<kPerLane>( query, head, rows, keys, 0, 1, geometry, channels, attended );

    for ( uint e = 0; e < kPerLane; ++e )
    {
        if ( channels.present( e ) )
        {
            output[head * head_size + channels.channel( e )] = TElement( attended.sum > 0.0f ? attended.out[e] / attended.sum : 0.0f );
        }
    }
}

// The head sizes the models use take a contiguous run of channels a lane; 0 is any other, interleaved.
template<uint HS>
struct GqaChannelsOf
{
    using type = GqaContiguousChannels<HS>;
    static constant constexpr uint kPerLane = HS / 32;

    static type make( uint lane, uint ) { return type{ lane }; }
};

template<>
struct GqaChannelsOf<0>
{
    using type = GqaInterleavedChannels;
    static constant constexpr uint kPerLane = 16;

    static type make( uint lane, uint head_size ) { return type{ lane, head_size }; }
};

template<typename TElement, uint HS>
kernel void gqa_selected_prefill(
    device const TElement* query [[buffer(0)]],
    device const TElement* key_cache [[buffer(1)]],
    device const TElement* value_cache [[buffer(2)]],
    device const int* selected [[buffer(3)]],
    device TElement* output [[buffer(4)]],
    constant GqaSelectedConstants& constants [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]] )
{
    gqa_selected_prefill_head<GqaChannelsOf<HS>::kPerLane>( query, GqaCacheRows<TElement>{ key_cache, value_cache }, output, selected, constants,
        group, simd, GqaChannelsOf<HS>::make( lane, constants.geometry.head_size ) );
}

template<typename TElement, uint HS>
kernel void gqa_selected_prefill_fp8(
    device const TElement* query [[buffer(0)]],
    device const uchar* key_codes [[buffer(1)]],
    device const uchar* value_codes [[buffer(2)]],
    device const float* key_scales [[buffer(3)]],
    device const float* value_scales [[buffer(4)]],
    device const int* selected [[buffer(5)]],
    device TElement* output [[buffer(6)]],
    constant GqaSelectedConstants& constants [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]] )
{
    gqa_selected_prefill_head<GqaChannelsOf<HS>::kPerLane>( query, GqaFp8CacheRows{ key_codes, value_codes, key_scales, value_scales }, output,
        selected, constants, group, simd, GqaChannelsOf<HS>::make( lane, constants.geometry.head_size ) );
}

// The first of a decode's two passes: a block takes every decode_blocks-th position of the selection. gqa_decode_merge is the second.
template<typename TElement, uint HS>
kernel void gqa_selected_decode(
    device const TElement* query [[buffer(0)]],
    device const TElement* key_cache [[buffer(1)]],
    device const TElement* value_cache [[buffer(2)]],
    device const int* selected [[buffer(3)]],
    device float* partial_output [[buffer(4)]],
    device float* partial_largest [[buffer(5)]],
    device float* partial_sum [[buffer(6)]],
    constant GqaSelectedConstants& constants [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]] )
{
    gqa_decode_block<GqaChannelsOf<HS>::kPerLane>( query, GqaCacheRows<TElement>{ key_cache, value_cache }, partial_output, partial_largest,
        partial_sum, GqaSelections{ selected, constants.selected_keys }, constants.geometry, group, simd, lane,
        GqaChannelsOf<HS>::make( lane, constants.geometry.head_size ) );
}

template<typename TElement, uint HS>
kernel void gqa_selected_decode_fp8(
    device const TElement* query [[buffer(0)]],
    device const uchar* key_codes [[buffer(1)]],
    device const uchar* value_codes [[buffer(2)]],
    device const float* key_scales [[buffer(3)]],
    device const float* value_scales [[buffer(4)]],
    device const int* selected [[buffer(5)]],
    device float* partial_output [[buffer(6)]],
    device float* partial_largest [[buffer(7)]],
    device float* partial_sum [[buffer(8)]],
    constant GqaSelectedConstants& constants [[buffer(9)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]] )
{
    gqa_decode_block<GqaChannelsOf<HS>::kPerLane>( query, GqaFp8CacheRows{ key_codes, value_codes, key_scales, value_scales }, partial_output,
        partial_largest, partial_sum, GqaSelections{ selected, constants.selected_keys }, constants.geometry, group, simd, lane,
        GqaChannelsOf<HS>::make( lane, constants.geometry.head_size ) );
}

#define MILA_GQA_SELECTED( element, name, size ) \
    template [[host_name( "gqa_selected_prefill_" #element "_" #name )]] kernel void gqa_selected_prefill<element, size>( \
        device const element*, device const element*, device const element*, device const int*, device element*, \
        constant GqaSelectedConstants&, uint2, uint, uint ); \
    template [[host_name( "gqa_selected_prefill_fp8_" #element "_" #name )]] kernel void gqa_selected_prefill_fp8<element, size>( \
        device const element*, device const uchar*, device const uchar*, device const float*, device const float*, device const int*, \
        device element*, constant GqaSelectedConstants&, uint2, uint, uint ); \
    template [[host_name( "gqa_selected_decode_" #element "_" #name )]] kernel void gqa_selected_decode<element, size>( \
        device const element*, device const element*, device const element*, device const int*, device float*, device float*, device float*, \
        constant GqaSelectedConstants&, uint2, uint, uint ); \
    template [[host_name( "gqa_selected_decode_fp8_" #element "_" #name )]] kernel void gqa_selected_decode_fp8<element, size>( \
        device const element*, device const uchar*, device const uchar*, device const float*, device const float*, device const int*, \
        device float*, device float*, device float*, constant GqaSelectedConstants&, uint2, uint, uint );

MILA_GQA_SELECTED( half, 64, 64 )
MILA_GQA_SELECTED( half, 128, 128 )
MILA_GQA_SELECTED( half, 256, 256 )
MILA_GQA_SELECTED( half, 512, 512 )
MILA_GQA_SELECTED( half, any, 0 )
MILA_GQA_SELECTED( bfloat, 64, 64 )
MILA_GQA_SELECTED( bfloat, 128, 128 )
MILA_GQA_SELECTED( bfloat, 256, 256 )
MILA_GQA_SELECTED( bfloat, 512, 512 )
MILA_GQA_SELECTED( bfloat, any, 0 )
