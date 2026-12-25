// The per-layer embedding's elementwise steps over n streams of width H, in 32 bits and rounded once.

#include <metal_stdlib>

using namespace metal;

struct PerLayerEmbeddingShape
{
    uint streams;
    uint model_dim;
    float sqrt_model_dim;
};

// gated[i, h] = sigmoid( signed_sqrt( < key_i, query_i > / sqrt(H) ) ) * value[h]. One SIMD-group per stream of a row.
template<typename TElement>
kernel void per_layer_embedding_gate(
    device const TElement* key [[buffer(0)]],
    device const TElement* query [[buffer(1)]],
    device const TElement* value [[buffer(2)]],
    device TElement* gated [[buffer(3)]],
    constant PerLayerEmbeddingShape& shape [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint lanes [[threads_per_simdgroup]],
    uint3 group [[threadgroup_position_in_grid]] )
{
    const size_t first = size_t( group.x ) * shape.model_dim;
    const size_t value_first = size_t( group.x / shape.streams ) * shape.model_dim;

    float partial = 0.0f;

    for ( uint h = lane; h < shape.model_dim; h += lanes )
    {
        partial += float( key[first + h] ) * float( query[first + h] );
    }

    const float score = simd_sum( partial ) / shape.sqrt_model_dim;
    const float magnitude = precise::sqrt( max( fabs( score ), 1e-6f ) );

    // sign(0) is 0, as torch.sign gives it, so a zero score gates by sigmoid(0).
    const float signed_score = score > 0.0f ? magnitude : ( score < 0.0f ? -magnitude : 0.0f );
    const float gate = 1.0f / ( 1.0f + precise::exp( -signed_score ) );

    for ( uint h = lane; h < shape.model_dim; h += lanes )
    {
        gated[first + h] = TElement( gate * float( value[value_first + h] ) );
    }
}

// output = residual + ( gated + silu( convolved ) )
template<typename TElement>
kernel void per_layer_embedding_combine(
    device const TElement* residual [[buffer(0)]],
    device const TElement* gated [[buffer(1)]],
    device const TElement* convolved [[buffer(2)]],
    device TElement* output [[buffer(3)]],
    uint index [[thread_position_in_grid]] )
{
    const float c = float( convolved[index] );

    output[index] = TElement( float( residual[index] ) + ( float( gated[index] ) + c / ( 1.0f + precise::exp( -c ) ) ) );
}

#define MILA_PER_LAYER_EMBEDDING( element ) \
    template [[host_name( "per_layer_embedding_gate_" #element )]] kernel void per_layer_embedding_gate<element>( device const element*, \
        device const element*, device const element*, device element*, constant PerLayerEmbeddingShape&, uint, uint, uint3 ); \
    template [[host_name( "per_layer_embedding_combine_" #element )]] kernel void per_layer_embedding_combine<element>( \
        device const element*, device const element*, device const element*, device element*, uint );

MILA_PER_LAYER_EMBEDDING( half )
MILA_PER_LAYER_EMBEDDING( bfloat )
