// output = ( input - mean ) * inverse_deviation * weight + bias, with inverse_deviation = 1 / sqrt( variance + epsilon ) over each row.
// One SIMD-group per row, in 32 bits: a row of 6912 values passes FP16's largest in its sum long before its end.

#include <metal_stdlib>

using namespace metal;

struct LayerNormShape
{
    uint elements;
    uint has_bias;
    float epsilon;
};

// `bias` stands in for nothing when has_bias is 0, and is not read.
//
// The mean is taken in a pass of its own, so the variance is summed about it: subtracting a squared mean from a mean of squares loses a
// flat row's variance, which is what epsilon is weighed against.
template<typename TElement>
kernel void layer_norm(
    device const TElement* input [[buffer(0)]],
    device const TElement* weight [[buffer(1)]],
    device const TElement* bias [[buffer(2)]],
    device TElement* output [[buffer(3)]],
    constant LayerNormShape& shape [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint lanes [[threads_per_simdgroup]] )
{
    const uint elements = shape.elements;

    device const TElement* x = input + group.x * elements;
    device TElement* y = output + group.x * elements;

    float sum = 0.0f;

    for ( uint i = lane; i < elements; i += lanes )
    {
        sum += float( x[i] );
    }

    const float mean = simd_sum( sum ) / float( elements );

    float squares = 0.0f;

    for ( uint i = lane; i < elements; i += lanes )
    {
        const float centered = float( x[i] ) - mean;

        squares += centered * centered;
    }

    const float inverse_deviation = rsqrt( simd_sum( squares ) / float( elements ) + shape.epsilon );

    for ( uint i = lane; i < elements; i += lanes )
    {
        const float scaled = ( float( x[i] ) - mean ) * inverse_deviation * float( weight[i] );

        y[i] = TElement( shape.has_bias != 0 ? scaled + float( bias[i] ) : scaled );
    }
}

#define MILA_LAYER_NORM( element ) \
    template [[host_name( "layer_norm_" #element )]] kernel void layer_norm<element>( \
        device const element*, device const element*, device const element*, device element*, constant LayerNormShape&, uint3, uint, uint );

MILA_LAYER_NORM( half )
MILA_LAYER_NORM( bfloat )
