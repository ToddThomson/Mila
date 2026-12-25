// The gated residual's elementwise steps over n streams of width H, in 32 bits and rounded once, CUDA's kernels step for step.
// The precise exp, since CUDA's is.

#include <metal_stdlib>

using namespace metal;

struct GatedResidualShape
{
    uint streams;
    uint model_dim;
    float inverse_streams;
};

inline float gated_residual_sigmoid( float x )
{
    return 1.0f / ( 1.0f + precise::exp( -x ) );
}

// activated = silu( down / n )
template<typename TElement>
kernel void gated_residual_activate_down(
    device const TElement* down [[buffer(0)]],
    device TElement* activated [[buffer(1)]],
    constant GatedResidualShape& shape [[buffer(2)]],
    uint index [[thread_position_in_grid]] )
{
    const float scaled = float( down[index] ) * shape.inverse_streams;

    activated[index] = TElement( scaled * gated_residual_sigmoid( scaled ) );
}

// mixed[h] = mean over the streams of sigmoid( up[i, h] ) * normed[i, h], summed in stream order.
template<typename TElement>
kernel void gated_residual_mix(
    device const TElement* normed [[buffer(0)]],
    device const TElement* up [[buffer(1)]],
    device TElement* mixed [[buffer(2)]],
    constant GatedResidualShape& shape [[buffer(3)]],
    uint index [[thread_position_in_grid]] )
{
    const uint row = index / shape.model_dim;
    const uint first = row * shape.streams * shape.model_dim + index % shape.model_dim;

    float sum = 0.0f;

    for ( uint stream = 0; stream < shape.streams; ++stream )
    {
        const uint at = first + stream * shape.model_dim;

        sum += float( normed[at] ) * gated_residual_sigmoid( float( up[at] ) );
    }

    mixed[index] = TElement( sum * shape.inverse_streams );
}

// weights = 2 * sigmoid( inject / n )
template<typename TElement>
kernel void gated_residual_injection_weights(
    device const TElement* inject [[buffer(0)]],
    device TElement* weights [[buffer(1)]],
    constant GatedResidualShape& shape [[buffer(2)]],
    uint index [[thread_position_in_grid]] )
{
    weights[index] = TElement( 2.0f * gated_residual_sigmoid( float( inject[index] ) * shape.inverse_streams ) );
}

// output[i, h] = stream[i, h] + weights[i] * sublayer_output[h]
template<typename TElement>
kernel void gated_residual_inject(
    device const TElement* residual [[buffer(0)]],
    device const TElement* weights [[buffer(1)]],
    device const TElement* sublayer_output [[buffer(2)]],
    device TElement* output [[buffer(3)]],
    constant GatedResidualShape& shape [[buffer(4)]],
    uint index [[thread_position_in_grid]] )
{
    const uint row_stream = index / shape.model_dim;
    const uint row = row_stream / shape.streams;
    const uint sublayer_at = row * shape.model_dim + index % shape.model_dim;

    output[index] = TElement( float( residual[index] ) + float( sublayer_output[sublayer_at] ) * float( weights[row_stream] ) );
}

#define MILA_GATED_RESIDUAL( element ) \
    template [[host_name( "gated_residual_activate_down_" #element )]] kernel void gated_residual_activate_down<element>( \
        device const element*, device element*, constant GatedResidualShape&, uint ); \
    template [[host_name( "gated_residual_mix_" #element )]] kernel void gated_residual_mix<element>( \
        device const element*, device const element*, device element*, constant GatedResidualShape&, uint ); \
    template [[host_name( "gated_residual_injection_weights_" #element )]] kernel void gated_residual_injection_weights<element>( \
        device const element*, device element*, constant GatedResidualShape&, uint ); \
    template [[host_name( "gated_residual_inject_" #element )]] kernel void gated_residual_inject<element>( \
        device const element*, device const element*, device const element*, device element*, constant GatedResidualShape&, uint );

MILA_GATED_RESIDUAL( half )
MILA_GATED_RESIDUAL( bfloat )
