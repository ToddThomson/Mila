// output = routed + sigmoid( input . weight ) * shared, one gate per row, held in 32 bits.
//
// One SIMD-group per row. Every lane has read its share of the row's input before the sum gives any lane the gate, so the output may
// be the routed tensor, and never the input.

#include <metal_stdlib>

using namespace metal;

struct SharedExpertGateShape
{
    uint hidden_size;
};

template<typename TElement>
kernel void shared_expert_gate(
    device const TElement* input [[buffer(0)]],
    device const TElement* weight [[buffer(1)]],
    device const TElement* routed [[buffer(2)]],
    device const TElement* shared [[buffer(3)]],
    device TElement* output [[buffer(4)]],
    constant SharedExpertGateShape& shape [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint lanes [[threads_per_simdgroup]],
    uint3 group [[threadgroup_position_in_grid]] )
{
    const size_t first = size_t( group.x ) * shape.hidden_size;

    float partial = 0.0f;

    for ( uint h = lane; h < shape.hidden_size; h += lanes )
    {
        partial += float( input[first + h] ) * float( weight[h] );
    }

    const float gate = 1.0f / ( 1.0f + precise::exp( -simd_sum( partial ) ) );

    for ( uint h = lane; h < shape.hidden_size; h += lanes )
    {
        output[first + h] = TElement( float( routed[first + h] ) + gate * float( shared[first + h] ) );
    }
}

template [[host_name("shared_expert_gate_half")]] kernel void shared_expert_gate<half>( device const half*, device const half*,
    device const half*, device const half*, device half*, constant SharedExpertGateShape&, uint, uint, uint3 );
template [[host_name("shared_expert_gate_bfloat")]] kernel void shared_expert_gate<bfloat>( device const bfloat*, device const bfloat*,
    device const bfloat*, device const bfloat*, device bfloat*, constant SharedExpertGateShape&, uint, uint, uint3 );
