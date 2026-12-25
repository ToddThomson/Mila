// The kernels that rearrange a tensor's last axis: a split, called once per output, writes one run of columns of each input
// row densely, and a repeat writes each row over and over.

#include <metal_stdlib>

using namespace metal;

struct SplitColumns
{
    uint input_columns;
    uint first_column;
    uint columns;
};

template<typename TElement>
kernel void split_columns(
    device const TElement* input [[buffer(0)]],
    device TElement* output [[buffer(1)]],
    constant SplitColumns& shape [[buffer(2)]],
    uint index [[thread_position_in_grid]] )
{
    const uint row = index / shape.columns;

    output[index] = input[row * shape.input_columns + shape.first_column + index % shape.columns];
}

template [[host_name("split_columns_half")]] kernel void split_columns<half>( device const half*, device half*, constant SplitColumns&, uint );
template [[host_name("split_columns_bfloat")]] kernel void split_columns<bfloat>( device const bfloat*, device bfloat*, constant SplitColumns&, uint );

struct RepeatColumns
{
    uint input_columns;
    uint output_columns;
};

template<typename TElement>
kernel void repeat_columns(
    device const TElement* input [[buffer(0)]],
    device TElement* output [[buffer(1)]],
    constant RepeatColumns& shape [[buffer(2)]],
    uint index [[thread_position_in_grid]] )
{
    const uint row = index / shape.output_columns;
    const uint column = index % shape.output_columns;

    output[index] = input[row * shape.input_columns + column % shape.input_columns];
}

template [[host_name("repeat_columns_half")]] kernel void repeat_columns<half>( device const half*, device half*, constant RepeatColumns&, uint );
template [[host_name("repeat_columns_bfloat")]] kernel void repeat_columns<bfloat>( device const bfloat*, device bfloat*, constant RepeatColumns&, uint );
