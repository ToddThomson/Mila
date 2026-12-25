// The hashed n-gram embedding: the hash with its id history, the gather, and the widening of rows read from an FP8 table file.

#include <metal_stdlib>

using namespace metal;

constant constexpr int kNgramMaxSize = 8;
constant constexpr int kNgramMaxHeads = 32;

// MetalNgramEmbeddingOp's HashConstants. eos_token_id is widened as every id is.
struct NgramHashConstants
{
    long multipliers[kNgramMaxSize];
    long head_vocab_sizes[kNgramMaxHeads];
    long head_offsets[kNgramMaxHeads];
    long eos_token_id;
    int ngram_size;
    int heads_per_ngram;
    int heads;
    int history_length;
    int length;
    int advance_history;
};

// Position p of [history ; chunk] for one batch row.
inline long ngram_sequence_at( device const int* history, device const int* row_ids, int history_length, int p )
{
    return p < history_length ? history[p] : row_ids[p - history_length];
}

// One threadgroup per batch row: every thread has read the history before one thread overwrites it.
kernel void ngram_hash(
    device const int* token_ids [[buffer(0)]],
    device int* history [[buffer(1)]],
    device int* ngram_ids [[buffer(2)]],
    constant NgramHashConstants& constants [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint3 threads [[threads_per_threadgroup]] )
{
    const int length = constants.length;
    const int history_length = constants.history_length;

    device const int* row_ids = token_ids + size_t( group.x ) * length;
    device int* row_history = history + size_t( group.x ) * history_length;

    for ( int t = int( thread_index ); t < length; t += int( threads.x ) )
    {
        const int p = history_length + t;
        long shifted[kNgramMaxSize];

        for ( int s = 0; s < constants.ngram_size; ++s )
        {
            // An EOS among the s ids before this one cuts the n-gram; the EOS itself belongs to the segment it ends.
            long value = ngram_sequence_at( row_history, row_ids, history_length, p - s );

            for ( int back = 1; back <= s; ++back )
            {
                if ( ngram_sequence_at( row_history, row_ids, history_length, p - back ) == constants.eos_token_id )
                {
                    value = constants.eos_token_id;
                    break;
                }
            }

            shifted[s] = value;
        }

        device int* out = ngram_ids + ( size_t( group.x ) * length + t ) * constants.heads;

        // The products wrap, which only unsigned arithmetic promises.
        ulong mixed = ulong( shifted[0] ) * ulong( constants.multipliers[0] );

        for ( int order = 2; order <= constants.ngram_size; ++order )
        {
            mixed ^= ulong( shifted[order - 1] ) * ulong( constants.multipliers[order - 1] );

            for ( int head = 0; head < constants.heads_per_ngram; ++head )
            {
                const int global_head = ( order - 2 ) * constants.heads_per_ngram + head;
                const long prime = constants.head_vocab_sizes[global_head];

                // A floor mod: % keeps a negative dividend's sign, torch.remainder does not.
                long row = as_type<long>( mixed ) % prime;

                if ( row < 0 )
                {
                    row += prime;
                }

                out[global_head] = int( row + constants.head_offsets[global_head] );
            }
        }
    }

    threadgroup_barrier( mem_flags::mem_device );

    if ( constants.advance_history != 0 && thread_index == 0 )
    {
        // In place: entry j comes from length + j, which is past every entry already written.
        for ( int j = 0; j < history_length; ++j )
        {
            row_history[j] = int( ngram_sequence_at( row_history, row_ids, history_length, length + j ) );
        }
    }
}

struct NgramGatherShape
{
    uint row_width;
    uint table_rows;
};

// output[entry, :] = table[ngram_ids[entry], :], moved as bits. An id outside the table gives 0x7fff, a NaN in FP16 and in BF16.
kernel void ngram_gather(
    device const int* ngram_ids [[buffer(0)]],
    device const ushort* table [[buffer(1)]],
    device ushort* output [[buffer(2)]],
    constant NgramGatherShape& shape [[buffer(3)]],
    uint index [[thread_position_in_grid]] )
{
    const int row = ngram_ids[index / shape.row_width];
    const bool inside = row >= 0 && uint( row ) < shape.table_rows;

    output[index] = inside ? table[size_t( row ) * shape.row_width + index % shape.row_width] : ushort( 0x7fff );
}

// output = rows * scale, for rows of FP8 E4M3 codes. Rounds once.
template<typename TElement>
kernel void ngram_dequantize_fp8(
    device const uchar* rows [[buffer(0)]],
    device TElement* output [[buffer(1)]],
    constant float& scale [[buffer(2)]],
    uint index [[thread_position_in_grid]] )
{
    output[index] = TElement( kFp8E4M3Values[rows[index]] * scale );
}

template [[host_name("ngram_dequantize_fp8_half")]] kernel void ngram_dequantize_fp8<half>( device const uchar*, device half*, constant float&, uint );
template [[host_name("ngram_dequantize_fp8_bfloat")]] kernel void ngram_dequantize_fp8<bfloat>( device const uchar*, device bfloat*, constant float&, uint );
