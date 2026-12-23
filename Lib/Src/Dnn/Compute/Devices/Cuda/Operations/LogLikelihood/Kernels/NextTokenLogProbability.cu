// Device-side next-token log-probability: one block a row of logits, or several where the rows are few. The host reference is
// Dnn::nextTokenLogProbability (SequenceLogLikelihood.ixx), which this follows step for step.

#include "NextTokenLogProbability.cuh"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace Mila::Dnn::Compute::Cuda::LogLikelihood
{
    namespace
    {
        constexpr int kBlock = 256;

        // The least a block reads of a row it shares: 32 logits a thread.
        constexpr int kPartLength = 8192;

        __device__ inline float to_float( float v ) { return v; }
        __device__ inline float to_float( __nv_bfloat16 v ) { return __bfloat162float( v ); }

        __device__ inline float capped( float logit, float softcap )
        {
            return softcap > 0.0f ? softcap * tanhf( logit / softcap ) : logit;
        }

        /// Part @p part of a row, [begin, end) of its logits, by one block: the part's maximum, and its exponentials with that
        /// maximum subtracted, summed in double. Valid on thread 0.
        template <typename TNative>
        __device__ inline LogitsPart reduce_part( const TNative* row_logits, int begin, int end, float softcap,
            float* s_max, double* s_sum )
        {
            const int tid = threadIdx.x;

            float local_max = -FLT_MAX;

            for ( int v = begin + tid; v < end; v += kBlock )
            {
                local_max = fmaxf( local_max, capped( to_float( row_logits[ v ] ), softcap ) );
            }

            s_max[ tid ] = local_max;
            __syncthreads();

            for ( int stride = kBlock / 2; stride > 0; stride >>= 1 )
            {
                if ( tid < stride )
                {
                    s_max[ tid ] = fmaxf( s_max[ tid ], s_max[ tid + stride ] );
                }

                __syncthreads();
            }

            const float part_max = s_max[ 0 ];
            double local_sum = 0.0;

            for ( int v = begin + tid; v < end; v += kBlock )
            {
                local_sum += exp( static_cast<double>( capped( to_float( row_logits[ v ] ), softcap ) - part_max ) );
            }

            s_sum[ tid ] = local_sum;
            __syncthreads();

            for ( int stride = kBlock / 2; stride > 0; stride >>= 1 )
            {
                if ( tid < stride )
                {
                    s_sum[ tid ] += s_sum[ tid + stride ];
                }

                __syncthreads();
            }

            return { s_sum[ 0 ], part_max };
        }

        template <typename TNative>
        __device__ inline float log_probability_of(
            const TNative* row_logits, int32_t target, int vocab, float softcap, const LogitsPart& row )
        {
            if ( target < 0 || target >= vocab )
                return __int_as_float( 0x7fc00000 );

            const float target_logit = capped( to_float( row_logits[ target ] ), softcap );

            return static_cast<float>( static_cast<double>( target_logit - row.maximum ) - log( row.sum ) );
        }

        // One block a row.
        template <typename TNative>
        __global__ void next_token_log_probability_kernel(
            const TNative* logits, const int32_t* tokens, float* log_probabilities, int vocab, float softcap )
        {
            __shared__ float s_max[ kBlock ];
            __shared__ double s_sum[ kBlock ];

            const int row = blockIdx.x;
            const TNative* row_logits = logits + static_cast<int64_t>( row ) * vocab;
            const LogitsPart whole = reduce_part( row_logits, 0, vocab, softcap, s_max, s_sum );

            if ( threadIdx.x == 0 )
            {
                log_probabilities[ row ] = log_probability_of( row_logits, tokens[ row + 1 ], vocab, softcap, whole );
            }
        }

        // One block a part of a row, for windows of too few rows to occupy the device a block a row.
        template <typename TNative>
        __global__ void next_token_log_probability_part_kernel(
            const TNative* logits, LogitsPart* parts, int parts_a_row, int part_length, int vocab, float softcap )
        {
            __shared__ float s_max[ kBlock ];
            __shared__ double s_sum[ kBlock ];

            const int row = blockIdx.x / parts_a_row;
            const int begin = ( blockIdx.x % parts_a_row ) * part_length;
            const int end = begin + part_length < vocab ? begin + part_length : vocab;
            const LogitsPart part = reduce_part(
                logits + static_cast<int64_t>( row ) * vocab, begin, end, softcap, s_max, s_sum );

            if ( threadIdx.x == 0 )
            {
                parts[ blockIdx.x ] = part;
            }
        }

        // The parts of each row brought to the row's maximum, one thread a row.
        template <typename TNative>
        __global__ void next_token_log_probability_combine_kernel( const TNative* logits, const LogitsPart* parts,
            const int32_t* tokens, float* log_probabilities, int rows, int parts_a_row, int vocab, float softcap )
        {
            const int row = threadIdx.x;

            if ( row >= rows )
                return;

            const LogitsPart* row_parts = parts + row * parts_a_row;
            LogitsPart whole{ 0.0, -FLT_MAX };

            for ( int part = 0; part < parts_a_row; ++part )
            {
                whole.maximum = fmaxf( whole.maximum, row_parts[ part ].maximum );
            }

            for ( int part = 0; part < parts_a_row; ++part )
            {
                whole.sum += row_parts[ part ].sum * exp( static_cast<double>( row_parts[ part ].maximum - whole.maximum ) );
            }

            log_probabilities[ row ] = log_probability_of(
                logits + static_cast<int64_t>( row ) * vocab, tokens[ row + 1 ], vocab, softcap, whole );
        }

        template <typename TNative>
        void launch( const TNative* logits, const int32_t* tokens, float* log_probabilities, LogitsPart* parts,
            int rows, int vocab, float softcap, cudaStream_t stream )
        {
            if ( rows <= 0 )
                return;

            const int parts_a_row = min( kMostPartsARow, ( vocab + kPartLength - 1 ) / kPartLength );

            if ( rows > kMostRowsInParts || parts_a_row < 2 )
            {
                next_token_log_probability_kernel<TNative><<<rows, kBlock, 0, stream>>>(
                    logits, tokens, log_probabilities, vocab, softcap );

                return;
            }

            const int part_length = ( vocab + parts_a_row - 1 ) / parts_a_row;

            next_token_log_probability_part_kernel<TNative><<<rows * parts_a_row, kBlock, 0, stream>>>(
                logits, parts, parts_a_row, part_length, vocab, softcap );
            next_token_log_probability_combine_kernel<TNative><<<1, kMostRowsInParts, 0, stream>>>(
                logits, parts, tokens, log_probabilities, rows, parts_a_row, vocab, softcap );
        }
    }

    void cuda_next_token_log_probability_fp32(
        const float* logits, const int32_t* tokens, float* log_probabilities, LogitsPart* parts,
        int rows, int vocab, float softcap, cudaStream_t stream )
    {
        launch( logits, tokens, log_probabilities, parts, rows, vocab, softcap, stream );
    }

    void cuda_next_token_log_probability_bf16(
        const __nv_bfloat16* logits, const int32_t* tokens, float* log_probabilities, LogitsPart* parts,
        int rows, int vocab, float softcap, cudaStream_t stream )
    {
        launch( logits, tokens, log_probabilities, parts, rows, vocab, softcap, stream );
    }
}
