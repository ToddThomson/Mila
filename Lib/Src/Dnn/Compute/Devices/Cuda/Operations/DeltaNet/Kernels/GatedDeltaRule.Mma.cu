/**
 * @file GatedDeltaRule.Mma.cu
 * @brief The chunked gated delta rule on the tensor cores, for BF16 heads whose dims are multiples of 16.
 */

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <stdexcept>
#include "device_launch_parameters.h"
#include "CudaUtils.h"
#include "GatedDeltaRule.Gates.cuh"
#include "GatedDeltaRule.Mma.cuh"

namespace Mila::Dnn::Compute::Cuda::DeltaNet
{
    namespace
    {
        constexpr int kEdge = 16;                       // one MMA tile
        constexpr int kSpan = 32;                       // steps a chunk
        constexpr int kHalves = kSpan / kEdge;
        constexpr int kMaxKeyTiles = kMmaMaxHeadDim / kEdge;
        constexpr int kElements = 8;                    // a 16 x 16 FP32 accumulator's values per lane
        constexpr int kMaxRowsPerWarp = 2 * kSpan;      // a head of 16 value columns has one warp

        using RowFragment = nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, kEdge, kEdge, kEdge, __nv_bfloat16, nvcuda::wmma::row_major>;
        using RowTransposedFragment = nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, kEdge, kEdge, kEdge, __nv_bfloat16, nvcuda::wmma::col_major>;
        using ColumnFragment = nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, kEdge, kEdge, kEdge, __nv_bfloat16, nvcuda::wmma::row_major>;
        using ColumnTransposedFragment = nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, kEdge, kEdge, kEdge, __nv_bfloat16, nvcuda::wmma::col_major>;
        using SumFragment = nvcuda::wmma::fragment<nvcuda::wmma::accumulator, kEdge, kEdge, kEdge, float>;

        /// An FP32 value as the sum of two BF16 ones, to about 17 bits.
        __device__ __forceinline__ void splitValue( float value, __nv_bfloat16& high, __nv_bfloat16& low )
        {
            high = __float2bfloat16( value );
            low = __float2bfloat16( value - __bfloat162float( high ) );
        }

        __device__ __forceinline__ float sumOverWarp( float value )
        {
            for ( int offset = 16; offset > 0; offset /= 2 )
            {
                value += __shfl_xor_sync( 0xffffffffu, value, offset );
            }

            return value;
        }

        /// The sum of the squares of the two BF16 values in @p pair, whose high halves are FP32's.
        __device__ __forceinline__ float squareOfPair( unsigned int pair )
        {
            const float first = __uint_as_float( pair << 16 );
            const float second = __uint_as_float( pair & 0xffff0000u );

            return first * first + second * second;
        }

        /// Add a tile of a [2][kSpan][kSpan] triangle in BF16 parts times a tile in BF16 parts; the product of the two
        /// low parts is below what the parts carry.
        __device__ __forceinline__ void multiplyParts( SumFragment& sum, const __nv_bfloat16* parts, int row, int column,
            const ColumnFragment& high, const ColumnFragment& low )
        {
            RowFragment rows;

            nvcuda::wmma::load_matrix_sync( rows, parts + row * kSpan + column, kSpan );
            nvcuda::wmma::mma_sync( sum, rows, high, sum );
            nvcuda::wmma::mma_sync( sum, rows, low, sum );
            nvcuda::wmma::load_matrix_sync( rows, parts + kSpan * kSpan + row * kSpan + column, kSpan );
            nvcuda::wmma::mma_sync( sum, rows, high, sum );
        }

        /**
         * @brief Solve 16 steps of 16 columns in place: x_t = rhs_t - sum over j < t of triangle_tj x_j.
         *
         * Two lanes a column, each holding the x_j of one parity of j in registers. The solution is also left in
         * @p high and @p low, [16][16] in two BF16 parts.
         */
        __device__ __forceinline__ void solveTile( const float* triangle, float* updates, int stride, __nv_bfloat16* high,
            __nv_bfloat16* low )
        {
            const int column = threadIdx.x & 15;
            const int side = ( threadIdx.x >> 4 ) & 1;
            float mine[ kEdge / 2 ];

            #pragma unroll
            for ( int t = 0; t < kEdge; ++t )
            {
                const float* row = triangle + t * kSpan;
                float taken = 0.0f;

                // At an odd t the last term is the even lane's alone: the strict triangle holds 0 on its diagonal.
                #pragma unroll
                for ( int i = 0; i < ( t + 1 ) / 2; ++i )
                {
                    taken += row[ 2 * i + side ] * mine[ i ];
                }

                taken += __shfl_xor_sync( 0xffffffffu, taken, 16 );

                const float value = updates[ t * stride + column ] - taken;

                if ( ( t & 1 ) == side )
                {
                    mine[ t / 2 ] = value;
                    updates[ t * stride + column ] = value;
                    splitValue( value, high[ t * kEdge + column ], low[ t * kEdge + column ] );
                }
                else if ( side == 1 )
                {
                    mine[ t / 2 ] = 0.0f;
                }
            }
        }

        /// Shared memory of one CTA. The rows of q and k are the stored BF16 values; their norms are applied after the
        /// products, so the tensor cores read them exactly.
        struct Staging
        {
            __nv_bfloat16* keys;        // [kSpan][head_k_dim]
            __nv_bfloat16* queries;     // [kSpan][head_k_dim]
            float* updates;             // [kSpan][head_v_dim], the solve's right-hand side, then its solution
            float* solve;               // [kSpan][kSpan], the strictly lower triangle
            __nv_bfloat16* solve_parts;     // [2][kSpan][kSpan], the same in two BF16 parts
            __nv_bfloat16* readout_parts;   // [2][kSpan][kSpan], the lower triangle with its diagonal
            float* cumulative;          // [kSpan], the log decay from the chunk's start through step t
            float* beta;                // [kSpan]
            float* key_scale;           // [kSpan]
            float* query_scale;         // [kSpan]
            unsigned char* scratch;     // kWarpScratchBytes a warp

            __device__ Staging( unsigned char* shared, int head_k_dim, int head_v_dim )
            {
                keys = reinterpret_cast<__nv_bfloat16*>( shared );
                queries = keys + kSpan * head_k_dim;
                updates = reinterpret_cast<float*>( queries + kSpan * head_k_dim );
                solve = updates + kSpan * head_v_dim;
                solve_parts = reinterpret_cast<__nv_bfloat16*>( solve + kSpan * kSpan );
                readout_parts = solve_parts + 2 * kSpan * kSpan;
                cumulative = reinterpret_cast<float*>( readout_parts + 2 * kSpan * kSpan );
                beta = cumulative + kSpan;
                key_scale = beta + kSpan;
                query_scale = key_scale + kSpan;
                scratch = reinterpret_cast<unsigned char*>( query_scale + kSpan );
            }
        };

        // The largest user: kSpan x kEdge updates in two BF16 parts.
        constexpr int kWarpScratchBytes = 2 * kSpan * kEdge * static_cast<int>( sizeof( __nv_bfloat16 ) );

        /**
         * @brief gated_delta_rule_chunked_kernel's arithmetic, its products on the tensor cores.
         *
         * One CTA per (batch, value head) and one warp per 16 value columns, which holds its columns of the state in
         * FP32 accumulators for the whole call. For each chunk of 32 steps:
         *
         *   R = K S, P = Q S                       tensor cores, S as two BF16 parts
         *   G = K K^T, H = Q K^T                   tensor cores, exact inputs
         *   u_t = beta_t ( v_t - decay_t R_t ) - sum over j < t of beta_t e^( c_t - c_j ) G_tj u_j     by halves of 16
         *   out_t = decay_t P_t + sum over j <= t of e^( c_t - c_j ) H_tj u_j     tensor cores, both factors in parts
         *   S = decay S + sum over j of k_j (x) e^( c_end - c_j ) u_j      tensor cores, u as two BF16 parts
         *
         * A chunk shorter than 32 is filled with zero keys, queries and betas, whose updates are zero.
         */
        __global__ void gated_delta_rule_mma_kernel( __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ q,
            const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v, const __nv_bfloat16* __restrict__ a,
            const __nv_bfloat16* __restrict__ b, const __nv_bfloat16* __restrict__ A_log, const __nv_bfloat16* __restrict__ dt_bias,
            float* __restrict__ state, int steps, int num_k_heads, int num_v_heads, int head_k_dim, int head_v_dim )
        {
            using namespace nvcuda;

            extern __shared__ __align__( 32 ) unsigned char shared[];

            const Staging staged( shared, head_k_dim, head_v_dim );

            const int batch_index = blockIdx.x / num_v_heads;
            const int head = blockIdx.x % num_v_heads;
            const int k_head = head / ( num_v_heads / num_k_heads );
            const int warp = threadIdx.x / 32;
            const int lane = threadIdx.x & 31;
            const int warps = blockDim.x / 32;
            const int first_column = warp * kEdge;
            const int key_tiles = head_k_dim / kEdge;
            const int q_width = num_k_heads * head_k_dim;
            const int v_width = num_v_heads * head_v_dim;

            unsigned char* scratch = staged.scratch + warp * kWarpScratchBytes;
            auto* high = reinterpret_cast<__nv_bfloat16*>( scratch );
            auto* low = high + kSpan * kEdge;

            // Which element of a tile each of a lane's accumulator values is: the layout is the hardware's, so a tile
            // of its own indices says it.
            int place[ kElements ];
            {
                auto* indices = reinterpret_cast<float*>( scratch );

                for ( int i = lane; i < kEdge * kEdge; i += 32 )
                {
                    indices[ i ] = static_cast<float>( i );
                }

                __syncwarp();

                SumFragment probe;
                wmma::load_matrix_sync( probe, indices, kEdge, wmma::mem_row_major );

                for ( int e = 0; e < kElements; ++e )
                {
                    place[ e ] = static_cast<int>( probe.x[ e ] );
                }

                __syncwarp();
            }

            float* head_state = state + static_cast<long long>( blockIdx.x ) * head_k_dim * head_v_dim + first_column;
            SumFragment held[ kMaxKeyTiles ];

            #pragma unroll
            for ( int tile = 0; tile < kMaxKeyTiles; ++tile )
            {
                if ( tile < key_tiles )
                {
                    wmma::load_matrix_sync( held[ tile ], head_state + tile * kEdge * head_v_dim, head_v_dim, wmma::mem_row_major );
                }
            }

            const float scale = rsqrtf( static_cast<float>( head_k_dim ) );
            const float decay_rate = expf( toFloat( A_log[ head ] ) );
            const float gate_bias = toFloat( dt_bias[ head ] );
            const __nv_bfloat16 zero = __float2bfloat16( 0.0f );

            for ( int base = 0; base < steps; base += kSpan )
            {
                const int span = min( kSpan, steps - base );
                const long long first_step = static_cast<long long>( batch_index ) * steps + base;

                // Rows 0 .. kSpan - 1 are the keys, the next kSpan the queries. A lane takes four values of each of its
                // warp's rows, and every load is issued before the first norm waits for one.
                {
                    const int row_count = 2 * kSpan / warps;
                    float squares[ kMaxRowsPerWarp ];

                    #pragma unroll
                    for ( int r = 0; r < kMaxRowsPerWarp; ++r )
                    {
                        const int row = warp + r * warps;
                        const bool is_query = row >= kSpan;
                        const int t = is_query ? row - kSpan : row;

                        squares[ r ] = 0.0f;

                        if ( r < row_count && 4 * lane < head_k_dim )
                        {
                            const auto* source = reinterpret_cast<const uint2*>( ( is_query ? q : k )
                                + ( first_step + t ) * q_width + k_head * head_k_dim );
                            auto* target = reinterpret_cast<uint2*>( ( is_query ? staged.queries : staged.keys ) + t * head_k_dim );
                            const uint2 four = t < span ? source[ lane ] : make_uint2( 0u, 0u );

                            target[ lane ] = four;
                            squares[ r ] = squareOfPair( four.x ) + squareOfPair( four.y );
                        }
                    }

                    for ( int r = 0; r < row_count; ++r )
                    {
                        const int row = warp + r * warps;
                        const bool is_query = row >= kSpan;
                        const float total = sumOverWarp( squares[ r ] );

                        if ( lane == 0 )
                        {
                            ( is_query ? staged.query_scale : staged.key_scale )[ row % kSpan ] =
                                rsqrtf( total + 1e-6f ) * ( is_query ? scale : 1.0f );
                        }
                    }
                }

                for ( int t = threadIdx.x; t < kSpan; t += blockDim.x )
                {
                    const long long at = ( first_step + t ) * num_v_heads + head;

                    staged.beta[ t ] = t < span ? sigmoid( toFloat( b[ at ] ) ) : 0.0f;
                    staged.cumulative[ t ] = t < span ? -decay_rate * softplus( toFloat( a[ at ] ) + gate_bias ) : 0.0f;
                }

                __syncthreads();

                if ( threadIdx.x == 0 )
                {
                    float total = 0.0f;

                    for ( int t = 0; t < kSpan; ++t )
                    {
                        total += staged.cumulative[ t ];
                        staged.cumulative[ t ] = total;
                    }
                }

                // The state's products with the chunk's keys and queries, a tile of the state at a time.
                SumFragment read[ kHalves ];
                SumFragment attended[ kHalves ];

                #pragma unroll
                for ( int half = 0; half < kHalves; ++half )
                {
                    wmma::fill_fragment( read[ half ], 0.0f );
                    wmma::fill_fragment( attended[ half ], 0.0f );
                }

                #pragma unroll
                for ( int tile = 0; tile < kMaxKeyTiles; ++tile )
                {
                    if ( tile < key_tiles )
                    {
                        #pragma unroll
                        for ( int e = 0; e < kElements; ++e )
                        {
                            splitValue( held[ tile ].x[ e ], high[ place[ e ] ], low[ place[ e ] ] );
                        }

                        __syncwarp();

                        ColumnFragment state_high;
                        ColumnFragment state_low;
                        wmma::load_matrix_sync( state_high, high, kEdge );
                        wmma::load_matrix_sync( state_low, low, kEdge );

                        #pragma unroll
                        for ( int half = 0; half < kHalves; ++half )
                        {
                            const int corner = half * kEdge * head_k_dim + tile * kEdge;
                            RowFragment rows;

                            wmma::load_matrix_sync( rows, staged.keys + corner, head_k_dim );
                            wmma::mma_sync( read[ half ], rows, state_high, read[ half ] );
                            wmma::mma_sync( read[ half ], rows, state_low, read[ half ] );

                            wmma::load_matrix_sync( rows, staged.queries + corner, head_k_dim );
                            wmma::mma_sync( attended[ half ], rows, state_high, attended[ half ] );
                            wmma::mma_sync( attended[ half ], rows, state_low, attended[ half ] );
                        }

                        __syncwarp();
                    }
                }

                __syncthreads();

                // The two triangles, a 16 x 16 tile of one of them at a time.
                for ( int job = warp; job < 2 * kHalves * kHalves; job += warps )
                {
                    const bool is_readout = job >= kHalves * kHalves;
                    const int row_half = ( job / kHalves ) % kHalves;
                    const int column_half = job % kHalves;
                    const __nv_bfloat16* left = ( is_readout ? staged.queries : staged.keys ) + row_half * kEdge * head_k_dim;
                    const __nv_bfloat16* right = staged.keys + column_half * kEdge * head_k_dim;

                    SumFragment gram;
                    wmma::fill_fragment( gram, 0.0f );

                    for ( int tile = 0; tile < key_tiles; ++tile )
                    {
                        RowFragment rows;
                        ColumnTransposedFragment columns;

                        wmma::load_matrix_sync( rows, left + tile * kEdge, head_k_dim );
                        wmma::load_matrix_sync( columns, right + tile * kEdge, head_k_dim );
                        wmma::mma_sync( gram, rows, columns, gram );
                    }

                    #pragma unroll
                    for ( int e = 0; e < kElements; ++e )
                    {
                        const int t = row_half * kEdge + place[ e ] / kEdge;
                        const int j = column_half * kEdge + place[ e ] % kEdge;
                        const bool inside = is_readout ? j <= t : j < t;
                        const float row_scale = is_readout ? staged.query_scale[ t ] : staged.key_scale[ t ] * staged.beta[ t ];

                        const float value = inside
                            ? gram.x[ e ] * row_scale * staged.key_scale[ j ] * expf( staged.cumulative[ t ] - staged.cumulative[ j ] )
                            : 0.0f;
                        __nv_bfloat16* parts = ( is_readout ? staged.readout_parts : staged.solve_parts ) + t * kSpan + j;

                        splitValue( value, parts[ 0 ], parts[ kSpan * kSpan ] );

                        if ( !is_readout )
                        {
                            staged.solve[ t * kSpan + j ] = value;
                        }
                    }
                }

                // The right-hand side: beta ( v - decay K S ).
                #pragma unroll
                for ( int half = 0; half < kHalves; ++half )
                {
                    #pragma unroll
                    for ( int e = 0; e < kElements; ++e )
                    {
                        const int t = half * kEdge + place[ e ] / kEdge;
                        const int column = first_column + place[ e ] % kEdge;
                        const float value = t < span
                            ? toFloat( v[ ( first_step + t ) * v_width + head * head_v_dim + column ] ) : 0.0f;

                        staged.updates[ t * head_v_dim + column ] = staged.beta[ t ]
                            * ( value - expf( staged.cumulative[ t ] ) * staged.key_scale[ t ] * read[ half ].x[ e ] );
                    }
                }

                __syncthreads();

                // Forward substitution, a warp in its own columns, 16 steps at a time: the second half first gives up what
                // the first half's solution takes from it.
                ColumnFragment solved_high[ kHalves ];
                ColumnFragment solved_low[ kHalves ];

                #pragma unroll
                for ( int half = 0; half < kHalves; ++half )
                {
                    if ( half > 0 )
                    {
                        SumFragment taken;
                        wmma::fill_fragment( taken, 0.0f );
                        multiplyParts( taken, staged.solve_parts, kEdge, 0, solved_high[ 0 ], solved_low[ 0 ] );

                        #pragma unroll
                        for ( int e = 0; e < kElements; ++e )
                        {
                            staged.updates[ ( kEdge + place[ e ] / kEdge ) * head_v_dim + first_column + place[ e ] % kEdge ] -= taken.x[ e ];
                        }

                        __syncwarp();
                    }

                    solveTile( staged.solve + half * kEdge * ( kSpan + 1 ), staged.updates + half * kEdge * head_v_dim + first_column,
                        head_v_dim, high, low );
                    __syncwarp();
                    wmma::load_matrix_sync( solved_high[ half ], high, kEdge );
                    wmma::load_matrix_sync( solved_low[ half ], low, kEdge );
                    __syncwarp();
                }

                #pragma unroll
                for ( int half = 0; half < kHalves; ++half )
                {
                    #pragma unroll
                    for ( int e = 0; e < kElements; ++e )
                    {
                        const int t = half * kEdge + place[ e ] / kEdge;

                        attended[ half ].x[ e ] *= expf( staged.cumulative[ t ] ) * staged.query_scale[ t ];
                    }

                    #pragma unroll
                    for ( int from = 0; from <= half; ++from )
                    {
                        multiplyParts( attended[ half ], staged.readout_parts, half * kEdge, from * kEdge, solved_high[ from ], solved_low[ from ] );
                    }

                    #pragma unroll
                    for ( int e = 0; e < kElements; ++e )
                    {
                        const int t = half * kEdge + place[ e ] / kEdge;
                        const int column = first_column + place[ e ] % kEdge;

                        if ( t < span )
                        {
                            out[ ( first_step + t ) * v_width + head * head_v_dim + column ] = __float2bfloat16( attended[ half ].x[ e ] );
                        }
                    }
                }

                // The state at the chunk's end.
                const float end = staged.cumulative[ kSpan - 1 ];

                for ( int i = lane; i < kSpan * kEdge; i += 32 )
                {
                    const int j = i / kEdge;

                    splitValue( staged.updates[ j * head_v_dim + first_column + i % kEdge ] * staged.key_scale[ j ]
                        * expf( end - staged.cumulative[ j ] ), high[ i ], low[ i ] );
                }

                __syncwarp();

                ColumnFragment update_high[ kHalves ];
                ColumnFragment update_low[ kHalves ];

                #pragma unroll
                for ( int half = 0; half < kHalves; ++half )
                {
                    wmma::load_matrix_sync( update_high[ half ], high + half * kEdge * kEdge, kEdge );
                    wmma::load_matrix_sync( update_low[ half ], low + half * kEdge * kEdge, kEdge );
                }

                const float decay = expf( end );

                #pragma unroll
                for ( int tile = 0; tile < kMaxKeyTiles; ++tile )
                {
                    if ( tile < key_tiles )
                    {
                        #pragma unroll
                        for ( int e = 0; e < kElements; ++e )
                        {
                            held[ tile ].x[ e ] *= decay;
                        }

                        #pragma unroll
                        for ( int half = 0; half < kHalves; ++half )
                        {
                            RowTransposedFragment columns;

                            wmma::load_matrix_sync( columns, staged.keys + half * kEdge * head_k_dim + tile * kEdge, head_k_dim );
                            wmma::mma_sync( held[ tile ], columns, update_high[ half ], held[ tile ] );
                            wmma::mma_sync( held[ tile ], columns, update_low[ half ], held[ tile ] );
                        }
                    }
                }

                // The next chunk overwrites the staging.
                __syncthreads();
            }

            #pragma unroll
            for ( int tile = 0; tile < kMaxKeyTiles; ++tile )
            {
                if ( tile < key_tiles )
                {
                    wmma::store_matrix_sync( head_state + tile * kEdge * head_v_dim, held[ tile ], head_v_dim, wmma::mem_row_major );
                }
            }
        }
    }

    size_t gatedDeltaRuleMmaSharedBytes( int head_k_dim, int head_v_dim )
    {
        return static_cast<size_t>( 2 * kSpan * head_k_dim ) * sizeof( __nv_bfloat16 )
            + static_cast<size_t>( kSpan * head_v_dim + 3 * kSpan * kSpan + 4 * kSpan ) * sizeof( float )
            + static_cast<size_t>( head_v_dim / kEdge ) * kWarpScratchBytes;
    }

    void launchGatedDeltaRuleMma( __nv_bfloat16* out, const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
        const __nv_bfloat16* a, const __nv_bfloat16* b, const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias, float* state,
        int batch, int steps, int num_k_heads, int num_v_heads, int head_k_dim, int head_v_dim, cudaStream_t stream )
    {
        if ( !gatedDeltaRuleMmaTakes( head_k_dim, head_v_dim ) )
        {
            throw std::invalid_argument( "launchGatedDeltaRuleMma: a head's dims must be multiples of 16, up to 128" );
        }

        const size_t shared_bytes = gatedDeltaRuleMmaSharedBytes( head_k_dim, head_v_dim );

        if ( shared_bytes > 48 * 1024 )
        {
            cudaCheck( cudaFuncSetAttribute( gated_delta_rule_mma_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>( shared_bytes ) ) );
        }

        gated_delta_rule_mma_kernel<<<batch * num_v_heads, head_v_dim / kEdge * 32, shared_bytes, stream>>>(
            out, q, k, v, a, b, A_log, dt_bias, state, steps, num_k_heads, num_v_heads, head_k_dim, head_v_dim );
        cudaCheck( cudaGetLastError() );
    }
}
