// What a background trade of experts asks of the card between two decode steps. See Moe.cuh and CudaExpertTrader.

#include <cstdint>
#include <cuda_runtime.h>
#include "device_launch_parameters.h"
#include "CudaUtils.h"
#include "Moe.cuh"

namespace Mila::Dnn::Compute::Cuda::Moe
{
    namespace
    {
        constexpr int kThreads = 256;

        __global__ void __launch_bounds__( kThreads ) moe_edit_expert_tables_kernel( const ExpertTableEdit* __restrict__ edits, int count )
        {
            for ( int i = threadIdx.x; i < count; i += kThreads )
            {
                const ExpertTableEdit edit = edits[ i ];

                for ( int entry = 0; entry < 4; ++entry )
                {
                    *edit.entries[ entry ] = edit.rows[ entry ];
                }

                *edit.host_row = edit.row;
            }
        }

        // One block a bank.
        __global__ void __launch_bounds__( kThreads ) moe_take_expert_uses_kernel(
            int32_t* const* __restrict__ uses, int experts, int32_t* __restrict__ taken )
        {
            const int bank = blockIdx.x;
            int32_t* counts = uses[ bank ];

            if ( counts == nullptr )
            {
                return;
            }

            for ( int expert = threadIdx.x; expert < experts; expert += kThreads )
            {
                taken[ bank * experts + expert ] = counts[ expert ];
                counts[ expert ] = 0;
            }
        }
    }

    void launch_moe_edit_expert_tables( const ExpertTableEdit* edits, int count, cudaStream_t stream )
    {
        if ( count == 0 )
        {
            return;
        }

        moe_edit_expert_tables_kernel<<<1, kThreads, 0, stream>>>( edits, count );

        cudaCheck( cudaGetLastError() );
    }

    void launch_moe_take_expert_uses( int32_t* const* uses, int banks, int experts, int32_t* taken, cudaStream_t stream )
    {
        if ( banks == 0 || experts == 0 )
        {
            return;
        }

        moe_take_expert_uses_kernel<<<banks, kThreads, 0, stream>>>( uses, experts, taken );

        cudaCheck( cudaGetLastError() );
    }
}
