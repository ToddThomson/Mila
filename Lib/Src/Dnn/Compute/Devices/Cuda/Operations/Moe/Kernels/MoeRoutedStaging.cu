// A short prefill's copy of the host experts it is routed to into a staging slot. See Moe.cuh.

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

        // Blocks that share one expert's copy: enough reads in flight to keep the link busy with few experts routed.
        constexpr int kBlocksPerExpert = 16;

        __global__ void __launch_bounds__( kThreads ) moe_stage_routed_int4_kernel(
            const int32_t* __restrict__ indices, int choices, const int32_t* __restrict__ host_rows,
            ExpertCopyRegions regions )
        {
            const int expert = blockIdx.x;
            const int row = host_rows[ expert ];

            if ( row < 0 )
            {
                return;
            }

            __shared__ int routed;

            if ( threadIdx.x == 0 )
            {
                routed = 0;
            }

            __syncthreads();

            for ( int choice = threadIdx.x; choice < choices; choice += kThreads )
            {
                if ( indices[ choice ] == expert )
                {
                    routed = 1;
                }
            }

            __syncthreads();

            if ( !routed )
            {
                return;
            }

            for ( int region = 0; region < kExpertCopyRegions; ++region )
            {
                const ExpertCopyRegion& copy = regions.region[ region ];
                const int64_t units = copy.expert_bytes / 16;
                const uint4* source = reinterpret_cast<const uint4*>( copy.source + row * copy.expert_bytes );
                uint4* destination = reinterpret_cast<uint4*>( copy.destination + row * copy.expert_bytes );

                for ( int64_t unit = int64_t( blockIdx.y ) * kThreads + threadIdx.x; unit < units; unit += int64_t( kBlocksPerExpert ) * kThreads )
                {
                    destination[ unit ] = source[ unit ];
                }
            }
        }
    }

    void launch_moe_stage_routed_int4(
        const int32_t* indices, int choices, const int32_t* host_rows, const ExpertCopyRegions& regions, int experts,
        cudaStream_t stream )
    {
        if ( choices == 0 || experts == 0 )
        {
            return;
        }

        moe_stage_routed_int4_kernel<<<dim3( experts, kBlocksPerExpert ), kThreads, 0, stream>>>(
            indices, choices, host_rows, regions );

        cudaCheck( cudaGetLastError() );
    }
}
