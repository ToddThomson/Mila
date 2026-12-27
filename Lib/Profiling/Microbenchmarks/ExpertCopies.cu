// What Qwen 4's expert copies and background trades cost (Dnn/Models/Qwen4/Qwen4-MoE.md 6.1, step 1), before either is built.
//
// A token here is 40 layers of the library's own Q4_0 gather kernels (MoeGather.cu, linked in unchanged) over 8 experts
// a layer, recorded once and replayed. Each layer has 64 experts in device memory and 64 in pinned host memory, none
// shared between layers, so every read comes from memory.
//
//   choose  what a token costs with a set number of its 320 experts missing from the card:
//             in-place   a missing expert is read across the link and forgotten, as the library does today
//             two        a kernel chooses a slot for each missing expert, a second copies them, then the gather
//             one        the same choice and copy in a single kernel
//   trade   the time between tokens with experts changing places every 32 tokens, on tokens padded with device reads
//           to about the model's own length:
//             none       no trades
//             today      the library's sequence up to 0.21.0-dev+219: wait, read the counts, swap, wait, rewrite the table
//             at once    the background trade (decision D), every layer starting its copies as soon as it can
//             spread     the same, with the copies started at one token held to an even share
//             one way    as many copies into slots as the others make trades: the host choosing the copies
//   check   every arm's outputs against the in-place arm's bit for bit, over routing that reaches traded experts, and
//           every expert's bytes afterwards; then a trade made wrong on purpose, which the comparison must catch
//
//   nvcc: see README.md
//   CUDA_VISIBLE_DEVICES=GPU-<uuid> ExpertCopies.exe [ballast MiB a layer] [choose | trade | check | all]

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <numeric>
#include <random>
#include <vector>

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "Moe.cuh"
#include "../../Src/Dnn/Components/Activations/Activation/Kernels/ElementwiseActivation.h"

#define CHECK( x ) do { const cudaError_t e = ( x ); if ( e != cudaSuccess ) { \
    std::printf( "CUDA error %s at line %d: %s\n", #x, __LINE__, cudaGetErrorString( e ) ); std::exit( 1 ); } } while ( 0 )

using Mila::Dnn::Compute::Cuda::Moe::Int4ExpertRows;

namespace
{
    constexpr int kLayers = 40;
    constexpr int kTopK = 8;
    constexpr int kHidden = 2048;
    constexpr int kIntermediate = 512;
    constexpr int kDeviceExperts = 64;
    constexpr int kHostExperts = 64;
    constexpr int kExperts = kDeviceExperts + kHostExperts;
    constexpr int kHostRows = kHostExperts + 1;
    constexpr int kSlots = 38;
    constexpr int kRoutes = 512;
    constexpr int kInterval = 32;

    constexpr int kRegions = 4;
    constexpr std::size_t kRegionBytes[ kRegions ] = { 1u << 20, 128u << 10, 512u << 10, 64u << 10 };
    constexpr std::size_t kExpertBytes = 1728u << 10;

    constexpr int kChooserThreads = 64;
    constexpr int kCopyThreads = 256;
    constexpr int kBlocksPerExpert = 16;

    using Clock = std::chrono::steady_clock;

    double millisecondsSince( Clock::time_point start )
    {
        return std::chrono::duration<double, std::milli>( Clock::now() - start ).count();
    }

    // ---- Kernels ----------------------------------------------------------------------------------------------------

    struct SlotState
    {
        int32_t expert[ kChooserThreads ];
        int32_t used[ kChooserThreads ];
    };

    struct CopyList
    {
        int32_t host_row[ kTopK ];
        int32_t slot[ kTopK ];
    };

    struct LayerCopies
    {
        const int32_t* indices;
        const int32_t* host_rows;
        Int4ExpertRows* gate_up;
        Int4ExpertRows* down;
        const uint8_t* host[ kRegions ];
        uint8_t* slots;
        SlotState* state;
        CopyList* list;
        const int32_t* step;
    };

    // The token's routing, from the sequence uploaded before the run.
    __global__ void route_kernel( const int32_t* routes, int32_t* indices, int32_t* step )
    {
        const int now = *step;

        for ( int i = threadIdx.x; i < kLayers * kTopK; i += blockDim.x )
            indices[ i ] = routes[ int64_t( now % kRoutes ) * kLayers * kTopK + i ];

        __syncthreads();

        if ( threadIdx.x == 0 )
            *step = now + 1;
    }

    __device__ __forceinline__ Int4ExpertRows rowsAt( const uint8_t* codes, const uint8_t* scales )
    {
        return { codes, reinterpret_cast<const __half*>( scales ) };
    }

    __device__ __forceinline__ void pointAtSlot( const LayerCopies& layer, int expert, int slot )
    {
        const uint8_t* base = layer.slots + slot * kExpertBytes;

        layer.gate_up[ expert ] = rowsAt( base, base + ( 1u << 20 ) );
        layer.down[ expert ] = rowsAt( base + ( 1152u << 10 ), base + ( 1664u << 10 ) );
    }

    __device__ __forceinline__ void pointAtHost( const LayerCopies& layer, int expert )
    {
        const int64_t row = layer.host_rows[ expert ];

        layer.gate_up[ expert ] = rowsAt( layer.host[ 0 ] + row * ( 1u << 20 ), layer.host[ 1 ] + row * ( 128u << 10 ) );
        layer.down[ expert ] = rowsAt( layer.host[ 2 ] + row * ( 512u << 10 ), layer.host[ 3 ] + row * ( 64u << 10 ) );
    }

    struct ChoiceShared
    {
        int hit[ kTopK ];
        int64_t least[ 2 ];
        int slot[ kTopK ];
        int evicted[ kTopK ];
    };

    // Two warps, a thread a slot. Every block that runs it on the same state makes the same choice; @p before is read
    // and, where @p writes, @p after and the expert table are written.
    __device__ __forceinline__ void choose( const LayerCopies& layer, const SlotState* before, SlotState* after, int now,
        bool writes, ChoiceShared& shared, CopyList& list )
    {
        const int thread = threadIdx.x;
        const bool chooser = thread < kChooserThreads;
        const bool is_slot = thread < kSlots;

        int expert = is_slot ? before->expert[ thread ] : -2;
        int used = is_slot ? before->used[ thread ] : INT_MAX;
        int chosen[ kTopK ];
        int host_row[ kTopK ];

        if ( chooser )
        {
            for ( int i = 0; i < kTopK; ++i )
            {
                chosen[ i ] = layer.indices[ i ];
                host_row[ i ] = layer.host_rows[ chosen[ i ] ];
            }
        }

        if ( thread < kTopK )
        {
            shared.hit[ thread ] = 0;
            list.host_row[ thread ] = -1;
            list.slot[ thread ] = -1;
            shared.evicted[ thread ] = -1;
        }

        __syncthreads();

        if ( is_slot )
        {
            for ( int i = 0; i < kTopK; ++i )
            {
                if ( expert == chosen[ i ] )
                {
                    shared.hit[ i ] = 1;
                    used = now;
                }
            }
        }

        __syncthreads();

        for ( int i = 0; i < kTopK; ++i )
        {
            if ( chooser && host_row[ i ] >= 0 && !shared.hit[ i ] )
            {
                int64_t least = ( int64_t( used ) << 8 ) | thread;

                for ( int offset = 16; offset > 0; offset >>= 1 )
                {
                    const int64_t other = __shfl_xor_sync( 0xffffffff, least, offset );
                    least = other < least ? other : least;
                }

                if ( thread % 32 == 0 )
                    shared.least[ thread / 32 ] = least;
            }

            __syncthreads();

            if ( chooser && host_row[ i ] >= 0 && !shared.hit[ i ] )
            {
                const int64_t least = shared.least[ 0 ] < shared.least[ 1 ] ? shared.least[ 0 ] : shared.least[ 1 ];

                if ( thread == int( least & 0xFF ) )
                {
                    shared.evicted[ i ] = expert;
                    list.slot[ i ] = thread;
                    list.host_row[ i ] = host_row[ i ];
                    expert = chosen[ i ];
                    used = now;
                }
            }

            __syncthreads();
        }

        if ( !writes )
            return;

        if ( is_slot )
        {
            after->expert[ thread ] = expert;
            after->used[ thread ] = used;
        }

        if ( thread < kTopK && list.slot[ thread ] >= 0 )
        {
            if ( shared.evicted[ thread ] >= 0 )
                pointAtHost( layer, shared.evicted[ thread ] );

            pointAtSlot( layer, chosen[ thread ], list.slot[ thread ] );
        }
    }

    __device__ __forceinline__ void copyShare( const LayerCopies& layer, int64_t host_row, int64_t slot, int block )
    {
        for ( int region = 0; region < kRegions; ++region )
        {
            const int64_t bytes = region == 0 ? 1 << 20 : region == 1 ? 128 << 10 : region == 2 ? 512 << 10 : 64 << 10;
            const int64_t offset = region == 0 ? 0 : region == 1 ? 1 << 20 : region == 2 ? 1152 << 10 : 1664 << 10;
            const uint4* source = reinterpret_cast<const uint4*>( layer.host[ region ] + host_row * bytes );
            uint4* destination = reinterpret_cast<uint4*>( layer.slots + slot * int64_t( kExpertBytes ) + offset );

            for ( int64_t unit = int64_t( block ) * kCopyThreads + threadIdx.x; unit < bytes / 16;
                unit += int64_t( kBlocksPerExpert ) * kCopyThreads )
            {
                destination[ unit ] = source[ unit ];
            }
        }
    }

    __global__ void __launch_bounds__( kChooserThreads ) choose_kernel( LayerCopies layer )
    {
        __shared__ ChoiceShared shared;
        __shared__ CopyList list;

        choose( layer, layer.state, layer.state, *layer.step, true, shared, list );

        __syncthreads();

        if ( threadIdx.x < kTopK )
        {
            layer.list->host_row[ threadIdx.x ] = list.host_row[ threadIdx.x ];
            layer.list->slot[ threadIdx.x ] = list.slot[ threadIdx.x ];
        }
    }

    __global__ void __launch_bounds__( kCopyThreads ) copy_kernel( LayerCopies layer )
    {
        const int host_row = layer.list->host_row[ blockIdx.x ];

        if ( host_row >= 0 )
            copyShare( layer, host_row, layer.list->slot[ blockIdx.x ], blockIdx.y );
    }

    // The state alternates between two copies by the step's parity, so no block reads what the writing block changes.
    __global__ void __launch_bounds__( kCopyThreads ) choose_and_copy_kernel( LayerCopies layer )
    {
        __shared__ ChoiceShared shared;
        __shared__ CopyList list;

        const int now = *layer.step;

        choose( layer, layer.state + ( now & 1 ), layer.state + ( 1 - ( now & 1 ) ), now,
            blockIdx.x == 0 && blockIdx.y == 0, shared, list );

        __syncthreads();

        const int host_row = list.host_row[ blockIdx.x ];

        if ( host_row >= 0 )
            copyShare( layer, host_row, list.slot[ blockIdx.x ], blockIdx.y );
    }

    __global__ void ballast_kernel( const uint4* data, int64_t count, unsigned* sink )
    {
        unsigned accumulator = 0;

        for ( int64_t i = int64_t( blockIdx.x ) * blockDim.x + threadIdx.x; i < count; i += int64_t( gridDim.x ) * blockDim.x )
        {
            const uint4 value = data[ i ];
            accumulator ^= value.x ^ value.y ^ value.z ^ value.w;
        }

        if ( accumulator == 0x9e3779b9u )
            *sink = accumulator;
    }

    struct TableEdit
    {
        Int4ExpertRows* entry;
        Int4ExpertRows rows;
    };

    __global__ void edit_table_kernel( const TableEdit* edits, int count )
    {
        for ( int i = threadIdx.x; i < count; i += blockDim.x )
            *edits[ i ].entry = edits[ i ].rows;
    }

    // ---- The banks --------------------------------------------------------------------------------------------------

    struct Trade
    {
        int layer;
        int promoted;
        int demoted;
    };

    struct Machine
    {
        cudaStream_t stream;
        cudaStream_t out_stream;
        cudaStream_t in_stream;

        uint8_t* device_stacks;
        uint8_t* host_stacks;
        uint8_t* slots;
        uint8_t* exchange;
        uint4* ballast;
        std::size_t ballast_bytes;
        std::size_t ballast_a_layer;

        Int4ExpertRows* table;       // [layer][gate_up experts, down experts]
        int32_t* host_rows;          // [layer][expert]
        int32_t* counts;             // [layer][256]
        SlotState* state;            // [layer][2]
        CopyList* lists;
        int32_t* indices;
        int32_t* routes;
        int32_t* step;
        unsigned* sink;
        float* gated;
        __nv_bfloat16* input;
        __nv_bfloat16* weights;
        __nv_bfloat16* outputs;

        // Host bookkeeping: an expert's device row, or kDeviceExperts plus its host row.
        std::vector<int> place = std::vector<int>( kLayers * kExperts );
        std::vector<int> spare = std::vector<int>( kLayers, kHostExperts );

        std::vector<uint8_t> code_pool;
        std::vector<__half> scale_pool;
    };

    std::size_t stackOffset( int region, int rows )
    {
        std::size_t offset = 0;

        for ( int r = 0; r < region; ++r )
            offset += kRegionBytes[ r ] * rows;

        return offset;
    }

    uint8_t* deviceRow( const Machine& m, int layer, int region, int row )
    {
        return m.device_stacks + layer * kExpertBytes * kDeviceExperts + stackOffset( region, kDeviceExperts ) + row * kRegionBytes[ region ];
    }

    uint8_t* hostRow( const Machine& m, int layer, int region, int row )
    {
        return m.host_stacks + layer * kExpertBytes * kHostRows + stackOffset( region, kHostRows ) + row * kRegionBytes[ region ];
    }

    uint8_t* placeOf( const Machine& m, int layer, int region, int place )
    {
        return place < kDeviceExperts ? deviceRow( m, layer, region, place ) : hostRow( m, layer, region, place - kDeviceExperts );
    }

    // An expert's bytes: a window of a random pool, at an offset no other expert has.
    const uint8_t* expertSource( const Machine& m, int layer, int expert, int region )
    {
        const std::size_t offset = std::size_t( layer * kExperts + expert ) * 4096;

        return region % 2 == 0 ? m.code_pool.data() + offset : reinterpret_cast<const uint8_t*>( m.scale_pool.data() ) + offset;
    }

    Int4ExpertRows rowsOf( const Machine& m, int layer, int projection, int place )
    {
        return { placeOf( m, layer, 2 * projection, place ), reinterpret_cast<const __half*>( placeOf( m, layer, 2 * projection + 1, place ) ) };
    }

    Int4ExpertRows* tableOf( const Machine& m, int layer, int projection )
    {
        return m.table + ( layer * 2 + projection ) * kExperts;
    }

    void writeTables( const Machine& m )
    {
        std::vector<Int4ExpertRows> rows( kLayers * 2 * kExperts );
        std::vector<int32_t> host_rows( kLayers * kExperts );
        std::vector<SlotState> state( kLayers * 2 );

        for ( SlotState& s : state )
        {
            std::fill( std::begin( s.expert ), std::end( s.expert ), -1 );
            std::fill( std::begin( s.used ), std::end( s.used ), -1 );
        }

        for ( int layer = 0; layer < kLayers; ++layer )
        {
            for ( int expert = 0; expert < kExperts; ++expert )
            {
                const int place = m.place[ layer * kExperts + expert ];

                rows[ ( layer * 2 ) * kExperts + expert ] = rowsOf( m, layer, 0, place );
                rows[ ( layer * 2 + 1 ) * kExperts + expert ] = rowsOf( m, layer, 1, place );
                host_rows[ layer * kExperts + expert ] = place < kDeviceExperts ? -1 : place - kDeviceExperts;
            }
        }

        CHECK( cudaMemcpy( m.table, rows.data(), rows.size() * sizeof( Int4ExpertRows ), cudaMemcpyHostToDevice ) );
        CHECK( cudaMemcpy( m.host_rows, host_rows.data(), host_rows.size() * sizeof( int32_t ), cudaMemcpyHostToDevice ) );
        CHECK( cudaMemcpy( m.state, state.data(), state.size() * sizeof( SlotState ), cudaMemcpyHostToDevice ) );
    }

    template<typename T>
    T* deviceAllocation( std::size_t count )
    {
        void* memory = nullptr;
        CHECK( cudaMalloc( &memory, count * sizeof( T ) ) );
        CHECK( cudaMemset( memory, 0, count * sizeof( T ) ) );

        return static_cast<T*>( memory );
    }

    void build( Machine& m, std::size_t ballast_a_layer )
    {
        CHECK( cudaStreamCreateWithFlags( &m.stream, cudaStreamNonBlocking ) );
        CHECK( cudaStreamCreateWithFlags( &m.out_stream, cudaStreamNonBlocking ) );
        CHECK( cudaStreamCreateWithFlags( &m.in_stream, cudaStreamNonBlocking ) );

        std::mt19937_64 random( 7 );
        const std::size_t pool_bytes = std::size_t( kLayers * kExperts ) * 4096 + ( 1u << 20 );
        m.code_pool.resize( pool_bytes );
        m.scale_pool.resize( pool_bytes / 2 );

        for ( std::size_t i = 0; i + 8 <= pool_bytes; i += 8 )
        {
            const uint64_t value = random();
            std::memcpy( m.code_pool.data() + i, &value, 8 );
        }

        for ( __half& scale : m.scale_pool )
            scale = __float2half( 0.0005f + 0.00001f * float( random() % 512 ) );

        m.device_stacks = deviceAllocation<uint8_t>( kLayers * kExpertBytes * kDeviceExperts );
        m.slots = deviceAllocation<uint8_t>( kLayers * kExpertBytes * kSlots );
        m.exchange = deviceAllocation<uint8_t>( kExpertBytes * 8 );
        CHECK( cudaHostAlloc( reinterpret_cast<void**>( &m.host_stacks ), kLayers * kExpertBytes * kHostRows, cudaHostAllocMapped ) );

        for ( int layer = 0; layer < kLayers; ++layer )
        {
            for ( int expert = 0; expert < kExperts; ++expert )
            {
                m.place[ layer * kExperts + expert ] = expert;

                for ( int region = 0; region < kRegions; ++region )
                {
                    uint8_t* target = placeOf( m, layer, region, expert );
                    const uint8_t* source = expertSource( m, layer, expert, region );

                    if ( expert < kDeviceExperts )
                        CHECK( cudaMemcpy( target, source, kRegionBytes[ region ], cudaMemcpyHostToDevice ) );
                    else
                        std::memcpy( target, source, kRegionBytes[ region ] );
                }
            }
        }

        m.ballast_a_layer = ballast_a_layer;
        m.ballast_bytes = std::max( std::size_t{ 512u << 20 }, ballast_a_layer * 2 );
        m.ballast = deviceAllocation<uint4>( m.ballast_bytes / 16 );
        m.table = deviceAllocation<Int4ExpertRows>( kLayers * 2 * kExperts );
        m.host_rows = deviceAllocation<int32_t>( kLayers * kExperts );
        m.counts = deviceAllocation<int32_t>( kLayers * 256 );
        m.state = deviceAllocation<SlotState>( kLayers * 2 );
        m.lists = deviceAllocation<CopyList>( kLayers );
        m.indices = deviceAllocation<int32_t>( kLayers * kTopK );
        m.routes = deviceAllocation<int32_t>( kRoutes * kLayers * kTopK );
        m.step = deviceAllocation<int32_t>( 1 );
        m.sink = deviceAllocation<unsigned>( 1 );
        m.gated = deviceAllocation<float>( kTopK * kIntermediate );
        m.input = deviceAllocation<__nv_bfloat16>( kHidden );
        m.weights = deviceAllocation<__nv_bfloat16>( kTopK );
        m.outputs = deviceAllocation<__nv_bfloat16>( kLayers * kHidden );

        std::normal_distribution<float> normal;
        std::vector<__nv_bfloat16> values( kHidden );

        for ( __nv_bfloat16& value : values )
            value = __float2bfloat16( normal( random ) );

        CHECK( cudaMemcpy( m.input, values.data(), kHidden * 2, cudaMemcpyHostToDevice ) );

        for ( int i = 0; i < kTopK; ++i )
            values[ i ] = __float2bfloat16( 0.05f + 0.02f * float( i ) );

        CHECK( cudaMemcpy( m.weights, values.data(), kTopK * 2, cudaMemcpyHostToDevice ) );
    }

    // ---- Routing ----------------------------------------------------------------------------------------------------

    // Each token reads @p missing host experts, spread over its layers at random; a layer's turn through the host
    // experts [ first_host, kExperts ) is longer than its slots, so the least recently used rule always misses.
    void routeWithMisses( const Machine& m, int missing, int device_experts, int host_first, int host_count )
    {
        std::mt19937 random( 11 );
        std::vector<int32_t> routes( kRoutes * kLayers * kTopK );
        std::vector<int> cursor( kLayers, 0 );
        std::vector<int> cells( kLayers * kTopK );
        std::vector<int> pool( device_experts );
        std::iota( cells.begin(), cells.end(), 0 );
        std::iota( pool.begin(), pool.end(), 0 );

        for ( int token = 0; token < kRoutes; ++token )
        {
            std::vector<int> misses( kLayers, 0 );
            std::shuffle( cells.begin(), cells.end(), random );

            for ( int i = 0; i < missing; ++i )
                ++misses[ cells[ i ] / kTopK ];

            for ( int layer = 0; layer < kLayers; ++layer )
            {
                std::shuffle( pool.begin(), pool.end(), random );

                for ( int i = 0; i < kTopK; ++i )
                {
                    const bool miss = i < misses[ layer ];
                    routes[ ( token * kLayers + layer ) * kTopK + i ] = miss ? host_first + cursor[ layer ]++ % host_count : pool[ i ];
                }
            }
        }

        CHECK( cudaMemcpy( m.routes, routes.data(), routes.size() * sizeof( int32_t ), cudaMemcpyHostToDevice ) );
    }

    // Any eight of a layer's experts, so a check reaches traded experts and slots are hit as well as missed.
    void routeAnywhere( const Machine& m )
    {
        std::mt19937 random( 13 );
        std::vector<int32_t> routes( kRoutes * kLayers * kTopK );
        std::vector<int> pool( kExperts );
        std::iota( pool.begin(), pool.end(), 0 );

        for ( int cell = 0; cell < kRoutes * kLayers; ++cell )
        {
            std::shuffle( pool.begin(), pool.end(), random );
            std::copy_n( pool.begin(), kTopK, routes.begin() + cell * kTopK );
        }

        CHECK( cudaMemcpy( m.routes, routes.data(), routes.size() * sizeof( int32_t ), cudaMemcpyHostToDevice ) );
    }

    // ---- A token ----------------------------------------------------------------------------------------------------

    enum class Read { InPlace, TwoKernels, OneKernel };

    cudaGraphExec_t recordToken( const Machine& m, Read read, bool ballast )
    {
        cudaGraph_t graph;
        cudaGraphExec_t replay;

        CHECK( cudaStreamBeginCapture( m.stream, cudaStreamCaptureModeThreadLocal ) );
        route_kernel<<<1, 64, 0, m.stream>>>( m.routes, m.indices, m.step );

        for ( int layer = 0; layer < kLayers; ++layer )
        {
            if ( ballast && m.ballast_a_layer > 0 )
            {
                const std::size_t windows = m.ballast_bytes / m.ballast_a_layer;
                ballast_kernel<<<1024, 256, 0, m.stream>>>( m.ballast + ( layer % windows ) * ( m.ballast_a_layer / 16 ),
                    int64_t( m.ballast_a_layer / 16 ), m.sink );
            }

            const int32_t* indices = m.indices + layer * kTopK;

            if ( read != Read::InPlace )
            {
                LayerCopies copies{ indices, m.host_rows + layer * kExperts, tableOf( m, layer, 0 ), tableOf( m, layer, 1 ),
                    { hostRow( m, layer, 0, 0 ), hostRow( m, layer, 1, 0 ), hostRow( m, layer, 2, 0 ), hostRow( m, layer, 3, 0 ) },
                    m.slots + layer * kExpertBytes * kSlots, m.state + layer * 2, m.lists + layer, m.step };

                if ( read == Read::TwoKernels )
                {
                    choose_kernel<<<1, kChooserThreads, 0, m.stream>>>( copies );
                    copy_kernel<<<dim3( kTopK, kBlocksPerExpert ), kCopyThreads, 0, m.stream>>>( copies );
                }
                else
                {
                    choose_and_copy_kernel<<<dim3( kTopK, kBlocksPerExpert ), kCopyThreads, 0, m.stream>>>( copies );
                }
            }

            using namespace Mila::Dnn::Compute::Cuda::Moe;

            launch_moe_gated_gather_int4( m.input, tableOf( m, layer, 0 ), indices, m.gated, 1, kHidden, kIntermediate,
                kExperts, kTopK, Mila::Dnn::Activations::Silu{}, m.stream, m.counts + layer * 256 );
            launch_moe_combine_gather_int4( m.gated, tableOf( m, layer, 1 ), m.weights, indices, m.outputs + layer * kHidden,
                1, kHidden, kIntermediate, kExperts, kTopK, m.stream );
        }

        CHECK( cudaGetLastError() );
        CHECK( cudaStreamEndCapture( m.stream, &graph ) );
        CHECK( cudaGraphInstantiate( &replay, graph, 0 ) );
        CHECK( cudaGraphDestroy( graph ) );

        return replay;
    }

    void restart( const Machine& m )
    {
        const int32_t zero = 0;
        CHECK( cudaStreamSynchronize( m.stream ) );
        CHECK( cudaMemcpy( m.step, &zero, sizeof( zero ), cudaMemcpyHostToDevice ) );
        writeTables( m );
    }

    // ---- Trades -----------------------------------------------------------------------------------------------------

    // What CudaMoeOp did up to 0.21.0-dev+219, for every layer in turn, with the pairs given.
    void tradeWithPause( Machine& m, const std::vector<Trade>& trades )
    {
        std::vector<int32_t> counted( 256 );
        std::vector<uint8_t> table( 256 * 4 * sizeof( Int4ExpertRows ) );

        for ( int layer = 0; layer < kLayers; ++layer )
        {
            CHECK( cudaMemcpyAsync( counted.data(), m.counts + layer * 256, 1024, cudaMemcpyDeviceToHost, m.stream ) );
            CHECK( cudaMemsetAsync( m.counts + layer * 256, 0, 1024, m.stream ) );
            CHECK( cudaStreamSynchronize( m.stream ) );

            std::vector<Trade> pairs;
            std::copy_if( trades.begin(), trades.end(), std::back_inserter( pairs ), [ & ]( const Trade& t ) { return t.layer == layer; } );

            if ( pairs.empty() )
                continue;

            for ( int pass = 0; pass < 3; ++pass )
            {
                std::size_t offset = 0;

                for ( const Trade& t : pairs )
                {
                    const int device_row = m.place[ layer * kExperts + t.demoted ];
                    const int host_row = m.place[ layer * kExperts + t.promoted ] - kDeviceExperts;

                    for ( int region = 0; region < kRegions; ++region )
                    {
                        uint8_t* on_device = deviceRow( m, layer, region, device_row );
                        uint8_t* in_host = hostRow( m, layer, region, host_row );
                        uint8_t* held = m.exchange + offset;
                        const std::size_t bytes = kRegionBytes[ region ];

                        if ( pass == 0 )
                            CHECK( cudaMemcpyAsync( held, on_device, bytes, cudaMemcpyDeviceToDevice, m.stream ) );
                        else if ( pass == 1 )
                            CHECK( cudaMemcpyAsync( on_device, in_host, bytes, cudaMemcpyHostToDevice, m.stream ) );
                        else
                            CHECK( cudaMemcpyAsync( in_host, held, bytes, cudaMemcpyDeviceToHost, m.stream ) );

                        offset += bytes;
                    }
                }
            }

            CHECK( cudaStreamSynchronize( m.stream ) );

            for ( const Trade& t : pairs )
                std::swap( m.place[ layer * kExperts + t.demoted ], m.place[ layer * kExperts + t.promoted ] );

            for ( int projection = 0; projection < 2; ++projection )
            {
                Int4ExpertRows* rows = reinterpret_cast<Int4ExpertRows*>( table.data() );

                for ( int expert = 0; expert < kExperts; ++expert )
                    rows[ expert ] = rowsOf( m, layer, projection, m.place[ layer * kExperts + expert ] );

                CHECK( cudaMemcpy( tableOf( m, layer, projection ), rows, kExperts * sizeof( Int4ExpertRows ), cudaMemcpyHostToDevice ) );
            }
        }
    }

    // Decision D: the host starts copies and edits the table between tokens, and never waits.
    class BackgroundTrades
    {
    public:
        BackgroundTrades( Machine& m, bool wrong_on_purpose ) : m_( m ), wrong_( wrong_on_purpose ), busy_( kLayers, false )
        {
            CHECK( cudaHostAlloc( reinterpret_cast<void**>( &edits_ ), kRing * kMaximumEdits * sizeof( TableEdit ), cudaHostAllocMapped ) );

            for ( cudaEvent_t& event : edited_ )
                CHECK( cudaEventCreateWithFlags( &event, cudaEventDisableTiming ) );

            for ( Batch& batch : ring_ )
            {
                CHECK( cudaEventCreateWithFlags( &batch.out_done, cudaEventDisableTiming ) );
                CHECK( cudaEventCreateWithFlags( &batch.in_done, cudaEventDisableTiming ) );
            }
        }

        void add( const std::vector<Trade>& trades )
        {
            waiting_.insert( waiting_.end(), trades.begin(), trades.end() );
        }

        bool idle() const { return waiting_.empty() && ready_in_.empty() && in_flight_.empty(); }

        // Between two tokens. At most @p budget experts' copies are started.
        void advance( int budget )
        {
            int edits = 0;
            TableEdit* list = edits_ + ( turn_ % kRing ) * kMaximumEdits;

            const auto point = [ & ]( int layer, int expert, int place )
            {
                m_.place[ layer * kExperts + expert ] = place;

                for ( int projection = 0; projection < 2; ++projection )
                    list[ edits++ ] = { tableOf( m_, layer, projection ) + expert, rowsOf( m_, layer, projection, place ) };
            };

            // The oldest batch first; a batch is finished when both its directions are.
            while ( !in_flight_.empty() )
            {
                Batch& batch = ring_[ in_flight_.front() ];

                if ( cudaEventQuery( batch.out_done ) != cudaSuccess || cudaEventQuery( batch.in_done ) != cudaSuccess )
                    break;

                for ( const Moving& move : batch.out )
                {
                    point( move.trade.layer, move.trade.demoted, kDeviceExperts + m_.spare[ move.trade.layer ] );
                    ready_in_.push_back( move );
                }

                for ( const Moving& move : batch.in )
                {
                    const int layer = move.trade.layer;

                    m_.spare[ layer ] = m_.place[ layer * kExperts + move.trade.promoted ] - kDeviceExperts;
                    point( layer, move.trade.promoted, move.device_row );
                    busy_[ layer ] = false;
                }

                in_flight_.pop_front();
            }

            if ( edits > 0 )
            {
                edit_table_kernel<<<1, 256, 0, m_.stream>>>( list, edits );
                last_edited_ = edited_[ turn_ % kRing ];
                CHECK( cudaEventRecord( last_edited_, m_.stream ) );
            }

            const int index = turn_++ % kRing;
            Batch& batch = ring_[ index ];

            if ( std::find( in_flight_.begin(), in_flight_.end(), index ) != in_flight_.end() )
                return;

            batch.out.clear();
            batch.in.clear();

            // Nothing that could still read a place about to be overwritten was queued after the table's last edit.
            if ( last_edited_ )
            {
                CHECK( cudaStreamWaitEvent( m_.out_stream, last_edited_, 0 ) );
                CHECK( cudaStreamWaitEvent( m_.in_stream, last_edited_, 0 ) );
            }

            while ( budget > 0 && !ready_in_.empty() )
            {
                const Moving move = ready_in_.front();
                const int layer = move.trade.layer;
                const int host_row = m_.place[ layer * kExperts + move.trade.promoted ] - kDeviceExperts;

                for ( int region = 0; region < kRegions; ++region )
                {
                    CHECK( cudaMemcpyAsync( deviceRow( m_, layer, region, move.device_row ), hostRow( m_, layer, region, host_row ),
                        kRegionBytes[ region ], cudaMemcpyHostToDevice, m_.in_stream ) );
                }

                batch.in.push_back( move );
                ready_in_.pop_front();
                --budget;
            }

            for ( auto next = waiting_.begin(); budget > 0 && next != waiting_.end(); )
            {
                const int layer = next->layer;

                if ( busy_[ layer ] )
                {
                    ++next;
                    continue;
                }

                const Moving move{ *next, m_.place[ layer * kExperts + next->demoted ] };

                // Wrong on purpose: the promoted expert's host row is overwritten while the table still points at it.
                const int target = wrong_ ? m_.place[ layer * kExperts + next->promoted ] - kDeviceExperts : m_.spare[ layer ];

                for ( int region = 0; region < kRegions; ++region )
                {
                    CHECK( cudaMemcpyAsync( hostRow( m_, layer, region, target ), deviceRow( m_, layer, region, move.device_row ),
                        kRegionBytes[ region ], cudaMemcpyDeviceToHost, m_.out_stream ) );
                }

                batch.out.push_back( move );
                busy_[ layer ] = true;
                next = waiting_.erase( next );
                --budget;
            }

            if ( !batch.out.empty() || !batch.in.empty() )
            {
                CHECK( cudaEventRecord( batch.out_done, m_.out_stream ) );
                CHECK( cudaEventRecord( batch.in_done, m_.in_stream ) );
                in_flight_.push_back( index );

                // Windows holds queued work back until something asks after it.
                cudaStreamQuery( m_.out_stream );
                cudaStreamQuery( m_.in_stream );
            }
        }

    private:
        static constexpr int kRing = 64;
        static constexpr int kMaximumEdits = kLayers * 4;

        struct Moving
        {
            Trade trade;
            int device_row;
        };

        struct Batch
        {
            std::vector<Moving> out;
            std::vector<Moving> in;
            cudaEvent_t out_done;
            cudaEvent_t in_done;
        };

        Machine& m_;
        bool wrong_;
        std::vector<bool> busy_;
        TableEdit* edits_ = nullptr;
        cudaEvent_t edited_[ kRing ];
        cudaEvent_t last_edited_ = nullptr;
        Batch ring_[ kRing ];
        std::deque<int> in_flight_;
        std::deque<Moving> ready_in_;
        std::deque<Trade> waiting_;
        int turn_ = 0;
    };

    // Only between rounds: a trade still waiting could name an expert this one names too. @p count trades over the layers in turn, between experts of [ device_first, kDeviceExperts ) and of
    // [ host_first, kExperts ) as those sets stand now. @p round moves the choice on.
    std::vector<Trade> pickTrades( const Machine& m, int count, int round, int device_first, int host_first )
    {
        std::vector<std::vector<Trade>> turns( count / kLayers + 1 );

        for ( int layer = 0; layer < kLayers; ++layer )
        {
            std::vector<int> on_device;
            std::vector<int> in_host;

            for ( int expert = device_first; expert < kExperts; ++expert )
            {
                if ( expert >= kDeviceExperts && expert < host_first )
                    continue;

                ( m.place[ layer * kExperts + expert ] < kDeviceExperts ? on_device : in_host ).push_back( expert );
            }

            const int here = count / kLayers + ( layer < count % kLayers ? 1 : 0 );

            for ( int i = 0; i < here; ++i )
                turns[ i ].push_back( { layer, in_host[ ( round * 5 + i ) % in_host.size() ], on_device[ ( round * 3 + i ) % on_device.size() ] } );
        }

        // Every layer's first trade before any layer's second: a layer makes one at a time.
        std::vector<Trade> trades;

        for ( const std::vector<Trade>& turn : turns )
            trades.insert( trades.end(), turn.begin(), turn.end() );

        return trades;
    }

    // ---- Measuring --------------------------------------------------------------------------------------------------

    void runToken( const Machine& m, cudaGraphExec_t token )
    {
        CHECK( cudaGraphLaunch( token, m.stream ) );
        CHECK( cudaStreamSynchronize( m.stream ) );
    }

    double percentile( std::vector<double> values, double part )
    {
        std::sort( values.begin(), values.end() );

        return values[ std::min( values.size() - 1, std::size_t( part * double( values.size() ) ) ) ];
    }

    double medianToken( const Machine& m, cudaGraphExec_t token )
    {
        std::vector<double> times;

        for ( int i = 0; i < 140; ++i )
        {
            const auto start = Clock::now();
            runToken( m, token );

            if ( i >= 40 )
                times.push_back( millisecondsSince( start ) );
        }

        return percentile( times, 0.5 );
    }

    void measureChoice( Machine& m )
    {
        const Read reads[] = { Read::InPlace, Read::TwoKernels, Read::OneKernel };
        cudaGraphExec_t tokens[ 3 ];

        for ( int arm = 0; arm < 3; ++arm )
            tokens[ arm ] = recordToken( m, reads[ arm ], false );

        std::printf( "\nchoose: ms a token, 40 layers of expert reads alone, the median of 100; two passes\n" );
        std::printf( "missing of 320   in-place          two kernels       one kernel\n" );

        for ( const int missing : { 0, 5, 10, 13, 20, 30, 40, 80, 160, 320 } )
        {
            routeWithMisses( m, missing, kDeviceExperts, kDeviceExperts, kHostExperts );
            double times[ 2 ][ 3 ];

            for ( int pass = 0; pass < 2; ++pass )
            {
                for ( int i = 0; i < 3; ++i )
                {
                    const int arm = pass == 0 ? i : 2 - i;
                    restart( m );
                    times[ pass ][ arm ] = medianToken( m, tokens[ arm ] );
                }
            }

            std::printf( "%14d", missing );

            for ( int arm = 0; arm < 3; ++arm )
                std::printf( "   %6.3f %6.3f  ", times[ 0 ][ arm ], times[ 1 ][ arm ] );

            std::printf( "\n" );
        }

        for ( cudaGraphExec_t token : tokens )
            CHECK( cudaGraphExecDestroy( token ) );
    }

    // A copy into an empty slot or over another copy, chosen by the host: one way, nothing written back.
    void copyIntoSlots( const Machine& m, std::vector<Trade>& copies, int budget, int turn )
    {
        static TableEdit* edits = nullptr;

        if ( !edits )
            CHECK( cudaHostAlloc( reinterpret_cast<void**>( &edits ), 64 * sizeof( TableEdit ), cudaHostAllocMapped ) );

        // Entries no routing here names, so the arm reads what the others read.
        for ( int i = 0; i < 2; ++i )
            edits[ i ] = { tableOf( m, 0, i ) + kExperts - 1, rowsOf( m, 0, i, m.place[ kExperts - 1 ] ) };

        edit_table_kernel<<<1, 256, 0, m.stream>>>( edits, 2 );

        for ( ; budget > 0 && !copies.empty(); --budget )
        {
            const Trade copy = copies.back();
            const int row = m.place[ copy.layer * kExperts + copy.promoted ] - kDeviceExperts;
            uint8_t* slot = m.slots + ( copy.layer * kSlots + ( turn + budget ) % kSlots ) * kExpertBytes;

            for ( int region = 0; region < kRegions; ++region )
            {
                CHECK( cudaMemcpyAsync( slot, hostRow( m, copy.layer, region, row ), kRegionBytes[ region ], cudaMemcpyHostToDevice, m.in_stream ) );
                slot += kRegionBytes[ region ];
            }

            copies.pop_back();
        }

        cudaStreamQuery( m.in_stream );
    }

    enum class Trading { None, Today, AtOnce, Spread, OneWay };

    void measureTrades( Machine& m )
    {
        // Routing and trading use different experts, so every arm reads 30 experts a token across the link.
        routeWithMisses( m, 30, 48, kDeviceExperts, 32 );
        restart( m );

        const cudaGraphExec_t token = recordToken( m, Read::InPlace, true );
        const char* names[] = { "none", "today", "at once", "spread", "one way" };

        std::printf( "\ntrade: ms between tokens, 320 tokens, trades every 32; 30 experts a token read across the link\n" );
        std::printf( "trades  arm         mean  median     p99     max   trade token   host ms a token   tokens to finish\n" );

        for ( const int count : { 0, 100, 200, 320 } )
        {
            for ( const Trading arm : { Trading::None, Trading::Today, Trading::AtOnce, Trading::Spread, Trading::OneWay } )
            {
                if ( count == 0 && arm != Trading::None && arm != Trading::Today )
                    continue;

                BackgroundTrades background( m, false );
                std::vector<Trade> one_way;
                const int budget = arm == Trading::AtOnce ? INT_MAX : ( 2 * count + 23 ) / 24;
                std::vector<double> times;
                std::vector<double> trade_tokens;
                double host = 0.0;
                int finished = 0;
                int last_start = 0;
                int late = 0;
                bool was_idle = true;

                for ( int i = 0; i < 32; ++i )
                    runToken( m, token );

                for ( int i = 0; i < 320; ++i )
                {
                    const auto start = Clock::now();
                    const bool trades_now = i % kInterval == 0;

                    if ( arm != Trading::None && trades_now && !background.idle() )
                        ++late;

                    if ( arm != Trading::None && trades_now && background.idle() )
                    {
                        const std::vector<Trade> trades = pickTrades( m, count, i / kInterval, 48, 96 );

                        if ( arm == Trading::Today )
                        {
                            tradeWithPause( m, trades );
                        }
                        else if ( arm == Trading::OneWay )
                        {
                            one_way = trades;
                        }
                        else
                        {
                            background.add( trades );
                            last_start = i;
                            was_idle = false;
                        }
                    }

                    if ( arm == Trading::AtOnce || arm == Trading::Spread )
                    {
                        background.advance( budget );

                        if ( !was_idle && background.idle() )
                        {
                            finished = std::max( finished, i - last_start );
                            was_idle = true;
                        }
                    }

                    if ( arm == Trading::OneWay && !one_way.empty() )
                    {
                        copyIntoSlots( m, one_way, ( count + 23 ) / 24, i );
                    }

                    host += millisecondsSince( start );
                    runToken( m, token );
                    times.push_back( millisecondsSince( start ) );

                    if ( trades_now )
                        trade_tokens.push_back( times.back() );
                }

                while ( !background.idle() )
                {
                    background.advance( INT_MAX );
                    runToken( m, token );
                }

                CHECK( cudaStreamSynchronize( m.stream ) );

                const double mean = std::accumulate( times.begin(), times.end(), 0.0 ) / double( times.size() );
                std::printf( "%6d  %-8s %7.2f %7.2f %7.2f %7.2f %13.2f %17.3f %18s\n", count, names[ int( arm ) ], mean,
                    percentile( times, 0.5 ), percentile( times, 0.99 ), percentile( times, 1.0 ), percentile( trade_tokens, 0.5 ),
                    host / double( times.size() ),
                    late > 0 ? "not in 32" : arm == Trading::AtOnce || arm == Trading::Spread ? std::to_string( finished ).c_str() : "" );
            }
        }

        CHECK( cudaGraphExecDestroy( token ) );
    }

    using Outputs = std::vector<uint16_t>;

    Outputs collect( Machine& m, cudaGraphExec_t token, int tokens, Trading arm, bool wrong_on_purpose )
    {
        Outputs outputs( std::size_t( tokens ) * kLayers * kHidden );
        BackgroundTrades background( m, wrong_on_purpose );

        restart( m );

        for ( int i = 0; i < tokens; ++i )
        {
            if ( arm != Trading::None && i % kInterval == 0 && background.idle() )
            {
                const std::vector<Trade> trades = pickTrades( m, 160, i / kInterval, 0, kDeviceExperts );

                if ( arm == Trading::Today )
                    tradeWithPause( m, trades );
                else
                    background.add( trades );
            }

            if ( arm == Trading::AtOnce || arm == Trading::Spread )
                background.advance( arm == Trading::AtOnce ? INT_MAX : 14 );

            runToken( m, token );
            CHECK( cudaMemcpy( outputs.data() + std::size_t( i ) * kLayers * kHidden, m.outputs, kLayers * kHidden * 2, cudaMemcpyDeviceToHost ) );
        }

        while ( !background.idle() )
        {
            background.advance( INT_MAX );
            runToken( m, token );
        }

        return outputs;
    }

    int expertsWrong( const Machine& m )
    {
        std::vector<uint8_t> held( 1u << 20 );
        int wrong = 0;

        for ( int layer = 0; layer < kLayers; ++layer )
        {
            for ( int expert = 0; expert < kExperts; ++expert )
            {
                bool same = true;

                for ( int region = 0; region < kRegions; ++region )
                {
                    const uint8_t* bytes = placeOf( m, layer, region, m.place[ layer * kExperts + expert ] );
                    CHECK( cudaMemcpy( held.data(), bytes, kRegionBytes[ region ], cudaMemcpyDefault ) );
                    same = same && std::memcmp( held.data(), expertSource( m, layer, expert, region ), kRegionBytes[ region ] ) == 0;
                }

                wrong += same ? 0 : 1;
            }
        }

        return wrong;
    }

    int differing( const Outputs& a, const Outputs& b )
    {
        int layers = 0;

        for ( std::size_t i = 0; i < a.size(); i += kHidden )
            layers += std::memcmp( a.data() + i, b.data() + i, kHidden * 2 ) == 0 ? 0 : 1;

        return layers;
    }

    void check( Machine& m )
    {
        constexpr int kTokens = 160;
        routeAnywhere( m );

        const cudaGraphExec_t in_place = recordToken( m, Read::InPlace, false );
        const cudaGraphExec_t two = recordToken( m, Read::TwoKernels, false );
        const cudaGraphExec_t one = recordToken( m, Read::OneKernel, false );
        const Outputs reference = collect( m, in_place, kTokens, Trading::None, false );
        const bool finite = std::none_of( reference.begin(), reference.end(), []( uint16_t v ) { return ( v & 0x7F80 ) == 0x7F80; } );
        const std::size_t zeros = std::count( reference.begin(), reference.end(), uint16_t{ 0 } );

        std::printf( "\ncheck: layer outputs that differ from in-place, of %d (reference %s, %zu zero of %zu); experts whose bytes changed, of %d\n",
            kTokens * kLayers, finite ? "finite" : "NOT FINITE", zeros, reference.size(), kLayers * kExperts );

        const auto report = [ & ]( const char* name, const Outputs& outputs )
        {
            std::printf( "  %-22s %6d %6d\n", name, differing( reference, outputs ), expertsWrong( m ) );
        };

        report( "two kernels", collect( m, two, kTokens, Trading::None, false ) );
        report( "one kernel", collect( m, one, kTokens, Trading::None, false ) );
        report( "today", collect( m, in_place, kTokens, Trading::Today, false ) );
        report( "background, at once", collect( m, in_place, kTokens, Trading::AtOnce, false ) );
        report( "background, spread", collect( m, in_place, kTokens, Trading::Spread, false ) );
        report( "wrong on purpose", collect( m, in_place, kTokens, Trading::Spread, true ) );
    }
}

int main( int argc, char** argv )
{
    const std::size_t ballast_mib = argc > 1 ? std::strtoull( argv[ 1 ], nullptr, 10 ) : 96;

    cudaDeviceProp properties;
    CHECK( cudaGetDeviceProperties( &properties, 0 ) );
    const char* part = argc > 2 ? argv[ 2 ] : "all";
    const auto runs = [ part ]( const char* name ) { return std::strcmp( part, "all" ) == 0 || std::strcmp( part, name ) == 0; };
    std::printf( "%s, ballast %zu MiB a layer\n", properties.name, ballast_mib );
    std::fflush( stdout );

    static Machine machine;
    build( machine, ballast_mib << 20 );
    writeTables( machine );

    if ( runs( "choose" ) )
        measureChoice( machine );

    std::fflush( stdout );

    if ( runs( "trade" ) )
    {
        measureTrades( machine );
        std::printf( "experts whose bytes changed: %d\n", expertsWrong( machine ) );
    }

    std::fflush( stdout );

    if ( runs( "check" ) )
        check( machine );

    return 0;
}
