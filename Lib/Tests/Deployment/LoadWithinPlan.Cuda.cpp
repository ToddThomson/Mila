/**
 * @file LoadWithinPlan.Cuda.cpp
 * @brief A load and the replies after it take no more of the card than the plan priced (Deployment.md G1, the driver's reading).
 *
 * PlanEqualsBuild.Cuda.cpp compares the plan with what the build reports, which cannot see an allocation nobody reports.
 * This compares it with what the system says this program holds, or, where it does not say, with the memory that is gone.
 * Reads installed models from the model store, read only, and skips a model that is not installed or does not fit.
 */

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <dxgi1_4.h>
#include <wrl/client.h>
#pragma comment( lib, "dxgi.lib" )
#endif

#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <vector>

import Mila;

namespace Mila::Tests::Deployment
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Deployment;

    namespace
    {
        // Free memory reads zero once a card is full, so the plan leaves room for what it did not price to show.
        constexpr std::size_t kHeadroom = std::size_t{ 1 } << 30;

        double toMiB( std::ptrdiff_t bytes )
        {
            return static_cast<double>( bytes ) / 1048576.0;
        }

        /// What Windows lets this program hold of the device's memory, and what it holds, in bytes.
        struct WindowsBudget
        {
            std::ptrdiff_t budget{ 0 };
            std::ptrdiff_t used{ 0 };
        };

        /// Nothing where the system has no such budget (Linux) or does not say it.
        std::optional<WindowsBudget> readWindowsBudget()
        {
#ifdef _WIN32
            using Microsoft::WRL::ComPtr;

            cudaDeviceProp properties{};
            ComPtr<IDXGIFactory4> factory;
            ComPtr<IDXGIAdapter1> adapter;

            if ( cudaGetDeviceProperties( &properties, 0 ) != cudaSuccess || FAILED( CreateDXGIFactory1( IID_PPV_ARGS( &factory ) ) ) )
                return std::nullopt;

            for ( UINT index = 0; factory->EnumAdapters1( index, adapter.ReleaseAndGetAddressOf() ) == S_OK; ++index )
            {
                DXGI_ADAPTER_DESC1 description{};
                ComPtr<IDXGIAdapter3> device;
                DXGI_QUERY_VIDEO_MEMORY_INFO memory{};

                if ( FAILED( adapter->GetDesc1( &description ) )
                    || std::memcmp( &description.AdapterLuid, properties.luid, sizeof( properties.luid ) ) != 0 )
                    continue;

                if ( FAILED( adapter.As( &device ) )
                    || FAILED( device->QueryVideoMemoryInfo( 0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &memory ) ) )
                    return std::nullopt;

                return WindowsBudget{ static_cast<std::ptrdiff_t>( memory.Budget ), static_cast<std::ptrdiff_t>( memory.CurrentUsage ) };
            }
#endif
            return std::nullopt;
        }

        std::vector<std::int32_t> promptOf( int tokens )
        {
            std::vector<std::int32_t> prompt;

            for ( int i = 0; i < tokens; ++i )
                prompt.push_back( 1000 + ( i * 7 ) % 5000 );

            return prompt;
        }

        /// Loads the model by a plan made now and runs it; the most memory taken beyond the plan's price at any stage, or
        /// nothing when the card has no room for the model, which is the one refusal expected here.
        std::optional<std::ptrdiff_t> mostBeyondThePlan( const std::string& name, const Request& request, const DeviceId& device )
        {
            const auto planned = ModelHandle::planFor( name, request );

            if ( !planned )
            {
                std::cout << planned.error().toString() << '\n';
                EXPECT_EQ( planned.error().reason(), Refusal::Reason::NoAllowedDeviceFits );

                return std::nullopt;
            }

            const Plan& plan = planned->best();
            const std::ptrdiff_t priced = static_cast<std::ptrdiff_t>( plan.footprint().totalDeviceBytes() );
            const std::ptrdiff_t before = static_cast<std::ptrdiff_t>( readFreeDeviceBytes( device ) );
            std::ptrdiff_t most = std::numeric_limits<std::ptrdiff_t>::min();
            const std::optional<WindowsBudget> budget_before = readWindowsBudget();

            std::cout << std::format( "[plan] {}: context {}, chunk {}, priced {:.1f} MiB, free as planned {:.1f}, before the load {:.1f}\n",
                name, plan.contextLength(), plan.prefillChunkRows(), toMiB( priced ),
                toMiB( static_cast<std::ptrdiff_t>( plan.reading().free_bytes ) ), toMiB( before ) );

            const auto readAfter = [&]( const char* stage )
            {
                const std::ptrdiff_t gone = before - static_cast<std::ptrdiff_t>( readFreeDeviceBytes( device ) ) - priced;
                std::ptrdiff_t beyond = gone;

                std::cout << std::format( "[beyond the plan] {:<28} free memory fell {:.1f} MiB", stage, toMiB( gone ) );

                // Free memory falls by what the program takes and by what Windows takes off its budget, and tells neither apart.
                if ( const std::optional<WindowsBudget> now = readWindowsBudget(); now && budget_before )
                {
                    beyond = now->used - budget_before->used - priced;

                    std::cout << std::format( ", this program holds {:.1f}, and Windows' budget fell {:.1f} to {:.1f}",
                        toMiB( beyond ), toMiB( budget_before->budget - now->budget ), toMiB( now->budget ) );
                }

                most = std::max( most, beyond );
                std::cout << std::endl;
            };

            ModelHandle handle = ModelHandle::open( name, plan );
            readAfter( "after the load" );

            const auto reply = [&]( const std::vector<std::int32_t>& prompt, int tokens, float temperature )
            {
                GenerateParams params;
                params.max_new_tokens = tokens;
                params.sampling.temperature = temperature;
                ( void )handle.model().generate( prompt, []( std::int32_t ) {}, params );
            };

            reply( promptOf( 40 ), 1, 0.0f );
            readAfter( "after a first token" );
            reply( promptOf( 40 ), 24, 0.0f );
            readAfter( "after 24 tokens, greedy" );
            reply( promptOf( 40 ), 48, 1.0f );
            readAfter( "after 48 tokens, sampled" );
            reply( promptOf( 9000 ), 48, 1.0f );
            readAfter( "after a 9,000-token prompt" );

            return most;
        }

        /**
         * Loads and runs the model twice. The driver takes memory of its own the first time in a process, the code of each
         * kernel at its first launch and what a replay recording needs, and keeps it for the process (MemoryFootprint.md
         * 11.5): the first load shows it, and the second, which meets it already taken, shows what Mila itself takes.
         */
        void expectLoadWithinPlan( const std::string& name, KvCacheCompression kv_cache, bool drafted )
        {
            const DeviceId device = Device::Cuda( 0 );
            const std::optional<InstalledModel> installed = InstalledModel::find( name );

            if ( !installed || !installed->isComplete() )
                GTEST_SKIP() << name << " is not installed in the model store";

            // CUDA's own context is made before the plan reads the card, as any program's is.
            ASSERT_EQ( cudaSetDevice( 0 ), cudaSuccess );
            cudaFree( nullptr );

            Request request;
            request.withAllowedDevices( device );
            request.withAutomaticContextLength();
            request.withHeadroom( kHeadroom );
            request.withKvCacheCompression( kv_cache );

            if ( drafted )
            {
                const std::optional<SpeculativeDecode> draft = installed->speculativeDecode();

                if ( !draft )
                    GTEST_SKIP() << name << " carries no draft model";

                request.withSpeculativeDecode( draft->draft_model, draft->draft_tokens );
            }

            const std::optional<std::ptrdiff_t> first = mostBeyondThePlan( name, request, device );

            if ( !first )
                GTEST_SKIP() << name << " does not fit this card";

            const std::optional<std::ptrdiff_t> second = mostBeyondThePlan( name, request, device );
            ASSERT_TRUE( second );

            std::cout << std::format( "[driver, once a process] {:.1f} MiB\n", toMiB( *first - *second ) );

            // Allocations of 1 MiB or less are priced at their size and packed by the driver into blocks, so the last block's
            // unfilled part is never priced (MemoryFootprint.md 11.8).
            EXPECT_LT( *second, static_cast<std::ptrdiff_t>( kCudaAllocationGranularityBytes ) )
                << name << " takes memory its plan did not price";

            // The driver's default pool keeps at least 32 MiB for the smallest request, so a load asks it for nothing.
            cudaMemPool_t pool = nullptr;
            unsigned long long pooled = 0;
            ASSERT_EQ( cudaDeviceGetDefaultMemPool( &pool, 0 ), cudaSuccess );
            ASSERT_EQ( cudaMemPoolGetAttribute( pool, cudaMemPoolAttrReservedMemHigh, &pooled ), cudaSuccess );
            EXPECT_EQ( pooled, 0ull ) << "a load or a decode step allocated from the driver's pool";
        }
    }

    TEST( LoadWithinPlanCudaTests, Gemma4_12B_Q4_0 )
    {
        expectLoadWithinPlan( "gemma-4-12b-it-q4_0", KvCacheCompression::None, false );
    }

    TEST( LoadWithinPlanCudaTests, Gemma4_12B_Q4_0_Drafted )
    {
        expectLoadWithinPlan( "gemma-4-12b-it-q4_0", KvCacheCompression::None, true );
    }

    TEST( LoadWithinPlanCudaTests, Qwen4_35B_A3B_Q8_0_Drafted )
    {
        expectLoadWithinPlan( "qwen4-35b-a3b-q4_0-q8_0", KvCacheCompression::FP8, true );
    }

    TEST( LoadWithinPlanCudaTests, Qwen4_35B_A3B_Q8_0 )
    {
        expectLoadWithinPlan( "qwen4-35b-a3b-q4_0-q8_0", KvCacheCompression::FP8, false );
    }

    TEST( LoadWithinPlanCudaTests, Llama31_8B_Q4_0 )
    {
        expectLoadWithinPlan( "llama-3.1-8b-instruct-q4_0", KvCacheCompression::None, false );
    }

    TEST( LoadWithinPlanCudaTests, Llama32_3B_Fp8 )
    {
        expectLoadWithinPlan( "llama-3.2-3b-instruct-fp8", KvCacheCompression::FP8, false );
    }
}
