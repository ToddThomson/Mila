/**
 * @file CudaPinnableHostMemory.cpp
 * @brief The body of readPinnableHostMemory; the interface is CudaPinnableHostMemory.ixx.
 */

module;

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <Windows.h>
#include <initguid.h>
#include <dxcore.h>
#include <wrl/client.h>
#endif

module Compute.CudaPinnableHostMemory;

import std;

namespace Mila::Dnn::Compute
{
    namespace
    {
        constexpr std::uint64_t less( std::uint64_t amount, std::uint64_t taken )
        {
            return amount > taken ? amount - taken : 0;
        }
    }

#ifdef _WIN32
    namespace
    {
        using Microsoft::WRL::ComPtr;

        // What every program holds of an adapter's memory: DXCoreAdapterState::AdapterMemoryUsageBytes and its answer,
        // which Windows SDKs before 10.0.26100 do not declare.
        constexpr auto kUsageOfAllPrograms = static_cast<DXCoreAdapterState>( 2 );

        struct Usage
        {
            std::uint64_t committed{ 0 };
            std::uint64_t resident{ 0 };
        };

        std::vector<ComPtr<IDXCoreAdapter>> listAdapters()
        {
            using CreateFactoryFunction = HRESULT ( STDAPICALLTYPE* )( REFIID id, void** factory );

            // Loaded once and never unloaded. Windows before version 2004 has none.
            static const HMODULE library = LoadLibraryExW( L"dxcore.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32 );
            static const auto create_factory = library == nullptr ? nullptr
                : reinterpret_cast<CreateFactoryFunction>( GetProcAddress( library, "DXCoreCreateAdapterFactory" ) );

            std::vector<ComPtr<IDXCoreAdapter>> adapters;
            ComPtr<IDXCoreAdapterFactory> factory;
            ComPtr<IDXCoreAdapterList> list;

            if ( create_factory == nullptr || FAILED( create_factory( IID_PPV_ARGS( &factory ) ) )
                || FAILED( factory->CreateAdapterList( 1, &DXCORE_ADAPTER_ATTRIBUTE_D3D12_CORE_COMPUTE, IID_PPV_ARGS( &list ) ) ) )
            {
                return adapters;
            }

            for ( std::uint32_t index = 0; index < list->GetAdapterCount(); ++index )
            {
                ComPtr<IDXCoreAdapter> adapter;

                if ( SUCCEEDED( list->GetAdapter( index, IID_PPV_ARGS( &adapter ) ) ) )
                {
                    adapters.push_back( std::move( adapter ) );
                }
            }

            return adapters;
        }
    }

    PinnableHostMemoryInfo readPinnableHostMemory( std::uint64_t luid )
    {
        const std::vector<ComPtr<IDXCoreAdapter>> adapters = listAdapters();

        const auto card = std::ranges::find_if( adapters, [luid]( const ComPtr<IDXCoreAdapter>& adapter )
            {
                std::uint64_t adapter_luid = 0;

                return SUCCEEDED( adapter->GetProperty( DXCoreAdapterProperty::InstanceLuid, &adapter_luid ) )
                    && adapter_luid == luid;
            } );

        if ( card == adapters.end() )
        {
            return {};
        }

        const DXCoreAdapterMemoryBudgetNodeSegmentGroup host_memory{ .nodeIndex = 0, .segmentGroup = DXCoreSegmentGroup::NonLocal };
        DXCoreAdapterMemoryBudget own{};
        std::uint64_t shared = 0;

        if ( FAILED( ( *card )->QueryState( DXCoreAdapterState::AdapterMemoryBudget, &host_memory, &own ) )
            || FAILED( ( *card )->GetProperty( DXCoreAdapterProperty::SharedSystemMemory, &shared ) ) )
        {
            return {};
        }

        // Every program's, over all adapters, since they share one amount. A pinned block is reported on each adapter its
        // program uses, so this program's own is left out of each and counted once. Another program's cannot be told apart
        // and may count more than once, which plans less and never too much. Windows before 11 24H2 refuses the query, and
        // then only this program's own is counted.
        std::uint64_t used = own.currentUsage;

        for ( const ComPtr<IDXCoreAdapter>& adapter : adapters )
        {
            Usage usage;

            if ( FAILED( adapter->QueryState( kUsageOfAllPrograms, &host_memory, &usage ) ) )
            {
                continue;
            }

            DXCoreAdapterMemoryBudget own_there{};

            // Where this program's own is not said, all of the adapter's is counted.
            if ( FAILED( adapter->QueryState( DXCoreAdapterState::AdapterMemoryBudget, &host_memory, &own_there ) ) )
            {
                own_there = {};
            }

            used += less( usage.resident, own_there.currentUsage );
        }

        return { .available_bytes = static_cast<std::size_t>( std::min( less( own.budget, own.currentUsage ), less( shared, used ) ) ),
            .total_bytes = static_cast<std::size_t>( std::min( own.budget, shared ) ) };
    }
#else
    namespace
    {
        // Left to the system and to other programs. Linux has no limit of its own to pinned memory, and in WSL Windows
        // stops it below the memory free: 6 GiB was enough in all six cases measured there, 4 GiB was not
        // (Specifications/Deployment/Deployment.md 3.7).
        constexpr std::uint64_t kLeftToTheSystem = std::uint64_t{ 6 } << 30;
    }

    PinnableHostMemoryInfo readPinnableHostMemory( [[maybe_unused]] std::uint64_t luid )
    {
        std::ifstream file( "/proc/meminfo" );
        PinnableHostMemoryInfo memory;
        std::string label;
        std::uint64_t kibibytes = 0;
        std::string unit;

        while ( file >> label >> kibibytes && std::getline( file, unit ) )
        {
            const auto beyond_margin = static_cast<std::size_t>( less( kibibytes * 1024, kLeftToTheSystem ) );

            if ( label == "MemTotal:" )
            {
                memory.total_bytes = beyond_margin;
            } else if ( label == "MemAvailable:" )
            {
                memory.available_bytes = beyond_margin;

                return memory;
            }
        }

        return {};
    }
#endif
}
