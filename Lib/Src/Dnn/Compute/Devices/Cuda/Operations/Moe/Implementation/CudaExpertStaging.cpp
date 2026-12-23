/**
 * @file CudaExpertStaging.cpp
 * @brief CudaExpertStaging's bodies.
 */

module;
#include <cuda_runtime_api.h>

module Compute.CudaExpertStaging;

import std;
import Compute.DeviceId;
import Cuda.Error;
import Dnn.TensorTypes;

namespace Mila::Dnn::Compute::Cuda::Moe
{
    namespace
    {
        std::size_t alignedOffset( std::size_t offset ) noexcept
        {
            return ( offset + CudaExpertStaging::kRegionAlignment - 1 ) / CudaExpertStaging::kRegionAlignment
                * CudaExpertStaging::kRegionAlignment;
        }
    }

    std::size_t CudaExpertStaging::requiredSlotBytes( std::span<const std::size_t> region_bytes ) noexcept
    {
        std::size_t offset = 0;

        for ( const std::size_t bytes : region_bytes )
            offset = alignedOffset( offset ) + bytes;

        return alignedOffset( offset );
    }

    CudaExpertStaging::CudaExpertStaging( DeviceId device, std::size_t slot_bytes, dim_t minimum_tokens )
        : device_( device ), slot_bytes_( alignedOffset( slot_bytes ) ), minimum_tokens_( minimum_tokens )
    {
        selectDevice();

        try
        {
            cudaCheckStatus( cudaMalloc( &memory_, deviceBytes() ) );

            // Non-blocking: the copies must not wait on work another library puts on the legacy stream.
            cudaCheckStatus( cudaStreamCreateWithFlags( &copy_stream_, cudaStreamNonBlocking ) );

            for ( std::size_t index = 0; index < kSlots; ++index )
            {
                cudaCheckStatus( cudaEventCreateWithFlags( &copied_[ index ], cudaEventDisableTiming ) );
                cudaCheckStatus( cudaEventCreateWithFlags( &consumed_[ index ], cudaEventDisableTiming ) );
            }
        }
        catch ( ... )
        {
            cudaDiscardLastError();
            releaseResources();

            throw;
        }
    }

    CudaExpertStaging::~CudaExpertStaging()
    {
        releaseResources();
    }

    std::vector<const void*> CudaExpertStaging::addBank( std::size_t bank, std::span<const Region> regions )
    {
        std::vector<std::size_t> sizes;

        for ( const Region& region : regions )
            sizes.push_back( region.bytes );

        if ( requiredSlotBytes( sizes ) > slot_bytes_ )
        {
            throw std::invalid_argument( std::format(
                "CudaExpertStaging: bank {} needs {} bytes; a slot holds {}", bank, requiredSlotBytes( sizes ), slot_bytes_ ) );
        }

        if ( banks_.size() <= bank )
            banks_.resize( bank + 1 );

        banks_[ bank ].assign( regions.begin(), regions.end() );

        // A slot holding this bank's earlier registration no longer holds it.
        for ( std::size_t& held : held_ )
        {
            if ( held == bank )
                held = kNoBank;
        }

        std::vector<const void*> destinations;
        std::size_t offset = 0;

        for ( const Region& region : regions )
        {
            offset = alignedOffset( offset );
            destinations.push_back( slot( bank % kSlots ) + offset );
            offset += region.bytes;
        }

        return destinations;
    }

    void CudaExpertStaging::begin()
    {
        prefetch( 0 );
        prefetch( 1 );
    }

    void CudaExpertStaging::acquire( std::size_t bank, cudaStream_t compute )
    {
        prefetch( bank );

        cudaCheckStatus( cudaStreamWaitEvent( compute, copied_[ bank % kSlots ], 0 ) );
    }

    void CudaExpertStaging::release( std::size_t bank, cudaStream_t compute )
    {
        cudaCheckStatus( cudaEventRecord( consumed_[ bank % kSlots ], compute ) );

        prefetch( bank + kSlots );
    }

    std::span<std::byte> CudaExpertStaging::reclaim()
    {
        cudaCheckStatus( cudaStreamSynchronize( copy_stream_ ) );
        held_.fill( kNoBank );

        return { static_cast<std::byte*>( memory_ ), deviceBytes() };
    }

    void CudaExpertStaging::lendSlot( std::size_t bank, cudaStream_t compute )
    {
        const std::size_t index = bank % kSlots;

        cudaCheckStatus( cudaStreamWaitEvent( compute, copied_[ index ], 0 ) );
        held_[ index ] = kNoBank;
    }

    void CudaExpertStaging::returnSlot( std::size_t bank, cudaStream_t compute )
    {
        cudaCheckStatus( cudaEventRecord( consumed_[ bank % kSlots ], compute ) );
    }

    void CudaExpertStaging::lendSlots( cudaStream_t compute )
    {
        if ( lent_to_ == compute )
            return;

        for ( const cudaEvent_t copied : copied_ )
            cudaCheckStatus( cudaStreamWaitEvent( compute, copied, 0 ) );

        held_.fill( kNoBank );
        lent_to_ = compute;
    }

    void CudaExpertStaging::prefetch( std::size_t bank )
    {
        if ( bank >= banks_.size() || banks_[ bank ].empty() )
            return;

        const std::size_t index = bank % kSlots;

        if ( held_[ index ] == bank )
            return;

        // The decode passes that had the slots end here: replayed ones make no call to say so.
        if ( lent_to_ )
        {
            for ( const cudaEvent_t consumed : consumed_ )
                cudaCheckStatus( cudaEventRecord( consumed, *lent_to_ ) );

            lent_to_.reset();
        }

        // The slot's last reader finishes before it is overwritten; an event never recorded is already complete.
        cudaCheckStatus( cudaStreamWaitEvent( copy_stream_, consumed_[ index ], 0 ) );

        std::size_t offset = 0;

        for ( const Region& region : banks_[ bank ] )
        {
            offset = alignedOffset( offset );
            cudaCheckStatus( cudaMemcpyAsync( slot( index ) + offset, region.source, region.bytes,
                cudaMemcpyHostToDevice, copy_stream_ ) );
            offset += region.bytes;
        }

        cudaCheckStatus( cudaEventRecord( copied_[ index ], copy_stream_ ) );
        held_[ index ] = bank;
    }

    void CudaExpertStaging::selectDevice() const
    {
        // The stream belongs to whichever device is current when it is created (CudaExecutionContext).
        cudaCheckStatus( cudaSetDevice( device_.index ) );
    }

    void CudaExpertStaging::releaseResources() noexcept
    {
        if ( copy_stream_ )
            cudaStreamSynchronize( copy_stream_ );

        for ( std::size_t index = 0; index < kSlots; ++index )
        {
            if ( copied_[ index ] )
                cudaEventDestroy( copied_[ index ] );

            if ( consumed_[ index ] )
                cudaEventDestroy( consumed_[ index ] );

            copied_[ index ] = nullptr;
            consumed_[ index ] = nullptr;
        }

        if ( copy_stream_ )
            cudaStreamDestroy( copy_stream_ );

        if ( memory_ )
            cudaFree( memory_ );

        copy_stream_ = nullptr;
        memory_ = nullptr;
    }
}
