/**
 * @file CudaWeightStaging.cpp
 * @brief CudaWeightStaging's bodies.
 */

module;
#include <cuda_runtime_api.h>

module Compute.CudaWeightStaging;

import std;
import Compute.CudaExecutionContext;
import Compute.DeviceId;
import Compute.DeviceType;
import Compute.IExecutionContext;
import Cuda.Error;

namespace Mila::Dnn::Compute::Cuda
{
    CudaWeightStaging::CudaWeightStaging( IExecutionContext* compute, std::size_t buffer_bytes )
        : device_( compute->getDeviceId() ), buffer_bytes_( buffer_bytes )
    {
        if ( device_.type != DeviceType::Cuda || buffer_bytes_ == 0 )
            throw std::invalid_argument( "CudaWeightStaging: needs a CUDA context and buffers that hold something" );

        compute_ = static_cast<CudaExecutionContext*>( compute )->getStream();

        // Streams and events belong to whichever device is current when they are created.
        cudaCheckStatus( cudaSetDevice( device_.index ) );

        try
        {
            for ( std::byte*& buffer : buffers_ )
            {
                void* memory = nullptr;
                cudaCheckStatus( cudaMallocHost( &memory, buffer_bytes_ ) );
                buffer = static_cast<std::byte*>( memory );
            }

            // Non-blocking: the copies must not wait on work another library puts on the legacy stream.
            cudaCheckStatus( cudaStreamCreateWithFlags( &copy_stream_, cudaStreamNonBlocking ) );

            for ( cudaEvent_t& event : sent_ )
                cudaCheckStatus( cudaEventCreateWithFlags( &event, cudaEventDisableTiming ) );

            for ( cudaEvent_t& event : arrived_ )
                cudaCheckStatus( cudaEventCreateWithFlags( &event, cudaEventDisableTiming ) );

            cudaCheckStatus( cudaEventCreateWithFlags( &freed_, cudaEventDisableTiming ) );
        }
        catch ( ... )
        {
            cudaDiscardLastError();
            releaseResources();

            throw;
        }
    }

    CudaWeightStaging::~CudaWeightStaging()
    {
        releaseResources();
    }

    std::size_t CudaWeightStaging::addPart( void* place, std::size_t bytes )
    {
        parts_.push_back( Part{ static_cast<std::byte*>( place ), bytes, nullptr } );

        return parts_.size() - 1;
    }

    void CudaWeightStaging::keep( std::size_t part )
    {
        Part& kept = parts_.at( part );

        if ( !kept.kept )
            kept.kept = std::make_unique_for_overwrite<std::byte[]>( kept.bytes );

        cudaCheckStatus( cudaMemcpyAsync( kept.kept.get(), kept.place, kept.bytes, cudaMemcpyDeviceToHost, compute_ ) );
        cudaCheckStatus( cudaStreamSynchronize( compute_ ) );
    }

    void CudaWeightStaging::begin()
    {
        if ( std::ranges::any_of( parts_, []( const Part& part ) { return !part.kept; } ) )
            throw std::logic_error( "CudaWeightStaging::begin: a part's weights were not loaded" );

        cudaCheckStatus( cudaEventRecord( freed_, compute_ ) );

        released_ = 0;
        started_ = 0;
        startReadyParts();
    }

    void CudaWeightStaging::acquire( std::size_t part )
    {
        if ( part != released_ || part >= started_ )
            throw std::logic_error( std::format( "CudaWeightStaging::acquire: part {} is not the next, {}", part, released_ ) );

        cudaCheckStatus( cudaStreamWaitEvent( compute_, arrived_[ part % 2 ], 0 ) );
    }

    void CudaWeightStaging::release( std::size_t part )
    {
        if ( part != released_ || part >= started_ )
            throw std::logic_error( std::format( "CudaWeightStaging::release: part {} is not the one acquired, {}", part, released_ ) );

        cudaCheckStatus( cudaEventRecord( freed_, compute_ ) );

        ++released_;
        startReadyParts();
    }

    void CudaWeightStaging::drain() noexcept
    {
        if ( copy_stream_ )
            cudaStreamSynchronize( copy_stream_ );
    }

    void CudaWeightStaging::startReadyParts()
    {
        const auto overlap = []( const Part& a, const Part& b )
        {
            return a.place < b.place + b.bytes && b.place < a.place + a.bytes;
        };

        while ( started_ < parts_.size() && started_ < released_ + 2 )
        {
            // The part still to compute, if this one is to arrive while it does.
            if ( started_ > released_ && overlap( parts_[ released_ ], parts_[ started_ ] ) )
                return;

            start( started_ );
            ++started_;
        }
    }

    void CudaWeightStaging::start( std::size_t part )
    {
        const Part& weights = parts_[ part ];

        // What was in this memory has been read: every part before this one that overlaps it is released.
        cudaCheckStatus( cudaStreamWaitEvent( copy_stream_, freed_, 0 ) );

        for ( std::size_t offset = 0; offset < weights.bytes; offset += buffer_bytes_ )
        {
            const std::size_t bytes = std::min( buffer_bytes_, weights.bytes - offset );
            const std::size_t buffer = std::exchange( next_buffer_, ( next_buffer_ + 1 ) % kBuffers );

            // An event never recorded is already complete.
            cudaCheckStatus( cudaEventSynchronize( sent_[ buffer ] ) );
            std::memcpy( buffers_[ buffer ], weights.kept.get() + offset, bytes );
            cudaCheckStatus( cudaMemcpyAsync( weights.place + offset, buffers_[ buffer ], bytes, cudaMemcpyHostToDevice, copy_stream_ ) );
            cudaCheckStatus( cudaEventRecord( sent_[ buffer ], copy_stream_ ) );
        }

        cudaCheckStatus( cudaEventRecord( arrived_[ part % 2 ], copy_stream_ ) );
    }

    void CudaWeightStaging::releaseResources() noexcept
    {
        drain();

        for ( cudaEvent_t event : { sent_[ 0 ], sent_[ 1 ], arrived_[ 0 ], arrived_[ 1 ], freed_ } )
        {
            if ( event )
                cudaEventDestroy( event );
        }

        if ( copy_stream_ )
            cudaStreamDestroy( copy_stream_ );

        for ( std::byte* buffer : buffers_ )
        {
            if ( buffer )
                cudaFreeHost( buffer );
        }
    }
}
