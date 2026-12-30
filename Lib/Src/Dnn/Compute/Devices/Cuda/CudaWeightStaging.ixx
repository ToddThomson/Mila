/**
 * @file CudaWeightStaging.ixx
 * @brief Weights that wait in ordinary host memory and reach the device a part at a time, through two pinned buffers.
 */

module;
#include <cuda_runtime_api.h>

export module Compute.CudaWeightStaging;

import std;
import Compute.DeviceId;
import Compute.IExecutionContext;

namespace Mila::Dnn::Compute::Cuda
{
    /**
     * @brief The weights of an encoder whose parts run one after another and take turns in the same device memory
     *        (Specifications/Deployment/Deployment.md 2.2).
     *
     * A part is one stretch of device memory, an encoder layer's weights or a projection's. The parts are numbered in the
     * order they run. A part's copy starts as soon as no part before it still needs the memory it goes to, and at the
     * latest one part ahead, so it arrives while the part before it computes:
     *
     *   begin(); for each part p: acquire( p ), compute with it, release( p )
     *
     * The device memory is the owner's, and may be used for anything else outside begin() and the last release().
     *
     * Every call is made from the thread that drives the compute stream, and none during a decode recording.
     */
    export class CudaWeightStaging
    {
    public:
        /**
         * @param compute      The CUDA context whose stream computes with the parts.
         * @param buffer_bytes Each of the two pinned buffers. A larger part is copied in pieces of this size.
         *
         * @throws std::runtime_error when the pinned memory, the stream or the events cannot be created.
         */
        CudaWeightStaging( IExecutionContext* compute, std::size_t buffer_bytes );

        ~CudaWeightStaging();

        CudaWeightStaging( const CudaWeightStaging& ) = delete;
        CudaWeightStaging& operator=( const CudaWeightStaging& ) = delete;
        CudaWeightStaging( CudaWeightStaging&& ) = delete;
        CudaWeightStaging& operator=( CudaWeightStaging&& ) = delete;

        /// Host bytes the two buffers of a staging pin.
        static constexpr std::size_t pinnedBytes( std::size_t buffer_bytes ) noexcept
        {
            return kBuffers * buffer_bytes;
        }

        /**
         * @brief The next part's place on the device.
         *
         * @return The part's number.
         */
        std::size_t addPart( void* place, std::size_t bytes );

        /// Keep what is at a part's place now as its weights, in host memory. Waits for the compute stream first.
        void keep( std::size_t part );

        /**
         * @brief Start the first parts' copies, after the work the compute stream has by now.
         *
         * @throws std::logic_error when a part's weights were never kept.
         */
        void begin();

        /// Make the compute stream wait until @p part is in its place.
        void acquire( std::size_t part );

        /// The compute stream is done with @p part by the work it has now: start the copies that waited for its memory.
        void release( std::size_t part );

        /// Wait for every copy started, so the device memory can be given to something else before the last release().
        void drain() noexcept;

    private:
        static constexpr std::size_t kBuffers = 2;

        struct Part
        {
            std::byte* place{ nullptr };
            std::size_t bytes{ 0 };
            std::unique_ptr<std::byte[]> kept;
        };

        DeviceId device_;
        cudaStream_t compute_{ nullptr };
        cudaStream_t copy_stream_{ nullptr };
        std::size_t buffer_bytes_{ 0 };

        std::array<std::byte*, kBuffers> buffers_{};

        // Recorded on the copy stream after the last copy out of each buffer.
        std::array<cudaEvent_t, kBuffers> sent_{};

        // Recorded on the copy stream once an even or an odd part is in its place: two parts are never further ahead.
        std::array<cudaEvent_t, 2> arrived_{};

        // Recorded on the compute stream at begin() and at each release().
        cudaEvent_t freed_{ nullptr };

        std::vector<Part> parts_;

        // Parts released and parts whose copies have started, since begin().
        std::size_t released_{ 0 };
        std::size_t started_{ 0 };
        std::size_t next_buffer_{ 0 };

        void startReadyParts();
        void start( std::size_t part );
        void releaseResources() noexcept;
    };
}
