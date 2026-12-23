/**
 * @file CudaExpertStaging.ixx
 * @brief Two device slots a prefill copies split expert banks into: a long one by the copy engine, the next bank but
 *        one copying while the next computes; a short one, or a multi-token decode, by its own kernel, only the experts
 *        it is routed to.
 */

module;
#include <cuda_runtime_api.h>

export module Compute.CudaExpertStaging;

import std;
import Compute.DeviceId;
import Dnn.TensorTypes;

namespace Mila::Dnn::Compute::Cuda::Moe
{
    /**
     * @brief The copy stream and two device slots through which a prefill reads the experts a split bank holds in pinned
     *        host memory (Models/Qwen4-MoE.md 6, *Prefill streams*).
     *
     * Banks are numbered in the order a prefill runs them, and bank b copies into slot b % 2. release( b ) lets the copy
     * of bank b + 2 start in the slot b read, so that copy runs while bank b + 1 computes. The weights never change, so
     * a slot that already holds a bank is not copied again, a decode between two prefills included.
     *
     * Every call is made from the thread that drives the compute stream, and none during a decode recording.
     */
    export class CudaExpertStaging
    {
    public:
        /// One contiguous range of pinned host memory a bank copies into its slot.
        struct Region
        {
            const void* source{ nullptr };
            std::size_t bytes{ 0 };
        };

        /// Each region's offset in a slot is a multiple of this.
        static constexpr std::size_t kRegionAlignment = 256;

        /// The slot bytes regions of these sizes take, each from an aligned offset, rounded up to the alignment.
        static std::size_t requiredSlotBytes( std::span<const std::size_t> region_bytes ) noexcept;

        /**
         * @param slot_bytes     Each of the two slots, at least the largest bank's requiredSlotBytes().
         * @param minimum_tokens The fewest tokens a prefill streams; a shorter one copies only its routed experts.
         *
         * @throws std::runtime_error when the device memory, the stream or the events cannot be created.
         */
        CudaExpertStaging( DeviceId device, std::size_t slot_bytes, dim_t minimum_tokens );

        ~CudaExpertStaging();

        CudaExpertStaging( const CudaExpertStaging& ) = delete;
        CudaExpertStaging& operator=( const CudaExpertStaging& ) = delete;
        CudaExpertStaging( CudaExpertStaging&& ) = delete;
        CudaExpertStaging& operator=( CudaExpertStaging&& ) = delete;

        /// Device bytes the two slots hold.
        std::size_t deviceBytes() const noexcept
        {
            return 2 * slot_bytes_;
        }

        /// Whether a prefill of @p tokens tokens copies every host expert through the slots by the copy engine.
        bool streams( dim_t tokens ) const noexcept
        {
            return tokens >= minimum_tokens_;
        }

        /**
         * @brief Register bank @p bank's regions, replacing an earlier registration of it.
         *
         * @return Where each region lands in the bank's slot, in the order given.
         * @throws std::invalid_argument when the regions do not fit a slot.
         */
        std::vector<const void*> addBank( std::size_t bank, std::span<const Region> regions );

        /// Start the copies of the first two banks, before a streamed prefill chunk's first layer.
        void begin();

        /// Make @p compute wait until bank @p bank is in its slot, starting its copy if none was started.
        void acquire( std::size_t bank, cudaStream_t compute );

        /// Free bank @p bank's slot once @p compute has read it, and start the copy of bank + 2 into it.
        void release( std::size_t bank, cudaStream_t compute );

        /**
         * @brief Lend both slots' memory between prefills: wait for the copies into them, and forget the banks they
         *        held, so the next prefill copies its banks again. Work on the memory is complete before that prefill.
         */
        std::span<std::byte> reclaim();

        /**
         * @brief Give bank @p bank's slot to @p compute for a copy it makes itself: after any copy into the slot, and
         *        forgetting the bank it held. returnSlot() follows the compute stream's last use of it.
         */
        void lendSlot( std::size_t bank, cudaStream_t compute );

        /// Mark the end of @p compute's use of bank @p bank's slot, so a later copy into it waits for that.
        void returnSlot( std::size_t bank, cudaStream_t compute );

        /**
         * @brief Give both slots to the decode passes of @p compute, for the copies their own kernels make: after any
         *        copy into a slot, and forgetting the banks they held.
         *
         * Nothing hands them back: the next copy the prefill starts waits for the work @p compute has by then. A call
         * while they are lent does nothing, so a pass that calls it can be recorded once it was called before the
         * recording (DecodeGraph.md).
         */
        void lendSlots( cudaStream_t compute );

    private:
        static constexpr std::size_t kSlots = 2;
        static constexpr std::size_t kNoBank = std::numeric_limits<std::size_t>::max();

        DeviceId device_;
        std::size_t slot_bytes_{ 0 };
        dim_t minimum_tokens_{ 0 };

        void* memory_{ nullptr };
        cudaStream_t copy_stream_{ nullptr };

        // Recorded on the copy stream after a slot's copy, and on the compute stream after its last read.
        std::array<cudaEvent_t, kSlots> copied_{};
        std::array<cudaEvent_t, kSlots> consumed_{};

        // The bank each slot holds or is receiving.
        std::array<std::size_t, kSlots> held_{ kNoBank, kNoBank };

        // The compute stream whose decode passes have both slots (lendSlots), until the next copy.
        std::optional<cudaStream_t> lent_to_;

        std::vector<std::vector<Region>> banks_;

        void prefetch( std::size_t bank );
        void selectDevice() const;
        void releaseResources() noexcept;

        std::byte* slot( std::size_t index ) const noexcept
        {
            return static_cast<std::byte*>( memory_ ) + index * slot_bytes_;
        }
    };
}
