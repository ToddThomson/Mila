/**
 * @file TensorBuffer.ixx
 * @brief Device-agnostic memory management layer for tensor data using abstract data types
 *
 * This module provides a sophisticated memory management system for tensor data that operates
 * across heterogeneous compute environments (CPU, CUDA, Metal, Rocm) using abstract
 * TensorDataType enumeration. The system handles device-specific alignment optimization and
 * automatic memory resource selection based on data type compatibility constraints.
 *
 * Key architectural features:
 * - Abstract data type system eliminates device-specific compilation dependencies
 * - Automatic memory alignment optimization for target hardware (SIMD, CUDA warps)
 * - Device-agnostic memory operations with compile-time dispatch
 * - Optional memory allocation tracking and profiling capabilities
 * - Exception-safe memory management with strong guarantees
 */

export module Dnn.TensorBuffer;

import std;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeMap;
import Dnn.TensorDataTypeTraits;
import Compute.MemoryResource;
import Compute.DeviceArena;
import Compute.MemoryResourceTracker;
import Compute.CpuMemoryResource;
#ifdef MILA_HAS_CUDA
import Compute.CudaDeviceMemoryResource;
#endif

namespace Mila::Dnn
{
	namespace Detail
	{
		/**
		 * @brief CUDA warp size alignment for optimal GPU memory access patterns
		 *
		 * Defines the alignment boundary required for optimal memory coalescing
		 * in CUDA warp-level operations, ensuring maximum memory throughput
		 * in GPU kernels and device functions.
		 */
		constexpr std::size_t CUDA_WARP_SIZE = 32;

		/**
		 * @brief AVX-512 alignment boundary for optimal CPU SIMD operations
		 *
		 * Defines the alignment requirement for maximum efficiency with
		 * AVX-512 vector instructions, enabling optimal vectorized operations
		 * on modern CPU architectures.
		 */
		constexpr std::size_t CPU_SIMD_ALIGN = 64;

		/**
		 * @brief Determines optimal memory alignment based on memory resource and data type
		 *
		 * Calculates the appropriate memory alignment boundary considering both the
		 * memory resource characteristics (CPU vs GPU) and data type requirements.
		 * This ensures optimal performance across different hardware architectures.
		 *
		 * @tparam TDataType Abstract tensor data type from TensorDataType enumeration
		 * @tparam MR Memory resource type determining allocation strategy
		 * @return Optimal alignment boundary in bytes for the given configuration
		 */
		template<TensorDataType TDataType, typename MR>
		constexpr std::size_t get_alignment() 
		{
			// REVIEW: Update for packed types. We now support FP4 packed types

#ifdef MILA_HAS_CUDA
			if constexpr (std::is_same_v<MR, Compute::CudaDeviceMemoryResource>) {
				return CUDA_WARP_SIZE * TensorDataTypeTraits<TDataType>::size_in_bytes;
			}
			else {
				return CPU_SIMD_ALIGN;
			}
#else
			return CPU_SIMD_ALIGN;
#endif
		}

		/**
		 * @brief Calculates storage size in bytes for given logical element count
		 *
		 * Computes the required storage bytes for a given number of logical elements
		 * of the specified tensor data type, handling potential overflow conditions.
		 *
		 * @tparam TDataType Abstract tensor data type from TensorDataType enumeration
		 * @param logical_size Number of logical elements
		 * @return Required storage size in bytes
		 * @throws std::overflow_error If calculation would overflow
		 */
		template<TensorDataType TDataType>
		constexpr std::size_t getStorageSize( std::size_t logical_size )
		{
			// For sub-byte packed types use bits_per_element; all other types use size_in_bytes * 8.
			constexpr std::size_t bits = []() constexpr {
				if constexpr ( requires { TensorDataTypeTraits<TDataType>::bits_per_element; } )
					return TensorDataTypeTraits<TDataType>::bits_per_element;
				else
					return TensorDataTypeTraits<TDataType>::size_in_bytes * std::size_t( 8 );
				}();

			if ( logical_size > (std::numeric_limits<std::size_t>::max() - 7) / bits )
			{
				throw std::overflow_error( "Storage size calculation would overflow." );
			}

			return (logical_size * bits + 7) / 8;
		}

		inline std::string formatBytes( std::size_t bytes )
		{
			if ( bytes < 1024 )
				return std::format( "{} B", bytes );
			if ( bytes < 1024 * 1024 )
				return std::format( "{:.2f} KB", bytes / 1024.0 );
			if ( bytes < 1024ull * 1024 * 1024 )
				return std::format( "{:.2f} MB", bytes / (1024.0 * 1024.0) );

			return std::format( "{:.2f} GB", bytes / (1024.0 * 1024.0 * 1024.0) );
		}
	}

	/**
	 * @brief Device-agnostic buffer for storing tensor data with abstract type system
	 *
	 * Advanced memory management container providing efficient storage for tensor data
	 * across heterogeneous compute environments using abstract TensorDataType enumeration.
	 * Supports device-specific alignment optimization and automatic compatibility validation.
	 *
	 * Core architectural principles:
	 * - Abstract data types prevent device-specific compilation issues
	 * - Automatic memory alignment optimization for target hardware
	 * - Support for precision formats including FP32, FP16, BF16, FP8, and integer types
	 * - Device-agnostic memory operations with compile-time dispatch optimization
	 * - Optional allocation tracking for memory profiling and debugging
	 * - Exception-safe design with strong safety guarantees
	 *
	 * The buffer supports both owned memory management and external memory wrapping,
	 * enabling integration with existing memory pools and external libraries while
	 * maintaining optimal performance characteristics.
	 *
	 * @tparam TDataType Abstract tensor data type from TensorDataType enumeration
	 * @tparam TMemoryResource Memory resource type determining allocation strategy and device targeting
	 * @tparam TrackMemory When true, enables detailed memory allocation tracking and profiling
	 *
	 * @note Thread Safety: Buffer operations are not thread-safe; external synchronization required
	 * @note Exception Safety: Strong guarantee for most operations; basic guarantee for constructors
	 * @note Memory Layout: Automatic optimization for device-specific alignment
	 * @note Memory Transfers: Transfer operations belong at the Tensor level where device contexts are meaningful
	 *
	 * @see TensorDataType for supported abstract data type enumeration
	 * @see TensorDataTypeTraits for compile-time data type characteristics
	 * @see MemoryResource for device memory abstraction layer
	 *
	 * Example usage:
	 * @code
	 * // CPU buffer with FP32 data type
	 * TensorBuffer<TensorDataType::FP32, Compute::CpuMemoryResource> cpuBuffer(device_context, 100);
	 *
	 * // GPU buffer with FP16 data type
	 * TensorBuffer<TensorDataType::FP16, Compute::CudaDeviceMemoryResource> gpuBuffer(device_context, 100);
	 *
	 * // Buffer with memory tracking enabled
	 * TensorBuffer<TensorDataType::BF16, Compute::CudaDeviceMemoryResource, true> trackedBuffer(device_context, 100);
	 * @endcode
	 */
	export template <TensorDataType TDataType, typename TMemoryResource, bool TrackMemory = false>
		requires isValidTensor<TDataType, TMemoryResource>
	class TensorBuffer {
	public:

		using DataType = TensorDataType;                                           ///< Abstract data type enumeration
		using DataTypeTraits = TensorDataTypeTraits<TDataType>;                   ///< Compile-time data type characteristics

		static constexpr TensorDataType data_type = TDataType;                     ///< Compile-time data type constant
		static constexpr std::size_t element_size = DataTypeTraits::size_in_bytes;      ///< Storage size per element
		static constexpr std::size_t alignment = Detail::get_alignment<TDataType, TMemoryResource>(); ///< Optimal memory alignment
		static constexpr bool is_float_type = DataTypeTraits::is_float_type;       ///< Floating-point type classification
		static constexpr bool is_integer_type = DataTypeTraits::is_integer_type;   ///< Integer type classification
		static constexpr bool is_device_only = DataTypeTraits::is_device_only;     ///< Device-only type restriction

		/**
		 * @brief Constructs buffer with owned memory
		 *
		 * Allocates optimally aligned memory using the specified memory resource.
		 * The contents are not initialized.
		 * Memory alignment is optimized based on data type and target hardware.
		 *
		 * @param device_id Device identifier for memory resource initialization
		 * @param logical_size Number of logical elements to store in the buffer
		 *
		 * @throws std::invalid_argument If device_id is invalid
		 * @throws std::overflow_error If size causes overflow in storage calculations
		 * @throws std::bad_alloc If memory allocation fails
		 * @throws std::runtime_error If memory resource operations fail
		 *
		 * @note Memory is aligned according to hardware optimization requirements
		 * @note Zero-sized buffers are handled efficiently without allocation
		 */
		explicit TensorBuffer( int device_id, std::size_t logical_size )
			: device_id_( device_id ), logical_size_( logical_size ), storage_bytes_( 0 ), mr_( createMemoryResource() ) {

			if (logical_size_ == 0) {
				data_ = nullptr;
				return;
			}

			// Calculate storage requirements
			storage_bytes_ = Detail::getStorageSize<TDataType>( logical_size_ );

			// DEBUG:
			if ( storage_bytes_ >= (4ULL << 30) )  // 4GB limit
			{
				throw std::length_error(
					"TensorBuffer storage size exceeds 4 GB limit: "
					+ std::to_string( storage_bytes_ ) + " bytes"
				);
			}
			// END DEBUG:

			// Check for overflow in alignment calculations
			if (storage_bytes_ > (std::numeric_limits<std::size_t>::max() - alignment + 1)) {
				throw std::overflow_error( "Storage size too large, causing overflow in alignment calculation." );
			}

			aligned_size_ = calculateAlignedSize( storage_bytes_ );

			data_ = static_cast<std::byte*>(mr_->allocate( aligned_size_, alignment ));

			if constexpr (TrackMemory) {
				logAllocation();
			}
		}

		/**
		 * @brief Constructs a buffer placed in `arena` rather than allocated alone.
		 *
		 * The buffer frees nothing: its bytes belong to the arena, which it holds alive. It cannot be resized.
		 * See Specifications/Dnn/Core/Components/MemoryFootprint.md 11.8.1.
		 *
		 * @param device_id    Device identifier; the arena must be on the same device.
		 * @param logical_size Number of logical elements to store in the buffer.
		 * @param arena        The arena to place it in. Must not be null.
		 * @param name         The tensor's name, for the error an overfull arena raises.
		 *
		 * @throws std::invalid_argument If arena is null.
		 * @throws std::logic_error      If the arena cannot hold the buffer.
		 */
		TensorBuffer( int device_id, std::size_t logical_size, std::shared_ptr<Compute::DeviceArena> arena,
			std::string_view name )
			: device_id_( device_id ), logical_size_( logical_size ), storage_bytes_( 0 ), arena_( std::move( arena ) ) {

			if ( !arena_ ) {
				throw std::invalid_argument( "TensorBuffer: a placed buffer needs an arena" );
			}

			static_assert( Compute::kArenaPlacementAlignmentBytes % alignment == 0,
				"an arena placement must satisfy the buffer's own alignment" );

			if ( logical_size_ == 0 ) {
				data_ = nullptr;
				return;
			}

			storage_bytes_ = Detail::getStorageSize<TDataType>( logical_size_ );
			aligned_size_ = calculateAlignedSize( storage_bytes_ );
			data_ = static_cast<std::byte*>( arena_->place( storage_bytes_, name ) );
		}

		/**
		 * @brief Destructor with automatic memory cleanup via RAII
		 *
		 * Automatically deallocates owned memory through the memory resource.
		 * External memory is not deallocated, maintaining safe resource management.
		 * Provides optional deallocation tracking for memory profiling.
		 */
		~TensorBuffer() {
			if (mr_ && data_) {
				if constexpr (TrackMemory) {
					logDeallocation();
				}
				mr_->deallocate( data_, aligned_size_, alignment );
			}
		}

		/**
		 * @brief Copy operations explicitly deleted for performance safety
		 *
		 * Prevents accidental expensive copy operations involving large memory
		 * transfers across different memory spaces and devices.
		 */
		TensorBuffer( const TensorBuffer& ) = delete;
		TensorBuffer& operator=( const TensorBuffer& ) = delete;

		/**
		 * @brief Move constructor for efficient ownership transfer
		 *
		 * Transfers all resources from source buffer without memory copying,
		 * leaving source in valid but empty state.
		 */
		TensorBuffer( TensorBuffer&& other ) noexcept
			: device_id_( other.device_id_ ),
			logical_size_( other.logical_size_ ),
			storage_bytes_( other.storage_bytes_ ),
			aligned_size_( other.aligned_size_ ),
			data_( other.data_ ),
			mr_( std::move( other.mr_ ) ),
			arena_( std::move( other.arena_ ) ) {

			other.device_id_ = 0;
			other.logical_size_ = 0;
			other.storage_bytes_ = 0;
			other.aligned_size_ = 0;
			other.data_ = nullptr;
		}

		/**
		 * @brief Move assignment operator for efficient ownership transfer
		 *
		 * Safely transfers ownership while properly cleaning up existing resources.
		 */
		TensorBuffer& operator=( TensorBuffer&& other ) noexcept {
			if (this != &other) {
				// Clean up existing resources
				if (mr_ && data_) {
					mr_->deallocate( data_, aligned_size_, alignment );
				}

				// Transfer resources
				device_id_ = other.device_id_;
				logical_size_ = other.logical_size_;
				storage_bytes_ = other.storage_bytes_;
				aligned_size_ = other.aligned_size_;
				data_ = other.data_;
				mr_ = std::move( other.mr_ );
				arena_ = std::move( other.arena_ );

				// Reset source
				other.device_id_ = -1;
				other.logical_size_ = 0;
				other.storage_bytes_ = 0;
				other.aligned_size_ = 0;
				other.data_ = nullptr;
			}
			return *this;
		}

		/**
		 * @brief Returns the number of logical elements in the buffer
		 *
		 * @return Number of logical elements stored in the buffer
		 */
		std::size_t size() const noexcept {
			return logical_size_;
		}

		/**
		 * @brief Returns the storage size in bytes
		 *
		 * Provides the actual memory storage used.
		 *
		 * @return Storage size in bytes
		 */
		std::size_t storageBytes() const noexcept {
			return storage_bytes_;
		}

		/**
		 * @brief Returns the aligned memory allocation size in bytes
		 *
		 * This represents the actual memory allocated, which includes
		 * alignment padding for optimal hardware performance.
		 *
		 * @return Total allocated memory size including alignment padding
		 */
		std::size_t alignedSize() const noexcept {
			return aligned_size_;
		}

		/**
		 * @brief Checks if buffer memory is properly aligned
		 *
		 * Verifies that the buffer's data pointer meets the alignment
		 * requirements for optimal performance on the target hardware.
		 *
		 * @return true if properly aligned, false otherwise
		 */
		bool isAligned() const noexcept {
			return reinterpret_cast<std::uintptr_t>(data_) % alignment == 0;
		}

		/**
		 * @brief Checks if the buffer is empty
		 *
		 * @return true if buffer contains no logical elements, false otherwise
		 */
		bool empty() const noexcept {
			return logical_size_ == 0;
		}

		/**
		 * @brief Returns raw pointer to buffer data
		 *
		 * Provides direct access to the underlying memory buffer for
		 * performance-critical operations and device kernel interfacing.
		 *
		 * @return Raw pointer to buffer memory
		 *
		 * @warning No type safety or bounds checking
		 * @note Use with appropriate casting based on data type requirements
		 */
		void* data() noexcept {
			return data_;
		}

		/**
		 * @brief Returns const raw pointer to buffer data
		 *
		 * Provides read-only access to the underlying memory buffer.
		 *
		 * @return Const raw pointer to buffer memory
		 *
		 * @warning No type safety or bounds checking
		 */
		const void* data() const noexcept {
			return data_;
		}

		/**
		 * @brief Resizes buffer WITHOUT preserving existing data
		 *
		 * Allocates new optimally aligned memory. Existing data is DISCARDED.
		 * Use for buffer reuse scenarios where data preservation is not required.
		 *
		 * @param new_logical_size New number of logical elements
		 *
		 * @throws std::runtime_error If buffer uses external memory
		 * @throws std::overflow_error If new size causes storage overflow
		 * @throws std::bad_alloc If memory allocation fails
		 *
		 * @note Does NOT preserve existing data (caller must reinitialize)
		 * @note New memory is uninitialized for performance
		 */
		void resize( std::size_t new_logical_size ) {
			if ( !mr_ ) {
				throw std::runtime_error(
					"Cannot resize buffer with external memory management."
				);
			}

			if ( logical_size_ == new_logical_size ) {
				return;
			}

			// Deallocate old memory
			if ( data_ ) {
				if constexpr ( TrackMemory ) {
					logDeallocation();
				}
				mr_->deallocate( data_, aligned_size_, alignment );
				data_ = nullptr;
			}

			// Handle resize to zero
			if ( new_logical_size == 0 ) {
				logical_size_ = 0;
				storage_bytes_ = 0;
				aligned_size_ = 0;
				return;
			}

			// Calculate new storage requirements
			storage_bytes_ = Detail::getStorageSize<TDataType>( new_logical_size );

			if ( storage_bytes_ > (std::numeric_limits<std::size_t>::max() - alignment + 1) ) {
				throw std::overflow_error(
					"New storage size too large for alignment calculation."
				);
			}

			aligned_size_ = calculateAlignedSize( storage_bytes_ );

			// Allocate new memory (uninitialized)
			data_ = static_cast<std::byte*>(mr_->allocate( aligned_size_, alignment ));

			if constexpr ( TrackMemory ) {
				logAllocation();
			}

			// Update state
			logical_size_ = new_logical_size;
		}

		/**
		 * @brief Returns pointer to the memory resource managing this buffer's storage
		 *
		 * Provides access to the memory resource for efficient dispatch optimization,
		 * zero-copy operations when memory resources are compatible, and type-safe
		 * downcasting to specific memory resource types.
		 *
		 * @return Pointer to memory resource (nullptr if using external memory)
		 *
		 * @note Returns nullptr for buffers constructed with external memory
		 * @note For owned memory, returns pointer to the underlying memory resource
		 * @note Can be safely cast to TMemoryResource* based on template parameter
		 * @note Enables efficient memory resource compatibility checks
		 *
		 * Example:
		 * @code
		 * TensorBuffer<TensorDataType::FP32, CudaMemoryResource> buffer(ctx, 100);
		 * auto* mr = buffer.getMemoryResource();
		 *
		 * // Type-safe downcast check
		 * if (auto* cuda_mr = dynamic_cast<CudaMemoryResource*>(mr)) {
		 *     // Use CUDA-specific operations
		 * }
		 * @endcode
		 */
		Compute::MemoryResource* getMemoryResource() const noexcept {
			return mr_.get();
		}

		/**
		 * @brief True if the buffer's bytes are placed in an arena rather than allocated alone.
		 */
		bool isPlacedInArena() const noexcept {
			return arena_ != nullptr;
		}

	private:
		int device_id_{ -1 }; ///< Device Id for memory resource operations
		std::size_t logical_size_{ 0 };                                      ///< Number of logical elements in buffer
		std::size_t storage_bytes_{ 0 };                                     ///< Actual storage bytes 
		std::size_t aligned_size_{ 0 };                                      ///< Total allocated bytes including alignment
		std::byte* data_{ nullptr };                                    ///< Pointer to allocated memory buffer
		std::unique_ptr<Compute::MemoryResource> mr_{ nullptr };        ///< Memory resource for allocation (null for external)
		std::shared_ptr<Compute::DeviceArena> arena_{ nullptr };       ///< The arena a placed buffer's bytes belong to

		/**
		 * @brief Calculates aligned size for given storage requirements
		 *
		 * Ensures memory allocations meet hardware alignment requirements
		 * for optimal performance on target devices.
		 */
		std::size_t calculateAlignedSize( std::size_t storage_bytes ) const noexcept {
			return (storage_bytes + alignment - 1) & ~(alignment - 1);
		}

		/**
		 * @brief Creates appropriate memory resource with device context
		 *
		 * Instantiates memory resource with device context and optional allocation tracking
		 * wrapper for debugging and profiling purposes.
		 */
		std::unique_ptr<Compute::MemoryResource> createMemoryResource() {
			if constexpr (TrackMemory) {
				auto resource = std::make_unique<TMemoryResource>( device_id_ );
				return std::make_unique<Compute::TrackedMemoryResource>( resource.release() );
			}
			else {
				return std::make_unique<TMemoryResource>( device_id_ );
			}
		}

		/**
		 * @brief Logs memory allocation for tracking and profiling
		 */
		void logAllocation() const
		{
			if constexpr ( TrackMemory )
			{
				std::cout << "TensorBuffer allocated: " << logical_size_ << " elements ("
					<< Detail::formatBytes( storage_bytes_ ) << " storage, "
					<< Detail::formatBytes( aligned_size_ ) << " aligned)"
					<< " DataType: " << DataTypeTraits::type_name
					<< std::endl;
			}
		}

		/**
		 * @brief Logs memory deallocation for tracking and profiling
		 */
		void logDeallocation() const
		{
			if constexpr ( TrackMemory )
			{
				std::cout << "TensorBuffer deallocated: " << logical_size_ << " elements ("
					<< Detail::formatBytes( storage_bytes_ ) << " storage, "
					<< Detail::formatBytes( aligned_size_ ) << " aligned)"
					<< " DataType: " << DataTypeTraits::type_name
					<< " Pointer: 0x" << std::hex << reinterpret_cast<std::uintptr_t>(data_) << std::dec
					<< std::endl;
			}
		}
	};
}