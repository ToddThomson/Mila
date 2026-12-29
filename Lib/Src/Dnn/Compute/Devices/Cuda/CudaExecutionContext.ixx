/**
 * @file CudaExecutionContext.ixx
 * @brief CUDA-specific execution context specialization.
 */

module;
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <curand.h>
#ifdef USE_CUDNN
#include <cudnn.h>
#endif
#include <cstdio>
#include "Kernels/DecodePosition.cuh"
#include "Kernels/RotaryPositions.cuh"

export module Compute.CudaExecutionContext;

import std;
import Compute.IExecutionContext;
import Compute.RotaryPosition;
import Compute.IDecodeRecording;
import Compute.CudaDecodeGraph;
import Compute.DeviceAllocation;
import Compute.DeviceId;
import Compute.DeviceType;
import Core.RandomGenerator;
import Cuda.Error;
import Dnn.TensorTypes;

namespace Mila::Dnn::Compute
{
    /**
     * @brief CUDA execution context specialization.
     *
     * Manages CUDA execution resources including streams and library handles.
     * Each context owns an independent CUDA stream and owns the library
     * handles used by callers bound to this context's stream.
     *
     * Thread Safety:
     * - Multiple contexts can safely exist on the same device.
     * - Each context has its own stream for isolated execution.
     * - Library handles are owned by the context and must not be used
     *   concurrently from multiple threads without external synchronization.
     */
    export class CudaExecutionContext : public IExecutionContext
    {
    public:
        /**
         * @brief Constructs CUDA execution context for a specific device.
         *
         * Creates an independent CUDA stream.
         *
         * @param device_id CUDA device identifier.
         * @throws std::invalid_argument If device_id type is not Cuda.
         * @throws std::runtime_error If CUDA stream creation fails.
         */
        explicit CudaExecutionContext( DeviceId device_id )
            : device_id_( validateDeviceId( device_id ) )
        {
            initializeResources();
        }

        /**
         * @brief Destructor with proper CUDA resource cleanup.
         */
        ~CudaExecutionContext()
        {
            releaseResources();
        }

        CudaExecutionContext( const CudaExecutionContext& ) = delete;
        CudaExecutionContext& operator=( const CudaExecutionContext& ) = delete;
        CudaExecutionContext( CudaExecutionContext&& ) = delete;
        CudaExecutionContext& operator=( CudaExecutionContext&& ) = delete;

        /**
         * @brief Gets the device identifier.
         *
         * @return DeviceId The CUDA device identifier (type + index).
         */
        [[nodiscard]] DeviceId getDeviceId() const noexcept override
        {
            return device_id_;
        }

        /**
         * @brief Synchronizes the CUDA stream.
         *
         * Blocks until all operations submitted to this context's stream complete.
         *
         * @throws std::runtime_error If stream synchronization fails.
         */
        void synchronize() override
        {
            cudaError_t error = cudaStreamSynchronize( stream_ );

            if ( error != cudaSuccess )
            {
                throw std::runtime_error(
                    std::format( "CUDA stream synchronization failed: {}", cudaGetErrorString( error ) )
                );
            }
        }

        /**
         * @brief Gets the CUDA stream for asynchronous operations.
         *
         * @return cudaStream_t The CUDA stream owned by this context.
         */
        [[nodiscard]] cudaStream_t getStream() const noexcept
        {
            return stream_;
        }

        /**
         * @brief Gets the cuRAND generator bound to this context's stream.
         *
         * Created lazily, seeded from Core::RandomGenerator, and bound to this
         * context's stream. Reuse across calls avoids per-call creation overhead.
         *
         * @return curandGenerator_t The cuRAND generator bound to this stream.
         * @throws std::runtime_error If generator creation or seeding fails.
         */
        [[nodiscard]] curandGenerator_t getCurandGenerator() const
        {
            if ( !curand_initialized_ )
            {
                curandStatus_t status = curandCreateGenerator( &curand_generator_, CURAND_RNG_PSEUDO_DEFAULT );

                if ( status != CURAND_STATUS_SUCCESS )
                {
                    throw std::runtime_error( "Failed to create cuRAND generator" );
                }

                auto seed = static_cast<unsigned long long>( Core::RandomGenerator::getInstance().getSeed() );
                status = curandSetPseudoRandomGeneratorSeed( curand_generator_, seed );

                if ( status != CURAND_STATUS_SUCCESS )
                {
                    curandDestroyGenerator( curand_generator_ );
                    curand_generator_ = nullptr;
                    throw std::runtime_error( "Failed to seed cuRAND generator" );
                }

                status = curandSetStream( curand_generator_, stream_ );

                if ( status != CURAND_STATUS_SUCCESS )
                {
                    curandDestroyGenerator( curand_generator_ );
                    curand_generator_ = nullptr;
                    throw std::runtime_error( "Failed to bind cuRAND generator to stream" );
                }

                curand_initialized_ = true;
            }

            return curand_generator_;
        }

        /**
         * @brief Gets a cuBLASLt handle for this context.
         *
         * Created lazily and owned by this context.
         *
         * @return cublasLtHandle_t The cuBLASLt handle.
         * @throws std::runtime_error If handle creation fails.
         */
        [[nodiscard]] cublasLtHandle_t getCublasLtHandle() const
        {
            if ( !cublas_initialized_ )
            {
                cublasStatus_t status = cublasLtCreate( &cublas_handle_ );

                if ( status != CUBLAS_STATUS_SUCCESS )
                {
                    throw std::runtime_error( "Failed to create cuBLASLt handle" );
                }

                cublas_initialized_ = true;
            }

            return cublas_handle_;
        }

        /**
         * @brief Gets the cuBLASLt workspace buffer.
         *
         * Shared scratch memory for cuBLASLt algorithm execution.
         * Allocated once at context creation, valid for the lifetime of this context.
         * Size is kCublasLtWorkspaceSize bytes.
         *
         * @return void* Pointer to device workspace buffer.
         */
        [[nodiscard]] void* getCublasLtWorkspace() const noexcept
        {
            return cublaslt_workspace_;
        }

        /**
         * @brief Gets the cuBLASLt workspace buffer size in bytes.
         *
         * @return size_t Workspace size in bytes.
         */
        [[nodiscard]] std::size_t getCublasLtWorkspaceSize() const noexcept
        {
            return cublaslt_workspace_size_;
        }

        /// The cuBLASLt workspace, and the ints the decode position and the prefill key bounds are read from.
        [[nodiscard]] std::size_t getHeldDeviceBytes( std::size_t granularity ) const noexcept override
        {
            return occupiedDeviceBytes( kCublasLtWorkspaceSize, granularity )
                + occupiedDeviceBytes( kPositionInts * sizeof( int ), granularity );
        }

        /**
         * @brief Allocate the forward scratch buffer at exactly the size a network reports.
         *
         * @param bytes The largest scratch request any operation on this context makes.
         * @throws std::runtime_error If allocation fails.
         */
        void reserveScratch( std::size_t bytes ) override
        {
            if ( device_scratch_buf_ )
            {
                cudaFree( device_scratch_buf_ );
                device_scratch_buf_ = nullptr;
                device_scratch_size_ = 0;
            }

            if ( bytes > 0 )
            {
                cudaError_t err = cudaMalloc( &device_scratch_buf_, bytes );

                if ( err != cudaSuccess )
                {
                    cudaDiscardLastError();

                    throw std::runtime_error(
                        std::format( "Failed to reserve device scratch buffer: {}", cudaGetErrorString( err ) ) );
                }

                device_scratch_size_ = bytes;
            }

            scratch_reserved_ = true;
        }

        /**
         * @brief Gets the device scratch buffer shared by operations during forward passes.
         *
         * Used by operations that need a temporary device buffer during forward passes
         * (e.g. FP8->BF16 weight dequantization before a cuBLASLt GEMM). Because all operations
         * on this context share a single stream, the buffer can be safely reused across
         * sequential ops -- each op finishes before the next one writes to the buffer.
         *
         * Once a network has reserved it, a request larger than the reservation throws: the
         * reservation is the footprint's prediction, and exceeding it is a defect in that
         * prediction. Before any reservation the buffer grows on demand. Freed in
         * releaseResources().
         *
         * @param required_bytes Minimum number of bytes required.
         * @return void* Device buffer of at least required_bytes.
         * @throws std::logic_error If the request exceeds a reservation.
         * @throws std::runtime_error If allocation fails.
         */
        [[nodiscard]] void* getDeviceScratchBuffer( std::size_t required_bytes ) const
        {
            if ( required_bytes <= device_scratch_size_ )
                return device_scratch_buf_;

            if ( scratch_reserved_ )
            {
                throw std::logic_error( std::format(
                    "CudaExecutionContext: a scratch request of {} bytes exceeds the {} bytes the network "
                    "reserved; an operation's getRequiredScratchBytes() understates what it requests",
                    required_bytes, device_scratch_size_ ) );
            }

            if ( device_scratch_buf_ )
            {
                cudaFree( device_scratch_buf_ );
                device_scratch_buf_ = nullptr;
                device_scratch_size_ = 0;
            }

            cudaError_t err = cudaMalloc( &device_scratch_buf_, required_bytes );

            if ( err != cudaSuccess )
            {
                cudaDiscardLastError();

                throw std::runtime_error(
                    std::format( "Failed to allocate device scratch buffer: {}",
                        cudaGetErrorString( err ) ) );
            }

            device_scratch_size_ = required_bytes;

            return device_scratch_buf_;
        }

        /**
         * @brief Largest staging request one fit of full-precision weights may make, in bytes.
         *
         * A tensor larger than this is fitted in row blocks that fit, which costs more copies
         * and no more memory.
         */
        [[nodiscard]] static constexpr std::size_t getLoadStagingLimitBytes() noexcept
        {
            return kLoadStagingLimitBytes;
        }

        /**
         * @brief Gets or grows the device buffer a load fits full-precision weights through.
         *
         * Separate from the forward scratch: it lives only while a load runs, and the load
         * frees it through releaseLoadStaging() when it returns. Grown on demand in between;
         * the returned pointer is invalidated by a later call with a larger request.
         *
         * @param required_bytes Minimum number of bytes required.
         * @return void* Device buffer of at least required_bytes.
         * @throws std::runtime_error If allocation fails.
         */
        [[nodiscard]] void* getLoadStagingBuffer( std::size_t required_bytes ) const
        {
            if ( required_bytes <= load_staging_size_ )
                return load_staging_buf_;

            if ( load_staging_buf_ )
            {
                cudaFree( load_staging_buf_ );
                load_staging_buf_ = nullptr;
                load_staging_size_ = 0;
            }

            cudaError_t err = cudaMalloc( &load_staging_buf_, required_bytes );

            if ( err != cudaSuccess )
            {
                cudaDiscardLastError();

                throw std::runtime_error(
                    std::format( "Failed to allocate load staging buffer: {}", cudaGetErrorString( err ) ) );
            }

            load_staging_size_ = required_bytes;

            return load_staging_buf_;
        }

        void releaseLoadStaging() noexcept override
        {
            if ( load_staging_buf_ )
            {
                cudaFree( load_staging_buf_ );
                load_staging_buf_ = nullptr;
                load_staging_size_ = 0;
            }
        }

        /**
         * @brief Enqueue the decode position on this context's stream (DecodeGraph.md section 4.1).
         *
         * The device int is one this context allocated when it was constructed.
         */
        void setDecodePosition( dim_t position ) override
        {
            Cuda::cuda_set_decode_position( position_ints_, narrowToKernelIndex( position ), stream_ );
            decode_position_set_ = true;
        }

        /// A CUDA graph recorded from this context's stream (DecodeGraph.md section 4.4).
        [[nodiscard]] std::unique_ptr<IDecodeRecording> createDecodeRecording() override
        {
            return std::make_unique<CudaDecodeGraph>( stream_ );
        }

        /**
         * @brief The device int a decode kernel reads its position from.
         *
         * @throws std::logic_error If no decode position was ever set: a decode op ran outside a network's
         *         decode step, and would otherwise read nothing.
         */
        [[nodiscard]] const int* getDecodePosition() const
        {
            if ( !decode_position_set_ )
            {
                throw std::logic_error(
                    "CudaExecutionContext: a decode op ran before any decode position was set; call "
                    "setDecodePosition( position ) before an op's decode, as a network's decode does" );
            }

            return position_ints_;
        }

        /**
         * @brief Enqueue the key bounds of the next prefill chunk on this context's stream.
         *
         * Each bound lies between its own row and the chunk's last row and none falls below the one before it,
         * which is what lets a flash kernel take a block's key range from its last row.
         *
         * @throws std::invalid_argument For a bound outside that range, or a chunk of more than kMaxKeyBoundRows rows.
         */
        void setPrefillKeyBounds( dim_t position_offset, std::span<const dim_t> bounds ) override
        {
            if ( bounds.empty() )
            {
                clearPrefillKeyBounds();

                return;
            }

            const dim_t rows = static_cast<dim_t>( bounds.size() );
            const dim_t last_row = position_offset + rows - 1;

            if ( rows > kMaxKeyBoundRows )
            {
                throw std::invalid_argument( std::format(
                    "CudaExecutionContext: a prefill chunk with key bounds has at most {} rows, and this one has {}",
                    kMaxKeyBoundRows, rows ) );
            }

            host_key_bounds_.resize( bounds.size() );

            for ( dim_t i = 0; i < rows; ++i )
            {
                const dim_t row = position_offset + i;
                const dim_t bound = bounds[ static_cast<std::size_t>( i ) ];

                if ( bound < row || bound > last_row || ( i > 0 && bound < bounds[ static_cast<std::size_t>( i - 1 ) ] ) )
                {
                    throw std::invalid_argument( std::format(
                        "CudaExecutionContext: prefill key bound {} for row {} must lie in [{}, {}] and not fall below "
                        "the bound of the row before it", bound, row, row, last_row ) );
                }

                host_key_bounds_[ static_cast<std::size_t>( i ) ] = narrowToKernelIndex( bound );
            }

            // From pageable memory the call returns once the bounds are staged, so the host vector is free to change.
            cudaCheckStatus( cudaMemcpyAsync( position_ints_ + 1, host_key_bounds_.data(),
                host_key_bounds_.size() * sizeof( int ), cudaMemcpyHostToDevice, stream_ ) );

            key_bounds_offset_ = position_offset;
            key_bounds_rows_ = rows;
            key_bounds_set_ = true;
        }

        void clearPrefillKeyBounds() noexcept override
        {
            key_bounds_set_ = false;
        }

        /**
         * @brief The device ints a prefill kernel reads its rows' key bounds from, or null for causal attention.
         *
         * @throws std::logic_error If bounds are set for any chunk other than [position_offset, + chunk_length): an
         *         op would otherwise bound its rows by another chunk's.
         */
        [[nodiscard]] const int* getPrefillKeyBounds( dim_t position_offset, dim_t chunk_length ) const
        {
            if ( !key_bounds_set_ )
            {
                return nullptr;
            }

            if ( position_offset != key_bounds_offset_ || chunk_length != key_bounds_rows_ )
            {
                throw std::logic_error( std::format(
                    "CudaExecutionContext: prefill key bounds were set for rows [{}, {}) and a prefill of rows [{}, {}) "
                    "asked for them", key_bounds_offset_, key_bounds_offset_ + key_bounds_rows_, position_offset,
                    position_offset + chunk_length ) );
            }

            return position_ints_ + 1;
        }

        void reserveRotaryPositions( dim_t rows, dim_t row_pairs, dim_t column_pairs ) override
        {
            if ( rows < 1 || row_pairs < 0 || column_pairs < 0 )
            {
                throw std::invalid_argument( std::format(
                    "CudaExecutionContext: rotary positions for {} rows, with {} pairs by row and {} by column", rows, row_pairs,
                    column_pairs ) );
            }

            if ( rotary_positions_ )
            {
                cudaCheckStatus( cudaStreamSynchronize( stream_ ) );
                cudaFree( rotary_positions_ );
                rotary_positions_ = nullptr;
            }

            cudaError_t err = cudaMalloc( &rotary_positions_, rotaryPositionInts( rows ) * sizeof( int ) );

            if ( err != cudaSuccess )
            {
                cudaDiscardLastError();
                rotary_positions_ = nullptr;

                throw std::runtime_error(
                    std::format( "Failed to allocate the rotary positions: {}", cudaGetErrorString( err ) ) );
            }

            rotary_position_rows_ = rows;
            rotary_row_pairs_ = narrowToKernelIndex( row_pairs );
            rotary_column_pairs_ = narrowToKernelIndex( column_pairs );

            setRotaryPositions( {}, 0 );
        }

        [[nodiscard]] std::size_t rotaryPositionBytes( dim_t rows, std::size_t granularity ) const noexcept override
        {
            return occupiedDeviceBytes( rotaryPositionInts( rows ) * sizeof( int ), granularity );
        }

        void setRotaryPositions( std::span<const RotaryPosition> positions, dim_t shift ) override
        {
            if ( !rotary_positions_ )
            {
                IExecutionContext::setRotaryPositions( positions, shift );

                return;
            }

            const dim_t rows = static_cast<dim_t>( positions.size() );

            if ( rows > rotary_position_rows_ || rows + shift < 0 )
            {
                throw std::invalid_argument( std::format(
                    "CudaExecutionContext: {} rotary positions and a shift of {} after them, where {} rows were reserved", rows,
                    shift, rotary_position_rows_ ) );
            }

            host_rotary_positions_.clear();
            host_rotary_positions_.reserve( rotaryPositionInts( rows ) );
            host_rotary_positions_.insert( host_rotary_positions_.end(),
                { narrowToKernelIndex( rows ), narrowToKernelIndex( shift ), rotary_row_pairs_, rotary_column_pairs_ } );

            for ( const RotaryPosition& at : positions )
            {
                host_rotary_positions_.insert( host_rotary_positions_.end(),
                    { narrowToKernelIndex( at.time ), narrowToKernelIndex( at.row ), narrowToKernelIndex( at.column ) } );
            }

            // From pageable memory the call returns once the positions are staged, so the host vector is free to change.
            cudaCheckStatus( cudaMemcpyAsync( rotary_positions_, host_rotary_positions_.data(),
                host_rotary_positions_.size() * sizeof( int ), cudaMemcpyHostToDevice, stream_ ) );
        }

        /// The table a rotary kernel reads its rows' positions from (Kernels/RotaryPositions.cuh), or null where a row's
        /// position is the row. One address from the build on, so a recorded step may hold it.
        [[nodiscard]] const int* getRotaryPositions() const noexcept
        {
            return rotary_positions_;
        }

        /**
         * @brief Gets or grows the pinned host staging buffer for Host->Device transfers.
         *
         * Page-locked via cudaHostAlloc so cudaMemcpyAsync from it to device memory
         * is a direct DMA transfer. Grown on demand, never shrunk. Freed in releaseResources().
         *
         * @param required_bytes Minimum number of bytes required.
         * @return void* Pinned host buffer of at least required_bytes.
         * @throws std::runtime_error If allocation fails.
         */
        [[nodiscard]] void* getPinnedStagingBuffer( std::size_t required_bytes ) const
        {
            if ( required_bytes <= pinned_staging_size_ )
                return pinned_staging_buf_;

            if ( pinned_staging_buf_ )
            {
                cudaFreeHost( pinned_staging_buf_ );
                pinned_staging_buf_ = nullptr;
                pinned_staging_size_ = 0;
            }

            cudaError_t err = cudaHostAlloc( &pinned_staging_buf_, required_bytes, cudaHostAllocDefault );

            if ( err != cudaSuccess )
            {
                cudaDiscardLastError();

                throw std::runtime_error(
                    std::format( "Failed to allocate pinned staging buffer: {}", cudaGetErrorString( err ) ) );
            }

            pinned_staging_size_ = required_bytes;

            return pinned_staging_buf_;
        }

#ifdef USE_CUDNN
        /**
         * @brief Gets a cuDNN handle bound to this context's stream.
         *
         * Created lazily and owned by this context. Bound to the context's stream
         * on each call to ensure correct stream association.
         *
         * @return cudnnHandle_t The cuDNN handle bound to this stream.
         * @throws std::runtime_error If handle creation fails.
         */
        [[nodiscard]] cudnnHandle_t getCudnnHandle() const
        {
            if ( !cudnn_initialized_ )
            {
                cudnnStatus_t status = cudnnCreate( &cudnn_handle_ );

                if ( status != CUDNN_STATUS_SUCCESS )
                {
                    throw std::runtime_error( "Failed to create cuDNN handle" );
                }

                cudnn_initialized_ = true;
            }

            cudnnSetStream( cudnn_handle_, stream_ );

            return cudnn_handle_;
        }
#endif

    private:

        DeviceId device_id_;

        mutable void* device_scratch_buf_{ nullptr };
        mutable std::size_t device_scratch_size_{ 0 };
        bool scratch_reserved_{ false };

        mutable void* load_staging_buf_{ nullptr };
        mutable std::size_t load_staging_size_{ 0 };
        static constexpr std::size_t kLoadStagingLimitBytes = std::size_t{ 256 } * 1024 * 1024;

        mutable void* pinned_staging_buf_{ nullptr };
        mutable std::size_t pinned_staging_size_{ 0 };

        // One allocation: the decode position, then the next prefill chunk's key bounds. It is made once at a fixed size, so its
        // price is known before the build: twice the longest chunk a family runs (4096 rows, Qwen 4), in 32 KiB.
        static constexpr dim_t kMaxKeyBoundRows = 8192;
        static constexpr std::size_t kPositionInts = 1 + static_cast<std::size_t>( kMaxKeyBoundRows );
        int* position_ints_{ nullptr };
        bool decode_position_set_{ false };

        // The next prefill chunk's key bounds: rows [key_bounds_offset_, + key_bounds_rows_) when set.
        std::vector<int> host_key_bounds_;
        dim_t key_bounds_offset_{ 0 };
        dim_t key_bounds_rows_{ 0 };
        bool key_bounds_set_{ false };

        // Null until a network that reads images reserves it: the header, then three ints a row.
        int* rotary_positions_{ nullptr };
        dim_t rotary_position_rows_{ 0 };
        int rotary_row_pairs_{ 0 };
        int rotary_column_pairs_{ 0 };
        std::vector<int> host_rotary_positions_;

        [[nodiscard]] static constexpr std::size_t rotaryPositionInts( dim_t rows ) noexcept
        {
            return static_cast<std::size_t>( Cuda::kRotaryPositionHeader + Cuda::kRotaryPositionAxes * rows );
        }

        mutable void* cublaslt_workspace_{ nullptr };
        mutable std::size_t cublaslt_workspace_size_{ 0 };
        static constexpr std::size_t kCublasLtWorkspaceSize = 4ull * 1024 * 1024;

        cudaStream_t stream_{ nullptr };
        bool stream_created_{ false };

        mutable curandGenerator_t curand_generator_{ nullptr };
        mutable bool curand_initialized_{ false };

        mutable cublasLtHandle_t cublas_handle_{ nullptr };
        mutable bool cublas_initialized_{ false };

#ifdef USE_CUDNN
        mutable cudnnHandle_t cudnn_handle_{ nullptr };
        mutable bool cudnn_initialized_{ false };
#endif

        static DeviceId validateDeviceId( DeviceId device_id )
        {
            if ( device_id.type != DeviceType::Cuda )
            {
                throw std::invalid_argument(
                    std::format( "CudaExecutionContext requires Cuda device type, got '{}'",
                                device_id.toString() )
                );
            }

            return device_id;
        }

        void initializeResources()
        {
            // A CUDA stream belongs to whichever device is current when it is created, and
            // nothing guarantees that is this context's device -- device enumeration leaves
            // the last probed device current, so on a multi-GPU host a context for device 0
            // would otherwise get a stream on the last device. Its memory resources bind
            // correctly on every allocation, so the two would disagree and every launch
            // would read pointers belonging to another device. Invisible with one GPU
            // visible, an illegal memory access with two.
            cudaError_t bind_error = cudaSetDevice( device_id_.index );

            if ( bind_error != cudaSuccess )
            {
                throw std::runtime_error(
                    std::format( "Failed to select CUDA device {} for this context: {}",
                        device_id_.index, cudaGetErrorString( bind_error ) )
                );
            }

            cudaError_t error = cudaStreamCreateWithFlags( &stream_, cudaStreamDefault );

            if ( error != cudaSuccess )
            {
                throw std::runtime_error(
                    std::format( "Failed to create CUDA stream: {}", cudaGetErrorString( error ) )
                );
            }

            stream_created_ = true;

            cudaError_t ws_error = cudaMalloc( &cublaslt_workspace_, kCublasLtWorkspaceSize );

            if ( ws_error != cudaSuccess )
            {
                cudaDiscardLastError();
                cublaslt_workspace_ = nullptr;

                throw std::runtime_error(
                    std::format( "Failed to allocate cuBLASLt workspace: {}",
                        cudaGetErrorString( ws_error ) ) );
            }

            cublaslt_workspace_size_ = kCublasLtWorkspaceSize;

            cudaError_t position_error = cudaMalloc( &position_ints_, kPositionInts * sizeof( int ) );

            if ( position_error != cudaSuccess )
            {
                cudaDiscardLastError();
                position_ints_ = nullptr;

                throw std::runtime_error(
                    std::format( "Failed to allocate the decode position and the prefill key bounds: {}",
                        cudaGetErrorString( position_error ) ) );
            }
        }

        void releaseResources() noexcept
        {
#ifdef USE_CUDNN
            if ( cudnn_handle_ )
            {
                cudnnDestroy( cudnn_handle_ );
                cudnn_handle_ = nullptr;
            }
#endif

            if ( cublas_handle_ )
            {
                cublasLtDestroy( cublas_handle_ );
                cublas_handle_ = nullptr;
            }

            if ( curand_generator_ )
            {
                curandDestroyGenerator( curand_generator_ );
                curand_generator_ = nullptr;
            }

            if ( cublaslt_workspace_ )
            {
                cudaFree( cublaslt_workspace_ );
                cublaslt_workspace_ = nullptr;
                cublaslt_workspace_size_ = 0;
            }

            if ( device_scratch_buf_ )
            {
                cudaFree( device_scratch_buf_ );
                device_scratch_buf_ = nullptr;
                device_scratch_size_ = 0;
            }

            if ( load_staging_buf_ )
            {
                cudaFree( load_staging_buf_ );
                load_staging_buf_ = nullptr;
                load_staging_size_ = 0;
            }

            if ( pinned_staging_buf_ )
            {
                cudaFreeHost( pinned_staging_buf_ );
                pinned_staging_buf_ = nullptr;
                pinned_staging_size_ = 0;
            }

            if ( position_ints_ )
            {
                cudaFree( position_ints_ );
                position_ints_ = nullptr;
                decode_position_set_ = false;
                key_bounds_set_ = false;
            }

            if ( rotary_positions_ )
            {
                cudaFree( rotary_positions_ );
                rotary_positions_ = nullptr;
            }

            if ( stream_created_ && stream_ )
            {
                cudaError_t err = cudaStreamSynchronize( stream_ );

                if ( err != cudaSuccess )
                {
                    std::fprintf( stderr,
                        "CudaExecutionContext: Failed to synchronize CUDA stream: %s\n",
                        cudaGetErrorString( err ) );
                }

                err = cudaStreamDestroy( stream_ );

                if ( err != cudaSuccess )
                {
                    std::fprintf( stderr,
                        "CudaExecutionContext: Failed to destroy CUDA stream: %s\n",
                        cudaGetErrorString( err ) );
                }

                stream_ = nullptr;
                stream_created_ = false;
            }
        }
    };
}