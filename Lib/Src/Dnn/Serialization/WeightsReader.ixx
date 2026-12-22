/**
 * @file WeightsReader.ixx
 * @brief Reader for a Mila weights file, in either container, used by the models' load() factories.
 *
 * streamTensorBlobs() hands every tensor to a consumer in file order: staged through pinned memory for CUDA, read
 * with the file cache off on a Mac, and as a view of the mapped file otherwise.
 */

module;
#include <cstdio>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <fcntl.h>
#  include <unistd.h>
#endif

export module Serialization.WeightsReader;

import std;
export import Serialization.WeightsMetadata;

import nlohmann.json;

import Serialization.Serializer;
import Serialization.OpenMode;
import Serialization.Tensor;
import Serialization.SafeTensors;
import Dnn.Tensor;
import Dnn.ITensor;
import Dnn.TensorBuffer;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeTraits;
import Dnn.TensorTypes;
import Compute.Device;
import Compute.CpuMemoryResource;
#ifdef MILA_HAS_CUDA
import Compute.CudaPinnedMemoryResource;
#endif

namespace Mila::Dnn::Serialization
{
    /**
     * @brief Metadata for a tensor blob in a weights file.
     */
    struct TensorBlobMetadata
    {
        std::string name;
        std::uint32_t dtype;
        shape_t shape;
        std::uint64_t offset;
        std::uint64_t nbytes;
    };

    // Wire codes 0-3 are the flat MILA format's original set and are fixed by every
    // .bin already on disk. Codes 4+ exist only to give safetensors dtypes a common
    // internal spelling; the Python writer never emits them.
    enum class DType : std::uint32_t {
        Float32 = 0,
        Float16 = 1,
        BFloat16 = 2,
        Int32 = 3,
        UInt8 = 4,
        Float8E4M3 = 5,
        Float8E5M2 = 6,
        Int8 = 7,
    };

    inline TensorDataType dtypeToTensorDataType( std::uint32_t dtype )
    {
        switch ( static_cast<DType>( dtype ) )
        {
            case DType::Float32:    return TensorDataType::FP32;
            case DType::Float16:    return TensorDataType::FP16;
            case DType::BFloat16:   return TensorDataType::BF16;
            case DType::Int32:      return TensorDataType::INT32;
            case DType::UInt8:      return TensorDataType::UINT8;
            case DType::Float8E4M3: return TensorDataType::FP8_E4M3;
            case DType::Float8E5M2: return TensorDataType::FP8_E5M2;
            case DType::Int8:       return TensorDataType::INT8;
            default:
                throw std::runtime_error( "Unknown dtype code: " + std::to_string( dtype ) );
        }
    }

    inline std::uint32_t tensorDataTypeToWireCode( TensorDataType type )
    {
        switch ( type )
        {
            case TensorDataType::FP32:     return static_cast<std::uint32_t>( DType::Float32 );
            case TensorDataType::FP16:     return static_cast<std::uint32_t>( DType::Float16 );
            case TensorDataType::BF16:     return static_cast<std::uint32_t>( DType::BFloat16 );
            case TensorDataType::INT32:    return static_cast<std::uint32_t>( DType::Int32 );
            case TensorDataType::UINT8:    return static_cast<std::uint32_t>( DType::UInt8 );
            case TensorDataType::FP8_E4M3: return static_cast<std::uint32_t>( DType::Float8E4M3 );
            case TensorDataType::FP8_E5M2: return static_cast<std::uint32_t>( DType::Float8E5M2 );
            case TensorDataType::INT8:     return static_cast<std::uint32_t>( DType::Int8 );
            default:
                throw std::runtime_error(
                    "No weights-file wire code for dtype " + tensorDataTypeToString( type ) );
        }
    }

    /**
     * @brief Reader for a Mila weights file.
     *
     * Two containers are accepted, sniffed by the leading magic. Both fill the same tensor
     * index, so everything past the header parse -- the mapping, the offset-ordered stream,
     * the pinned staging producer -- is common.
     *
     * MILA (every .bin already on disk; support for it is permanent):
     *  - Header: MILA magic (0x4D494C41), version, num_tensors
     *  - Metadata: JSON string with model configuration
     *  - Tensor index: for each tensor: name, dtype, shape, offset, nbytes
     *  - Tensor data: concatenated binary blobs
     *
     * safetensors (what Mila now writes):
     *  - Header: u64 little-endian header length, then that many bytes of JSON
     *  - Each JSON entry: dtype, shape, data_offsets relative to the data region
     *  - Model configuration rides in __metadata__ under the mila_config key
     *
     * Provides flat key-value access to tensors by name:
     *  - "lenc.wte.weight"
     *  - "tf_layer_0.ln_1.bias"
     *  - "ln_final.weight"
     *
     * Usage:
     * @code
     * WeightsReader reader( "gpt2_small.bin" );
     *
     * auto metadata = reader.getWeightsMetadata();
     * auto names = reader.getTensorNames();
     *
     * for (const auto& name : names)
     * {
     *     auto blob = reader.readTensorBlob<CudaPinnedMemoryResource>( name, device_id );
     *     network->loadTensorByFlatName( name, blob );
     * }
     * @endcode
     */
    export class WeightsReader
    {
    public:

        /**
         * @brief Open a Mila model file for reading.
         *
         * @param filepath Path to .bin model file.
         * @throws std::runtime_error if file cannot be opened or format is invalid.
         */
        explicit WeightsReader( const std::filesystem::path& filepath )
            : filepath_( filepath )
        {
            // std::fopen is deprecated by the MSVC CRT and not by the C++ standard, and fopen_s is not portable.
            // The reader owns the FILE* it opens and never hands it out. Suppressed at the call, since the
            // deprecation reaches this file from the std module, where no macro defined here can lift it.
#pragma warning( suppress : 4996 )
            file_.reset( std::fopen( filepath.string().c_str(), "rb" ) );

            if ( file_ == nullptr )
            {
                throw std::runtime_error( "Cannot open weights file: " + filepath.string() );
            }

            if ( isMilaContainer() )
            {
                readHeader();
                readMetadata();
                readTensorIndex();
            }
            else
            {
                readSafeTensorsHeader();
            }

            // A header alone has no tensor bytes to map.
            if ( !header_only_ )
            {
                mapFile();
            }

            buildOffsetOrder();
        }

        ~WeightsReader()
        {
            close();
        }

        // ================================================================
        // Serializer interface
        // ================================================================

        bool close()
        {
            file_.reset();

            unmapFile();

            // sorted_by_offset_ holds pointers into tensor_index_ nodes; drop them first.
            sorted_by_offset_.clear();
            filename_.clear();
            tensor_index_.clear();

            return true;
        }

        bool isOpen() const noexcept
        {
            return file_ != nullptr;
        }

        const std::string& getFilename() const noexcept
        {
            return filename_;
        }

        // ================================================================
        // WeightsReader-specific API
        // ================================================================

        /**
         * @brief The model configuration the weights file carries.
         */
        const WeightsMetadata& getWeightsMetadata() const
        {
            return metadata_;
        }

        /**
         * @brief Every key of the model configuration the weights file carries, as it stores them.
         *
         * For a family whose settings getWeightsMetadata() cannot carry -- per-layer keys, lists -- which reads its own
         * keys here (Qwen 4: Specifications/Models/Qwen4-MoE.md 8, step 7). An empty object when the file carries none.
         */
        const nlohmann::json& getModelSettings() const noexcept
        {
            return model_settings_;
        }

        /**
         * @brief Weight quantization the artifact was written with, empty if unquantized.
         *
         * Only a pre-quantized artifact carries this. A MILA .bin and a BF16 safetensors
         * file both return empty, which means "quantize on load" -- the behaviour that
         * predates pre-quantized artifacts.
         *
         * The value distinguishes policies a dtype cannot: FP4 at group 128 and group 64
         * are both packed into U8, so only this string can refuse the wrong one.
         */
        const std::string& getWeightQuantization() const noexcept
        {
            return weight_quantization_;
        }

        /**
         * @brief Whether the file is a safetensors header with nothing after it: the start of a model's weights,
         *        fetched to plan the model before it is installed (Specifications/Apps/AssistantOnboarding.md).
         *
         * Everything the header declares reads as for the whole file -- the configuration, the quantization, every
         * tensor's name, type, shape and size -- and no tensor's bytes do, so it can be planned and never loaded.
         * A file that ends exactly where its header does is never a whole weights file, so the form cannot be
         * mistaken for one.
         */
        bool holdsHeaderOnly() const noexcept
        {
            return header_only_;
        }

        /**
         * @brief Get list of all tensor names in the model.
         */
        std::vector<std::string> getTensorNames() const
        {
            std::vector<std::string> names;
            names.reserve( tensor_index_.size() );

            for ( const auto& [name, _] : tensor_index_ )
            {
                names.push_back( name );
            }

            return names;
        }

        /**
         * @brief Check if tensor exists.
         */
        bool hasTensor( const std::string& name ) const
        {
            return tensor_index_.find( name ) != tensor_index_.end();
        }

        /**
         * @brief Get the raw byte size of a named tensor.
         *
         * All sizes are known at construction time from the tensor index.
         * No I/O is performed.
         *
         * @param name Tensor name.
         * @return size_t Byte count of the tensor data.
         * @throws std::runtime_error if name is not found.
         */
        std::size_t getTensorSizeBytes( const std::string& name ) const
        {
            return static_cast<std::size_t>( getTensorBlobMetadata( name ).nbytes );
        }

        /**
         * @brief Get the stored element type of a named tensor, from the index; no I/O is performed.
         *
         * @throws std::runtime_error if name is not found.
         */
        TensorDataType getTensorDataType( const std::string& name ) const
        {
            return dtypeToTensorDataType( getTensorBlobMetadata( name ).dtype );
        }

        /**
         * @brief Get the maximum byte size across all tensors in the index.
         *
         * Returns the largest nbytes value in the tensor index. All sizes are
         * known at construction time. No I/O is performed.
         *
         * @return size_t Maximum tensor byte count, or 0 if the index is empty.
         */
        std::size_t getMaxTensorSizeBytes() const
        {
            std::size_t max_bytes = 0;

            for ( const auto& [name, meta] : tensor_index_ )
                max_bytes = std::max( max_bytes, static_cast<std::size_t>( meta.nbytes ) );

            return max_bytes;
        }

        /// Pinned host bytes streamTensorBlobs holds while it runs: two staging buffers, each the largest tensor up to
        /// the cap. A load pins them beside whatever its model keeps in host memory.
        std::size_t getStreamStagingBytes() const
        {
            return 2 * std::min<std::size_t>( STAGING_BUFFER_CAPACITY_BYTES, getMaxTensorSizeBytes() );
        }

        /**
         * @brief Read raw tensor bytes by name into a memory-resource-typed blob.
         *
         * Allocates a TensorBuffer<UINT8, MR> of the exact tensor byte size and reads
         * directly from the file into it. No intermediate buffer is used.
         * When MR is CudaPinnedMemoryResource the returned blob data is page-locked,
         * enabling direct DMA to device in copyFromBlob without a staging copy.
         *
         * @tparam MR Memory resource for the blob data buffer. Defaults to CpuMemoryResource.
         * @param name Tensor name.
         * @param device_id Device index passed to the memory resource constructor.
         * @return TensorBlob<MR> owning the metadata and raw byte buffer.
         * @throws std::runtime_error if the tensor is not found or the read fails.
         */
        template<typename MR = Compute::CpuMemoryResource>
            requires isValidTensor<dtype_t::UINT8, MR>
        TensorBlob<MR> readTensorBlob( const std::string& name, int device_id = 0 )
        {
            requireTensorBytes();

            const auto& blob_meta = getTensorBlobMetadata( name );

            TensorBuffer<dtype_t::UINT8, MR> buffer( device_id, static_cast<std::size_t>( blob_meta.nbytes ) );

            seekToOffset( blob_meta.offset );
            readExact(
                reinterpret_cast<char*>( buffer.data() ),
                static_cast<std::size_t>( blob_meta.nbytes ),
                "tensor '" + name + "'" );

            TensorMetadata tensor_meta{
                .dtype = dtypeToTensorDataType( blob_meta.dtype ),
                .shape = blob_meta.shape,
                .total_bytes = blob_meta.nbytes
            };

            return TensorBlob<MR>( tensor_meta, std::move( buffer ) );
        }

        /**
         * @brief A tensor's bytes in place in the mapped file, for reading a few rows at a time.
         *
         * Valid while the reader lives. Reading a byte faults its page in from the file, and the operating system's
         * page cache keeps the pages in use, so a tensor larger than host memory can be read by row (Qwen 4's n-gram
         * table, Specifications/Models/Qwen4-MoE.md 5.1). On Linux and the Mac the range is advised as randomly
         * accessed, which turns off read-ahead for it. Windows has no such advice and reads 64 KB on each fault, so a
         * reader of scattered rows asks for them first with prefetchMappedRanges().
         */
        std::span<const std::byte> mappedTensorBytes( const std::string& name ) const
        {
            requireTensorBytes();

            const auto& blob_meta = getTensorBlobMetadata( name );
            const std::uint8_t* begin = map_base_ + blob_meta.offset;

#ifndef _WIN32
            const std::uintptr_t page = static_cast<std::uintptr_t>( ::sysconf( _SC_PAGESIZE ) );
            const std::uintptr_t first = reinterpret_cast<std::uintptr_t>( begin ) & ~( page - 1 );
            const std::uintptr_t end = reinterpret_cast<std::uintptr_t>( begin ) + static_cast<std::uintptr_t>( blob_meta.nbytes );

            ::madvise( reinterpret_cast<void*>( first ), static_cast<std::size_t>( end - first ), MADV_RANDOM );
#endif

            return { reinterpret_cast<const std::byte*>( begin ), static_cast<std::size_t>( blob_meta.nbytes ) };
        }

        /// A tensor's shape, from the index; no I/O is performed.
        const shape_t& getTensorShape( const std::string& name ) const
        {
            return getTensorBlobMetadata( name ).shape;
        }

        /**
         * @brief Stream every tensor blob to a consumer in file-offset order.
         *
         * Replaces the per-tensor seek+read loop. Because the whole file is mapped
         * once, consuming in ascending offset is a single sequential scan the OS can
         * read ahead, rather than 224+ random reads in hash-map order.
         *
         * When TStagingMemoryResource is CudaPinnedMemoryResource a background producer
         * thread stages each blob mmap -> pinned host buffer (double-buffered) while the
         * calling thread runs the consumer (H2D + quantize). All CUDA calls stay on the
         * calling thread; the producer does only host memcpy, matching the safe split in
         * TokenSequenceLoader. Blobs larger than the staging buffer (e.g. the token
         * embedding) bypass staging and are consumed directly from the mapped view.
         *
         * Contract: consume() MUST complete every device read of blob.data() before it
         * returns, because the pinned slot is handed back to the producer for reuse the
         * moment consume() returns. The non-quantized copyFromBlob path self-synchronizes
         * on the default stream, but the FP8/FP4 quantize path issues an async H2D on the
         * op stream and does NOT, so the model's consume callback must synchronize its
         * execution context after loadParameter. The producer's next memcpy overlaps that
         * synchronize, preserving the disk/H2D overlap.
         *
         * Any other staging resource is a device whose memory is the host's (the CPU, Metal).
         * On macOS each blob is then read uncached into one page-aligned staging buffer that
         * every blob reuses, so the same contract holds; elsewhere the consumer is handed the
         * mapped view.
         *
         * @tparam TStagingMemoryResource Staging resource. CudaPinnedMemoryResource selects
         *         the threaded pinned path; any other runs on the calling thread alone.
         * @param consume Callable invoked as consume(const std::string& name, const ITensorBlob&).
         * @param device_id Device index for the pinned staging buffers (CUDA path only).
         */
        template<typename TStagingMemoryResource = Compute::CpuMemoryResource, typename TConsumer>
        void streamTensorBlobs( TConsumer&& consume, int device_id = 0 )
        {
            requireTensorBytes();

#ifdef MILA_HAS_CUDA
            if constexpr ( std::is_same_v<TStagingMemoryResource, Compute::CudaPinnedMemoryResource> )
            {
                streamTensorBlobsPinned( std::forward<TConsumer>( consume ), device_id );
            }
            else
#endif
            {
                (void)device_id;
#ifdef __APPLE__
                streamTensorBlobsUncached( std::forward<TConsumer>( consume ) );
#else
                streamTensorBlobsDirect( std::forward<TConsumer>( consume ) );
#endif
            }
        }

    private:

        static constexpr std::uint32_t MAGIC = 0x4D494C41;  // "MILA"
        static constexpr std::uint32_t VERSION = 1;

        // Bounds the safetensors header parse and doubles as the sniff discriminator:
        // a u64 header length below this cannot alias the MILA magic in its low word.
        static constexpr std::uint64_t MAX_SAFETENSORS_HEADER_BYTES =
            static_cast<std::uint64_t>( 128 ) * 1024 * 1024;

        // Cap on each pinned staging buffer. Per-layer weights sit well under this;
        // larger tensors (token embedding / lm_head) bypass staging and are consumed
        // directly from the mapped view, bounding pinned memory to two of these.
        static constexpr std::size_t STAGING_BUFFER_CAPACITY_BYTES =
            static_cast<std::size_t>( 256 ) * 1024 * 1024;

        std::filesystem::path filepath_;

        // C stdio rather than std::ifstream: MSVC C++23 fails to complete
        // basic_istream<char>::sentry when a stream read is instantiated from a module,
        // which breaks any consumer translation unit that names readTensorBlob. Same
        // avoidance as MnistDataLoader and TokenSequenceLoader; repro in
        // Dev/Repros/IstreamSentryModule.
        std::unique_ptr<std::FILE, int( * )( std::FILE* )> file_{ nullptr, &std::fclose };

        std::string filename_;

        WeightsMetadata metadata_;

        // The model settings as the file stores them, every key; an empty object when it carries none.
        nlohmann::json model_settings_ = nlohmann::json::object();

        // Empty unless the artifact declares a pre-quantized weight policy.
        std::string weight_quantization_;

        // A safetensors header with nothing after it (holdsHeaderOnly).
        bool header_only_{ false };

        std::unordered_map<std::string, TensorBlobMetadata> tensor_index_;
        std::uint32_t num_tensors_{ 0 };

        // Tensor metadata sorted by ascending file offset (pointers into tensor_index_).
        std::vector<const TensorBlobMetadata*> sorted_by_offset_;

        // Whole-file memory mapping. Owned for the reader's lifetime; every blob view
        // points into this region, so the mapping must outlive all handed-out views.
#ifdef _WIN32
        HANDLE file_handle_{ INVALID_HANDLE_VALUE };
        HANDLE mapping_handle_{ nullptr };
#else
        int fd_{ -1 };
#endif
        const std::uint8_t* map_base_{ nullptr };
        std::size_t map_size_{ 0 };

        // Positioned read of nbytes at file offset into dst. The pinned-staging producer
        // uses this instead of a memcpy through the mapped view: blobs are visited in
        // ascending file order, so these are sequential reads that stream off disk into
        // pinned memory at full bandwidth. It avoids the 4 KB on-demand page-fault path,
        // which throttles a large mmap once the whole file no longer fits resident (the
        // model's own GPU staging is multi-GB) -- the measured cause of a load running
        // ~5x below disk bandwidth.
        void readAt( std::uint64_t offset, void* dst, std::size_t nbytes ) const
        {
#ifdef _WIN32
            auto* out = static_cast<std::uint8_t*>( dst );
            std::size_t done = 0;

            while ( done < nbytes )
            {
                const std::size_t remaining = nbytes - done;

                // A synchronous handle honors OVERLAPPED.Offset as the read position and
                // completes synchronously; only the single producer thread touches the
                // handle, so there is no shared-file-pointer race.
                const std::uint64_t position = offset + done;
                OVERLAPPED overlapped{};
                overlapped.Offset = static_cast<DWORD>( position & 0xFFFFFFFFull );
                overlapped.OffsetHigh = static_cast<DWORD>( position >> 32 );

                const DWORD to_read = static_cast<DWORD>(
                    std::min<std::size_t>( remaining, 0x40000000ull ) );  // 1 GiB per call
                DWORD got = 0;

                if ( !ReadFile( file_handle_, out + done, to_read, &got, &overlapped ) || got == 0 )
                {
                    throw std::runtime_error( std::format(
                        "WeightsReader: read failed at offset {} ({}/{} bytes) for {}",
                        offset, done, nbytes, filepath_.string() ) );
                }

                done += got;
            }
#else
            readFromDescriptor( fd_, offset, dst, nbytes );
#endif
        }

#ifndef _WIN32
        // Positioned read of nbytes at file offset from the given descriptor. 1 GiB per call, as the Windows branch
        // of readAt; the loop needs no larger call.
        void readFromDescriptor( int descriptor, std::uint64_t offset, void* dst, std::size_t nbytes ) const
        {
            auto* out = static_cast<std::uint8_t*>( dst );
            std::size_t done = 0;

            while ( done < nbytes )
            {
                const std::size_t to_read = std::min<std::size_t>( nbytes - done, 0x40000000ull );
                const ssize_t got = ::pread( descriptor, out + done, to_read, static_cast<off_t>( offset + done ) );

                if ( got <= 0 )
                {
                    throw std::runtime_error( std::format(
                        "WeightsReader: read failed at offset {} ({}/{} bytes) for {}",
                        offset, done, nbytes, filepath_.string() ) );
                }

                done += static_cast<std::size_t>( got );
            }
        }
#endif

        void requireTensorBytes() const
        {
            if ( header_only_ )
            {
                throw std::runtime_error( std::format(
                    "WeightsReader: {} holds only the header of its weights, which plans a model and cannot load one",
                    filepath_.string() ) );
            }
        }

        const TensorBlobMetadata& getTensorBlobMetadata( const std::string& name ) const
        {
            auto it = tensor_index_.find( name );

            if ( it == tensor_index_.end() )
            {
                throw std::runtime_error( "Tensor not found: " + name );
            }

            return it->second;
        }

        void buildOffsetOrder()
        {
            sorted_by_offset_.clear();
            sorted_by_offset_.reserve( tensor_index_.size() );

            for ( const auto& [name, meta] : tensor_index_ )
                sorted_by_offset_.push_back( &meta );

            std::sort( sorted_by_offset_.begin(), sorted_by_offset_.end(),
                []( const TensorBlobMetadata* a, const TensorBlobMetadata* b )
                {
                    return a->offset < b->offset;
                } );
        }

        void mapFile()
        {
#ifdef _WIN32
            file_handle_ = CreateFileW(
                filepath_.wstring().c_str(),
                GENERIC_READ,
                FILE_SHARE_READ,
                nullptr,
                OPEN_EXISTING,
                FILE_FLAG_SEQUENTIAL_SCAN,
                nullptr );

            if ( file_handle_ == INVALID_HANDLE_VALUE )
            {
                throw std::runtime_error( "Cannot memory-map model file: " + filepath_.string() );
            }

            LARGE_INTEGER file_size;

            if ( !GetFileSizeEx( file_handle_, &file_size ) )
            {
                CloseHandle( file_handle_ );
                file_handle_ = INVALID_HANDLE_VALUE;
                throw std::runtime_error( "Cannot query model file size: " + filepath_.string() );
            }

            map_size_ = static_cast<std::size_t>( file_size.QuadPart );

            mapping_handle_ = CreateFileMappingW( file_handle_, nullptr, PAGE_READONLY, 0, 0, nullptr );

            if ( !mapping_handle_ )
            {
                CloseHandle( file_handle_ );
                file_handle_ = INVALID_HANDLE_VALUE;
                throw std::runtime_error( "CreateFileMapping failed for: " + filepath_.string() );
            }

            void* view = MapViewOfFile( mapping_handle_, FILE_MAP_READ, 0, 0, 0 );

            if ( !view )
            {
                CloseHandle( mapping_handle_ );
                mapping_handle_ = nullptr;
                CloseHandle( file_handle_ );
                file_handle_ = INVALID_HANDLE_VALUE;
                throw std::runtime_error( "MapViewOfFile failed for: " + filepath_.string() );
            }

            map_base_ = static_cast<const std::uint8_t*>( view );

            // No whole-file prefetch: the staged path (readAt) streams each blob straight
            // off disk into pinned memory in file order, so priming the page cache with
            // all 22 GB here only competes with the model's own multi-GB GPU staging for
            // RAM and is evicted before it helps -- the measured cause of the fault-bound
            // load. FILE_FLAG_SEQUENTIAL_SCAN (above) keeps the OS read-ahead bias for
            // both those sequential reads and the oversized-blob mapped path.
#else
            fd_ = ::open( filepath_.c_str(), O_RDONLY );

            if ( fd_ < 0 )
            {
                throw std::runtime_error( "Cannot memory-map model file: " + filepath_.string() );
            }

            struct stat file_stat;

            if ( ::fstat( fd_, &file_stat ) != 0 )
            {
                ::close( fd_ );
                fd_ = -1;
                throw std::runtime_error( "Cannot stat model file: " + filepath_.string() );
            }

            map_size_ = static_cast<std::size_t>( file_stat.st_size );

            void* view = ::mmap( nullptr, map_size_, PROT_READ, MAP_PRIVATE, fd_, 0 );

            if ( view == MAP_FAILED )
            {
                ::close( fd_ );
                fd_ = -1;
                throw std::runtime_error( "mmap failed for: " + filepath_.string() );
            }

            map_base_ = static_cast<const std::uint8_t*>( view );

            // MADV_SEQUENTIAL biases read-ahead for the oversized-blob mapped path; the
            // staged reads use pread (see readAt), so there is no whole-file MADV_WILLNEED
            // -- it would prime the page cache with the entire file only to be evicted
            // under the model's own multi-GB GPU staging before it helped.
            ::madvise( view, map_size_, MADV_SEQUENTIAL );
#endif
        }

        void unmapFile() noexcept
        {
#ifdef _WIN32
            if ( map_base_ )
            {
                UnmapViewOfFile( map_base_ );
                map_base_ = nullptr;
            }

            if ( mapping_handle_ )
            {
                CloseHandle( mapping_handle_ );
                mapping_handle_ = nullptr;
            }

            if ( file_handle_ != INVALID_HANDLE_VALUE )
            {
                CloseHandle( file_handle_ );
                file_handle_ = INVALID_HANDLE_VALUE;
            }
#else
            if ( map_base_ )
            {
                ::munmap( const_cast<std::uint8_t*>( map_base_ ), map_size_ );
                map_base_ = nullptr;
            }

            if ( fd_ >= 0 )
            {
                ::close( fd_ );
                fd_ = -1;
            }
#endif
            map_size_ = 0;
        }

        template<typename TConsumer>
        void streamTensorBlobsDirect( TConsumer&& consume )
        {
            for ( const TensorBlobMetadata* meta : sorted_by_offset_ )
            {
                TensorMetadata tensor_meta{
                    .dtype = dtypeToTensorDataType( meta->dtype ),
                    .shape = meta->shape,
                    .total_bytes = meta->nbytes
                };

                TensorBlobView view( tensor_meta, map_base_ + meta->offset, static_cast<std::size_t>( meta->nbytes ) );

                consume( meta->name, view );
            }
        }

#ifdef __APPLE__
        // On a Mac the device's memory is the host's, so a mapped view would leave each tensor in memory twice: once in
        // the file cache, once in the buffer the consumer copies it into, and macOS compresses the weights just written
        // to make room (Metal/MetalBackend.md section 5). So each tensor is read with the file cache off, as the whole
        // pages that hold it. Measured on an M1 Pro, not documented: a read off the page grid still fills the cache.
        template<typename TConsumer>
        void streamTensorBlobsUncached( TConsumer&& consume )
        {
            const std::size_t page = static_cast<std::size_t>( ::getpagesize() );

            const auto firstPage = [page]( const TensorBlobMetadata& meta )
            {
                return ( static_cast<std::size_t>( meta.offset ) / page ) * page;
            };

            // The file's last page is partial, so a tensor's span stops at the end of the file.
            const auto endOfLastPage = [this, page]( const TensorBlobMetadata& meta )
            {
                const std::size_t end = static_cast<std::size_t>( meta.offset + meta.nbytes );

                return std::min( map_size_, ( ( end + page - 1 ) / page ) * page );
            };

            std::size_t staging_bytes = 0;

            for ( const TensorBlobMetadata* meta : sorted_by_offset_ )
            {
                staging_bytes = std::max( staging_bytes, endOfLastPage( *meta ) - firstPage( *meta ) );
            }

            if ( staging_bytes == 0 )
            {
                streamTensorBlobsDirect( std::forward<TConsumer>( consume ) );

                return;
            }

            // A descriptor of its own: the cache setting belongs to the descriptor, and fd_ also serves the mapping.
            const int descriptor = ::open( filepath_.c_str(), O_RDONLY );

            if ( descriptor < 0 )
            {
                throw std::runtime_error( "Cannot open weights file: " + filepath_.string() );
            }

            if ( ::fcntl( descriptor, F_NOCACHE, 1 ) == -1 )
            {
                ::close( descriptor );
                throw std::runtime_error( "Cannot turn off the file cache for: " + filepath_.string() );
            }

            void* const staging = ::mmap( nullptr, staging_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0 );

            if ( staging == MAP_FAILED )
            {
                ::close( descriptor );
                throw std::runtime_error( std::format(
                    "WeightsReader: cannot allocate {} bytes to stage {}", staging_bytes, filepath_.string() ) );
            }

            const auto release = [&]() noexcept
            {
                ::munmap( staging, staging_bytes );
                ::close( descriptor );
            };

            try
            {
                for ( const TensorBlobMetadata* meta : sorted_by_offset_ )
                {
                    const std::size_t first = firstPage( *meta );

                    readFromDescriptor( descriptor, first, staging, endOfLastPage( *meta ) - first );

                    TensorMetadata tensor_meta{
                        .dtype = dtypeToTensorDataType( meta->dtype ),
                        .shape = meta->shape,
                        .total_bytes = meta->nbytes
                    };

                    TensorBlobView view(
                        tensor_meta,
                        static_cast<const std::uint8_t*>( staging ) + ( static_cast<std::size_t>( meta->offset ) - first ),
                        static_cast<std::size_t>( meta->nbytes ) );

                    consume( meta->name, view );
                }
            }
            catch ( ... )
            {
                release();
                throw;
            }

            release();
        }
#endif

#ifdef MILA_HAS_CUDA
        template<typename TConsumer>
        void streamTensorBlobsPinned( TConsumer&& consume, int device_id )
        {
            const std::size_t count = sorted_by_offset_.size();

            if ( count == 0 )
            {
                return;
            }

            const std::size_t staging_bytes = std::min<std::size_t>( STAGING_BUFFER_CAPACITY_BYTES, getMaxTensorSizeBytes() );

            // TensorBuffer's constructor is explicit, so direct-initialize the two slots
            // and index them through a pointer array.
            TensorBuffer<dtype_t::UINT8, Compute::CudaPinnedMemoryResource> staging_a( device_id, staging_bytes );
            TensorBuffer<dtype_t::UINT8, Compute::CudaPinnedMemoryResource> staging_b( device_id, staging_bytes );
            TensorBuffer<dtype_t::UINT8, Compute::CudaPinnedMemoryResource>* staging[ 2 ] = { &staging_a, &staging_b };

            const TensorBlobMetadata* slot_meta[ 2 ] = { nullptr, nullptr };
            const void* slot_ptr[ 2 ] = { nullptr, nullptr };
            bool slot_ready[ 2 ] = { false, false };
            bool slot_free[ 2 ] = { true, true };

            std::mutex mutex;
            std::condition_variable cv_ready;
            std::condition_variable cv_free;
            std::exception_ptr producer_exception;
            bool aborted = false;

            std::thread producer( [&]
            {
                try
                {
                    for ( std::size_t k = 0; k < count; ++k )
                    {
                        const int slot = static_cast<int>( k & 1 );

                        {
                            std::unique_lock<std::mutex> lock( mutex );
                            cv_free.wait( lock, [&] { return slot_free[ slot ] || aborted; } );

                            if ( aborted )
                            {
                                return;
                            }
                        }

                        const TensorBlobMetadata* meta = sorted_by_offset_[ k ];
                        const std::uint8_t* src = map_base_ + meta->offset;
                        const void* ptr;

                        if ( static_cast<std::size_t>( meta->nbytes ) <= staging_bytes )
                        {
                            readAt( static_cast<std::uint64_t>( meta->offset ),
                                staging[ slot ]->data(), static_cast<std::size_t>( meta->nbytes ) );
                            ptr = staging[ slot ]->data();
                        }
                        else
                        {
                            // Oversized blob (e.g. token embedding): skip staging and let the
                            // consumer copy straight from the mapped view (pageable H2D). Only
                            // a couple of tensors hit this; it still uses the slot for ordering.
                            ptr = src;
                        }

                        {
                            std::lock_guard<std::mutex> lock( mutex );
                            slot_meta[ slot ] = meta;
                            slot_ptr[ slot ] = ptr;
                            slot_ready[ slot ] = true;
                            slot_free[ slot ] = false;
                            cv_ready.notify_one();
                        }
                    }
                }
                catch ( ... )
                {
                    std::lock_guard<std::mutex> lock( mutex );
                    producer_exception = std::current_exception();
                    cv_ready.notify_all();
                }
            } );

            try
            {
                for ( std::size_t k = 0; k < count; ++k )
                {
                    const int slot = static_cast<int>( k & 1 );

                    std::unique_lock<std::mutex> lock( mutex );
                    cv_ready.wait( lock, [&] { return slot_ready[ slot ] || producer_exception; } );

                    if ( producer_exception )
                    {
                        std::rethrow_exception( producer_exception );
                    }

                    const TensorBlobMetadata* meta = slot_meta[ slot ];
                    const void* ptr = slot_ptr[ slot ];
                    slot_ready[ slot ] = false;
                    lock.unlock();

                    TensorMetadata tensor_meta{
                        .dtype = dtypeToTensorDataType( meta->dtype ),
                        .shape = meta->shape,
                        .total_bytes = meta->nbytes
                    };

                    TensorBlobView view( tensor_meta, ptr, static_cast<std::size_t>( meta->nbytes ) );

                    // consume() must complete its device read before returning (see the
                    // contract on streamTensorBlobs); only then is the slot safe to overwrite.
                    consume( meta->name, view );

                    lock.lock();
                    slot_free[ slot ] = true;
                    cv_free.notify_one();
                }
            }
            catch ( ... )
            {
                {
                    std::lock_guard<std::mutex> lock( mutex );
                    aborted = true;
                    cv_free.notify_all();
                }

                producer.join();
                throw;
            }

            producer.join();
        }
#endif

        /**
         * @brief Read exactly nbytes at the current position, or throw.
         *
         * @param description Names the field being read, so a truncated file reports what
         *        it was truncated in the middle of.
         */
        void readExact( void* destination, std::size_t nbytes, const std::string& description )
        {
            if ( std::fread( destination, 1, nbytes, file_.get() ) != nbytes )
            {
                throw std::runtime_error(
                    std::format( "Failed to read {} from {}", description, filepath_.string() ) );
            }
        }

        /**
         * @brief Position at an absolute byte offset.
         *
         * std::fseek takes a long, 32-bit on Win64, so a multi-gigabyte model cannot be
         * positioned in one call. Stepping in bounded chunks from the start keeps the
         * platform-specific helpers (_fseeki64 / fseeko) out of module code, matching
         * TokenSequenceLoader.
         */
        void seekToOffset( std::uint64_t offset )
        {
            if ( std::fseek( file_.get(), 0, SEEK_SET ) != 0 )
            {
                throw std::runtime_error( "Failed to rewind " + filepath_.string() );
            }

            constexpr std::uint64_t SEEK_STEP_BYTES = static_cast<std::uint64_t>( 1 ) << 30;

            while ( offset > 0 )
            {
                const long step = static_cast<long>( std::min( offset, SEEK_STEP_BYTES ) );

                if ( std::fseek( file_.get(), step, SEEK_CUR ) != 0 )
                {
                    throw std::runtime_error(
                        std::format( "Failed to seek to offset in {}", filepath_.string() ) );
                }

                offset -= static_cast<std::uint64_t>( step );
            }
        }

        /**
         * @brief Sniff the container without consuming it.
         *
         * A MILA file opens with the magic; a safetensors file opens with a u64 header
         * length, whose first four bytes cannot collide with it because a header that
         * large is rejected below. Leaves the stream positioned at zero either way.
         */
        bool isMilaContainer()
        {
            std::uint32_t magic = 0;

            readExact( &magic, sizeof( magic ), "container magic" );
            seekToOffset( 0 );

            return magic == MAGIC;
        }

        /**
         * @brief Parse a safetensors header into the same index the MILA path fills.
         *
         * Offsets in the container are relative to the start of the data region; they are
         * rebased to absolute file offsets here so that every consumer downstream --
         * buildOffsetOrder, streamTensorBlobs, the staging producer -- is indifferent to
         * which container was opened.
         *
         * The Mila architecture config rides in __metadata__ as a JSON string. A file
         * without it still reads: its tensors are inspectable, and a model factory that
         * needs the architecture fails its own validation on the empty metadata.
         */
        void readSafeTensorsHeader()
        {
            std::uint64_t header_length = 0;

            readExact( &header_length, sizeof( header_length ), "safetensors header length" );

            if ( header_length == 0 || header_length > MAX_SAFETENSORS_HEADER_BYTES )
            {
                throw std::runtime_error(
                    std::format( "Invalid file format: not a MILA file, and safetensors header "
                        "length {} is out of range", header_length ) );
            }

            std::string header_text( static_cast<std::size_t>( header_length ), '\0' );
            readExact( header_text.data(), static_cast<std::size_t>( header_length ), "safetensors header" );

            const std::uint64_t data_start = sizeof( std::uint64_t ) + header_length;
            const std::uint64_t file_size = static_cast<std::uint64_t>( std::filesystem::file_size( filepath_ ) );

            header_only_ = ( file_size == data_start );

            nlohmann::json header = nlohmann::json::parse( header_text, nullptr, false );

            if ( header.is_discarded() || !header.is_object() )
            {
                throw std::runtime_error( "Malformed safetensors header: not a JSON object" );
            }

            for ( const auto& item : header.items() )
            {
                const std::string& name = item.key();

                if ( name == "__metadata__" )
                {
                    readSafeTensorsMetadata( item.value() );
                    continue;
                }

                const nlohmann::json& record = item.value();

                if ( !record.is_object() || !record.contains( "dtype" )
                    || !record.contains( "shape" ) || !record.contains( "data_offsets" ) )
                {
                    throw std::runtime_error(
                        std::format( "Malformed safetensors entry for '{}'", name ) );
                }

                const nlohmann::json& dims = record[ "shape" ];
                const nlohmann::json& offsets = record[ "data_offsets" ];

                if ( !dims.is_array() || dims.size() > TensorShape::MaxRank )
                {
                    throw std::runtime_error(
                        std::format( "Invalid tensor dimensionality for '{}'", name ) );
                }

                if ( !offsets.is_array() || offsets.size() != 2 )
                {
                    throw std::runtime_error(
                        std::format( "Invalid data_offsets for '{}'", name ) );
                }

                TensorBlobMetadata meta;
                meta.name = name;
                meta.dtype = tensorDataTypeToWireCode(
                    fromSafeTensorsDataTypeName( record[ "dtype" ].get<std::string>() ) );

                meta.shape.ndim = static_cast<std::uint8_t>( dims.size() );

                for ( std::size_t d = 0; d < dims.size(); ++d )
                {
                    meta.shape[ d ] = dims[ d ].get<std::int64_t>();
                }

                const std::uint64_t begin = offsets[ 0 ].get<std::uint64_t>();
                const std::uint64_t end = offsets[ 1 ].get<std::uint64_t>();

                if ( end < begin )
                {
                    throw std::runtime_error(
                        std::format( "Inverted data_offsets for '{}'", name ) );
                }

                meta.offset = data_start + begin;
                meta.nbytes = end - begin;

                if ( !header_only_ && meta.offset + meta.nbytes > file_size )
                {
                    throw std::runtime_error(
                        std::format( "Tensor '{}' extends past end of file", name ) );
                }

                tensor_index_[ meta.name ] = std::move( meta );
            }

            num_tensors_ = static_cast<std::uint32_t>( tensor_index_.size() );

            if ( num_tensors_ == 0 )
            {
                throw std::runtime_error( "safetensors file declares no tensors" );
            }
        }

        void readSafeTensorsMetadata( const nlohmann::json& metadata )
        {
            if ( !metadata.is_object() )
            {
                return;
            }

            if ( metadata.contains( kMilaQuantizationMetadataKey ) )
            {
                const nlohmann::json& quantization = metadata[ kMilaQuantizationMetadataKey ];

                if ( quantization.is_string() )
                {
                    std::string value = quantization.get<std::string>();

                    // The writer records "none" for an unquantized export; normalize it to
                    // empty so every caller has one test for "quantize on load".
                    weight_quantization_ = ( value == "none" ) ? std::string{} : std::move( value );
                }
            }

            if ( !metadata.contains( kMilaConfigMetadataKey ) )
            {
                return;
            }

            const nlohmann::json& config = metadata[ kMilaConfigMetadataKey ];

            if ( !config.is_string() )
            {
                throw std::runtime_error(
                    std::format( "safetensors __metadata__['{}'] is not a string",
                        kMilaConfigMetadataKey ) );
            }

            parseMetadataJSON( config.get<std::string>() );
        }

        void readHeader()
        {
            std::uint32_t magic, version, num_tensors;

            readExact( &magic, sizeof( magic ), "binary header magic" );
            readExact( &version, sizeof( version ), "binary header version" );
            readExact( &num_tensors, sizeof( num_tensors ), "binary header tensor count" );

            if ( magic != MAGIC )
            {
                throw std::runtime_error(
                    std::format( "Invalid file format: wrong magic number (expected 0x{:X}, got 0x{:X})",
                        MAGIC, magic ) );
            }

            if ( version != VERSION )
            {
                throw std::runtime_error( std::format( "Unsupported file version: {}", version ) );
            }

            num_tensors_ = num_tensors;
        }

        void readMetadata()
        {
            std::uint32_t metadata_size;
            readExact( &metadata_size, sizeof( metadata_size ), "metadata size" );

            if ( metadata_size == 0 )
            {
                throw std::runtime_error( "Failed to read metadata size" );
            }

            std::string json_str( metadata_size, '\0' );
            readExact( json_str.data(), metadata_size, "metadata JSON" );

            parseMetadataJSON( json_str );
        }

        void parseMetadataJSON( const std::string& json )
        {
            // Kept whole for a family whose settings the fields below cannot carry. Not refused when it does not parse:
            // the fields below never needed it to, and a family reading its own keys refuses the ones it misses.
            model_settings_ = nlohmann::json::parse( json, nullptr, false );

            if ( model_settings_.is_discarded() || !model_settings_.is_object() )
            {
                model_settings_ = nlohmann::json::object();
            }

            metadata_.settings = model_settings_;

            auto extract_string = [&]( const std::string& key ) -> std::string
            {
                auto pos = json.find( "\"" + key + "\"" );
                if ( pos == std::string::npos ) return "";

                auto value_start = json.find( ":", pos ) + 1;
                auto quote_start = json.find( "\"", value_start );
                if ( quote_start == std::string::npos ) return "";

                auto quote_end = json.find( "\"", quote_start + 1 );
                if ( quote_end == std::string::npos ) return "";

                return json.substr( quote_start + 1, quote_end - quote_start - 1 );
            };

            auto extract_int = [&]( const std::string& key ) -> std::uint32_t
            {
                auto pos = json.find( "\"" + key + "\"" );
                if ( pos == std::string::npos ) return 0;

                auto value_start = json.find( ":", pos ) + 1;
                auto comma_or_brace = json.find_first_of( ",}", value_start );
                if ( comma_or_brace == std::string::npos ) return 0;

                std::string value_str = json.substr( value_start, comma_or_brace - value_start );
                value_str.erase( 0, value_str.find_first_not_of( " \t\n\r" ) );
                value_str.erase( value_str.find_last_not_of( " \t\n\r" ) + 1 );

                try { return std::stoul( value_str ); }
                catch ( ... ) { return 0; }
            };

            auto extract_bool = [&]( const std::string& key ) -> bool
            {
                auto pos = json.find( "\"" + key + "\"" );
                if ( pos == std::string::npos ) return false;

                auto true_pos = json.find( "true", pos );
                auto false_pos = json.find( "false", pos );

                return (true_pos != std::string::npos) &&
                    (false_pos == std::string::npos || true_pos < false_pos);
            };

            auto extract_float = [&]( const std::string& key ) -> float
            {
                auto pos = json.find( "\"" + key + "\"" );
                if ( pos == std::string::npos ) return 0.0f;

                auto value_start = json.find( ":", pos ) + 1;
                auto comma_or_brace = json.find_first_of( ",}", value_start );
                if ( comma_or_brace == std::string::npos ) return 0.0f;

                std::string value_str = json.substr( value_start, comma_or_brace - value_start );
                value_str.erase( 0, value_str.find_first_not_of( " \t\n\r" ) );
                value_str.erase( value_str.find_last_not_of( " \t\n\r" ) + 1 );

                try { return std::stof( value_str ); }
                catch ( ... ) { return 0.0f; }
            };

            metadata_.architecture        = extract_string( "architecture" );
            metadata_.model_name          = extract_string( "model_name" );
            metadata_.vocab_size          = extract_int( "vocab_size" );
            metadata_.max_seq_length      = extract_int( "max_seq_length" );
            metadata_.embedding_dim       = extract_int( "embedding_dim" );
            metadata_.num_layers          = extract_int( "num_layers" );
            metadata_.num_heads           = extract_int( "num_heads" );
            metadata_.num_kv_heads        = extract_int( "num_kv_heads" );
            metadata_.head_dim            = extract_int( "head_dim" );
            metadata_.hidden_dim          = extract_int( "hidden_dim" );
            metadata_.use_bias            = extract_bool( "use_bias" );
            metadata_.tie_word_embeddings = extract_bool( "tie_word_embeddings" );
            metadata_.activation          = extract_string( "activation" );
            metadata_.norm_type           = extract_string( "norm_type" );
            metadata_.attention_type      = extract_string( "attention_type" );
            metadata_.positional_encoding = extract_string( "positional_encoding" );
            metadata_.rope_theta          = extract_float( "rope_theta" );
            metadata_.norm_epsilon        = extract_float( "norm_epsilon" );

            metadata_.rope_scaling                 = extract_string( "rope_scaling" );
            metadata_.rope_scaling_factor          = extract_float( "rope_scaling_factor" );
            metadata_.rope_low_frequency_factor    = extract_float( "rope_low_frequency_factor" );
            metadata_.rope_high_frequency_factor   = extract_float( "rope_high_frequency_factor" );
            metadata_.rope_original_context_length = extract_int( "rope_original_context_length" );

            metadata_.global_head_dim         = extract_int( "global_head_dim" );
            metadata_.num_global_kv_heads     = extract_int( "num_global_kv_heads" );
            metadata_.key_equals_value        = extract_bool( "key_equals_value" );
            metadata_.window                  = extract_int( "window" );
            metadata_.sliding_window_pattern  = extract_int( "sliding_window_pattern" );
            metadata_.global_rotary_dim       = extract_int( "global_rotary_dim" );
            metadata_.rope_theta_local        = extract_float( "rope_theta_local" );
            metadata_.rope_theta_global       = extract_float( "rope_theta_global" );
            metadata_.final_logit_softcapping = extract_float( "final_logit_softcapping" );

            metadata_.num_experts             = extract_int( "num_experts" );
            metadata_.top_k_experts           = extract_int( "top_k_experts" );
            metadata_.expert_hidden_dim       = extract_int( "expert_hidden_dim" );

            metadata_.attention_output_gate   = extract_bool( "attention_output_gate" );
            metadata_.full_attention_interval = extract_int( "full_attention_interval" );
            metadata_.partial_rotary_factor   = extract_float( "partial_rotary_factor" );
            metadata_.linear_num_key_heads    = extract_int( "linear_num_key_heads" );
            metadata_.linear_num_value_heads  = extract_int( "linear_num_value_heads" );
            metadata_.linear_head_dim         = extract_int( "linear_head_dim" );
            metadata_.linear_conv_kernel_dim  = extract_int( "linear_conv_kernel_dim" );
        }

        void readTensorIndex()
        {
            for ( std::uint32_t i = 0; i < num_tensors_; ++i )
            {
                TensorBlobMetadata meta;

                std::uint32_t name_length;
                readExact( &name_length, sizeof( name_length ),
                    std::format( "tensor name length at index {}", i ) );

                if ( name_length == 0 || name_length > 1024 )
                {
                    throw std::runtime_error(
                        std::format( "Invalid tensor name length at index {}", i ) );
                }

                meta.name.resize( name_length );
                readExact( meta.name.data(), name_length,
                    std::format( "tensor name at index {}", i ) );

                readExact( &meta.dtype, sizeof( meta.dtype ),
                    std::format( "dtype of '{}'", meta.name ) );

                std::uint32_t ndim;
                readExact( &ndim, sizeof( ndim ), std::format( "rank of '{}'", meta.name ) );

                if ( ndim > TensorShape::MaxRank )
                {
                    throw std::runtime_error(
                        std::format( "Invalid tensor dimensionality for '{}'", meta.name ) );
                }

                meta.shape.ndim = static_cast<std::uint8_t>( ndim );

                for ( std::uint32_t d = 0; d < ndim; ++d )
                {
                    std::uint32_t dim32;
                    readExact( &dim32, sizeof( dim32 ),
                        std::format( "extent {} of '{}'", d, meta.name ) );
                    meta.shape[ d ] = static_cast<std::int64_t>( dim32 );
                }

                readExact( &meta.offset, sizeof( meta.offset ),
                    std::format( "offset of '{}'", meta.name ) );
                readExact( &meta.nbytes, sizeof( meta.nbytes ),
                    std::format( "byte count of '{}'", meta.name ) );

                tensor_index_[ meta.name ] = meta;
            }
        }
    };
}
