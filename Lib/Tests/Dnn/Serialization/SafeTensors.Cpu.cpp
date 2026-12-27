/**
 * @file SafeTensors.Cpu.cpp
 * @brief safetensors writer/reader round trip, and a regression guard on the MILA path.
 *
 * WeightsReader now accepts two containers, sniffed by the leading magic. The
 * risk that carries is not that the new path is wrong -- a wrong new path fails loudly
 * on its own tests -- but that adding it quietly breaks reading of the .bin files
 * already on disk, which no test covered because every one of them needs a converted
 * model this suite does not have.
 *
 * So this file writes both containers itself. The MILA case is built byte by byte from
 * the format definition rather than from a fixture, which pins the legacy path against
 * a written specification instead of against whatever a converter happened to emit.
 *
 * CPU device, so this rides the MILA_ENABLE_CUDA=OFF CI gate.
 */

#include <gtest/gtest.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <format>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

import Mila;
import nlohmann.json;

namespace Mila::Tests::Dnn::Serialization
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Serialization;

    namespace
    {
        /**
         * @brief Unique scratch path per test, removed on destruction.
         */
        class ScratchFile
        {
        public:

            explicit ScratchFile( const std::string& stem )
            {
                path_ = std::filesystem::temp_directory_path()
                    / std::format( "mila_safetensors_{}_{}.bin", stem, counter_++ );
            }

            ~ScratchFile()
            {
                std::error_code ignored;
                std::filesystem::remove( path_, ignored );
            }

            const std::filesystem::path& path() const { return path_; }

        private:

            std::filesystem::path path_;
            static inline int counter_ = 0;
        };

        using FilePointer = std::unique_ptr<std::FILE, int( * )( std::FILE* )>;

        FilePointer openFile( const std::filesystem::path& path, const char* mode )
        {
            return FilePointer( std::fopen( path.string().c_str(), mode ), &std::fclose );
        }

        /**
         * @brief Write a minimal MILA-format file from the format definition.
         *
         * Deliberately hand-rolled rather than produced by the writer under test: the
         * point is to assert that the legacy path still reads bytes laid out the way
         * MilaWeightWriter lays them out.
         *
         * C stdio rather than fstream throughout this file -- MSVC C++23 raises C2079 on
         * basic_istream::sentry when stream I/O meets `import Mila;` in a .cpp.
         */
        void writeMilaFormatFile( const std::filesystem::path& path,
            const std::string& metadata_json,
            const std::string& tensor_name,
            const std::vector<float>& values )
        {
            FilePointer file = openFile( path, "wb" );
            ASSERT_NE( file.get(), nullptr );

            const uint32_t magic = 0x4D494C41;
            const uint32_t version = 1;
            const uint32_t num_tensors = 1;

            std::fwrite( &magic, sizeof( magic ), 1, file.get() );
            std::fwrite( &version, sizeof( version ), 1, file.get() );
            std::fwrite( &num_tensors, sizeof( num_tensors ), 1, file.get() );

            const uint32_t metadata_size = static_cast<uint32_t>( metadata_json.size() );
            std::fwrite( &metadata_size, sizeof( metadata_size ), 1, file.get() );
            std::fwrite( metadata_json.data(), 1, metadata_json.size(), file.get() );

            const uint32_t name_length = static_cast<uint32_t>( tensor_name.size() );
            const uint32_t dtype_code = 0;  // float32
            const uint32_t ndim = 2;
            const uint32_t dim0 = 2;
            const uint32_t dim1 = static_cast<uint32_t>( values.size() / 2 );

            const long index_start = std::ftell( file.get() );
            const uint64_t index_size = 4 + name_length + 4 + 4 + 4 * ndim + 8 + 8;
            const uint64_t data_offset = static_cast<uint64_t>( index_start ) + index_size;
            const uint64_t nbytes = values.size() * sizeof( float );

            std::fwrite( &name_length, sizeof( name_length ), 1, file.get() );
            std::fwrite( tensor_name.data(), 1, tensor_name.size(), file.get() );
            std::fwrite( &dtype_code, sizeof( dtype_code ), 1, file.get() );
            std::fwrite( &ndim, sizeof( ndim ), 1, file.get() );
            std::fwrite( &dim0, sizeof( dim0 ), 1, file.get() );
            std::fwrite( &dim1, sizeof( dim1 ), 1, file.get() );
            std::fwrite( &data_offset, sizeof( data_offset ), 1, file.get() );
            std::fwrite( &nbytes, sizeof( nbytes ), 1, file.get() );

            ASSERT_EQ( static_cast<uint64_t>( std::ftell( file.get() ) ), data_offset );

            std::fwrite( values.data(), 1, static_cast<size_t>( nbytes ), file.get() );
        }
    }

    // ================================================================
    // safetensors container round trip
    // ================================================================

    TEST( SafeTensors, RoundTripsTensorsOfMixedDataTypes )
    {
        ScratchFile scratch( "mixed" );

        const std::vector<float> weights{ 1.0f, -2.5f, 3.25f, 4.75f, -5.5f, 6.0f };
        const std::vector<uint8_t> packed{ 0x0F, 0xA3, 0x71, 0xC2 };
        const std::vector<int32_t> counts{ 7, -11, 13 };

        {
            SafeTensorsWriter writer( scratch.path() );

            writer.declareTensor( "block.weight", TensorDataType::FP32, shape_t{ 2, 3 } );
            writer.declareTensor( "block.weight.packed", TensorDataType::UINT8, shape_t{ 4 } );
            writer.declareTensor( "block.counts", TensorDataType::INT32, shape_t{ 3 } );

            EXPECT_EQ( writer.getTensorCount(), 3u );

            writer.beginData();
            writer.writeTensorData( "block.weight", weights.data(), weights.size() * sizeof( float ) );
            writer.writeTensorData( "block.weight.packed", packed.data(), packed.size() );
            writer.writeTensorData( "block.counts", counts.data(), counts.size() * sizeof( int32_t ) );
            writer.close();
        }

        WeightsReader reader( scratch.path() );

        EXPECT_TRUE( reader.hasTensor( "block.weight" ) );
        EXPECT_TRUE( reader.hasTensor( "block.weight.packed" ) );
        EXPECT_TRUE( reader.hasTensor( "block.counts" ) );
        EXPECT_EQ( reader.getTensorNames().size(), 3u );

        auto weight_blob = reader.readTensorBlob<Compute::CpuMemoryResource>( "block.weight" );
        const auto& weight_meta = weight_blob.getMetadata();

        EXPECT_EQ( weight_meta.dtype, TensorDataType::FP32 );
        ASSERT_EQ( weight_meta.shape.ndim, 2 );
        EXPECT_EQ( weight_meta.shape[ 0 ], 2 );
        EXPECT_EQ( weight_meta.shape[ 1 ], 3 );
        ASSERT_EQ( weight_blob.sizeBytes(), weights.size() * sizeof( float ) );
        EXPECT_EQ( std::memcmp( weight_blob.data(), weights.data(), weight_blob.sizeBytes() ), 0 );

        auto packed_blob = reader.readTensorBlob<Compute::CpuMemoryResource>( "block.weight.packed" );

        EXPECT_EQ( packed_blob.getMetadata().dtype, TensorDataType::UINT8 );
        ASSERT_EQ( packed_blob.sizeBytes(), packed.size() );
        EXPECT_EQ( std::memcmp( packed_blob.data(), packed.data(), packed_blob.sizeBytes() ), 0 );

        auto counts_blob = reader.readTensorBlob<Compute::CpuMemoryResource>( "block.counts" );

        EXPECT_EQ( counts_blob.getMetadata().dtype, TensorDataType::INT32 );
        ASSERT_EQ( counts_blob.sizeBytes(), counts.size() * sizeof( int32_t ) );
        EXPECT_EQ( std::memcmp( counts_blob.data(), counts.data(), counts_blob.sizeBytes() ), 0 );
    }

    // Rows of a mapped tensor asked for all at once read as they were written: the first and the last, one that crosses
    // a page, one asked for twice, out of order, and beside an empty range. An empty list asks for nothing.
    TEST( SafeTensors, PrefetchedRowsOfAMappedTensorReadAsWritten )
    {
        ScratchFile scratch( "prefetch" );

        constexpr std::size_t kRowBytes = 100;
        constexpr std::size_t kRows = 5000;
        std::vector<std::uint8_t> table( kRowBytes * kRows );

        for ( std::size_t i = 0; i < table.size(); ++i )
            table[ i ] = static_cast<std::uint8_t>( ( i * 131 + ( i >> 8 ) ) & 0xFF );

        {
            SafeTensorsWriter writer( scratch.path() );
            writer.declareTensor( "table", TensorDataType::UINT8,
                shape_t{ static_cast<dim_t>( kRows ), static_cast<dim_t>( kRowBytes ) } );
            writer.beginData();
            writer.writeTensorData( "table", table.data(), table.size() );
            writer.close();
        }

        WeightsReader reader( scratch.path() );
        const std::span<const std::byte> mapped = reader.mappedTensorBytes( "table" );
        ASSERT_EQ( mapped.size(), table.size() );

        const std::vector<std::size_t> rows{ kRows - 1, 0, 40, 163, 40, 2500 };
        std::vector<std::span<const std::byte>> ranges{ mapped.subspan( 0, 0 ) };

        for ( const std::size_t row : rows )
            ranges.push_back( mapped.subspan( row * kRowBytes, kRowBytes ) );

        prefetchMappedRanges( {} );
        prefetchMappedRanges( ranges );

        for ( std::size_t i = 0; i < rows.size(); ++i )
        {
            EXPECT_EQ( std::memcmp( ranges[ i + 1 ].data(), table.data() + rows[ i ] * kRowBytes, kRowBytes ), 0 )
                << "row " << rows[ i ];
        }
    }

    // Sizes chosen against 4 KiB and 16 KiB pages: tensors that share a page, one that crosses two boundaries, one
    // larger than every other, and a last one that ends the file part way through a page. On a Mac the stream reads
    // whole pages into a staging buffer, so each must still come out as exactly its own bytes.
    TEST( SafeTensors, StreamsEveryTensorAsWrittenInFileOrder )
    {
        ScratchFile scratch( "stream" );

        const std::vector<std::pair<std::string, std::size_t>> layout{
            { "a.one_byte", 1 },
            { "b.across_pages", 2 * 16384 + 3 },
            { "c.small", 5 },
            { "d.largest", 5 * 16384 + 4097 },
            { "e.page_exactly", 16384 },
            { "f.ends_the_file", 7001 } };

        std::vector<std::vector<std::uint8_t>> contents;

        for ( std::size_t t = 0; t < layout.size(); ++t )
        {
            std::vector<std::uint8_t> bytes( layout[ t ].second );

            for ( std::size_t i = 0; i < bytes.size(); ++i )
            {
                bytes[ i ] = static_cast<std::uint8_t>( ( i * 131 + t * 17 + ( i >> 8 ) ) & 0xFF );
            }

            contents.push_back( std::move( bytes ) );
        }

        {
            SafeTensorsWriter writer( scratch.path() );

            for ( const auto& [name, bytes] : layout )
            {
                writer.declareTensor( name, TensorDataType::UINT8, shape_t{ static_cast<std::int64_t>( bytes ) } );
            }

            writer.beginData();

            for ( std::size_t t = 0; t < layout.size(); ++t )
            {
                writer.writeTensorData( layout[ t ].first, contents[ t ].data(), contents[ t ].size() );
            }

            writer.close();
        }

        WeightsReader reader( scratch.path() );

        std::vector<std::string> names;
        std::vector<std::vector<std::uint8_t>> streamed;

        reader.streamTensorBlobs<Compute::CpuMemoryResource>(
            [&]( const std::string& name, const ITensorBlob& blob )
            {
                // The blob is valid only until this returns, so its bytes are kept here.
                const auto* first = static_cast<const std::uint8_t*>( blob.data() );

                names.push_back( name );
                streamed.emplace_back( first, first + blob.sizeBytes() );
            } );

        ASSERT_EQ( names.size(), layout.size() );

        for ( std::size_t t = 0; t < layout.size(); ++t )
        {
            EXPECT_EQ( names[ t ], layout[ t ].first );
            EXPECT_EQ( streamed[ t ], contents[ t ] ) << layout[ t ].first;

            auto read = reader.readTensorBlob<Compute::CpuMemoryResource>( layout[ t ].first );
            const auto* first = static_cast<const std::uint8_t*>( read.data() );

            EXPECT_EQ( std::vector<std::uint8_t>( first, first + read.sizeBytes() ), contents[ t ] ) << layout[ t ].first;
        }
    }

    TEST( SafeTensors, CarriesMilaConfigThroughMetadata )
    {
        ScratchFile scratch( "config" );

        const std::vector<float> values{ 1.0f, 2.0f };
        const std::string config =
            R"({"architecture":"llama","model_name":"tiny","vocab_size":128,)"
            R"("embedding_dim":64,"num_layers":2,"num_heads":4,"num_kv_heads":2,)"
            R"("rope_theta":10000.0,"tie_word_embeddings":true})";

        {
            SafeTensorsWriter writer( scratch.path() );
            writer.declareTensor( "w", TensorDataType::FP32, shape_t{ 2 } );
            writer.setMetadata( kMilaConfigMetadataKey, config );
            writer.beginData();
            writer.writeTensorData( "w", values.data(), values.size() * sizeof( float ) );
            writer.close();
        }

        WeightsReader reader( scratch.path() );
        const auto& metadata = reader.getWeightsMetadata();

        EXPECT_EQ( metadata.architecture, "llama" );
        EXPECT_EQ( metadata.model_name, "tiny" );
        EXPECT_EQ( metadata.vocab_size, 128u );
        EXPECT_EQ( metadata.embedding_dim, 64u );
        EXPECT_EQ( metadata.num_layers, 2u );
        EXPECT_EQ( metadata.num_heads, 4u );
        EXPECT_EQ( metadata.num_kv_heads, 2u );
        EXPECT_TRUE( metadata.tie_word_embeddings );
        EXPECT_FLOAT_EQ( metadata.rope_theta, 10000.0f );
    }

    TEST( SafeTensors, ReadsAFileThatCarriesNoMilaConfig )
    {
        ScratchFile scratch( "foreign" );

        const std::vector<float> values{ 3.0f, 4.0f };

        {
            SafeTensorsWriter writer( scratch.path() );
            writer.declareTensor( "w", TensorDataType::FP32, shape_t{ 2 } );
            writer.beginData();
            writer.writeTensorData( "w", values.data(), values.size() * sizeof( float ) );
            writer.close();
        }

        // A foreign safetensors file is still readable as tensors; only the architecture
        // metadata is absent, which a model factory rejects on its own terms.
        WeightsReader reader( scratch.path() );

        EXPECT_TRUE( reader.hasTensor( "w" ) );
        EXPECT_TRUE( reader.getWeightsMetadata().architecture.empty() );
    }

    TEST( SafeTensors, MetadataSurvivesAFullWriteReadCycle )
    {
        ScratchFile scratch( "metadata_cycle" );

        // Every field the parser extracts, with distinct values so a field crossing into
        // its neighbour is visible rather than masked by a shared default.
        WeightsMetadata original;
        original.architecture = "gemma";
        original.model_name = "gemma-4-12b";
        original.vocab_size = 262144;
        original.max_seq_length = 131072;
        original.embedding_dim = 3840;
        original.num_layers = 48;
        original.num_heads = 16;
        original.num_kv_heads = 8;
        original.head_dim = 256;
        original.hidden_dim = 15360;
        original.use_bias = false;
        original.tie_word_embeddings = true;
        original.activation = "gelu";
        original.norm_type = "rmsnorm";
        original.attention_type = "gqa";
        original.positional_encoding = "rope";
        original.rope_theta = 1000000.0f;
        original.norm_epsilon = 1e-6f;
        original.global_head_dim = 256;
        original.num_global_kv_heads = 4;
        original.key_equals_value = true;
        original.window = 1024;
        original.sliding_window_pattern = 6;
        original.global_rotary_dim = 128;
        original.rope_theta_local = 10000.0f;
        original.rope_theta_global = 1000000.0f;
        original.final_logit_softcapping = 30.0f;

        const std::vector<float> values{ 1.0f };

        {
            SafeTensorsWriter writer( scratch.path() );
            writer.declareTensor( "w", TensorDataType::FP32, shape_t{ 1 } );
            writer.setMetadata( kMilaConfigMetadataKey, toMetadataJSON( original ) );
            writer.beginData();
            writer.writeTensorData( "w", values.data(), sizeof( float ) );
            writer.close();
        }

        WeightsReader reader( scratch.path() );
        const auto& restored = reader.getWeightsMetadata();

        EXPECT_EQ( restored.architecture, original.architecture );
        EXPECT_EQ( restored.model_name, original.model_name );
        EXPECT_EQ( restored.vocab_size, original.vocab_size );
        EXPECT_EQ( restored.max_seq_length, original.max_seq_length );
        EXPECT_EQ( restored.embedding_dim, original.embedding_dim );
        EXPECT_EQ( restored.num_layers, original.num_layers );
        EXPECT_EQ( restored.num_heads, original.num_heads );
        EXPECT_EQ( restored.num_kv_heads, original.num_kv_heads );
        EXPECT_EQ( restored.head_dim, original.head_dim );
        EXPECT_EQ( restored.hidden_dim, original.hidden_dim );
        EXPECT_EQ( restored.use_bias, original.use_bias );
        EXPECT_EQ( restored.tie_word_embeddings, original.tie_word_embeddings );
        EXPECT_EQ( restored.activation, original.activation );
        EXPECT_EQ( restored.norm_type, original.norm_type );
        EXPECT_EQ( restored.attention_type, original.attention_type );
        EXPECT_EQ( restored.positional_encoding, original.positional_encoding );
        EXPECT_FLOAT_EQ( restored.rope_theta, original.rope_theta );
        EXPECT_FLOAT_EQ( restored.norm_epsilon, original.norm_epsilon );
        EXPECT_EQ( restored.global_head_dim, original.global_head_dim );
        EXPECT_EQ( restored.num_global_kv_heads, original.num_global_kv_heads );
        EXPECT_EQ( restored.key_equals_value, original.key_equals_value );
        EXPECT_EQ( restored.window, original.window );
        EXPECT_EQ( restored.sliding_window_pattern, original.sliding_window_pattern );
        EXPECT_EQ( restored.global_rotary_dim, original.global_rotary_dim );
        EXPECT_FLOAT_EQ( restored.rope_theta_local, original.rope_theta_local );
        EXPECT_FLOAT_EQ( restored.rope_theta_global, original.rope_theta_global );
        EXPECT_FLOAT_EQ( restored.final_logit_softcapping, original.final_logit_softcapping );
    }

    // A save writes back the metadata a load read: a family's own keys, which WeightsMetadata has no field for, are
    // carried through, and a declared field is written from its value.
    TEST( SafeTensors, AFamilysOwnSettingsSurviveARewrite )
    {
        ScratchFile first( "own_settings_first" );
        ScratchFile second( "own_settings_second" );

        const std::vector<float> values{ 1.0f };

        const auto write = [&]( const std::filesystem::path& path, const std::string& config )
        {
            SafeTensorsWriter writer( path );
            writer.declareTensor( "w", TensorDataType::FP32, shape_t{ 1 } );
            writer.setMetadata( kMilaConfigMetadataKey, config );
            writer.beginData();
            writer.writeTensorData( "w", values.data(), sizeof( float ) );
            writer.close();
        };

        write( first.path(), R"({"architecture":"qwen4","num_layers":40,"mixture_of_experts":true,"layer_kinds":"a,b"})" );

        WeightsMetadata read = WeightsReader( first.path() ).getWeightsMetadata();
        read.model_name = "renamed";

        write( second.path(), toMetadataJSON( read ) );

        WeightsReader reader( second.path() );
        const nlohmann::json& settings = reader.getModelSettings();

        ASSERT_TRUE( settings.contains( "mixture_of_experts" ) );
        EXPECT_EQ( settings[ "mixture_of_experts" ], true );
        ASSERT_TRUE( settings.contains( "layer_kinds" ) );
        EXPECT_EQ( settings[ "layer_kinds" ], "a,b" );
        EXPECT_EQ( reader.getWeightsMetadata().num_layers, 40u );
        EXPECT_EQ( reader.getWeightsMetadata().model_name, "renamed" );
    }

    TEST( SafeTensors, SurfacesTheDeclaredWeightQuantization )
    {
        ScratchFile scratch( "quantization" );

        const std::vector<float> values{ 1.0f };

        {
            SafeTensorsWriter writer( scratch.path() );
            writer.declareTensor( "w", TensorDataType::FP32, shape_t{ 1 } );
            writer.setMetadata( kMilaQuantizationMetadataKey, "per_group_fp4_128" );
            writer.beginData();
            writer.writeTensorData( "w", values.data(), sizeof( float ) );
            writer.close();
        }

        WeightsReader reader( scratch.path() );

        EXPECT_EQ( reader.getWeightQuantization(), "per_group_fp4_128" );
    }

    TEST( SafeTensors, TreatsAnUnquantizedDeclarationAsAbsent )
    {
        ScratchFile declared( "quant_none" );
        ScratchFile omitted( "quant_absent" );

        const std::vector<float> values{ 1.0f };

        for ( const auto* scratch : { &declared, &omitted } )
        {
            SafeTensorsWriter writer( scratch->path() );
            writer.declareTensor( "w", TensorDataType::FP32, shape_t{ 1 } );

            if ( scratch == &declared )
            {
                writer.setMetadata( kMilaQuantizationMetadataKey, "none" );
            }

            writer.beginData();
            writer.writeTensorData( "w", values.data(), sizeof( float ) );
            writer.close();
        }

        // "none" and an absent key must be indistinguishable, so every caller has a single
        // test for "quantize on load" rather than two.
        EXPECT_TRUE( WeightsReader( declared.path() ).getWeightQuantization().empty() );
        EXPECT_TRUE( WeightsReader( omitted.path() ).getWeightQuantization().empty() );
    }

    TEST( SafeTensors, LegacyMilaContainerDeclaresNoQuantization )
    {
        ScratchFile scratch( "legacy_quant" );

        const std::vector<float> values{ 1.0f, 2.0f };
        writeMilaFormatFile( scratch.path(), R"({"architecture":"gpt2"})", "w", values );

        // Every .bin on disk is a full-precision source; the load path must keep
        // quantizing them on load exactly as before.
        EXPECT_TRUE( WeightsReader( scratch.path() ).getWeightQuantization().empty() );
    }

    // ================================================================
    // Writer contract
    // ================================================================

    TEST( SafeTensors, RejectsOutOfOrderBodyWrites )
    {
        ScratchFile scratch( "order" );

        const std::vector<float> a{ 1.0f };
        const std::vector<float> b{ 2.0f };

        SafeTensorsWriter writer( scratch.path() );
        writer.declareTensor( "first", TensorDataType::FP32, shape_t{ 1 } );
        writer.declareTensor( "second", TensorDataType::FP32, shape_t{ 1 } );
        writer.beginData();

        // Out of order would tile the data region against the wrong index entries.
        EXPECT_THROW(
            writer.writeTensorData( "second", b.data(), sizeof( float ) ),
            std::runtime_error );
    }

    TEST( SafeTensors, RejectsBodySizeMismatch )
    {
        ScratchFile scratch( "size" );

        const std::vector<float> values{ 1.0f, 2.0f, 3.0f };

        SafeTensorsWriter writer( scratch.path() );
        writer.declareTensor( "w", TensorDataType::FP32, shape_t{ 2 } );
        writer.beginData();

        EXPECT_THROW(
            writer.writeTensorData( "w", values.data(), 3 * sizeof( float ) ),
            std::runtime_error );
    }

    TEST( SafeTensors, RejectsDuplicateTensorNames )
    {
        ScratchFile scratch( "duplicate" );

        SafeTensorsWriter writer( scratch.path() );
        writer.declareTensor( "w", TensorDataType::FP32, shape_t{ 1 } );

        EXPECT_THROW(
            writer.declareTensor( "w", TensorDataType::FP32, shape_t{ 1 } ),
            std::runtime_error );
    }

    TEST( SafeTensors, RejectsDeclarationAfterHeaderIsWritten )
    {
        ScratchFile scratch( "late" );

        SafeTensorsWriter writer( scratch.path() );
        writer.declareTensor( "w", TensorDataType::FP32, shape_t{ 1 } );
        writer.beginData();

        EXPECT_THROW(
            writer.declareTensor( "late", TensorDataType::FP32, shape_t{ 1 } ),
            std::runtime_error );
    }

    TEST( SafeTensors, CloseRefusesWhenADeclaredTensorWasNeverWritten )
    {
        ScratchFile scratch( "incomplete" );

        const std::vector<float> a{ 1.0f };

        SafeTensorsWriter writer( scratch.path() );
        writer.declareTensor( "first", TensorDataType::FP32, shape_t{ 1 } );
        writer.declareTensor( "second", TensorDataType::FP32, shape_t{ 1 } );
        writer.beginData();
        writer.writeTensorData( "first", a.data(), sizeof( float ) );

        // The header promises bytes the file does not contain; silence here would
        // produce a file that only fails much later, at load.
        EXPECT_THROW( writer.close(), std::runtime_error );
    }

    // ================================================================
    // Reader robustness
    // ================================================================

    TEST( SafeTensors, RejectsAFileThatIsNeitherContainer )
    {
        ScratchFile scratch( "garbage" );

        {
            FilePointer file = openFile( scratch.path(), "wb" );
            ASSERT_NE( file.get(), nullptr );

            const std::string junk( 64, 'x' );
            std::fwrite( junk.data(), 1, junk.size(), file.get() );
        }

        EXPECT_THROW( WeightsReader reader( scratch.path() ), std::runtime_error );
    }

    TEST( SafeTensors, RejectsATensorExtendingPastEndOfFile )
    {
        ScratchFile scratch( "truncated" );

        const std::vector<float> values{ 1.0f, 2.0f, 3.0f, 4.0f };

        {
            SafeTensorsWriter writer( scratch.path() );
            writer.declareTensor( "w", TensorDataType::FP32, shape_t{ 4 } );
            writer.beginData();
            writer.writeTensorData( "w", values.data(), values.size() * sizeof( float ) );
            writer.close();
        }

        const auto full_size = std::filesystem::file_size( scratch.path() );
        std::filesystem::resize_file( scratch.path(), full_size - sizeof( float ) );

        EXPECT_THROW( WeightsReader reader( scratch.path() ), std::runtime_error );
    }

    TEST( SafeTensors, ReadsAHeaderAloneAsThePlannerNeedsAndRefusesToLoadIt )
    {
        ScratchFile scratch( "header" );

        const std::vector<float> values{ 1.0f, 2.0f, 3.0f, 4.0f };
        const std::string config = R"({"architecture":"llama","model_name":"tiny","vocab_size":128,"num_layers":2})";

        {
            SafeTensorsWriter writer( scratch.path() );
            writer.declareTensor( "w", TensorDataType::FP32, shape_t{ 4 } );
            writer.setMetadata( kMilaConfigMetadataKey, config );
            writer.setMetadata( kMilaQuantizationMetadataKey, "fp4" );
            writer.beginData();
            writer.writeTensorData( "w", values.data(), values.size() * sizeof( float ) );
            writer.close();
        }

        EXPECT_FALSE( WeightsReader( scratch.path() ).holdsHeaderOnly() );

        uint64_t header_length = 0;

        {
            FilePointer file = openFile( scratch.path(), "rb" );
            ASSERT_NE( file.get(), nullptr );
            ASSERT_EQ( std::fread( &header_length, sizeof( header_length ), 1, file.get() ), 1u );
        }

        // What a planner fetches of published weights: the length and the header, nothing after.
        std::filesystem::resize_file( scratch.path(), sizeof( header_length ) + header_length );

        WeightsReader reader( scratch.path() );

        EXPECT_TRUE( reader.holdsHeaderOnly() );
        EXPECT_EQ( reader.getWeightsMetadata().architecture, "llama" );
        EXPECT_EQ( reader.getWeightsMetadata().num_layers, 2u );
        EXPECT_EQ( reader.getWeightQuantization(), "fp4" );
        EXPECT_EQ( reader.getTensorSizeBytes( "w" ), values.size() * sizeof( float ) );
        EXPECT_EQ( reader.getTensorDataType( "w" ), TensorDataType::FP32 );

        EXPECT_THROW( (void)reader.readTensorBlob( "w" ), std::runtime_error );
        EXPECT_THROW( reader.streamTensorBlobs( []( const std::string&, const auto& ) {} ), std::runtime_error );
    }

    // ================================================================
    // MILA format regression guard
    // ================================================================

    TEST( SafeTensors, StillReadsTheLegacyMilaContainer )
    {
        ScratchFile scratch( "legacy" );

        const std::vector<float> values{ 1.5f, -2.5f, 3.5f, -4.5f, 5.5f, -6.5f };
        const std::string metadata =
            R"({"architecture":"gpt2","model_name":"legacy","vocab_size":50257,)"
            R"("embedding_dim":768,"num_layers":12,"num_heads":12})";

        writeMilaFormatFile( scratch.path(), metadata, "lenc.wte.weight", values );

        WeightsReader reader( scratch.path() );

        EXPECT_EQ( reader.getWeightsMetadata().architecture, "gpt2" );
        EXPECT_EQ( reader.getWeightsMetadata().vocab_size, 50257u );
        EXPECT_EQ( reader.getWeightsMetadata().num_layers, 12u );

        ASSERT_TRUE( reader.hasTensor( "lenc.wte.weight" ) );

        auto blob = reader.readTensorBlob<Compute::CpuMemoryResource>( "lenc.wte.weight" );
        const auto& meta = blob.getMetadata();

        EXPECT_EQ( meta.dtype, TensorDataType::FP32 );
        ASSERT_EQ( meta.shape.ndim, 2 );
        EXPECT_EQ( meta.shape[ 0 ], 2 );
        EXPECT_EQ( meta.shape[ 1 ], 3 );
        ASSERT_EQ( blob.sizeBytes(), values.size() * sizeof( float ) );
        EXPECT_EQ( std::memcmp( blob.data(), values.data(), blob.sizeBytes() ), 0 );
    }

    TEST( SafeTensors, LegacyContainerRejectsATensorExtendingPastEndOfFile )
    {
        ScratchFile scratch( "legacy_truncated" );

        const std::vector<float> values{ 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f };
        writeMilaFormatFile( scratch.path(), R"({"architecture":"gpt2"})", "w", values );

        EXPECT_NO_THROW( WeightsReader reader( scratch.path() ) );

        // A conversion that died part way: the index is whole and the tensors after it are not.
        std::filesystem::resize_file( scratch.path(), std::filesystem::file_size( scratch.path() ) - sizeof( float ) );

        EXPECT_THROW( WeightsReader reader( scratch.path() ), std::runtime_error );
    }

    TEST( SafeTensors, LegacyContainerStillRejectsAWrongVersion )
    {
        ScratchFile scratch( "legacy_version" );

        const std::vector<float> values{ 1.0f, 2.0f };
        writeMilaFormatFile( scratch.path(), R"({"architecture":"gpt2"})", "w", values );

        // Bump the version word in place; the magic still matches, so this must be
        // rejected by the legacy path rather than fall through to the safetensors parse.
        {
            FilePointer file = openFile( scratch.path(), "r+b" );
            ASSERT_NE( file.get(), nullptr );

            const uint32_t bad_version = 99;
            std::fseek( file.get(), sizeof( uint32_t ), SEEK_SET );
            std::fwrite( &bad_version, sizeof( bad_version ), 1, file.get() );
        }

        EXPECT_THROW( WeightsReader reader( scratch.path() ), std::runtime_error );
    }
}
