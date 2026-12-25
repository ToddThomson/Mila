/**
 * @file NgramTable.Metal.h
 * @brief What Metal's n-gram and per-layer embedding tests share: the tiny reference's constants, and an FP8 table's values.
 *
 * Included after `import std;`, `import Mila;` and MetalReference.h, so it names their types and includes nothing.
 */

#pragma once

namespace Mila::Tests::Dnn::NgramTableMetal
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;

    using DeviceInt32 = Tensor<TensorDataType::INT32, MetalMemoryResource>;

    inline std::filesystem::path captureDirectory()
    {
        return std::filesystem::path( TEST_DATA_DIR ) / "Models" / "Qwen4" / "qwen4_tiny_moe";
    }

    inline std::filesystem::path capturePath()
    {
        return captureDirectory() / "qwen4_tiny_moe_reference.safetensors";
    }

    struct Step
    {
        std::string name;
        dim_t first;
        dim_t length;
    };

    // The capture's two prefill chunks and eight decode steps.
    constexpr dim_t kWidestStep = 13;

    inline std::vector<Step> captureSteps()
    {
        std::vector<Step> steps{ { "prefill0", 0, 13 }, { "prefill1", 13, 11 } };

        for ( dim_t t = 24; t < 32; ++t )
        {
            steps.push_back( { std::format( "decode{}", t - 24 ), t, 1 } );
        }

        return steps;
    }

    /// The tiny reference's n-gram embedding: size 3, 8 heads per order, 256 wide, EOS id 5, before layer index 1.
    inline NgramEmbeddingConfig captureNgramConfig()
    {
        std::map<std::string, std::string> constants;
        std::ifstream file( captureDirectory() / "qwen4_tiny_moe_ngram_constants.txt" );

        for ( std::string line; std::getline( file, line ); )
        {
            if ( const auto equals = line.find( '=' ); equals != std::string::npos )
            {
                constants[line.substr( 0, equals )] = line.substr( equals + 1 );
            }
        }

        return NgramEmbeddingConfig( 3, 8, 256, 5 ).withHashConstants(
            NgramEmbeddingConfig::splitIntegers( constants.at( "layer1.multipliers" ) ),
            NgramEmbeddingConfig::splitIntegers( constants.at( "layer1.head_vocab_sizes" ) ),
            NgramEmbeddingConfig::splitIntegers( constants.at( "layer1.head_offsets" ) ),
            static_cast<dim_t>( std::stoll( constants.at( "layer1.table_rows" ) ) ) );
    }

    template<typename TValue>
    std::vector<TValue> valuesOf( Serialization::WeightsReader& reader, const std::string& name )
    {
        const auto blob = reader.readTensorBlob<CpuMemoryResource>( name );
        std::vector<TValue> values( blob.sizeBytes() / sizeof( TValue ) );
        std::memcpy( values.data(), blob.data(), values.size() * sizeof( TValue ) );

        return values;
    }

    inline DeviceInt32 idTensor( std::span<const std::int32_t> ids )
    {
        DeviceInt32 tensor( Device::Metal( 0 ), shape_t{ 1, static_cast<dim_t>( ids.size() ) } );
        fill( tensor, ids );

        return tensor;
    }

    /// FP8 E4M3 (the fn variant: no infinities) to float, exactly. Not for its one NaN pattern.
    inline float decodeE4M3( std::uint8_t byte )
    {
        const int exponent = ( byte >> 3 ) & 0xF;
        const float mantissa = static_cast<float>( byte & 0x7 ) / 8.0f;
        const float magnitude = exponent == 0 ? std::ldexp( mantissa, -6 ) : std::ldexp( 1.0f + mantissa, exponent - 7 );

        return ( byte >> 7 ) ? -magnitude : magnitude;
    }

    /// Host values into a component's only parameter, converted to its precision, after the work its build started.
    template<typename TComponent>
    void loadValues( TComponent& component, std::span<const float> values )
    {
        using TensorType = typename TComponent::TensorType;

        auto& parameter = *static_cast<TensorType*>( component.getParameters().at( 0 ) );

        ASSERT_EQ( parameter.size(), static_cast<dim_t>( values.size() ) ) << component.getName();

        component.synchronize();
        fill( parameter, values );
    }
}
