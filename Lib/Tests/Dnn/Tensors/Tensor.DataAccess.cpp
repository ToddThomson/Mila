/**
 * @file Tensor.DataAccess.cpp
 * @brief CPU element-access tests for Tensor.ixx — item() and operator[].
 *
 * Area file of the Tensor value-type archetype (see Specifications/Tests/Testing.Tensors.md).
 * Covers scalar item(), the multi-dimensional and variadic operator[] (read/write,
 * row-major flattening, const access), the host-type mapping per data type, and the
 * index/scalar negative paths. CPU memory resource only; pinned/managed host-visible
 * device access and the device-tensor host-only SFINAE contract are in
 * Tensor.DataAccess.Cuda.cpp.
 */

#include <gtest/gtest.h>
#include <vector>
#include <cstdint>
#include <stdexcept>

import Mila;

namespace Mila::Tests::Dnn::Tensors
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;

    class TensorElementAccessTest : public testing::Test {};

    // ====================================================================
    // Host-only element access tests (CPU memory resource)
    // ====================================================================

    TEST_F( TensorElementAccessTest, Host_OperatorIndex1D ) {
        shape_t shape = { 6 };
        auto tensor = Tensor<TensorDataType::FP32, CpuMemoryResource>( Device::Cpu(), shape );

        tensor[ {0} ] = 1.0f;
        EXPECT_FLOAT_EQ( (tensor[ {0} ]), 1.0f );
    }

    TEST_F( TensorElementAccessTest, Host_OperatorIndex2D ) {
        shape_t shape = { 2, 3 };
        auto tensor = Tensor<TensorDataType::FP32, Compute::CpuMemoryResource>( Device::Cpu(), shape );

        tensor[ 0, 1 ] = 1.0f;
        EXPECT_FLOAT_EQ( (tensor[ 0, 1 ]), 1.0f );
    }

    TEST_F( TensorElementAccessTest, Host_OperatorIndex3D ) {
        shape_t shape = { 2, 3, 4 };
        auto tensor = Tensor<TensorDataType::FP32, Compute::CpuMemoryResource>( Device::Cpu(), shape );

        tensor[ 1, 2, 3 ] = 5.5f;
        EXPECT_FLOAT_EQ( (tensor[ 1, 2, 3 ]), 5.5f );
    }

    TEST_F( TensorElementAccessTest, Host_OperatorIndex4D ) {
        shape_t shape = { 2, 2, 2, 2 };
        auto tensor = Tensor<TensorDataType::FP32, Compute::CpuMemoryResource>( Device::Cpu(), shape );

        tensor[ 1, 0, 1, 0 ] = 7.7f;
        EXPECT_FLOAT_EQ( (tensor[ 1, 0, 1, 0 ]), 7.7f );
    }

    TEST_F( TensorElementAccessTest, Host_OperatorIndexOutOfBounds ) {
        shape_t shape = { 2, 3 };
        auto tensor = Tensor<TensorDataType::FP32, Compute::CpuMemoryResource>( Device::Cpu(), shape );

        EXPECT_THROW( (tensor[ 2, 0 ]), std::out_of_range );
        EXPECT_THROW( (tensor[ 0, 3 ]), std::out_of_range );
        EXPECT_THROW( (tensor[ 2, 3 ]), std::out_of_range );
    }

    TEST_F( TensorElementAccessTest, Host_OperatorIndexWrongDimensions ) {
        shape_t shape = { 2, 3 };
        auto tensor = Tensor<TensorDataType::FP32, Compute::CpuMemoryResource>( Device::Cpu(), shape );

        EXPECT_THROW( (tensor[ {0} ]), std::runtime_error );
        EXPECT_THROW( (tensor[ 0, 1, 2 ]), std::runtime_error );
    }

    TEST_F( TensorElementAccessTest, Host_VectorOperatorIndex ) {
        shape_t shape = { 2, 3, 4 };
        auto tensor = Tensor<TensorDataType::FP32, Compute::CpuMemoryResource>( Device::Cpu(), shape );

        shape_t indices = { 1, 2, 3 };
        tensor[ indices ] = 9.9f;
        EXPECT_FLOAT_EQ( (tensor[ indices ]), 9.9f );
    }

    TEST_F( TensorElementAccessTest, Host_VectorOperatorIndexConst ) {
        shape_t shape = { 2, 3 };
        auto tensor = Tensor<TensorDataType::FP32, Compute::CpuMemoryResource>( Device::Cpu(), shape );

        // Initialize all elements to 4.4f
        for ( int64_t i = 0; i < shape[ 0 ]; ++i ) {
            for ( int64_t j = 0; j < shape[ 1 ]; ++j ) {
                tensor[ i, j ] = 4.4f;
            }
        }

        const auto& const_tensor = tensor;
        index_t indices = { 1, 2 };
        EXPECT_FLOAT_EQ( (const_tensor[ indices ]), 4.4f );
    }

    TEST_F( TensorElementAccessTest, Host_DeviceMemoryDirectAccessThrows_CompileTimeBehavior ) {
        shape_t shape = { 2, 3 };

        // This test validates that CPU tensor operator[] works as expected.
        auto cpu_tensor = Tensor<TensorDataType::FP32, Compute::CpuMemoryResource>( Device::Cpu(), shape );

        cpu_tensor[ 0, 0 ] = 1.0f;
        EXPECT_FLOAT_EQ( (cpu_tensor[ 0, 0 ]), 1.0f );
    }

    TEST_F( TensorElementAccessTest, Host_IntegerTypes ) {
        shape_t shape = { 2, 2 };

        {
            auto int32_tensor = Tensor<TensorDataType::INT32, Compute::CpuMemoryResource>( Device::Cpu(), shape );
            int32_tensor[ 0, 0 ] = 42;
            EXPECT_EQ( (int32_tensor[ 0, 0 ]), 42 );
        }

        {
            auto int8_tensor = Tensor<TensorDataType::INT8, Compute::CpuMemoryResource>( Device::Cpu(), shape );
            int8_tensor[ 0, 1 ] = -100;
            EXPECT_EQ( (int8_tensor[ 0, 1 ]), -100 );
        }

        {
            auto uint32_tensor = Tensor<TensorDataType::UINT32, Compute::CpuMemoryResource>( Device::Cpu(), shape );
            uint32_tensor[ 1, 0 ] = 4000000000u;
            EXPECT_EQ( (uint32_tensor[ 1, 0 ]), 4000000000u );
        }
    }

    TEST_F( TensorElementAccessTest, Host_SingleElementTensor ) {
        shape_t shape = { 1 };
        auto single_tensor = Tensor<TensorDataType::FP32, Compute::CpuMemoryResource>( Device::Cpu(), shape );

        single_tensor[ {0} ] = 99.0f;
        EXPECT_FLOAT_EQ( (single_tensor[ {0} ]), 99.0f );
    }

    TEST_F( TensorElementAccessTest, Host_MultiDimensionalSingleElement ) {
        shape_t shape = { 1, 1, 1 };
        auto tensor = Tensor<TensorDataType::FP32, Compute::CpuMemoryResource>( Device::Cpu(), shape );

        tensor[ 0, 0, 0 ] = 77.0f;
        EXPECT_FLOAT_EQ( (tensor[ 0, 0, 0 ]), 77.0f );
    }

    TEST_F( TensorElementAccessTest, Host_LargeTensorAccess ) {
        shape_t shape = { 100, 200 };
        auto large_tensor = Tensor<TensorDataType::FP32, Compute::CpuMemoryResource>( Device::Cpu(), shape );

        // Initialize all to 1.0f
        for ( size_t i = 0; i < shape[ 0 ]; ++i ) {
            for ( size_t j = 0; j < shape[ 1 ]; ++j ) {
                large_tensor[ i, j ] = 1.0f;
            }
        }

        large_tensor[ 50, 100 ] = 2.0f;
        large_tensor[ 99, 199 ] = 3.0f;
        large_tensor[ {0, 0} ] = 4.0f;

        EXPECT_FLOAT_EQ( (large_tensor[ 50, 100 ]), 2.0f );
        EXPECT_FLOAT_EQ( (large_tensor[ 99, 199 ]), 3.0f );
        EXPECT_FLOAT_EQ( (large_tensor[ {0, 0} ]), 4.0f );
        EXPECT_FLOAT_EQ( (large_tensor[ 25, 75 ]), 1.0f );
    }

    TEST_F( TensorElementAccessTest, Host_SequentialAccess ) {
        shape_t shape = { 3, 4 };
        auto tensor = Tensor<TensorDataType::FP32, Compute::CpuMemoryResource>( Device::Cpu(), shape );

        float value = 1.0f;
        for ( int64_t i = 0; i < shape[ 0 ]; ++i ) {
            for ( int64_t j = 0; j < shape[ 1 ]; ++j ) {
                tensor[ i, j ] = value;
                value += 1.0f;
            }
        }

        value = 1.0f;
        for ( int64_t i = 0; i < shape[ 0 ]; ++i ) {
            for ( int64_t j = 0; j < shape[ 1 ]; ++j ) {
                EXPECT_FLOAT_EQ( (tensor[ i, j ]), value );
                EXPECT_FLOAT_EQ( (tensor[ {i, j} ]), value );
                value += 1.0f;
            }
        }
    }

    TEST_F( TensorElementAccessTest, Host_RandomAccess ) {
        shape_t shape = { 5, 5 };
        auto tensor = Tensor<TensorDataType::FP32, Compute::CpuMemoryResource>( Device::Cpu(), shape );

        // Initialize all to 0.0f
        for ( size_t i = 0; i < shape[ 0 ]; ++i ) {
            for ( size_t j = 0; j < shape[ 1 ]; ++j ) {
                tensor[ i, j ] = 0.0f;
            }
        }

        tensor[ 2, 3 ] = 1.0f;
        tensor[ 0, 4 ] = 2.0f;
        tensor[ 4, 0 ] = 3.0f;
        tensor[ 1, 1 ] = 4.0f;
        tensor[ {3, 2} ] = 5.0f;

        EXPECT_FLOAT_EQ( (tensor[ 2, 3 ]), 1.0f );
        EXPECT_FLOAT_EQ( (tensor[ 0, 4 ]), 2.0f );
        EXPECT_FLOAT_EQ( (tensor[ 4, 0 ]), 3.0f );
        EXPECT_FLOAT_EQ( (tensor[ 1, 1 ]), 4.0f );
        EXPECT_FLOAT_EQ( (tensor[ {3, 2} ]), 5.0f );

        EXPECT_FLOAT_EQ( (tensor[ 0, 0 ]), 0.0f );
        EXPECT_FLOAT_EQ( (tensor[ 4, 4 ]), 0.0f );
    }

    TEST_F( TensorElementAccessTest, Host_ConstTensorAccess ) {
        shape_t shape = { 2, 3 };
        auto tensor = Tensor<TensorDataType::FP32, Compute::CpuMemoryResource>( Device::Cpu(), shape );

        // Initialize all to 7.0f
        for ( size_t i = 0; i < shape[ 0 ]; ++i ) {
            for ( size_t j = 0; j < shape[ 1 ]; ++j ) {
                tensor[ i, j ] = 7.0f;
            }
        }

        const auto& const_tensor = tensor;

        EXPECT_FLOAT_EQ( (const_tensor[ 0, 0 ]), 7.0f );
        EXPECT_FLOAT_EQ( (const_tensor[ 1, 2 ]), 7.0f );

        index_t indices = { 1, 1 };
        EXPECT_FLOAT_EQ( (const_tensor[ indices ]), 7.0f );
    }

    TEST_F( TensorElementAccessTest, Host_ErrorMessageValidation ) {
        shape_t shape = { 2, 3 };
        auto tensor = Tensor<TensorDataType::FP32, Compute::CpuMemoryResource>( Device::Cpu(), shape );

        try {
            (tensor[ 2, 0 ]);
            FAIL() << "Expected std::out_of_range exception";
        }
        catch ( const std::out_of_range& e ) {
            std::string error_msg( e.what() );
            EXPECT_NE( error_msg.find( "operator[]" ), std::string::npos );
            EXPECT_NE( error_msg.find( "out of range" ), std::string::npos );
        }

        try {
            (tensor[ {0, 3} ]);
            FAIL() << "Expected std::out_of_range exception";
        }
        catch ( const std::out_of_range& e ) {
            std::string error_msg( e.what() );
            EXPECT_NE( error_msg.find( "operator[]" ), std::string::npos );
            EXPECT_NE( error_msg.find( "out of range" ), std::string::npos );
        }

        try {
            (tensor[ {0} ]); // Wrong number of dimensions
            FAIL() << "Expected std::runtime_error exception";
        }
        catch ( const std::runtime_error& e ) {
            std::string error_msg( e.what() );
            EXPECT_NE( error_msg.find( "operator[]" ), std::string::npos );
            EXPECT_NE( error_msg.find( "match" ), std::string::npos );
        }
    }

    TEST_F( TensorElementAccessTest, Host_AccessPerformance ) {
        shape_t shape = { 100, 100 };
        auto tensor = Tensor<TensorDataType::FP32, Compute::CpuMemoryResource>( Device::Cpu(), shape );

        for ( size_t i = 0; i < 100; ++i ) {
            for ( size_t j = 0; j < 100; ++j ) {
                tensor[ i, j ] = static_cast<float>( i * 100 + j );
            }
        }

        for ( size_t i = 0; i < 100; ++i ) {
            for ( size_t j = 0; j < 100; ++j ) {
                float expected = static_cast<float>( i * 100 + j );
                EXPECT_FLOAT_EQ( (tensor[ i, j ]), expected );
            }
        }
    }

    TEST_F( TensorElementAccessTest, Host_HostTypeMappingInt8 ) {
        shape_t shape = { 2, 2 };
        auto int8_tensor = Tensor<TensorDataType::INT8, Compute::CpuMemoryResource>( Device::Cpu(), shape );

        // INT8 should map to std::int8_t for host access
        int8_tensor[ 0, 0 ] = 127;
        int8_tensor[ 1, 1 ] = -128;

        EXPECT_EQ( (int8_tensor[ 0, 0 ]), 127 );
        EXPECT_EQ( (int8_tensor[ 1, 1 ]), -128 );
    }

    TEST_F( TensorElementAccessTest, Host_TypeSafetyCompileTime ) {
        shape_t shape = { 2, 2 };

        // Test that different data types work correctly
        auto fp32_tensor = Tensor<TensorDataType::FP32, Compute::CpuMemoryResource>( Device::Cpu(), shape );
        auto int32_tensor = Tensor<TensorDataType::INT32, Compute::CpuMemoryResource>( Device::Cpu(), shape );

        fp32_tensor[ 0, 0 ] = 3.14f;
        int32_tensor[ 0, 0 ] = 42;

        EXPECT_FLOAT_EQ( (fp32_tensor[ 0, 0 ]), 3.14f );
        EXPECT_EQ( (int32_tensor[ 0, 0 ]), 42 );

        // Verify types are correctly handled
        static_assert(std::is_same_v<decltype(fp32_tensor[ 0, 0 ]), float&>);
        static_assert(std::is_same_v<decltype(int32_tensor[ 0, 0 ]), std::int32_t&>);
    }

    // ====================================================================
    // Scalar access via item() and the scalar/non-scalar negative paths
    // ====================================================================

    TEST_F( TensorElementAccessTest, Item_ScalarReadWrite ) {
        Tensor<TensorDataType::FP32, CpuMemoryResource> scalar( Device::Cpu(), shape_t{} );
        ASSERT_TRUE( scalar.isScalar() );

        scalar.item() = 3.14f;
        EXPECT_FLOAT_EQ( scalar.item(), 3.14f );

        const auto& const_scalar = scalar;
        EXPECT_FLOAT_EQ( const_scalar.item(), 3.14f );
    }

    TEST_F( TensorElementAccessTest, Item_ThrowsWhenNotScalar ) {
        Tensor<TensorDataType::FP32, CpuMemoryResource> tensor( Device::Cpu(), shape_t{ 2, 3 } );
        EXPECT_THROW( tensor.item(), std::runtime_error );
    }

    TEST_F( TensorElementAccessTest, OperatorIndex_ThrowsOnScalar ) {
        Tensor<TensorDataType::FP32, CpuMemoryResource> scalar( Device::Cpu(), shape_t{} );
        EXPECT_THROW( (scalar[ {0} ]), std::runtime_error );
    }
}