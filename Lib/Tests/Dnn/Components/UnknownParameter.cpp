/**
 * @file UnknownParameter.cpp
 * @brief A component given a weight it does not have refuses it, naming itself and the weight.
 */

#include <gtest/gtest.h>

import Mila;
import std;
import Serialization.Tensor;

namespace Mila::Tests::Dnn::Components
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;

    namespace
    {
        void expectRefused( auto&& component )
        {
            const float value = 0.0f;

            Mila::Dnn::Serialization::TensorMetadata metadata;
            metadata.dtype = TensorDataType::FP32;
            metadata.shape = shape_t{ 1 };
            metadata.total_bytes = sizeof( value );

            const Mila::Dnn::Serialization::TensorBlobView blob( std::move( metadata ), &value, sizeof( value ) );

            try
            {
                component.loadParameter( "wieght", blob );
                ADD_FAILURE() << component.getName() << " took a weight it does not have";
            }
            catch ( const std::runtime_error& error )
            {
                EXPECT_NE( std::string( error.what() ).find( component.getName() ), std::string::npos ) << error.what();
                EXPECT_NE( std::string( error.what() ).find( "wieght" ), std::string::npos ) << error.what();
            }
        }

        template<DeviceType TDeviceType>
        void expectRefusedOn()
        {
            constexpr TensorDataType kPrecision = TensorDataType::BF16;

            expectRefused( RmsNorm<TDeviceType, kPrecision>( "rms_norm", RmsNormConfig( shape_t{ 8 } ) ) );
            expectRefused( LayerNorm<TDeviceType, kPrecision>( "layer_norm", LayerNormConfig( shape_t{ 8 } ) ) );
            expectRefused( CausalConv1d<TDeviceType, kPrecision>( "convolution", CausalConv1dConfig( 8, 4 ) ) );
            expectRefused( GatedDeltaRule<TDeviceType, kPrecision>( "delta_rule", GatedDeltaRuleConfig( 2, 2, 8, 8 ) ) );
        }
    }

#ifdef MILA_HAS_CUDA
    TEST( UnknownParameter, IsRefusedOnCuda )
    {
        expectRefusedOn<DeviceType::Cuda>();
        expectRefused( Lpe<DeviceType::Cuda>( "positions",
            LpeConfig().withEmbeddingDim( 8 ).withMaxSequenceLength( 4 ).withVocabularyLength( 16 ) ) );
    }
#endif

#ifdef MILA_HAS_METAL
    TEST( UnknownParameter, IsRefusedOnMetal )
    {
        expectRefusedOn<DeviceType::Metal>();
    }
#endif
}
