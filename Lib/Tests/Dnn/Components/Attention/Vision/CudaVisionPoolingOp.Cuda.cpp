/**
 * @file CudaVisionPoolingOp.Cuda.cpp
 * @brief A vision tower's pooling against the same sum in double, at the sizes of the bias that decide its precision.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

import Mila;
import Compute.CudaVisionPoolingOp;

namespace Mila::Tests::Dnn::Components::Attention::Vision
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;

    namespace
    {
        using Op = Compute::Cuda::Vision::CudaVisionPoolingOp<TensorDataType::BF16>;
        using DeviceBf16 = Tensor<TensorDataType::BF16, CudaDeviceMemoryResource>;

        constexpr dim_t kGroup = 9;
        constexpr dim_t kWidth = 1152;

        float toBf16( double value )
        {
            const std::uint32_t bits = std::bit_cast<std::uint32_t>( static_cast<float>( value ) );

            return std::bit_cast<float>( ( bits + 0x7fffu + ( ( bits >> 16 ) & 1u ) ) & 0xffff0000u );
        }

        std::vector<float> randomValues( dim_t count, float mean, float deviation, unsigned seed )
        {
            std::mt19937 rng( seed );
            std::normal_distribution<float> normal( mean, deviation );
            std::vector<float> values( static_cast<std::size_t>( count ) );
            std::ranges::generate( values, [&] { return toBf16( normal( rng ) ); } );

            return values;
        }
    }

    class CudaVisionPoolingTests : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            if ( getDeviceCount( DeviceType::Cuda ) == 0 )
            {
                GTEST_SKIP() << "CUDA device not available";
            }

            context_ = createExecutionContext( Device::Cuda( 0 ) );
        }

        DeviceBf16 toDevice( const std::vector<float>& values, const shape_t& shape )
        {
            Tensor<TensorDataType::FP32, CpuMemoryResource> host( Device::Cpu(), shape );
            std::ranges::copy( values, host.data() );
            DeviceBf16 device( Device::Cuda( 0 ), shape );
            copy( host, device, context_.get() );
            context_->synchronize();

            return device;
        }

        std::unique_ptr<IExecutionContext> context_;
    };

    // Every value is the double result rounded once: a sum, a product or a difference held in BF16 on the way would miss it.
    TEST_F( CudaVisionPoolingTests, IsTheExactResultRoundedOnce )
    {
        const float gain = std::sqrt( static_cast<float>( kWidth ) );

        for ( const dim_t tokens : { dim_t{ 280 }, dim_t{ 7 }, dim_t{ 1 } } )
        {
            SCOPED_TRACE( tokens );

            // Patches near 1,500 make a mean times the gain near 51,000, the size of Gemma 4's largest bias.
            const auto input = randomValues( tokens * kGroup * kWidth, 1500.0f, 400.0f, 5 );
            const auto bias = randomValues( kWidth, 51000.0f, 1500.0f, 6 );
            const auto scale = randomValues( kWidth, 0.01f, 0.003f, 7 );

            const Op op( context_.get(), kWidth, kGroup, gain );
            DeviceBf16 output( Device::Cuda( 0 ), shape_t{ tokens, kWidth } );
            op.forward( toDevice( input, shape_t{ tokens * kGroup, kWidth } ), toDevice( bias, shape_t{ kWidth } ),
                toDevice( scale, shape_t{ kWidth } ), output );
            const auto host = toHost<TensorDataType::FP32>( output, context_.get() );
            context_->synchronize();

            double worst = 0.0;

            for ( dim_t token = 0; token < tokens; ++token )
            {
                for ( dim_t channel = 0; channel < kWidth; ++channel )
                {
                    double sum = 0.0;

                    for ( dim_t patch = 0; patch < kGroup; ++patch )
                        sum += input[ static_cast<std::size_t>( ( token * kGroup + patch ) * kWidth + channel ) ];

                    const double difference = sum / kGroup * gain - bias[ static_cast<std::size_t>( channel ) ];
                    const double exact = difference * scale[ static_cast<std::size_t>( channel ) ];

                    // A BF16 rounding is within 2^-8 of the value, and FP32's error on a term near 51,000 is within 0.05 of the difference.
                    const double allowed = std::fabs( exact ) / 256.0 + 0.05 * std::fabs( scale[ static_cast<std::size_t>( channel ) ] );
                    worst = std::max( worst, std::fabs( host.data()[ token * kWidth + channel ] - exact ) / allowed );
                }
            }

            EXPECT_LE( worst, 1.0 );
        }
    }

    TEST_F( CudaVisionPoolingTests, RefusesSizesThatDoNotPool )
    {
        const Op op( context_.get(), 8, kGroup, 1.0f );
        const DeviceBf16 input( Device::Cuda( 0 ), shape_t{ 2 * kGroup, 8 } );
        const DeviceBf16 standard( Device::Cuda( 0 ), shape_t{ 8 } );
        const DeviceBf16 narrow( Device::Cuda( 0 ), shape_t{ 7 } );
        DeviceBf16 three( Device::Cuda( 0 ), shape_t{ 3, 8 } );
        DeviceBf16 two( Device::Cuda( 0 ), shape_t{ 2, 8 } );

        EXPECT_THROW( op.forward( input, standard, standard, three ), std::invalid_argument );
        EXPECT_THROW( op.forward( input, narrow, standard, two ), std::invalid_argument );
        EXPECT_THROW( Op( context_.get(), 8, 0, 1.0f ), std::invalid_argument );
    }
}
