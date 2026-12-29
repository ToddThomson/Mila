/**
 * @file CudaVisionAttentionOp.Cuda.cpp
 * @brief A vision tower's attention against exact attention in double, in both rotary layouts.
 *
 * The bound is what BF16 itself costs: the same exact attention with its rotated queries and keys, its probabilities and its
 * output rounded to BF16, as the kernel holds them.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <format>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

import Mila;
import Compute.CudaVisionAttentionOp;

namespace Mila::Tests::Dnn::Components::Attention::Vision
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;

    namespace
    {
        using Op = Compute::Cuda::Vision::CudaVisionAttentionOp<TensorDataType::BF16>;
        using DeviceBf16 = Tensor<TensorDataType::BF16, CudaDeviceMemoryResource>;
        using DeviceInt32 = Tensor<TensorDataType::INT32, CudaDeviceMemoryResource>;

        constexpr int kHeads = 16;
        constexpr int kHeadSize = 72;
        constexpr int kModelDim = kHeads * kHeadSize;
        constexpr double kMeanErrorRatioBound = 1.25;

        float roundToBf16( float value )
        {
            const std::uint32_t bits = std::bit_cast<std::uint32_t>( value );

            return std::bit_cast<float>( ( bits + 0x7fffu + ( ( bits >> 16 ) & 1u ) ) & 0xffff0000u );
        }

        struct Image
        {
            int width;
            int height;
            std::vector<float> q, k, v;
            std::vector<std::int32_t> positions;

            int patches() const { return width * height; }
        };

        Image randomImage( int width, int height, unsigned seed )
        {
            std::mt19937 rng( seed );
            std::normal_distribution<float> normal( 0.0f, 1.0f );
            Image image{ width, height };

            for ( std::vector<float>* values : { &image.q, &image.k, &image.v } )
            {
                values->resize( static_cast<std::size_t>( image.patches() ) * kModelDim );

                for ( float& value : *values )
                    value = roundToBf16( normal( rng ) );
            }

            for ( int y = 0; y < height; ++y )
            {
                for ( int x = 0; x < width; ++x )
                    image.positions.insert( image.positions.end(), { x, y } );
            }

            return image;
        }

        VisionAttentionConfig configOf( VisionRotaryLayout layout )
        {
            // Gemma 4 normalizes its queries and keys and scales by 1; Qwen 4 does neither.
            return layout == VisionRotaryLayout::EachHalf
                ? VisionAttentionConfig( kModelDim, kHeads ).withRotation( layout, 100.0f ).withAttentionScale( 1.0f )
                : VisionAttentionConfig( kModelDim, kHeads ).withRotation( layout, 10000.0f );
        }

        /// One head of one patch, turned by its position; written from the published formulas, not from the kernel.
        std::vector<double> rotated( const Image& image, const std::vector<float>& values, const VisionAttentionConfig& config,
            int patch, int head )
        {
            const float* in = values.data() + ( static_cast<std::size_t>( patch ) * kHeads + head ) * kHeadSize;
            std::vector<double> out( kHeadSize );

            for ( int axis = 0; axis < 2; ++axis )
            {
                for ( int i = 0; i < 18; ++i )
                {
                    const double angle = image.positions[ static_cast<std::size_t>( patch ) * 2 + axis ]
                        / std::pow( static_cast<double>( config.getRoPETheta() ), 2.0 * i / 36.0 );
                    const bool each_half = config.getRotaryLayout() == VisionRotaryLayout::EachHalf;
                    const int low = each_half ? axis * 36 + i : axis * 18 + i;
                    const int high = each_half ? low + 18 : low + 36;
                    out[ low ] = in[ low ] * std::cos( angle ) - in[ high ] * std::sin( angle );
                    out[ high ] = in[ high ] * std::cos( angle ) + in[ low ] * std::sin( angle );
                }
            }

            return out;
        }

        /// Exact attention for the listed patches; rounded holds to BF16 what the kernel holds in it.
        std::vector<double> reference( const Image& image, const VisionAttentionConfig& config, const std::vector<int>& rows,
            bool rounded )
        {
            const auto hold = [&]( double value ) { return rounded ? roundToBf16( static_cast<float>( value ) ) : value; };
            const int patches = image.patches();
            std::vector<double> outputs;

            for ( int head = 0; head < kHeads; ++head )
            {
                std::vector<double> keys;

                for ( int patch = 0; patch < patches; ++patch )
                {
                    for ( const double value : rotated( image, image.k, config, patch, head ) )
                        keys.push_back( hold( value ) );
                }

                for ( const int row : rows )
                {
                    std::vector<double> query = rotated( image, image.q, config, row, head );
                    std::vector<double> scores( static_cast<std::size_t>( patches ), 0.0 );

                    for ( int patch = 0; patch < patches; ++patch )
                    {
                        for ( int d = 0; d < kHeadSize; ++d )
                            scores[ patch ] += hold( query[ d ] ) * keys[ static_cast<std::size_t>( patch ) * kHeadSize + d ];

                        scores[ patch ] *= config.getAttentionScale();
                    }

                    const double peak = *std::max_element( scores.begin(), scores.end() );
                    std::vector<double> out( kHeadSize, 0.0 );
                    double total = 0.0;

                    for ( int patch = 0; patch < patches; ++patch )
                    {
                        const double weight = std::exp( scores[ patch ] - peak );
                        const float* value = image.v.data() + ( static_cast<std::size_t>( patch ) * kHeads + head ) * kHeadSize;
                        total += weight;

                        for ( int d = 0; d < kHeadSize; ++d )
                            out[ d ] += hold( weight ) * value[ d ];
                    }

                    for ( const double value : out )
                        outputs.push_back( hold( value / total ) );
                }
            }

            return outputs;
        }

        double meanDifference( const std::vector<double>& a, const std::vector<double>& b )
        {
            double sum = 0.0;

            for ( std::size_t i = 0; i < a.size(); ++i )
                sum += std::fabs( a[ i ] - b[ i ] );

            return sum / static_cast<double>( a.size() );
        }

        class CudaVisionAttentionTests : public ::testing::Test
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

            DeviceBf16 toDevice( const std::vector<float>& values )
            {
                const shape_t shape{ static_cast<dim_t>( values.size() ) / kModelDim, kModelDim };
                Tensor<TensorDataType::FP32, CpuMemoryResource> host( Device::Cpu(), shape );
                std::copy( values.begin(), values.end(), host.data() );
                DeviceBf16 device( Device::Cuda( 0 ), shape );
                copy( host, device, context_.get() );
                context_->synchronize();

                return device;
            }

            DeviceInt32 toDevice( const std::vector<std::int32_t>& values )
            {
                const shape_t shape{ static_cast<dim_t>( values.size() ) / 2, 2 };
                Tensor<TensorDataType::INT32, CpuMemoryResource> host( Device::Cpu(), shape );
                std::copy( values.begin(), values.end(), host.data() );
                DeviceInt32 device( Device::Cuda( 0 ), shape );
                copy( host, device, context_.get() );
                context_->synchronize();

                return device;
            }

            /// The op's rows, in the order reference() gives them.
            std::vector<double> run( const Image& image, const VisionAttentionConfig& config, const std::vector<int>& rows )
            {
                const Op op( context_.get(), config );
                DeviceBf16 q = toDevice( image.q );
                DeviceBf16 k = toDevice( image.k );
                const DeviceBf16 v = toDevice( image.v );
                const DeviceInt32 positions = toDevice( image.positions );
                DeviceBf16 out( Device::Cuda( 0 ), shape_t{ image.patches(), kModelDim } );
                op.forward( q, k, v, positions, out );

                const auto host = toHost<TensorDataType::FP32>( out, context_.get() );
                context_->synchronize();
                std::vector<double> outputs;

                for ( int head = 0; head < kHeads; ++head )
                {
                    for ( const int row : rows )
                    {
                        const float* values = host.data() + ( static_cast<std::size_t>( row ) * kHeads + head ) * kHeadSize;
                        outputs.insert( outputs.end(), values, values + kHeadSize );
                    }
                }

                return outputs;
            }

            void expectExact( int width, int height, VisionRotaryLayout layout )
            {
                const Image image = randomImage( width, height, 7u + width );
                const VisionAttentionConfig config = configOf( layout );

                // Every row of a small image; of a large one, rows from its first block, its middle and its last.
                std::vector<int> rows;
                const int step = std::max( 1, image.patches() / 40 );

                for ( int row = 0; row < image.patches(); row += step )
                    rows.push_back( row );

                rows.push_back( image.patches() - 1 );

                const auto exact = reference( image, config, rows, false );
                const double bf16 = meanDifference( reference( image, config, rows, true ), exact );
                const double mila = meanDifference( run( image, config, rows ), exact );

                std::cout << std::format( "  {} x {} patches: mean error {:.3e}, BF16's own {:.3e}\n", width, height, mila, bf16 );
                EXPECT_LE( mila, kMeanErrorRatioBound * bf16 );
            }

            std::unique_ptr<IExecutionContext> context_;
        };
    }

    // Sizes on, one short of and one past the kernel's 64-row blocks and 64-key tiles, a strip, and Gemma's 280 tokens.
    constexpr std::pair<int, int> kGrids[] = { { 1, 1 }, { 9, 7 }, { 8, 8 }, { 13, 5 }, { 129, 1 }, { 60, 42 } };

    TEST_F( CudaVisionAttentionTests, GemmasLayoutIsExactToBf16 )
    {
        for ( const auto& [ width, height ] : kGrids )
            expectExact( width, height, VisionRotaryLayout::EachHalf );
    }

    TEST_F( CudaVisionAttentionTests, QwensLayoutIsExactToBf16 )
    {
        for ( const auto& [ width, height ] : kGrids )
            expectExact( width, height, VisionRotaryLayout::WholeHead );
    }

    /// Qwen 4's larger pictures: a 2560 x 1440 screen, the normal size's most patches, and a strip one patch high.
    TEST_F( CudaVisionAttentionTests, QwensLayoutIsExactToBf16OnLargePictures )
    {
        for ( const auto& [ width, height ] : { std::pair{ 160, 90 }, std::pair{ 128, 128 }, std::pair{ 16384, 1 } } )
            expectExact( width, height, VisionRotaryLayout::WholeHead );
    }

    TEST_F( CudaVisionAttentionTests, TheLayoutsDiffer )
    {
        const Image image = randomImage( 9, 7, 3 );
        const std::vector<int> rows{ 0, 31, 62 };
        const VisionAttentionConfig each_half = VisionAttentionConfig( kModelDim, kHeads ).withRotation( VisionRotaryLayout::EachHalf, 100.0f );
        const VisionAttentionConfig whole_head = VisionAttentionConfig( kModelDim, kHeads ).withRotation( VisionRotaryLayout::WholeHead, 100.0f );
        const auto exact = reference( image, each_half, rows, false );

        EXPECT_GT( meanDifference( run( image, whole_head, rows ), exact ), 10.0 * meanDifference( run( image, each_half, rows ), exact ) );
    }

    TEST_F( CudaVisionAttentionTests, RefusesAHeadSizeItDoesNotServe )
    {
        EXPECT_THROW( Op( context_.get(), VisionAttentionConfig( 1024, 16 ) ), std::invalid_argument );
    }

    /// One layer's attention at each model's picture sizes. Prints, and holds nothing to a rate.
    TEST_F( CudaVisionAttentionTests, DISABLED_Rate )
    {
        for ( const auto& [ width, height ] : { std::pair{ 60, 42 }, std::pair{ 120, 84 }, std::pair{ 128, 128 }, std::pair{ 256, 256 } } )
        {
            const int patches = width * height;
            Image image{ width, height };
            const Image tile = randomImage( 64, 1, 5 );

            for ( auto [ all, part ] : { std::pair{ &image.q, &tile.q }, std::pair{ &image.k, &tile.k }, std::pair{ &image.v, &tile.v } } )
            {
                all->resize( static_cast<std::size_t>( patches ) * kModelDim );

                for ( std::size_t i = 0; i < all->size(); ++i )
                    ( *all )[ i ] = ( *part )[ i % part->size() ];
            }

            for ( int patch = 0; patch < patches; ++patch )
                image.positions.insert( image.positions.end(), { patch % width, patch / width } );

            const Op op( context_.get(), configOf( VisionRotaryLayout::WholeHead ) );
            DeviceBf16 q = toDevice( image.q );
            DeviceBf16 k = toDevice( image.k );
            const DeviceBf16 v = toDevice( image.v );
            const DeviceInt32 positions = toDevice( image.positions );
            DeviceBf16 out( Device::Cuda( 0 ), shape_t{ patches, kModelDim } );
            op.forward( q, k, v, positions, out );
            context_->synchronize();

            const int repeats = patches > 20000 ? 3 : 10;
            const auto start = std::chrono::steady_clock::now();

            for ( int i = 0; i < repeats; ++i )
                op.forward( q, k, v, positions, out );

            context_->synchronize();
            const double ms = std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - start ).count() / repeats;
            std::cout << std::format( "  {:>6} patches: {:.2f} ms a layer, {:.0f} ms for 27, {:.1f} TFLOPS\n", patches, ms, 27 * ms,
                4.0 * kModelDim * patches * patches / ( ms * 1e9 ) );
        }
    }
}
