/**
 * @file PinnedHostMemory.Cuda.cpp
 * @brief What the system pins for CUDA: what it says is left, and that it pins as much.
 */

#include <cuda_runtime.h>
#include <gtest/gtest.h>

import Mila;
import std;

namespace Dnn::Compute::Devices::Tests
{
    using namespace Mila::Dnn::Compute;

    namespace
    {
        constexpr std::size_t kMebibyte = std::size_t{ 1 } << 20;

        /// Uses every card as planning does, by reading its free memory: a pinned block is reported on each card in use.
        void useEveryCard()
        {
            int cards = 0;
            ASSERT_EQ( cudaGetDeviceCount( &cards ), cudaSuccess );

            for ( int card = 0; card < cards; ++card )
            {
                std::size_t free_bytes = 0;
                std::size_t total_bytes = 0;

                ASSERT_EQ( cudaSetDevice( card ), cudaSuccess );
                ASSERT_EQ( cudaMemGetInfo( &free_bytes, &total_bytes ), cudaSuccess );
            }
        }

        std::shared_ptr<Device> firstCudaDevice()
        {
            for ( const DeviceId& id : DeviceRegistry::instance().listDeviceIds() )
            {
                if ( id.type == DeviceType::Cuda )
                    return DeviceRegistry::instance().getDevice( id );
            }

            return nullptr;
        }

        /// Memory pinned as CudaPinnedMemoryResource pins it, let go at the end of the test.
        class PinnedBlocks
        {
        public:
            PinnedBlocks() = default;
            PinnedBlocks( const PinnedBlocks& ) = delete;
            PinnedBlocks& operator=( const PinnedBlocks& ) = delete;

            ~PinnedBlocks()
            {
                for ( void* block : blocks_ )
                    cudaFreeHost( block );
            }

            bool pin( std::size_t bytes )
            {
                void* block = nullptr;

                if ( cudaMallocHost( &block, bytes ) != cudaSuccess )
                {
                    cudaGetLastError();

                    return false;
                }

                blocks_.push_back( block );

                return true;
            }

        private:
            std::vector<void*> blocks_;
        };
    }

    // The system says what is left, and asking takes nothing: what this program pins comes off, and comes back.
    TEST( PinnedHostMemoryCuda, TheSystemSaysWhatIsLeft )
    {
        const std::shared_ptr<Device> device = firstCudaDevice();

        if ( !device )
            GTEST_SKIP() << "no CUDA device";

        constexpr std::size_t kHeld = 3072 * kMebibyte;
        // Other programs use this memory too, a window opening among them. On Linux it is the free memory, which in WSL
        // moves by most of a gigabyte in the first minute of the virtual machine.
#ifdef _WIN32
        constexpr double kOthers = 128.0 * kMebibyte;
#else
        constexpr double kOthers = 1024.0 * kMebibyte;
#endif

        ASSERT_NO_FATAL_FAILURE( useEveryCard() );
        ASSERT_EQ( cudaSetDevice( device->getDeviceId().index ), cudaSuccess );

        {
            // The first pinned allocation makes the driver's own.
            PinnedBlocks first;
            ASSERT_TRUE( first.pin( kMebibyte ) );
        }

        const PinnableHostMemoryInfo before = device->getPinnableHostMemoryInfo();
        ASSERT_GT( before.total_bytes, 0u );
        EXPECT_LE( before.available_bytes, before.total_bytes );
        EXPECT_NEAR( static_cast<double>( device->getPinnableHostMemoryInfo().available_bytes ),
            static_cast<double>( before.available_bytes ), kOthers );

        if ( !before.fits( std::array{ kHeld } ) )
            GTEST_SKIP() << "less than 6 GiB can be pinned now";

        {
            PinnedBlocks held;
            ASSERT_TRUE( held.pin( kHeld ) );
            EXPECT_NEAR( static_cast<double>( device->getPinnableHostMemoryInfo().available_bytes ),
                static_cast<double>( before.available_bytes - kHeld ), kOthers );
        }

        EXPECT_NEAR( static_cast<double>( device->getPinnableHostMemoryInfo().available_bytes ),
            static_cast<double>( before.available_bytes ), kOthers );
    }

    // Blocks of the sizes a split network has, up to the last that fits: the system pins every one of them. The one after is
    // never tried: with another program holding memory, going past what is left ends this one's use of its card
    // (Deployment.md 3.7).
    TEST( PinnedHostMemoryCuda, WhatFitsIsPinned )
    {
        const std::shared_ptr<Device> device = firstCudaDevice();

        if ( !device )
            GTEST_SKIP() << "no CUDA device";

        ASSERT_EQ( cudaSetDevice( device->getDeviceId().index ), cudaSuccess );

        const PinnableHostMemoryInfo memory = device->getPinnableHostMemoryInfo();
        ASSERT_GT( memory.total_bytes, 0u );

        std::mt19937 random( 20261226 );
        std::uniform_int_distribution<std::size_t> sizes( kMebibyte, 512 * kMebibyte );
        std::vector<std::size_t> blocks{ sizes( random ) };

        while ( memory.fits( blocks ) )
            blocks.push_back( sizes( random ) );

        blocks.pop_back();

        PinnedBlocks pinned;

        for ( std::size_t index = 0; index < blocks.size(); ++index )
            ASSERT_TRUE( pinned.pin( blocks[ index ] ) ) << "block " << index << " of " << blocks.size();

        void* on_device = nullptr;
        EXPECT_EQ( cudaMalloc( &on_device, kMebibyte ), cudaSuccess );
        EXPECT_EQ( cudaFree( on_device ), cudaSuccess );
        EXPECT_EQ( cudaDeviceSynchronize(), cudaSuccess );
    }
}
