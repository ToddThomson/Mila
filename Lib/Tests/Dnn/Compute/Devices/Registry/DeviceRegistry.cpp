#include <gtest/gtest.h>
#include <vector>
#include <string>
#include <memory>
#include <functional>
#include <stdexcept>
#include <thread>
#include <chrono>
#include <algorithm>
#include <utility>

import Mila;

namespace Dnn::Compute::Registry::Tests
{
	using namespace Mila::Dnn;
	using namespace Mila::Dnn::Compute;

	class DeviceRegistryTest : public ::testing::Test
	{
	protected:
		void SetUp() override
		{
		}

		void TearDown() override
		{
		}
	};

	TEST_F( DeviceRegistryTest, DeviceCreationAndCaching )
	{
		auto& registry = DeviceRegistry::instance();

		auto cpu_device = registry.getDevice( Device::Cpu() );

		ASSERT_NE( cpu_device, nullptr );
		EXPECT_EQ( cpu_device->getDeviceType(), DeviceType::Cpu );
		EXPECT_EQ( cpu_device->getDeviceId().type, DeviceType::Cpu );

		// Repeated calls with same id should return the same cached instance
		auto cpu_device2 = registry.getDevice( Device::Cpu() );
		
		ASSERT_NE( cpu_device2, nullptr );
		EXPECT_EQ( cpu_device.get(), cpu_device2.get() );
	}

	TEST_F( DeviceRegistryTest, CudaDeviceRegistrationIfAvailable )
	{
		auto& registry = DeviceRegistry::instance();

		if ( registry.hasDeviceType( DeviceType::Cuda ) )
		{
			auto cuda_device = registry.getDevice( Device::Cuda( 0 ) );

			ASSERT_NE( cuda_device, nullptr );
			EXPECT_EQ( cuda_device->getDeviceType(), DeviceType::Cuda );
			EXPECT_EQ( cuda_device->getDeviceId().type, DeviceType::Cuda );
		}
		else
		{
			// When CUDA not registered, creating a CUDA device should throw
			EXPECT_THROW( registry.getDevice( Device::Cuda( 0 ) ), std::runtime_error );
		}
	}

	TEST_F( DeviceRegistryTest, DeviceListingAfterInstantiation )
	{
		auto& registry = DeviceRegistry::instance();

		// Ensure at least CPU exists by instantiating it
		auto cpu_device = registry.getDevice( Device::Cpu() );
		ASSERT_NE( cpu_device, nullptr );

		auto devices = registry.listDeviceIds();
		EXPECT_GE( devices.size(), 1u );

		EXPECT_NE( std::find( devices.begin(), devices.end(), Device::Cpu() ), devices.end() );

		for ( const auto& dev : devices )
		{
			// device type must be a valid enum value (basic sanity)
			EXPECT_TRUE(
				dev.type == DeviceType::Cpu ||
				dev.type == DeviceType::Cuda ||
				dev.type == DeviceType::Metal ||
				dev.type == DeviceType::Rocm
			);
		}
	}

	TEST_F( DeviceRegistryTest, DeviceExistenceAndInvalidInputs )
	{
		auto& registry = DeviceRegistry::instance();

		EXPECT_NO_THROW( {
			auto cpu = registry.getDevice( Device::Cpu() );
			ASSERT_NE( cpu, nullptr );
			} );

		// Parsing invalid textual device identifiers should throw
		EXPECT_THROW( DeviceId::parse( "INVALID:999" ), std::invalid_argument );
		EXPECT_THROW( DeviceId::parse( "" ), std::invalid_argument );

		// Requesting an unregistered device type should throw (choose CUDA when not registered)
		if ( !registry.hasDeviceType( DeviceType::Cuda ) )
		{
			EXPECT_THROW( registry.getDevice( Device::Cuda( 0 ) ), std::runtime_error );
		}
	}

	TEST_F( DeviceRegistryTest, AnAbsentDeviceIsRefusedNamingTheOnesFound )
	{
		auto& registry = DeviceRegistry::instance();
		const DeviceId absent = Device::Cuda( 63 );

		try
		{
			(void)registry.getDevice( absent );

			FAIL() << "a device this computer does not have was given";
		}
		catch ( const std::runtime_error& error )
		{
			const std::string message = error.what();

			EXPECT_NE( message.find( absent.toString() ), std::string::npos ) << message;

			for ( const DeviceId& found : registry.listDeviceIds() )
			{
				EXPECT_NE( message.find( found.toString() ), std::string::npos ) << message;
			}
		}
	}

	TEST_F( DeviceRegistryTest, ADeviceThatCannotBeReadSaysWhy )
	{
		using namespace Mila::Deployment;

		const DeviceReading reading = DeviceReading::take( Device::Cuda( 63 ) );

		EXPECT_FALSE( reading.reportsMemory() );
		EXPECT_FALSE( reading.unreadable_reason.empty() );

		const DeviceShortfall shortfall( DeviceShortfall::Reason::DeviceDoesNotReportMemory, reading, 0, 1024, MemoryStats{} );

		EXPECT_NE( shortfall.toString().find( reading.unreadable_reason ), std::string::npos ) << shortfall.toString();

		// The host's reading succeeds and holds no memory figure, which is not a failure to read it.
		EXPECT_TRUE( DeviceReading::take( Device::Cpu() ).unreadable_reason.empty() );
	}

	TEST_F( DeviceRegistryTest, ThreadSafeDeviceOperations )
	{
		auto& registry = DeviceRegistry::instance();

		constexpr int num_threads = 20;
		constexpr int operations_per_thread = 50;

		std::vector<std::thread> threads;

		// Not std::vector<bool>: that specialization packs elements into bits, so
		// distinct indices are not distinct memory locations and the per-thread
		// writes below become a read-modify-write race on the same word -- one
		// thread's result silently overwrites another's. This test failed
		// intermittently for exactly that reason, in the harness rather than in the
		// registry it is meant to exercise. char gives each thread its own byte.
		std::vector<char> results( num_threads, 0 );

		for ( int i = 0; i < num_threads; ++i )
		{
			threads.emplace_back( [&registry, &results, i]() {
				bool thread_success = true;

				for ( int j = 0; j < operations_per_thread; ++j )
				{
					try
					{
						auto device = registry.getDevice( Device::Cpu() );
						if ( !device || device->getDeviceId().type != DeviceType::Cpu )
						{
							thread_success = false;
							break;
						}

						auto devices = registry.listDeviceIds();
						if ( devices.empty() )
						{
							thread_success = false;
							break;
						}

						if ( !registry.hasDeviceType( DeviceType::Cpu ) )
						{
							thread_success = false;
							break;
						}
					}
					catch ( ... )
					{
						thread_success = false;
						break;
					}

					std::this_thread::sleep_for( std::chrono::microseconds( 1 ) );
				}

				results[i] = thread_success ? 1 : 0;
				} );
		}

		for ( auto& thread : threads ) thread.join();

		for ( int i = 0; i < num_threads; ++i )
		{
			EXPECT_NE( results[i], 0 ) << "Thread " << i << " failed";
		}
	}

	TEST_F( DeviceRegistryTest, DeviceFactoryConsistency )
	{
		auto& registry = DeviceRegistry::instance();

		auto types = registry.listDeviceTypes();

		// Ensure CPU present for testing
		if ( std::find( types.begin(), types.end(), DeviceType::Cpu ) == types.end() )
		{
			types.push_back( DeviceType::Cpu );
		}

		for ( const auto& dt : types )
		{
			DeviceId id{ dt, 0 };

			// For CPU prefer explicit Cpu() helper
			if ( dt == DeviceType::Cpu ) id = Device::Cpu();

			std::shared_ptr<Device> device1;
			std::shared_ptr<Device> device2;

			try
			{
				device1 = registry.getDevice( id );
				device2 = registry.getDevice( id );
			}
			catch ( ... )
			{
				// Skip devices that cannot be instantiated in this environment
				continue;
			}

			ASSERT_NE( device1, nullptr );
			ASSERT_NE( device2, nullptr );

			EXPECT_EQ( device1->getDeviceType(), device2->getDeviceType() );
			EXPECT_EQ( device1->getDeviceId().type, device2->getDeviceId().type );

			// Registry caches instances: expect same pointer
			EXPECT_EQ( device1.get(), device2.get() );
		}
	}

	TEST_F( DeviceRegistryTest, DeviceNamingConventions )
	{
		auto& registry = DeviceRegistry::instance();

		auto types = registry.listDeviceTypes();

		for ( const auto& dt : types )
		{
			DeviceId id{ dt, 0 };
			if ( dt == DeviceType::Cpu ) id = Device::Cpu();

			try
			{
				auto device = registry.getDevice( id );
				ASSERT_NE( device, nullptr );

				// Basic invariants: device reports matching type and a valid id
				EXPECT_EQ( device->getDeviceType(), dt );
				EXPECT_EQ( device->getDeviceId().type, dt );

				if ( dt == DeviceType::Cuda )
				{
					EXPECT_GE( device->getDeviceId().index, 0 );
				}
			}
			catch ( ... )
			{
				// Skip devices that cannot be instantiated in this environment
				continue;
			}
		}
	}
}