/**
 * @file DeviceRegistry.cpp
 * @brief The bodies of DeviceRegistry; the interface is DeviceRegistry.ixx.
 */

module Compute.DeviceRegistry;

import std;
import Compute.Device;
import Compute.DeviceId;
import Compute.DeviceType;

// The registrar imports this module's interface, so only an implementation unit can import it back.
import Compute.DeviceRegistrar;

namespace Mila::Dnn::Compute
{
    DeviceRegistry& DeviceRegistry::instance()
    {
        static DeviceRegistry registry;

        return registry;
    }

    void DeviceRegistry::discover()
    {
        // The registrar registers every device as its one instance is made.
        (void)DeviceRegistrar::instance();
    }

    void DeviceRegistry::registerDevice( DeviceId id, DeviceFactory factory )
    {
        std::lock_guard<std::mutex> lock( mutex_ );

        if ( std::ranges::find( registered_ids_, id ) != registered_ids_.end() )
        {
            throw std::runtime_error( std::format( "DeviceId '{}' already registered", id.toString() ) );
        }

        registered_ids_.push_back( id );
        factories_[ id ] = std::move( factory );
    }

    std::shared_ptr<Device> DeviceRegistry::getDevice( DeviceId id ) const
    {
        discover();

        std::lock_guard<std::mutex> lock( mutex_ );

        if ( const auto cached = device_cache_.find( id ); cached != device_cache_.end() )
        {
            return cached->second;
        }

        const auto factory = factories_.find( id );

        if ( factory == factories_.end() )
        {
            std::string found;

            for ( const DeviceId& registered : registered_ids_ )
            {
                found += std::format( "{}{}", found.empty() ? "" : ", ", registered.toString() );
            }

            throw std::runtime_error( std::format(
                "no device {} was found on this computer; found: {}", id.toString(), found ) );
        }

        std::shared_ptr<Device> device = factory->second( DeviceConstructionKey{} );
        device_cache_[ id ] = device;

        return device;
    }

    bool DeviceRegistry::hasDeviceType( DeviceType type ) const
    {
        discover();

        std::lock_guard<std::mutex> lock( mutex_ );

        return std::ranges::any_of( registered_ids_, [type]( const DeviceId& id ) { return id.type == type; } );
    }

    bool DeviceRegistry::hasDevice( DeviceId id ) const noexcept
    {
        try
        {
            discover();

            std::lock_guard<std::mutex> lock( mutex_ );

            return std::ranges::find( registered_ids_, id ) != registered_ids_.end();
        } catch ( ... )
        {
            return false;
        }
    }

    std::vector<DeviceType> DeviceRegistry::listDeviceTypes() const
    {
        discover();

        std::lock_guard<std::mutex> lock( mutex_ );

        std::vector<DeviceType> unique;
        unique.reserve( registered_ids_.size() );

        for ( const DeviceId& id : registered_ids_ )
        {
            if ( std::ranges::find( unique, id.type ) == unique.end() )
            {
                unique.push_back( id.type );
            }
        }

        return unique;
    }

    std::vector<DeviceId> DeviceRegistry::listDeviceIds() const
    {
        discover();

        std::lock_guard<std::mutex> lock( mutex_ );

        return registered_ids_;
    }

    std::size_t DeviceRegistry::getDeviceCount( DeviceType device_type ) const noexcept
    {
        try
        {
            discover();

            std::lock_guard<std::mutex> lock( mutex_ );

            return static_cast<std::size_t>( std::ranges::count_if( registered_ids_,
                [device_type]( const DeviceId& id ) { return id.type == device_type; } ) );
        } catch ( ... )
        {
            return 0;
        }
    }
}
