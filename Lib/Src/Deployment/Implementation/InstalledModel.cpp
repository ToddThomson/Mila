/**
 * @file InstalledModel.cpp
 * @brief Which pictures this build reads, asked of each architecture's own model. The interface is InstalledModel.ixx.
 */

module Deployment.InstalledModel;

import std;
import Compute.DeviceType;
import Compute.DeviceTypeTraits;
#ifdef MILA_HAS_CUDA
import Compute.DeviceTypeTraits.Cuda;
#endif
#ifdef MILA_HAS_METAL
import Compute.DeviceTypeTraits.Metal;
#endif
// Each family is instantiated here, so each backend's specializations must be visible from this file: MSVC does not
// complete one that is only reachable (TensorOps.ixx).
import Compute.OperationTraits;
import Dnn.TensorOps;
import Dnn.Components.MixtureOfExperts;
import Dnn.Models.Architectures;
import Distribution.ModelCapabilities;
import Distribution.ModelManifest;
import Serialization.WeightsReader;

namespace Mila::Deployment
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;

    namespace
    {
        template<DeviceType TDeviceType>
        bool readsImageWeightsOn( std::string_view architecture, std::string_view image_architecture )
        {
            bool reads = false;

            Architectures::visit( architecture, [&]( auto named )
                {
                    using Architecture = typename decltype( named )::type;

                    if constexpr ( runsOnDevice<Architecture, TDeviceType>() )
                    {
                        using Model = typename Architecture::template Model<TDeviceType, DeviceTypeTraits<TDeviceType>::language_model_precision>;

                        if constexpr ( requires { Model::readsImageWeights( image_architecture ); } )
                            reads = Model::readsImageWeights( image_architecture );
                    }
                } );

            return reads;
        }
    }

    bool readsImageWeights( std::string_view architecture, std::string_view image_architecture, DeviceType device_type )
    {
        switch ( device_type )
        {
        #ifdef MILA_HAS_CUDA
            case DeviceType::Cuda:
                return readsImageWeightsOn<DeviceType::Cuda>( architecture, image_architecture );
        #endif

        #ifdef MILA_HAS_METAL
            case DeviceType::Metal:
                return readsImageWeightsOn<DeviceType::Metal>( architecture, image_architecture );
        #endif

            default:
                return false;
        }
    }

    bool readsImageWeights( std::string_view architecture, std::string_view image_architecture )
    {
        return readsImageWeights( architecture, image_architecture, DeviceType::Cuda )
            || readsImageWeights( architecture, image_architecture, DeviceType::Metal );
    }

    std::optional<std::filesystem::path> InstalledModel::imageWeights() const
    {
        for ( const auto& file : stored_.record.files )
        {
            const auto path = stored_.file_paths.find( file.path );

            if ( file.role == kImageRole && path != stored_.file_paths.end() )
                return path->second;
        }

        return std::nullopt;
    }

    ModelCapabilities supportedCapabilities( ModelCapabilities declared, std::string_view architecture,
        const std::optional<std::filesystem::path>& images )
    {
        declared.modalities.clear();

        if ( images && readsImageWeights( architecture, Serialization::WeightsReader( *images ).getWeightsMetadata().architecture ) )
            declared.modalities.emplace_back( kImageModality );

        return declared;
    }

    ModelCapabilities InstalledModel::capabilities() const
    {
        try
        {
            return supportedCapabilities( stored_.record.capabilities, architecture(), imageWeights() );
        }
        catch ( const std::exception& )
        {
            return supportedCapabilities( stored_.record.capabilities, architecture(), std::nullopt );
        }
    }
}
