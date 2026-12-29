/**
 * @file InstalledModel.cpp
 * @brief Which input besides text this build runs, asked of each architecture's own model. The interface is InstalledModel.ixx.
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

namespace Mila::Deployment
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;

    namespace
    {
        template<DeviceType TDeviceType>
        bool readsImagesOn( std::string_view architecture )
        {
            bool reads = false;

            Architectures::visit( architecture, [&]( auto named )
                {
                    using Architecture = typename decltype( named )::type;

                    if constexpr ( runsOnDevice<Architecture, TDeviceType>() )
                    {
                        using Model = typename Architecture::template Model<TDeviceType, DeviceTypeTraits<TDeviceType>::language_model_precision>;

                        if constexpr ( requires { Model::kReadsImages; } )
                            reads = Model::kReadsImages;
                    }
                } );

            return reads;
        }
    }

    bool isSupportedModality( std::string_view architecture, std::string_view modality, DeviceType device_type )
    {
        // No model's audio or video input is built.
        if ( modality != kImageModality )
            return false;

        switch ( device_type )
        {
        #ifdef MILA_HAS_CUDA
            case DeviceType::Cuda:
                return readsImagesOn<DeviceType::Cuda>( architecture );
        #endif

        #ifdef MILA_HAS_METAL
            case DeviceType::Metal:
                return readsImagesOn<DeviceType::Metal>( architecture );
        #endif

            default:
                return false;
        }
    }

    bool isSupportedModality( std::string_view architecture, std::string_view modality )
    {
        return isSupportedModality( architecture, modality, DeviceType::Cuda )
            || isSupportedModality( architecture, modality, DeviceType::Metal );
    }
}
