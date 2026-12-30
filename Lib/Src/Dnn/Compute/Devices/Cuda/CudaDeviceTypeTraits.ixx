/**
 * @file CudaDeviceTypeTraits.ixx
 * @brief DeviceTypeTraits specialization for CUDA devices.
 *
 * Provides the canonical mapping from ::Mila::Dnn::Compute::DeviceType::Cuda
 * to the preferred memory resource type used for CUDA-backed tensors.
 */

export module Compute.DeviceTypeTraits.Cuda;

import std;
import Compute.DeviceTypeTraits;
import Compute.DeviceType;
import Dnn.TensorDataType;
import Compute.CudaDeviceMemoryResource;
import Compute.CudaPinnedMemoryResource;
import Compute.CudaWeightStaging;

namespace Mila::Dnn::Compute
{
    /**
     * @brief DeviceTypeTraits specialization for the CUDA device.
     *
     * Provides the canonical memory resource type for DeviceType::Cuda.
     *
     * Example:
     * @code
     * using MR = DeviceTypeTraits<DeviceType::Cuda>::memory_resource;
     * @endcode
     */
    template <>
    struct DeviceTypeTraits<DeviceType::Cuda> {
        using memory_resource = CudaDeviceMemoryResource;

        // Pinned, not pageable: it is both host- and device-accessible, so a transfer
        // through it is a direct DMA with no driver staging copy, and it stays readable
        // host-side for the serialization paths that need to look at the bytes.
        using host_staging_memory_resource = CudaPinnedMemoryResource;

        // Copies weights that wait in ordinary host memory to the card a part at a time, where memory is apart from the host's.
        using weight_staging = Cuda::CudaWeightStaging;

        // Every operation declares a backward pass here.
        static constexpr bool supports_training = true;

        // A card has memory of its own, so a large table can be kept in host memory instead and read across the bus.
        static constexpr bool memory_separate_from_host = true;

        // The precision a model opened by name runs at here (ModelHandle.md 10.7). Every card Mila builds for has BF16.
        static constexpr TensorDataType language_model_precision = TensorDataType::BF16;
    };
}