/**
 * @file Qwen4.Architecture.ixx
 * @brief What a manifest's "qwen4" names: the model type, its tokenizer, its chat template and the devices it runs on.
 */

export module Dnn.Models.Qwen4Architecture;

import std;
import Compute.DeviceType;
import Dnn.TensorDataType;
import Dnn.Models.Conversation.Protocol;
import Dnn.Models.Qwen4Model;
import Dnn.Models.Qwen4ChatProtocol;
import Data.BpeTokenizer;

namespace Mila::Dnn
{
    /**
     * @brief Qwen 4's entry in the architecture list (Architectures.ixx, ModelHandle.md 3.3).
     */
    export struct Qwen4Architecture
    {
        /// What a manifest's `architecture` says.
        static constexpr std::string_view name = "qwen4";

        /// The chat templates this build renders, as a manifest's `architecture_version` names them.
        static constexpr std::array<std::string_view, 1> template_versions{ "4" };

        static constexpr bool drafts = false;

        /// CUDA alone: the n-gram and per-layer embeddings and the indexer have no Metal operation yet
        /// (Models/Qwen4-MoE.md 8, step 7), so the model type is not instantiated for any other device.
        static constexpr std::array<Compute::DeviceType, 1> device_types{ Compute::DeviceType::Cuda };

        template<Compute::DeviceType TDeviceType, TensorDataType TPrecision>
        using Model = Qwen4Model<TDeviceType, TPrecision>;

        /// Qwen 4's tokenizer is Qwen 3.8's.
        static std::shared_ptr<Data::BpeTokenizer> loadTokenizer( const std::filesystem::path& path )
        {
            return Data::BpeTokenizer::loadQwen( path );
        }

        /// One template, so a manifest that names no version means it. Null for any other.
        static std::unique_ptr<Conversation::Protocol> chatProtocol( std::string_view version )
        {
            if ( version.empty() || version == "4" )
            {
                return std::make_unique<Qwen4::Qwen4ChatProtocol>();
            }

            return nullptr;
        }
    };
}
