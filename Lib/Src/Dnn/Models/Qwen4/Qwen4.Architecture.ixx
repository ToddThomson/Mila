/**
 * @file Qwen4.Architecture.ixx
 * @brief What a manifest's "qwen4" names: the model type, its tokenizer, its chat template and the devices it runs on.
 */

export module Dnn.Models.Qwen4Architecture;

import std;
import Compute.DeviceType;
import Dnn.TensorDataType;
import Dnn.TensorTypes;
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

        static constexpr bool drafts = true;

        /// The most tokens the draft head proposes a round; it stops sooner where it is unsure (Dnn/Models/Qwen4/Qwen4-MoE.md 9,
        /// decision 7).
        static dim_t draftTokens( const std::filesystem::path& )
        {
            return 6;
        }

        template<Compute::DeviceType TDeviceType, TensorDataType TPrecision>
        using Model = Qwen4Model<TDeviceType, TPrecision>;

        /// The file is Qwen 3.8's; Qwen 4 encodes with it by rank.
        static std::shared_ptr<Data::BpeTokenizer> loadTokenizer( const std::filesystem::path& path )
        {
            return Data::BpeTokenizer::loadQwen4( path );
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
