/**
 * @file SharedExpertGate.Config.ixx
 * @brief Configuration for the shared expert's gate: the width of the token it reads.
 *
 * Qwen 4 35B-A3B gates its one shared expert with a single learned dot product per token (Specifications/Dnn/Models/Qwen4/Qwen4.md
 * section 3.5).
 */

export module Dnn.Components.SharedExpertGateConfig;

import std;
import Dnn.TensorTypes;
import Dnn.ComponentConfig;
import Serialization.Metadata;

namespace Mila::Dnn
{
    using Serialization::SerializationMetadata;

    export class SharedExpertGateConfig : public ComponentConfig
    {
    public:
        explicit SharedExpertGateConfig( dim_t hidden_size )
            : hidden_size_( hidden_size )
        {
            validate();
        }

        dim_t getHiddenSize() const noexcept { return hidden_size_; }

        void validate() const override
        {
            if ( hidden_size_ <= 0 )
            {
                throw std::invalid_argument( "SharedExpertGateConfig: hidden_size must be > 0" );
            }
        }

        SerializationMetadata toMetadata() const override
        {
            SerializationMetadata meta;
            meta.set( "hidden_size", static_cast<std::int64_t>( hidden_size_ ) );

            return meta;
        }

        void fromMetadata( const SerializationMetadata& meta ) override
        {
            if ( auto hidden_size = meta.tryGetInt( "hidden_size" ) )
            {
                hidden_size_ = static_cast<dim_t>( *hidden_size );
            }

            validate();
        }

        std::string toString() const override
        {
            return std::format( "SharedExpertGateConfig( hidden_size={} )", hidden_size_ );
        }

    private:
        dim_t hidden_size_;
    };
}
