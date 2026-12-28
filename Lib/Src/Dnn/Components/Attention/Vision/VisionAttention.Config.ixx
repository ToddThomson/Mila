/**
 * @file VisionAttention.Config.ixx
 * @brief Configuration for a vision tower's attention: heads, scale and the rotary embedding over a patch's two axes.
 */

export module Dnn.Components.VisionAttentionConfig;

import std;
import Dnn.TensorTypes;
import Dnn.ComponentConfig;
import Dnn.Components.VisionRotaryLayout;
import Serialization.Metadata;

namespace Mila::Dnn
{
    using Serialization::SerializationMetadata;

    export class VisionAttentionConfig : public ComponentConfig
    {
    public:

        /**
         * @param model_dim The tower's width.
         * @param num_heads Its attention heads, which divide the width.
         */
        VisionAttentionConfig( dim_t model_dim, dim_t num_heads )
            : model_dim_( model_dim ), num_heads_( num_heads )
        {
        }

        template<typename Self>
        decltype(auto) withRotation( this Self&& self, VisionRotaryLayout layout, float theta )
        {
            self.rotary_layout_ = layout;
            self.rope_theta_ = theta;

            return std::forward<Self>( self );
        }

        /// What a score is multiplied by; unset, 1 / sqrt( head_dim ).
        template<typename Self>
        decltype(auto) withAttentionScale( this Self&& self, float scale )
        {
            self.attention_scale_ = scale;

            return std::forward<Self>( self );
        }

        dim_t getModelDim() const noexcept { return model_dim_; }
        dim_t getNumHeads() const noexcept { return num_heads_; }
        dim_t getHeadDim() const noexcept { return num_heads_ > 0 ? model_dim_ / num_heads_ : 0; }
        VisionRotaryLayout getRotaryLayout() const noexcept { return rotary_layout_; }
        float getRoPETheta() const noexcept { return rope_theta_; }

        float getAttentionScale() const noexcept
        {
            return attention_scale_.value_or( 1.0f / std::sqrt( static_cast<float>( getHeadDim() ) ) );
        }

        void validate() const override
        {
            if ( model_dim_ <= 0 || num_heads_ <= 0 || model_dim_ % num_heads_ != 0 || getHeadDim() % 4 != 0 )
            {
                throw std::invalid_argument( std::format(
                    "VisionAttentionConfig: {} heads must divide a width of {} into heads whose size is a multiple of 4",
                    num_heads_, model_dim_ ) );
            }

            if ( !( rope_theta_ > 0.0f ) || !( getAttentionScale() > 0.0f ) )
            {
                throw std::invalid_argument( "VisionAttentionConfig: theta and the attention scale must be > 0" );
            }
        }

        SerializationMetadata toMetadata() const override
        {
            SerializationMetadata meta;

            meta.set( "model_dim", static_cast<std::int64_t>( model_dim_ ) )
                .set( "num_heads", static_cast<std::int64_t>( num_heads_ ) )
                .set( "rotary_layout", static_cast<std::int64_t>( rotary_layout_ ) )
                .set( "rope_theta", rope_theta_ )
                .set( "attention_scale", getAttentionScale() );

            return meta;
        }

        void fromMetadata( const SerializationMetadata& meta ) override
        {
            for ( const auto& [key, target] : { std::pair{ "model_dim", &model_dim_ }, std::pair{ "num_heads", &num_heads_ } } )
            {
                if ( const auto v = meta.tryGetInt( key ) )
                    *target = static_cast<dim_t>( *v );
            }

            if ( const auto v = meta.tryGetInt( "rotary_layout" ) )
                rotary_layout_ = static_cast<VisionRotaryLayout>( *v );

            if ( const auto v = meta.tryGetFloat( "rope_theta" ) )
                rope_theta_ = *v;

            if ( const auto v = meta.tryGetFloat( "attention_scale" ) )
                attention_scale_ = *v;
        }

        std::string toString() const override
        {
            return std::format( "VisionAttentionConfig( model_dim={}, heads={} x {}, layout={}, theta={}, scale={} )", model_dim_,
                num_heads_, getHeadDim(), rotary_layout_ == VisionRotaryLayout::EachHalf ? "each half" : "whole head", rope_theta_,
                getAttentionScale() );
        }

    private:

        dim_t model_dim_{ 0 };
        dim_t num_heads_{ 0 };
        VisionRotaryLayout rotary_layout_{ VisionRotaryLayout::EachHalf };
        float rope_theta_{ 10000.0f };
        std::optional<float> attention_scale_;
    };
}
