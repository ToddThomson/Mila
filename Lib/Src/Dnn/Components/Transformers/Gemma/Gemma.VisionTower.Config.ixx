/**
 * @file Gemma.VisionTower.Config.ixx
 * @brief Geometry of Gemma 4 26B-A4B's vision tower.
 */

export module Dnn.Components.GemmaVisionTowerConfig;

import std;
import nlohmann.json;
import Dnn.ComponentConfig;
import Dnn.TensorTypes;
import Serialization.Metadata;
import Serialization.WeightsMetadata;

namespace Mila::Dnn
{
    using Serialization::SerializationMetadata;

    /**
     * @brief The widths and limits a GemmaVisionTower is built to, as its weights file states them.
     *
     * The defaults are Gemma 4 26B-A4B's.
     */
    export class GemmaVisionTowerConfig : public ComponentConfig
    {
    public:

        /// The side in pixels of one of the tower's own patches.
        template <typename Self>
        decltype(auto) withPatchSize( this Self&& self, dim_t patch_size )
        {
            self.patch_size_ = patch_size;
            return std::forward<Self>( self );
        }

        /// The side in patches of the square averaged into one soft token.
        template <typename Self>
        decltype(auto) withPoolingSize( this Self&& self, dim_t pooling_size )
        {
            self.pooling_size_ = pooling_size;
            return std::forward<Self>( self );
        }

        /// The tower's width and its attention heads, which divide it.
        template <typename Self>
        decltype(auto) withAttention( this Self&& self, dim_t embedding_dim, dim_t num_heads )
        {
            self.embedding_dim_ = embedding_dim;
            self.num_heads_ = num_heads;
            return std::forward<Self>( self );
        }

        /// The gated feed-forward's hidden width.
        template <typename Self>
        decltype(auto) withHiddenDimension( this Self&& self, dim_t hidden_dim )
        {
            self.hidden_dim_ = hidden_dim;
            return std::forward<Self>( self );
        }

        template <typename Self>
        decltype(auto) withNumLayers( this Self&& self, dim_t num_layers )
        {
            self.num_layers_ = num_layers;
            return std::forward<Self>( self );
        }

        /// Positions the table has along each axis, so the longest side of an image in the tower's patches.
        template <typename Self>
        decltype(auto) withPositionCount( this Self&& self, dim_t position_count )
        {
            self.position_count_ = position_count;
            return std::forward<Self>( self );
        }

        /// The most soft tokens one image is given, which the tower is built for.
        template <typename Self>
        decltype(auto) withMaxTokens( this Self&& self, dim_t max_tokens )
        {
            self.max_tokens_ = max_tokens;
            return std::forward<Self>( self );
        }

        /// The decoder's width, which a soft token has.
        template <typename Self>
        decltype(auto) withModelDim( this Self&& self, dim_t model_dim )
        {
            self.model_dim_ = model_dim;
            return std::forward<Self>( self );
        }

        template <typename Self>
        decltype(auto) withRoPETheta( this Self&& self, float theta )
        {
            self.rope_theta_ = theta;
            return std::forward<Self>( self );
        }

        template <typename Self>
        decltype(auto) withRMSNormEpsilon( this Self&& self, float epsilon )
        {
            self.rms_norm_epsilon_ = epsilon;
            return std::forward<Self>( self );
        }

        /**
         * @brief The geometry a tower's weights file carries (Tools/Converters/Gemma/convert_image.py).
         *
         * @throws std::invalid_argument When the file is not a vision tower's.
         */
        static GemmaVisionTowerConfig fromMetadata( const Serialization::WeightsMetadata& metadata )
        {
            if ( metadata.architecture != kArchitecture )
            {
                throw std::invalid_argument( std::format(
                    "GemmaVisionTowerConfig: the weights are '{}', not '{}'", metadata.architecture, kArchitecture ) );
            }

            const nlohmann::json& settings = metadata.settings;

            if ( !settings.contains( "image_rope_theta" ) || !settings[ "image_rope_theta" ].is_number() )
                throw std::invalid_argument( "GemmaVisionTowerConfig: the weights do not state 'image_rope_theta'" );

            GemmaVisionTowerConfig config;
            config.withPatchSize( setting( settings, "image_patch_size" ) )
                .withPoolingSize( setting( settings, "image_pooling_size" ) )
                .withAttention( setting( settings, "image_embedding_dim" ), setting( settings, "image_num_heads" ) )
                .withHiddenDimension( setting( settings, "image_hidden_dim" ) )
                .withNumLayers( setting( settings, "image_num_layers" ) )
                .withPositionCount( setting( settings, "image_position_count" ) )
                .withRoPETheta( settings[ "image_rope_theta" ].get<float>() )
                .withModelDim( static_cast<dim_t>( metadata.embedding_dim ) )
                .withRMSNormEpsilon( metadata.norm_epsilon );
            config.validate();

            return config;
        }

        dim_t getPatchSize() const noexcept { return patch_size_; }
        dim_t getPoolingSize() const noexcept { return pooling_size_; }
        dim_t getEmbeddingDim() const noexcept { return embedding_dim_; }
        dim_t getNumHeads() const noexcept { return num_heads_; }
        dim_t getHeadDim() const noexcept { return embedding_dim_ / num_heads_; }
        dim_t getHiddenDimension() const noexcept { return hidden_dim_; }
        dim_t getNumLayers() const noexcept { return num_layers_; }
        dim_t getPositionCount() const noexcept { return position_count_; }
        dim_t getMaxTokens() const noexcept { return max_tokens_; }
        dim_t getModelDim() const noexcept { return model_dim_; }
        float getRoPETheta() const noexcept { return rope_theta_; }
        float getRMSNormEpsilon() const noexcept { return rms_norm_epsilon_; }

        /// Values of one of the tower's patches: three colours for each of its pixels.
        dim_t getPatchDim() const noexcept
        {
            return 3 * patch_size_ * patch_size_;
        }

        /// The tower's patches averaged into one soft token.
        dim_t getPatchesPerToken() const noexcept
        {
            return pooling_size_ * pooling_size_;
        }

        void validate() const override
        {
            for ( const dim_t extent : { patch_size_, pooling_size_, embedding_dim_, num_heads_, hidden_dim_, num_layers_,
                      position_count_, max_tokens_, model_dim_ } )
            {
                if ( extent <= 0 )
                    throw std::invalid_argument( std::format( "GemmaVisionTowerConfig: every extent must be > 0: {}", toString() ) );
            }

            if ( embedding_dim_ % num_heads_ != 0 )
            {
                throw std::invalid_argument( std::format(
                    "GemmaVisionTowerConfig: {} heads do not divide a width of {}", num_heads_, embedding_dim_ ) );
            }

            if ( !( rms_norm_epsilon_ > 0.0f ) || !( rope_theta_ > 0.0f ) )
                throw std::invalid_argument( "GemmaVisionTowerConfig: the RMSNorm epsilon and the rotary theta must be > 0" );
        }

        SerializationMetadata toMetadata() const override
        {
            SerializationMetadata meta;
            meta.set( "image_patch_size", static_cast<std::int64_t>( patch_size_ ) )
                .set( "image_pooling_size", static_cast<std::int64_t>( pooling_size_ ) )
                .set( "image_embedding_dim", static_cast<std::int64_t>( embedding_dim_ ) )
                .set( "image_num_heads", static_cast<std::int64_t>( num_heads_ ) )
                .set( "image_hidden_dim", static_cast<std::int64_t>( hidden_dim_ ) )
                .set( "image_num_layers", static_cast<std::int64_t>( num_layers_ ) )
                .set( "image_position_count", static_cast<std::int64_t>( position_count_ ) )
                .set( "image_rope_theta", rope_theta_ )
                .set( "embedding_dim", static_cast<std::int64_t>( model_dim_ ) )
                .set( "norm_epsilon", rms_norm_epsilon_ );

            return meta;
        }

        void fromMetadata( const SerializationMetadata& meta ) override
        {
            for ( const auto& [key, target] : { std::pair{ "image_patch_size", &patch_size_ },
                      std::pair{ "image_pooling_size", &pooling_size_ }, std::pair{ "image_embedding_dim", &embedding_dim_ },
                      std::pair{ "image_num_heads", &num_heads_ }, std::pair{ "image_hidden_dim", &hidden_dim_ },
                      std::pair{ "image_num_layers", &num_layers_ }, std::pair{ "image_position_count", &position_count_ },
                      std::pair{ "embedding_dim", &model_dim_ } } )
            {
                if ( const auto v = meta.tryGetInt( key ) )
                    *target = static_cast<dim_t>( *v );
            }

            if ( const auto v = meta.tryGetFloat( "image_rope_theta" ) )
                rope_theta_ = *v;

            if ( const auto v = meta.tryGetFloat( "norm_epsilon" ) )
                rms_norm_epsilon_ = *v;
        }

        std::string toString() const override
        {
            return std::format( "patch_size={}, pooling_size={}, embedding_dim={}, heads={}, hidden_dim={}, layers={}, "
                "position_count={}, max_tokens={}, model_dim={}, rope_theta={}, rms_norm_epsilon={}", patch_size_, pooling_size_,
                embedding_dim_, num_heads_, hidden_dim_, num_layers_, position_count_, max_tokens_, model_dim_, rope_theta_,
                rms_norm_epsilon_ );
        }

        /// The architecture a tower's weights file names.
        static constexpr std::string_view kArchitecture = "gemma_vision_tower";

    private:
        dim_t patch_size_{ 16 };
        dim_t pooling_size_{ 3 };
        dim_t embedding_dim_{ 1152 };
        dim_t num_heads_{ 16 };
        dim_t hidden_dim_{ 4304 };
        dim_t num_layers_{ 27 };
        dim_t position_count_{ 10240 };
        // What Google's image processor gives an image unless told otherwise (its max_soft_tokens).
        dim_t max_tokens_{ 280 };
        dim_t model_dim_{ 2816 };
        float rope_theta_{ 100.0f };
        float rms_norm_epsilon_{ 1e-6f };

        static dim_t setting( const nlohmann::json& settings, const char* key )
        {
            if ( !settings.contains( key ) || !settings[ key ].is_number_integer() )
                throw std::invalid_argument( std::format( "GemmaVisionTowerConfig: the weights do not state '{}'", key ) );

            return settings[ key ].get<dim_t>();
        }
    };
}
