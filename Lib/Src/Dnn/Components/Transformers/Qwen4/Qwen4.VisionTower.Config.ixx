/**
 * @file Qwen4.VisionTower.Config.ixx
 * @brief Geometry of Qwen 4 35B-A3B's vision tower.
 */

export module Dnn.Components.Qwen4VisionTowerConfig;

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
     * @brief The widths and limits a Qwen4VisionTower is built to, as its weights file states them.
     *
     * The defaults are Qwen 4 35B-A3B's.
     */
    export class Qwen4VisionTowerConfig : public ComponentConfig
    {
    public:

        /// The side in pixels of one of the tower's own patches, and the frames it spans. A still image is every frame alike.
        template <typename Self>
        decltype(auto) withPatch( this Self&& self, dim_t patch_size, dim_t frames )
        {
            self.patch_size_ = patch_size;
            self.frames_ = frames;
            return std::forward<Self>( self );
        }

        /// The side in patches of the square merged into one soft token.
        template <typename Self>
        decltype(auto) withMergeSize( this Self&& self, dim_t merge_size )
        {
            self.merge_size_ = merge_size;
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

        /// The feed-forward's hidden width.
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

        /// The side of the square grid of learned positions, which is stretched over an image of any size.
        template <typename Self>
        decltype(auto) withPositionSide( this Self&& self, dim_t position_side )
        {
            self.position_side_ = position_side;
            return std::forward<Self>( self );
        }

        /// The most soft tokens one image is given.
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

        /// How many of a decoder head's rotated channel pairs turn by a soft token's row, and how many by its column; the rest
        /// turn by the image's place in the prompt.
        template <typename Self>
        decltype(auto) withDecoderPositionPairs( this Self&& self, dim_t row_pairs, dim_t column_pairs )
        {
            self.row_pairs_ = row_pairs;
            self.column_pairs_ = column_pairs;
            return std::forward<Self>( self );
        }

        template <typename Self>
        decltype(auto) withRoPETheta( this Self&& self, float theta )
        {
            self.rope_theta_ = theta;
            return std::forward<Self>( self );
        }

        template <typename Self>
        decltype(auto) withNormEpsilon( this Self&& self, float epsilon )
        {
            self.norm_epsilon_ = epsilon;
            return std::forward<Self>( self );
        }

        /**
         * @brief The geometry a tower's weights file carries (Tools/Converters/Qwen4/convert_image.py).
         *
         * @throws std::invalid_argument When the file is not a Qwen 4 vision tower's.
         */
        static Qwen4VisionTowerConfig fromMetadata( const Serialization::WeightsMetadata& metadata )
        {
            if ( metadata.architecture != kArchitecture )
            {
                throw std::invalid_argument( std::format(
                    "Qwen4VisionTowerConfig: the weights are '{}', not '{}'", metadata.architecture, kArchitecture ) );
            }

            const nlohmann::json& settings = metadata.settings;

            if ( !settings.contains( "image_rope_theta" ) || !settings[ "image_rope_theta" ].is_number() )
                throw std::invalid_argument( "Qwen4VisionTowerConfig: the weights do not state 'image_rope_theta'" );

            Qwen4VisionTowerConfig config;
            config.withPatch( setting( settings, "image_patch_size" ), setting( settings, "image_frames" ) )
                .withMergeSize( setting( settings, "image_merge_size" ) )
                .withAttention( setting( settings, "image_embedding_dim" ), setting( settings, "image_num_heads" ) )
                .withHiddenDimension( setting( settings, "image_hidden_dim" ) )
                .withNumLayers( setting( settings, "image_num_layers" ) )
                .withPositionSide( setting( settings, "image_position_side" ) )
                .withDecoderPositionPairs( setting( settings, "image_row_pairs" ), setting( settings, "image_column_pairs" ) )
                .withRoPETheta( settings[ "image_rope_theta" ].get<float>() )
                .withModelDim( static_cast<dim_t>( metadata.embedding_dim ) )
                .withNormEpsilon( metadata.norm_epsilon );
            config.validate();

            return config;
        }

        dim_t getPatchSize() const noexcept { return patch_size_; }
        dim_t getFrames() const noexcept { return frames_; }
        dim_t getMergeSize() const noexcept { return merge_size_; }
        dim_t getEmbeddingDim() const noexcept { return embedding_dim_; }
        dim_t getNumHeads() const noexcept { return num_heads_; }
        dim_t getHiddenDimension() const noexcept { return hidden_dim_; }
        dim_t getNumLayers() const noexcept { return num_layers_; }
        dim_t getPositionSide() const noexcept { return position_side_; }
        dim_t getMaxTokens() const noexcept { return max_tokens_; }
        dim_t getModelDim() const noexcept { return model_dim_; }
        dim_t getRowPairs() const noexcept { return row_pairs_; }
        dim_t getColumnPairs() const noexcept { return column_pairs_; }
        float getRoPETheta() const noexcept { return rope_theta_; }
        float getNormEpsilon() const noexcept { return norm_epsilon_; }

        /// Values of one of the tower's patches: three colours for each of its pixels, in each of its frames.
        dim_t getPatchDim() const noexcept
        {
            return 3 * frames_ * patch_size_ * patch_size_;
        }

        /// The tower's patches merged into one soft token.
        dim_t getPatchesPerToken() const noexcept
        {
            return merge_size_ * merge_size_;
        }

        void validate() const override
        {
            for ( const dim_t extent : { patch_size_, frames_, merge_size_, embedding_dim_, num_heads_, hidden_dim_, num_layers_,
                      position_side_, max_tokens_, model_dim_, row_pairs_, column_pairs_ } )
            {
                if ( extent <= 0 )
                    throw std::invalid_argument( std::format( "Qwen4VisionTowerConfig: every extent must be > 0: {}", toString() ) );
            }

            if ( embedding_dim_ % num_heads_ != 0 )
            {
                throw std::invalid_argument( std::format(
                    "Qwen4VisionTowerConfig: {} heads do not divide a width of {}", num_heads_, embedding_dim_ ) );
            }

            // The tower's output takes the place of the merger's normed patches.
            if ( model_dim_ > embedding_dim_ * getPatchesPerToken() )
            {
                throw std::invalid_argument( std::format( "Qwen4VisionTowerConfig: a soft token of {} is wider than its {} patches of {}",
                    model_dim_, getPatchesPerToken(), embedding_dim_ ) );
            }

            if ( !( norm_epsilon_ > 0.0f ) || !( rope_theta_ > 0.0f ) )
                throw std::invalid_argument( "Qwen4VisionTowerConfig: the norms' epsilon and the rotary theta must be > 0" );
        }

        SerializationMetadata toMetadata() const override
        {
            SerializationMetadata meta;
            meta.set( "image_patch_size", static_cast<std::int64_t>( patch_size_ ) )
                .set( "image_frames", static_cast<std::int64_t>( frames_ ) )
                .set( "image_merge_size", static_cast<std::int64_t>( merge_size_ ) )
                .set( "image_embedding_dim", static_cast<std::int64_t>( embedding_dim_ ) )
                .set( "image_num_heads", static_cast<std::int64_t>( num_heads_ ) )
                .set( "image_hidden_dim", static_cast<std::int64_t>( hidden_dim_ ) )
                .set( "image_num_layers", static_cast<std::int64_t>( num_layers_ ) )
                .set( "image_position_side", static_cast<std::int64_t>( position_side_ ) )
                .set( "image_row_pairs", static_cast<std::int64_t>( row_pairs_ ) )
                .set( "image_column_pairs", static_cast<std::int64_t>( column_pairs_ ) )
                .set( "image_rope_theta", rope_theta_ )
                .set( "embedding_dim", static_cast<std::int64_t>( model_dim_ ) )
                .set( "norm_epsilon", norm_epsilon_ );

            return meta;
        }

        void fromMetadata( const SerializationMetadata& meta ) override
        {
            for ( const auto& [key, target] : { std::pair{ "image_patch_size", &patch_size_ }, std::pair{ "image_frames", &frames_ },
                      std::pair{ "image_merge_size", &merge_size_ }, std::pair{ "image_embedding_dim", &embedding_dim_ },
                      std::pair{ "image_num_heads", &num_heads_ }, std::pair{ "image_hidden_dim", &hidden_dim_ },
                      std::pair{ "image_num_layers", &num_layers_ }, std::pair{ "image_position_side", &position_side_ },
                      std::pair{ "image_row_pairs", &row_pairs_ }, std::pair{ "image_column_pairs", &column_pairs_ },
                      std::pair{ "embedding_dim", &model_dim_ } } )
            {
                if ( const auto v = meta.tryGetInt( key ) )
                    *target = static_cast<dim_t>( *v );
            }

            if ( const auto v = meta.tryGetFloat( "image_rope_theta" ) )
                rope_theta_ = *v;

            if ( const auto v = meta.tryGetFloat( "norm_epsilon" ) )
                norm_epsilon_ = *v;
        }

        std::string toString() const override
        {
            return std::format( "patch_size={}, frames={}, merge_size={}, embedding_dim={}, heads={}, hidden_dim={}, layers={}, "
                "position_side={}, max_tokens={}, model_dim={}, row_pairs={}, column_pairs={}, rope_theta={}, norm_epsilon={}", patch_size_, frames_, merge_size_,
                embedding_dim_, num_heads_, hidden_dim_, num_layers_, position_side_, max_tokens_, model_dim_, row_pairs_,
                column_pairs_, rope_theta_,
                norm_epsilon_ );
        }

        /// The architecture a tower's weights file names.
        static constexpr std::string_view kArchitecture = "qwen4_vision_tower";

    private:
        dim_t patch_size_{ 16 };
        dim_t frames_{ 2 };
        dim_t merge_size_{ 2 };
        dim_t embedding_dim_{ 1152 };
        dim_t num_heads_{ 16 };
        dim_t hidden_dim_{ 4304 };
        dim_t num_layers_{ 27 };
        dim_t position_side_{ 48 };
        // Holds a 2560 x 1440 screen's 3,600; the model itself takes up to 16,384 (Qwen4-MoE.md 2.1).
        dim_t max_tokens_{ 4096 };
        dim_t model_dim_{ 2048 };
        dim_t row_pairs_{ 11 };
        dim_t column_pairs_{ 10 };
        float rope_theta_{ 10000.0f };
        float norm_epsilon_{ 1e-6f };

        static dim_t setting( const nlohmann::json& settings, const char* key )
        {
            if ( !settings.contains( key ) || !settings[ key ].is_number_integer() )
                throw std::invalid_argument( std::format( "Qwen4VisionTowerConfig: the weights do not state '{}'", key ) );

            return settings[ key ].get<dim_t>();
        }
    };
}
