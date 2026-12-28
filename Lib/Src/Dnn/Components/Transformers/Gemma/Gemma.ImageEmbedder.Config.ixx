/**
 * @file Gemma.ImageEmbedder.Config.ixx
 * @brief Geometry of Gemma 4 12B's encoder-free image embedder.
 */

export module Dnn.Components.GemmaImageEmbedderConfig;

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
     * @brief The widths and limits a GemmaImageEmbedder is built to, as its weights file states them.
     *
     * The defaults are Gemma 4 12B's.
     */
    export class GemmaImageEmbedderConfig : public ComponentConfig
    {
    public:

        /// The side of one patch in pixels, which makes one soft token.
        template <typename Self>
        decltype(auto) withPatchSize( this Self&& self, dim_t patch_size )
        {
            self.patch_size_ = patch_size;
            return std::forward<Self>( self );
        }

        /// The width the patches are embedded in before the projection into the model's.
        template <typename Self>
        decltype(auto) withEmbeddingDim( this Self&& self, dim_t embedding_dim )
        {
            self.embedding_dim_ = embedding_dim;
            return std::forward<Self>( self );
        }

        /// Positions the table has along each axis, so the longest side of an image in patches.
        template <typename Self>
        decltype(auto) withPositionCount( this Self&& self, dim_t position_count )
        {
            self.position_count_ = position_count;
            return std::forward<Self>( self );
        }

        /// The most patches one image is given, which the embedder is built for: the soft tokens it may take of a prompt.
        template <typename Self>
        decltype(auto) withMaxPatches( this Self&& self, dim_t max_patches )
        {
            self.max_patches_ = max_patches;
            return std::forward<Self>( self );
        }

        /// The decoder's width, which a soft token has.
        template <typename Self>
        decltype(auto) withModelDim( this Self&& self, dim_t model_dim )
        {
            self.model_dim_ = model_dim;
            return std::forward<Self>( self );
        }

        /// Epsilon of the RMSNorm before the last projection; the three layer norms keep LayerNormConfig's.
        template <typename Self>
        decltype(auto) withRMSNormEpsilon( this Self&& self, float epsilon )
        {
            self.rms_norm_epsilon_ = epsilon;
            return std::forward<Self>( self );
        }

        /**
         * @brief The geometry an image weights file carries (Tools/Converters/Gemma/convert_image.py).
         *
         * @throws std::invalid_argument When the file is not an image embedder's.
         */
        static GemmaImageEmbedderConfig fromMetadata( const Serialization::WeightsMetadata& metadata )
        {
            if ( metadata.architecture != kArchitecture )
            {
                throw std::invalid_argument( std::format(
                    "GemmaImageEmbedderConfig: the weights are '{}', not '{}'", metadata.architecture, kArchitecture ) );
            }

            GemmaImageEmbedderConfig config;
            config.withPatchSize( setting( metadata.settings, "image_patch_size" ) )
                .withEmbeddingDim( setting( metadata.settings, "image_embedding_dim" ) )
                .withPositionCount( setting( metadata.settings, "image_position_count" ) )
                .withModelDim( static_cast<dim_t>( metadata.embedding_dim ) )
                .withRMSNormEpsilon( metadata.norm_epsilon );
            config.validate();

            return config;
        }

        dim_t getPatchSize() const noexcept { return patch_size_; }
        dim_t getEmbeddingDim() const noexcept { return embedding_dim_; }
        dim_t getPositionCount() const noexcept { return position_count_; }
        dim_t getMaxPatches() const noexcept { return max_patches_; }
        dim_t getModelDim() const noexcept { return model_dim_; }
        float getRMSNormEpsilon() const noexcept { return rms_norm_epsilon_; }

        /// Values of one patch: three colours for each of its pixels.
        dim_t getPatchDim() const noexcept
        {
            return 3 * patch_size_ * patch_size_;
        }

        void validate() const override
        {
            if ( patch_size_ <= 0 || embedding_dim_ <= 0 || position_count_ <= 0 || model_dim_ <= 0 )
            {
                throw std::invalid_argument( std::format(
                    "GemmaImageEmbedderConfig: patch size {}, embedding width {}, positions {} and model width {} must be > 0",
                    patch_size_, embedding_dim_, position_count_, model_dim_ ) );
            }

            if ( max_patches_ <= 0 )
                throw std::invalid_argument( "GemmaImageEmbedderConfig: an image must be given at least one patch" );

            if ( !( rms_norm_epsilon_ > 0.0f ) )
                throw std::invalid_argument( "GemmaImageEmbedderConfig: the RMSNorm epsilon must be > 0" );
        }

        SerializationMetadata toMetadata() const override
        {
            SerializationMetadata meta;
            meta.set( "image_patch_size", static_cast<std::int64_t>( patch_size_ ) )
                .set( "image_embedding_dim", static_cast<std::int64_t>( embedding_dim_ ) )
                .set( "image_position_count", static_cast<std::int64_t>( position_count_ ) )
                .set( "embedding_dim", static_cast<std::int64_t>( model_dim_ ) )
                .set( "norm_epsilon", rms_norm_epsilon_ );

            return meta;
        }

        void fromMetadata( const SerializationMetadata& meta ) override
        {
            if ( auto v = meta.tryGetInt( "image_patch_size" ) )
                patch_size_ = static_cast<dim_t>( *v );

            if ( auto v = meta.tryGetInt( "image_embedding_dim" ) )
                embedding_dim_ = static_cast<dim_t>( *v );

            if ( auto v = meta.tryGetInt( "image_position_count" ) )
                position_count_ = static_cast<dim_t>( *v );

            if ( auto v = meta.tryGetInt( "embedding_dim" ) )
                model_dim_ = static_cast<dim_t>( *v );

            if ( auto v = meta.tryGetFloat( "norm_epsilon" ) )
                rms_norm_epsilon_ = *v;
        }

        std::string toString() const override
        {
            return std::format( "patch_size={}, embedding_dim={}, position_count={}, model_dim={}, rms_norm_epsilon={}",
                patch_size_, embedding_dim_, position_count_, model_dim_, rms_norm_epsilon_ );
        }

        /// The architecture an image weights file names.
        static constexpr std::string_view kArchitecture = "gemma_image";

    private:
        dim_t patch_size_{ 48 };
        dim_t embedding_dim_{ 3840 };
        dim_t position_count_{ 1120 };
        // What Google's image processor gives an image unless told otherwise (its max_soft_tokens).
        dim_t max_patches_{ 280 };
        dim_t model_dim_{ 3840 };
        float rms_norm_epsilon_{ 1e-6f };

        static dim_t setting( const nlohmann::json& settings, const char* key )
        {
            if ( !settings.contains( key ) || !settings[ key ].is_number_integer() )
                throw std::invalid_argument( std::format( "GemmaImageEmbedderConfig: the weights do not state '{}'", key ) );

            return settings[ key ].get<dim_t>();
        }
    };
}
