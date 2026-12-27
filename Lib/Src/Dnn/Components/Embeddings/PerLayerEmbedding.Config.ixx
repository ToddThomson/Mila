/**
 * @file PerLayerEmbedding.Config.ixx
 * @brief Configuration for Qwen 4's per-layer embedding: the stream geometry, the convolution, and its n-gram table.
 *
 * See Specifications/Dnn/Models/Qwen4/Qwen4.md section 3.4.
 */

export module Dnn.Components.PerLayerEmbeddingConfig;

import std;
import Dnn.TensorTypes;
import Dnn.ComponentConfig;
import Dnn.Components.NgramEmbeddingConfig;
import Serialization.Metadata;

namespace Mila::Dnn
{
    using Serialization::SerializationMetadata;

    export class PerLayerEmbeddingConfig : public ComponentConfig
    {
    public:
        /**
         * @param model_dim         H, the width of one residual stream.
         * @param streams           n, the stream count (Qwen 4: hc_count); the state is n * H wide.
         * @param ngram             The n-gram embedding the features come from; its embedding_dim is ple_embed_dim.
         * @param conv_kernel_width The depthwise convolution's taps (Qwen 4: ple_conv_kernel_size). Its dilation is the
         *                          n-gram size, as the reference sets it.
         */
        PerLayerEmbeddingConfig( dim_t model_dim, dim_t streams, NgramEmbeddingConfig ngram, dim_t conv_kernel_width )
            : model_dim_( model_dim ), streams_( streams ), ngram_( std::move( ngram ) ), conv_kernel_width_( conv_kernel_width )
        {
        }

        /// Epsilon of the three grouped norms (Qwen 4: rms_norm_eps).
        template<typename Self>
        decltype(auto) withEpsilon( this Self&& self, float epsilon )
        {
            self.epsilon_ = epsilon;

            return std::forward<Self>( self );
        }

        dim_t getModelDim() const noexcept { return model_dim_; }
        dim_t getStreams() const noexcept { return streams_; }
        const NgramEmbeddingConfig& getNgramConfig() const noexcept { return ngram_; }
        dim_t getConvKernelWidth() const noexcept { return conv_kernel_width_; }
        float getEpsilon() const noexcept { return epsilon_; }

        /// n * H, the width of the residual state.
        dim_t getStreamWidth() const noexcept { return streams_ * model_dim_; }

        /// The n-gram features' width, the projections' input (Qwen 4: ple_embed_dim).
        dim_t getEmbeddingDim() const noexcept { return ngram_.getEmbeddingDim(); }

        dim_t getConvDilation() const noexcept { return ngram_.getNgramSize(); }

        void validate() const override
        {
            ngram_.validate();

            if ( model_dim_ <= 0 )
            {
                throw std::invalid_argument( "PerLayerEmbeddingConfig: model_dim must be > 0" );
            }

            if ( streams_ <= 1 )
            {
                throw std::invalid_argument( std::format( "PerLayerEmbeddingConfig: streams must be > 1, got {}", streams_ ) );
            }

            if ( conv_kernel_width_ <= 0 )
            {
                throw std::invalid_argument( "PerLayerEmbeddingConfig: conv_kernel_width must be > 0" );
            }

            if ( !( epsilon_ > 0.0f ) )
            {
                throw std::invalid_argument( "PerLayerEmbeddingConfig: epsilon must be > 0" );
            }
        }

        SerializationMetadata toMetadata() const override
        {
            SerializationMetadata meta = ngram_.toMetadata();

            meta.set( "model_dim", static_cast<std::int64_t>( model_dim_ ) )
                .set( "streams", static_cast<std::int64_t>( streams_ ) )
                .set( "conv_kernel_width", static_cast<std::int64_t>( conv_kernel_width_ ) )
                .set( "epsilon", epsilon_ );

            return meta;
        }

        void fromMetadata( const SerializationMetadata& meta ) override
        {
            ngram_.fromMetadata( meta );

            if ( auto v = meta.tryGetInt( "model_dim" ) )
            {
                model_dim_ = static_cast<dim_t>( *v );
            }

            if ( auto v = meta.tryGetInt( "streams" ) )
            {
                streams_ = static_cast<dim_t>( *v );
            }

            if ( auto v = meta.tryGetInt( "conv_kernel_width" ) )
            {
                conv_kernel_width_ = static_cast<dim_t>( *v );
            }

            if ( auto v = meta.tryGetFloat( "epsilon" ) )
            {
                epsilon_ = *v;
            }
        }

        std::string toString() const override
        {
            std::ostringstream oss;
            oss << "PerLayerEmbeddingConfig( model_dim=" << model_dim_ << ", streams=" << streams_
                << ", conv_kernel_width=" << conv_kernel_width_ << ", epsilon=" << epsilon_ << ", " << ngram_.toString() << " )";

            return oss.str();
        }

    private:
        dim_t model_dim_{ 0 };
        dim_t streams_{ 0 };
        NgramEmbeddingConfig ngram_;
        dim_t conv_kernel_width_{ 0 };
        float epsilon_{ 1e-6f };
    };
}
