/**
 * @file Qwen4.Config.ixx
 * @brief Network-level configuration for Qwen 4 networks: the four-stream residual, the per-layer embedding, the MoE.
 *
 * Specifications/Dnn/Models/Qwen4/Qwen4.md section 2 lists the geometry and Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md the 35B-A3B's.
 */

export module Dnn.Components.Qwen4Config;

import std;
import Dnn.TensorTypes;
import Dnn.ComponentConfig;
import Dnn.Components.NgramEmbeddingConfig;
import Dnn.Components.PerLayerEmbeddingConfig;
import Dnn.Components.GatedResidualConfig;
import Dnn.Components.RouterConfig;
import Dnn.Components.MixtureOfExpertsConfig;
import Dnn.Components.SharedExpertGateConfig;
import Dnn.Components.QsaIndexerConfig;
import Serialization.Metadata;
import nlohmann.json;

namespace Mila::Dnn
{
    using Serialization::SerializationMetadata;

    /**
     * @brief Qwen 4's geometry, set field by field from the weights' metadata.
     *
     * Nothing has a published default: every model of the family differs, so an unset field is refused by validate()
     * rather than filled. The gate functions are not here; they select types and ride the blocks' template parameters.
     * The per-layer embedding's hash constants are per layer, so each layer's n-gram config is held whole.
     */
    export class Qwen4Config : public ComponentConfig
    {
    public:
        /**
         * @param embedding_dim H, the width of one residual stream (HuggingFace hidden_size).
         * @param num_layers    DeltaNet and attention layers together.
         */
        Qwen4Config( dim_t embedding_dim, dim_t num_layers )
            : embedding_dim_( embedding_dim ), num_layers_( num_layers )
        {
            if ( embedding_dim <= 0 || num_layers <= 0 )
            {
                throw std::invalid_argument( "Qwen4Config: embedding_dim and num_layers must be > 0" );
            }
        }

        // ---- The vocabulary, the sequence and the norms ---------------------------------------------------------------

        template<typename Self>
        decltype(auto) withVocabularyLength( this Self&& self, dim_t vocab_size )
        {
            self.vocab_size_ = vocab_size;

            return std::forward<Self>( self );
        }

        template<typename Self>
        decltype(auto) withMaxSequenceLength( this Self&& self, dim_t max_seq_len )
        {
            self.max_seq_len_ = max_seq_len;

            return std::forward<Self>( self );
        }

        template<typename Self>
        decltype(auto) withRMSNormEpsilon( this Self&& self, float epsilon )
        {
            self.rms_norm_eps_ = epsilon;

            return std::forward<Self>( self );
        }

        template<typename Self>
        decltype(auto) withTieWordEmbeddings( this Self&& self, bool tie )
        {
            self.tie_word_embeddings_ = tie;

            return std::forward<Self>( self );
        }

        /// The token that pads the n-gram history and ends a segment.
        template<typename Self>
        decltype(auto) withEosTokenId( this Self&& self, std::int64_t eos_token_id )
        {
            self.eos_token_id_ = eos_token_id;

            return std::forward<Self>( self );
        }

        /// Positions the head evaluates per pass of a log-likelihood; a run capacity, not geometry, and not serialized.
        template<typename Self>
        decltype(auto) withLogLikelihoodWindow( this Self&& self, dim_t positions )
        {
            self.log_likelihood_window_ = positions;

            return std::forward<Self>( self );
        }

        /**
         * @brief The most tokens one decodeTokens() call takes, 1 to 8. Default 1: no multi-token decode.
         *
         * A draft of K tokens is checked by one call over K + 1 (Gemma4Mtp.md 4.7). It sizes the final mixer, the
         * head's logit rows and the attention's decode output. A run capacity, not geometry, and not serialized.
         */
        template<typename Self>
        decltype(auto) withDecodeTokens( this Self&& self, dim_t tokens )
        {
            if ( tokens < 1 || tokens > 8 )
                throw std::invalid_argument( std::format( "Qwen4Config: decode_tokens must be 1 to 8, got {}", tokens ) );

            self.decode_tokens_ = tokens;

            return std::forward<Self>( self );
        }

        /**
         * @brief How many of the vocabulary's first ids a draft head chooses among while a conversation keeps to them.
         *        Default 81,920; a vocabulary no larger is drafted from whole.
         *
         * A byte-pair vocabulary is numbered in the order its merges were learned, so the common tokens come first
         * (Dnn/Models/Qwen4/Qwen4-MoE.md 9, decision 7). A run capacity, not geometry, and not serialized.
         */
        template<typename Self>
        decltype(auto) withDraftVocabulary( this Self&& self, dim_t tokens )
        {
            if ( tokens < 1 )
                throw std::invalid_argument( std::format( "Qwen4Config: draft_vocabulary must be at least 1, got {}", tokens ) );

            self.draft_vocabulary_ = tokens;

            return std::forward<Self>( self );
        }

        // ---- Attention layers ------------------------------------------------------------------------------------------

        template<typename Self>
        decltype(auto) withAttention( this Self&& self, dim_t num_heads, dim_t num_kv_heads, dim_t head_dim )
        {
            self.num_heads_ = num_heads;
            self.num_kv_heads_ = num_kv_heads;
            self.head_dim_ = head_dim;

            return std::forward<Self>( self );
        }

        /// Whether the query projection emits [query | gate]; every Qwen 4 sets it.
        template<typename Self>
        decltype(auto) withAttentionOutputGate( this Self&& self, bool attention_output_gate )
        {
            self.attention_output_gate_ = attention_output_gate;

            return std::forward<Self>( self );
        }

        template<typename Self>
        decltype(auto) withRoPE( this Self&& self, float theta, float partial_rotary_factor )
        {
            self.rope_theta_ = theta;
            self.partial_rotary_factor_ = partial_rotary_factor;

            return std::forward<Self>( self );
        }

        /// The 0-based indices of the attention layers; every other layer is DeltaNet. Listed, as the weights list them.
        template<typename Self>
        decltype(auto) withFullAttentionLayers( this Self&& self, std::vector<dim_t> layers )
        {
            self.full_attention_layers_ = std::move( layers );

            return std::forward<Self>( self );
        }

        /// The sparse-attention indexer: heads, head width, tokens kept, and the compression. A budget of 0 leaves the
        /// full-attention layers dense.
        template<typename Self>
        decltype(auto) withIndexer( this Self&& self, dim_t num_heads, dim_t head_dim, dim_t budget, dim_t compress_ratio )
        {
            self.indexer_num_heads_ = num_heads;
            self.indexer_head_dim_ = head_dim;
            self.indexer_budget_ = budget;
            self.indexer_compress_ratio_ = compress_ratio;

            return std::forward<Self>( self );
        }

        // ---- DeltaNet layers -------------------------------------------------------------------------------------------

        template<typename Self>
        decltype(auto) withDeltaNet( this Self&& self, dim_t num_key_heads, dim_t num_value_heads, dim_t head_dim,
            dim_t conv_kernel_dim )
        {
            self.linear_num_key_heads_ = num_key_heads;
            self.linear_num_value_heads_ = num_value_heads;
            self.linear_head_dim_ = head_dim;
            self.linear_conv_kernel_dim_ = conv_kernel_dim;

            return std::forward<Self>( self );
        }

        // ---- The gated residual ----------------------------------------------------------------------------------------

        /// n streams of width H (hc_count) read through a mixer of inner width rank (hc_lowrank).
        template<typename Self>
        decltype(auto) withStreams( this Self&& self, dim_t streams, dim_t rank )
        {
            self.streams_ = streams;
            self.stream_rank_ = rank;

            return std::forward<Self>( self );
        }

        // ---- The per-layer embedding ----------------------------------------------------------------------------------

        /**
         * @brief Adds the per-layer embedding injected before the 0-based layer @p layer.
         *
         * @param layer             The 0-based layer the embedding is injected before.
         * @param ngram           That layer's n-gram embedding, its hash constants included.
         * @param conv_kernel_width ple_conv_kernel_size.
         */
        template<typename Self>
        decltype(auto) withPerLayerEmbedding( this Self&& self, dim_t layer, NgramEmbeddingConfig ngram, dim_t conv_kernel_width )
        {
            self.per_layer_embeddings_.insert_or_assign( layer, PerLayerEmbeddingEntry{ std::move( ngram ), conv_kernel_width } );

            return std::forward<Self>( self );
        }

        // ---- The feed-forward ------------------------------------------------------------------------------------------

        /**
         * @brief The routed experts and the one shared expert.
         *
         * @param num_experts              Routed experts in the bank.
         * @param top_k                    Experts each token runs.
         * @param expert_hidden_dim        A routed expert's intermediate width (moe_intermediate_size).
         * @param shared_expert_hidden_dim The shared expert's intermediate width.
         * @param normalize_top_k Whether the selected weights are renormalized; every Qwen 4 does, and the router only
         *                        selects that way, so false is refused.
         */
        template<typename Self>
        decltype(auto) withMixtureOfExperts( this Self&& self, dim_t num_experts, dim_t top_k, dim_t expert_hidden_dim,
            dim_t shared_expert_hidden_dim, bool normalize_top_k = true )
        {
            self.num_experts_ = num_experts;
            self.top_k_experts_ = top_k;
            self.expert_hidden_dim_ = expert_hidden_dim;
            self.shared_expert_hidden_dim_ = shared_expert_hidden_dim;
            self.normalize_top_k_ = normalize_top_k;

            return std::forward<Self>( self );
        }

        // ---- From the weights: below the setters, whose deduced return types it needs --------------------------------

        /**
         * @brief The geometry a Qwen 4 weights file declares, read from its model settings (WeightsReader::getModelSettings).
         *
         * Reads the converter's keys (Tools/Converters/Qwen4/convert_weights.py, qwen4_mila_metadata), the per-layer
         * embeddings' hash constants and table rows included. The log-likelihood window is a run capacity, not
         * geometry, and keeps its default.
         *
         * @throws std::runtime_error when the architecture is not qwen4, a key is missing or of the wrong kind, or the
         *         file declares what this network does not build: a dense feed-forward, or a DeltaNet gate other than
         *         sigmoid.
         */
        static Qwen4Config fromModelSettings( const nlohmann::json& settings )
        {
            auto value = [&]( const std::string& key ) -> const nlohmann::json&
            {
                const auto found = settings.find( key );

                if ( found == settings.end() )
                {
                    throw std::runtime_error( std::format( "Qwen4Config: the weights' settings have no '{}'", key ) );
                }

                return *found;
            };

            auto integer = [&]( const std::string& key ) -> std::int64_t
            {
                const auto& entry = value( key );

                if ( !entry.is_number_integer() )
                {
                    throw std::runtime_error( std::format( "Qwen4Config: '{}' is not an integer", key ) );
                }

                return entry.get<std::int64_t>();
            };

            auto dimension = [&]( const std::string& key ) -> dim_t
            {
                return static_cast<dim_t>( integer( key ) );
            };

            auto number = [&]( const std::string& key ) -> float
            {
                const auto& entry = value( key );

                if ( !entry.is_number() )
                {
                    throw std::runtime_error( std::format( "Qwen4Config: '{}' is not a number", key ) );
                }

                return static_cast<float>( entry.get<double>() );
            };

            auto boolean = [&]( const std::string& key ) -> bool
            {
                const auto& entry = value( key );

                if ( !entry.is_boolean() )
                {
                    throw std::runtime_error( std::format( "Qwen4Config: '{}' is not true or false", key ) );
                }

                return entry.get<bool>();
            };

            auto text = [&]( const std::string& key ) -> std::string
            {
                const auto& entry = value( key );

                if ( !entry.is_string() )
                {
                    throw std::runtime_error( std::format( "Qwen4Config: '{}' is not a string", key ) );
                }

                return entry.get<std::string>();
            };

            // "a,b,c", the converter's encoding of a list; an empty string is an empty list.
            auto integers = [&]( const std::string& key )
            {
                return NgramEmbeddingConfig::splitIntegers( text( key ) );
            };

            if ( const std::string architecture = text( "architecture" ); architecture != "qwen4" )
            {
                throw std::runtime_error( std::format( "Qwen4Config: the weights are '{}', not qwen4", architecture ) );
            }

            if ( !boolean( "mixture_of_experts" ) )
            {
                throw std::runtime_error( "Qwen4Config: the weights have a dense feed-forward, which this network does not build" );
            }

            if ( const std::string gate = text( "linear_output_gate" ); gate != "sigmoid" )
            {
                throw std::runtime_error( std::format(
                    "Qwen4Config: the DeltaNet's output gate is '{}'; this network builds sigmoid", gate ) );
            }

            std::vector<dim_t> full_attention_layers;

            for ( const std::int64_t layer : integers( "full_attention_layers" ) )
            {
                full_attention_layers.push_back( static_cast<dim_t>( layer ) );
            }

            const std::int64_t eos_token_id = integer( "eos_token_id" );

            Qwen4Config config( dimension( "embedding_dim" ), dimension( "num_layers" ) );

            config.withVocabularyLength( dimension( "vocab_size" ) )
                .withMaxSequenceLength( dimension( "max_seq_length" ) )
                .withRMSNormEpsilon( number( "norm_epsilon" ) )
                .withTieWordEmbeddings( boolean( "tie_word_embeddings" ) )
                .withEosTokenId( eos_token_id )
                .withAttention( dimension( "num_heads" ), dimension( "num_kv_heads" ), dimension( "head_dim" ) )
                .withAttentionOutputGate( boolean( "attention_output_gate" ) )
                .withRoPE( number( "rope_theta" ), number( "partial_rotary_factor" ) )
                .withFullAttentionLayers( std::move( full_attention_layers ) )
                .withIndexer( dimension( "indexer_num_heads" ), dimension( "indexer_head_dim" ), dimension( "indexer_budget" ),
                    dimension( "indexer_compress_ratio" ) )
                .withDeltaNet( dimension( "linear_num_key_heads" ), dimension( "linear_num_value_heads" ),
                    dimension( "linear_head_dim" ), dimension( "linear_conv_kernel_dim" ) )
                .withStreams( dimension( "hc_count" ), dimension( "hc_lowrank" ) )
                .withMixtureOfExperts( dimension( "num_experts" ), dimension( "top_k_experts" ), dimension( "expert_hidden_dim" ),
                    dimension( "shared_expert_hidden_dim" ), boolean( "normalize_top_k" ) );

            for ( const std::int64_t layer : integers( "ple_layers" ) )
            {
                const std::string prefix = std::format( "ple_layer_{}_", layer );

                auto ngram = NgramEmbeddingConfig( dimension( "ngram_size" ), dimension( "ngram_heads_per_order" ),
                    dimension( "ple_embed_dim" ), eos_token_id )
                    .withHashConstants( integers( prefix + "multipliers" ), integers( prefix + "head_vocab_sizes" ),
                        integers( prefix + "head_offsets" ), dimension( prefix + "table_rows" ) );

                config.withPerLayerEmbedding( static_cast<dim_t>( layer ), std::move( ngram ), dimension( "ple_conv_kernel_size" ) );
            }

            config.validate();

            return config;
        }

        // ---- Accessors -------------------------------------------------------------------------------------------------

        dim_t getModelDim() const noexcept { return embedding_dim_; }
        dim_t getNumLayers() const noexcept { return num_layers_; }
        dim_t getVocabSize() const noexcept { return vocab_size_; }
        dim_t getMaxSequenceLength() const noexcept { return max_seq_len_; }
        float getRMSNormEpsilon() const noexcept { return rms_norm_eps_; }
        bool getTieWordEmbeddings() const noexcept { return tie_word_embeddings_; }
        std::int64_t getEosTokenId() const noexcept { return eos_token_id_; }
        dim_t getLogLikelihoodWindow() const noexcept { return log_likelihood_window_; }
        dim_t getDecodeTokens() const noexcept { return decode_tokens_; }
        dim_t getDraftVocabulary() const noexcept { return std::min( draft_vocabulary_, vocab_size_ ); }

        dim_t getNumHeads() const noexcept { return num_heads_; }
        dim_t getNumKVHeads() const noexcept { return num_kv_heads_; }
        dim_t getHeadDim() const noexcept { return head_dim_; }
        bool hasAttentionOutputGate() const noexcept { return attention_output_gate_; }
        float getRoPETheta() const noexcept { return rope_theta_; }
        float getPartialRotaryFactor() const noexcept { return partial_rotary_factor_; }
        const std::vector<dim_t>& getFullAttentionLayers() const noexcept { return full_attention_layers_; }

        dim_t getIndexerNumHeads() const noexcept { return indexer_num_heads_; }
        dim_t getIndexerHeadDim() const noexcept { return indexer_head_dim_; }
        dim_t getIndexerBudget() const noexcept { return indexer_budget_; }
        dim_t getIndexerCompressRatio() const noexcept { return indexer_compress_ratio_; }

        /// Whether the full-attention layers select their keys (Qwen4.md 3.3); every converted Qwen 4 does.
        bool hasIndexer() const noexcept { return indexer_budget_ > 0; }

        /// The most keys one query attends with the indexer: the budget plus the open block's tail, 0 without it.
        dim_t getSelectedKeys() const noexcept
        {
            return hasIndexer() ? indexer_budget_ + indexer_compress_ratio_ - 1 : 0;
        }

        /// The indexer's own geometry. Its queries and compressed keys rotate the attention's leading channels at its
        /// theta: the reference hands the indexer the attention's cos/sin, confirmed against the tiny capture.
        QsaIndexerConfig getIndexerConfig() const
        {
            return QsaIndexerConfig( embedding_dim_, indexer_num_heads_, indexer_head_dim_, indexer_budget_,
                    indexer_compress_ratio_, max_seq_len_ )
                .withRotation( getRotaryDim(), rope_theta_ )
                .withEpsilon( rms_norm_eps_ );
        }

        dim_t getLinearNumKeyHeads() const noexcept { return linear_num_key_heads_; }
        dim_t getLinearNumValueHeads() const noexcept { return linear_num_value_heads_; }
        dim_t getLinearHeadDim() const noexcept { return linear_head_dim_; }
        dim_t getLinearConvKernelDim() const noexcept { return linear_conv_kernel_dim_; }

        dim_t getStreams() const noexcept { return streams_; }
        dim_t getStreamRank() const noexcept { return stream_rank_; }

        dim_t getNumExperts() const noexcept { return num_experts_; }
        dim_t getTopKExperts() const noexcept { return top_k_experts_; }
        dim_t getExpertHiddenDimension() const noexcept { return expert_hidden_dim_; }
        dim_t getSharedExpertHiddenDimension() const noexcept { return shared_expert_hidden_dim_; }

        // ---- Derived geometry ------------------------------------------------------------------------------------------

        /// n * H, the width of the residual state between layers.
        dim_t getStreamWidth() const noexcept { return streams_ * embedding_dim_; }

        bool isFullAttentionLayer( dim_t layer ) const noexcept
        {
            return std::ranges::find( full_attention_layers_, layer ) != full_attention_layers_.end();
        }

        dim_t getNumFullAttentionLayers() const noexcept { return static_cast<dim_t>( full_attention_layers_.size() ); }

        /// Rotated dimensions, partial_rotary_factor * head_dim truncated to an even count.
        dim_t getRotaryDim() const noexcept
        {
            const dim_t rotary = static_cast<dim_t>( partial_rotary_factor_ * static_cast<float>( head_dim_ ) );

            return rotary - rotary % 2;
        }

        /// The attention output, what o_proj reads: num_heads * head_dim.
        dim_t getQProjectionWidth() const noexcept { return num_heads_ * head_dim_; }

        dim_t getKVProjectionWidth() const noexcept { return num_kv_heads_ * head_dim_; }

        /// The fused projection's width, [query | gate] then key and value.
        dim_t getPackedQKVWidth() const noexcept
        {
            return ( attention_output_gate_ ? 2 : 1 ) * getQProjectionWidth() + 2 * getKVProjectionWidth();
        }

        /// The width the attention operation itself validates against: no gate half.
        dim_t getAttentionPackedQKVWidth() const noexcept { return getQProjectionWidth() + 2 * getKVProjectionWidth(); }

        dim_t getDeltaNetKeyWidth() const noexcept { return linear_num_key_heads_ * linear_head_dim_; }
        dim_t getDeltaNetValueWidth() const noexcept { return linear_num_value_heads_ * linear_head_dim_; }

        bool hasPerLayerEmbedding( dim_t layer ) const noexcept { return per_layer_embeddings_.contains( layer ); }

        std::vector<dim_t> getPerLayerEmbeddingLayers() const
        {
            std::vector<dim_t> layers;

            for ( const auto& [ layer, entry ] : per_layer_embeddings_ )
            {
                layers.push_back( layer );
            }

            return layers;
        }

        PerLayerEmbeddingConfig getPerLayerEmbeddingConfig( dim_t layer ) const
        {
            const auto found = per_layer_embeddings_.find( layer );

            if ( found == per_layer_embeddings_.end() )
            {
                throw std::out_of_range( std::format( "Qwen4Config: layer {} has no per-layer embedding", layer ) );
            }

            return PerLayerEmbeddingConfig( embedding_dim_, streams_, found->second.ngram, found->second.conv_kernel_width )
                .withEpsilon( rms_norm_eps_ );
        }

        /// A layer's residual around a sublayer: reads the streams, then injects the sublayer's output.
        GatedResidualConfig getResidualConfig() const
        {
            return GatedResidualConfig( embedding_dim_, streams_, stream_rank_ ).withEpsilon( rms_norm_eps_ );
        }

        /// The read-only residual that ends the network and feeds lm_head.
        GatedResidualConfig getFinalMixerConfig() const
        {
            return GatedResidualConfig( embedding_dim_, streams_, stream_rank_ ).withInjection( false ).withEpsilon( rms_norm_eps_ );
        }

        RouterConfig getRouterConfig() const
        {
            return RouterConfig( embedding_dim_, num_experts_, top_k_experts_ ).withLearnedScales( false );
        }

        MixtureOfExpertsConfig getExpertsConfig() const
        {
            return MixtureOfExpertsConfig( embedding_dim_, expert_hidden_dim_, num_experts_, top_k_experts_ );
        }

        SharedExpertGateConfig getSharedExpertGateConfig() const
        {
            return SharedExpertGateConfig( embedding_dim_ );
        }

        // ---- Validation ------------------------------------------------------------------------------------------------

        void validate() const override
        {
            auto require = []( bool holds, std::string_view what )
            {
                if ( !holds )
                {
                    throw std::invalid_argument( std::format( "Qwen4Config: {}", what ) );
                }
            };

            require( vocab_size_ > 0, "vocab_size must be > 0" );
            require( max_seq_len_ > 0, "max_seq_len must be > 0" );
            require( rms_norm_eps_ > 0.0f, "rms_norm_eps must be > 0" );
            require( eos_token_id_ >= 0 && eos_token_id_ < vocab_size_, "eos_token_id must lie in the vocabulary" );
            require( log_likelihood_window_ > 0, "log_likelihood_window must be > 0" );

            require( num_heads_ > 0 && num_kv_heads_ > 0 && head_dim_ > 0, "the attention's heads and head_dim must be > 0" );
            require( num_heads_ % num_kv_heads_ == 0, "num_heads must be divisible by num_kv_heads" );
            require( head_dim_ % 2 == 0, "head_dim must be even (RoPE pairs dimensions)" );
            require( rope_theta_ > 0.0f, "rope_theta must be > 0" );
            require( partial_rotary_factor_ > 0.0f && partial_rotary_factor_ <= 1.0f, "partial_rotary_factor must be in (0, 1]" );
            require( getRotaryDim() > 0, "partial_rotary_factor * head_dim resolves to no rotated dimensions" );

            require( !full_attention_layers_.empty(), "full_attention_layers must name at least one layer" );

            for ( const dim_t layer : full_attention_layers_ )
            {
                require( layer >= 0 && layer < num_layers_, "a full-attention layer lies outside the network" );
            }

            require( linear_num_key_heads_ > 0 && linear_num_value_heads_ > 0 && linear_head_dim_ > 0,
                "the DeltaNet's heads and head_dim must be > 0" );
            require( linear_num_value_heads_ % linear_num_key_heads_ == 0,
                "linear_num_value_heads must be divisible by linear_num_key_heads" );
            require( linear_conv_kernel_dim_ > 0, "linear_conv_kernel_dim must be > 0" );

            require( streams_ > 0 && stream_rank_ > 0, "hc_count and hc_lowrank must be > 0" );

            if ( hasIndexer() )
            {
                getIndexerConfig().validate();
            }

            for ( const auto& [ layer, entry ] : per_layer_embeddings_ )
            {
                require( layer >= 0 && layer < num_layers_, "a per-layer embedding lies outside the network" );
                getPerLayerEmbeddingConfig( layer ).validate();
            }

            require( num_experts_ > 0 && top_k_experts_ > 0 && top_k_experts_ <= num_experts_,
                "top_k_experts must lie in [1, num_experts]" );
            require( expert_hidden_dim_ > 0 && shared_expert_hidden_dim_ > 0, "the experts' widths must be > 0" );
            require( normalize_top_k_, "the router renormalizes the selected weights; normalize_top_k false is not supported" );
        }

        // ---- Serialization ---------------------------------------------------------------------------------------------

        /// The scalar geometry. The per-layer embeddings' constants travel in the weights' own metadata, not here.
        SerializationMetadata toMetadata() const override
        {
            SerializationMetadata meta;

            meta.set( "embedding_dim", static_cast<std::int64_t>( embedding_dim_ ) )
                .set( "num_layers", static_cast<std::int64_t>( num_layers_ ) )
                .set( "vocab_size", static_cast<std::int64_t>( vocab_size_ ) )
                .set( "max_seq_len", static_cast<std::int64_t>( max_seq_len_ ) )
                .set( "rms_norm_eps", static_cast<double>( rms_norm_eps_ ) )
                .set( "tie_word_embeddings", tie_word_embeddings_ )
                .set( "eos_token_id", eos_token_id_ )
                .set( "num_heads", static_cast<std::int64_t>( num_heads_ ) )
                .set( "num_kv_heads", static_cast<std::int64_t>( num_kv_heads_ ) )
                .set( "head_dim", static_cast<std::int64_t>( head_dim_ ) )
                .set( "attention_output_gate", attention_output_gate_ )
                .set( "rope_theta", static_cast<double>( rope_theta_ ) )
                .set( "partial_rotary_factor", static_cast<double>( partial_rotary_factor_ ) )
                .set( "linear_num_key_heads", static_cast<std::int64_t>( linear_num_key_heads_ ) )
                .set( "linear_num_value_heads", static_cast<std::int64_t>( linear_num_value_heads_ ) )
                .set( "linear_head_dim", static_cast<std::int64_t>( linear_head_dim_ ) )
                .set( "linear_conv_kernel_dim", static_cast<std::int64_t>( linear_conv_kernel_dim_ ) )
                .set( "hc_count", static_cast<std::int64_t>( streams_ ) )
                .set( "hc_lowrank", static_cast<std::int64_t>( stream_rank_ ) )
                .set( "num_experts", static_cast<std::int64_t>( num_experts_ ) )
                .set( "top_k_experts", static_cast<std::int64_t>( top_k_experts_ ) )
                .set( "expert_hidden_dim", static_cast<std::int64_t>( expert_hidden_dim_ ) )
                .set( "shared_expert_hidden_dim", static_cast<std::int64_t>( shared_expert_hidden_dim_ ) );

            return meta;
        }

        void fromMetadata( const SerializationMetadata& meta ) override
        {
            auto read = [&]( const char* key, dim_t& field )
            {
                if ( auto value = meta.tryGetInt( key ) )
                {
                    field = static_cast<dim_t>( *value );
                }
            };

            auto readFloat = [&]( const char* key, float& field )
            {
                if ( auto value = meta.tryGetFloat( key ) )
                {
                    field = static_cast<float>( *value );
                }
            };

            auto readBool = [&]( const char* key, bool& field )
            {
                if ( auto value = meta.tryGetBool( key ) )
                {
                    field = *value;
                }
            };

            read( "embedding_dim", embedding_dim_ );
            read( "num_layers", num_layers_ );
            read( "vocab_size", vocab_size_ );
            read( "max_seq_len", max_seq_len_ );
            readFloat( "rms_norm_eps", rms_norm_eps_ );
            readBool( "tie_word_embeddings", tie_word_embeddings_ );

            if ( auto value = meta.tryGetInt( "eos_token_id" ) )
            {
                eos_token_id_ = *value;
            }

            read( "num_heads", num_heads_ );
            read( "num_kv_heads", num_kv_heads_ );
            read( "head_dim", head_dim_ );
            readBool( "attention_output_gate", attention_output_gate_ );
            readFloat( "rope_theta", rope_theta_ );
            readFloat( "partial_rotary_factor", partial_rotary_factor_ );
            read( "linear_num_key_heads", linear_num_key_heads_ );
            read( "linear_num_value_heads", linear_num_value_heads_ );
            read( "linear_head_dim", linear_head_dim_ );
            read( "linear_conv_kernel_dim", linear_conv_kernel_dim_ );
            read( "hc_count", streams_ );
            read( "hc_lowrank", stream_rank_ );
            read( "num_experts", num_experts_ );
            read( "top_k_experts", top_k_experts_ );
            read( "expert_hidden_dim", expert_hidden_dim_ );
            read( "shared_expert_hidden_dim", shared_expert_hidden_dim_ );
        }

        std::string toString() const override
        {
            return std::format(
                "Qwen4Config( H={}, layers={} ({} attention), vocab={}, streams={} rank {}, heads={}/{} x {}, "
                "deltanet={}/{} x {}, experts={} top {} width {}, shared width {}, per-layer embeddings={} )",
                embedding_dim_, num_layers_, getNumFullAttentionLayers(), vocab_size_, streams_, stream_rank_,
                num_heads_, num_kv_heads_, head_dim_, linear_num_key_heads_, linear_num_value_heads_, linear_head_dim_,
                num_experts_, top_k_experts_, expert_hidden_dim_, shared_expert_hidden_dim_, per_layer_embeddings_.size() );
        }

    private:
        // A layer's n-gram embedding and convolution width; used only here, so not a type of its own.
        struct PerLayerEmbeddingEntry
        {
            NgramEmbeddingConfig ngram;
            dim_t conv_kernel_width;
        };

        dim_t embedding_dim_;
        dim_t num_layers_;
        dim_t vocab_size_{ 0 };
        dim_t max_seq_len_{ 0 };
        float rms_norm_eps_{ 0.0f };
        bool tie_word_embeddings_{ false };
        std::int64_t eos_token_id_{ -1 };
        dim_t log_likelihood_window_{ 1 };
        dim_t decode_tokens_{ 1 };
        dim_t draft_vocabulary_{ 81920 };

        dim_t num_heads_{ 0 };
        dim_t num_kv_heads_{ 0 };
        dim_t head_dim_{ 0 };
        bool attention_output_gate_{ true };
        float rope_theta_{ 0.0f };
        float partial_rotary_factor_{ 0.0f };
        std::vector<dim_t> full_attention_layers_;

        dim_t indexer_num_heads_{ 0 };
        dim_t indexer_head_dim_{ 0 };
        dim_t indexer_budget_{ 0 };
        dim_t indexer_compress_ratio_{ 0 };

        dim_t linear_num_key_heads_{ 0 };
        dim_t linear_num_value_heads_{ 0 };
        dim_t linear_head_dim_{ 0 };
        dim_t linear_conv_kernel_dim_{ 0 };

        dim_t streams_{ 0 };
        dim_t stream_rank_{ 0 };

        std::map<dim_t, PerLayerEmbeddingEntry> per_layer_embeddings_;

        dim_t num_experts_{ 0 };
        dim_t top_k_experts_{ 0 };
        dim_t expert_hidden_dim_{ 0 };
        dim_t shared_expert_hidden_dim_{ 0 };
        bool normalize_top_k_{ true };
    };
}
