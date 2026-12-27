/**
 * @file QsaIndexer.Config.ixx
 * @brief Configuration for Qwen sparse attention's indexer: its heads, its budget of keys and the rotation it shares
 * with the attention.
 *
 * See Specifications/Dnn/Models/Qwen4/Qwen4.md section 3.3.
 */

export module Dnn.Components.QsaIndexerConfig;

import std;
import Dnn.TensorTypes;
import Dnn.ComponentConfig;
import Serialization.Metadata;

namespace Mila::Dnn
{
    using Serialization::SerializationMetadata;

    export class QsaIndexerConfig : public ComponentConfig
    {
    public:
        /**
         * @param model_dim      H, the width of the attention's input.
         * @param num_heads      The indexer's query heads (Qwen 4: indexer_n_heads); it has one key head.
         * @param head_dim       The width of each indexer head (Qwen 4: indexer_head_dim).
         * @param budget         Tokens a query keeps from its complete blocks (Qwen 4: indexer_budget).
         * @param compress_ratio Tokens per block (Qwen 4: indexer_compress_ratio).
         * @param max_sequence_length The longest sequence the compressed-key cache holds; a build at a shorter context holds
         *                       that (forContext).
         */
        QsaIndexerConfig( dim_t model_dim, dim_t num_heads, dim_t head_dim, dim_t budget, dim_t compress_ratio,
            dim_t max_sequence_length )
            : model_dim_( model_dim ), num_heads_( num_heads ), head_dim_( head_dim ), budget_( budget ),
            compress_ratio_( compress_ratio ), max_sequence_length_( max_sequence_length )
        {
        }

        /// The rotation of the attention it serves: the leading @p rotary_dim channels of each head rotate, over a
        /// spectrum spread across @p rotary_dim, as Qwen's attention does (RotaryLayout::RotaryPrefix).
        template<typename Self>
        decltype(auto) withRotation( this Self&& self, dim_t rotary_dim, float theta )
        {
            self.rotary_dim_ = rotary_dim;
            self.rope_theta_ = theta;

            return std::forward<Self>( self );
        }

        /// This indexer for sequences of at most @p positions: its cache of compressed keys, and the scores read against it,
        /// are sized by the longest sequence.
        [[nodiscard]] QsaIndexerConfig forContext( dim_t positions ) const
        {
            QsaIndexerConfig config( *this );
            config.max_sequence_length_ = std::min( max_sequence_length_, positions );

            return config;
        }

        /// Epsilon of the two norms (Qwen 4: rms_norm_eps).
        template<typename Self>
        decltype(auto) withEpsilon( this Self&& self, float epsilon )
        {
            self.epsilon_ = epsilon;

            return std::forward<Self>( self );
        }

        dim_t getModelDim() const noexcept { return model_dim_; }
        dim_t getNumHeads() const noexcept { return num_heads_; }
        dim_t getHeadDim() const noexcept { return head_dim_; }
        dim_t getBudget() const noexcept { return budget_; }
        dim_t getCompressRatio() const noexcept { return compress_ratio_; }
        dim_t getMaxSequenceLength() const noexcept { return max_sequence_length_; }
        dim_t getRotaryDim() const noexcept { return rotary_dim_; }
        float getRoPETheta() const noexcept { return rope_theta_; }
        float getEpsilon() const noexcept { return epsilon_; }

        /// The projection's width: the query heads, then the one key head.
        dim_t getProjectionWidth() const noexcept { return ( num_heads_ + 1 ) * head_dim_; }

        /// Complete blocks a query keeps.
        dim_t getBlockBudget() const noexcept { return budget_ / compress_ratio_; }

        /// Tokens one query can select: the budget's blocks and a tail of up to compress_ratio - 1 tokens.
        dim_t getSelectionWidth() const noexcept { return budget_ + compress_ratio_ - 1; }

        /// Blocks the compressed-key cache holds; one where the longest sequence completes none, so there is a cache.
        dim_t getMaxBlocks() const noexcept { return std::max<dim_t>( max_sequence_length_ / compress_ratio_, 1 ); }

        /// The FP32 scratch a pass of scores takes for @p tokens queries a sequence: a row of getMaxBlocks() scores a
        /// query, for as many queries as 32 MB holds. A longer chunk is scored in runs of queries.
        dim_t getScoreElements( dim_t batch, dim_t tokens ) const noexcept
        {
            constexpr dim_t kScoreScratchBytes = dim_t{ 32 } << 20;
            const dim_t row_bytes = static_cast<dim_t>( sizeof( float ) ) * batch * getMaxBlocks();

            return batch * getMaxBlocks() * std::clamp<dim_t>( kScoreScratchBytes / row_bytes, 1, tokens );
        }

        void validate() const override
        {
            if ( model_dim_ <= 0 || num_heads_ <= 0 || head_dim_ <= 0 || max_sequence_length_ <= 0 )
            {
                throw std::invalid_argument( "QsaIndexerConfig: model_dim, num_heads, head_dim and max_sequence_length must be > 0" );
            }

            if ( compress_ratio_ <= 0 || budget_ <= 0 || budget_ % compress_ratio_ != 0 )
            {
                throw std::invalid_argument( std::format(
                    "QsaIndexerConfig: the budget ({}) must be a positive multiple of the compress ratio ({})", budget_, compress_ratio_ ) );
            }

            if ( rotary_dim_ <= 0 || rotary_dim_ > head_dim_ || rotary_dim_ % 2 != 0 )
            {
                throw std::invalid_argument( std::format(
                    "QsaIndexerConfig: rotary_dim must be even and in (0, {}], got {}", head_dim_, rotary_dim_ ) );
            }

            if ( !( rope_theta_ > 0.0f ) || !( epsilon_ > 0.0f ) )
            {
                throw std::invalid_argument( "QsaIndexerConfig: theta and epsilon must be > 0" );
            }
        }

        SerializationMetadata toMetadata() const override
        {
            SerializationMetadata meta;

            meta.set( "model_dim", static_cast<std::int64_t>( model_dim_ ) )
                .set( "num_heads", static_cast<std::int64_t>( num_heads_ ) )
                .set( "head_dim", static_cast<std::int64_t>( head_dim_ ) )
                .set( "budget", static_cast<std::int64_t>( budget_ ) )
                .set( "compress_ratio", static_cast<std::int64_t>( compress_ratio_ ) )
                .set( "max_sequence_length", static_cast<std::int64_t>( max_sequence_length_ ) )
                .set( "rotary_dim", static_cast<std::int64_t>( rotary_dim_ ) )
                .set( "rope_theta", rope_theta_ )
                .set( "epsilon", epsilon_ );

            return meta;
        }

        void fromMetadata( const SerializationMetadata& meta ) override
        {
            const std::pair<const char*, dim_t*> dimensions[] = {
                { "model_dim", &model_dim_ }, { "num_heads", &num_heads_ }, { "head_dim", &head_dim_ },
                { "budget", &budget_ }, { "compress_ratio", &compress_ratio_ },
                { "max_sequence_length", &max_sequence_length_ }, { "rotary_dim", &rotary_dim_ } };

            for ( const auto& [key, target] : dimensions )
            {
                if ( auto v = meta.tryGetInt( key ) )
                {
                    *target = static_cast<dim_t>( *v );
                }
            }

            if ( auto v = meta.tryGetFloat( "rope_theta" ) )
            {
                rope_theta_ = *v;
            }

            if ( auto v = meta.tryGetFloat( "epsilon" ) )
            {
                epsilon_ = *v;
            }
        }

        std::string toString() const override
        {
            std::ostringstream oss;
            oss << "QsaIndexerConfig( model_dim=" << model_dim_ << ", heads=" << num_heads_ << " x " << head_dim_
                << ", budget=" << budget_ << ", compress_ratio=" << compress_ratio_ << ", rotary_dim=" << rotary_dim_
                << ", theta=" << rope_theta_ << ", max_sequence_length=" << max_sequence_length_ << " )";

            return oss.str();
        }

    private:
        dim_t model_dim_{ 0 };
        dim_t num_heads_{ 0 };
        dim_t head_dim_{ 0 };
        dim_t budget_{ 0 };
        dim_t compress_ratio_{ 0 };
        dim_t max_sequence_length_{ 0 };
        dim_t rotary_dim_{ 0 };
        float rope_theta_{ 0.0f };
        float epsilon_{ 1e-6f };
    };
}
