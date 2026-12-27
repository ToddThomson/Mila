/**
 * @file PerLayerEmbedding.ixx
 * @brief Qwen 4's per-layer embedding: hashed n-gram features gated into every residual stream before one layer.
 *
 * See Specifications/Dnn/Models/Qwen4/Qwen4.md section 3.4. It reads the stream state S [B, T, n * H] and the chunk's token ids, and
 * returns S with the embedding added.
 */

export module Dnn.Components.PerLayerEmbedding;

import std;
export import Dnn.Components.PerLayerEmbeddingConfig;
export import Dnn.Components.EmbeddingTableResidency;

import Dnn.Component;
import Dnn.ComponentType;
import Dnn.CompositeComponent;
import Dnn.Tensor;
import Dnn.ITensor;
import Dnn.TensorTypes;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeTraits;
import Dnn.TensorOps;
import Dnn.Components.NgramEmbedding;
import Dnn.Components.RmsNorm;
import Dnn.Components.Linear;
import Dnn.Components.CausalConv1d;
import Compute.DeviceAllocation;
import Compute.DeviceId;
import Compute.DeviceType;
import Compute.DeviceTypeTraits;
import Compute.IExecutionContext;
import Compute.ExecutionContext;
import Compute.ExecutionContextFactory;
import Compute.OperationTraits;
import Compute.Observation;

namespace Mila::Dnn
{
    using namespace Mila::Dnn::Compute;

    /**
     * @brief Adds hashed n-gram features to every residual stream, gated by the stream itself.
     *
     *   E  = NgramEmbedding( ids )                                   [.., D]
     *   K  = GroupedRmsNorm( key_proj( E ) )                         [.., n * H]
     *   V  = value_proj( E )                                         [.., H]
     *   Q  = GroupedRmsNorm( S )                                     [.., n * H]
     *   G  = sigmoid( signed_sqrt( < K_i, Q_i > / sqrt(H) ) ) * V    [.., n * H], one gate per stream
     *   S' = S + ( G + silu( CausalConv1d_dilated( GroupedRmsNorm( G ) ) ) )
     *
     * Two pieces of state carry across chunks and decode steps: the n-gram id history and the convolution's
     * (kernel - 1) * dilation retained rows. With the n-gram table in a file (TTableResidency =
     * EmbeddingTableResidency::File), each decode() is preceded by prepareDecode() of the same token, outside a
     * recorded step (NgramEmbedding).
     *
     * Children, by name: `.ngram`, `.fc_key_proj`, `.fc_value_proj`, `.norm_key`, `.norm_query`, `.norm_conv`,
     * `.conv` -- the converter's names. Inference-only.
     */
    export template<DeviceType TDeviceType, TensorDataType TPrecision,
        EmbeddingTableResidency TTableResidency = EmbeddingTableResidency::Device>
        requires PrecisionSupportedOnDevice<TPrecision, TDeviceType>
    class PerLayerEmbedding : public CompositeComponent<TDeviceType, TPrecision>
    {
    public:
        using MR = typename DeviceTypeTraits<TDeviceType>::memory_resource;
        using CompositeComponentBase = CompositeComponent<TDeviceType, TPrecision>;
        using TensorType = Tensor<TPrecision, MR>;
        using IndexTensorType = Tensor<TensorDataType::INT32, MR>;
        using NgramEmbeddingType = NgramEmbedding<TDeviceType, TPrecision, TTableResidency>;
        using RmsNormType = RmsNorm<TDeviceType, TPrecision>;
        using LinearType = Linear<TDeviceType, TPrecision>;
        using CausalConv1dType = CausalConv1d<TDeviceType, TPrecision>;

        static constexpr bool kTableInFile = ( TTableResidency == EmbeddingTableResidency::File );

        explicit PerLayerEmbedding( const std::string& name, const PerLayerEmbeddingConfig& config,
            std::optional<DeviceId> device_id = std::nullopt )
            : CompositeComponentBase( name ), config_( config )
        {
            config_.validate();

            createGraph();

            if ( device_id.has_value() )
            {
                if ( device_id->type != TDeviceType )
                {
                    throw std::invalid_argument( "PerLayerEmbedding: device type mismatch" );
                }

                owned_exec_context_ = createExecutionContext( device_id.value() );
                this->setExecutionContext( owned_exec_context_.get() );
            }
        }

        ~PerLayerEmbedding() override = default;

        /// Map the n-gram table's file (NgramEmbedding::mapTable). Before the first prefill.
        void mapTable( const std::filesystem::path& file ) requires kTableInFile
        {
            ngram().mapTable( file );
        }

        /**
         * @brief The stream after the embedding, for a chunk starting at @p position_offset.
         *
         * @param stream    [B, T, n * H], the residual state.
         * @param token_ids [B, T], the chunk's tokens.
         * @param position_offset The chunk's first position; at 0 the n-gram history and the convolution's rows
         *        start empty.
         * @return [B, T, n * H], valid until the next call.
         */
        TensorType& prefill( const TensorType& stream, const IndexTensorType& token_ids, dim_t position_offset )
        {
            requireBuilt( "prefill" );
            requireMatchingShapes( stream, token_ids );

            // At offset 0 both children start a fresh sequence: the history all eos, the convolution's left context zero.
            auto& embeddings = ngram_->prefill( token_ids, position_offset );
            auto& normed_gated = gateAndNormalize( stream, embeddings, false );
            auto& conv = conv_->prefill( normed_gated, position_offset );

            operation_->combine( stream, *gated_view_, conv, *output_view_ );

            this->publish( ComputePass::Prefill, "output", *output_view_ );

            return *output_view_;
        }

        /// Start reading the next chunk's n-gram rows (NgramEmbedding::readAhead); nothing with the table on the device.
        void readAhead( const IndexTensorType& token_ids )
        {
            requireBuilt( "readAhead" );

            ngram_->readAhead( token_ids );
        }

        /// Ask the drive for the n-gram rows of a token some later decode is likely to be of (NgramEmbedding::prefetchRowsOfLast).
        void prefetchRowsOfLast( std::span<const std::int32_t> token_ids )
        {
            requireBuilt( "prefetchRowsOfLast" );

            ngram_->prefetchRowsOfLast( token_ids );
        }

        /// Forget a readAhead() whose chunk is not coming (NgramEmbedding::dropReadAhead).
        void dropReadAhead()
        {
            requireBuilt( "dropReadAhead" );

            ngram_->dropReadAhead();
        }

        /// Host work for the next decode() (NgramEmbedding::prepareDecode); nothing with the table on the device.
        void prepareDecode( const IndexTensorType& token_ids )
        {
            requireBuilt( "prepareDecode" );

            ngram_->prepareDecode( token_ids );
        }

        /// One token, or a few in a row (Gemma4Mtp.md 4.7): @p stream [B, T, n * H], @p token_ids [B, T].
        TensorType& decode( const TensorType& stream, const IndexTensorType& token_ids, dim_t position )
        {
            requireBuilt( "decode" );
            requireMatchingShapes( stream, token_ids );

            auto& embeddings = ngram_->decode( token_ids, position );
            auto& normed_gated = gateAndNormalize( stream, embeddings, true );
            auto& conv = conv_->decode( normed_gated, position );

            operation_->combine( stream, *gated_view_, conv, *output_view_ );

            this->publish( ComputePass::Decode, "output", *output_view_ );

            return *output_view_;
        }

        /// decode() of several tokens that may yet be rejected: the id history and the convolution's rows are left as
        /// they were until advanceState(). One sequence, up to the decode tokens the component was built for.
        TensorType& decodeTokens( const TensorType& stream, const IndexTensorType& token_ids, dim_t position )
        {
            requireBuilt( "decodeTokens" );
            requireMatchingShapes( stream, token_ids );

            auto& embeddings = ngram_->decodeTokens( token_ids, position );
            auto& normed_gated = gateAndNormalize( stream, embeddings, true );
            auto& conv = conv_->decodeTokens( normed_gated, position );

            operation_->combine( stream, *gated_view_, conv, *output_view_ );

            this->publish( ComputePass::Decode, "output", *output_view_ );

            return *output_view_;
        }

        /// Advance both pieces of state over the first @p tokens of the last decodeTokens(), the ones that stay.
        void advanceState( dim_t tokens )
        {
            requireBuilt( "advanceState" );

            ngram_->advanceState( tokens );
            conv_->advanceState( tokens );
        }

        /// The next prefill starts a fresh sequence: the id history to eos, the convolution's rows to zero.
        void resetState()
        {
            requireBuilt( "resetState" );

            ngram_->resetState();
            conv_->resetState();
        }

        /// The two pieces carried across chunks and decode steps, restored together: the n-gram ids and the
        /// convolution's rows each describe the same tokens.
        struct StateSnapshot
        {
            typename NgramEmbeddingType::StateSnapshot ngram_history;
            typename CausalConv1dType::StateSnapshot conv_window;
        };

        /// Snapshots sized for the built geometry. Allocates; hold them and reuse them.
        StateSnapshot makeStateSnapshot() const
        {
            requireBuilt( "makeStateSnapshot" );

            return StateSnapshot{ ngram_->makeStateSnapshot(), conv_->makeStateSnapshot() };
        }

        /// Ordered on the stream: the host may read or free @p destination once it synchronizes.
        void snapshotState( StateSnapshot& destination ) const
        {
            requireBuilt( "snapshotState" );

            ngram_->snapshotState( destination.ngram_history );
            conv_->snapshotState( destination.conv_window );
        }

        /// Ordered on the stream: @p source is the copy's until it synchronizes.
        void restoreState( const StateSnapshot& source )
        {
            requireBuilt( "restoreState" );

            ngram_->restoreState( source.ngram_history );
            conv_->restoreState( source.conv_window );
        }

        /// The id history's INT32 bytes, then the convolution window's FP32 bytes; nothing for an empty conversation,
        /// which has no history to keep.
        [[nodiscard]] std::size_t stateBytes( dim_t cached_length ) const
        {
            if ( cached_length == 0 )
                return 0;

            const StateSnapshot& transfer = transferSnapshot();

            return historyBytes( transfer ) + windowBytes( transfer );
        }

        /// The state of a conversation of @p cached_length positions, into @p destination (stateBytes long).
        void copyStateOut( dim_t cached_length, std::span<std::byte> destination ) const
        {
            requireStateBytes( destination.size(), stateBytes( cached_length ) );

            if ( cached_length == 0 )
                return;

            StateSnapshot& transfer = transferSnapshot();
            snapshotState( transfer );
            this->getExecutionContext()->synchronize();

            std::memcpy( destination.data(), transfer.ngram_history.rawData(), historyBytes( transfer ) );
            std::memcpy( destination.data() + historyBytes( transfer ), transfer.conv_window.rawData(), windowBytes( transfer ) );
        }

        /// Put back a state copyStateOut took.
        void copyStateIn( dim_t cached_length, std::span<const std::byte> source )
        {
            requireStateBytes( source.size(), stateBytes( cached_length ) );

            if ( cached_length == 0 )
                return;

            StateSnapshot& transfer = transferSnapshot();

            std::memcpy( transfer.ngram_history.rawData(), source.data(), historyBytes( transfer ) );
            std::memcpy( transfer.conv_window.rawData(), source.data() + historyBytes( transfer ), windowBytes( transfer ) );

            // Waited for, since the next conversation's state is staged through the same memory.
            restoreState( transfer );
            this->getExecutionContext()->synchronize();
        }

        NgramEmbeddingType& ngram() const
        {
            return *this->template getComponentAs<NgramEmbeddingType>( this->getName() + ".ngram" );
        }

        const ComponentType getType() const override
        {
            return ComponentType::PerLayerEmbedding;
        }

        std::vector<ObservableStage> getObservableStages() const override
        {
            return { { "output", ComputePassMask{ ComputePass::Prefill, ComputePass::Decode } } };
        }

        MemoryStats getMemoryStats() const override
        {
            MemoryStats stats;

            for ( const auto& child : this->getComponents() )
            {
                stats += child->getMemoryStats();
            }

            if ( output_ )
            {
                stats.device_state_bytes += occupiedTensorBytes( *output_ );
            }

            if ( gated_ && !activations_installed_ )
            {
                stats.device_state_bytes += occupiedTensorBytes( *gated_ );
            }

            return stats;
        }

        /**
         * @brief Take every activation but the output, and the n-gram features, from the caller's slots (pooling); before
         *        build(). The output is read by the block this embedding runs before, so it stays its own.
         *
         * @p value is [B, T, H]; the others are [B, T, n * H].
         */
        void installSharedOutputs( std::shared_ptr<TensorType> key, std::shared_ptr<TensorType> value,
            std::shared_ptr<TensorType> key_normed, std::shared_ptr<TensorType> query_normed, std::shared_ptr<TensorType> gated,
            std::shared_ptr<TensorType> gated_normed, std::shared_ptr<TensorType> convolved )
        {
            if ( this->isBuilt() )
                throw std::logic_error( std::format( "PerLayerEmbedding '{}': installSharedOutputs must be called before build()", this->getName() ) );

            if ( !gated )
                throw std::invalid_argument( std::format( "PerLayerEmbedding '{}': installSharedOutputs was given a null slot", this->getName() ) );

            const std::string n = this->getName();

            this->template getComponentAs<LinearType>( n + ".fc_key_proj" )->installSharedOutput( std::move( key ) );
            this->template getComponentAs<LinearType>( n + ".fc_value_proj" )->installSharedOutput( std::move( value ) );
            this->template getComponentAs<RmsNormType>( n + ".norm_key" )->installSharedOutput( std::move( key_normed ) );
            this->template getComponentAs<RmsNormType>( n + ".norm_query" )->installSharedOutput( std::move( query_normed ) );
            this->template getComponentAs<RmsNormType>( n + ".norm_conv" )->installSharedOutput( std::move( gated_normed ) );
            this->template getComponentAs<CausalConv1dType>( n + ".conv" )->installSharedOutput( std::move( convolved ) );

            gated_ = std::move( gated );
            activations_installed_ = true;
        }

        /// What onBuilding() would allocate for this context, without allocating: the children and the owned buffers.
        MemoryStats getRequiredMemory( const BuildContext& context ) const override
        {
            const auto& stream_shape = context.inputShape();

            validateStreamShape( stream_shape );

            const std::string n = this->getName();

            MemoryStats stats;

            stats += this->template getComponentAs<NgramEmbeddingType>( n + ".ngram" )->getRequiredMemory(
                context.withShape( tokenShape( stream_shape ) ).withInstalledOutput( false ) );
            stats += this->template getComponentAs<LinearType>( n + ".fc_key_proj" )->getRequiredMemory(
                context.withShape( widthShape( stream_shape, config_.getEmbeddingDim() ) ) );
            stats += this->template getComponentAs<LinearType>( n + ".fc_value_proj" )->getRequiredMemory(
                context.withShape( widthShape( stream_shape, config_.getEmbeddingDim() ) ) );

            for ( const char* norm : { ".norm_key", ".norm_query", ".norm_conv" } )
            {
                stats += this->template getComponentAs<RmsNormType>( n + norm )->getRequiredMemory( context );
            }

            stats += this->template getComponentAs<CausalConv1dType>( n + ".conv" )->getRequiredMemory( context );

            const std::size_t granularity = context.getAllocationGranularity();

            const bool pooled = activations_installed_ || context.hasInstalledOutput();

            stats.device_state_bytes += ( pooled ? 1 : 2 )
                * occupiedDeviceBytes( storageBytes<TPrecision>( elementCount( stream_shape ) ), granularity );

            return stats;
        }

        std::string toString() const override
        {
            std::ostringstream oss;
            oss << "PerLayerEmbedding: " << this->getName() << std::endl;
            oss << "Streams: " << config_.getStreams() << " x " << config_.getModelDim() << ", features "
                << config_.getEmbeddingDim() << ", conv " << config_.getConvKernelWidth() << " at dilation "
                << config_.getConvDilation() << std::endl;

            return oss.str();
        }

    protected:

        void onExecutionContextSet() override
        {
            CompositeComponentBase::onExecutionContextSet();

            operation_ = std::make_shared<OpType>( this->getExecutionContext(), config_ );
        }

        void onBuilding( const BuildContext& context ) override
        {
            const auto& stream_shape = context.inputShape();

            validateStreamShape( stream_shape );

            const std::string n = this->getName();
            auto device = this->getExecutionContext()->getDeviceId();

            ngram_ = this->template getComponentAs<NgramEmbeddingType>( n + ".ngram" );
            ngram_->build( context.withShape( tokenShape( stream_shape ) ).withInstalledOutput( false ) );

            key_proj_ = this->template getComponentAs<LinearType>( n + ".fc_key_proj" );
            key_proj_->build( context.withShape( widthShape( stream_shape, config_.getEmbeddingDim() ) ) );

            value_proj_ = this->template getComponentAs<LinearType>( n + ".fc_value_proj" );
            value_proj_->build( context.withShape( widthShape( stream_shape, config_.getEmbeddingDim() ) ) );

            norm_key_ = this->template getComponentAs<RmsNormType>( n + ".norm_key" );
            norm_key_->build( context );

            norm_query_ = this->template getComponentAs<RmsNormType>( n + ".norm_query" );
            norm_query_->build( context );

            norm_conv_ = this->template getComponentAs<RmsNormType>( n + ".norm_conv" );
            norm_conv_->build( context );

            conv_ = this->template getComponentAs<CausalConv1dType>( n + ".conv" );
            conv_->build( context );

            operation_->build( context );

            if ( !activations_installed_ )
            {
                gated_ = std::make_shared<TensorType>( device, stream_shape, n + ".gated" );
            }

            output_ = std::make_shared<TensorType>( device, stream_shape, n + ".output" );

            built_stream_shape_ = stream_shape;
            view_shape_ = shape_t{};
        }

        void onTrainingModeChanging( TrainingMode training_mode ) override
        {
            for ( const auto& child : this->getComponents() )
            {
                child->setTrainingMode( training_mode );
            }
        }

    private:
        using OpType = typename OperationTraits<OperationType::PerLayerEmbeddingOp, TDeviceType, TPrecision>::type;

        PerLayerEmbeddingConfig config_;

        std::unique_ptr<IExecutionContext> owned_exec_context_{ nullptr };
        std::shared_ptr<OpType> operation_{ nullptr };

        std::shared_ptr<NgramEmbeddingType> ngram_{ nullptr };
        std::shared_ptr<LinearType> key_proj_{ nullptr };
        std::shared_ptr<LinearType> value_proj_{ nullptr };
        std::shared_ptr<RmsNormType> norm_key_{ nullptr };
        std::shared_ptr<RmsNormType> norm_query_{ nullptr };
        std::shared_ptr<RmsNormType> norm_conv_{ nullptr };
        std::shared_ptr<CausalConv1dType> conv_{ nullptr };

        // Allocated at build, or an installed slot (installSharedOutputs).
        bool activations_installed_{ false };
        std::shared_ptr<TensorType> gated_{ nullptr };
        std::shared_ptr<TensorType> output_{ nullptr };
        std::optional<TensorType> gated_view_;
        std::optional<TensorType> output_view_;

        shape_t built_stream_shape_{};
        shape_t view_shape_{};

        // Host staging for copyStateOut and copyStateIn, made at the first.
        mutable std::optional<StateSnapshot> transfer_snapshot_;

        StateSnapshot& transferSnapshot() const
        {
            if ( !transfer_snapshot_ )
                transfer_snapshot_.emplace( makeStateSnapshot() );

            return *transfer_snapshot_;
        }

        static std::size_t historyBytes( const StateSnapshot& snapshot ) noexcept
        {
            return static_cast<std::size_t>( snapshot.ngram_history.size() ) * sizeof( std::int32_t );
        }

        static std::size_t windowBytes( const StateSnapshot& snapshot ) noexcept
        {
            return static_cast<std::size_t>( snapshot.conv_window.size() ) * sizeof( float );
        }

        void requireStateBytes( std::size_t given, std::size_t expected ) const
        {
            if ( given != expected )
            {
                throw std::invalid_argument( std::format(
                    "PerLayerEmbedding '{}': {} bytes given for a state that takes {}", this->getName(), given, expected ) );
            }
        }

        void createGraph()
        {
            const std::string n = this->getName();
            const dim_t stream_width = config_.getStreamWidth();

            this->addComponent( std::make_shared<NgramEmbeddingType>( n + ".ngram", config_.getNgramConfig() ) );

            this->addComponent( std::make_shared<LinearType>( n + ".fc_key_proj",
                LinearConfig( config_.getEmbeddingDim(), stream_width ).withBias( false ) ) );

            this->addComponent( std::make_shared<LinearType>( n + ".fc_value_proj",
                LinearConfig( config_.getEmbeddingDim(), config_.getModelDim() ).withBias( false ) ) );

            for ( const char* norm : { ".norm_key", ".norm_query", ".norm_conv" } )
            {
                this->addComponent( std::make_shared<RmsNormType>( n + norm,
                    RmsNormConfig( shape_t{ stream_width } )
                        .withEpsilon( config_.getEpsilon() )
                        .withBias( false )
                        .withUnitOffset( 1.0f )
                        .withGroupSize( config_.getModelDim() ) ) );
            }

            this->addComponent( std::make_shared<CausalConv1dType>( n + ".conv",
                CausalConv1dConfig( stream_width, config_.getConvKernelWidth() )
                    .withBias( false )
                    .withDilation( config_.getConvDilation() ) ) );
        }

        // G into gated_view_, and GroupedRmsNorm( G ), the convolution's input.
        TensorType& gateAndNormalize( const TensorType& stream, const TensorType& embeddings, bool is_decode )
        {
            resizeViews( stream.shape() );

            auto& key = norm_key_->forward( is_decode ? key_proj_->decode( embeddings ) : key_proj_->forward( embeddings ) );
            auto& value = is_decode ? value_proj_->decode( embeddings ) : value_proj_->forward( embeddings );
            auto& query = norm_query_->forward( stream );

            operation_->gate( key, query, value, *gated_view_ );

            return norm_conv_->forward( *gated_view_ );
        }

        static shape_t widthShape( const shape_t& stream_shape, dim_t width )
        {
            shape_t shape = stream_shape;
            shape.back() = width;

            return shape;
        }

        static shape_t tokenShape( const shape_t& stream_shape )
        {
            return shape_t{ stream_shape[ 0 ], stream_shape[ 1 ] };
        }

        void resizeViews( const shape_t& stream_shape )
        {
            if ( stream_shape == view_shape_ )
            {
                return;
            }

            if ( elementCount( stream_shape ) > elementCount( built_stream_shape_ ) )
            {
                throw std::invalid_argument( std::format(
                    "PerLayerEmbedding '{}': stream is larger than the built shape", this->getName() ) );
            }

            gated_view_.emplace( gated_->view( stream_shape ) );
            output_view_.emplace( output_->view( stream_shape ) );

            view_shape_ = stream_shape;
        }

        void requireBuilt( const char* caller ) const
        {
            if ( !this->isBuilt() )
            {
                throw std::runtime_error( std::format( "PerLayerEmbedding '{}': {} before build", this->getName(), caller ) );
            }
        }

        void requireMatchingShapes( const TensorType& stream, const IndexTensorType& token_ids ) const
        {
            validateStreamShape( stream.shape() );

            if ( token_ids.shape() != tokenShape( stream.shape() ) )
            {
                throw std::invalid_argument( std::format(
                    "PerLayerEmbedding '{}': token ids must be [B, T] of the stream's [B, T, n * H]", this->getName() ) );
            }
        }

        void validateStreamShape( const shape_t& stream_shape ) const
        {
            if ( stream_shape.size() != 3 || stream_shape.back() != config_.getStreamWidth() )
            {
                throw std::invalid_argument( std::format(
                    "PerLayerEmbedding '{}': stream must be [B, T, {}]", this->getName(), config_.getStreamWidth() ) );
            }
        }
    };
}
