/**
 * @file QsaIndexer.ixx
 * @brief Qwen sparse attention's indexer: for each query, the tokens its attention reads.
 *
 * See Specifications/Dnn/Models/Qwen4/Qwen4.md section 3.3. It reads the attention's input [B, T, H] and returns, per query, the token
 * positions of its top key blocks and its tail.
 */

export module Dnn.Components.QsaIndexer;

import std;
export import Dnn.Components.QsaIndexerConfig;

import Dnn.Component;
import Dnn.ComponentType;
import Dnn.CompositeComponent;
import Dnn.Tensor;
import Dnn.ITensor;
import Dnn.TensorTypes;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeTraits;
import Dnn.TensorOps;
import Dnn.Components.RmsNorm;
import Dnn.Components.Linear;
import Compute.CpuMemoryResource;
import Compute.DeviceAllocation;
import Compute.Device;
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
     * @brief Chooses, for each query, the key blocks its attention reads.
     *
     *   [ q | k_raw ] = fc_qk_proj( x )                                  heads query heads, one key head
     *   q_h           = RoPE( q_norm( q_h ) )
     *   kc[b]         = RoPE_at(4b)( k_norm( mean( k_raw of block b ) ) ),  cached as each block completes
     *   score[b]      = sum_h relu( q_h . kc[b] ) / sqrt( head_dim )
     *   selected      = the top budget / ratio blocks' tokens, then the tail      ascending, -1 past the end
     *
     * A query that sees no more blocks than the budget keeps every token it sees, so below budget + ratio tokens the
     * selection is dense causal attention. The compressed keys and the raw keys of the block still open carry across
     * chunks and decode steps.
     *
     * Children, by name: `.fc_qk_proj`, `.q_norm`, `.k_norm` -- the converter's names. The key norm's weight is read
     * by the operation; the norm itself never runs. Inference-only.
     */
    export template<DeviceType TDeviceType, TensorDataType TPrecision>
        requires PrecisionSupportedOnDevice<TPrecision, TDeviceType>
    class QsaIndexer : public CompositeComponent<TDeviceType, TPrecision>
    {
    public:
        using MR = typename DeviceTypeTraits<TDeviceType>::memory_resource;
        using CompositeComponentBase = CompositeComponent<TDeviceType, TPrecision>;
        using TensorType = Tensor<TPrecision, MR>;
        using IndexTensorType = Tensor<TensorDataType::INT32, MR>;
        using ScoreTensorType = Tensor<TensorDataType::FP32, MR>;
        using RmsNormType = RmsNorm<TDeviceType, TPrecision>;
        using LinearType = Linear<TDeviceType, TPrecision>;

        explicit QsaIndexer( const std::string& name, const QsaIndexerConfig& config,
            std::optional<DeviceId> device_id = std::nullopt )
            : CompositeComponentBase( name ), config_( config )
        {
            config_.validate();

            createGraph();

            if ( device_id.has_value() )
            {
                if ( device_id->type != TDeviceType )
                {
                    throw std::invalid_argument( "QsaIndexer: device type mismatch" );
                }

                owned_exec_context_ = createExecutionContext( device_id.value() );
                this->setExecutionContext( owned_exec_context_.get() );
            }
        }

        ~QsaIndexer() override = default;

        /**
         * @brief Each query's selection for a chunk starting at @p position.
         *
         * @param input [B, T, H], the attention's input.
         * @param position The position of the chunk's first token.
         * @return [B, T, budget + ratio - 1] token positions, valid until the next call.
         */
        IndexTensorType& prefill( const TensorType& input, dim_t position )
        {
            run( input, position, false );

            this->publish( ComputePass::Prefill, "selected", *selected_view_ );

            return *selected_view_;
        }

        /// One token, or a few in a row (Gemma4Mtp.md 4.7), @p input [B, T, H]; the position of the first is read from
        /// the execution context on the device.
        IndexTensorType& decode( const TensorType& input, dim_t position )
        {
            run( input, position, true );

            this->publish( ComputePass::Decode, "selected", *selected_view_ );

            return *selected_view_;
        }

        /**
         * @brief decode() of several tokens that may yet be rejected: the open block is left as it was, and their raw
         *        keys kept for advanceState().
         *
         * A block they complete is compressed as decode() compresses it: its key is positional, and written again when
         * the sequence reaches the block's end once more. The open block's slots are not: a call that passes a block's
         * end reuses the ones a rejected token would need back.
         *
         * @param input [1, T, H], T up to the decode tokens the component was built for.
         * @param position The first token's; the kernels read it from the execution context on the device.
         */
        IndexTensorType& decodeTokens( const TensorType& input, dim_t position )
        {
            requireBuilt( "decodeTokens" );
            validateInputShape( input.shape() );
            requireKeptTokens( input.shape()[ 0 ], input.shape()[ 1 ], "decodeTokens" );

            run( input, position, true, false );

            auto kept = kept_keys_->view( keys_view_->shape() );
            copy( *keys_view_, kept, this->getExecutionContext() );

            this->publish( ComputePass::Decode, "selected", *selected_view_ );

            return *selected_view_;
        }

        /// Put the raw keys of the first @p tokens of the last decodeTokens(), the ones that stay, in the open block;
        /// @p position is the first one's.
        void advanceState( dim_t tokens, dim_t position )
        {
            requireBuilt( "advanceState" );
            requireKeptTokens( 1, tokens, "advanceState" );

            operation_->storeOpenBlock( *open_block_, kept_keys_->view( shape_t{ 1, tokens, config_.getHeadDim() } ), 1, tokens, position );
        }

        /**
         * @brief Take a run of tokens' keys as prefill() does, selecting nothing: tokens later queries see and whose own
         *        attention nothing reads.
         *
         * @param input    [B, T, H], the attention's input.
         * @param position The position of the run's first token.
         */
        void takeKeys( const TensorType& input, dim_t position )
        {
            requireBuilt( "takeKeys" );
            requireFits( input.shape() );

            const dim_t batch = input.shape()[ 0 ];
            const dim_t tokens = input.shape()[ 1 ];

            resizeViews( tokens );
            split( qk_proj_->forward( input ), *query_view_, *keys_view_, this->getExecutionContext() );

            operation_->compress( *compressed_keys_, *open_block_, *keys_view_, keyNormWeight(), batch, tokens, position, false );
        }

        /**
         * @brief Whether the indexer's state is valid at @p position after holding @p cached_length positions.
         *
         * Complete blocks before the position stay; the open block holds the raw keys of the last block only, so the
         * position must start a block or lie in the block still open.
         */
        [[nodiscard]] bool canRewind( dim_t position, dim_t cached_length ) const noexcept
        {
            const dim_t ratio = config_.getCompressRatio();

            return position >= 0 && position <= cached_length
                && ( position % ratio == 0 || position / ratio == cached_length / ratio );
        }

        /// The bytes a saved state of @p cached_length positions takes: complete blocks' compressed keys, then the open
        /// block's filled rows.
        [[nodiscard]] std::size_t stateBytes( dim_t cached_length ) const
        {
            requireBuilt( "stateBytes" );

            return operation_->stateBytes( built_batch_, cached_length );
        }

        /// Copy the state to host memory, ordered on the context; complete once its stream synchronizes.
        void copyStateOut( dim_t cached_length, std::span<std::byte> destination )
        {
            requireBuilt( "copyStateOut" );

            operation_->copyStateOut( *compressed_keys_, *open_block_, built_batch_, cached_length, destination );
        }

        /// Put back a state copyStateOut took.
        void copyStateIn( dim_t cached_length, std::span<const std::byte> source )
        {
            requireBuilt( "copyStateIn" );

            operation_->copyStateIn( *compressed_keys_, *open_block_, built_batch_, cached_length, source );
        }

        /// The open block's raw keys, on the host in FP32 (pinned on CUDA): what a return to a saved position needs of
        /// this indexer.
        using OpenBlockSnapshot = Tensor<TensorDataType::FP32, HostReadableStagingMemoryResource<TDeviceType>>;

        /// A snapshot sized for the built geometry. Allocates; hold it and reuse it.
        OpenBlockSnapshot makeOpenBlockSnapshot() const
        {
            requireBuilt( "makeOpenBlockSnapshot" );

            return OpenBlockSnapshot( this->hostReadableStagingDeviceId(), open_block_->shape(), this->getName() + ".open_block_snapshot" );
        }

        /// A copy of the open block on the device, as the indexer holds it: for a return within a reply, where a copy
        /// through the host would be converted twice. Allocates; hold it and reuse it.
        TensorType makeOpenBlockCopy() const
        {
            requireBuilt( "makeOpenBlockCopy" );

            return TensorType( this->getExecutionContext()->getDeviceId(), open_block_->shape(), this->getName() + ".open_block_copy" );
        }

        /**
         * @brief Copy the open block out, for a later return to the current position. Ordered on the stream: the host
         *        may read or free @p destination once it synchronizes.
         *
         * The complete blocks' compressed keys are positional and never rewritten below the position they reach, so
         * the open block is all a later write can take from a saved position: its slots are reused once the sequence
         * passes the block.
         *
         * @param destination makeOpenBlockSnapshot()'s or makeOpenBlockCopy()'s.
         */
        template<TensorDataType TDataType, typename TMemoryResource>
        void snapshotOpenBlock( Tensor<TDataType, TMemoryResource>& destination ) const
        {
            requireBuilt( "snapshotOpenBlock" );
            requireMatchingSnapshot( destination, "snapshotOpenBlock" );

            copy( *open_block_, destination, this->getExecutionContext() );
        }

        /// Put back an open block snapshotOpenBlock took. Ordered on the stream: @p source is the copy's until it
        /// synchronizes.
        template<TensorDataType TDataType, typename TMemoryResource>
        void restoreOpenBlock( const Tensor<TDataType, TMemoryResource>& source )
        {
            requireBuilt( "restoreOpenBlock" );
            requireMatchingSnapshot( source, "restoreOpenBlock" );

            copy( source, *open_block_, this->getExecutionContext() );
        }

        const QsaIndexerConfig& getConfig() const noexcept
        {
            return config_;
        }

        const ComponentType getType() const override
        {
            return ComponentType::QsaIndexer;
        }

        std::vector<ObservableStage> getObservableStages() const override
        {
            return { { "selected", ComputePassMask{ ComputePass::Prefill, ComputePass::Decode } } };
        }

        MemoryStats getMemoryStats() const override
        {
            MemoryStats stats;

            for ( const auto& child : this->getComponents() )
            {
                stats += child->getMemoryStats();
            }

            const ITensor* state[] = { compressed_keys_.get(), open_block_.get(), kept_keys_.get() };
            const ITensor* activations[] = { query_.get(), keys_.get(), scores_.get(), selected_.get() };

            for ( const ITensor* tensor : state )
            {
                if ( tensor )
                {
                    stats.device_state_bytes += occupiedTensorBytes( *tensor );
                }
            }

            // Installed slots are the installer's to count.
            for ( const ITensor* tensor : activations )
            {
                if ( tensor && !activations_installed_ )
                {
                    stats.device_state_bytes += occupiedTensorBytes( *tensor );
                }
            }

            return stats;
        }

        /**
         * @brief Take every activation from the caller's slots (pooling); before build(). What crosses calls, the
         *        compressed keys and the open block, stays this indexer's own.
         *
         * @param projected    .fc_qk_proj's output, [B, T, ( heads + 1 ) * head_dim].
         * @param query_normed .q_norm's output, [B, T, heads * head_dim].
         * @param query        The split queries, the same shape.
         * @param keys         The split raw keys, [B, T, head_dim].
         * @param scores       getScoreElements( B, T ) elements of the configuration for the context (QsaIndexerConfig::forContext).
         * @param selected     [B, T, getSelectionWidth()].
         */
        void installSharedOutputs( std::shared_ptr<TensorType> projected, std::shared_ptr<TensorType> query_normed,
            std::shared_ptr<TensorType> query, std::shared_ptr<TensorType> keys, std::shared_ptr<ScoreTensorType> scores,
            std::shared_ptr<IndexTensorType> selected )
        {
            if ( this->isBuilt() )
                throw std::logic_error( std::format( "QsaIndexer '{}': installSharedOutputs must be called before build()", this->getName() ) );

            if ( !query || !keys || !scores || !selected )
                throw std::invalid_argument( std::format( "QsaIndexer '{}': installSharedOutputs was given a null slot", this->getName() ) );

            const std::string n = this->getName();

            this->template getComponentAs<LinearType>( n + ".fc_qk_proj" )->installSharedOutput( std::move( projected ) );
            this->template getComponentAs<RmsNormType>( n + ".q_norm" )->installSharedOutput( std::move( query_normed ) );

            query_ = std::move( query );
            keys_ = std::move( keys );
            scores_ = std::move( scores );
            selected_ = std::move( selected );
            activations_installed_ = true;
        }

        /// What onBuilding() would allocate for this context, without allocating: the children and the owned buffers.
        MemoryStats getRequiredMemory( const BuildContext& context ) const override
        {
            const auto& input_shape = context.inputShape();

            validateInputShape( input_shape );

            const std::string n = this->getName();
            const dim_t batch = input_shape[ 0 ];
            const dim_t tokens = context.getResolvedPrefillSize();

            MemoryStats stats;

            stats += this->template getComponentAs<LinearType>( n + ".fc_qk_proj" )->getRequiredMemory( projectionContext( context ) );
            stats += this->template getComponentAs<RmsNormType>( n + ".q_norm" )->getRequiredMemory(
                context.withShape( queryNormShape( batch, tokens ) ) );
            stats += this->template getComponentAs<RmsNormType>( n + ".k_norm" )->getRequiredMemory(
                context.withShape( keyNormShape() ).withInstalledOutput( false ) );

            const std::size_t granularity = context.getAllocationGranularity();
            const Buffers buffers = buffersFor( config_.forContext( input_shape[ 1 ] ), batch, tokens );

            stats.device_state_bytes += occupiedDeviceBytes( storageBytes<TPrecision>( buffers.compressed_keys ), granularity )
                + occupiedDeviceBytes( storageBytes<TPrecision>( buffers.open_block ), granularity );

            if ( context.getDecodeTokens() > 1 )
            {
                stats.device_state_bytes += occupiedDeviceBytes(
                    storageBytes<TPrecision>( context.getDecodeTokens() * config_.getHeadDim() ), granularity );
            }

            if ( activations_installed_ || context.hasInstalledOutput() )
            {
                return stats;
            }

            stats.device_state_bytes += occupiedDeviceBytes( storageBytes<TPrecision>( buffers.query ), granularity )
                + occupiedDeviceBytes( storageBytes<TPrecision>( buffers.keys ), granularity )
                + occupiedDeviceBytes( storageBytes<TensorDataType::FP32>( buffers.scores ), granularity )
                + occupiedDeviceBytes( storageBytes<TensorDataType::INT32>( buffers.selected ), granularity );

            return stats;
        }

        std::string toString() const override
        {
            std::ostringstream oss;
            oss << "QsaIndexer: " << this->getName() << std::endl;
            oss << config_.toString() << std::endl;

            return oss.str();
        }

    protected:

        /**
         * @brief Built as attention is, at the context length [B, T, H] with the prefill chunk beside it: the length sizes the
         *        compressed keys, the chunk the activations.
         */
        void onBuilding( const BuildContext& context ) override
        {
            const auto& input_shape = context.inputShape();

            validateInputShape( input_shape );

            const std::string n = this->getName();
            const auto device = this->getExecutionContext()->getDeviceId();
            const dim_t batch = input_shape[ 0 ];
            const dim_t tokens = context.getResolvedPrefillSize();
            const dim_t d = config_.getHeadDim();
            const QsaIndexerConfig built = config_.forContext( input_shape[ 1 ] );

            qk_proj_ = this->template getComponentAs<LinearType>( n + ".fc_qk_proj" );
            qk_proj_->build( projectionContext( context ) );

            q_norm_ = this->template getComponentAs<RmsNormType>( n + ".q_norm" );
            q_norm_->build( context.withShape( queryNormShape( batch, tokens ) ) );

            k_norm_ = this->template getComponentAs<RmsNormType>( n + ".k_norm" );
            k_norm_->build( context.withShape( keyNormShape() ).withInstalledOutput( false ) );

            operation_ = std::make_shared<OpType>( this->getExecutionContext(), built );
            operation_->build( context );

            const Buffers buffers = buffersFor( built, batch, tokens );

            compressed_keys_ = std::make_shared<TensorType>( device, shape_t{ batch, built.getMaxBlocks(), d }, n + ".compressed_keys" );
            open_block_ = std::make_shared<TensorType>( device, shape_t{ batch, config_.getCompressRatio(), d }, n + ".open_block" );

            kept_keys_.reset();

            if ( context.getDecodeTokens() > 1 )
            {
                kept_keys_ = std::make_shared<TensorType>( device, shape_t{ 1, context.getDecodeTokens(), d }, n + ".kept_keys" );
            }

            if ( !activations_installed_ )
            {
                query_ = std::make_shared<TensorType>( device, shape_t{ batch, tokens, config_.getNumHeads() * d }, n + ".query" );
                keys_ = std::make_shared<TensorType>( device, shape_t{ batch, tokens, d }, n + ".keys" );
                scores_ = std::make_shared<ScoreTensorType>( device, shape_t{ buffers.scores }, n + ".scores" );
                selected_ = std::make_shared<IndexTensorType>( device, shape_t{ batch, tokens, config_.getSelectionWidth() }, n + ".selected" );
            }

            built_batch_ = batch;
            built_tokens_ = tokens;
            view_tokens_ = 0;
        }

        void onTrainingModeChanging( TrainingMode training_mode ) override
        {
            for ( const auto& child : this->getComponents() )
            {
                child->setTrainingMode( training_mode );
            }
        }

    private:
        using OpType = typename OperationTraits<OperationType::QsaIndexerOp, TDeviceType, TPrecision>::type;

        struct Buffers
        {
            dim_t query;
            dim_t keys;
            dim_t compressed_keys;
            dim_t open_block;
            dim_t scores;
            dim_t selected;
        };

        QsaIndexerConfig config_;

        std::unique_ptr<IExecutionContext> owned_exec_context_{ nullptr };
        std::shared_ptr<OpType> operation_{ nullptr };

        std::shared_ptr<LinearType> qk_proj_{ nullptr };
        std::shared_ptr<RmsNormType> q_norm_{ nullptr };
        std::shared_ptr<RmsNormType> k_norm_{ nullptr };

        // Allocated at build, or installed slots (installSharedOutputs).
        bool activations_installed_{ false };
        std::shared_ptr<TensorType> query_{ nullptr };
        std::shared_ptr<TensorType> keys_{ nullptr };
        std::shared_ptr<TensorType> compressed_keys_{ nullptr };
        std::shared_ptr<TensorType> open_block_{ nullptr };

        // The last decodeTokens()'s raw keys, [1, decode tokens, head_dim]; null where one token is decoded at a time.
        std::shared_ptr<TensorType> kept_keys_{ nullptr };
        std::shared_ptr<ScoreTensorType> scores_{ nullptr };
        std::shared_ptr<IndexTensorType> selected_{ nullptr };

        std::optional<TensorType> query_view_;
        std::optional<TensorType> keys_view_;
        std::optional<IndexTensorType> selected_view_;

        dim_t built_batch_{ 0 };
        dim_t built_tokens_{ 0 };
        dim_t view_tokens_{ 0 };

        void createGraph()
        {
            const std::string n = this->getName();

            this->addComponent( std::make_shared<LinearType>( n + ".fc_qk_proj",
                LinearConfig( config_.getModelDim(), config_.getProjectionWidth() ).withBias( false ) ) );

            // Unit offset: Qwen's norms scale by (1 + weight).
            for ( const char* norm : { ".q_norm", ".k_norm" } )
            {
                this->addComponent( std::make_shared<RmsNormType>( n + norm,
                    RmsNormConfig( shape_t{ config_.getHeadDim() } )
                        .withEpsilon( config_.getEpsilon() )
                        .withBias( false )
                        .withUnitOffset( 1.0f ) ) );
            }
        }

        void run( const TensorType& input, dim_t position, bool is_decode, bool store_open_block = true )
        {
            if ( !this->isBuilt() )
            {
                throw std::runtime_error( std::format( "QsaIndexer '{}': {} before build", this->getName(),
                    is_decode ? "decode" : "prefill" ) );
            }

            requireFits( input.shape() );

            const dim_t batch = input.shape()[ 0 ];
            const dim_t tokens = input.shape()[ 1 ];

            resizeViews( tokens );

            auto& qk = is_decode ? qk_proj_->decode( input ) : qk_proj_->forward( input );

            split( qk, *query_view_, *keys_view_, this->getExecutionContext() );

            const dim_t d = config_.getHeadDim();
            auto& normed = q_norm_->forward( query_view_->view( queryNormShape( batch, tokens ) ) );
            auto query = normed.view( shape_t{ batch, tokens, config_.getNumHeads() * d } );

            operation_->rotateQueries( query, batch, tokens, position, is_decode );
            operation_->compress( *compressed_keys_, *open_block_, *keys_view_, keyNormWeight(), batch, tokens, position, is_decode,
                store_open_block );
            operation_->select( *selected_view_, query, *compressed_keys_, *scores_, batch, tokens, position, is_decode );
        }

        void requireBuilt( const char* caller ) const
        {
            if ( !this->isBuilt() )
                throw std::runtime_error( std::format( "QsaIndexer '{}': {} before build", this->getName(), caller ) );
        }

        void requireFits( const shape_t& input_shape ) const
        {
            validateInputShape( input_shape );

            if ( input_shape[ 0 ] != built_batch_ || input_shape[ 1 ] > built_tokens_ )
            {
                throw std::invalid_argument( std::format(
                    "QsaIndexer '{}': input [{}, {}] does not fit the built [{}, {}]", this->getName(), input_shape[ 0 ],
                    input_shape[ 1 ], built_batch_, built_tokens_ ) );
            }
        }

        void requireKeptTokens( dim_t batch, dim_t tokens, const char* caller ) const
        {
            const dim_t capacity = kept_keys_ ? kept_keys_->shape()[ 1 ] : 0;

            if ( batch != 1 || tokens < 1 || tokens > capacity )
            {
                throw std::invalid_argument( std::format(
                    "QsaIndexer '{}': {} of [{}, {}] tokens; one sequence of up to {}, the decode tokens it was built for",
                    this->getName(), caller, batch, tokens, capacity ) );
            }
        }

        void requireMatchingSnapshot( const ITensor& snapshot, const char* caller ) const
        {
            if ( snapshot.shape() != open_block_->shape() )
            {
                throw std::invalid_argument( std::format(
                    "QsaIndexer '{}': {} was given a snapshot shaped for a different geometry -- take it from "
                    "makeOpenBlockSnapshot() or makeOpenBlockCopy() on this indexer", this->getName(), caller ) );
            }
        }

        const ITensor& keyNormWeight() const
        {
            return *k_norm_->getParameters().at( 0 );
        }

        /// @p config is this indexer's for the context it is built at.
        static Buffers buffersFor( const QsaIndexerConfig& config, dim_t batch, dim_t tokens )
        {
            const dim_t d = config.getHeadDim();

            return Buffers{
                batch * tokens * config.getNumHeads() * d,
                batch * tokens * d,
                batch * config.getMaxBlocks() * d,
                batch * config.getCompressRatio() * d,
                config.getScoreElements( batch, tokens ),
                batch * tokens * config.getSelectionWidth() };
        }

        static BuildContext projectionContext( const BuildContext& context )
        {
            const auto& input_shape = context.inputShape();

            return context.withShape( shape_t{ input_shape[ 0 ], context.getResolvedPrefillSize(), input_shape[ 2 ] } );
        }

        shape_t queryNormShape( dim_t batch, dim_t tokens ) const
        {
            return shape_t{ batch, tokens * config_.getNumHeads(), config_.getHeadDim() };
        }

        shape_t keyNormShape() const
        {
            return shape_t{ 1, 1, config_.getHeadDim() };
        }

        void resizeViews( dim_t tokens )
        {
            if ( tokens == view_tokens_ )
            {
                return;
            }

            const dim_t d = config_.getHeadDim();

            query_view_.emplace( query_->view( shape_t{ built_batch_, tokens, config_.getNumHeads() * d } ) );
            keys_view_.emplace( keys_->view( shape_t{ built_batch_, tokens, d } ) );
            selected_view_.emplace( selected_->view( shape_t{ built_batch_, tokens, config_.getSelectionWidth() } ) );

            view_tokens_ = tokens;
        }

        void validateInputShape( const shape_t& input_shape ) const
        {
            if ( input_shape.size() != 3 || input_shape.back() != config_.getModelDim() )
            {
                throw std::invalid_argument( std::format(
                    "QsaIndexer '{}': input must be [B, T, {}]", this->getName(), config_.getModelDim() ) );
            }
        }
    };
}
