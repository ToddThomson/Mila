/**
 * @file NgramEmbedding.ixx
 * @brief Hashed n-gram embedding: each token's recent n-grams hashed into one shared table and gathered.
 *
 * Qwen 4's per-layer embedding reads its features from one of these (Specifications/Dnn/Models/Qwen4/Qwen4.md section 3.4). Like
 * CausalConv1d it carries a rolling window -- the last ngram_size - 1 token ids -- so chunked prefill and
 * decode compose with one pass over the whole sequence.
 */

export module Dnn.Components.NgramEmbedding;

import std;
import Core.FilePath;
export import Dnn.Components.NgramEmbeddingConfig;
export import Dnn.Components.EmbeddingTableResidency;

import Dnn.Component;
import Dnn.ComponentType;
import Dnn.Tensor;
import Dnn.ITensor;
import Dnn.TensorTypes;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeTraits;
import Dnn.TensorOps;
import Compute.Device;
import Compute.DeviceAllocation;
import Compute.DeviceId;
import Compute.DeviceType;
import Compute.DeviceTypeTraits;
import Compute.IExecutionContext;
import Compute.ExecutionContext;
import Compute.ExecutionContextFactory;
import Compute.OperationTraits;
import Compute.CpuMemoryResource;
import Compute.Observation;
import Serialization.ModelArchive;
import Serialization.Metadata;
import Serialization.Mode;
import Serialization.Tensor;
import Serialization.SafeTensors;
import Serialization.MappedFilePrefetch;
import Serialization.WeightsReader;

namespace Mila::Dnn
{
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Dnn::Serialization;

    /**
     * @brief Token ids [B, T] to n-gram features [B, T, embedding_dim].
     *
     * With the table on the device (the default) it is one parameter, `weight`, [table_rows, embedding_dim / heads],
     * at TPrecision. The hash's constants are configuration, not parameters. Inference-only.
     *
     * TTableResidency = EmbeddingTableResidency::File leaves the table in a weights file, memory-mapped, and has no
     * parameter: mapTable() names the file, which holds `weight` [table_rows, row_width] at FP8 E4M3 and
     * `weight_scale`, one FP32 scale for the whole table -- the table as Qwen ships it in its FP8 build. The hash
     * still runs on the device; its ids come back to the host, which copies the rows they name into a pinned
     * staging buffer, and the device dequantizes them. Decode splits that in two, because a decode step must be a
     * pure function of device memory (Specifications/Dnn/Compute/DecodeGraph.md): prepareDecode() hashes without advancing the
     * history and reads the rows, outside the step; decode() advances the history and dequantizes the rows already
     * on the device, and is what a recording holds. With the table on the device, prepareDecode() does nothing, so a
     * caller can make the same two calls for either.
     */
    export template<DeviceType TDeviceType, TensorDataType TPrecision,
        EmbeddingTableResidency TTableResidency = EmbeddingTableResidency::Device>
        requires PrecisionSupportedOnDevice<TPrecision, TDeviceType>
    class NgramEmbedding : public Component<TDeviceType, TPrecision>
    {
    public:
        using ComponentBase = Component<TDeviceType, TPrecision>;
        using MR = typename DeviceTypeTraits<TDeviceType>::memory_resource;
        using StagingMR = typename DeviceTypeTraits<TDeviceType>::host_staging_memory_resource;
        using TensorType = Tensor<TPrecision, MR>;
        using IndexTensorType = Tensor<TensorDataType::INT32, MR>;

        static constexpr bool kTableInFile = ( TTableResidency == EmbeddingTableResidency::File );

        static_assert( TTableResidency != EmbeddingTableResidency::Host,
            "NgramEmbedding: the table is on the device or in a file; pinned host memory holds no table this size" );

        explicit NgramEmbedding( const std::string& name, const NgramEmbeddingConfig& config,
            std::optional<DeviceId> device_id = std::nullopt )
            : ComponentBase( name ), config_( config )
        {
            config_.validate();

            if ( device_id.has_value() )
            {
                if ( device_id->type != TDeviceType )
                {
                    throw std::invalid_argument( "NgramEmbedding: device type mismatch" );
                }

                owned_exec_context_ = createExecutionContext( device_id.value() );
                this->setExecutionContext( owned_exec_context_.get() );
            }
        }

        ~NgramEmbedding() override = default;

        /**
         * @brief Map the table's file. Before the first prefill; the file stays mapped for the component's life.
         *
         * @throws std::invalid_argument when the file's `weight` is not FP8 E4M3 [table_rows, row_width] or its
         *         `weight_scale` is not one FP32 value.
         */
        void mapTable( const std::filesystem::path& file ) requires kTableInFile
        {
            dropReadAhead();
            prefetch_ = {};

            auto reader = std::make_unique<WeightsReader>( file );

            const shape_t expected{ config_.getTableRows(), config_.getRowWidth() };

            if ( !reader->hasTensor( "weight" ) || reader->getTensorDataType( "weight" ) != TensorDataType::FP8_E4M3
                || reader->getTensorShape( "weight" ) != expected )
            {
                throw std::invalid_argument( std::format(
                    "NgramEmbedding '{}': {} must hold 'weight' at FP8 E4M3 [{}, {}]", this->getName(), Core::utf8FromPath( file ),
                    expected[ 0 ], expected[ 1 ] ) );
            }

            if ( !reader->hasTensor( "weight_scale" ) || reader->getTensorDataType( "weight_scale" ) != TensorDataType::FP32
                || reader->getTensorSizeBytes( "weight_scale" ) != sizeof( float ) )
            {
                throw std::invalid_argument( std::format(
                    "NgramEmbedding '{}': {} must hold one FP32 'weight_scale'", this->getName(), Core::utf8FromPath( file ) ) );
            }

            const auto scale_blob = reader->readTensorBlob<CpuMemoryResource>( "weight_scale" );
            std::memcpy( &table_scale_, scale_blob.data(), sizeof( float ) );

            if ( !std::isfinite( table_scale_ ) || table_scale_ <= 0.0f )
            {
                throw std::invalid_argument( std::format(
                    "NgramEmbedding '{}': {} has a table scale of {}", this->getName(), Core::utf8FromPath( file ), table_scale_ ) );
            }

            table_bytes_ = reader->mappedTensorBytes( "weight" );
            table_file_ = std::move( reader );
        }

        /**
         * @brief Embed a chunk starting at @p position_offset.
         *
         * At offset 0 the sequence starts here and the history is all eos; past that the retained ids supply it.
         */
        TensorType& prefill( const IndexTensorType& token_ids, dim_t position_offset )
        {
            if ( position_offset == 0 )
            {
                resetState();
            }

            auto& output = run( token_ids, position_offset > 0, true );

            this->publish( ComputePass::Prefill, "output", output );

            return output;
        }

        /**
         * @brief Start reading the rows of the chunk after the last one, while the device computes the last one.
         *
         * With the table in its file, a chunk whose pages are not in the system's cache waits for the drive with the
         * device idle: a quarter of a 64K prompt's prefill the first time its text is seen (Dnn/Models/Qwen4/Qwen4-MoE.md 5.1).
         * The next prefill() must be of these tokens, at the position after the last chunk's; anything else that moves the
         * history drops the read. Waits for the work already on the stream, to read the ids back. Nothing with the table
         * on the device.
         *
         * @param token_ids The next chunk, [B, T].
         */
        void readAhead( const IndexTensorType& token_ids )
        {
            if constexpr ( kTableInFile )
            {
                requireReady( token_ids, true );
                dropReadAhead();

                auto ids = ngram_ids_->view( shape_t{ token_ids.shape()[ 0 ], token_ids.shape()[ 1 ], config_.getHeads() } );
                operation_->hash( token_ids, *history_, ids, false );

                const dim_t entries = locateRows( ids );
                HostRowTensorType& staging = *host_rows_[ 1 - staged_ ];

                // The other staging buffer: the last chunk's rows have left it, since locateRows() waited for the stream.
                read_ahead_entries_ = entries;
                read_ahead_ = std::async( std::launch::async, [this, &staging]() { stageRows( staging ); } );
            }
        }

        /**
         * @brief Ask the drive for the rows of the last of @p token_ids, a token some later decode is likely to be of, while
         *        the device does something else. Nothing with the table on the device.
         *
         * A hint: the decode finds its rows itself, in the system's cache if this came in time. The first read of a token's
         * rows takes about 0.2 ms, which the device would wait for (Dnn/Models/Qwen4/Qwen4-MoE.md 9, decision 7).
         *
         * @param token_ids The ids up to and including it, in host memory.
         */
        void prefetchRowsOfLast( std::span<const std::int32_t> token_ids )
        {
            if constexpr ( kTableInFile )
            {
                if ( !table_file_ || token_ids.empty() )
                    return;

                std::vector<std::span<const std::byte>> rows;

                for ( const dim_t row : config_.rowsOfLast( token_ids ) )
                    rows.push_back( tableRow( row ) );

                // Waits for the last one, long done by the next token.
                prefetch_ = std::async( std::launch::async, [ rows = std::move( rows ) ]() { prefetchMappedRanges( rows ); } );
            }
        }

        /// Forget a readAhead() whose chunk is not coming; waits for a read under way.
        void dropReadAhead()
        {
            if ( read_ahead_.valid() )
            {
                read_ahead_.wait();
                read_ahead_ = {};
            }
        }

        /**
         * @brief Host work for the next decode(): with the table in its file, hash @p token_ids without advancing
         * the history and copy the rows they name to the device. Nothing with the table on the device.
         *
         * Outside a recorded step: it reads the ids back to the host and waits for them. Repeating it for the same
         * token is harmless, which the replay self-check relies on.
         */
        void prepareDecode( const IndexTensorType& token_ids )
        {
            if constexpr ( kTableInFile )
            {
                requireReady( token_ids, true );
                resizeViews( token_ids.shape() );
                dropReadAhead();

                operation_->hash( token_ids, *history_, *ngram_ids_view_, false );
                readRowsFromFile();
            }
        }

        /// Embed one token, or a few in a row, against the retained ids; with the table in its file, after
        /// prepareDecode() of them.
        TensorType& decode( const IndexTensorType& token_ids, dim_t /*position*/ )
        {
            auto& output = run( token_ids, true, false );

            this->publish( ComputePass::Decode, "output", output );

            return output;
        }

        /**
         * @brief decode() of several tokens that may yet be rejected (Gemma4Mtp.md 4.7): the retained ids are left as
         *        they were, and @p token_ids kept for advanceState().
         *
         * @param token_ids [1, T], T up to the decode tokens the component was built for.
         */
        TensorType& decodeTokens( const IndexTensorType& token_ids, dim_t /*position*/ )
        {
            requireBuilt( "decodeTokens" );
            requireKeptTokens( token_ids.shape(), "decodeTokens" );

            auto& output = run( token_ids, true, false, false );

            auto kept = kept_ids_->view( token_ids.shape() );
            copy( token_ids, kept, this->getExecutionContext() );

            this->publish( ComputePass::Decode, "output", output );

            return output;
        }

        /// Advance the retained ids over the first @p tokens of the last decodeTokens(), the ones that stay. Before the
        /// prepareDecode() of the tokens after them: it hashes over the row numbers that left.
        void advanceState( dim_t tokens )
        {
            const shape_t kept_shape{ 1, tokens };

            requireBuilt( "advanceState" );
            requireKeptTokens( kept_shape, "advanceState" );
            dropReadAhead();

            auto ids = ngram_ids_->view( shape_t{ 1, tokens, config_.getHeads() } );
            operation_->hash( kept_ids_->view( kept_shape ), *history_, ids );
        }

        /// The table rows of the last prefill or decode, [B, T, heads]; not after a readAhead() or an advanceState(), which
        /// hash over them.
        const IndexTensorType& ngramIds() const
        {
            requireBuilt( "ngramIds" );

            return *ngram_ids_view_;
        }

        /// The next prefill starts a fresh sequence.
        void resetState()
        {
            requireBuilt( "resetState" );

            dropReadAhead();
            fill( *history_, static_cast<std::int32_t>( config_.getEosTokenId() ), this->getExecutionContext() );
            state_primed_ = false;
        }

        /// Where a snapshot of the retained ids lives: host memory, pinned on CUDA, [B, history length].
        using StateSnapshot = Tensor<TensorDataType::INT32, HostReadableStagingMemoryResource<TDeviceType>>;

        /// A snapshot sized for the built geometry. Allocates; hold it and reuse it.
        StateSnapshot makeStateSnapshot() const
        {
            requireBuilt( "makeStateSnapshot" );

            return StateSnapshot( this->hostReadableStagingDeviceId(), history_->shape(), this->getName() + ".state_snapshot" );
        }

        /// Copy the retained ids out, ordered on the stream: the host may read or free @p destination once it
        /// synchronizes. Refused before any chunk was seen, as CausalConv1d refuses it: there is no history.
        void snapshotState( StateSnapshot& destination ) const
        {
            requireBuilt( "snapshotState" );
            requireMatchingSnapshot( destination, "snapshotState" );

            if ( !state_primed_ )
            {
                throw std::logic_error( std::format(
                    "NgramEmbedding '{}': snapshotState before any chunk was seen -- there is no history yet", this->getName() ) );
            }

            copy( *history_, destination, this->getExecutionContext() );
        }

        /// Replace the retained ids, and with them the fact that there are retained ids. Ordered on the stream:
        /// @p source is the copy's until it synchronizes.
        void restoreState( const StateSnapshot& source )
        {
            requireBuilt( "restoreState" );
            requireMatchingSnapshot( source, "restoreState" );
            dropReadAhead();

            copy( source, *history_, this->getExecutionContext() );

            state_primed_ = true;
        }

        std::vector<std::string> getParameterNames() const override
        {
            if constexpr ( kTableInFile )
            {
                return {};
            }
            else
            {
                return { "weight" };
            }
        }

        std::vector<ITensor*> getParameters() const override
        {
            if ( !table_ )
            {
                return {};
            }

            return { table_.get() };
        }

        std::vector<ITensor*> getGradients() const override
        {
            return {};
        }

        dim_t parameterCount() const override
        {
            if constexpr ( kTableInFile )
            {
                return config_.getTableRows() * config_.getRowWidth();
            }
            else
            {
                return table_ ? table_->size() : 0;
            }
        }

        void loadParameter( const std::string& name, const ITensorBlob& blob ) override
        {
            if ( kTableInFile || name != "weight" )
            {
                throw std::invalid_argument( std::format( "NgramEmbedding '{}': no parameter '{}'", this->getName(), name ) );
            }

            this->loadParameterFromBlob( "weight", blob, *table_, table_->shape() );
        }

        void saveFlatTensors( SafeTensorsWriter& writer, const std::string& prefix, TensorSavePass pass ) const override
        {
            if ( table_ )
            {
                this->saveParameterToWriter( writer, prefix + ".weight", *table_, pass );
            }
        }

        void save_( ModelArchive& archive, SerializationMode /*mode*/ ) const override
        {
            SerializationMetadata meta;
            meta.set( "type", "NgramEmbedding" )
                .set( "version", std::int64_t( 1 ) )
                .set( "name", this->getName() );

            archive.writeMetadata( "meta.json", meta );

            if ( table_ )
            {
                this->saveParameterToArchive( archive, "weight", *table_ );
            }
        }

        DeviceId getDeviceId() const override
        {
            return this->getExecutionContext()->getDeviceId();
        }

        void synchronize() override
        {
            this->getExecutionContext()->synchronize();
        }

        const ComponentType getType() const override
        {
            return ComponentType::NgramEmbedding;
        }

        std::vector<const ITensor*> getOutputs() const override
        {
            if ( !output_ )
            {
                return {};
            }

            return { output_.get() };
        }

        std::vector<ObservableStage> getObservableStages() const override
        {
            return { { "output", ComputePassMask{ ComputePass::Prefill, ComputePass::Decode } } };
        }

        MemoryStats getMemoryStats() const override
        {
            MemoryStats stats;

            if ( table_ )
            {
                stats.device_parameter_bytes += occupiedTensorBytes( *table_ );
            }

            for ( const ITensor* tensor : { static_cast<const ITensor*>( history_.get() ), static_cast<const ITensor*>( ngram_ids_.get() ),
                                            static_cast<const ITensor*>( output_.get() ), static_cast<const ITensor*>( rows_.get() ),
                                            static_cast<const ITensor*>( kept_ids_.get() ) } )
            {
                if ( tensor )
                {
                    stats.device_state_bytes += occupiedTensorBytes( *tensor );
                }
            }

            for ( const ITensor* tensor : { static_cast<const ITensor*>( host_ids_.get() ), static_cast<const ITensor*>( host_rows_[ 0 ].get() ),
                                            static_cast<const ITensor*>( host_rows_[ 1 ].get() ) } )
            {
                if ( tensor )
                {
                    stats.host_state_bytes += occupiedTensorBytes( *tensor );
                }
            }

            return stats;
        }

        MemoryStats getRequiredMemory( const BuildContext& context ) const override
        {
            const auto& input_shape = context.inputShape();

            validateInputShape( input_shape );

            const std::size_t granularity = context.getAllocationGranularity();
            const dim_t tokens = input_shape[ 0 ] * input_shape[ 1 ];
            const dim_t entries = tokens * config_.getHeads();

            MemoryStats stats;

            if ( !kTableInFile && !table_ )
            {
                stats.device_parameter_bytes += context.occupiedParameterBytes(
                    storageBytes<TPrecision>( config_.getTableRows() * config_.getRowWidth() ) );
            }

            stats.device_state_bytes += occupiedDeviceBytes(
                storageBytes<TensorDataType::INT32>( input_shape[ 0 ] * config_.getHistoryLength() ), granularity );
            stats.device_state_bytes += occupiedDeviceBytes( storageBytes<TensorDataType::INT32>( entries ), granularity );
            stats.device_state_bytes += occupiedDeviceBytes(
                storageBytes<TPrecision>( tokens * config_.getEmbeddingDim() ), granularity );

            if ( context.getDecodeTokens() > 1 )
            {
                stats.device_state_bytes += occupiedDeviceBytes(
                    storageBytes<TensorDataType::INT32>( context.getDecodeTokens() ), granularity );
            }

            if constexpr ( kTableInFile )
            {
                const dim_t row_bytes = entries * config_.getRowWidth();

                stats.device_state_bytes += occupiedDeviceBytes( storageBytes<TensorDataType::UINT8>( row_bytes ), granularity );
                stats.host_state_bytes += storageBytes<TensorDataType::INT32>( entries ) + 2 * storageBytes<TensorDataType::UINT8>( row_bytes );
            }

            return stats;
        }

        std::string toString() const override
        {
            std::ostringstream oss;
            oss << "NgramEmbedding: " << this->getName() << std::endl;
            oss << "Orders 2.." << config_.getNgramSize() << ", " << config_.getHeads() << " heads, table "
                << config_.getTableRows() << " x " << config_.getRowWidth()
                << ( kTableInFile ? ", FP8 in a mapped file" : "" ) << std::endl;

            return oss.str();
        }

    protected:

        void onExecutionContextSet() override
        {
            operation_ = std::make_shared<OpType>( this->getExecutionContext(), config_ );
        }

        void onBuilding( const BuildContext& context ) override
        {
            const auto& input_shape = context.inputShape();

            validateInputShape( input_shape );
            dropReadAhead();

            auto device = this->getExecutionContext()->getDeviceId();
            const std::string n = this->getName();
            const dim_t entries = input_shape[ 0 ] * input_shape[ 1 ] * config_.getHeads();

            if constexpr ( kTableInFile )
            {
                rows_ = std::make_shared<RowTensorType>( device, shape_t{ entries * config_.getRowWidth() }, n + ".rows" );
                host_ids_ = std::make_shared<HostIndexTensorType>( device, shape_t{ entries }, n + ".host_ids" );

                for ( auto& staging : host_rows_ )
                    staging = std::make_shared<HostRowTensorType>( device, shape_t{ entries * config_.getRowWidth() }, n + ".host_rows" );

                mapped_rows_.reserve( static_cast<std::size_t>( entries ) );
            }
            else
            {
                if ( !table_ )
                {
                    table_ = this->template makeParameter<TensorType>(
                        context, shape_t{ config_.getTableRows(), config_.getRowWidth() }, n + ".weight" );
                }

                if ( context.shouldInitializeParameters() )
                {
                    fill_uniform( *table_, -0.02f, 0.02f, this->getExecutionContext() );
                }

                operation_->setParameters( table_.get(), nullptr );
            }

            operation_->build( context );

            batch_ = input_shape[ 0 ];

            history_ = std::make_shared<IndexTensorType>( device, shape_t{ batch_, config_.getHistoryLength() }, n + ".history" );
            ngram_ids_ = std::make_shared<IndexTensorType>( device, shape_t{ input_shape[ 0 ], input_shape[ 1 ], config_.getHeads() }, n + ".ngram_ids" );
            output_ = std::make_shared<TensorType>( device, shape_t{ input_shape[ 0 ], input_shape[ 1 ], config_.getEmbeddingDim() }, n + ".output" );

            kept_ids_.reset();

            if ( context.getDecodeTokens() > 1 )
            {
                kept_ids_ = std::make_shared<IndexTensorType>( device, shape_t{ 1, context.getDecodeTokens() }, n + ".kept_ids" );
            }

            built_tokens_ = input_shape[ 0 ] * input_shape[ 1 ];
            view_shape_ = shape_t{};

            fill( *history_, static_cast<std::int32_t>( config_.getEosTokenId() ), this->getExecutionContext() );
            state_primed_ = false;
        }

        void onTrainingModeChanging( TrainingMode /*training_mode*/ ) override
        {
        }

    private:
        using OpType = typename OperationTraits<OperationType::NgramEmbeddingOp, TDeviceType, TPrecision>::type;
        using RowTensorType = Tensor<TensorDataType::UINT8, MR>;
        using HostIndexTensorType = Tensor<TensorDataType::INT32, StagingMR>;
        using HostRowTensorType = Tensor<TensorDataType::UINT8, StagingMR>;

        NgramEmbeddingConfig config_;

        std::unique_ptr<IExecutionContext> owned_exec_context_{ nullptr };
        std::shared_ptr<OpType> operation_{ nullptr };

        std::shared_ptr<TensorType> table_{ nullptr };

        // The table in its file: the mapping, its FP8 bytes and the one scale.
        std::unique_ptr<WeightsReader> table_file_{ nullptr };
        std::span<const std::byte> table_bytes_{};
        float table_scale_{ 0.0f };

        // FP8 rows on the device, and their host staging: [entries * row_width] bytes, ids [entries]. Two stagings, so that
        // the next chunk's rows are read into one while the last chunk's leave the other; staged_ is the last one copied.
        std::shared_ptr<RowTensorType> rows_{ nullptr };
        std::shared_ptr<HostIndexTensorType> host_ids_{ nullptr };
        std::array<std::shared_ptr<HostRowTensorType>, 2> host_rows_{};
        std::size_t staged_{ 0 };

        // Where the rows last located are in the mapped file; the read-ahead's while it runs.
        std::vector<std::span<const std::byte>> mapped_rows_{};
        dim_t read_ahead_entries_{ 0 };

        // Declared after everything its thread touches: destroying it waits for the read.
        std::future<void> read_ahead_{};
        std::future<void> prefetch_{};

        // The last ngram_size - 1 token ids, [B, ngram_size - 1]: the hash's whole memory.
        std::shared_ptr<IndexTensorType> history_{ nullptr };
        bool state_primed_{ false };
        dim_t batch_{ 0 };

        // The last decodeTokens()'s ids, [1, decode tokens]; null where one token is decoded at a time.
        std::shared_ptr<IndexTensorType> kept_ids_{ nullptr };

        std::shared_ptr<IndexTensorType> ngram_ids_{ nullptr };
        std::shared_ptr<TensorType> output_{ nullptr };
        std::optional<IndexTensorType> ngram_ids_view_;
        std::optional<TensorType> output_view_;
        dim_t built_tokens_{ 0 };
        shape_t view_shape_{};

        void requireKeptTokens( const shape_t& input_shape, const char* caller ) const
        {
            validateInputShape( input_shape );

            const dim_t capacity = kept_ids_ ? kept_ids_->shape()[ 1 ] : 0;

            if ( input_shape[ 0 ] != 1 || input_shape[ 1 ] < 1 || input_shape[ 1 ] > capacity )
            {
                throw std::invalid_argument( std::format(
                    "NgramEmbedding '{}': {} of [{}, {}] tokens; one sequence of up to {}, the decode tokens it was built for",
                    this->getName(), caller, input_shape[ 0 ], input_shape[ 1 ], capacity ) );
            }
        }

        TensorType& run( const IndexTensorType& token_ids, bool use_state, bool read_rows, bool advance_history = true )
        {
            requireReady( token_ids, use_state );
            resizeViews( token_ids.shape() );

            if constexpr ( kTableInFile )
            {
                // A prefill reads its rows here; a decode reads them in prepareDecode(), and hashes again only to
                // advance the history, writing the same ids.
                operation_->hash( token_ids, *history_, *ngram_ids_view_, advance_history );

                if ( read_rows && read_ahead_.valid() )
                {
                    takeReadAhead( token_ids.shape() );
                } else if ( read_rows )
                {
                    readRowsFromFile();
                }

                operation_->dequantizeRows( *rows_, table_scale_, *output_view_ );
            }
            else
            {
                operation_->hash( token_ids, *history_, *ngram_ids_view_, advance_history );
                operation_->gather( *ngram_ids_view_, *output_view_ );
            }

            state_primed_ = true;

            return *output_view_;
        }

        // The rows the last hash named, from the mapped file into the device's row buffer.
        void readRowsFromFile()
        {
            const dim_t entries = locateRows( *ngram_ids_view_ );

            stageRows( *host_rows_[ staged_ ] );
            uploadRows( entries );
        }

        // The rows readAhead() staged for this chunk.
        void takeReadAhead( const shape_t& input_shape )
        {
            read_ahead_.get();

            const dim_t entries = input_shape[ 0 ] * input_shape[ 1 ] * config_.getHeads();

            if ( entries != read_ahead_entries_ )
            {
                throw std::logic_error( std::format( "NgramEmbedding '{}': readAhead() was given {} tokens and the chunk has {}",
                    this->getName(), read_ahead_entries_ / config_.getHeads(), entries / config_.getHeads() ) );
            }

            staged_ = 1 - staged_;
            uploadRows( entries );
        }

        [[nodiscard]] std::span<const std::byte> tableRow( dim_t row ) const
        {
            const auto width = static_cast<std::size_t>( config_.getRowWidth() );

            return table_bytes_.subspan( static_cast<std::size_t>( row ) * width, width );
        }

        // The file's bytes of every row the ids name, into mapped_rows_. Waits for the stream.
        dim_t locateRows( const IndexTensorType& row_ids )
        {
            if ( !table_file_ )
            {
                throw std::logic_error( std::format( "NgramEmbedding '{}': no table file mapped -- call mapTable() first", this->getName() ) );
            }

            const dim_t entries = row_ids.size();
            const dim_t table_rows = config_.getTableRows();

            auto host_ids = host_ids_->view( shape_t{ entries } );
            auto device_ids = row_ids.view( shape_t{ entries } );

            copy( device_ids, host_ids, this->getExecutionContext() );
            this->getExecutionContext()->synchronize();

            const std::int32_t* ids = static_cast<const std::int32_t*>( host_ids.rawData() );
            mapped_rows_.clear();

            for ( dim_t entry = 0; entry < entries; ++entry )
            {
                const dim_t row = ids[ entry ];

                if ( row < 0 || row >= table_rows )
                {
                    throw std::runtime_error( std::format(
                        "NgramEmbedding '{}': the hash named row {} of a {}-row table", this->getName(), row, table_rows ) );
                }

                mapped_rows_.push_back( tableRow( row ) );
            }

            return entries;
        }

        // The located rows into @p staging. Touches host memory alone, so readAhead() runs it on its own thread.
        void stageRows( HostRowTensorType& staging ) const
        {
            // The rows are scattered over the whole table, so the drive is given all of them before the first is read.
            prefetchMappedRanges( mapped_rows_ );

            std::byte* staged = static_cast<std::byte*>( staging.rawData() );

            for ( const auto& row : mapped_rows_ )
            {
                std::memcpy( staged, row.data(), row.size() );
                staged += row.size();
            }
        }

        void uploadRows( dim_t entries )
        {
            const dim_t bytes = entries * config_.getRowWidth();
            auto host_rows = host_rows_[ staged_ ]->view( shape_t{ bytes } );
            auto device_rows = rows_->view( shape_t{ bytes } );

            copy( host_rows, device_rows, this->getExecutionContext() );
        }

        void requireReady( const IndexTensorType& token_ids, bool use_state ) const
        {
            requireBuilt( "run" );

            const auto& input_shape = token_ids.shape();

            validateInputShape( input_shape );

            if ( input_shape[ 0 ] != batch_ || input_shape[ 0 ] * input_shape[ 1 ] > built_tokens_ )
            {
                throw std::invalid_argument( std::format(
                    "NgramEmbedding '{}': input exceeds the built shape", this->getName() ) );
            }

            // A continuation before any chunk would hash against an eos history that stands for nothing.
            if ( use_state && !state_primed_ )
            {
                throw std::logic_error( std::format(
                    "NgramEmbedding '{}': continuation requested before any chunk was seen -- call prefill() at "
                    "position 0 first", this->getName() ) );
            }
        }

        void resizeViews( const shape_t& input_shape )
        {
            if ( input_shape != view_shape_ )
            {
                ngram_ids_view_.emplace( ngram_ids_->view( shape_t{ input_shape[ 0 ], input_shape[ 1 ], config_.getHeads() } ) );
                output_view_.emplace( output_->view( shape_t{ input_shape[ 0 ], input_shape[ 1 ], config_.getEmbeddingDim() } ) );
                view_shape_ = input_shape;
            }
        }

        void requireMatchingSnapshot( const StateSnapshot& snapshot, const char* caller ) const
        {
            if ( snapshot.shape() != history_->shape() )
            {
                throw std::invalid_argument( std::format(
                    "NgramEmbedding '{}': {} was given a snapshot shaped for a different geometry -- take it from "
                    "makeStateSnapshot() on this component", this->getName(), caller ) );
            }
        }

        void requireBuilt( const char* caller ) const
        {
            if ( !this->isBuilt() )
            {
                throw std::runtime_error( std::format( "NgramEmbedding '{}': {} before build", this->getName(), caller ) );
            }
        }

        void validateInputShape( const shape_t& input_shape ) const
        {
            if ( input_shape.size() != 2 )
            {
                throw std::invalid_argument( std::format(
                    "NgramEmbedding '{}': token ids must be rank 2 [B, T], got rank {}", this->getName(), input_shape.size() ) );
            }
        }
    };
}
