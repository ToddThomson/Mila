/**
 * @file Gemma.VisionTower.ixx
 * @brief Gemma 4 26B-A4B's image input: an encoder over an image's patches, pooled and projected to the decoder's width.
 */

export module Dnn.Components.GemmaVisionTower;

import std;
export import Dnn.Components.GemmaVisionTowerConfig;
export import Dnn.Components.GemmaVisionLayer;
export import Dnn.Components.GemmaVisionPooler;
export import Dnn.Components.GemmaMultimodalEmbedder;

import Dnn.ImageWeightsPlacement;
import Dnn.PreparedImage;
import Dnn.Tensor;
import Dnn.TensorTypes;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeTraits;
import Dnn.TensorOps;
import Dnn.Component;
import Dnn.ComponentType;
import Dnn.CompositeComponent;
import Dnn.Components.GemmaVisionTowerWorkspace;
import Dnn.Components.VisionTowerParts;
import Dnn.Components.Linear;
import Compute.Device;
import Compute.DeviceAllocation;
import Compute.DeviceArena;
import Compute.DeviceType;
import Compute.DeviceTypeTraits;
import Compute.IExecutionContext;
import Compute.CpuMemoryResource;
import Serialization.Tensor;
import Serialization.WeightsReader;

namespace Mila::Dnn
{
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Dnn::Serialization;

    /**
     * @brief Turns one image into soft tokens for the decoder (Gemma4Modality.md 4).
     *
     *   x = patch_proj( 2 * pixels - 1 ) + column_vector + row_vector
     *   x = layer_i( x ), for each layer
     *   soft tokens = multimodal( pooler( x ) )
     *
     * It reads the image GemmaImageEmbedder reads, cut into one square for each soft token, and cuts each square into the
     * tower's own patches. A token's patches stay together, which is the order the pooler averages; attention takes a patch's
     * place from its position alone. The table of positions stays in host memory, since an image needs a few of its rows.
     *
     * It computes in one block of memory, its own or one lent by a decoder that has it idle until the prompt is read
     * (installBlock). With its weights in host memory (ImageWeightsPlacement::Host) the block also has room for the places they
     * take turns in (VisionTowerParts), and only two of the layers are built.
     */
    export template<DeviceType TDeviceType, TensorDataType TPrecision>
        requires PrecisionSupportedOnDevice<TPrecision, TDeviceType>
    class GemmaVisionTower : public CompositeComponent<TDeviceType, TPrecision>
    {
    public:
        using MR = typename DeviceTypeTraits<TDeviceType>::memory_resource;
        using CompositeComponentBase = CompositeComponent<TDeviceType, TPrecision>;
        using TensorType = Tensor<TPrecision, MR>;
        using IndexType = Tensor<TensorDataType::INT32, MR>;
        using HostIndexType = Tensor<TensorDataType::INT32, CpuMemoryResource>;
        using HostTensorType = Tensor<TensorDataType::FP32, CpuMemoryResource>;
        using LinearType = Linear<TDeviceType, TPrecision>;
        using LayerType = GemmaVisionLayer<TDeviceType, TPrecision>;
        using PoolerType = GemmaVisionPooler<TDeviceType, TPrecision>;
        using MultimodalEmbedderType = GemmaMultimodalEmbedder<TDeviceType, TPrecision>;
        using WorkspaceType = GemmaVisionTowerWorkspace<TDeviceType, TPrecision>;
        using PartsType = VisionTowerParts<TDeviceType>;

        /**
         * @param name     The component's name, whatever the weights file names its tensors under.
         * @param config   The tower's geometry.
         * @param context  The execution context to run on, the decoder's; null when a parent supplies it.
         * @param placement Where its weights wait between images.
         * @throws std::invalid_argument When they are to wait in host memory and the device's memory is the host's.
         */
        GemmaVisionTower( const std::string& name, const GemmaVisionTowerConfig& config, IExecutionContext* context = nullptr,
            ImageWeightsPlacement placement = ImageWeightsPlacement::Device )
            : CompositeComponentBase( name ), config_( config ), placement_( placement )
        {
            if ( waitsInHost() && !PartsType::kCanWaitInHost )
            {
                throw std::invalid_argument( std::format(
                    "GemmaVisionTower '{}': {} has no memory apart from the host's", name, deviceTypeToString( TDeviceType ) ) );
            }

            config_.validate();
            createGraph();

            // Hundreds of tensors, most of them one norm's.
            if ( !waitsInHost() )
                this->placeParametersInOneAllocation();

            if ( context != nullptr )
                this->setExecutionContext( context );
        }

        [[nodiscard]] ImageWeightsPlacement placement() const noexcept
        {
            return placement_;
        }

        /**
         * @brief Compute in this block, and place the weights that wait in host memory in it: before build().
         *
         * @param block At least blockBytes(). What it holds is lost when an image is read.
         */
        void installBlock( std::shared_ptr<DeviceArena> block )
        {
            if ( this->isBuilt() )
                throw std::logic_error( "GemmaVisionTower::installBlock: must be called before build()" );

            block_ = std::move( block );
            block_is_lent_ = true;
        }

        /// The bytes of the block a build at this context computes in.
        [[nodiscard]] std::size_t blockBytes( const BuildContext& context ) const
        {
            validateBuildContext( context );

            const Contexts contexts = childContexts( context );

            return computingBytes( contexts ) + towerParts( contexts ).deviceBytes();
        }

        /// The bytes of each allocation it pins: the two buffers its weights pass through, where they wait in host memory.
        [[nodiscard]] std::vector<std::size_t> pinnedHostBlocks( const BuildContext& context ) const
        {
            validateBuildContext( context );

            return towerParts( childContexts( context ) ).pinnedHostBlocks();
        }

        /**
         * @brief Read one image from the host.
         *
         * @return Soft tokens [1, image.tokens(), model_dim], in the block: until the next call, or until whoever lent the
         *         block computes in it.
         * @throws std::invalid_argument When its squares are not this tower's, or it has more than the build holds.
         */
        TensorType& embed( const PreparedImage& image )
        {
            if ( !this->isBuilt() )
                throw std::runtime_error( "GemmaVisionTower::embed: must be built before embed()." );

            validateImage( image );

            const dim_t patches = image.tokens() * config_.getPatchesPerToken();
            const dim_t width = config_.getEmbeddingDim();

            HostTensorType pixels( Device::Cpu(), shape_t{ 1, patches, config_.getPatchDim() } );
            HostIndexType places( Device::Cpu(), shape_t{ patches, 2 } );
            HostTensorType vectors( Device::Cpu(), shape_t{ 1, patches, width } );
            cutPatches( image, pixels.data(), places.data() );
            positionVectors( places.data(), patches, vectors.data() );

            // The pixels and the position vectors wait in slots the layers write over.
            auto* context = this->getExecutionContext();
            auto device_pixels = workspace_.first->view( pixels.shape() );
            auto device_vectors = workspace_.second->view( vectors.shape() );
            auto positions = positions_->view( places.shape() );
            copy( pixels, device_pixels, context );
            copy( vectors, device_vectors, context );
            copy( places, positions, context );

            // The host tensors end with this call.
            context->synchronize();

            return parts_.readImage( [&]() -> TensorType&
                {
                    auto& stream = parts_.withFront( [&]() -> TensorType& { return patch_projection_->forward( device_pixels ); } );
                    add( stream, device_vectors, stream, context );

                    for ( std::size_t i = 0; i < static_cast<std::size_t>( config_.getNumLayers() ); ++i )
                        parts_.withLayer( i, [&] { layers_[ i % layers_.size() ]->forward( stream, positions ); } );

                    return parts_.withEnd( [&]() -> TensorType& { return multimodal_->forward( pooler_->forward( stream ) ); } );
                } );
        }

        /// The name every tensor in a tower's weights file is under (Tools/Converters/Gemma/convert_image.py).
        static constexpr std::string_view kWeightsPrefix = "vision_tower.";

        /**
         * @brief Load the tower's own weights file into this component, whatever this component is named.
         *
         * @throws std::runtime_error When a tensor is not a vision tower's, or one the tower needs is missing.
         */
        void loadParameters( WeightsReader& reader )
        {
            if ( waitsInHost() )
            {
                loadIntoHost( reader );

                return;
            }

            std::set<std::string> loaded;

            auto consume = [&]( const std::string& full_name, const Serialization::ITensorBlob& blob )
            {
                const std::string name = nameInTower( full_name );
                loadTensor( name, blob );
                loaded.insert( name );

                // The reader reuses its staging slot when this returns.
                this->getExecutionContext()->synchronize();
            };

            // Pinned on CUDA, the host's own memory on the CPU, shared memory on Metal.
            reader.streamTensorBlobs<typename DeviceTypeTraits<TDeviceType>::host_staging_memory_resource>(
                consume, this->getExecutionContext()->getDeviceId().index );

            this->getExecutionContext()->synchronize();
            this->getExecutionContext()->releaseLoadStaging();

            requireEveryTensor( loaded.size() );
        }

        /// The tower's one weight of its own, the table of positions; the rest are its children's.
        void loadParameter( const std::string& name, const ITensorBlob& blob ) override
        {
            const shape_t shape{ 2 * config_.getPositionCount(), config_.getEmbeddingDim() };

            if ( name != "position_table" )
            {
                throw std::runtime_error( std::format(
                    "GemmaVisionTower '{}': has no parameter '{}'", this->getName(), name ) );
            }

            if ( blob.getMetadata().dtype != TensorDataType::BF16 || blob.getMetadata().shape != shape )
            {
                throw std::invalid_argument( std::format(
                    "GemmaVisionTower '{}': position_table is {} {}, not BF16 {}", this->getName(),
                    tensorDataTypeToString( blob.getMetadata().dtype ), shapeToString( blob.getMetadata().shape ), shapeToString( shape ) ) );
            }

            position_table_.resize( static_cast<std::size_t>( elementCount( shape ) ) );
            std::memcpy( position_table_.data(), blob.data(), position_table_.size() * sizeof( std::uint16_t ) );
        }

        const ComponentType getType() const override
        {
            return ComponentType::VisionTower;
        }

        /// The table of positions, and weights that wait in host memory, are in the host's ordinary memory, which these figures
        /// do not count: their host bytes are pinned ones.
        MemoryStats getMemoryStats() const override
        {
            MemoryStats stats;

            for ( const auto& child : this->getComponents() )
                stats += child->getMemoryStats();

            // The children's weights are then placed in the block, which is counted below or by whoever lent it.
            if ( waitsInHost() )
            {
                stats.device_parameter_bytes = 0;

                for ( const std::size_t bytes : parts_.pinnedHostBlocks() )
                    stats.host_state_bytes += bytes;
            }

            if ( block_ != nullptr && !block_is_lent_ )
                stats.device_state_bytes += occupiedDeviceBytes( block_->capacity(), allocationGranularity( this->getDeviceId() ) );

            if ( positions_ != nullptr )
                stats.device_state_bytes += occupiedTensorBytes( *positions_ );

            return this->foldBuiltParameterArena( stats );
        }

        /**
         * @brief What onBuilding() would allocate for [1, n, square_dim], n the most soft tokens one image is given.
         *
         * @param context Its installed output (BuildContext::withInstalledOutput) says that the block is lent.
         */
        MemoryStats getRequiredMemory( const BuildContext& context ) const override
        {
            validateBuildContext( context );

            const Contexts contexts = childContexts( this->parameterArenaPricing( context ) );
            const std::size_t granularity = context.getAllocationGranularity();

            MemoryStats stats;
            stats += patchProjection()->getRequiredMemory( contexts.patches.withInstalledOutput( true ) );

            for ( dim_t i = 0; i < builtLayers(); ++i )
                stats += layer( i )->getRequiredMemory( contexts.stream );

            stats += pooler()->getRequiredMemory( contexts.stream.withInstalledOutput( true ) );
            stats += multimodal()->getRequiredMemory( contexts.tokens.withInstalledOutput( true ) );

            if ( waitsInHost() )
            {
                stats.device_parameter_bytes = 0;

                for ( const std::size_t bytes : pinnedHostBlocks( context ) )
                    stats.host_state_bytes += bytes;
            }

            if ( !context.hasInstalledOutput() )
                stats.device_state_bytes += occupiedDeviceBytes( blockBytes( context ), granularity );

            const dim_t patches = contexts.stream.inputShape()[ 1 ];
            stats.device_state_bytes += occupiedDeviceBytes( storageBytes<TensorDataType::INT32>( 2 * patches ), granularity );

            return this->foldParameterArena( stats, context );
        }

        std::string toString() const override
        {
            return std::format( "GemmaVisionTower '{}': {}\n", this->getName(), config_.toString() );
        }

        const GemmaVisionTowerConfig& getConfig() const noexcept
        {
            return config_;
        }

        /// The side in pixels of the square an image gives for each soft token.
        [[nodiscard]] dim_t squareSide() const noexcept
        {
            return config_.getPatchSize() * config_.getPoolingSize();
        }

        /// Values of one such square, which is what PreparedImage calls a patch.
        [[nodiscard]] dim_t squareDim() const noexcept
        {
            return 3 * squareSide() * squareSide();
        }

    protected:

        void onBuilding( const BuildContext& context ) override
        {
            validateBuildContext( context );

            const auto device = this->getExecutionContext()->getDeviceId();
            const std::size_t block_bytes = blockBytes( context );

            if ( block_ == nullptr )
                block_ = std::make_shared<DeviceArena>( std::make_unique<MR>( device.index ), block_bytes, this->getName() + ".block" );

            if ( block_->capacity() < block_bytes )
            {
                throw std::logic_error( std::format( "GemmaVisionTower '{}': it computes in {} bytes, and the block lent to it has {}",
                    this->getName(), block_bytes, block_->capacity() ) );
            }

            // Weights that wait in host memory have their places in the block, and the others are placed by the base.
            const Contexts contexts = childContexts( waitsInHost() ? context.withParameterArena( block_ ) : context );
            const dim_t patches = contexts.stream.inputShape()[ 1 ];

            block_->restart();
            computing_ = std::make_unique<TensorType>( device, shape_t{ WorkspaceType::elements( config_, patches ) },
                this->getName() + ".workspace", block_ );
            workspace_ = WorkspaceType::over( *computing_, config_, patches );
            positions_ = std::make_unique<IndexType>( device, shape_t{ patches, 2 }, this->getName() + ".positions" );

            patch_projection_ = patchProjection();
            patch_projection_->installSharedOutput( workspace_.stream );
            pooler_ = pooler();
            pooler_->installSharedOutput( workspace_.pooled );
            multimodal_ = multimodal();
            multimodal_->installSharedOutputs( workspace_.pooled_normed, workspace_.soft_tokens );

            for ( dim_t i = 0; i < builtLayers(); ++i )
            {
                layers_.push_back( layer( i ) );
                layers_.back()->installWorkspace( workspace_ );
            }

            const auto buildFront = [&] { patch_projection_->build( contexts.patches ); };
            const auto buildLayer = [&]( dim_t i ) { layers_[ static_cast<std::size_t>( i ) ]->build( contexts.stream ); };
            const auto buildEnd = [&]
                {
                    pooler_->build( contexts.stream );
                    multimodal_->build( contexts.tokens );
                };

            if ( waitsInHost() )
            {
                parts_ = towerParts( contexts );
                parts_.build( this->getExecutionContext(), *block_, computingBytes( contexts ), buildFront, buildLayer, buildEnd );

                return;
            }

            buildFront();

            for ( dim_t i = 0; i < builtLayers(); ++i )
                buildLayer( i );

            buildEnd();
        }

        void onTrainingModeChanging( TrainingMode training_mode ) override
        {
            for ( const auto& child : this->getComponents() )
                child->setTrainingMode( training_mode );
        }

    private:
        struct Contexts
        {
            BuildContext patches;
            BuildContext stream;
            BuildContext tokens;
        };

        GemmaVisionTowerConfig config_;
        ImageWeightsPlacement placement_{ ImageWeightsPlacement::Device };

        std::shared_ptr<LinearType> patch_projection_{ nullptr };

        // Every layer, or the two that the layers' weights take turns in.
        std::vector<std::shared_ptr<LayerType>> layers_;
        std::shared_ptr<PoolerType> pooler_{ nullptr };
        std::shared_ptr<MultimodalEmbedderType> multimodal_{ nullptr };

        // BF16 as the file has it: a vector for each column, then one for each row.
        std::vector<std::uint16_t> position_table_;

        // What the tower computes in at its front, and its slots there. The weights from host memory have their places after them.
        std::shared_ptr<DeviceArena> block_{ nullptr };
        bool block_is_lent_{ false };
        std::unique_ptr<TensorType> computing_{ nullptr };
        WorkspaceType workspace_;

        // The weights that wait in host memory, from onBuilding(); empty where they do not.
        PartsType parts_;

        // Each patch's column and row.
        std::unique_ptr<IndexType> positions_{ nullptr };

        std::shared_ptr<LinearType> patchProjection() const
        {
            return this->template getComponentAs<LinearType>( this->getName() + ".patch_proj" );
        }

        std::shared_ptr<LayerType> layer( dim_t index ) const
        {
            return this->template getComponentAs<LayerType>( std::format( "{}.layer_{}", this->getName(), index ) );
        }

        std::shared_ptr<PoolerType> pooler() const
        {
            return this->template getComponentAs<PoolerType>( this->getName() + ".pooler" );
        }

        std::shared_ptr<MultimodalEmbedderType> multimodal() const
        {
            return this->template getComponentAs<MultimodalEmbedderType>( this->getName() + ".multimodal" );
        }

        void createGraph()
        {
            const std::string n = this->getName();

            this->addComponent( std::make_shared<LinearType>( n + ".patch_proj",
                LinearConfig( config_.getPatchDim(), config_.getEmbeddingDim() ).withBias( false ) ) );

            for ( dim_t i = 0; i < builtLayers(); ++i )
                this->addComponent( std::make_shared<LayerType>( std::format( "{}.layer_{}", n, i ), config_ ) );

            this->addComponent( std::make_shared<PoolerType>( n + ".pooler", config_ ) );
            this->addComponent( std::make_shared<MultimodalEmbedderType>( n + ".multimodal", config_.getEmbeddingDim(),
                config_.getModelDim(), config_.getRMSNormEpsilon() ) );
        }

        [[nodiscard]] bool waitsInHost() const noexcept
        {
            return placement_ == ImageWeightsPlacement::Host;
        }

        [[nodiscard]] dim_t builtLayers() const noexcept
        {
            return waitsInHost() ? PartsType::builtLayers( config_.getNumLayers() ) : config_.getNumLayers();
        }

        std::size_t computingBytes( const Contexts& contexts ) const
        {
            return arenaPlacedBytes( storageBytes<TPrecision>( WorkspaceType::elements( config_, contexts.stream.inputShape()[ 1 ] ) ) );
        }

        /// The parts its weights wait in host memory as, or none where they stay on the device.
        PartsType towerParts( const Contexts& contexts ) const
        {
            if ( !waitsInHost() )
                return {};

            return PartsType( PartsType::placedBytes( *patchProjection(), contexts.patches ),
                PartsType::placedBytes( *layer( 0 ), contexts.stream ),
                PartsType::placedBytes( *pooler(), contexts.stream ) + PartsType::placedBytes( *multimodal(), contexts.tokens ),
                config_.getNumLayers() );
        }

        /// A tensor's name under this component, from its name in the weights file.
        std::string nameInTower( const std::string& full_name ) const
        {
            if ( !full_name.starts_with( kWeightsPrefix ) )
            {
                throw std::runtime_error( std::format(
                    "GemmaVisionTower '{}': tensor '{}' is not under '{}'; not a vision tower's weights file",
                    this->getName(), full_name, kWeightsPrefix ) );
            }

            return full_name.substr( kWeightsPrefix.size() );
        }

        void loadTensor( const std::string& name, const Serialization::ITensorBlob& blob )
        {
            const auto last_dot = name.rfind( '.' );

            if ( last_dot == std::string::npos )
                loadParameter( name, blob );
            else
                this->findComponent( name.substr( 0, last_dot ) )->loadParameter( name.substr( last_dot + 1 ), blob );
        }

        /// Each name was found in the tower, so the count says whether every one of its weights came: the patch projection,
        /// the position table, the pooler's two, the last norm and projection, and the layers'.
        void requireEveryTensor( std::size_t loaded ) const
        {
            const std::size_t expected = static_cast<std::size_t>( 6 + config_.getNumLayers() * LayerType::kTensors );

            if ( loaded != expected )
            {
                throw std::runtime_error( std::format(
                    "GemmaVisionTower '{}': the weights file has {} of the tower's {} tensors", this->getName(), loaded, expected ) );
            }
        }

        void loadIntoHost( WeightsReader& reader )
        {
            std::vector<std::pair<std::string, std::string>> names;

            for ( const std::string& full_name : reader.getTensorNames() )
                names.emplace_back( full_name, nameInTower( full_name ) );

            requireEveryTensor( names.size() );
            parts_.load( reader, names, this->getExecutionContext(),
                [&]( const std::string& name, const Serialization::ITensorBlob& blob ) { loadTensor( name, blob ); } );
        }

        Contexts childContexts( const BuildContext& context ) const
        {
            const dim_t tokens = context.inputShape()[ 1 ];
            const dim_t patches = tokens * config_.getPatchesPerToken();

            return {
                .patches = context.withShape( shape_t{ 1, patches, config_.getPatchDim() } ),
                .stream = context.withShape( shape_t{ 1, patches, config_.getEmbeddingDim() } ),
                .tokens = context.withShape( shape_t{ 1, tokens, config_.getEmbeddingDim() } ) };
        }

        /// Each square's patches in reading order, one square after another: their pixels in [-1, 1], and their places.
        void cutPatches( const PreparedImage& image, float* pixels, std::int32_t* places ) const
        {
            const dim_t side = config_.getPatchSize();
            const dim_t pool = config_.getPoolingSize();
            const dim_t square_line = 3 * squareSide();
            const std::uint8_t* square = image.pixels().data();

            for ( dim_t token = 0; token < image.tokens(); ++token, square += squareDim() )
            {
                for ( dim_t patch = 0; patch < pool * pool; ++patch )
                {
                    const dim_t across = patch % pool;
                    const dim_t down = patch / pool;
                    *places++ = static_cast<std::int32_t>( token % image.columns() * pool + across );
                    *places++ = static_cast<std::int32_t>( token / image.columns() * pool + down );

                    for ( dim_t y = 0; y < side; ++y )
                    {
                        const std::uint8_t* line = square + ( down * side + y ) * square_line + across * side * 3;

                        for ( dim_t value = 0; value < 3 * side; ++value )
                            *pixels++ = 2.0f * ( static_cast<float>( line[ value ] ) * ( 1.0f / 255.0f ) - 0.5f );
                    }
                }
            }
        }

        /// Each patch's column vector plus its row vector.
        void positionVectors( const std::int32_t* places, dim_t patches, float* vectors ) const
        {
            if ( position_table_.empty() )
                throw std::logic_error( "GemmaVisionTower::embed: load the weights before embed()." );

            const std::size_t width = static_cast<std::size_t>( config_.getEmbeddingDim() );
            const std::uint16_t* rows = position_table_.data() + static_cast<std::size_t>( config_.getPositionCount() ) * width;
            const auto value = []( std::uint16_t bits )
                {
                    return std::bit_cast<float>( static_cast<std::uint32_t>( bits ) << 16 );
                };

            for ( dim_t patch = 0; patch < patches; ++patch, vectors += width )
            {
                const std::uint16_t* column = position_table_.data() + static_cast<std::size_t>( places[ 2 * patch ] ) * width;
                const std::uint16_t* row = rows + static_cast<std::size_t>( places[ 2 * patch + 1 ] ) * width;

                for ( std::size_t i = 0; i < width; ++i )
                    vectors[ i ] = value( column[ i ] ) + value( row[ i ] );
            }
        }

        void validateImage( const PreparedImage& image ) const
        {
            const dim_t positions = config_.getPositionCount() / config_.getPoolingSize();

            if ( image.patchSize() != squareDim() || image.columns() > positions || image.rows() > positions )
            {
                throw std::invalid_argument( std::format(
                    "GemmaVisionTower: an image of {} x {} squares of {} values is not at most {} a side of {}",
                    image.columns(), image.rows(), image.patchSize(), positions, squareDim() ) );
            }

            const dim_t built = positions_->shape()[ 0 ] / config_.getPatchesPerToken();

            if ( image.tokens() > built )
            {
                throw std::invalid_argument( std::format(
                    "GemmaVisionTower: {} tokens exceed the {} it was built for", image.tokens(), built ) );
            }
        }

        void validateBuildContext( const BuildContext& context ) const
        {
            const auto& s = context.inputShape();

            if ( s.size() != 3 || s[ 0 ] != 1 || s.back() != squareDim() )
            {
                throw std::invalid_argument( std::format(
                    "GemmaVisionTower: build shape must be [1, n, {}]; it reads one image at a time", squareDim() ) );
            }
        }
    };
}
