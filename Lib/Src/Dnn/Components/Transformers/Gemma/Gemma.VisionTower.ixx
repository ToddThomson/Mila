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
import Dnn.Components.Linear;
import Compute.Device;
import Compute.DeviceAllocation;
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

        /**
         * @param name     The component's name, whatever the weights file names its tensors under.
         * @param config   The tower's geometry.
         * @param context  The execution context to run on, the decoder's; null when a parent supplies it.
         */
        GemmaVisionTower( const std::string& name, const GemmaVisionTowerConfig& config, IExecutionContext* context = nullptr )
            : CompositeComponentBase( name ), config_( config )
        {
            config_.validate();
            createGraph();

            // Hundreds of tensors, most of them one norm's.
            this->placeParametersInOneAllocation();

            if ( context != nullptr )
                this->setExecutionContext( context );
        }

        /**
         * @brief Read one image from the host.
         *
         * @return Soft tokens [1, image.tokens(), model_dim], owned by this component until the next call.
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

            auto& stream = patch_projection_->forward( device_pixels );
            add( stream, device_vectors, stream, context );

            for ( const auto& layer : layers_ )
                layer->forward( stream, positions );

            return multimodal_->forward( pooler_->forward( stream ) );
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
            std::set<std::string> loaded;

            auto consume = [&]( const std::string& full_name, const Serialization::ITensorBlob& blob )
            {
                if ( !full_name.starts_with( kWeightsPrefix ) )
                {
                    throw std::runtime_error( std::format(
                        "GemmaVisionTower '{}': tensor '{}' is not under '{}'; not a vision tower's weights file",
                        this->getName(), full_name, kWeightsPrefix ) );
                }

                const std::string name = full_name.substr( kWeightsPrefix.size() );
                const auto last_dot = name.rfind( '.' );

                if ( last_dot == std::string::npos )
                    loadParameter( name, blob );
                else
                    this->findComponent( name.substr( 0, last_dot ) )->loadParameter( name.substr( last_dot + 1 ), blob );

                loaded.insert( name );

                // The reader reuses its staging slot when this returns.
                this->getExecutionContext()->synchronize();
            };

            // Pinned on CUDA, the host's own memory on the CPU, shared memory on Metal.
            reader.streamTensorBlobs<typename DeviceTypeTraits<TDeviceType>::host_staging_memory_resource>(
                consume, this->getExecutionContext()->getDeviceId().index );

            this->getExecutionContext()->synchronize();
            this->getExecutionContext()->releaseLoadStaging();

            // Each name was found in the tower, so the count says whether every one of its weights came: the patch projection,
            // the position table, the pooler's two, the last norm and projection, and the layers'.
            const std::size_t expected = static_cast<std::size_t>( 6 + config_.getNumLayers() * LayerType::kTensors );

            if ( loaded.size() != expected )
            {
                throw std::runtime_error( std::format(
                    "GemmaVisionTower '{}': the weights file has {} of the tower's {} tensors", this->getName(), loaded.size(), expected ) );
            }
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

        /// The table of positions is in the host's ordinary memory, which these figures do not count: its host bytes are pinned ones.
        MemoryStats getMemoryStats() const override
        {
            MemoryStats stats;

            for ( const auto& child : this->getComponents() )
                stats += child->getMemoryStats();

            if ( block_ != nullptr )
                stats.device_state_bytes += occupiedTensorBytes( *block_ );

            if ( positions_ != nullptr )
                stats.device_state_bytes += occupiedTensorBytes( *positions_ );

            return this->foldBuiltParameterArena( stats );
        }

        /// What onBuilding() would allocate for [1, n, square_dim], n the most soft tokens one image is given.
        MemoryStats getRequiredMemory( const BuildContext& context ) const override
        {
            validateBuildContext( context );

            const Contexts contexts = childContexts( this->parameterArenaPricing( context ) );
            const std::size_t granularity = context.getAllocationGranularity();

            MemoryStats stats;
            stats += patchProjection()->getRequiredMemory( contexts.patches.withInstalledOutput( true ) );

            for ( dim_t i = 0; i < config_.getNumLayers(); ++i )
                stats += layer( i )->getRequiredMemory( contexts.stream );

            stats += pooler()->getRequiredMemory( contexts.stream );
            stats += multimodal()->getRequiredMemory( contexts.tokens );

            const dim_t patches = contexts.stream.inputShape()[ 1 ];
            stats.device_state_bytes += occupiedDeviceBytes(
                storageBytes<TPrecision>( WorkspaceType::elements( config_, patches ) ), granularity );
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

            const Contexts contexts = childContexts( context );
            const auto device = this->getExecutionContext()->getDeviceId();
            const dim_t patches = contexts.stream.inputShape()[ 1 ];

            block_ = std::make_unique<TensorType>(
                device, shape_t{ WorkspaceType::elements( config_, patches ) }, this->getName() + ".workspace" );
            workspace_ = WorkspaceType::over( *block_, config_, patches );
            positions_ = std::make_unique<IndexType>( device, shape_t{ patches, 2 }, this->getName() + ".positions" );

            patch_projection_ = patchProjection();
            patch_projection_->installSharedOutput( workspace_.stream );
            patch_projection_->build( contexts.patches );

            for ( dim_t i = 0; i < config_.getNumLayers(); ++i )
            {
                layers_.push_back( layer( i ) );
                layers_.back()->installWorkspace( workspace_ );
                layers_.back()->build( contexts.stream );
            }

            pooler_ = pooler();
            pooler_->build( contexts.stream );

            multimodal_ = multimodal();
            multimodal_->build( contexts.tokens );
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

        std::shared_ptr<LinearType> patch_projection_{ nullptr };
        std::vector<std::shared_ptr<LayerType>> layers_;
        std::shared_ptr<PoolerType> pooler_{ nullptr };
        std::shared_ptr<MultimodalEmbedderType> multimodal_{ nullptr };

        // BF16 as the file has it: a vector for each column, then one for each row.
        std::vector<std::uint16_t> position_table_;

        // What the layers compute in, and its slots.
        std::unique_ptr<TensorType> block_{ nullptr };
        WorkspaceType workspace_;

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

            for ( dim_t i = 0; i < config_.getNumLayers(); ++i )
                this->addComponent( std::make_shared<LayerType>( std::format( "{}.layer_{}", n, i ), config_ ) );

            this->addComponent( std::make_shared<PoolerType>( n + ".pooler", config_ ) );
            this->addComponent( std::make_shared<MultimodalEmbedderType>( n + ".multimodal", config_.getEmbeddingDim(),
                config_.getModelDim(), config_.getRMSNormEpsilon() ) );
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
