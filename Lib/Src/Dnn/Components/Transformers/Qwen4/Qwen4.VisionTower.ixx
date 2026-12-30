/**
 * @file Qwen4.VisionTower.ixx
 * @brief Qwen 4 35B-A3B's image input: an encoder over an image's patches, merged and projected to the decoder's width.
 */

export module Dnn.Components.Qwen4VisionTower;

import std;
export import Dnn.Components.Qwen4VisionTowerConfig;
export import Dnn.Components.Qwen4VisionLayer;
export import Dnn.Components.Qwen4VisionMerger;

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
import Dnn.Components.Linear;
import Dnn.Components.Qwen4VisionTowerWorkspace;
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

    // What copies a tower's weights from host memory as it computes, void on a device whose memory is the host's.
    template<DeviceType TDeviceType>
    struct WeightStagingOf
    {
        using type = void;
    };

    template<DeviceType TDeviceType>
        requires requires { typename DeviceTypeTraits<TDeviceType>::weight_staging; }
    struct WeightStagingOf<TDeviceType>
    {
        using type = typename DeviceTypeTraits<TDeviceType>::weight_staging;
    };

    /**
     * @brief Turns one image into soft tokens for the decoder (Qwen4-MoE.md 2.1).
     *
     *   x = patch_proj( 2 * pixels - 1 ) + position_vector
     *   x = layer_i( x ), for each layer
     *   soft tokens = merger( x )
     *
     * The image comes cut into one square for each soft token, and the tower cuts each square into its own patches. A token's
     * patches stay together, which is the order the merger joins them in; attention takes a patch's place from its position
     * alone. The grid of learned positions stays in host memory, where it is stretched over each image's own grid.
     *
     * It computes in one block of memory, its own or one lent by a decoder that has it idle until the prompt is read
     * (installBlock). With its weights in host memory (ImageWeightsPlacement::Host) the block also has room for two layers'
     * weights. The layers take turns there, one computing while the next one's weights arrive, so only two of them are
     * built; the merger comes last and lies over both.
     */
    export template<DeviceType TDeviceType, TensorDataType TPrecision>
        requires PrecisionSupportedOnDevice<TPrecision, TDeviceType>
    class Qwen4VisionTower : public CompositeComponent<TDeviceType, TPrecision>
    {
    public:
        using MR = typename DeviceTypeTraits<TDeviceType>::memory_resource;
        using CompositeComponentBase = CompositeComponent<TDeviceType, TPrecision>;
        using TensorType = Tensor<TPrecision, MR>;
        using IndexType = Tensor<TensorDataType::INT32, MR>;
        using HostIndexType = Tensor<TensorDataType::INT32, CpuMemoryResource>;
        using HostTensorType = Tensor<TensorDataType::FP32, CpuMemoryResource>;
        using LinearType = Linear<TDeviceType, TPrecision>;
        using LayerType = Qwen4VisionLayer<TDeviceType, TPrecision>;
        using MergerType = Qwen4VisionMerger<TDeviceType, TPrecision>;
        using WorkspaceType = Qwen4VisionTowerWorkspace<TDeviceType, TPrecision>;

        /**
         * @param name     The component's name, whatever the weights file names its tensors under.
         * @param config   The tower's geometry.
         * @param context  The execution context to run on, the decoder's; null when a parent supplies it.
         * @param placement Where its weights wait between images.
         * @throws std::invalid_argument When they are to wait in host memory and the device's memory is the host's.
         */
        Qwen4VisionTower( const std::string& name, const Qwen4VisionTowerConfig& config, IExecutionContext* context = nullptr,
            ImageWeightsPlacement placement = ImageWeightsPlacement::Device )
            : CompositeComponentBase( name ), config_( config ), placement_( placement )
        {
            if ( waitsInHost() && !kStagesWeights )
            {
                throw std::invalid_argument( std::format(
                    "Qwen4VisionTower '{}': {} has no memory apart from the host's", name, deviceTypeToString( TDeviceType ) ) );
            }

            config_.validate();
            createGraph();

            // Hundreds of tensors, most of them one norm's or one bias.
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
                throw std::logic_error( "Qwen4VisionTower::installBlock: must be called before build()" );

            block_ = std::move( block );
            block_is_lent_ = true;
        }

        /// The bytes of the block a build at this context computes in.
        [[nodiscard]] std::size_t blockBytes( const BuildContext& context ) const
        {
            validateBuildContext( context );

            const Contexts contexts = childContexts( context );
            const std::size_t computing = computingBytes( contexts );

            return waitsInHost() ? computing + stagedParts( contexts ).total : computing;
        }

        /// The bytes of each allocation it pins: the two buffers its weights pass through, where they wait in host memory.
        [[nodiscard]] std::vector<std::size_t> pinnedHostBlocks( const BuildContext& context ) const
        {
            if ( !waitsInHost() )
                return {};

            return std::vector<std::size_t>( 2, stagedParts( childContexts( context ) ).layer );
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
                throw std::runtime_error( "Qwen4VisionTower::embed: must be built before embed()." );

            validateImage( image );

            const dim_t patches = image.tokens() * config_.getPatchesPerToken();

            HostTensorType pixels( Device::Cpu(), shape_t{ 1, patches, config_.getPatchDim() } );
            HostIndexType places( Device::Cpu(), shape_t{ patches, 2 } );
            HostTensorType vectors( Device::Cpu(), shape_t{ 1, patches, config_.getEmbeddingDim() } );
            cutPatches( image, pixels.data(), places.data() );
            positionVectors( image, places.data(), vectors.data() );

            // The pixels and the position vectors wait in slots the layers write over.
            auto* context = this->getExecutionContext();
            auto device_pixels = workspace_.pixels->view( pixels.shape() );
            auto device_vectors = workspace_.vectors->view( vectors.shape() );
            auto positions = positions_->view( places.shape() );
            copy( pixels, device_pixels, context );
            copy( vectors, device_vectors, context );
            copy( places, positions, context );

            // The host tensors end with this call.
            context->synchronize();

            try
            {
                if constexpr ( kStagesWeights )
                {
                    if ( staging_ )
                        staging_->begin();
                }

                auto& stream = withPart( 0, [&]() -> TensorType& { return patch_projection_->forward( device_pixels ); } );
                add( stream, device_vectors, stream, context );

                const std::size_t layers = static_cast<std::size_t>( config_.getNumLayers() );

                for ( std::size_t i = 0; i < layers; ++i )
                    withPart( 1 + i, [&] { layers_[ i % layers_.size() ]->forward( stream, positions ); } );

                return withPart( 1 + layers, [&]() -> TensorType& { return merger_->forward( stream ); } );
            }
            catch ( ... )
            {
                // A copy still on its way would land in what the block is used for next.
                if constexpr ( kStagesWeights )
                {
                    if ( staging_ )
                        staging_->drain();
                }

                throw;
            }
        }

        /// The name every tensor in a tower's weights file is under (Tools/Converters/Qwen4/convert_image.py).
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

        /// The tower's one weight of its own, the grid of positions; the rest are its children's.
        void loadParameter( const std::string& name, const ITensorBlob& blob ) override
        {
            const shape_t shape{ config_.getPositionSide() * config_.getPositionSide(), config_.getEmbeddingDim() };

            if ( name != "position_table" )
            {
                throw std::runtime_error( std::format(
                    "Qwen4VisionTower '{}': has no parameter '{}'", this->getName(), name ) );
            }

            if ( blob.getMetadata().dtype != TensorDataType::BF16 || blob.getMetadata().shape != shape )
            {
                throw std::invalid_argument( std::format(
                    "Qwen4VisionTower '{}': position_table is {} {}, not BF16 {}", this->getName(),
                    tensorDataTypeToString( blob.getMetadata().dtype ), shapeToString( blob.getMetadata().shape ), shapeToString( shape ) ) );
            }

            std::vector<std::uint16_t> stored( static_cast<std::size_t>( elementCount( shape ) ) );
            std::memcpy( stored.data(), blob.data(), stored.size() * sizeof( std::uint16_t ) );

            position_table_.resize( stored.size() );
            std::ranges::transform( stored, position_table_.begin(), []( std::uint16_t bits )
                {
                    return std::bit_cast<float>( static_cast<std::uint32_t>( bits ) << 16 );
                } );
        }

        const ComponentType getType() const override
        {
            return ComponentType::VisionTower;
        }

        /// The grid of positions, and weights that wait in host memory, are in the host's ordinary memory, which these figures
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
                stats.host_state_bytes += pinned_bytes_;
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

            stats += merger()->getRequiredMemory( contexts.stream );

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
            return std::format( "Qwen4VisionTower '{}': {}\n", this->getName(), config_.toString() );
        }

        const Qwen4VisionTowerConfig& getConfig() const noexcept
        {
            return config_;
        }

        /// The side in pixels of the square an image gives for each soft token.
        [[nodiscard]] dim_t squareSide() const noexcept
        {
            return config_.getPatchSize() * config_.getMergeSize();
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
                throw std::logic_error( std::format( "Qwen4VisionTower '{}': it computes in {} bytes, and the block lent to it has {}",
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
            merger_ = merger();
            merger_->installWorkspace( workspace_ );

            for ( dim_t i = 0; i < builtLayers(); ++i )
            {
                layers_.push_back( layer( i ) );
                layers_.back()->installWorkspace( workspace_ );
            }

            if ( waitsInHost() )
            {
                buildStagedParts( contexts );

                return;
            }

            patch_projection_->build( contexts.patches );

            for ( const auto& built : layers_ )
                built->build( contexts.stream );

            merger_->build( contexts.stream );
        }

        void onTrainingModeChanging( TrainingMode training_mode ) override
        {
            for ( const auto& child : this->getComponents() )
                child->setTrainingMode( training_mode );
        }

    private:
        using StagingOrVoid = typename WeightStagingOf<TDeviceType>::type;
        using StagingType = std::conditional_t<std::is_void_v<StagingOrVoid>, int, StagingOrVoid>;

        static constexpr bool kStagesWeights = !std::is_void_v<StagingOrVoid>;

        struct Contexts
        {
            BuildContext patches;
            BuildContext stream;
        };

        /// The bytes of the parts that pass through the block's end, from host memory.
        struct StagedParts
        {
            std::size_t patches;
            std::size_t layer;
            std::size_t merger;
            std::size_t total;  // what they take turns in
        };

        /// Where one row or column of an image falls on the grid of positions: between two of its lines.
        struct GridPoint
        {
            std::size_t low;
            std::size_t high;
            float weight;   // of the high line
        };

        Qwen4VisionTowerConfig config_;
        ImageWeightsPlacement placement_{ ImageWeightsPlacement::Device };

        // Every layer, or the two that the layers' weights take turns in.
        std::vector<std::shared_ptr<LayerType>> layers_;
        std::shared_ptr<MergerType> merger_{ nullptr };

        // position_side rows of position_side vectors.
        std::vector<float> position_table_;

        std::shared_ptr<LinearType> patch_projection_{ nullptr };

        // What the tower computes in at its front, and its slots there. The weights from host memory have their places after them.
        std::shared_ptr<DeviceArena> block_{ nullptr };
        bool block_is_lent_{ false };
        std::unique_ptr<TensorType> computing_{ nullptr };
        WorkspaceType workspace_;

        // The weights that wait in host memory, in parts: the patch projection, each layer, the merger. Null where they do not.
        std::unique_ptr<StagingType> staging_{ nullptr };
        std::size_t pinned_bytes_{ 0 };

        // Each patch's row and column, the order Qwen's rotary embedding takes them in.
        std::unique_ptr<IndexType> positions_{ nullptr };

        std::shared_ptr<LinearType> patchProjection() const
        {
            return this->template getComponentAs<LinearType>( this->getName() + ".patch_proj" );
        }

        std::shared_ptr<LayerType> layer( dim_t index ) const
        {
            return this->template getComponentAs<LayerType>( std::format( "{}.layer_{}", this->getName(), index ) );
        }

        std::shared_ptr<MergerType> merger() const
        {
            return this->template getComponentAs<MergerType>( this->getName() + ".merger" );
        }

        void createGraph()
        {
            const std::string n = this->getName();

            this->addComponent( std::make_shared<LinearType>( n + ".patch_proj",
                LinearConfig( config_.getPatchDim(), config_.getEmbeddingDim() ).withBias( true ) ) );

            for ( dim_t i = 0; i < builtLayers(); ++i )
                this->addComponent( std::make_shared<LayerType>( std::format( "{}.layer_{}", n, i ), config_ ) );

            this->addComponent( std::make_shared<MergerType>( n + ".merger", config_ ) );
        }

        [[nodiscard]] bool waitsInHost() const noexcept
        {
            return placement_ == ImageWeightsPlacement::Host;
        }

        [[nodiscard]] dim_t builtLayers() const noexcept
        {
            return waitsInHost() ? std::min<dim_t>( 2, config_.getNumLayers() ) : config_.getNumLayers();
        }

        std::size_t computingBytes( const Contexts& contexts ) const
        {
            return arenaPlacedBytes( storageBytes<TPrecision>( WorkspaceType::elements( config_, contexts.stream.inputShape()[ 1 ] ) ) );
        }

        StagedParts stagedParts( const Contexts& contexts ) const
        {
            // Granularity zero: only the placed bytes are read, and they are not rounded.
            const auto placed = []( const auto& component, const BuildContext& context )
                {
                    return component->getRequiredMemory( context.withAllocationGranularity( 0 ).withParametersInArena()
                        .withInstalledOutput( true ) ).device_parameter_bytes;
                };

            StagedParts parts{ placed( patchProjection(), contexts.patches ), placed( layer( 0 ), contexts.stream ),
                placed( merger(), contexts.stream ), 0 };
            parts.total = std::max( parts.layer + std::max( parts.layer, parts.patches ), parts.merger );

            return parts;
        }

        /// Build each part in its place at the block's end: the patch projection where the second layer comes after it, the
        /// even and the odd layers in turn, the merger over both.
        void buildStagedParts( const Contexts& contexts )
        {
            if constexpr ( kStagesWeights )
            {
                const StagedParts parts = stagedParts( contexts );
                const std::size_t first_place = computingBytes( contexts );

                staging_ = std::make_unique<StagingType>( this->getExecutionContext(), parts.layer );
                pinned_bytes_ = StagingType::pinnedBytes( parts.layer );

                const auto addPart = [&]( std::size_t place, std::size_t bytes )
                    {
                        block_->restart( place );
                        staging_->addPart( block_->place( bytes, "a part of the tower's weights" ), bytes );
                    };

                const auto buildAt = [&]( auto& component, std::size_t place, std::size_t bytes, const BuildContext& context )
                    {
                        block_->restart( place );
                        component->build( context );

                        if ( block_->usedBytes() != place + bytes )
                        {
                            throw std::logic_error( std::format( "Qwen4VisionTower: '{}' priced {} bytes of weights and placed {}",
                                component->getName(), bytes, block_->usedBytes() - place ) );
                        }
                    };

                buildAt( patch_projection_, first_place + parts.layer, parts.patches, contexts.patches );
                addPart( first_place + parts.layer, parts.patches );

                for ( std::size_t i = 0; i < layers_.size(); ++i )
                    buildAt( layers_[ i ], first_place + i * parts.layer, parts.layer, contexts.stream );

                for ( std::size_t i = 0; i < static_cast<std::size_t>( config_.getNumLayers() ); ++i )
                    addPart( first_place + i % layers_.size() * parts.layer, parts.layer );

                buildAt( merger_, first_place, parts.merger, contexts.stream );
                addPart( first_place, parts.merger );
            }
        }

        /// Compute with a part's weights, once they are in their place.
        template<typename TCompute>
        decltype( auto ) withPart( [[maybe_unused]] std::size_t part, TCompute&& compute )
        {
            if constexpr ( kStagesWeights )
            {
                if ( staging_ )
                {
                    staging_->acquire( part );

                    if constexpr ( std::is_void_v<std::invoke_result_t<TCompute>> )
                    {
                        compute();
                        staging_->release( part );

                        return;
                    }
                    else
                    {
                        auto& result = compute();
                        staging_->release( part );

                        return static_cast<std::invoke_result_t<TCompute>>( result );
                    }
                }
            }

            return compute();
        }

        /// A tensor's name under this component, from its name in the weights file.
        std::string nameInTower( const std::string& full_name ) const
        {
            if ( !full_name.starts_with( kWeightsPrefix ) )
            {
                throw std::runtime_error( std::format(
                    "Qwen4VisionTower '{}': tensor '{}' is not under '{}'; not a vision tower's weights file",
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

        /// Each name was found in the tower, so the count says whether every one of its weights came: the position grid, the
        /// patch projection's two, the merger's and the layers'.
        void requireEveryTensor( std::size_t loaded ) const
        {
            const std::size_t expected =
                static_cast<std::size_t>( 3 + MergerType::kTensors + config_.getNumLayers() * LayerType::kTensors );

            if ( loaded != expected )
            {
                throw std::runtime_error( std::format(
                    "Qwen4VisionTower '{}': the weights file has {} of the tower's {} tensors", this->getName(), loaded, expected ) );
            }
        }

        /// Load each part into its place on the device, as the components do themselves, and keep what is there in host memory.
        void loadIntoHost( WeightsReader& reader )
        {
            if constexpr ( kStagesWeights )
            {
                constexpr std::string_view kLayer = "layer_";
                const std::size_t layers = static_cast<std::size_t>( config_.getNumLayers() );

                // The names of each part's tensors in the file, and here.
                std::vector<std::vector<std::pair<std::string, std::string>>> parts( layers + 2 );
                std::size_t loaded = 0;

                for ( const std::string& full_name : reader.getTensorNames() )
                {
                    const std::string name = nameInTower( full_name );
                    ++loaded;

                    if ( name.find( '.' ) == std::string::npos )
                    {
                        loadParameter( name, reader.readTensorBlob<CpuMemoryResource>( full_name ) );
                        continue;
                    }

                    if ( !name.starts_with( kLayer ) )
                    {
                        parts[ name.starts_with( "merger." ) ? layers + 1 : 0 ].emplace_back( full_name, name );
                        continue;
                    }

                    std::size_t index = layers;
                    const char* digits = name.data() + kLayer.size();
                    const auto parsed = std::from_chars( digits, name.data() + name.size(), index );

                    if ( parsed.ec != std::errc{} || index >= layers )
                    {
                        throw std::runtime_error( std::format( "Qwen4VisionTower '{}': '{}' is none of its {} layers'",
                            this->getName(), full_name, layers ) );
                    }

                    parts[ 1 + index ].emplace_back( full_name,
                        std::format( "{}{}{}", kLayer, index % layers_.size(), std::string_view( parsed.ptr, name.data() + name.size() ) ) );
                }

                requireEveryTensor( loaded );

                for ( std::size_t part = 0; part < parts.size(); ++part )
                {
                    for ( const auto& [full_name, name] : parts[ part ] )
                    {
                        const auto blob = reader.readTensorBlob<CpuMemoryResource>( full_name );
                        loadTensor( name, blob );

                        // The blob ends with this pass.
                        this->getExecutionContext()->synchronize();
                    }

                    staging_->keep( part );
                }

                this->getExecutionContext()->releaseLoadStaging();
            }
        }

        Contexts childContexts( const BuildContext& context ) const
        {
            const dim_t patches = context.inputShape()[ 1 ] * config_.getPatchesPerToken();

            return {
                .patches = context.withShape( shape_t{ 1, patches, config_.getPatchDim() } ),
                .stream = context.withShape( shape_t{ 1, patches, config_.getEmbeddingDim() } ) };
        }

        /// Each square's patches in reading order, one square after another: their pixels in [-1, 1], once for each frame, and
        /// their places.
        void cutPatches( const PreparedImage& image, float* pixels, std::int32_t* places ) const
        {
            const dim_t side = config_.getPatchSize();
            const dim_t merge = config_.getMergeSize();
            const dim_t line_values = 3 * side;
            const dim_t square_line = 3 * squareSide();
            const dim_t frame_values = side * line_values;
            const std::uint8_t* square = image.pixels().data();

            for ( dim_t token = 0; token < image.tokens(); ++token, square += squareDim() )
            {
                for ( dim_t patch = 0; patch < merge * merge; ++patch )
                {
                    const dim_t across = patch % merge;
                    const dim_t down = patch / merge;
                    *places++ = static_cast<std::int32_t>( token / image.columns() * merge + down );
                    *places++ = static_cast<std::int32_t>( token % image.columns() * merge + across );

                    float* frame = pixels;

                    for ( dim_t y = 0; y < side; ++y )
                    {
                        const std::uint8_t* line = square + ( down * side + y ) * square_line + across * line_values;

                        for ( dim_t value = 0; value < line_values; ++value )
                            *pixels++ = 2.0f * ( static_cast<float>( line[ value ] ) * ( 1.0f / 255.0f ) - 0.5f );
                    }

                    for ( dim_t repeat = 1; repeat < config_.getFrames(); ++repeat )
                        pixels = std::copy_n( frame, frame_values, pixels );
                }
            }
        }

        /// The grid of positions stretched so that its outer lines lie on the image's own outer rows and columns.
        void positionVectors( const PreparedImage& image, const std::int32_t* places, float* vectors ) const
        {
            if ( position_table_.empty() )
                throw std::logic_error( "Qwen4VisionTower::embed: load the weights before embed()." );

            const std::size_t width = static_cast<std::size_t>( config_.getEmbeddingDim() );
            const std::size_t side = static_cast<std::size_t>( config_.getPositionSide() );
            const std::vector<GridPoint> rows = gridPoints( image.rows() * config_.getMergeSize() );
            const std::vector<GridPoint> columns = gridPoints( image.columns() * config_.getMergeSize() );
            const dim_t patches = image.tokens() * config_.getPatchesPerToken();

            for ( dim_t patch = 0; patch < patches; ++patch, vectors += width )
            {
                const GridPoint& row = rows[ static_cast<std::size_t>( places[ 2 * patch ] ) ];
                const GridPoint& column = columns[ static_cast<std::size_t>( places[ 2 * patch + 1 ] ) ];
                const float* low_low = position_table_.data() + ( row.low * side + column.low ) * width;
                const float* low_high = position_table_.data() + ( row.low * side + column.high ) * width;
                const float* high_low = position_table_.data() + ( row.high * side + column.low ) * width;
                const float* high_high = position_table_.data() + ( row.high * side + column.high ) * width;
                const float w_low_low = ( 1.0f - row.weight ) * ( 1.0f - column.weight );
                const float w_low_high = ( 1.0f - row.weight ) * column.weight;
                const float w_high_low = row.weight * ( 1.0f - column.weight );
                const float w_high_high = row.weight * column.weight;

                for ( std::size_t i = 0; i < width; ++i )
                {
                    vectors[ i ] = w_low_low * low_low[ i ] + w_low_high * low_high[ i ]
                        + w_high_low * high_low[ i ] + w_high_high * high_high[ i ];
                }
            }
        }

        /// Each of an axis's patches on the grid of positions, the first on its first line and the last on its last.
        std::vector<GridPoint> gridPoints( dim_t count ) const
        {
            const std::size_t last = static_cast<std::size_t>( config_.getPositionSide() - 1 );
            std::vector<GridPoint> points;
            points.reserve( static_cast<std::size_t>( count ) );

            for ( dim_t i = 0; i < count; ++i )
            {
                const float at = static_cast<float>( i ) * static_cast<float>( last ) / static_cast<float>( std::max<dim_t>( count - 1, 1 ) );
                const std::size_t low = static_cast<std::size_t>( at );
                points.push_back( { std::min( low, last ), std::min( low + 1, last ), at - static_cast<float>( low ) } );
            }

            return points;
        }

        void validateImage( const PreparedImage& image ) const
        {
            if ( image.patchSize() != squareDim() )
            {
                throw std::invalid_argument( std::format(
                    "Qwen4VisionTower: an image's squares have {} values, and the tower reads squares of {}",
                    image.patchSize(), squareDim() ) );
            }

            const dim_t built = positions_->shape()[ 0 ] / config_.getPatchesPerToken();

            if ( image.tokens() > built )
            {
                throw std::invalid_argument( std::format(
                    "Qwen4VisionTower: {} tokens exceed the {} it was built for", image.tokens(), built ) );
            }
        }

        void validateBuildContext( const BuildContext& context ) const
        {
            const auto& s = context.inputShape();

            if ( s.size() != 3 || s[ 0 ] != 1 || s.back() != squareDim() )
            {
                throw std::invalid_argument( std::format(
                    "Qwen4VisionTower: build shape must be [1, n, {}]; it reads one image at a time", squareDim() ) );
            }
        }
    };
}
