/**
 * @file Gemma.ImageEmbedder.ixx
 * @brief Gemma 4 12B's image input: pixel patches projected straight into the decoder's width, with no vision tower.
 */

export module Dnn.Components.GemmaImageEmbedder;

import std;
export import Dnn.Components.GemmaImageEmbedderConfig;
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
import Dnn.Components.LayerNorm;
import Dnn.Components.Linear;
import Dnn.Components.TokenEmbedding;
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
     * @brief Turns one image's patches into soft tokens for the decoder (Gemma4Modality.md 2.2).
     *
     *   x = patch_proj_norm( patch_proj( patch_norm( patches ) ) )
     *   x = position_norm( x + column_vector + row_vector )
     *   soft tokens = multimodal( x )
     *
     * A soft token replaces the token embedding at its place in the prompt after that embedding is scaled, and is not
     * scaled itself. The patches are the image's in reading order, left to right and then down, so the grid's width is
     * all their positions take. It runs during a prefill only, and its weights are a file of their own.
     */
    export template<DeviceType TDeviceType, TensorDataType TPrecision>
        requires PrecisionSupportedOnDevice<TPrecision, TDeviceType>
    class GemmaImageEmbedder : public CompositeComponent<TDeviceType, TPrecision>
    {
    public:
        using MR = typename DeviceTypeTraits<TDeviceType>::memory_resource;
        using CompositeComponentBase = CompositeComponent<TDeviceType, TPrecision>;
        using TensorType = Tensor<TPrecision, MR>;
        using IndexType = Tensor<TensorDataType::INT32, MR>;
        using HostIndexType = Tensor<TensorDataType::INT32, CpuMemoryResource>;
        using HostPatchType = Tensor<TensorDataType::FP32, CpuMemoryResource>;
        using LayerNormType = LayerNorm<TDeviceType, TPrecision>;
        using LinearType = Linear<TDeviceType, TPrecision>;
        using PositionEmbeddingType = TokenEmbedding<TDeviceType, TensorDataType::INT32, TPrecision>;
        using MultimodalEmbedderType = GemmaMultimodalEmbedder<TDeviceType, TPrecision>;

        /**
         * @param name     The component's name, whatever the weights file names its tensors under.
         * @param config   The embedder's geometry.
         * @param context  The execution context to run on, the decoder's; null when a parent supplies it.
         */
        GemmaImageEmbedder( const std::string& name, const GemmaImageEmbedderConfig& config,
            IExecutionContext* context = nullptr )
            : CompositeComponentBase( name ), config_( config )
        {
            config_.validate();
            createGraph();

            if ( context != nullptr )
                this->setExecutionContext( context );
        }

        /**
         * @brief Embed one image from the host.
         *
         * @return Soft tokens [1, image.tokens(), model_dim], owned by this component until the next call.
         * @throws std::invalid_argument When its patches are not this embedder's, or it has more than the build holds.
         */
        TensorType& embed( const PreparedImage& image )
        {
            if ( !this->isBuilt() )
                throw std::runtime_error( "GemmaImageEmbedder::embed: must be built before embed()." );

            const shape_t shape{ 1, image.tokens(), image.patchSize() };
            validateGrid( shape, image.columns(), image.rows() );

            HostPatchType host( Device::Cpu(), shape );
            std::ranges::transform( image.pixels(), host.data(),
                []( std::uint8_t value ) { return static_cast<float>( value ) * ( 1.0f / 255.0f ); } );

            auto patches = patches_->view( shape );
            copy( host, patches, this->getExecutionContext() );

            // forward() waits for the stream before it returns, so the host tensor outlives its copy.
            return forward( patches, image.columns(), image.rows() );
        }

        /**
         * @brief Embed one image.
         *
         * @param patches [1, columns * rows, patch_dim], pixel values in [0, 1], the patches in reading order.
         * @param columns Patches across the image.
         * @param rows    Patches down it.
         * @return Soft tokens [1, columns * rows, model_dim], owned by this component until the next call.
         *
         * @throws std::invalid_argument When the grid and the patches disagree, or the image is larger than the build.
         */
        TensorType& forward( const TensorType& patches, dim_t columns, dim_t rows )
        {
            if ( !this->isBuilt() )
                throw std::runtime_error( "GemmaImageEmbedder::forward: must be built before forward()." );

            const dim_t count = validateGrid( patches.shape(), columns, rows );
            const dim_t width = config_.getEmbeddingDim();
            const shape_t embedded_shape{ 1, count, width };

            // Entry i of the first half is patch i's column vector, of the second half its row vector.
            HostIndexType host_indices( Device::Cpu(), shape_t{ 1, 2 * count } );

            for ( dim_t i = 0; i < count; ++i )
            {
                host_indices.data()[ i ] = static_cast<std::int32_t>( 2 * ( i % columns ) );
                host_indices.data()[ count + i ] = static_cast<std::int32_t>( 2 * ( i / columns ) + 1 );
            }

            auto indices = position_indices_->view( shape_t{ 1, 2 * count } );
            copy( host_indices, indices, this->getExecutionContext() );

            // The host tensor ends with this call.
            this->getExecutionContext()->synchronize();

            auto& positions = position_embedding_->forward( indices );
            auto column_vectors = positions.view( embedded_shape, 0 );
            auto row_vectors = positions.view( embedded_shape, count * width );
            auto position_sum = position_sum_->view( embedded_shape );

            // The two summed before the patch is added, the order the reference rounds in.
            add( column_vectors, row_vectors, position_sum, this->getExecutionContext() );

            auto& embedded = patch_projection_norm_->forward( patch_projection_->forward( patch_norm_->forward( patches ) ) );

            // The column vectors have been read; their rows take the sum.
            add( embedded, position_sum, column_vectors, this->getExecutionContext() );

            return multimodal_->forward( position_norm_->forward( column_vectors ) );
        }

        /// The name every tensor in an image weights file is under (Tools/Converters/Gemma/convert_image.py).
        static constexpr std::string_view kWeightsPrefix = "image_embedder.";

        /**
         * @brief Load the embedder's own weights file into this component, whatever this component is named.
         *
         * @throws std::runtime_error When a tensor is not an image embedder's, or one the embedder needs is missing.
         */
        void loadParameters( WeightsReader& reader )
        {
            const int device_index = this->getExecutionContext()->getDeviceId().index;
            std::set<std::string> loaded;

            auto consume = [&]( const std::string& full_name, const Serialization::ITensorBlob& blob )
            {
                const auto last_dot = full_name.rfind( '.' );

                if ( !full_name.starts_with( kWeightsPrefix ) || last_dot < kWeightsPrefix.size() )
                {
                    throw std::runtime_error( std::format(
                        "GemmaImageEmbedder '{}': tensor '{}' is not under '{}'; not an image embedder's weights file",
                        this->getName(), full_name, kWeightsPrefix ) );
                }

                this->findComponent( full_name.substr( kWeightsPrefix.size(), last_dot - kWeightsPrefix.size() ) )
                    ->loadParameter( full_name.substr( last_dot + 1 ), blob );
                loaded.insert( full_name.substr( kWeightsPrefix.size() ) );

                // The reader reuses its staging slot when this returns.
                this->getExecutionContext()->synchronize();
            };

            // Pinned on CUDA, the host's own memory on the CPU, shared memory on Metal.
            reader.streamTensorBlobs<typename DeviceTypeTraits<TDeviceType>::host_staging_memory_resource>(
                consume, device_index );

            this->getExecutionContext()->synchronize();
            this->getExecutionContext()->releaseLoadStaging();

            for ( const char* name : { "patch_norm.weight", "patch_norm.bias", "patch_proj.weight", "patch_proj.bias",
                "patch_proj_norm.weight", "patch_proj_norm.bias", "position_embedding.wte", "position_norm.weight",
                "position_norm.bias", "multimodal.norm.weight", "multimodal.proj.weight" } )
            {
                if ( !loaded.contains( name ) )
                {
                    throw std::runtime_error( std::format(
                        "GemmaImageEmbedder '{}': the weights file has no '{}{}'", this->getName(), kWeightsPrefix, name ) );
                }
            }
        }

        const ComponentType getType() const override
        {
            return ComponentType::ImageEmbedder;
        }

        MemoryStats getMemoryStats() const override
        {
            MemoryStats stats;

            for ( const auto& child : this->getComponents() )
                stats += child->getMemoryStats();

            if ( position_indices_ != nullptr )
                stats.device_state_bytes += occupiedTensorBytes( *position_indices_ );

            if ( position_sum_ != nullptr )
                stats.device_state_bytes += occupiedTensorBytes( *position_sum_ );

            if ( patches_ != nullptr )
                stats.device_state_bytes += occupiedTensorBytes( *patches_ );

            return stats;
        }

        /// What onBuilding() would allocate for [1, n, patch_dim], n the most patches one image is given.
        MemoryStats getRequiredMemory( const BuildContext& context ) const override
        {
            validateBuildContext( context );

            const std::string n = this->getName();
            const dim_t count = context.inputShape()[ 1 ];
            const dim_t width = config_.getEmbeddingDim();
            const BuildContext embedded = context.withShape( shape_t{ 1, count, width } );
            const std::size_t granularity = context.getAllocationGranularity();

            MemoryStats stats;
            stats += this->template getComponentAs<LayerNormType>( n + ".patch_norm" )->getRequiredMemory( context );
            stats += this->template getComponentAs<LinearType>( n + ".patch_proj" )->getRequiredMemory( context );
            stats += this->template getComponentAs<LayerNormType>( n + ".patch_proj_norm" )->getRequiredMemory( embedded );
            stats += this->template getComponentAs<PositionEmbeddingType>( n + ".position_embedding" )
                ->getRequiredMemory( context.withShape( shape_t{ 1, 2 * count } ) );
            stats += this->template getComponentAs<LayerNormType>( n + ".position_norm" )->getRequiredMemory( embedded );
            stats += this->template getComponentAs<MultimodalEmbedderType>( n + ".multimodal" )->getRequiredMemory( embedded );

            stats.device_state_bytes += occupiedDeviceBytes( storageBytes<TensorDataType::INT32>( 2 * count ), granularity );
            stats.device_state_bytes += occupiedDeviceBytes( storageBytes<TPrecision>( count * width ), granularity );
            stats.device_state_bytes += occupiedDeviceBytes( storageBytes<TPrecision>( count * config_.getPatchDim() ), granularity );

            return stats;
        }

        std::string toString() const override
        {
            return std::format( "GemmaImageEmbedder '{}': {}\n", this->getName(), config_.toString() );
        }

        const GemmaImageEmbedderConfig& getConfig() const noexcept
        {
            return config_;
        }

    protected:

        void onBuilding( const BuildContext& context ) override
        {
            validateBuildContext( context );

            const std::string n = this->getName();
            const dim_t count = context.inputShape()[ 1 ];
            const dim_t width = config_.getEmbeddingDim();
            const BuildContext embedded = context.withShape( shape_t{ 1, count, width } );

            patch_norm_ = this->template getComponentAs<LayerNormType>( n + ".patch_norm" );
            patch_norm_->build( context );

            patch_projection_ = this->template getComponentAs<LinearType>( n + ".patch_proj" );
            patch_projection_->build( context );

            patch_projection_norm_ = this->template getComponentAs<LayerNormType>( n + ".patch_proj_norm" );
            patch_projection_norm_->build( embedded );

            position_embedding_ = this->template getComponentAs<PositionEmbeddingType>( n + ".position_embedding" );
            position_embedding_->build( context.withShape( shape_t{ 1, 2 * count } ) );

            position_norm_ = this->template getComponentAs<LayerNormType>( n + ".position_norm" );
            position_norm_->build( embedded );

            multimodal_ = this->template getComponentAs<MultimodalEmbedderType>( n + ".multimodal" );
            multimodal_->build( embedded );

            const auto device = this->getExecutionContext()->getDeviceId();
            position_indices_ = std::make_unique<IndexType>( device, shape_t{ 1, 2 * count }, n + ".position_indices" );
            position_sum_ = std::make_unique<TensorType>( device, shape_t{ 1, count, width }, n + ".position_sum" );
            patches_ = std::make_unique<TensorType>( device, shape_t{ 1, count, config_.getPatchDim() }, n + ".patches" );
        }

        void onTrainingModeChanging( TrainingMode training_mode ) override
        {
            for ( const auto& child : this->getComponents() )
                child->setTrainingMode( training_mode );
        }

    private:
        GemmaImageEmbedderConfig config_;

        std::shared_ptr<LayerNormType> patch_norm_{ nullptr };
        std::shared_ptr<LinearType> patch_projection_{ nullptr };
        std::shared_ptr<LayerNormType> patch_projection_norm_{ nullptr };
        std::shared_ptr<PositionEmbeddingType> position_embedding_{ nullptr };
        std::shared_ptr<LayerNormType> position_norm_{ nullptr };
        std::shared_ptr<MultimodalEmbedderType> multimodal_{ nullptr };

        std::unique_ptr<IndexType> position_indices_{ nullptr };
        std::unique_ptr<TensorType> position_sum_{ nullptr };

        // Where embed() puts an image's patches.
        std::unique_ptr<TensorType> patches_{ nullptr };

        void createGraph()
        {
            const std::string n = this->getName();
            const dim_t patch_dim = config_.getPatchDim();
            const dim_t width = config_.getEmbeddingDim();

            this->addComponent( std::make_shared<LayerNormType>( n + ".patch_norm", LayerNormConfig( shape_t{ patch_dim } ) ) );
            this->addComponent( std::make_shared<LinearType>( n + ".patch_proj", LinearConfig( patch_dim, width ).withBias( true ) ) );
            this->addComponent( std::make_shared<LayerNormType>( n + ".patch_proj_norm", LayerNormConfig( shape_t{ width } ) ) );

            // Row 2p is column p's vector and row 2p + 1 is row p's.
            this->addComponent( std::make_shared<PositionEmbeddingType>( n + ".position_embedding",
                TokenEmbeddingConfig().withVocabSize( 2 * config_.getPositionCount() ).withEmbeddingDim( width ) ) );
            this->addComponent( std::make_shared<LayerNormType>( n + ".position_norm", LayerNormConfig( shape_t{ width } ) ) );
            this->addComponent( std::make_shared<MultimodalEmbedderType>( n + ".multimodal", width, config_.getModelDim(),
                config_.getRMSNormEpsilon() ) );
        }

        /// The patches of a columns x rows image, or a refusal that names what does not match.
        dim_t validateGrid( const shape_t& shape, dim_t columns, dim_t rows ) const
        {
            const dim_t positions = config_.getPositionCount();

            if ( columns < 1 || rows < 1 || columns > positions || rows > positions )
            {
                throw std::invalid_argument( std::format(
                    "GemmaImageEmbedder: a grid of {} x {} patches is outside 1 to {} a side", columns, rows, positions ) );
            }

            const dim_t count = columns * rows;

            if ( shape.size() != 3 || shape[ 0 ] != 1 || shape[ 1 ] != count || shape[ 2 ] != config_.getPatchDim() )
            {
                throw std::invalid_argument( std::format(
                    "GemmaImageEmbedder: {} x {} patches take a [1, {}, {}] tensor", columns, rows, count, config_.getPatchDim() ) );
            }

            if ( count > position_sum_->shape()[ 1 ] )
            {
                throw std::invalid_argument( std::format(
                    "GemmaImageEmbedder: {} patches exceed the {} it was built for", count, position_sum_->shape()[ 1 ] ) );
            }

            return count;
        }

        void validateBuildContext( const BuildContext& context ) const
        {
            const auto& s = context.inputShape();

            if ( s.size() != 3 || s[ 0 ] != 1 || s.back() != config_.getPatchDim() )
                throw std::invalid_argument( std::format(
                    "GemmaImageEmbedder: build shape must be [1, n, {}]; it embeds one image at a time", config_.getPatchDim() ) );
        }
    };
}
