/**
 * @file VisionTowerParts.ixx
 * @brief The weights of a vision tower that wait in host memory, and the places on the device they take turns in.
 */

export module Dnn.Components.VisionTowerParts;

import std;
import Dnn.Component;
import Dnn.TensorTypes;
import Compute.CpuMemoryResource;
import Compute.DeviceArena;
import Compute.DeviceType;
import Compute.DeviceTypeTraits;
import Compute.IExecutionContext;
import Serialization.WeightsReader;

namespace Mila::Dnn
{
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Dnn::Serialization;

    // What copies weights from host memory as they are computed with, void on a device whose memory is the host's.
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
     * @brief A vision tower's weights in the order an image needs them: its front, its layers, its end
     *        (Specifications/Deployment/Deployment.md 2.2).
     *
     * They wait in ordinary host memory and pass through two slots on the device, each as large as a layer. The layers take
     * turns there, one computing while the next one arrives, so a tower builds two of them. The front goes to the second
     * slot, before the layer that follows the first. The end goes to the slot the last layer leaves free, or over both when
     * it is larger than that.
     *
     * An empty one is a tower whose weights stay on the device: it holds nothing, and readImage() and the with functions
     * only compute.
     *
     * A tower names its front `patch_proj` and its layers `layer_0` onward, and everything else it has is its end.
     */
    export template<DeviceType TDeviceType>
    class VisionTowerParts
    {
        using StagingOrVoid = typename WeightStagingOf<TDeviceType>::type;
        using StagingType = std::conditional_t<std::is_void_v<StagingOrVoid>, int, StagingOrVoid>;

    public:
        /// Whether weights can wait in host memory for this device: where its memory is apart from the host's.
        static constexpr bool kCanWaitInHost = !std::is_void_v<StagingOrVoid>;

        VisionTowerParts() = default;

        /**
         * @param front  The front's bytes, as placedBytes() has them.
         * @param layer  Each layer's.
         * @param end    The end's.
         * @param layers How many layers the tower has.
         */
        VisionTowerParts( std::size_t front, std::size_t layer, std::size_t end, dim_t layers )
            : front_( front ), layer_( layer ), end_( end ), layers_( static_cast<std::size_t>( layers ) )
        {
        }

        /// The bytes a component's weights take when they are placed one after another.
        template<typename TComponent>
        static std::size_t placedBytes( const TComponent& component, const BuildContext& context )
        {
            // Granularity zero: only the placed bytes are read, and they are not rounded.
            return component.getRequiredMemory( context.withAllocationGranularity( 0 ).withParametersInArena()
                .withInstalledOutput( true ) ).device_parameter_bytes;
        }

        /// How many layers a tower of this many builds: the two whose places the others' weights come to.
        static constexpr dim_t builtLayers( dim_t layers ) noexcept
        {
            return std::min<dim_t>( kSlots, layers );
        }

        /// The device memory the parts take turns in.
        [[nodiscard]] std::size_t deviceBytes() const noexcept
        {
            return std::max( layer_ + secondSlotBytes(), end_ );
        }

        /// The bytes of each allocation this pins: the two buffers the weights pass through.
        [[nodiscard]] std::vector<std::size_t> pinnedHostBlocks() const
        {
            return layer_ == 0 ? std::vector<std::size_t>{} : std::vector<std::size_t>( kSlots, layer_ );
        }

        /**
         * @brief Build each part in its place, and make the buffers its weights pass through.
         *
         * @param context     The context the tower computes with.
         * @param block       The memory the places are in.
         * @param first_place Where they start in it; deviceBytes() from there are theirs.
         * @param buildFront  Builds the front, its parameters in @p block.
         * @param buildLayer  Builds the layer of this index, the same way.
         * @param buildEnd    Builds what follows the layers, the same way.
         * @throws std::logic_error When a part's weights are not the bytes it was priced at.
         */
        template<typename TBuildFront, typename TBuildLayer, typename TBuildEnd>
        void build( IExecutionContext* context, DeviceArena& block, std::size_t first_place, const TBuildFront& buildFront,
            const TBuildLayer& buildLayer, const TBuildEnd& buildEnd )
        {
            if constexpr ( kCanWaitInHost )
            {
                staging_ = std::make_unique<StagingType>( context, layer_ );

                const auto slot = [&]( std::size_t index ) { return first_place + index % kSlots * layer_; };

                const auto addPart = [&]( std::size_t place, std::size_t bytes )
                    {
                        block.restart( place );
                        staging_->addPart( block.place( bytes, "a part of a vision tower's weights" ), bytes );
                    };

                const auto buildAt = [&]( std::size_t place, std::size_t bytes, const auto& buildPart )
                    {
                        block.restart( place );
                        buildPart();

                        if ( block.usedBytes() != place + bytes )
                        {
                            throw std::logic_error( std::format( "VisionTowerParts: a part of '{}' was priced at {} bytes of weights and "
                                "placed {}", block.owner(), bytes, block.usedBytes() - place ) );
                        }
                    };

                buildAt( slot( 1 ), front_, buildFront );
                addPart( slot( 1 ), front_ );

                for ( dim_t i = 0; i < builtLayers( static_cast<dim_t>( layers_ ) ); ++i )
                    buildAt( slot( static_cast<std::size_t>( i ) ), layer_, [&] { buildLayer( i ); } );

                for ( std::size_t i = 0; i < layers_; ++i )
                    addPart( slot( i ), layer_ );

                const bool fits_the_free_slot = end_ <= ( layers_ % kSlots == 0 ? layer_ : secondSlotBytes() );
                const std::size_t end_place = fits_the_free_slot ? slot( layers_ ) : first_place;
                buildAt( end_place, end_, buildEnd );
                addPart( end_place, end_ );
            }
            else
            {
                throw std::logic_error( "VisionTowerParts::build: this device has no memory apart from the host's" );
            }
        }

        /**
         * @brief Load each part into its place as the components load themselves, and keep what is there in host memory.
         *
         * @param reader     The tower's weights file.
         * @param names      Each tensor's name in the file, and in the tower. One with no dot is the tower's own.
         * @param context    The context the tower computes with.
         * @param loadTensor Loads a tensor, by its name in the tower as built, from its blob.
         * @throws std::runtime_error When a layer is named that the tower does not have.
         */
        template<typename TLoadTensor>
        void load( WeightsReader& reader, const std::vector<std::pair<std::string, std::string>>& names, IExecutionContext* context,
            const TLoadTensor& loadTensor )
        {
            if constexpr ( kCanWaitInHost )
            {
                constexpr std::string_view kFront = "patch_proj.";
                constexpr std::string_view kLayer = "layer_";

                std::vector<std::vector<std::pair<std::string, std::string>>> parts( layers_ + 2 );

                for ( const auto& [full_name, name] : names )
                {
                    if ( name.find( '.' ) == std::string::npos )
                    {
                        loadTensor( name, reader.readTensorBlob<CpuMemoryResource>( full_name ) );
                        continue;
                    }

                    if ( !name.starts_with( kLayer ) )
                    {
                        parts[ name.starts_with( kFront ) ? 0 : layers_ + 1 ].emplace_back( full_name, name );
                        continue;
                    }

                    std::size_t index = layers_;
                    const char* digits = name.data() + kLayer.size();
                    const auto parsed = std::from_chars( digits, name.data() + name.size(), index );

                    if ( parsed.ec != std::errc{} || index >= layers_ )
                    {
                        throw std::runtime_error( std::format(
                            "VisionTowerParts: '{}' is none of the tower's {} layers'", full_name, layers_ ) );
                    }

                    parts[ 1 + index ].emplace_back( full_name,
                        std::format( "{}{}{}", kLayer, index % kSlots, std::string_view( parsed.ptr, name.data() + name.size() ) ) );
                }

                for ( std::size_t part = 0; part < parts.size(); ++part )
                {
                    for ( const auto& [full_name, name] : parts[ part ] )
                    {
                        const auto blob = reader.readTensorBlob<CpuMemoryResource>( full_name );
                        loadTensor( name, blob );

                        // The blob ends with this pass.
                        context->synchronize();
                    }

                    staging_->keep( part );
                }

                context->releaseLoadStaging();
            }
        }

        /**
         * @brief Read one image: @p compute uses each part once, in order, through withFront(), withLayer() and withEnd().
         *
         * The places may hold anything else before and after.
         */
        template<typename TCompute>
        decltype( auto ) readImage( const TCompute& compute )
        {
            if constexpr ( kCanWaitInHost )
            {
                if ( staging_ )
                {
                    try
                    {
                        staging_->begin();

                        return compute();
                    }
                    catch ( ... )
                    {
                        // A copy still on its way would land in what the places are used for next.
                        staging_->drain();

                        throw;
                    }
                }
            }

            return compute();
        }

        /// Compute with the front's weights, once they are in their place.
        template<typename TCompute>
        decltype( auto ) withFront( const TCompute& compute )
        {
            return withPart( 0, compute );
        }

        /// Compute with a layer's: the built one at @p index % builtLayers().
        template<typename TCompute>
        decltype( auto ) withLayer( std::size_t index, const TCompute& compute )
        {
            return withPart( 1 + index, compute );
        }

        /// Compute with the end's.
        template<typename TCompute>
        decltype( auto ) withEnd( const TCompute& compute )
        {
            return withPart( 1 + layers_, compute );
        }

    private:
        static constexpr std::size_t kSlots = 2;

        std::size_t front_{ 0 };
        std::size_t layer_{ 0 };
        std::size_t end_{ 0 };
        std::size_t layers_{ 0 };

        // From build(): the parts are the front, each layer, the end.
        std::unique_ptr<StagingType> staging_{ nullptr };

        [[nodiscard]] std::size_t secondSlotBytes() const noexcept
        {
            return std::max( layer_, front_ );
        }

        template<typename TCompute>
        decltype( auto ) withPart( [[maybe_unused]] std::size_t part, const TCompute& compute )
        {
            if constexpr ( kCanWaitInHost )
            {
                if ( staging_ )
                {
                    staging_->acquire( part );

                    if constexpr ( std::is_void_v<std::invoke_result_t<const TCompute&>> )
                    {
                        compute();
                        staging_->release( part );

                        return;
                    }
                    else
                    {
                        auto& result = compute();
                        staging_->release( part );

                        return static_cast<std::invoke_result_t<const TCompute&>>( result );
                    }
                }
            }

            return compute();
        }
    };
}
