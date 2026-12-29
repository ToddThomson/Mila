/**
 * @file ModelHandle.cpp
 * @brief The bodies of ModelHandle's members: the device type and precision chosen at the open, and each family's
 *        load reached through its architecture. The interface is ModelHandle.ixx.
 */

module Deployment.ModelHandle;

import std;
import Core.FilePath;
import Compute.Device;
import Compute.DeviceRegistry;
import Compute.DeviceType;
import Compute.DeviceTypeTraits;
import Compute.MemoryHold;
#ifdef MILA_HAS_CUDA
import Compute.DeviceTypeTraits.Cuda;
#endif
#ifdef MILA_HAS_METAL
import Compute.DeviceTypeTraits.Metal;
#endif
// Each family is instantiated here, so each backend's specializations must be visible from this file, as they are
// from a program that imports Mila: MSVC does not complete one that is only reachable (TensorOps.ixx).
import Compute.OperationTraits;
import Dnn.TensorOps;
// Qwen 4's network is constrained by this module's expertBankImplements, a variable template MSVC cannot evaluate when
// it is only reachable through the model.
import Dnn.Components.MixtureOfExperts;
import Dnn.TensorTypes;
import Dnn.TensorDataType;
import Dnn.ILanguageModel;
import Dnn.PromptPrefixReuse;
import Dnn.Models.Conversation.Protocol;
import Dnn.Models.Architectures;
import Dnn.Models.ChatProtocolForArchitecture;
import Data.BpeTokenizer;
import Deployment.AllowedDevices;
import Deployment.DeviceReading;
import Deployment.DeviceReadings;
import Deployment.Request;
import Deployment.Plan;
import Deployment.Plans;
import Deployment.Refusal;
import Deployment.RefusedError;
import Deployment.InstalledModel;
import Deployment.InstalledModelPlanner;
import Distribution.ModelCapabilities;
import Distribution.ModelStore;
import Distribution.ModelHub;
import Distribution.ModelManifest;
import Distribution.StoredModel;
import Distribution.PublishedModel;
import Dnn.WeightQuantization;
import Deployment.OpenRefusal;
import Deployment.OpenRefusedError;
import Serialization.WeightsReader;
import Serialization.PackageFiles;

namespace Mila::Deployment
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Dnn::Serialization;
    using namespace Mila::Distribution;

    namespace
    {
        /// What only the typed model can answer, read where its type is known.
        struct LoadedModel
        {
            std::unique_ptr<ILanguageModel> model;
            std::optional<Plan> plan;
            PromptPrefixReuse prefix_reuse{};
        };

        /**
         * @brief Run action at the device type given, for each device type this build carries.
         *
         * The one run-time to compile-time bridge for device types, as createExecutionContext is for contexts. The
         * result is named rather than deduced: a build with no compute backend has no branch to deduce it from.
         */
        template<typename TResult, typename TAction>
        TResult onDeviceType( DeviceType device_type, TAction&& action )
        {
            switch ( device_type )
            {
            #ifdef MILA_HAS_CUDA
                case DeviceType::Cuda:
                    return action.template operator()<DeviceType::Cuda>();
            #endif

            #ifdef MILA_HAS_METAL
                case DeviceType::Metal:
                    return action.template operator()<DeviceType::Metal>();
            #endif

                default:
                    throw std::invalid_argument( std::format(
                        "ModelHandle: this build of Mila runs no language model on {}", deviceTypeToString( device_type ) ) );
            }
        }

        /// Whether this build reads images with a model of the architecture on the device type.
        template<DeviceType TDeviceType>
        bool readsImagesOn( std::string_view architecture )
        {
            bool reads = false;

            Architectures::visit( architecture, [&]( auto named )
                {
                    using Architecture = typename decltype( named )::type;

                    if constexpr ( runsOnDevice<Architecture, TDeviceType>() )
                    {
                        using Model = typename Architecture::template Model<TDeviceType, DeviceTypeTraits<TDeviceType>::language_model_precision>;

                        if constexpr ( requires { Model::kReadsImages; } )
                            reads = Model::kReadsImages;
                    }
                } );

            return reads;
        }

        /**
         * @brief The request with the package's own image weights, so that a model that accepts images is loaded ready
         *        for them unasked (Deployment.md 2.2). Unchanged where it names some, asks for text alone, or has none.
         */
        template<DeviceType TDeviceType>
        Request withPackageImages( const InstalledModel& installed, const Request& request )
        {
            Request ready = request;

            if ( request.getImageWeights() || request.isTextAlone() || !readsImagesOn<TDeviceType>( installed.architecture() ) )
                return ready;

            const StoredModel& stored = installed.stored();

            for ( const auto& file : stored.record.files )
            {
                const auto path = stored.file_paths.find( file.path );

                if ( file.role == kImageRole && path != stored.file_paths.end() )
                    ready.withImageWeights( path->second );
            }

            return ready;
        }

        /// @tparam TDeployment Request, planned by the load, or Plan, loaded as it is.
        template<DeviceType TDeviceType, typename TDeployment>
        LoadedModel loadOn( const InstalledModel& installed, const TDeployment& deployment )
        {
            constexpr TensorDataType kPrecision = DeviceTypeTraits<TDeviceType>::language_model_precision;

            LoadedModel loaded;

            Architectures::visit( installed.architecture(), [&]( auto named )
                {
                    using Architecture = typename decltype( named )::type;

                    if constexpr ( !runsOnDevice<Architecture, TDeviceType>() )
                    {
                        throw std::invalid_argument( std::format( "ModelHandle: '{}' has architecture '{}', which this "
                            "build of Mila does not run on {}", installed.name(), installed.architecture(),
                            deviceTypeToString( TDeviceType ) ) );
                    }
                    else
                    {
                        using Model = typename Architecture::template Model<TDeviceType, kPrecision>;

                        // A model that reads files of its package besides the weights is given the store's paths to them.
                        auto typed = [&]
                        {
                            if constexpr ( requires { Model::load( installed.weightsPath(), installed.packageFiles(), deployment ); } )
                                return Model::load( installed.weightsPath(), installed.packageFiles(), deployment );
                            else
                                return Model::load( installed.weightsPath(), deployment );
                        }();

                        loaded.plan.emplace( typed->getDeploymentPlan() );
                        loaded.prefix_reuse = typed->promptPrefixReuse();
                        loaded.model = std::move( typed );
                    }
                } );

            return loaded;
        }

        /// The family's planner over weights at a path, reached through the architecture's name.
        template<DeviceType TDeviceType>
        std::expected<Plans, Refusal> planWeightsAt( std::string_view architecture,
            const std::filesystem::path& weights, const Dnn::Serialization::PackageFiles& files, const Request& request )
        {
            constexpr TensorDataType kPrecision = DeviceTypeTraits<TDeviceType>::language_model_precision;

            std::optional<std::expected<Plans, Refusal>> planned;

            Architectures::visit( architecture, [&]( auto named )
                {
                    using Architecture = typename decltype( named )::type;

                    using Model = typename Architecture::template Model<TDeviceType, kPrecision>;

                    if constexpr ( !runsOnDevice<Architecture, TDeviceType>() )
                        planned = std::unexpected( Refusal( Refusal::Reason::NoDeviceToPlanOn, {}, {} ) );
                    else if constexpr ( requires { Model::planDeployment( weights, files, request ); } )
                        planned = Model::planDeployment( weights, files, request );
                    else
                        planned = Model::planDeployment( weights, request );
                } );

            return std::move( *planned );
        }

        /// Null for a base model: it has no template to render, so it has no protocol (ModelHandle.md 3.5).
        std::unique_ptr<Conversation::Protocol> protocolOf( const InstalledModel& installed )
        {
            return installed.capabilities().instruct
                ? chatProtocolFor( installed.architecture(), installed.stored().record.architecture_version )
                : nullptr;
        }

        void addOnce( std::vector<DeviceType>& types, DeviceType type )
        {
            if ( std::ranges::find( types, type ) == types.end() )
                types.push_back( type );
        }

        std::string namesOf( const std::vector<DeviceType>& types )
        {
            std::string names;

            for ( const DeviceType type : types )
            {
                if ( !names.empty() )
                    names += ", ";

                names += deviceTypeToString( type );
            }

            return names;
        }
    }

    std::optional<OpenRefusal> ModelHandle::check(
        std::string_view name, const Request& request, const ModelStore& store )
    {
        const std::optional<InstalledModel> installed = InstalledModel::find( name, store );

        if ( !installed )
        {
            return OpenRefusal{ OpenRefusal::Reason::NotInstalled, std::string( name ),
                std::format( "no model named '{}' is installed", name ) };
        }

        return check( *installed, request );
    }

    std::optional<OpenRefusal> ModelHandle::check( const InstalledModel& installed, const Request& request )
    {
        const std::string& name = installed.name();
        const auto& record = installed.stored().record;

        if ( !installed.isComplete() )
        {
            return OpenRefusal{ OpenRefusal::Reason::FilesMissing, name,
                std::format( "'{}' is installed but its files are missing, so it cannot be loaded", name ) };
        }

        if ( !Architectures::contains( installed.architecture() ) )
        {
            return OpenRefusal{ OpenRefusal::Reason::ArchitectureNotDeployed, name,
                std::format( "'{}' has architecture '{}', which this build of Mila cannot deploy; it deploys {}",
                    name, installed.architecture(), Architectures::names() ) };
        }

        if ( installed.capabilities().instruct )
        {
            try
            {
                (void)chatProtocolFor( installed.architecture(), record.architecture_version );
            }
            catch ( const std::invalid_argument& error )
            {
                // Family-blind: an architecture with one template takes an empty version as that one, so an
                // empty version refused is one whose record does not say which of several it is.
                if ( record.architecture_version.empty() )
                {
                    return OpenRefusal{ OpenRefusal::Reason::ChatTemplateNotRecorded, name, std::format(
                        "'{}' does not record which version of '{}' it is, which decides the chat template it was "
                        "trained with: {}", name, installed.architecture(), error.what() ) };
                }

                return OpenRefusal{ OpenRefusal::Reason::NoChatTemplate, name,
                    std::format( "'{}' was trained with a chat template this build does not have: {}", name, error.what() ) };
            }
        }

        const std::optional<WeightQuantization> stored = installed.storedWeightQuantization();

        if ( !stored )
        {
            return OpenRefusal{ OpenRefusal::Reason::WeightFormatUnknown, name, std::format(
                "'{}' stores its weights as '{}', which this build of Mila does not read", name, record.weight_quantization ) };
        }

        if ( request.isWeightQuantizationNamed() && request.getWeightQuantization() != *stored )
        {
            // The load's own rule, asked here so it refuses before anything is released.
            const std::string_view scheme = record.weight_quantization == "none"
                ? std::string_view{} : std::string_view( record.weight_quantization );

            try
            {
                requireStoredQuantizationMatches(
                    "ModelHandle::check", Core::utf8FromPath( installed.weightsPath() ), scheme, request.getWeightQuantization() );
            }
            catch ( const std::runtime_error& error )
            {
                return OpenRefusal{ OpenRefusal::Reason::WeightFormatNotDerivable, name, error.what() };
            }
        }

        if ( !request.isContextLengthAutomatic() )
        {
            const dim_t maximum = trainedMaximum( installed );

            if ( maximum > 0 && request.getContextLength() > maximum )
            {
                return OpenRefusal{ OpenRefusal::Reason::ContextPastTrainedMaximum, name, std::format(
                    "'{}' was trained for a context of at most {} tokens, and {} was asked for",
                    name, maximum, request.getContextLength() ) };
            }
        }

        return std::nullopt;
    }

    std::expected<DeviceType, Refusal> ModelHandle::deviceTypeFor( const Request& request )
    {
        const std::vector<DeviceReading> present = DeviceReading::describePresent();
        const AllowedDevices& allowed = request.getAllowedDevices();

        std::vector<DeviceType> present_types;
        std::vector<DeviceType> allowed_types;

        for ( const DeviceReading& device : present )
        {
            if ( device.device.type == DeviceType::Cpu )
                continue;

            addOnce( present_types, device.device.type );

            if ( allowed.allows( device ) )
                addOnce( allowed_types, device.device.type );
        }

        // Nothing present allowed: the planner names what was asked for and is not here, against the devices that are.
        const std::vector<DeviceType>& types = allowed_types.empty() ? present_types : allowed_types;

        if ( types.empty() )
        {
            std::vector<std::string> absent = allowed.absentFrom( present );
            const Refusal::Reason reason = absent.empty()
                ? Refusal::Reason::NoDeviceToPlanOn
                : Refusal::Reason::AllowedDeviceAbsent;

            return std::unexpected( Refusal( reason, {}, {}, std::move( absent ) ) );
        }

        if ( types.size() > 1 )
        {
            throw std::invalid_argument( std::format(
                "ModelHandle: the devices allowed ({}) are of {} device types, {}; a model runs on one",
                allowed.toString(), types.size(), namesOf( types ) ) );
        }

        return types.front();
    }

    ModelHandle ModelHandle::open( std::string_view name, const Request& request, const ModelStore& store )
    {
        const InstalledModel installed = checkedNamed( name, request, store );
        std::unique_ptr<Conversation::Protocol> protocol = protocolOf( installed );
        std::shared_ptr<Data::BpeTokenizer> tokenizer = installed.loadTokenizer();

        const std::expected<DeviceType, Refusal> device_type = deviceTypeFor( request );

        if ( !device_type )
        {
            throw RefusedError( "ModelHandle::open", device_type.error() );
        }

        LoadedModel loaded = onDeviceType<LoadedModel>( *device_type, [&]<DeviceType TDeviceType>()
            {
                return loadOn<TDeviceType>( installed, withPackageImages<TDeviceType>( installed, request ) );
            } );

        return ModelHandle( installed, std::move( loaded.model ), std::move( tokenizer ), std::move( protocol ),
            std::move( *loaded.plan ), loaded.prefix_reuse );
    }

    ModelHandle ModelHandle::open( std::string_view name, const Plan& plan, const ModelStore& store )
    {
        const InstalledModel installed = checkedNamed( name, Request{}, store );
        std::unique_ptr<Conversation::Protocol> protocol = protocolOf( installed );
        std::shared_ptr<Data::BpeTokenizer> tokenizer = installed.loadTokenizer();

        LoadedModel loaded = onDeviceType<LoadedModel>( plan.device().type, [&]<DeviceType TDeviceType>()
            {
                return loadOn<TDeviceType>( installed, plan );
            } );

        return ModelHandle( installed, std::move( loaded.model ), std::move( tokenizer ), std::move( protocol ),
            std::move( *loaded.plan ), loaded.prefix_reuse );
    }

    std::expected<Plans, Refusal> ModelHandle::planFor(
        std::string_view name, const Request& request, const ModelStore& store )
    {
        DeviceReadings readings;

        return planFor( name, request, readings, store );
    }

    std::expected<Plans, Refusal> ModelHandle::planFor(
        std::string_view name, const Request& request, DeviceReadings& readings, const ModelStore& store )
    {
        const InstalledModel installed = checkedNamed( name, request, store );
        const std::expected<DeviceType, Refusal> device_type = deviceTypeFor( request );

        if ( !device_type )
        {
            return std::unexpected( device_type.error() );
        }

        return onDeviceType<std::expected<Plans, Refusal>>( *device_type, [&]<DeviceType TDeviceType>()
            {
                return planDeployment<TDeviceType, DeviceTypeTraits<TDeviceType>::language_model_precision>(
                    installed, withPackageImages<TDeviceType>( installed, request ), readings );
            } );
    }

    std::optional<OpenRefusal> ModelHandle::check( const PublishedModel& published )
    {
        const std::string& name = published.name();

        if ( !published.manifest() )
        {
            return OpenRefusal{ OpenRefusal::Reason::ManifestUnread, name,
                std::format( "'{}' is published, but its manifest could not be read", name ) };
        }

        const ModelManifest& manifest = *published.manifest();

        if ( !Architectures::contains( manifest.architecture ) )
        {
            return OpenRefusal{ OpenRefusal::Reason::ArchitectureNotDeployed, name,
                std::format( "'{}' has architecture '{}', which this build of Mila cannot deploy; it deploys {}",
                    name, manifest.architecture, Architectures::names() ) };
        }

        if ( manifest.capabilities.instruct )
        {
            try
            {
                (void)chatProtocolFor( manifest.architecture, manifest.architecture_version );
            }
            catch ( const std::invalid_argument& error )
            {
                const OpenRefusal::Reason reason = manifest.architecture_version.empty()
                    ? OpenRefusal::Reason::ChatTemplateNotRecorded
                    : OpenRefusal::Reason::NoChatTemplate;

                return OpenRefusal{ reason, name,
                    std::format( "'{}' was trained with a chat template this build does not have: {}", name, error.what() ) };
            }
        }

        if ( !parseWeightQuantization( manifest.weight_quantization ) )
        {
            return OpenRefusal{ OpenRefusal::Reason::WeightFormatUnknown, name, std::format(
                "'{}' stores its weights as '{}', which this build of Mila does not read", name, manifest.weight_quantization ) };
        }

        return std::nullopt;
    }

    std::expected<Plans, Refusal> ModelHandle::planFor( const PublishedModel& published,
        const Request& request, const IModelHub& hub, const ModelStore& store )
    {
        if ( auto refusal = check( published ) )
        {
            throw OpenRefusedError( std::move( *refusal ) );
        }

        const std::expected<DeviceType, Refusal> device_type = deviceTypeFor( request );

        if ( !device_type )
        {
            return std::unexpected( device_type.error() );
        }

        const std::filesystem::path header = published.weightsHeader( hub, store );

        // The package's other files are not downloaded to plan it; their names are what the plan reads.
        std::vector<std::string> declared;

        for ( const auto& file : published.manifest()->files )
            declared.push_back( file.path );

        const auto files = Dnn::Serialization::PackageFiles::declared( declared );

        return onDeviceType<std::expected<Plans, Refusal>>( *device_type, [&]<DeviceType TDeviceType>()
            {
                // Its image weights are not here to be priced, so their size is left free for them.
                Request asked = request;

                if ( !request.isTextAlone() && readsImagesOn<TDeviceType>( published.manifest()->architecture ) )
                {
                    for ( const auto& file : published.manifest()->files )
                    {
                        if ( file.role == kImageRole )
                            asked.withHeadroom( asked.getHeadroom() + static_cast<std::size_t>( file.bytes ) );
                    }
                }

                return planWeightsAt<TDeviceType>( published.manifest()->architecture, header, files, asked );
            } );
    }

    std::optional<std::vector<WeightQuantization>> ModelHandle::fittingWeightQuantizations(
        const InstalledModel& model, const Request& request )
    {
        const std::expected<DeviceType, Refusal> device_type = deviceTypeFor( request );

        if ( !device_type )
        {
            return std::vector<WeightQuantization>{};
        }

        return onDeviceType<std::optional<std::vector<WeightQuantization>>>( *device_type, [&]<DeviceType TDeviceType>()
            {
                return Mila::Deployment::fittingWeightQuantizations<TDeviceType,
                    DeviceTypeTraits<TDeviceType>::language_model_precision>( model, withPackageImages<TDeviceType>( model, request ) );
            } );
    }

    ModelHandle::ModelHandle( ModelHandle&& ) noexcept = default;

    ModelHandle& ModelHandle::operator=( ModelHandle&& ) noexcept = default;

    ModelHandle::~ModelHandle() = default;

    ILanguageModel& ModelHandle::model() noexcept
    {
        return *model_;
    }

    Data::BpeTokenizer& ModelHandle::tokenizer() const noexcept
    {
        return *tokenizer_;
    }

    const Conversation::Protocol* ModelHandle::protocol() const noexcept
    {
        return protocol_.get();
    }

    const ModelCapabilities& ModelHandle::capabilities() const noexcept
    {
        return capabilities_;
    }

    PromptPrefixReuse ModelHandle::promptPrefixReuse() const noexcept
    {
        return prefix_reuse_;
    }

    const Plan& ModelHandle::plan() const noexcept
    {
        return plan_;
    }

    const InstalledModel& ModelHandle::installed() const noexcept
    {
        return installed_;
    }

    const std::string& ModelHandle::name() const noexcept
    {
        return installed_.name();
    }

    void ModelHandle::setMemoryHold( MemoryHold hold )
    {
        DeviceRegistry::instance().getDevice( model_->getDeviceId() )->setMemoryHold( hold );
    }

    ModelHandle::ModelHandle(
        InstalledModel installed,
        std::unique_ptr<ILanguageModel> model,
        std::shared_ptr<Data::BpeTokenizer> tokenizer,
        std::unique_ptr<Conversation::Protocol> protocol,
        Plan plan,
        PromptPrefixReuse prefix_reuse )
        : installed_( std::move( installed ) ),
          capabilities_( installed_.capabilities() ),
          model_( std::move( model ) ),
          tokenizer_( std::move( tokenizer ) ),
          protocol_( std::move( protocol ) ),
          plan_( std::move( plan ) ),
          prefix_reuse_( prefix_reuse )
    {
    }

    dim_t ModelHandle::trainedMaximum( const InstalledModel& installed )
    {
        try
        {
            return static_cast<dim_t>( WeightsReader( installed.weightsPath() ).getWeightsMetadata().max_seq_length );
        }
        catch ( const std::exception& )
        {
            return 0;
        }
    }

    InstalledModel ModelHandle::checkedNamed( std::string_view name, const Request& request, const ModelStore& store )
    {
        std::optional<InstalledModel> installed = InstalledModel::find( name, store );

        if ( !installed )
        {
            throw OpenRefusedError( *check( name, request, store ) );
        }

        if ( auto refusal = check( *installed, request ) )
        {
            throw OpenRefusedError( std::move( *refusal ) );
        }

        return std::move( *installed );
    }
}
