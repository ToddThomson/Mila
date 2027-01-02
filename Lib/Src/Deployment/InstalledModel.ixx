/**
 * @file InstalledModel.ixx
 * @brief A model in the local store, by name, with the facts an app needs before it loads anything.
 *
 * The one place a store name becomes a family, a weight format and a set of capabilities, so every app reads the
 * same answer. See Specifications/Deployment/Deployment.md 8.1.
 */

export module Deployment.InstalledModel;

import std;
export import Dnn.ModelType;
export import Dnn.WeightQuantization;
export import Distribution.ModelCapabilities;
export import Distribution.StoredModel;
export import Data.BpeTokenizer;

import Compute.DeviceType;
import Dnn.Models.Architectures;
import Distribution.ModelRecord;
import Distribution.ModelStore;
import Serialization.PackageFiles;
import Deployment.SpeculativeDecode;

namespace Mila::Deployment
{
    using namespace Mila::Dnn;
    using namespace Mila::Distribution;

    /// How a manifest names pictures as input, among its modalities.
    export inline constexpr std::string_view kImageModality = "image";

    /**
     * @brief Whether a model of the architecture reads pictures on the device type with image weights of @p image_architecture.
     *
     * Two models of one family may read pictures by different parts, one built for a device and the other not, so the
     * answer is the package's own image weights' and not the family's.
     *
     * @param architecture       The model's architecture as a manifest spells it. One this build does not know reads none.
     * @param image_architecture What the image weights' own metadata says they are.
     * @param device_type        Where the model would run. One this build does not carry reads none.
     */
    export [[nodiscard]] bool readsImageWeights(
        std::string_view architecture, std::string_view image_architecture, Dnn::Compute::DeviceType device_type );

    /// Whether it does on any device type this build carries.
    export [[nodiscard]] bool readsImageWeights( std::string_view architecture, std::string_view image_architecture );

    /**
     * @brief The capabilities a manifest or a record declares, with only the modalities this build runs.
     *
     * Pictures are among them when the package carries image weights this build reads, so the claim and the file cannot
     * disagree. No model's audio or video is run, whatever a manifest written by a newer Mila names.
     *
     * @param declared     What the manifest or the record says.
     * @param architecture The model's architecture as a manifest spells it.
     * @param images       The package's image weights, or the start of them. Nothing where it carries none.
     * @throws std::runtime_error when they cannot be read.
     */
    export [[nodiscard]] ModelCapabilities supportedCapabilities( ModelCapabilities declared, std::string_view architecture,
        const std::optional<std::filesystem::path>& images );

    /**
     * @brief The attribution a licence requires wherever the model is presented, or empty.
     *
     * Llama 3.1 and 3.2 section 1.b.i require "Built with Llama" on a user interface among other places. Apache 2.0
     * requires the notice travel with the model, not that a user interface render one.
     */
    export inline std::string_view requiredAttribution( std::string_view license ) noexcept
    {
        return license.starts_with( "llama" ) ? std::string_view{ "Built with Llama" } : std::string_view{};
    }

    /**
     * @brief An installed model, looked up by its store name.
     *
     * Holds what the store recorded and answers in the library's types. The family and stored weight format here
     * come from the record, for an answer before the weights are opened; a load reads them from the weights header,
     * which is the authority.
     */
    export class InstalledModel
    {
    public:

        /// What the store answered for one model -- an install or a pull returns one -- in the library's types.
        explicit InstalledModel( StoredModel stored )
            : stored_( std::move( stored ) )
        {}

        /**
         * @brief Look a model up by name, as the store keys it (case-folded).
         *
         * @return Nothing when no model of that name is installed. A model whose files are missing is returned, and
         *         isComplete() says so, so the app can tell its user how to repair it.
         */
        static std::optional<InstalledModel> find( std::string_view name, const ModelStore& store = ModelStore{} )
        {
            const std::optional<ModelRecord> record = store.readRecord( std::string( name ) );

            if ( !record )
                return std::nullopt;

            return InstalledModel( store.describe( *record ) );
        }

        /// Every installed model, in the store's order.
        static std::vector<InstalledModel> list( const ModelStore& store = ModelStore{} )
        {
            std::vector<InstalledModel> models;

            for ( auto& stored : store.list() )
                models.push_back( InstalledModel( std::move( stored ) ) );

            return models;
        }

        /// The name as the store spells it, whatever case it was asked for in.
        [[nodiscard]] const std::string& name() const noexcept
        {
            return stored_.record.name;
        }

        /// The architecture the record declares, as its manifest spells it.
        [[nodiscard]] const std::string& architecture() const noexcept
        {
            return stored_.record.architecture;
        }

        /// The family the record declares; ModelType::Unknown for an architecture this build does not know.
        [[nodiscard]] ModelType family() const noexcept
        {
            return modelTypeFromString( stored_.record.architecture );
        }

        /// The weight format the record declares, or nothing for a scheme this build does not know.
        [[nodiscard]] std::optional<WeightQuantization> storedWeightQuantization() const noexcept
        {
            return parseWeightQuantization( stored_.record.weight_quantization );
        }

        /// What the model was trained to do, with only the modalities this build runs (supportedCapabilities). Pictures are not
        /// among them where the image weights cannot be read; opening the model says why.
        [[nodiscard]] ModelCapabilities capabilities() const;

        /// The image weights the package carries, whichever device reads them. Nothing where it has none.
        [[nodiscard]] std::optional<std::filesystem::path> imageWeights() const;

        /**
         * @brief The draft model to decode with, where the package carries one and this build drafts for its
         *        architecture.
         *
         * This is the MTP capability: present only when both hold, so the claim and the file cannot disagree.
         */
        [[nodiscard]] std::optional<std::filesystem::path> drafter() const
        {
            bool drafts = false;

            Architectures::visit( architecture(), [&]( auto named )
                {
                    drafts = decltype( named )::type::drafts;
                } );

            if ( stored_.drafter_path.empty() || !drafts )
                return std::nullopt;

            return stored_.drafter_path;
        }

        /**
         * @brief The draft model the package carries and the tokens it proposes a round, as measured fastest for this model.
         *
         * @throws std::runtime_error when the weights' header cannot be read.
         */
        [[nodiscard]] std::optional<SpeculativeDecode> speculativeDecode() const
        {
            const std::optional<std::filesystem::path> draft_model = drafter();

            if ( !draft_model )
                return std::nullopt;

            SpeculativeDecode draft{ *draft_model };

            Architectures::visit( architecture(), [&]( auto named )
                {
                    using Architecture = typename decltype( named )::type;

                    if constexpr ( Architecture::drafts )
                        draft.draft_tokens = Architecture::draftTokens( weightsPath() );
                } );

            return draft;
        }

        /// False when a file the record names is missing from the store, which makes the model unloadable.
        [[nodiscard]] bool isComplete() const noexcept
        {
            return stored_.complete;
        }

        [[nodiscard]] const std::filesystem::path& weightsPath() const noexcept
        {
            return stored_.weights_path;
        }

        /// The package's files by the names they have in it, for a model that reads more than its weights.
        [[nodiscard]] Dnn::Serialization::PackageFiles packageFiles() const
        {
            return Dnn::Serialization::PackageFiles::atPaths( stored_.file_paths );
        }

        [[nodiscard]] const std::filesystem::path& tokenizerPath() const noexcept
        {
            return stored_.tokenizer_path;
        }

        [[nodiscard]] const std::string& license() const noexcept
        {
            return stored_.record.license;
        }

        /// What the licence requires be shown wherever the model is presented, or empty.
        [[nodiscard]] std::string_view attribution() const noexcept
        {
            return requiredAttribution( stored_.record.license );
        }

        /// Everything the store recorded, for display: lineage, origin, files and their sizes.
        [[nodiscard]] const StoredModel& stored() const noexcept
        {
            return stored_;
        }

        /**
         * @brief The model's own tokenizer.
         *
         * @throws std::runtime_error when the architecture has no tokenizer in this build or the package carries none.
         */
        [[nodiscard]] std::shared_ptr<Data::BpeTokenizer> loadTokenizer() const
        {
            if ( stored_.tokenizer_path.empty() )
            {
                throw std::runtime_error( "'" + name() + "' carries no tokenizer" );
            }

            std::shared_ptr<Data::BpeTokenizer> tokenizer;

            Architectures::visit( architecture(), [&]( auto named )
                {
                    tokenizer = decltype( named )::type::loadTokenizer( stored_.tokenizer_path );
                } );

            if ( tokenizer )
            {
                return tokenizer;
            }

            throw std::runtime_error( "'" + name() + "' has architecture '" + architecture() +
                "', which has no tokenizer in this build of Mila" );
        }

    private:

        StoredModel stored_;
    };
}
