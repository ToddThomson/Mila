/**
 * @file PublishedModelFit.ixx
 * @brief How a published model would run on this computer, before it is installed, and every published model planned
 *        and ranked: the planner's suggestion of which to install. See Specifications/Apps/Assistant/AssistantOnboarding.md.
 */

export module Deployment.PublishedModelFit;

import std;
import Deployment.PlanMerit;
import Deployment.Request;
import Deployment.Plans;
import Deployment.Refusal;
import Deployment.OpenRefusal;
import Distribution.ModelCapabilities;
import Distribution.ModelHub;
import Distribution.ModelStore;
import Distribution.PublishedModel;

namespace Mila::Deployment
{
    using namespace Mila::Distribution;

    /**
     * @brief One published model planned on this computer: the plans when it fits, and otherwise exactly one of why
     *        it does not, why it would not open, or why it could not be planned.
     */
    export struct PublishedModelFit
    {
        PublishedModel model;

        /// The planner's plans, best first, when it fits.
        std::optional<Plans> plans;

        /// Planned, and nothing fits: the planner's refusal.
        std::optional<Refusal> shortfall;

        /// Not planned, because it would not open once installed.
        std::optional<OpenRefusal> refusal;

        /// Not planned, because the start of its weights could not be read; the reason, for a log.
        std::string unplanned;

        /// It fits and takes turns, so it can be suggested.
        [[nodiscard]] bool suggestable() const noexcept
        {
            return plans.has_value() && model.manifest() && model.manifest()->capabilities.instruct;
        }

        /// It fits, Mila measured it agentic, and it is planned at the context that verdict was measured at.
        [[nodiscard]] bool agenticHere() const noexcept
        {
            return suggestable() && model.manifest()->capabilities.agentic
                && plans->best().contextLength() >= kAgenticContextLength;
        }
    };

    /**
     * @brief What a published model can do with this build, as InstalledModel::capabilities() says it once installed.
     *
     * Reads the start of its image weights, where it carries any (PublishedModel::imageWeightsHeader).
     *
     * @throws std::runtime_error when its manifest is unread, or its image weights cannot be.
     */
    export [[nodiscard]] ModelCapabilities publishedCapabilities( const PublishedModel& model, const IModelHub& hub,
        const ModelStore& store = ModelStore{} );

    /**
     * @brief Every model the owner publishes, each planned on this computer for the request, ranked: those that can be
     *        suggested first, agentic here before the rest, the larger download first within each; then the rest by
     *        name. The suggestion is the first that is suggestable.
     *
     * Larger first is provisional: nothing a manifest carries ranks two models that fit by how well they answer
     * (AssistantOnboarding.md, question 3). Each model costs two small reads of its weights the first time, none after.
     *
     * @throws std::exception when the owner's listing cannot be read.
     */
    export std::vector<PublishedModelFit> planPublishedModels( const IModelHub& hub, const std::string& owner,
        const Request& request, const ModelStore& store = ModelStore{} );

    /**
     * @brief Rank planned models as planPublishedModels does, for a caller that planned some of them on requests of its
     *        own, such as a KV-cache format chosen per model: the planner prices that format, and the caller chooses it
     *        (Specifications/Deployment/Deployment.md section 2).
     */
    export void rankPublishedModels( std::vector<PublishedModelFit>& fits );

    /**
     * @brief The model Mila Assistant's setup installs on this computer (Specifications/Apps/Assistant/AssistantOnboarding.md 4.4):
     *        of the planned models whose manifest marks them onboarding ready, the first that can be suggested, agentic
     *        here before the rest, the smaller download first within each, so the first chat comes soonest.
     *
     * @return Its index in fits, or nothing when no onboarding-ready model runs here.
     */
    export std::optional<std::size_t> onboardingModel( const std::vector<PublishedModelFit>& fits );
}
