/**
 * @file ModelCapabilities.ixx
 * @brief What a model was trained to do, as its manifest declares it.
 *
 * See Specifications/Distribution/ModelDistribution.md, Capabilities and modalities.
 */

export module Distribution.ModelCapabilities;

import std;

namespace Mila::Distribution
{
    /**
     * @brief What a model was trained to do, and the input it reads besides text.
     *
     * Declared by the manifest, never inferred from the family, so two models of one family can differ. A manifest
     * written before these fields existed declares only `instruct`.
     */
    export struct ModelCapabilities
    {
        /**
         * @brief The manifest says what the model can do.
         *
         * False for one written before capabilities existed: every other field but `instruct` is then unknown, and its
         * false is not a no.
         */
        bool declared{ true };

        /// Instruction-tuned: it takes turns and a chat template.
        bool instruct{ false };

        /// It has a reasoning channel the prompt can turn on.
        bool thinking{ false };

        /// Trained for tool calls, as the source checkpoint states.
        bool tools{ false };

        /**
         * @brief Mila's own verdict that the model works as an agent: it still finds facts, obeys its instructions and
         *        calls tools correctly deep into a conversation.
         *
         * Measured, not copied: written only for a model whose context profile has been measured
         * (Specifications/Tools/ContextProfile.md). A model can call tools and not be agentic.
         */
        bool agentic{ false };

        /**
         * @brief Mila's own verdict that the model can be the one Mila Assistant's setup installs, and run the
         *        interview that sets the assistant up with the person.
         *
         * Measured, not copied, like `agentic`: written only for a model the interview has been measured on
         * (Specifications/Apps/Assistant/AssistantOnboarding.md 4.4). Several models may carry it; the setup picks one for the
         * computer through the planner (`onboardingModel`).
         */
        bool onboarding{ false };

        /**
         * @brief Input modalities besides text, as the manifest names them ("image", "video", "audio").
         *
         * Names, not a closed set: a manifest from a newer Mila may name one this build does not run, and the
         * installed model reports only those it does.
         */
        std::vector<std::string> modalities;
    };
}
