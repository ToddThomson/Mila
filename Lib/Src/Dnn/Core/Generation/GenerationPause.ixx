/**
 * @file GenerationPause.ixx
 * @brief Where a generation gives the device to another conversation and waits for it back.
 */

export module Dnn.GenerationPause;

import std;

namespace Mila::Dnn
{
    /**
     * @brief A pause point a generation offers between its decode steps, its draft rounds and its prefill chunks, so
     *        another conversation can use the model and this one go on later as if it had never stopped
     *        (Specifications/Apps/Assistant/AssistantMasterSession.md 8.3).
     *
     * Given to LanguageModel::generate in GenerateParams. At each pause point the model reads asked(); when it is
     * true the model drains the device, keeps what the reply holds outside the conversation's state -- the token
     * sampled and not yet decoded, a draft's hidden row, the sampler's reply -- and calls pause(). pause() may save
     * the model's state (LanguageModel::saveState), let another conversation run on the model, and restore the state
     * before it returns; the model then puts back what it kept and goes on. A pause asked for and given back at once
     * changes nothing.
     *
     * With a pause given, the prompt is prefilled one prefill chunk at a time, at the chunks the network takes
     * itself, so a reply is the same with or without one.
     */
    export class GenerationPause
    {
    public:

        virtual ~GenerationPause() = default;

        /// Whether another conversation is waiting for the device. Read once at every pause point, so it is cheap.
        [[nodiscard]] virtual bool asked() const noexcept = 0;

        /**
         * @brief Give the device way, nothing running on it, and return once the model holds this conversation's
         *        state again.
         *
         * Called on the generating thread. A stop requested while it waits ends the generation once it returns.
         */
        virtual void pause() = 0;
    };
}
