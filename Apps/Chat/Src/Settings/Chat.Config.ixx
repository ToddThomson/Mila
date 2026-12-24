/**
 * @file Chat.Config.ixx
 * @brief Runtime configuration for a Chat session; re-exports the enums it is built from.
 */

export module Chat.Config;

import std;
export import Dnn.WeightQuantization;
export import Dnn.KvCacheCompression;
export import Chat.QuantizationKeyword;
export import Chat.KvCacheKeyword;
export import Chat.DetailLevel;
export import Distribution.SamplingRecommendation;
export import Dnn.SamplingParams;
export import Deployment.AllowedDevices;

namespace Mila::ChatApp
{
    /**
     * @brief Runtime configuration for a Chat session.
     *
     * Holds the model selection, file paths, and generation hyper-parameters. All fields are plain value types
     * so the struct is cheap to copy and requires no JSON dependency.
     *
     * ## model selection
     *
     * is_instruct / quantization_mode / model_path / tokenizer_path are all resolved from one
     * installed model's name (see Chat.ModelCatalog), either at startup (the session config "model" key) or by
     * the /model command. They are not set field-by-field and are never inferred from the weight filename.
     *
     * ## context_length
     *
     * Maximum sequence length allocated at model build time, and the primary VRAM
     * lever. Resolved by merging the layers of ChatConfiguration.md section 3: the
     * compiled default, then any file or flag that names the key. A length past the
     * model's trained maximum is refused by the load.
     *
     * ## system_prompt_path
     *
     * Optional path to a JSON file containing a system_prompt string and
     * an optional tools array. Loaded by Chat on construction. When absent
     * no system message is prepended and tool calling is disabled.
     */
    export struct ChatConfig
    {
        Dnn::WeightQuantization quantization_mode{ Dnn::WeightQuantization::None };

        /// True when quantization_mode is a load-time choice rather than what the weights
        /// already are. A pre-quantized model carries it in its name; a dynamic one does not,
        /// and that is the only case where quoting it tells the reader something.
        bool                  quantization_applied_at_load{ false };
        bool                  is_instruct{ false };

        /// Whether this model HAS a reasoning channel, from the model catalog. A capability, not a
        /// preference: it is why show_thinking is no longer a session setting -- a config key
        /// cannot give Llama a channel it does not have, and offering one only ever misreported.
        bool                  thinking_capable{ false };
        bool                  show_thinking{ false };  ///< Reasoning surfaced. Follows thinking_capable.
        /// One of the template's own effort levels, as its reasoning_effort lists them; empty for its default. A
        /// level the loaded model's template does not list leaves it at its default.
        std::string           thinking_effort;
        DetailLevel           detail{ DetailLevel::Off };  ///< Display verbosity: thoughts / tool calls / all.
        /// Catalog alias the current model came from. This, not the family/size/precision
        /// triple, is what identifies a model: two entries can share an architecture and
        /// quantization while pointing at different weights -- a coordinate resolved from the
        /// store, and a converted .bin still awaiting migration.
        std::string           model_name;

        /// Lineage of the loaded model, from its store record. `license` is the identifier the
        /// manifest declares (llama3.1, apache-2.0), not the text; the text ships with the
        /// model on the hub. Both are empty for a model whose record declares neither.
        std::string           base_model;
        std::string           license;

        /// Why nothing is selected, when model_name is empty. A store with no usable model is a
        /// working session rather than a fatal condition -- /model install and /model list live inside
        /// session, so exiting here is what left a clean machine unable to get its first model.
        std::string           no_model_reason;

        /**
         * @brief The devices the model may run on (Deployment.md 12.8); the library's planner chooses among them.
         *
         * A deployment decision like context length, not an identity: the same model on the
         * other card is the same model. It reaches every place that asks the hardware a
         * question -- the load, the footprint pre-flight, and the fit column -- because a
         * verdict measured against one card and a load onto another would silently disagree.
         * Unset in the settings, every GPU of the type the build sees, the planner choosing the card (LayerSplit.md
         * 12.3).
         */
        Deployment::AllowedDevices devices;

        /// How the context is held: a deployment decision like devices, kept across a model switch. Unset, the library
        /// chooses for each model as it loads (Deployment::chooseDeployment).
        std::optional<Dnn::KvCacheCompression> kv_cache;

        /// Decode with the draft model a package carries, wherever the library finds it fits.
        bool draft_model{ true };

        std::filesystem::path model_path;
        std::filesystem::path tokenizer_path;

        /// The most tokens one reply may generate, its thinking included. None by default: no publisher's card sets
        /// one, so a reply runs to the context or Ctrl+C.
        std::optional<std::size_t> max_new_tokens;

        /// The user's own sampling, from the session file, a flag or /set. A knob left empty takes the model's.
        std::optional<float>  temperature;
        std::optional<int>    top_k;
        std::optional<float>  top_p;
        std::optional<float>  presence_penalty;

        /// What the loaded model's publisher recommends, each setting with the thinking it applies to.
        std::vector<Distribution::SamplingRecommendation> recommended_sampling;

        std::size_t                context_length{ 0 };

        /// What was asked for, kept apart from the live value because a model switch rewrites the
        /// latter. 0 means no layer above the compiled defaults named a context, so the new
        /// family's own default stands. Without this a switch dropped to a family default -- 512
        /// for Gemma -- silently discarding the number the user actually configured.
        std::size_t                configured_context_length{ 0 };

        /// Which layer named the context, for /context to report. Carried as the rendered string
        /// rather than the layer, because the merged settings know the FILE a layer wrote from and
        /// the session does not hold them -- threading MergedSettings in to recover one string
        /// would put the whole resolution order behind a display decision.
        std::string           context_origin;

        /// True when context_length was measured from the device rather than named by a layer.
        /// A switch re-measures it: auto means "whatever fits the card", and what fits depends on
        /// the model, so carrying a number derived for the previous one would be the same defect
        /// configured_context_length exists to prevent.
        bool                  context_is_automatic{ false };

        std::optional<std::filesystem::path> system_prompt_path;

        /// The folder the file tools work in, when a person named one; with none, a prompt naming them is refused.
        std::optional<std::filesystem::path> tool_folder;

        /// Whether the web tool may reach the network; with false, a prompt naming it is refused.
        bool tool_web{ false };
    };

    /**
     * @brief What the sampler draws with now: the user's knobs over the setting the model's publisher
     *        recommends for the thinking in effect, over the sampler's neutral values.
     *
     * Read at every generate, so the recommendation follows /thinking while the user's own knobs stay put.
     */
    export inline Dnn::SamplingParams sessionSampling( const ChatConfig& config )
    {
        Dnn::SamplingParams sampling;

        const bool thinking = config.thinking_capable && config.show_thinking;

        if ( const auto* recommended = Distribution::matchingSampling( config.recommended_sampling, thinking ) )
        {
            sampling.temperature = recommended->temperature.value_or( sampling.temperature );
            sampling.top_k = recommended->top_k.value_or( sampling.top_k );
            sampling.top_p = recommended->top_p.value_or( sampling.top_p );
            sampling.presence_penalty = recommended->presence_penalty.value_or( sampling.presence_penalty );
        }

        sampling.temperature = config.temperature.value_or( sampling.temperature );
        sampling.top_k = config.top_k.value_or( sampling.top_k );
        sampling.top_p = config.top_p.value_or( sampling.top_p );
        sampling.presence_penalty = config.presence_penalty.value_or( sampling.presence_penalty );

        return sampling;
    }
}
