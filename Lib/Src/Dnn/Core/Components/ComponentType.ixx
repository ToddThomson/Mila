/**
 * @file ComponentType.ixx
 * @brief Enumeration of built-in component types supported by the deserializer.
 *
 * Provides an enum and helper conversion utilities used by serialization,
 * factories and concise diagnostics.
 */

export module Dnn.ComponentType;

import std;

namespace Mila::Dnn
{
    /**
     * @enum ComponentType
     * @brief Canonical list of framework-known component types.
     *
     * These values are used by the deserializer and factory code to identify
     * component implementations. Values 1..999 are reserved for built-in
     * components; values >= CustomComponentStart are available for user
     * defined components or extensions.
     */
    export enum class ComponentType : int
    {
        Unknown = 0,

        // Built-in component types (1-999)

        // Leaf components
        Linear,
        Gelu,
        Activation,
        Swiglu,
        LayerNorm,
        RmsNorm,
        Softmax,
        Dropout,
        MultiHeadAttention,
        GroupedQueryAttention,
        AttentionOutputGate,
        QsaIndexer,
        CausalConv1d,
        GatedDeltaRule,
        Residual,
        TokenEmbedding,
        NgramEmbedding,
        Lpe,
        Rope,
        SoftmaxCrossEntropy,    ///< WIP: Fused softmax + cross-entropy loss -- targeted for Llama training

        // Composite components
        Mlp,
        GatedMlp,
        Router,
        MixtureOfExperts,
        GatedResidual,
        PerLayerEmbedding,
        Transformer,

        // Top-level networks
        Network,

        // Leaf components added after the list above; appended so no earlier value moves.
        SharedKvAttention,
        SharedExpertGate,

        // Composite components added after them.
        MultimodalEmbedder,
        ImageEmbedder,
        VisionTower,
        VisionPooler,

        // Reserve range for custom components (1000+)
        CustomComponentStart = 1000,

        MockComponent = CustomComponentStart,  ///< Example custom component for testing
    };

    /**
     * @brief Convert a ComponentType enum value to its canonical name.
     *
     * Returns a human-readable name suitable for logs and metadata fields
     * (for example "Linear", "Transformer"). Always returns "Unknown" for
     * unrecognized enum values.
     *
     * @param t ComponentType enum value
     * @return std::string Canonical name for the component type
     */
    export inline std::string toString( ComponentType t ) noexcept
    {
        switch ( t )
        {
            case ComponentType::Linear:
                return "Linear";
            case ComponentType::Gelu:
                return "Gelu";
            case ComponentType::Activation:
                return "Activation";
            case ComponentType::Swiglu:
                return "Swiglu";
            case ComponentType::LayerNorm:
                return "LayerNorm";
            case ComponentType::RmsNorm:
                return "RmsNorm";
            case ComponentType::Softmax:
                return "Softmax";
            case ComponentType::MultiHeadAttention:
                return "MultiHeadAttention";
            case ComponentType::AttentionOutputGate:
                return "AttentionOutputGate";
            case ComponentType::QsaIndexer:
                return "QsaIndexer";
            case ComponentType::CausalConv1d:
                return "CausalConv1d";
            case ComponentType::GatedDeltaRule:
                return "GatedDeltaRule";
            case ComponentType::Residual:
                return "Residual";
            case ComponentType::Mlp:
                return "MLP";
            case ComponentType::GatedMlp:
                return "GatedMLP";
            case ComponentType::Router:
                return "Router";
            case ComponentType::MixtureOfExperts:
                return "MixtureOfExperts";
            case ComponentType::GatedResidual:
                return "GatedResidual";
            case ComponentType::PerLayerEmbedding:
                return "PerLayerEmbedding";
            case ComponentType::Transformer:
                return "Transformer";
            case ComponentType::TokenEmbedding :
                return "TokenEmbedding";
            case ComponentType::NgramEmbedding:
                return "NgramEmbedding";
            case ComponentType::Lpe:
                return "Lpe";
            case ComponentType::Rope:
                return "Rope";
            case ComponentType::SharedKvAttention:
                return "SharedKvAttention";
            case ComponentType::SharedExpertGate:
                return "SharedExpertGate";
            case ComponentType::MultimodalEmbedder:
                return "MultimodalEmbedder";
            case ComponentType::ImageEmbedder:
                return "ImageEmbedder";
            case ComponentType::VisionTower:
                return "VisionTower";
            case ComponentType::VisionPooler:
                return "VisionPooler";

            case ComponentType::Network:
                return "Network";

            default:
                return "Unknown";
        }
    }

    /**
     * @brief Parse a case-insensitive component name into a ComponentType.
     *
     * Accepts canonical names (case-insensitive) produced by `toString` and
     * returns the corresponding enum value. Returns `ComponentType::Unknown`
     * if the input does not match any known type.
     *
     * @param s Input string (case-insensitive)
     * @return ComponentType Matching enum value or `Unknown`
     */
    export inline ComponentType fromString( std::string_view s ) noexcept
    {
        std::string low; low.reserve( s.size() );
        for ( unsigned char c : std::string_view( s ) ) low.push_back( static_cast<char>(std::tolower( c )) );

        if ( low == "linear" )
            return ComponentType::Linear;
        if ( low == "gelu" )
            return ComponentType::Gelu;
        if ( low == "activation" )
            return ComponentType::Activation;
        if ( low == "swiglu" )
            return ComponentType::Swiglu;
        if ( low == "layernorm" )
            return ComponentType::LayerNorm;
        if ( low == "rmsnorm" )
            return ComponentType::RmsNorm;
        if ( low == "softmax" )
            return ComponentType::Softmax;
        if ( low == "attention" )
            return ComponentType::MultiHeadAttention;
        if ( low == "attentionoutputgate" )
            return ComponentType::AttentionOutputGate;
        if ( low == "qsaindexer" )
            return ComponentType::QsaIndexer;
        if ( low == "causalconv1d" )
            return ComponentType::CausalConv1d;
        if ( low == "gateddeltarule" )
            return ComponentType::GatedDeltaRule;
        if ( low == "residual" )
            return ComponentType::Residual;
        if ( low == "mlp" )
            return ComponentType::Mlp;
        if ( low == "gatedmlp" )
            return ComponentType::GatedMlp;
        if ( low == "router" )
            return ComponentType::Router;
        if ( low == "mixtureofexperts" )
            return ComponentType::MixtureOfExperts;
        if ( low == "gatedresidual" )
            return ComponentType::GatedResidual;
        if ( low == "perlayerembedding" )
            return ComponentType::PerLayerEmbedding;
        if ( low == "transformer" )
            return ComponentType::Transformer;
        if ( low == "tokenembedding" )
            return ComponentType::TokenEmbedding;
        if ( low == "ngramembedding" )
            return ComponentType::NgramEmbedding;
        if ( low == "lpe" )
            return ComponentType::Lpe;
        if ( low == "rope" )
            return ComponentType::Rope;
        if ( low == "sharedkvattention" )
            return ComponentType::SharedKvAttention;
        if ( low == "sharedexpertgate" )
            return ComponentType::SharedExpertGate;
        if ( low == "multimodalembedder" )
            return ComponentType::MultimodalEmbedder;
        if ( low == "imageembedder" )
            return ComponentType::ImageEmbedder;
        if ( low == "visiontower" )
            return ComponentType::VisionTower;
        if ( low == "visionpooler" )
            return ComponentType::VisionPooler;
        if ( low == "network" )
            return ComponentType::Network;

        return ComponentType::Unknown;
    }

    /**
     * @brief Get the short 2..4 character type identifier for a ComponentType.
     *
     * The short type id is intended for compact labels in serialized metadata
     * and concise diagnostics (examples: "fc" for Linear, "mlp" for MLP,
     * "tf" for Transformer). Returns "Unknown" for unrecognized types.
     *
     * @param t ComponentType enum value
     * @return std::string Short lowercase identifier (2..4 chars) or "Unknown"
     */
    export inline std::string toTypeId( ComponentType t ) noexcept
    {
        switch ( t )
        {
            case ComponentType::Linear:
                return "fc";
            case ComponentType::Gelu:
                return "gelu";
            case ComponentType::Activation:
                return "act";
            case ComponentType::Swiglu:
                return "sglu";
            case ComponentType::LayerNorm:
                return "ln";
            case ComponentType::RmsNorm:
                return "rmsn";
            case ComponentType::Softmax:
                return "smax";
            case ComponentType::MultiHeadAttention:
                return "mha";
            case ComponentType::GroupedQueryAttention:
                return "gqa";
            case ComponentType::AttentionOutputGate:
                return "agate";
            case ComponentType::QsaIndexer:
                return "qsai";
            case ComponentType::CausalConv1d:
                return "cconv";
            case ComponentType::GatedDeltaRule:
                return "gdr";
            case ComponentType::Residual:
                return "res";
            case ComponentType::Mlp:
                return "mlp";
            case ComponentType::GatedMlp:
                return "gmlp";
            case ComponentType::Router:
                return "rtr";
            case ComponentType::MixtureOfExperts:
                return "moe";
            case ComponentType::GatedResidual:
                return "gres";
            case ComponentType::PerLayerEmbedding:
                return "ple";
            case ComponentType::Transformer:
                return "tf";
            case ComponentType::TokenEmbedding:
                return "temb";
            case ComponentType::NgramEmbedding:
                return "nemb";
            case ComponentType::Lpe:
                return "lpe";
            case ComponentType::Rope:
                return "rope";
            case ComponentType::SharedKvAttention:
                return "skva";
            case ComponentType::SharedExpertGate:
                return "segate";
            case ComponentType::MultimodalEmbedder:
                return "mmemb";
            case ComponentType::ImageEmbedder:
                return "imemb";
            case ComponentType::VisionTower:
                return "vtower";
            case ComponentType::VisionPooler:
                return "vpool";
            case ComponentType::Network:
                return "net";

            default:
                return "Unknown";
        }
    }

    /**
     * @brief Map a short type identifier back to a ComponentType enum.
     *
     * Accepts the compact lowercase identifiers produced by `toTypeId` and
     * returns the corresponding enum value. Returns `ComponentType::Unknown`
     * for unrecognized identifiers.
     *
     * @param s Short lowercase type id (for example "fc", "mlp", "tf")
     * @return ComponentType Matching enum value or `Unknown`
     */
    export inline ComponentType fromTypeId( std::string_view s ) noexcept
    {
        if ( s == "fc" )
            return ComponentType::Linear;
        if ( s == "gelu" )
            return ComponentType::Gelu;
        if ( s == "act" )
            return ComponentType::Activation;
        if ( s == "swig" )
            return ComponentType::Swiglu;
        if ( s == "ln" )
            return ComponentType::LayerNorm;
        if ( s == "rmsn" )
            return ComponentType::RmsNorm;
        if ( s == "smax" )
            return ComponentType::Softmax;
        if ( s == "mha" )
            return ComponentType::MultiHeadAttention;
        if ( s == "gqa" )
            return ComponentType::GroupedQueryAttention;
        if ( s == "agate" )
            return ComponentType::AttentionOutputGate;
        if ( s == "qsai" )
            return ComponentType::QsaIndexer;
        if ( s == "cconv" )
            return ComponentType::CausalConv1d;
        if ( s == "gdr" )
            return ComponentType::GatedDeltaRule;
        if ( s == "res" )
            return ComponentType::Residual;
        if ( s == "mlp" )
            return ComponentType::Mlp;
        if ( s == "gmlp" )
            return ComponentType::GatedMlp;
        if ( s == "rtr" )
            return ComponentType::Router;
        if ( s == "moe" )
            return ComponentType::MixtureOfExperts;
        if ( s == "gres" )
            return ComponentType::GatedResidual;
        if ( s == "ple" )
            return ComponentType::PerLayerEmbedding;
        if ( s == "tf" )
            return ComponentType::Transformer;
        if ( s == "lpe" )
            return ComponentType::Lpe;
        if ( s == "rope" )
            return ComponentType::Rope;
        if ( s == "skva" )
            return ComponentType::SharedKvAttention;
        if ( s == "segate" )
            return ComponentType::SharedExpertGate;
        if ( s == "mmemb" )
            return ComponentType::MultimodalEmbedder;
        if ( s == "imemb" )
            return ComponentType::ImageEmbedder;
        if ( s == "vtower" )
            return ComponentType::VisionTower;
        if ( s == "vpool" )
            return ComponentType::VisionPooler;
        if ( s == "net" )
            return ComponentType::Network;
        
        return ComponentType::Unknown;
    }
}
