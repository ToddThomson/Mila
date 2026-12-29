/**
 * @file OperationType.ixx
 * @brief Defines the operation types supported by the compute framework.
 *
 * ARCHITECTURAL NOTE (TODO):
 * OperationType is an internal dispatch key used by the compute layer. It is not
 * part of the public Mila API -- ComponentType (Dnn.ComponentType) is the user-facing
 * component identity. OperationType should be moved to Dnn::Core and removed from
 * the public Mila.ixx re-exports so it is inaccessible to library consumers.
 * Operations are an implementation detail of Components; users should never need
 * to reference OperationType directly.
 */

export module Compute.OperationType;

import std;

namespace Mila::Dnn::Compute
{
	/**
	 * @brief Enumeration of all supported neural network operation types.
	 *
	 * This enumeration defines the different types of operations that can be
	 * executed by the compute framework. Each operation type corresponds to
	 * a specific neural network function or layer.
	 */
	export enum class OperationType {
		CrossEntropyOp,				///< Cross entropy loss operation (host-based; used by GPT reference implementation)
		TokenEmbeddingOp,			///< Token embedding operation
		LpeOp,						///< Learned Positional Embedding operation for transformer architecture
        RopeOp,						///< Rotary Position Embedding operation for transformer architecture
		FusedOp,					///< Fused operation combining multiple operations for performance optimization
		LinearOp,					///< Linear (fully connected/dense) layer operation
		GeluOp,						///< Gaussian Error Linear Unit activation function
        ElementwiseActivationOp,	///< Functor-templated elementwise activation (GELU/SiLU/ReLU/Tanh/Sigmoid/LeakyReLU/Mish)
        SwigluOp,					///< SwiGLU (SiLU-gated) GLU FFN activation
        GegluOp,					///< GeGLU (GELU-gated) GLU FFN activation -- Gemma
		LayerNormOp,				///< Layer normalization operation
        RmsNormOp,					///< RMS normalization operation
		MultiHeadAttentionOp,		///< Multi-head attention operation (MHA) for transformers
		GroupedQueryAttentionOp,	///< Grouped Query Attention (GQA)
		SharedKvAttentionOp,		///< Single-query attention over a KV cache another layer owns, writing nothing
		VisionAttentionOp,			///< Every patch of an image attending every other, positions on two axes; no cache
		VisionPoolingOp,			///< Each token the average of its patches, standardized
		QsaIndexerOp,				///< Qwen sparse attention's indexer: each query's key blocks, chosen from compressed keys
		CausalConv1dOp,				///< Depthwise causal 1-D convolution over the sequence axis
		GatedDeltaRuleOp,			///< Gated delta rule -- the linear-attention (DeltaNet) mixer
		ResidualOp,					///< Residual connection operation
		GatedResidualOp,			///< Hyper-connection residual: n streams read through a learned mix, written back gated
		NgramEmbeddingOp,			///< Hashed n-gram embedding: token n-grams hashed to table rows, then gathered
		PerLayerEmbeddingOp,		///< Per-layer embedding: n-gram features gated into every residual stream
		SoftmaxOp,					///< Softmax activation function
		DropoutOp,					///< Dropout regularization operation
		SamplingOp,					///< Device-side token sampling from logits
		RouterOp,					///< Mixture-of-experts selection: router logits to top-k experts and weights
		MoeOp,						///< Mixture-of-experts bank: each token through its selected experts, combined
		SharedExpertGateOp,			///< Shared expert added to the routed output under a learned per-token sigmoid gate
		SoftmaxCrossEntropyOp,		///< WIP: Fused softmax + cross-entropy loss -- targeted for Llama training
		NextTokenLogProbabilityOp	///< Log-probability of each actual next token, reduced where the logits are
	};

	// string_view constants, no magic strings at call sites
	export namespace OperationNames
	{
		constexpr std::string_view CrossEntropy         = "CrossEntropyOp";
		constexpr std::string_view TokenEmbedding       = "TokenEmbeddingOp";
		constexpr std::string_view Lpe                  = "LpeOp";
		constexpr std::string_view Rope                 = "RopeOp";
		constexpr std::string_view Fused                = "FusedOp";
		constexpr std::string_view Linear               = "LinearOp";
		constexpr std::string_view Gelu                 = "GeluOp";
		constexpr std::string_view ElementwiseActivation = "ElementwiseActivationOp";
		constexpr std::string_view Swiglu               = "SwigluOp";
		constexpr std::string_view Geglu                = "GegluOp";
		constexpr std::string_view LayerNorm            = "LayerNormOp";
		constexpr std::string_view RmsNorm              = "RmsNormOp";
		constexpr std::string_view MultiHeadAttention   = "MultiHeadAttentionOp";
		constexpr std::string_view GroupedQueryAttention = "GroupedQueryAttentionOp";
		constexpr std::string_view SharedKvAttention    = "SharedKvAttentionOp";
		constexpr std::string_view VisionAttention      = "VisionAttentionOp";
		constexpr std::string_view VisionPooling        = "VisionPoolingOp";
		constexpr std::string_view QsaIndexer           = "QsaIndexerOp";
		constexpr std::string_view CausalConv1d        = "CausalConv1dOp";
		constexpr std::string_view GatedDeltaRule       = "GatedDeltaRuleOp";
		constexpr std::string_view Residual             = "ResidualOp";
		constexpr std::string_view GatedResidual        = "GatedResidualOp";
		constexpr std::string_view NgramEmbedding       = "NgramEmbeddingOp";
		constexpr std::string_view PerLayerEmbedding    = "PerLayerEmbeddingOp";
		constexpr std::string_view Softmax              = "SoftmaxOp";
		constexpr std::string_view Dropout              = "DropoutOp";
		constexpr std::string_view Sampling             = "SamplingOp";
		constexpr std::string_view Router               = "RouterOp";
		constexpr std::string_view Moe                  = "MoeOp";
		constexpr std::string_view SharedExpertGate     = "SharedExpertGateOp";
		constexpr std::string_view SoftmaxCrossEntropy  = "SoftmaxCrossEntropyOp"; ///< WIP -- targeted for Llama training
		constexpr std::string_view NextTokenLogProbability = "NextTokenLogProbabilityOp";
	}

	export std::string_view operationTypeToString( OperationType op )
	{
		switch ( op )
		{
			case OperationType::CrossEntropyOp:          return OperationNames::CrossEntropy;
			case OperationType::TokenEmbeddingOp:        return OperationNames::TokenEmbedding;
			case OperationType::LpeOp:                   return OperationNames::Lpe;
			case OperationType::RopeOp:                  return OperationNames::Rope;
			case OperationType::FusedOp:                 return OperationNames::Fused;
			case OperationType::LinearOp:                return OperationNames::Linear;
			case OperationType::GeluOp:                  return OperationNames::Gelu;
			case OperationType::ElementwiseActivationOp: return OperationNames::ElementwiseActivation;
			case OperationType::SwigluOp:                return OperationNames::Swiglu;
			case OperationType::GegluOp:                 return OperationNames::Geglu;
			case OperationType::LayerNormOp:             return OperationNames::LayerNorm;
			case OperationType::RmsNormOp:               return OperationNames::RmsNorm;
			case OperationType::MultiHeadAttentionOp:    return OperationNames::MultiHeadAttention;
			case OperationType::GroupedQueryAttentionOp: return OperationNames::GroupedQueryAttention;
			case OperationType::SharedKvAttentionOp:     return OperationNames::SharedKvAttention;
			case OperationType::VisionAttentionOp:       return OperationNames::VisionAttention;
			case OperationType::VisionPoolingOp:         return OperationNames::VisionPooling;
			case OperationType::QsaIndexerOp:            return OperationNames::QsaIndexer;
			case OperationType::CausalConv1dOp:         return OperationNames::CausalConv1d;
			case OperationType::GatedDeltaRuleOp:        return OperationNames::GatedDeltaRule;
			case OperationType::ResidualOp:              return OperationNames::Residual;
			case OperationType::GatedResidualOp:         return OperationNames::GatedResidual;
			case OperationType::NgramEmbeddingOp:        return OperationNames::NgramEmbedding;
			case OperationType::PerLayerEmbeddingOp:     return OperationNames::PerLayerEmbedding;
			case OperationType::SoftmaxOp:               return OperationNames::Softmax;
			case OperationType::DropoutOp:               return OperationNames::Dropout;
			case OperationType::SamplingOp:              return OperationNames::Sampling;
			case OperationType::RouterOp:                return OperationNames::Router;
			case OperationType::MoeOp:                   return OperationNames::Moe;
			case OperationType::SharedExpertGateOp:      return OperationNames::SharedExpertGate;
			case OperationType::SoftmaxCrossEntropyOp:   return OperationNames::SoftmaxCrossEntropy;
			case OperationType::NextTokenLogProbabilityOp: return OperationNames::NextTokenLogProbability;
			default:
				throw std::runtime_error( "operationTypeToString: unrecognized OperationType" );
		}
	}
}