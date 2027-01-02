/**
 * @file Mila.ixx
 * @brief Mila public API umbrella module - the single supported entry point (import Mila;).
 *
 * SPDX-License-Identifier: MIT
 * Copyright (c) 2021..2026 Todd J. Thomson
 */

export module Mila;

import std;

// The export list below IS the public API spec: `import Mila;` is the single supported entry point,
// and the public surface is exactly what this umbrella re-exports.
//
// WHY THIS LIST IS BROAD (investigated 2026-07-19 -- do not "narrow" it without a full rebuild):
// under MSVC C++23 modules a type named in a public template's interface -- a member or a base, e.g.
// TensorBuffer inside Tensor<>, or OperationTraits/OperationType/Operation inside every component --
// must be VISIBLE in the consumer's TU at instantiation, not merely reachable. Dropping such a module
// from this list breaks every consumer that instantiates the template, even though no consumer ever
// names the type, so grepping for the symbol finds nothing. Modules exporting free functions have the
// same property: unqualified calls (e.g. getDeviceCount) resolve only through this re-export.
// Widening later is non-breaking; narrowing is breaking -- and how far it can narrow is bounded by
// the above, not by taste.

export import Mila.Version;

// ====================================================================
// Core
// ====================================================================
export import Core.FilePath;
export import Core.RandomGenerator;

// ====================================================================
// Logging
// ====================================================================
export import Logging.Logger;
export import Logging.LogLevel;
export import Logging.ConsoleSink;
export import Logging.FileSink;
export import Logging.NullSink;

// ====================================================================
// Compute - Base ( PUBLIC -- required visible for component instantiation )
// ====================================================================
// The old "make Operations internal only?" REVIEW is answered NO by the module rules: public
// component templates name these at instantiation (e.g. Linear<>'s
// `using OpType = OperationTraits<OperationType::LinearOp, ...>::type`, and every component derives
// from Operation<>). Under MSVC modules those names must be VISIBLE, not merely reachable, in any
// consumer TU that instantiates a component -- so they are public and must be re-exported.
export import Compute.OperationBase;
export import Compute.OperationType;

// ====================================================================
// Compute - Execution Context
// ====================================================================
export import Compute.Observation;
export import Compute.IExecutionContext;
export import Compute.PrefillKeyBounds;
export import Compute.RotaryPosition;
export import Compute.IDecodeRecording;
export import Compute.DispatchTime;
export import Compute.ExecutionContextFactory;

// ====================================================================
// Compute - Devices
// ====================================================================
export import Compute.Device;
export import Compute.DeviceId;
export import Compute.DeviceMemoryInfo;
export import Compute.PinnableHostMemoryInfo;
export import Compute.DeviceOutOfMemoryError;
export import Compute.DevicePerformance;
export import Compute.MemoryHold;
export import Compute.DeviceType;
export import Compute.DeviceTypeTraits;
export import Compute.DeviceTypeTraits.Cpu;
export import Compute.CpuDevice;
export import Compute.CpuDeviceRegistrar;
#ifdef MILA_HAS_CUDA
export import Compute.DeviceTypeTraits.Cuda;
export import Compute.CudaDevice;
export import Compute.CudaDeviceRegistrar;
#endif
#ifdef MILA_HAS_METAL
export import Compute.DeviceTypeTraits.Metal;
export import Compute.MetalDevice;
#endif

// ============================================================================
// Compute - Optimizers
// ============================================================================
export import Compute.OptimizerBase;

// ====================================================================
// Compute - Device Registry
// ====================================================================
// DeviceRegistryHelpers exports free functions (getDeviceCount / listDevicesByName / listDevicesByType /
// findDeviceByStableIdentity) that the test suite uses pervasively as CUDA-availability guards; unqualified calls
// resolve only if the module is re-exported here.
export import Compute.DeviceRegistry;
export import Compute.DeviceRegistryHelpers;

// A caller pricing a network supplies the device's allocation granularity and free memory in the
// BuildContext, since a prediction never reads the device it is bound to (Deployment.md section 4).
export import Compute.DeviceAllocation;
export import Compute.DeviceArena;

// ====================================================================
// Compute - Memory Resources
// ====================================================================
export import Compute.MemoryResource;
//export import Compute.MemoryResourceTracker;
export import Compute.CpuMemoryResource;
#ifdef MILA_HAS_CUDA
export import Compute.CudaDeviceMemoryResource;
export import Compute.CudaWeightStaging;
export import Compute.CudaManagedMemoryResource;
export import Compute.CudaPinnedMemoryResource;
#endif
#ifdef MILA_HAS_METAL
export import Compute.MetalMemoryResource;
#endif

// ====================================================================
// Compute - Operations Registry
// ====================================================================
// DEPRECATED: the runtime OperationRegistry (and OperationsRegistrar/Helpers) has been retired
// in favor of compile-time OperationTraits dispatch. The modules are kept on disk but removed
// from the build; they are no longer re-exported from the public umbrella.

// ====================================================================
// Compute - CUDA Operations ( internal )
// ====================================================================
//export import Compute.CudaEncoderOp;
//export import Compute.CudaGeluOp;
//export import Compute.CudaMHAOp;
//export import Compute.CudaLinearOp;
//export import Compute.CudaLayerNormOp;
//export import Compute.CudaResidualOp;
//export import Compute.CudaSoftmaxOp;

// ====================================================================
// Compute - Tensor Data Types
// ====================================================================
//export import Compute.CudaTensorDataType;
//export import Compute.CpuTensorDataTypeTraits;
// FUTURE: export import Compute.OpenCLTensorTraits;
// FUTURE: export import Compute.VulkanTensorTraits;

// ====================================================================
// Dnn - Core, Components, and Composite Components
// ====================================================================
export import Dnn.Component;
export import Dnn.ComponentType;
export import Dnn.ModelType;
export import Dnn.ComponentConfig;
export import Dnn.CompositeComponent;

// ============================================================================
// Dnn - Core Network
// ============================================================================
export import Dnn.Network;
export import Dnn.NetworkFactory;

// ============================================================================
// Dnn - Core Model
// ============================================================================
export import Dnn.Model;
export import Dnn.SequenceLogLikelihood;
export import Dnn.WeightQuantization;
export import Dnn.KvCacheCompression;
export import Dnn.ImageWeightsPlacement;
export import Dnn.DecodedImage;
export import Dnn.PreparedImage;
export import Dnn.PlacedImage;
export import Dnn.ImagePatches;
export import Dnn.ModelState;
export import Dnn.SavedPosition;
export import Dnn.PromptChunks;
export import Dnn.LanguageModelNetwork;
export import Dnn.ILanguageModel;
export import Dnn.LanguageModel;
export import Dnn.SamplingParams;
export import Dnn.GenerateParams;
export import Dnn.GenerateStatus;
export import Dnn.GenerateResult;
export import Dnn.GenerationPause;
export import Dnn.PromptPrefixReuse;
export import Dnn.RuntimeMode;

// ====================================================================
// Dnn - Tensors
// ====================================================================
export import Dnn.Tensor;
export import Dnn.ITensor;
// Dnn.TensorBuffer is PUBLIC: it is a member type of the Tensor<> template (Tensor::buffer_),
// so consumers instantiating Tensor need it visible under MSVC modules.
export import Dnn.TensorBuffer;
export import Dnn.TensorTypes;
export import Dnn.TensorDataType;
export import Dnn.TensorDataTypeTraits;
export import Dnn.TensorDataTypeMap;
export import Dnn.TensorHostTypeMap;

// ====================================================================
// Dnn - Tensor Operations
// ====================================================================
export import Dnn.TensorOps;

// ====================================================================
// Dnn - Components
// ====================================================================
export import Dnn.ActivationType;
export import Dnn.ApproximationMethod;
export import Dnn.ConnectionType;

export import Dnn.Components.MultiHeadAttention;
export import Dnn.Components.Gqa;
export import Dnn.Components.SharedKvAttention;
export import Dnn.Components.VisionRotaryLayout;
export import Dnn.Components.VisionAttentionConfig;
export import Compute.GqaWorkspace;
export import Dnn.Components.Lpe;
export import Dnn.Components.Rope;
export import Dnn.Components.RotaryLayout;
export import Dnn.Components.RopeFrequencyScaling;
export import Dnn.Components.Gelu;
export import Dnn.Components.Activation;
export import Dnn.Components.AttentionOutputGate;
export import Dnn.Components.QsaIndexer;
export import Dnn.Components.Swiglu;
export import Dnn.Components.LayerNorm;
export import Dnn.Components.RmsNorm;
export import Dnn.Components.EmbeddingTableResidency;
export import Dnn.Components.TokenEmbedding;
export import Dnn.Components.NgramEmbedding;
export import Dnn.Components.PerLayerEmbedding;

// Compute.OperationTraits is PUBLIC: component templates name it at instantiation (see the
// Compute - Base note) -- consumers instantiating any component need it visible.
export import Compute.OperationTraits;

// The quantization policies are PUBLIC for the same reason, and the rule is the one recorded
// when the export surface was frozen: a type in a public template's interface must be VISIBLE,
// not merely reachable, at instantiation. TWeightQuantization is Linear's third template
// parameter and TKvPolicy is GroupedQueryAttention's, so both policy families are part of a
// public interface.
//
// The omission was easy to miss because it fails asymmetrically: `Linear<Cuda, BF16>` compiles
// through this umbrella since a DEFAULT template argument only needs its type reachable, while
// `Linear<Cuda, BF16, PerChannelFp8<>>` -- the spelling the quantization design is documented in
// terms of -- did not, until these lines.
export import Dnn.Quantization.Weight.WeightQuantPolicy;
export import Dnn.Quantization.Weight.NoWeightQuant;
export import Dnn.Quantization.Weight.PerChannelFp8;
export import Dnn.Quantization.Weight.PerGroupInt4;
export import Dnn.Quantization.Weight.PerGroupInt6;
export import Dnn.Quantization.Weight.PerGroupInt8;
export import Dnn.Quantization.Weight.PerGroupFp4;
export import Dnn.Quantization.Weight.PerGroupCodebook2;
export import Dnn.Quantization.Weight.PerGroupCodebook3;
export import Dnn.Quantization.Weight.HasCodebookTable;
export import Dnn.Quantization.Weight.HasHighBitPlane;
export import Dnn.Quantization.Weight.HasFp4E2M1Codes;
export import Dnn.Quantization.Weight.HasInt4Codes;
export import Dnn.Quantization.Weight.HasInt6Codes;
export import Dnn.Quantization.Weight.HasInt8Codes;
export import Dnn.Quantization.KvCache.Policy;
export import Dnn.Quantization.KvCache.QuantPolicy;
export import Dnn.Quantization.KvCache.PerTokenKvFp8;
export import Dnn.Quantization.KvCache.SlidingWindowKvFp8;

// Same rule, one level up: a per-role PLAN is QwenAttentionBlock's third template argument
// and QwenTransformer's, so the plan concepts and the uniform lift are part of a public
// interface and must be VISIBLE at instantiation, not merely reachable.
export import Dnn.Quantization.Weight.PrecisionPlan;

export import Dnn.Components.Linear;

export import Dnn.Components.Residual;
export import Dnn.Components.GatedResidual;
export import Dnn.Components.CausalConv1d;
export import Dnn.Components.GatedDeltaRule;
export import Dnn.Components.Softmax;
// BACKLOG: export import Dnn.Components.SoftmaxCrossEntropy;

// ============================================================================
// Dnn - Composite Components
// ============================================================================
export import Dnn.Components.MLP;
export import Dnn.Components.GatedMLP;
export import Dnn.Components.Router;
export import Dnn.Components.SharedExpertGate;
export import Dnn.Components.MixtureOfExperts;
export import Dnn.Components.GptBlock;

// ============================================================================
// Networks - Open Source Transformer Networks
// ============================================================================
export import Dnn.Components.GptTransformer;
export import Dnn.Components.LlamaTransformer;
export import Dnn.Components.GemmaConfig;
export import Dnn.Components.GemmaFeedForward;
export import Dnn.Components.GemmaBlockWorkspace;
export import Dnn.Components.GemmaDenseFeedForward;
export import Dnn.Components.GemmaRoutedFeedForward;
export import Dnn.Components.GemmaFeedForwardTraits;
export import Dnn.Components.ITransformerBlock;
export import Dnn.Components.GemmaBlock;
export import Dnn.Components.GemmaDraftBlock;
export import Dnn.Components.GemmaDrafter;
export import Dnn.Components.GemmaImageEmbedderConfig;
export import Dnn.Components.GemmaMultimodalEmbedder;
export import Dnn.Components.GemmaImageEmbedder;
export import Dnn.Components.VisionTowerParts;
export import Dnn.Components.GemmaVisionTowerConfig;
export import Dnn.Components.GemmaVisionTowerWorkspace;
export import Dnn.Components.GemmaVisionLayer;
export import Dnn.Components.GemmaVisionPooler;
export import Dnn.Components.GemmaVisionTower;
export import Dnn.Components.GemmaTransformer;

export import Dnn.Components.QwenPrecisionPlan;
export import Dnn.Components.QwenFp4Codebook3PrecisionPlan;
export import Dnn.Components.QwenConfig;
export import Dnn.Components.QwenAttentionBlock;
export import Dnn.Components.QwenDeltaNetBlock;
export import Dnn.Components.QwenDeltaNetBlockWorkspace;
export import Dnn.Components.QwenTransformer;
export import Dnn.Components.Qwen4Config;
export import Dnn.Components.Qwen4FeedForward;
export import Dnn.Components.Qwen4BlockWorkspace;
export import Dnn.Components.Qwen4AttentionBlock;
export import Dnn.Components.Qwen4DeltaNetBlock;
export import Dnn.Components.Qwen4DraftHead;
export import Dnn.Components.Qwen4RotaryPositions;
export import Dnn.Components.Qwen4VisionTowerConfig;
export import Dnn.Components.Qwen4VisionTowerWorkspace;
export import Dnn.Components.Qwen4VisionLayer;
export import Dnn.Components.Qwen4VisionMerger;
export import Dnn.Components.Qwen4VisionTower;
export import Dnn.Components.Qwen4Transformer;

// ============================================================================
// Deployment - how a model runs on the hardware in front of it (Specifications/Deployment/Deployment.md)
// ============================================================================
// A request, the plans that answer it or the refusal that says why none does, and the one decision
// every family's planDeployment makes. The prefill chunk rule is the part of that decision a
// transformer's build executes.
export import Deployment.PrefillChunkRule;
export import Deployment.PrefillScoreRowsRule;
export import Deployment.DeviceReading;
export import Deployment.DeviceReadings;
export import Deployment.SpeculativeDecode;
export import Deployment.AllowedDevices;
export import Deployment.Request;
export import Deployment.Plan;
export import Deployment.PlanMerit;
export import Deployment.Plans;
export import Deployment.DeviceShortfall;
export import Deployment.Refusal;
export import Deployment.RefusedError;
export import Deployment.DeploymentPlanner;

// ============================================================================
// Models - Open Source Models
// ============================================================================
// The conversation a chat template renders, and the protocol interface each template implements.
export import Dnn.Models.Conversation.Role;
export import Dnn.Models.Conversation.ToolCall;
export import Dnn.Models.Conversation.ContentSource;
export import Dnn.Models.Conversation.ImageContent;
export import Dnn.Models.Conversation.Content;
export import Dnn.Models.Conversation.Turn;
export import Dnn.Models.Conversation.TemplateVariable;
export import Dnn.Models.Conversation.PromptOptions;
export import Dnn.Models.Conversation.PromptText;
export import Dnn.Models.Conversation.Prompt;
export import Dnn.Models.Conversation.Reply;
export import Dnn.Models.Conversation.ReplyGrammar;
export import Dnn.Models.Conversation.ReplyEvent;
export import Dnn.Models.Conversation.ReplyReader;
export import Dnn.Models.Conversation.Repetition;
export import Dnn.Models.Conversation.RepetitionWatch;
export import Dnn.Models.Conversation.CallCycle;
export import Dnn.Models.Conversation.ProtocolMarkers;
export import Dnn.Models.Conversation.Protocol;
export import Dnn.Models.Conversation.TemplateJson;
export import Dnn.Models.Conversation;

export import Dnn.Models.GptModel;

export import Dnn.Models.LlamaModel;
export import Dnn.Models.LlamaModelConfig;
export import Dnn.Models.LlamaChatProtocol;

export import Dnn.Models.GemmaModel;
export import Dnn.Models.GemmaModelConfig;
export import Dnn.Models.GemmaImagePreparation;
export import Dnn.Models.GemmaProtocol;
export import Dnn.Models.GemmaChatProtocol;

export import Dnn.Models.QwenModel;
export import Dnn.Models.QwenModelConfig;
export import Dnn.Models.Qwen4Model;
export import Dnn.Models.Qwen4ModelConfig;
export import Dnn.Models.Qwen4ImagePreparation;
export import Dnn.Models.Qwen4ChatProtocol;
export import Dnn.Models.QwenProtocol;
export import Dnn.Models.QwenChatProtocol;

// The architectures a manifest may name, each with its model type, tokenizer and chat templates (ModelHandle.md 3.3).
export import Dnn.Models.ArchitectureList;
export import Dnn.Models.GemmaArchitecture;
export import Dnn.Models.LlamaArchitecture;
export import Dnn.Models.QwenArchitecture;
export import Dnn.Models.Qwen4Architecture;
export import Dnn.Models.Architectures;
export import Dnn.Models.ChatProtocolForArchitecture;

// An installed model by its store name, and the family switch that plans it (Deployment.md 8.1).
export import Deployment.InstalledModel;
export import Deployment.InstalledModelPlanner;

// An opened model, whatever its family (ModelHandle.md), and why a name would not open.
export import Deployment.OpenRefusal;
export import Deployment.OpenRefusedError;
export import Deployment.ModelHandle;

// A published model planned on this computer before it is installed, and all of them ranked (AssistantOnboarding.md).
export import Deployment.PublishedModelFit;

// The KV cache and draft model a model runs with when the person names none (Deployment.md 12.11, 2.1).
export import Deployment.ChosenDeployment;
export import Deployment.Preferences;
export import Deployment.DeploymentChoice;

// ============================================================================
// Dnn - Optimizers
// ============================================================================
export import Dnn.Optimizers.AdamW;
export import Dnn.Optimizers.AdamWConfig;

// ============================================================================
// Dnn - LossFunctions
// ============================================================================
//export import Dnn.Loss;

// ============================================================================
// Dnn - Data
// ============================================================================
export import Data.DataLoader;
export import Data.TextSegment;
export import Data.Tokenizer;
export import Data.TokenizerType;

// ============================================================================
// Serialization
// ============================================================================
export import Serialization.Mode;
export import Serialization.OpenMode;
export import Serialization.Metadata;
export import Serialization.ModelArchive;
// Component::loadParameter takes an ITensorBlob, so this module's types are part of the
// public API whether or not they were exported. Without this, a consumer can call nothing
// that names one and cannot override loadParameter at all.
export import Serialization.Tensor;
export import Serialization.ArchiveSerializer;
export import Serialization.ZipSerializer;
export import Serialization.SafeTensors;
export import Serialization.TensorSavePass;
export import Serialization.MappedFilePrefetch;
export import Serialization.ParallelFileReader;
export import Serialization.WeightsMetadata;
export import Serialization.WeightsReader;
export import Serialization.PackageFiles;

// ============================================================================
// Distribution - the store, pull, and HuggingFace itself, none of which move bytes
// ============================================================================
export import Distribution.Sha256;
export import Distribution.Environment;
export import Distribution.MilaFolder;
export import Distribution.ModelCoordinate;
export import Distribution.ModelFile;
export import Distribution.ModelCapabilities;
export import Distribution.SamplingRecommendation;
export import Distribution.ModelManifest;
export import Distribution.PackageValidation;
export import Distribution.PackageRequest;
export import Distribution.ModelPackage;
export import Distribution.FetchOutcome;
export import Distribution.FetchReport;
export import Distribution.ModelRecord;
export import Distribution.FamilySampling;
export import Distribution.StoredModel;
export import Distribution.RemovalReport;
export import Distribution.StoreUsage;
export import Distribution.InstallOptions;
export import Distribution.CleanOptions;
export import Distribution.TransferInProgressError;
export import Distribution.ModelStore;
export import Distribution.HubModel;
export import Distribution.HubTag;
export import Distribution.ModelHub;
export import Distribution.InstallableBuild;
export import Distribution.PublishedModel;
export import Distribution.LocalDirectoryHub;
export import Distribution.ModelResolver;
export import Distribution.HuggingFaceHub;

// ============================================================================
// Networking - the outbound HTTP client and its transports (Networking/Network.md)
// ============================================================================
export import Networking.HttpHeader;
export import Networking.HttpFetch;
export import Networking.HttpResponse;
export import Networking.HttpTransport;
export import Networking.HttpStatus;
export import Networking.HttpRequest;
export import Networking.HttpResult;
export import Networking.HttpClient;
export import Networking.HttpReplyReader;
export import Networking.PublicAddress;

// The transport, chosen by CMake among three source files: libcurl's and a Mac's re-export their
// transports with it, the null backend re-exports nothing. Selecting it here would take an #ifdef,
// which would make this module's exported interface -- and its BMI -- depend on a preprocessor
// define rather than on the build configuration.
export import Networking.HttpTransportBackend;

// ============================================================================
// Data - Core
// ============================================================================

// Data - Tokenizers
export import Data.CharTokenizer;
export import Data.CharTrainer;
export import Data.CharVocabulary;
export import Data.CharVocabularyConfig;
export import Data.SpecialTokens;
export import Data.UnicodeClass;

export import Data.BpeVocabulary;
export import Data.BpeVocabularyConfig;
export import Data.BpeTokenizer;
export import Data.BpeTrainer;
export import Data.BpePreTokenizationMode;
export import Data.BpePreTokenizer;

// ============================================================================
// Data - Datasets
// ============================================================================
export import Data.TokenSequenceLoader;

// ============================================================================
// Agents - a model at work in a program (Direction.md 3.2, ToolCalling.md)
// ============================================================================
export import Agents.ImageDetails;
export import Agents.ImageDecoder;
export import Agents.ToolNeeds;
export import Agents.ResultOrigin;
export import Agents.ToolResult;
export import Agents.ExposureSource;
export import Agents.FolderAccess;
export import Agents.GrantFolder;
export import Agents.FolderEntry;
export import Agents.GrantPathForm;
export import Agents.GrantPath;
export import Agents.GrantFile;
export import Agents.GrantRefusal;
export import Agents.ProgramRequest;
export import Agents.ProgramResult;
export import Agents.ProgramFolders;
export import Agents.ContainedRun;
export import Agents.ProgramContainer;
export import Agents.MxcProgramContainer;
export import Agents.ResultRoom;
export import Agents.ToolGrant;
export import Agents.Tool;
export import Agents.FileTools;
export import Agents.HtmlText;
export import Agents.WebPageReader;
export import Agents.ToolQuestion;
export import Agents.ToolAnswer;
export import Agents.ToolPermission;
export import Agents.ArgumentCondition;
export import Agents.ToolRule;
export import Agents.ToolRules;
export import Agents.ToolDecision;
export import Agents.ToolOutcome;
export import Agents.ArgumentSchema;
export import Agents.ToolGate;
export import Agents.AgentEvent;
export import Agents.AgentLimits;
export import Agents.RepetitionGuard;
export import Agents.CompactionOutcome;
export import Agents.CompactionPolicy;
export import Agents.Response;
export import Agents.SamplingOverride;
export import Agents.Session;
export import Agents.TurnPriority;
export import Agents.SharedModel;
export import Agents.Agent;

/**
 * @brief Mila main API namespace.
 */
namespace Mila
{
    namespace detail
    {
        std::shared_ptr<Logging::Logger> g_defaultLogger;
    }

    /**
     * @brief Chooses where Mila's log goes, and the seed of its random numbers.
     *
     * A program that never calls it runs the same: nothing is logged, the seed is
     * random, and the devices are found when they are first needed. With no sink
     * given a NullSink is used, which logs nothing either.
     *
     * @param randomSeed  Random seed for reproducibility. 0 = non-deterministic.
     * @param sink        Logging sink to register. nullptr = NullSink (silent).
     * @return True if initialization succeeded, false otherwise.
     * @throws            Any exception thrown during initialization is propagated
     *                    to the caller; the application is responsible for handling it.
     *
     * @code
     * // Silent -- appropriate default for apps linking Mila as a library
     * Mila::initialize();
     *
     * // Development / CLI tool -- opt in to Info-level console output
     * auto sink = std::make_shared<Mila::Logging::ConsoleSink>( Logging::LogLevel::Info );
     * Mila::initialize( 0, sink );
     *
     * // FastAPI server -- structured file logging at Warning+
     * auto sink = std::make_shared<Mila::Logging::FileSink>( "mila.log", Logging::LogLevel::Warning );
     * Mila::initialize( 0, sink );
     * @endcode
     */
    export bool initialize(
        unsigned int randomSeed = 0,
        std::shared_ptr<Logging::Logger> sink = nullptr )
    {
        if ( sink )
        {
            detail::g_defaultLogger = std::move( sink );
        }
        else
        {
            detail::g_defaultLogger = std::make_shared<Logging::NullSink>();
        }

        Logging::Logger::setDefaultLogger( detail::g_defaultLogger.get() );

        Core::RandomGenerator::getInstance().setSeed( randomSeed );

        if ( randomSeed != 0 )
        {
            auto message = std::format( "Initialized random generator with seed: {}", randomSeed );
            Logging::Logger::info( message );
        }
        else
        {
            Logging::Logger::info( "Initialized random generator with non-deterministic seed." );
        }

        return true;
    }

    /**
     * @brief Releases the sink initialize() registered. Nothing is logged after it.
     *
     * @throws Any exception thrown during shutdown is propagated to the caller.
     */
    export void shutdown()
    {
        Logging::Logger::info( "Shutting down Mila framework." );

        detail::g_defaultLogger.reset();
        Logging::Logger::setDefaultLogger( nullptr );
    }
}
