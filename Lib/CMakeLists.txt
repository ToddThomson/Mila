# CMake configuration for the Mila library

set(CMAKE_CXX_SCAN_FOR_MODULES ON)

# Sources are added below via target_sources, partitioned by category and guarded
# by backend. CUDA kernel .cu (compiled, never shipped) and .cuh/.h (shipped
# declarations) live in the if(MILA_HAS_CUDA) block, so a CPU-only configure no
# longer drags in CUDA sources.
add_library( Mila STATIC )

# `import std;` is served by Mila's own module library, linked PUBLIC so every target that links Mila can import
# it too. A consumer that adds Mila through FetchContent needs no `import std` setting of its own.
include("${PROJECT_SOURCE_DIR}/cmake/StdModule.cmake")
mila_add_std_module_library( MilaStd )
target_link_libraries( Mila PUBLIC MilaStd )

# CUDA architectures the Mila library target is compiled for. The default is a
# portable fat binary spanning every supported arch, so a find_package consumer's
# Mila.lib runs on any of them. This is a target property, so it overrides any global
# CMAKE_CUDA_ARCHITECTURES -- which is why the library always builds the whole list
# regardless of a caller's -DCMAKE_CUDA_ARCHITECTURES. A local build that targets one
# known GPU (the devcontainer/WSL convenience path, or any single-card dev build) can
# pin a single arch for a much faster build via -DMILA_LIBRARY_CUDA_ARCHITECTURES=89.
# Opt-in: the default is unchanged, so releases and packaged consumers stay portable.
#
# SM 8.0 (Ampere) is the floor, and it is drawn by the kernels rather than chosen: the FP4
# GEMM gates on major >= 8 (CudaLinearOp.ixx:661) and both GQA flash prefill paths throw
# below it (Gqa.Flash.Fa2.cu, Gqa.Flash.Packed.cu). Every bound model uses GQA, so
# sm_75 codegen was a compile pass for hardware the runtime refuses at runtime. This list
# is the supported set, and the published wheels and images carry the same one -- keep it in
# step with x64-wheel, linux-wheel and ARCHITECTURES in Publishing/dockerhub/publish-image.sh.
#
# 120 is Blackwell consumer (RTX 50-series). It is listed so those cards get native
# cubin rather than a PTX JIT from 90 at first launch; nothing in Mila uses sm_120
# instructions yet. Each added arch costs .cu compile time, so pin a single arch when
# iterating on one card.
set(MILA_LIBRARY_CUDA_ARCHITECTURES "80;86;89;90;120" CACHE STRING
    "CUDA architectures for the Mila library target (default: portable fat binary)")

set_target_properties( Mila PROPERTIES
	CXX_STANDARD 23
	CXX_STANDARD_REQUIRED ON
	CXX_EXTENSIONS OFF
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
    CUDA_SEPARABLE_COMPILATION ON
    # Mila uses relocatable device code (separable compilation above), so each .cu
    # leaves device symbols that need a device-link step to emit the
    # __cudaRegisterLinkedBinary stubs. For a STATIC library CMake defers that to
    # the final executable -- fine for in-tree samples, but a find_package consumer
    # linking Mila.lib into a plain C++ executable never device-links and fails with
    # unresolved __cudaRegisterLinkedBinary_*. Resolving device symbols here runs the
    # device link when Mila.lib is created, making the shipped archive self-contained.
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    CUDA_ARCHITECTURES "${MILA_LIBRARY_CUDA_ARCHITECTURES}"

    # The MilaPy binding is a SHARED object, and on Linux a shared object may contain only
    # position-independent code. A non-PIC static Mila library (the default) makes the
    # pybind11 module link fail: "relocation R_X86_64_PC32 against symbol ... can not be
    # used when making a shared object; recompile with -fPIC". MSVC has no PIC/non-PIC
    # distinction, so this never surfaces on Windows. PIC static code also links cleanly
    # into the Chat/sample executables, so enable it unconditionally.
    POSITION_INDEPENDENT_CODE ON
)

# C++23 is selected via the CXX_STANDARD properties above and forced per-compiler
# below (-std=c++23 / /std:c++latest) for Mila's OWN compile.
#
# find_package consumers are a separate case: they compile Mila's installed module
# units in a synthetic target derived from the imported Mila target, and that
# target takes its C++ standard ONLY from INTERFACE_COMPILE_FEATURES. CXX_STANDARD
# is a target property, not a usage requirement, so it is not exported -- without
# the line below the consumer's generate step fails with "no C++ standard found".
# Declared INTERFACE-only so it never affects Mila's own compile, and guarded
# because CMake rejects cxx_std_23 when a newer compiler's feature table lags
# (e.g. Clang 21.x); there we fall back to the cxx_std_20 the module support needs.
if(cxx_std_23 IN_LIST CMAKE_CXX_COMPILE_FEATURES)
    target_compile_features(Mila INTERFACE cxx_std_23)
else()
    target_compile_features(Mila INTERFACE cxx_std_20)
endif()

#find_package(miniz REQUIRED)  
#find_package(nlohmann_json REQUIRED)

target_include_directories( Mila
    PRIVATE
        ${miniz_SOURCE_DIR}
        #${sentencepiece_SOURCE_DIR}/src
        )

# Kernel headers and the vendored nlohmann header are pulled by file-relative quoted
# includes (#include "Kernels/Foo.cuh", "../../Deps/nlohmann/json.hpp"), which resolve
# relative to the including .ixx. A subproject consumer compiles the module units in
# place against this source tree, so those relative includes resolve unchanged.
target_include_directories( Mila
    INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/Src>
)

if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
  target_compile_options(Mila PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:/std:c++latest /permissive- /Zc:preprocessor /W4>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>
  )

elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  target_compile_options(Mila PRIVATE 
    $<$<COMPILE_LANGUAGE:CXX>:-fmodules-ts -std=c++23>
  )
elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  target_compile_options(Mila PRIVATE 
    $<$<COMPILE_LANGUAGE:CXX>:-std=c++23 -fno-implicit-modules -fno-implicit-module-maps>
  )
  # The scanner must be the compiler's own version: a scanner of another major reads the module
  # dependencies with different rules, so its versioned name is tried before the unversioned one.
  string(REGEX MATCH "^[0-9]+" _mila_clang_major "${CMAKE_CXX_COMPILER_VERSION}")
  find_program(MILA_CLANG_SCAN_DEPS
    NAMES clang-scan-deps-${_mila_clang_major} clang-scan-deps
    REQUIRED)
  set(CMAKE_CXX_COMPILER_CLANG_SCAN_DEPS "${MILA_CLANG_SCAN_DEPS}")
  # nvcc's host compiler for the (module-free) .cu files. Only default it to the
  # C++ compiler when the caller hasn't chosen one -- the Linux presets and CI set
  # gcc-15 (nvcc 13's max supported host), and overriding that here produces a
  # second, conflicting -ccbin ("incompatible redefinition for option
  # 'compiler-bindir'" on every .cu). Setting CMAKE_CUDA_HOST_COMPILER is
  # sufficient; CMake emits the -ccbin itself, so no manual flag append.
  if(NOT CMAKE_CUDA_HOST_COMPILER)
    set(CMAKE_CUDA_HOST_COMPILER "${CMAKE_CXX_COMPILER}")
  endif()
endif()

# Emit device-side line info under RelWithDebInfo so Nsight Compute/Systems can
# correlate optimized SASS back to source. -lineinfo keeps full device
# optimization, unlike the -G device-debug flag used by the Debug build.
target_compile_options( Mila PRIVATE
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:RelWithDebInfo>>:-lineinfo>
)

if(MILA_ENABLE_OPENMP)
  find_package(OpenMP REQUIRED)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    target_compile_options(Mila PRIVATE 
      $<$<COMPILE_LANGUAGE:CXX>:-openmp:llvm -DUSE_OMP>
    )
    target_link_options(Mila PRIVATE -openmp:llvm)
  else()
    target_compile_options(Mila PRIVATE 
      $<$<COMPILE_LANGUAGE:CXX>:${OpenMP_CXX_FLAGS}>
    )
    target_link_libraries(Mila PRIVATE OpenMP::OpenMP_CXX)
  endif()
endif()

# =============================================================================
# Mila Core Modules
# =============================================================================

target_sources( Mila
PUBLIC
    FILE_SET module_files
       TYPE CXX_MODULES FILES
        #---------------------------------------------------------------
        # Version and Mila 
        #---------------------------------------------------------------
        "Src/Version.ixx"
        "Src/Mila.ixx"

        #----------------------------------------------------------------------
        # Core
        #----------------------------------------------------------------------
        "Src/Dnn/Core/Components/Component.ixx"
        "Src/Dnn/Core/Components/ComponentType.ixx"
        "Src/Dnn/Core/Models/ModelType.ixx"
        "Src/Dnn/Core/Components/CompositeComponent.ixx"
        "Src/Dnn/Core/Components/ComponentConfig.ixx"
        "Src/Dnn/Core/Components/ComponentFactory.ixx"

        #---------------------------------------------------------------
        # Top-level Utilities
        #---------------------------------------------------------------
        "Src/Logging/Logger.ixx"
        "Src/Logging/LogLevel.ixx"
        "Src/Logging/ConsoleSink.ixx"
        #"Src/Utils/TrainingLogger.ixx"
        "Src/Utils/FilePath.ixx"
        "Src/Utils/RandomGenerator.ixx"
        "Src/Utils/json.ixx"

        #---------------------------------------------------------------
        # Dnn / Tensors (top-level)
        #---------------------------------------------------------------
        "Src/Dnn/Tensors/Tensor.ixx"
        "Src/Dnn/Tensors/TensorBuffer.ixx"
        "Src/Dnn/Tensors/ITensor.ixx"
        "Src/Dnn/Tensors/Tensor.Partitioning.ixx"
        "Src/Dnn/Tensors/Tensor.Types.ixx"

        "Src/Dnn/Tensors/TensorDataType.ixx"
        "Src/Dnn/Tensors/Tensor.Serialization.ixx"

        "Src/Dnn/Tensors/TensorDataTypeMap.ixx"
        "Src/Dnn/Tensors/TensorDataTypeTraits.ixx"
        "Src/Dnn/Tensors/TensorHostTypeMap.ixx"

        # Dnn / Tensors / Operations
        "Src/Dnn/Tensors/Operations/TensorOps.ixx"
        "Src/Dnn/Tensors/Operations/TensorOps-Base.ixx"
        "Src/Dnn/Tensors/Operations/TensorOps.Traits.ixx"
        "Src/Dnn/Tensors/Operations/TensorOps.Math.ixx"
        "Src/Dnn/Tensors/Operations/TensorOps.Fill.ixx"
        "Src/Dnn/Tensors/Operations/TensorOps.Transfer.ixx"

        # Dnn /Tensors / Debug Helpers
        "Src/Dnn/Tensors/Tensor.Helpers.ixx"
                
        #---------------------------------------------------------------
        # Dnn / Components
        #---------------------------------------------------------------
        
        # Components - Activations
        "Src/Dnn/Components/Activations/ActivationType.ixx"
        "Src/Dnn/Components/Activations/Gelu/Gelu.ixx"
        "Src/Dnn/Components/Activations/Gelu/Gelu.Config.ixx"
        
        # Unified elementwise activation (added alongside Gelu; folds it in later -- FfnAndMoE.md s5)
        "Src/Dnn/Components/Activations/Activation/Activation.ixx"
        "Src/Dnn/Components/Activations/Activation/Activation.Config.ixx"
        
        # Components - Connections
        "Src/Dnn/Components/Connections/ConnectionType.ixx"
        "Src/Dnn/Components/Connections/Residual.ixx"
        "Src/Dnn/Components/Connections/ResidualConfig.ixx"
        "Src/Dnn/Components/Connections/GatedResidual.Config.ixx"
        "Src/Dnn/Components/Connections/GatedResidual.ixx"

        # Components - Convolutions
        "Src/Dnn/Components/Convolutions/CausalConv1d.Config.ixx"
        "Src/Dnn/Components/Convolutions/CausalConv1d.ixx"

        # Components - MixtureOfExperts
        "Src/Dnn/Components/MixtureOfExperts/Router.Config.ixx"
        "Src/Dnn/Components/MixtureOfExperts/Router.ixx"
        "Src/Dnn/Components/MixtureOfExperts/SharedExpertGate.Config.ixx"
        "Src/Dnn/Components/MixtureOfExperts/SharedExpertGate.ixx"
        "Src/Dnn/Components/MixtureOfExperts/MixtureOfExperts.Config.ixx"
        "Src/Dnn/Components/MixtureOfExperts/MixtureOfExperts.ixx"

        # Components - DeltaNet
        "Src/Dnn/Components/DeltaNet/GatedDeltaRule.Config.ixx"
        "Src/Dnn/Components/DeltaNet/GatedDeltaRule.ixx"

        # Components - Embeddings
        "Src/Dnn/Components/Embeddings/EmbeddingTableResidency.ixx"
        "Src/Dnn/Components/Embeddings/TokenEmbedding.ixx"
        "Src/Dnn/Components/Embeddings/TokenEmbedding.Config.ixx"
        "Src/Dnn/Components/Embeddings/NgramEmbedding.ixx"
        "Src/Dnn/Components/Embeddings/NgramEmbedding.Config.ixx"
        "Src/Dnn/Components/Embeddings/PerLayerEmbedding.ixx"
        "Src/Dnn/Components/Embeddings/PerLayerEmbedding.Config.ixx"

        # Components - Positional Encodings
        "Src/Dnn/Components/Encodings/Lpe/Lpe.ixx"
        "Src/Dnn/Components/Encodings/Lpe/Lpe.Config.ixx"
        "Src/Dnn/Components/Encodings/Rope/Rope.ixx"
        "Src/Dnn/Components/Encodings/Rope/Rope.Config.ixx"
        "Src/Dnn/Components/Encodings/Rope/Rope.RotaryLayout.ixx"
        "Src/Dnn/Components/Encodings/Rope/Rope.FrequencyScaling.ixx"

        # Components - Attention
        "Src/Dnn/Components/Attention/MHA/MultiHeadAttention.ixx"
        "Src/Dnn/Components/Attention/MHA/MultiHeadAttention.Config.ixx"
        
        "Src/Dnn/Components/Linear/Linear.ixx"
        "Src/Dnn/Components/Linear/LinearConfig.ixx"

        # Components - Normalization / Losses / Regularization / Composites
        "Src/Dnn/Components/Normalization/LayerNorm/LayerNorm.ixx"
        "Src/Dnn/Components/Normalization/LayerNorm/LayerNorm.Config.ixx"
        "Src/Dnn/Components/Normalization/RmsNorm/RmsNorm.ixx"
        "Src/Dnn/Components/Normalization/RmsNorm/RmsNorm.Config.ixx"
        "Src/Dnn/Components/Normalization/Softmax.ixx"
        "Src/Dnn/Components/Normalization/SoftmaxConfig.ixx"
        
        "Src/Dnn/Components/Losses/SoftmaxCrossEntropy.ixx"
        "Src/Dnn/Components/Losses/CrossEntropyConfig.ixx"
        
        # Dropout parked at Dev/Components/Regularization/ pending Alpha.8 re-authoring (see BACKLOG).

        "Src/Dnn/Components/FFN/MLP/MLP.ixx"
        "Src/Dnn/Components/FFN/MLP/MLP.Config.ixx"
        "Src/Dnn/Components/FFN/Swiglu/Swiglu.ixx"
        "Src/Dnn/Components/FFN/Swiglu/Swiglu.Config.ixx"
        "Src/Dnn/Components/FFN/GatedMLP/GatedMLP.ixx"
        "Src/Dnn/Components/FFN/GatedMLP/GatedMLP.Config.ixx"
        "Src/Dnn/Components/Transformers/Gpt/GptBlock.ixx"
        "Src/Dnn/Components/Transformers/Gpt/GptBlock.Config.ixx"

        #---------------------------------------------------------------
        # Dnn / Compute (core)
        #---------------------------------------------------------------
        "Src/Dnn/Compute/Devices/Device.ixx"
        "Src/Dnn/Compute/Devices/DeviceAllocation.ixx"
        "Src/Dnn/Compute/Devices/DeviceArena.ixx"
        "Src/Dnn/Compute/Devices/DeviceType.ixx"
        "Src/Dnn/Compute/Devices/DeviceId.ixx"
        "Src/Dnn/Compute/Devices/DeviceMemoryInfo.ixx"
        "Src/Dnn/Compute/Devices/PinnableHostMemoryInfo.ixx"
        "Src/Dnn/Compute/Devices/DeviceOutOfMemoryError.ixx"
        "Src/Dnn/Compute/Devices/DevicePerformance.ixx"
        "Src/Dnn/Compute/Devices/MemoryHold.ixx"

        "Src/Dnn/Compute/ExecutionContext/ExecutionContext.Traits.ixx"
        "Src/Dnn/Compute/Observation.ixx"
        "Src/Dnn/Compute/ExecutionContext/ExecutionContext.ixx"
        "Src/Dnn/Compute/ExecutionContext/IExecutionContext.ixx"
        "Src/Dnn/Compute/ExecutionContext/PrefillKeyBounds.ixx"
        "Src/Dnn/Compute/ExecutionContext/RotaryPosition.ixx"
        "Src/Dnn/Compute/ExecutionContext/IDecodeRecording.ixx"
        "Src/Dnn/Compute/ExecutionContext/DispatchTime.ixx"
        "Src/Dnn/Compute/ExecutionContext/ExecutionContextFactory.ixx"

        
        "Src/Dnn/Compute/Devices/DeviceTypeTraits.ixx"
        

        # Dnn / Compute / Memory Resources
        "Src/Dnn/Compute/Memory/MemoryResource.ixx"
        "Src/Dnn/Compute/Memory/MemoryResourceTraits.ixx"
        "Src/Dnn/Compute/Memory/MemoryResourceProperties.ixx"
        "Src/Dnn/Compute/Memory/MemoryResourceTracker.ixx"

        #----------------------------------------------------------------------
        # Dnn / Compute / Optimizers
        #----------------------------------------------------------------------
        "Src/Dnn/Core/Training/OptimizerBase.ixx"

        #---------------------------------------------------------------
        # Dnn / Compute / Operations
        #---------------------------------------------------------------
        "Src/Dnn/Compute/Operations/OperationBase.ixx"
        "Src/Dnn/Compute/Operations/OperationType.ixx"
        "Src/Dnn/Compute/Operations/OperationTraits.ixx"
        "Src/Dnn/Compute/Operations/OperationTraits.Template.ixx"
        
        #---------------------------------------------------------------
        # Dnn / Compute / Devices (general)
        #---------------------------------------------------------------
        "Src/Dnn/Compute/Registry/DeviceRegistrar.ixx"
        "Src/Dnn/Compute/Registry/DeviceRegistry.ixx"
        "Src/Dnn/Compute/Registry/DeviceRegistry.ConstructionKey.ixx"
        "Src/Dnn/Compute/Registry/DeviceRegistryHelpers.ixx"
        
        #----------------------------------------------------------------------
        # Dnn / Data
        #----------------------------------------------------------------------
        "Src/Data/Loaders/DataLoader.ixx"
        "Src/Data/Loaders/TokenSequenceLoader.ixx"
        "Src/Data/Loaders/TokenSequenceLoader.Config.ixx"

        #---------------------------------------------------------------
        # Dnn / Serialization
        #---------------------------------------------------------------
        "Src/Dnn/Serialization/SerializationMode.ixx"
        "Src/Dnn/Serialization/OpenMode.ixx"
        "Src/Dnn/Serialization/ModelArchive.ixx"
        "Src/Dnn/Serialization/ArchiveSerializer.ixx"
        "Src/Dnn/Serialization/ZipSerializer.ixx"

        #---------------------------------------------------------------
        # Dnn / Visualization (FUTURE: moved to Dev/Visualization; see BACKLOG)
        #---------------------------------------------------------------
        #"Src/Dnn/Visualization/Components/Block.Visualizer.ixx"
        #"Src/Dnn/Visualization/Core/ComponentVisualizer.ixx"
        #"Src/Dnn/Visualization/Components/LayerNorm.Visualizer.ixx"
        #"Src/Dnn/Visualization/Core/VisualizerContext.ixx"
        #"Src/Dnn/Visualization/Rendering/FrameBuffer.ixx"
        #"Src/Dnn/Visualization/Rendering/ColorLUT.ixx"
        #"Src/Dnn/Visualization/Rendering/HeatMapRenderer.ixx"
        #"Src/Dnn/Visualization/Components/Block.Visualizer.ixx"
        #"Src/Dnn/Visualization/Components/MLP.Visualizer.ixx"
        
        #----------------------------------------------------------------------
        # Dnn / Compute / Operation Registry Helpers
        #----------------------------------------------------------------------
        "Src/Dnn/Optimizers/AdamW.ixx"
        "Src/Dnn/Optimizers/AdamWConfig.ixx"

        #----------------------------------------------------------------------
        # Network
        #----------------------------------------------------------------------
        "Src/Dnn/Core/Models/Network.ixx"
        "Src/Dnn/Core/Models/NetworkFactory.ixx"

        #----------------------------------------------------------------------
        # Dnn / Modeling 
        # NOTE: Modeling has been changed to Training. A Training loop abstraction
        # will be a future addition to Mila. Moved to Dev/Training for now.
        #----------------------------------------------------------------------
        #"Src/Dnn/Modeling/Model.ixx"
        #"Src/Dnn/Modeling/ModelConfig.ixx"
        #"Src/Dnn/Modeling/ModelMetadata.ixx"
        #
        #"Src/Dnn/Modeling/Checkpoints/CheckpointManager.ixx"
        #"Src/Dnn/Modeling/Checkpoints/CheckpointMetaData.ixx"
        
        #"Src/Dnn/Modeling/TrainingHistory.ixx"
        #"Src/Dnn/Modeling/ModelExporter.ixx"

        #----------------------------------------------------------------------
        # Dnn / Inference
        #----------------------------------------------------------------------
        #"Src/Dnn/Inference/InferenceEngine.ixx"
        
        #----------------------------------------------------------------------
        # Dnn / Extensibility
        #----------------------------------------------------------------------
        #"Src/Dnn/Extensibility/PluginManager.ixx"
        #"Src/Dnn/Extensibility/IModulePlugin.ixx"
        #"Src/Dnn/Extensibility/PluginInfo.ixx"
        
        "Src/Dnn/Components/MilaComponents.ixx"
        "Src/Dnn/Core/Training/Loss.ixx"
        "Src/Dnn/Serialization/SerializationMetadata.ixx"
        
        "Src/Dnn/Tensors/Operations/TensorOps.Zero.ixx"

        "Src/Dnn/Core/Components/Component.BuildContext.ixx"
        "Src/Dnn/Core/Training/LearningRateScheduler.ixx"
        
        "Src/Dnn/Components/Activations/ApproximationMethod.ixx"
        "Src/Dnn/Components/Transformers/Gpt/Gpt.Presets.ixx"
        "Src/Dnn/Components/Attention/AttentionType.ixx"
        "Src/Dnn/Components/Normalization/NormType.ixx"
        "Src/Dnn/Components/Encodings/EncodingType.ixx"
        
        "Src/Dnn/Components/Transformers/ITransformerBlock.ixx"

        "Src/Dnn/Components/Transformers/Gpt/GptTransformer.ixx"
        
        "Src/Dnn/Components/Transformers/Gpt/Gpt.Config.ixx"
        "Src/Dnn/Components/Transformers/LlaMa/Llama.ixx"
        "Src/Dnn/Components/Transformers/LlaMa/Llama.Config.ixx"
        
        "Src/Dnn/Components/Transformers/LlaMa/Llama.Presets.ixx"


        "Src/Dnn/Components/Transformers/Vision/VisionTowerParts.ixx"

        "Src/Dnn/Components/Transformers/Gemma/Gemma.Config.ixx"
        "Src/Dnn/Components/Transformers/Gemma/Gemma.FeedForward.ixx"
        "Src/Dnn/Components/Transformers/Gemma/Gemma.Block.Workspace.ixx"
        "Src/Dnn/Components/Transformers/Gemma/Gemma.DenseFeedForward.ixx"
        "Src/Dnn/Components/Transformers/Gemma/Gemma.RoutedFeedForward.ixx"
        "Src/Dnn/Components/Transformers/Gemma/Gemma.FeedForward.Traits.ixx"
        "Src/Dnn/Components/Transformers/Gemma/Gemma.Block.ixx"
        "Src/Dnn/Components/Transformers/Gemma/Gemma.DraftBlock.ixx"
        "Src/Dnn/Components/Transformers/Gemma/Gemma.Drafter.ixx"
        "Src/Dnn/Components/Transformers/Gemma/Gemma.ImageEmbedder.Config.ixx"
        "Src/Dnn/Components/Transformers/Gemma/Gemma.MultimodalEmbedder.ixx"
        "Src/Dnn/Components/Transformers/Gemma/Gemma.ImageEmbedder.ixx"
        "Src/Dnn/Components/Transformers/Gemma/Gemma.VisionTower.Config.ixx"
        "Src/Dnn/Components/Transformers/Gemma/Gemma.VisionTower.Workspace.ixx"
        "Src/Dnn/Components/Transformers/Gemma/Gemma.VisionLayer.ixx"
        "Src/Dnn/Components/Transformers/Gemma/Gemma.VisionPooler.ixx"
        "Src/Dnn/Components/Transformers/Gemma/Gemma.VisionTower.ixx"
        "Src/Dnn/Components/Transformers/Gemma/Gemma.ixx"

        "Src/Dnn/Components/Transformers/Qwen/Qwen.PrecisionPlan.ixx"
        "Src/Dnn/Components/Transformers/Qwen/Qwen.Fp4Codebook3PrecisionPlan.ixx"
        "Src/Dnn/Components/Transformers/Qwen/Qwen.Config.ixx"
        "Src/Dnn/Components/Transformers/Qwen/Qwen.AttentionBlock.ixx"
        "Src/Dnn/Components/Transformers/Qwen/Qwen.DeltaNetBlock.ixx"
        "Src/Dnn/Components/Transformers/Qwen/Qwen.DeltaNetBlock.Workspace.ixx"
        "Src/Dnn/Components/Transformers/Qwen/Qwen.ixx"
        "Src/Dnn/Components/Transformers/Qwen4/Qwen4.Config.ixx"
        "Src/Dnn/Components/Transformers/Qwen4/Qwen4.FeedForward.ixx"
        "Src/Dnn/Components/Transformers/Qwen4/Qwen4.Block.Workspace.ixx"
        "Src/Dnn/Components/Transformers/Qwen4/Qwen4.AttentionBlock.ixx"
        "Src/Dnn/Components/Transformers/Qwen4/Qwen4.DeltaNetBlock.ixx"
        "Src/Dnn/Components/Transformers/Qwen4/Qwen4.DraftHead.ixx"
        "Src/Dnn/Components/Transformers/Qwen4/Qwen4.RotaryPositions.ixx"
        "Src/Dnn/Components/Transformers/Qwen4/Qwen4.VisionTower.Config.ixx"
        "Src/Dnn/Components/Transformers/Qwen4/Qwen4.VisionTower.Workspace.ixx"
        "Src/Dnn/Components/Transformers/Qwen4/Qwen4.VisionLayer.ixx"
        "Src/Dnn/Components/Transformers/Qwen4/Qwen4.VisionMerger.ixx"
        "Src/Dnn/Components/Transformers/Qwen4/Qwen4.VisionTower.ixx"
        "Src/Dnn/Components/Transformers/Qwen4/Qwen4.ixx"

        "Src/Data/Tokenizers/TextSegment.ixx"
        "Src/Data/Tokenizers/Tokenizer.ixx"
        "Src/Data/Tokenizers/TokenizerVocabulary.ixx"
        "Src/Data/Tokenizers/TokenizerType.ixx"
        "Src/Data/Tokenizers/UnicodeClass.ixx"

        "Src/Data/Core/FileHeader.ixx"        
        "Src/Data/Core/TokenizerTrainer.ixx"
        "Src/Data/Core/TrainerFactory.ixx"

        "Src/Data/Tokenizers/Char/CharTokenizer.ixx"
        "Src/Data/Tokenizers/Char/CharVocabularyConfig.ixx"
        "Src/Data/Tokenizers/Char/CharTrainer.ixx"
        "Src/Data/Tokenizers/Char/CharVocabulary.ixx"

        "Src/Data/Tokenizers/Bpe/BpeVocabularyConfig.ixx"
        "Src/Data/Tokenizers/Bpe/BpeVocabulary.ixx"
        "Src/Data/Tokenizers/Bpe/BpeTokenizer.ixx"
        "Src/Data/Tokenizers/Bpe/BpeTrainer.ixx"

        "Src/Data/Tokenizers/Bpe/BpePreTokenizationMode.ixx"
        "Src/Data/Tokenizers/Bpe/BpePreTokenizer.ixx"

        "Src/Dnn/Components/Transformers/SamplingParams.ixx"
        "Src/Dnn/Components/Transformers/GenerateParams.ixx"
        "Src/Data/Tokenizers/SpecialTokens.ixx"
        "Src/Dnn/Serialization/SafeTensors.ixx"
        "Src/Dnn/Serialization/TensorSavePass.ixx"
        "Src/Dnn/Serialization/MappedFilePrefetch.ixx"
        "Src/Dnn/Serialization/ParallelFileReader.ixx"
        "Src/Dnn/Serialization/WeightsMetadata.ixx"
        "Src/Dnn/Serialization/WeightsReader.ixx"
        "Src/Dnn/Serialization/PackageFiles.ixx"
        "Src/Dnn/Serialization/Serializer.ixx"
        
        "Src/Dnn/Compute/Operations/IKvCacheLifecycle.ixx"
        "Src/Dnn/Compute/Operations/KvCachePlanes.ixx"
        
        # How a model runs on the hardware in front of it, decided before it loads (Deployment.md).
        # Not a model: the families below import it.
        "Src/Deployment/Planning/PrefillChunkRule.ixx"
        "Src/Deployment/Planning/PrefillScoreRowsRule.ixx"
        "Src/Deployment/Planning/DeviceReading.ixx"
        "Src/Deployment/Planning/DeviceReadings.ixx"
        "Src/Deployment/Planning/SpeculativeDecode.ixx"
        "Src/Deployment/Planning/AllowedDevices.ixx"
        "Src/Deployment/Planning/Request.ixx"
        "Src/Deployment/Planning/Plan.ixx"
        "Src/Deployment/Planning/PlanMerit.ixx"
        "Src/Deployment/Planning/Plans.ixx"
        "Src/Deployment/Refusals/DeviceShortfall.ixx"
        "Src/Deployment/Refusals/Refusal.ixx"
        "Src/Deployment/Refusals/RefusedError.ixx"
        "Src/Deployment/Planning/DeploymentPlanner.ixx"

        # The one runtime-to-compile-time quantization bridge, imported by the models below.
        "Src/Dnn/Models/Conversation/Conversation.Role.ixx"
        "Src/Dnn/Models/Conversation/Conversation.ToolCall.ixx"
        "Src/Dnn/Models/Conversation/Conversation.ContentSource.ixx"
        "Src/Dnn/Models/Conversation/Conversation.ImageContent.ixx"
        "Src/Dnn/Models/Conversation/Conversation.Content.ixx"
        "Src/Dnn/Models/Conversation/Conversation.Turn.ixx"
        "Src/Dnn/Models/Conversation/Conversation.TemplateVariable.ixx"
        "Src/Dnn/Models/Conversation/Conversation.PromptOptions.ixx"
        "Src/Dnn/Models/Conversation/Conversation.PromptText.ixx"
        "Src/Dnn/Models/Conversation/Conversation.Prompt.ixx"
        "Src/Dnn/Models/Conversation/Conversation.Reply.ixx"
        "Src/Dnn/Models/Conversation/Conversation.ReplyGrammar.ixx"
        "Src/Dnn/Models/Conversation/Conversation.ReplyEvent.ixx"
        "Src/Dnn/Models/Conversation/Conversation.ReplyReader.ixx"
        "Src/Dnn/Models/Conversation/Conversation.Repetition.ixx"
        "Src/Dnn/Models/Conversation/Conversation.RepetitionWatch.ixx"
        "Src/Dnn/Models/Conversation/Conversation.CallCycle.ixx"
        "Src/Dnn/Models/Conversation/Conversation.ProtocolMarkers.ixx"
        "Src/Dnn/Models/Conversation/Conversation.Protocol.ixx"
        "Src/Dnn/Models/Conversation/Conversation.TemplateJson.ixx"
        "Src/Dnn/Models/Conversation/Conversation.ixx"
        "Src/Dnn/Models/QuantizationDispatch.ixx"
        "Src/Dnn/Models/Gpt/GptModel.ixx"
        "Src/Dnn/Models/LlaMa/LlamaModel.ixx"
        "Src/Dnn/Models/LlaMa/Llama.ChatProtocol.ixx"
        "Src/Dnn/Models/LlaMa/Llama.Architecture.ixx"
        "Src/Dnn/Models/Gemma/GemmaModel.ixx"
        "Src/Dnn/Models/Gemma/Gemma.ImagePreparation.ixx"
        "Src/Dnn/Models/Gemma/Gemma.Protocol.ixx"
        "Src/Dnn/Models/Gemma/Gemma.ChatProtocol.ixx"
        "Src/Dnn/Models/Gemma/Gemma.Architecture.ixx"
        "Src/Dnn/Models/Qwen/QwenModel.ixx"
        "Src/Dnn/Models/Qwen/Qwen.Protocol.ixx"
        "Src/Dnn/Models/Qwen/Qwen.ChatProtocol.ixx"
        "Src/Dnn/Models/Qwen/Qwen.Architecture.ixx"
        "Src/Dnn/Models/Qwen4/Qwen4Model.ixx"
        "Src/Dnn/Models/Qwen4/Qwen4.ChatProtocol.ixx"
        "Src/Dnn/Models/Qwen4/Qwen4.ImagePreparation.ixx"
        "Src/Dnn/Models/Qwen4/Qwen4.Architecture.ixx"
        "Src/Dnn/Models/ArchitectureList.ixx"
        "Src/Dnn/Models/Architectures.ixx"
        "Src/Dnn/Models/ChatProtocolForArchitecture.ixx"

        # An installed model by its store name, and the family switch that plans it: above the families, which it
        # imports (Deployment.md 8.1).
        "Src/Deployment/InstalledModel.ixx"
        "Src/Deployment/Planning/InstalledModelPlanner.ixx"

        "Src/Deployment/ModelHandle.ixx"
        "Src/Deployment/Refusals/OpenRefusal.ixx"
        "Src/Deployment/Refusals/OpenRefusedError.ixx"
        "Src/Deployment/Planning/PublishedModelFit.ixx"
        "Src/Deployment/Planning/ChosenDeployment.ixx"
        "Src/Deployment/Planning/Preferences.ixx"
        "Src/Deployment/Planning/DeploymentChoice.ixx"

        "Src/Dnn/Components/Transformers/LlaMa/Llama.Block.ixx"
        "Src/Dnn/Components/Transformers/LlaMa/Llama.Block.Workspace.ixx"

        "Src/Dnn/Components/Attention/GQA/GroupedQueryAttention.ixx"
        "Src/Dnn/Components/Attention/GQA/GroupedQueryAttention.Config.ixx"
        "Src/Dnn/Components/Attention/GQA/SharedKvAttention.ixx"

        "Src/Dnn/Components/Attention/Vision/VisionRotaryLayout.ixx"
        "Src/Dnn/Components/Attention/Vision/VisionAttention.Config.ixx"

        "Src/Dnn/Components/Attention/OutputGate/AttentionOutputGate.Config.ixx"
        "Src/Dnn/Components/Attention/OutputGate/AttentionOutputGate.ixx"

        "Src/Dnn/Components/Attention/QSA/QsaIndexer.Config.ixx"
        "Src/Dnn/Components/Attention/QSA/QsaIndexer.ixx"
        
        "Src/Dnn/Core/Components/Component.MemoryStats.ixx"
        "Src/Dnn/Core/Models/Model.RuntimeMode.ixx"
        "Src/Dnn/Core/Models/Model.ixx"
        "Src/Dnn/Core/Generation/SequenceLogLikelihood.ixx"
        "Src/Dnn/Core/Generation/PromptPrefixReuse.ixx"
        "Src/Dnn/Core/Generation/DecodedImage.ixx"
        "Src/Dnn/Core/Generation/PreparedImage.ixx"
        "Src/Dnn/Core/Generation/PlacedImage.ixx"
        "Src/Dnn/Core/Generation/ImagePatches.ixx"
        "Src/Dnn/Core/Models/ModelState.ixx"
        "Src/Dnn/Core/Models/SavedPosition.ixx"
        "Src/Dnn/Core/Models/PromptChunks.ixx"
        "Src/Dnn/Core/Models/LanguageModelNetwork.ixx"
        "Src/Dnn/Core/Models/ILanguageModel.ixx"
        "Src/Dnn/Core/Models/LanguageModel.ixx"
        "Src/Dnn/Core/Components/Component.TrainingMode.ixx"
        "Src/Dnn/Compute/Operations/IPositionalPairedOp.ixx"
        "Src/Dnn/Tensors/Operations/TensorOps.Random.ixx"
        "Src/Dnn/Tensors/Operations/TensorOps.Structural.ixx"
        "Src/Dnn/Compute/Operations/IPositionalDecode.ixx"
        "Src/Dnn/Compute/Operations/IKvInference.ixx"
        "Src/Dnn/Compute/Operations/IPackedKvInference.ixx"
        "Src/Dnn/Core/Generation/TokenStreamer.ixx"
        #"Src/Dnn/Compute/Operations/LinearOpTypeMap.Template.ixx"
        #"Src/Dnn/Compute/Operations/LinearOpTypeMap.ixx"
        #"Src/Dnn/Core/ModelQuantizationConfig.ixx"
        "Src/Dnn/Core/Models/ModelConfig.ixx"
        "Src/Dnn/Models/LlaMa/LlamaModelConfig.ixx"
        "Src/Dnn/Models/Gemma/GemmaModelConfig.ixx"
        "Src/Dnn/Models/Qwen/QwenModelConfig.ixx"
        "Src/Dnn/Models/Qwen4/Qwen4ModelConfig.ixx"
        #"Src/Dnn/Compute/Operations/GqaOpTypeMap.ixx"
        #"Src/Dnn/Compute/Operations/GqaOpTypeMap.Template.ixx"
        "Src/Dnn/Compute/Operations/GqaState.ixx"
        "Src/Dnn/Compute/Operations/GqaWorkspace.ixx"
        "Src/Dnn/Compute/Operations/KvCacheView.ixx"
        "Src/Dnn/Compute/Operations/LentCacheRows.ixx"
        
        "Src/Logging/NullSink.ixx"
        "Src/Logging/FileSink.ixx"
        
        "Src/Dnn/Quantization/Weight/Concepts/WeightQuantPolicy.ixx"
        "Src/Dnn/Quantization/Weight/Policies/NoWeightQuant.ixx"
        "Src/Dnn/Quantization/Weight/Policies/PerChannelFp8.ixx"
        "Src/Dnn/Quantization/Weight/Policies/PerGroupInt4.ixx"
        "Src/Dnn/Quantization/Weight/Policies/PerGroupInt6.ixx"
        "Src/Dnn/Quantization/Weight/Policies/PerGroupInt8.ixx"
        "Src/Dnn/Quantization/Weight/Policies/PerGroupFp4.ixx"
        "Src/Dnn/Quantization/Weight/Policies/PerGroupCodebook2.ixx"
        "Src/Dnn/Quantization/Weight/Policies/PerGroupCodebook3.ixx"
        "Src/Dnn/Quantization/Weight/Concepts/HasCodebookTable.ixx"
        "Src/Dnn/Quantization/Weight/Concepts/HasHighBitPlane.ixx"
        "Src/Dnn/Quantization/Weight/Concepts/HasFp4E2M1Codes.ixx"
        "Src/Dnn/Quantization/Weight/Concepts/HasInt4Codes.ixx"
        "Src/Dnn/Quantization/Weight/Concepts/HasInt6Codes.ixx"
        "Src/Dnn/Quantization/Weight/Concepts/HasInt8Codes.ixx"
        "Src/Dnn/Quantization/Weight/Policies.ixx"
        "Src/Dnn/Quantization/Weight/PrecisionPlan.ixx"
        "Src/Dnn/Quantization/KvCache/Policy.ixx"
        "Src/Dnn/Quantization/KvCache/QuantPolicy.ixx"
        "Src/Dnn/Quantization/KvCache/PerTokenKvFp8.ixx"
        "Src/Dnn/Quantization/KvCache/SlidingWindowKvFp8.ixx"
        "Src/Dnn/Quantization/Quantization.ixx"

        "Src/Dnn/Quantization/Weight/Packing/CodebookPacking.ixx"
        "Src/Dnn/Quantization/Weight/Packing/Int4Packing.ixx"
        "Src/Dnn/Quantization/Weight/Packing/Int6Packing.ixx"
        "Src/Dnn/Quantization/Weight/Packing/Int8Packing.ixx"
        "Src/Dnn/Core/Models/WeightQuantization.ixx"
        "Src/Dnn/Core/Models/KvCacheCompression.ixx"
        "Src/Dnn/Core/Models/ImageWeightsPlacement.ixx"
        "Src/Dnn/Core/Models/LanguageModelConfig.ixx"
        
        "Src/Dnn/Core/Generation/SamplerBase.ixx"
        "Src/Dnn/Samplers/SamplingConfig.ixx"
        "Src/Dnn/Samplers/TokenSampler.ixx"
        "Src/Dnn/Samplers/SpeculativeSampler.ixx"
 "Src/Dnn/Models/Gpt/GptModelConfig.ixx" "Src/Dnn/Core/Generation/GenerateStatus.ixx"
        "Src/Dnn/Core/Generation/GenerateResult.ixx"
        "Src/Dnn/Core/Generation/GenerationPause.ixx")

# ----------------------------------------------------------------------------
# CPU backend modules
# ----------------------------------------------------------------------------
if(MILA_HAS_CPU)
    target_sources( Mila
        PUBLIC
            FILE_SET cpu_modules
               TYPE CXX_MODULES FILES
                "Src/Dnn/Compute/Devices/Cpu/CpuDevice.ixx"
                "Src/Dnn/Compute/Devices/Cpu/CpuDeviceRegistrar.ixx"
                "Src/Dnn/Compute/Devices/Cpu/CpuMemoryResource.ixx"
                "Src/Dnn/Compute/Devices/Cpu/CpuExecutionContext.ixx"
                "Src/Dnn/Compute/Devices/Cpu/CpuExecutionContext.Traits.ixx"
                "Src/Dnn/Compute/Devices/Cpu/CpuDeviceTypeTraits.ixx"
                
                "Src/Dnn/Compute/Devices/Cpu/Tensors/CpuTensorDataTypeTraits.ixx"
                "Src/Dnn/Compute/Devices/Cpu/Tensors/Operations/CpuTensorOps.ixx"
                "Src/Dnn/Compute/Devices/Cpu/Tensors/Operations/CpuTensorOps.Traits.ixx"
                "Src/Dnn/Compute/Devices/Cpu/Tensors/Operations/CpuTensorOps.Fill.ixx"
                "Src/Dnn/Compute/Devices/Cpu/Tensors/Operations/CpuTensorOps.Math.ixx"
                "Src/Dnn/Compute/Devices/Cpu/Tensors/Operations/CpuTensorOps.Transfer.ixx"
                "Src/Dnn/Compute/Devices/Cpu/Tensors/Operations/CpuTensorOps.Random.ixx"
                "Src/Dnn/Compute/Devices/Cpu/Tensors/Operations/CpuTensorOps.Zero.ixx"

                #"Src/Dnn/Compute/Devices/Cuda/Operations/Attention/GQA/CudaGqaOpTypeMap.ixx"
    )

    target_compile_definitions( Mila PUBLIC MILA_HAS_CPU)

    message(STATUS "Added CPU backend modules")
endif()

# ----------------------------------------------------------------------------
# CUDA backend modules
# ----------------------------------------------------------------------------
if(MILA_HAS_CUDA)
    # Compiled kernel implementations: private to the static archive, never shipped.
    # A consumer links these symbols out of libMila; a .cu is not a header and has no
    # place in the install tree. Explicit list (not a glob) so intentionally excluded
    # files - e.g. the superseded Swiglu.Fp32.v1.cu - stay out by omission.
    target_sources(Mila
        PRIVATE
            "Src/Dnn/Compute/Devices/Cuda/Operations/Embeddings/Kernels/TokenEmbedding.Fp32.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Embeddings/Kernels/TokenEmbedding.Bf16.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Embeddings/Kernels/TokenEmbedding.Fp8.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Embeddings/Kernels/TokenEmbedding.Int6.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Encodings/Lpe/Kernels/Lpe.Fp32.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Encodings/Lpe/Kernels/Lpe.Fp16.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Encodings/Rope/Kernels/Rope.Fp32.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Encodings/Rope/Kernels/Rope.Bf16.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Attention/Common/Kernels/CudaAttention.Unpermute.Fp32.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Attention/Common/Kernels/CudaAttention.Unpermute.Bf16.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Attention/Common/Kernels/CudaAttention.Softmax.Fp32.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Attention/Common/Kernels/CudaAttention.Softmax.Bf16.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Attention/MHA/Kernels/CudaMha.Permute.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Attention/MHA/Kernels/CudaMha.Softmax.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Attention/GQA/Kernels/CudaGqa.Permute.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Attention/GQA/Kernels/Gqa.Cache.Fp32.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Attention/GQA/Kernels/Gqa.Cache.Bf16.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Attention/GQA/Kernels/Gqa.Decode.Fp32.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Attention/GQA/Kernels/Gqa.Gather.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Attention/GQA/Kernels/Gqa.Selected.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Attention/GQA/Kernels/Gqa.Decode.Mma.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Attention/GQA/Kernels/Gqa.Prefill.Fp32.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Attention/GQA/Kernels/Gqa.Prefill.Bf16.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Attention/GQA/Kernels/Gqa.Flash.Packed.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Attention/GQA/Kernels/Gqa.Flash.WideHead.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Attention/Vision/Kernels/VisionAttention.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Attention/Vision/Kernels/VisionPooling.cu"
            # Gqa.Flash.Fa2.cu owns cuda_gqa_flash_prefill_ring_bf16 (the HS=256 local
            # sliding layers) as a row-split FA-2 kernel; Packed.cu owns the unbounded
            # symbol. Exactly one TU defines each flash entry point.
            "Src/Dnn/Compute/Devices/Cuda/Operations/Attention/GQA/Kernels/Gqa.Flash.Fa2.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Attention/GQA/Kernels/Gqa.Train.Fp32.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Attention/GQA/Kernels/Gqa.Train.Bf16.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/Fp8Prefill/CudaFp8Prefill.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/MatMul/CudaMatMulFp32.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/MatMul/CudaMatMulFp16.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/MatMul/CudaLinearGelu.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/MatMul/CudaReduction.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/MatVec/CudaMatVecBias.Fp32.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/MatVec/CudaMatVecBias.Bf16.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/W8A16Gemm/CudaW8A16Gemm.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/W4A16Gemm/CudaW4A16Gemm.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/W4A16Gemm/CudaW4A16Gemm.Wmma.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/Quantization/CudaFp8WeightQuantization.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/Quantization/CudaFp4WeightQuantization.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/Quantization/CudaInt4WeightQuantization.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/Quantization/CudaInt6WeightQuantization.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/Quantization/CudaInt8WeightQuantization.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/Int4/CudaInt4Gemm.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/Int6/CudaInt6Gemm.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/Codebook/CodebookGemv.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/Codebook/CodebookDequantize.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/DecodeRows/CudaDecodeRows.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Activations/Gelu/Kernels/Gelu.Fp16.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Activations/Gelu/Kernels/Gelu.Fp32.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Activations/Swiglu/Kernels/Swiglu.Fp32.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Activations/Swiglu/Kernels/Swiglu.Bf16.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Activations/Geglu/Kernels/Geglu.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Activations/Elementwise/Kernels/ElementwiseActivation.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Normalizations/LayerNorm/Kernels/LayerNorm.Fp32.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Normalizations/LayerNorm/Kernels/LayerNorm.Bf16.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Normalizations/RmsNorm/Kernels/RmsNorm.Fp32.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Normalizations/RmsNorm/Kernels/RmsNorm.Bf16.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Normalizations/Softmax/Kernels/Softmax.Fp32.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Normalizations/Softmax/Kernels/Softmax.Fp16.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Sampling/Kernels/Sampling.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/LogLikelihood/Kernels/NextTokenLogProbability.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Attention/GQA/Kernels/Gqa.Cache.Fp8.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Residual/Kernels/Residual.Fp32.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Residual/Kernels/Residual.Bf16.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Residual/Kernels/GatedResidual.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Embeddings/Kernels/NgramEmbedding.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Embeddings/Kernels/PerLayerEmbedding.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Attention/QSA/Kernels/QsaIndexer.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Convolutions/Kernels/CausalConv1d.Fp32.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Convolutions/Kernels/CausalConv1d.Bf16.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/DeltaNet/Kernels/GatedDeltaRule.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/DeltaNet/Kernels/GatedDeltaRule.Mma.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Routing/Kernels/Router.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Moe/Kernels/Moe.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Moe/Kernels/MoeGather.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Moe/Kernels/MoeGrouped.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Moe/Kernels/MoeRoutedStaging.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Moe/Kernels/MoeExpertTrades.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Moe/Kernels/SharedExpertGate.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Loss/Kernels/SoftmaxCrossEntropy.Fp32.warp.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Loss/Kernels/SoftmaxCrossEntropy.Fp32.block.cu"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Loss/Kernels/SoftmaxCrossEntropy.cu"
            "Src/Dnn/Compute/Devices/Cuda/Tensors/Operations/Kernels/TensorCopy.cu"
            "Src/Dnn/Compute/Devices/Cuda/Tensors/Operations/Kernels/TensorOps.Fill.cu"
            "Src/Dnn/Compute/Devices/Cuda/Tensors/Operations/Kernels/Math.Elementwise.cu"
            "Src/Dnn/Compute/Devices/Cuda/Tensors/Operations/Kernels/Structural.cu"
            "Src/Dnn/Compute/Devices/Cuda/Tensors/Operations/Kernels/Random.cu"
            "Src/Dnn/Compute/Devices/Cuda/Optimizers/Kernels/CudaAdamW.cu"
            "Src/Dnn/Compute/Devices/Cuda/Kernels/DecodePosition.cu"
            "Src/Dnn/Compute/Devices/Cuda/Implementation/CudaPinnableHostMemory.cpp"
            "Src/Dnn/Compute/Devices/Cuda/Implementation/CudaWeightStaging.cpp"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Moe/Implementation/CudaExpertStaging.cpp"
            "Src/Dnn/Compute/Devices/Cuda/Operations/Moe/Implementation/CudaExpertTrader.cpp"
    )

    # Kernel declaration headers: shipped, because the module units #include them with
    # file-relative quoted paths and the consumer recompiles those modules from source
    # (C++23 BMIs are not portable). A HEADERS file set gives them a BASE_DIRS and real
    # install semantics. BASE_DIRS matches the module file sets so headers install at the
    # same Src-relative offset and the quoted includes keep resolving post-install. The
    # full set is shipped (robust over minimal); new headers are placed here via the VS
    # add-file dialog.
    target_sources(Mila
        PUBLIC
            FILE_SET cuda_headers
               TYPE HEADERS
               BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR} FILES
                "Src/Dnn/Compute/Devices/Cuda/Helpers/CudaUtils.h"
                "Src/Dnn/Compute/Devices/Cuda/Operations/CudaOps.h"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Embeddings/Kernels/TokenEmbedding.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Encodings/Lpe/Kernels/Lpe.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Encodings/Rope/Kernels/Rope.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Encodings/Rope/Kernels/Rope.Angle.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Encodings/Rope/Kernels/Rope.Rotation.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Attention/Common/Kernels/CudaAttention.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Attention/MHA/Kernels/CudaMha.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Attention/GQA/Kernels/CudaGqa.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Attention/GQA/Kernels/Gqa.Fp8Widen.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/Linear.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/Fp8Prefill/CudaFp8Prefill.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/W8A16Gemm/CudaW8A16Gemm.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/W4A16Gemm/CudaW4A16Gemm.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/W4A16Gemm/CudaW4A16Gemm.Wmma.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/Quantization/CudaFp8WeightQuantization.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/Quantization/CudaFp4WeightQuantization.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/Quantization/CudaInt4WeightQuantization.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/Quantization/CudaInt6WeightQuantization.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/Quantization/CudaInt8WeightQuantization.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/Int4/CudaInt4Gemm.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/Int4/Int4Int8Mma.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/Int6/CudaInt6Gemm.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/Codebook/CodebookGemv.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/Codebook/CodebookDequantize.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/DecodeRows/CudaDecodeRows.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/DecodeTogether/CudaDecodeTogether.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Activations/Gelu/Kernels/Gelu.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Activations/Swiglu/Kernels/Swiglu.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Activations/Geglu/Kernels/Geglu.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Activations/Elementwise/Kernels/ElementwiseActivation.cuh"
                # Shared elementwise-activation functor library (consumed by the CPU op, the
                # Activation component, and the CUDA kernel; shipped here for CUDA consumers).
                "Src/Dnn/Components/Activations/Activation/Kernels/ElementwiseActivation.h"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Normalizations/LayerNorm/Kernels/LayerNorm.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Normalizations/RmsNorm/Kernels/RmsNorm.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Normalizations/Softmax/Kernels/Softmax.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Sampling/Kernels/Sampling.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/LogLikelihood/Kernels/NextTokenLogProbability.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Residual/Kernels/Residual.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Residual/Kernels/GatedResidual.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Embeddings/Kernels/NgramEmbedding.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Embeddings/Kernels/PerLayerEmbedding.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Attention/QSA/Kernels/QsaIndexer.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Convolutions/Kernels/CausalConv1d.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/DeltaNet/Kernels/GatedDeltaRule.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/DeltaNet/Kernels/GatedDeltaRule.Gates.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/DeltaNet/Kernels/GatedDeltaRule.Mma.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Routing/Kernels/Router.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Moe/Kernels/Moe.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Moe/Kernels/SharedExpertGate.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Loss/Kernels/SoftmaxCrossEntropy.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Tensors/Operations/Kernels/Transfer.Copy.h"
                "Src/Dnn/Compute/Devices/Cuda/Tensors/Operations/Kernels/TensorOps.Fill.h"
                "Src/Dnn/Compute/Devices/Cuda/Tensors/Operations/Kernels/CudaTensorOps.h"
                "Src/Dnn/Compute/Devices/Cuda/Tensors/Operations/Kernels/Math.Elementwise.h"
                "Src/Dnn/Compute/Devices/Cuda/Tensors/Operations/Kernels/Math.Reduction.h"
                "Src/Dnn/Compute/Devices/Cuda/Tensors/Operations/Kernels/Structural.h"
                "Src/Dnn/Compute/Devices/Cuda/Tensors/Operations/Kernels/Random.h"
                "Src/Dnn/Compute/Devices/Cuda/Optimizers/Kernels/CudaOptimizers.h"
                "Src/Dnn/Compute/Devices/Cuda/Kernels/DecodePosition.cuh"
                "Src/Dnn/Compute/Devices/Cuda/Kernels/RotaryPositions.cuh"
    )

    target_sources(Mila
        PUBLIC
            FILE_SET cuda_modules
               TYPE CXX_MODULES FILES
                "Src/Dnn/Compute/Devices/Cuda/CudaDeviceTypeTraits.ixx"
                "Src/Dnn/Compute/Devices/Cuda/CudaWeightStaging.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Helpers/CudaError.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Helpers/CudaHelpers.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Helpers/CudaBadAlloc.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Helpers/CublasLtError.ixx"
                
                "Src/Dnn/Compute/Devices/Cuda/CudaDeviceProps.ixx"
                "Src/Dnn/Compute/Devices/Cuda/CudaPinnableHostMemory.ixx"
                "Src/Dnn/Compute/Devices/Cuda/CudaDevice.ixx"
                "Src/Dnn/Compute/Devices/Cuda/CudaDeviceRegistrar.ixx"

                "Src/Dnn/Compute/Devices/Cuda/CudaExecutionContext.ixx"
                "Src/Dnn/Compute/Devices/Cuda/CudaDecodeGraph.ixx"
                "Src/Dnn/Compute/Devices/Cuda/CudaExecutionContext.Traits.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Profiling/CudaTimer.ixx"

                "Src/Dnn/Compute/Devices/Cuda/CudaDeviceMemoryResource.ixx"
                "Src/Dnn/Compute/Devices/Cuda/CudaManagedMemoryResource.ixx"
                "Src/Dnn/Compute/Devices/Cuda/CudaPinnedMemoryResource.ixx"
                
                "Src/Dnn/Compute/Devices/Cuda/Tensors/CudaTensorDataType.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Tensors/CudaTensorDataType-Specializations.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Tensors/CudaTensorDataType-Maps.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Tensors/Operations/CudaTensorOps.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Tensors/Operations/CudaTensorOps.Traits.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Tensors/Operations/CudaTensorOps.Math.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Tensors/Operations/CudaTensorOps.Fill.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Tensors/Operations/CudaTensorOps.Transfer.ixx"
                
                "Src/Dnn/Compute/Devices/Cuda/Operations/OperationTraits.Cuda.ixx"

                # CUDA Attention Ops
                "Src/Dnn/Compute/Devices/Cuda/Operations/Attention/Common/CudaKvCacheCopy.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Attention/GQA/CudaGqaOp.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Attention/GQA/CudaSharedKvAttentionOp.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Attention/QSA/CudaQsaIndexerOp.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Attention/Vision/CudaVisionAttentionOp.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Attention/Vision/CudaVisionPoolingOp.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Attention/GQA/CudaGqa.Plans.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Attention/GQA/CudaGqa.Dispatch.ixx"
    
                "Src/Dnn/Compute/Devices/Cuda/Operations/Attention/MHA/CudaMhaOp.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Attention/MHA/CudaMhaOp.Plans.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Attention/MHA/CudaMhaOp.Dispatch.ixx"

                "Src/Dnn/Compute/Devices/Cuda/Operations/Embeddings/CudaTokenEmbeddingOp.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Embeddings/CudaTokenEmbeddingOp.Dispatch.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Embeddings/CudaTokenEmbeddingOp.Quantize.ixx"
                
                "Src/Dnn/Compute/Devices/Cuda/Operations/Encodings/Lpe/CudaLpeOp.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Encodings/Lpe/CudaLpeOp.Dispatch.ixx"
                
                "Src/Dnn/Compute/Devices/Cuda/Operations/Encodings/Rope/CudaRopeOp.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Encodings/Rope/CudaRopeOp.Dispatch.ixx"

                "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/CudaLinearOp.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/CodebookGemv.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Activations/Gelu/CudaGeluOp.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Activations/Swiglu/CudaSwigluOp.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Activations/Geglu/CudaGegluOp.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Activations/Elementwise/CudaElementwiseActivationOp.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Normalizations/LayerNorm/LayerNormOp.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Normalizations/LayerNorm/LayerNormOp.Dispatch.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Normalizations/Softmax/CudaSoftmaxOp.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Sampling/CudaSamplingOp.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/LogLikelihood/CudaNextTokenLogProbabilityOp.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Residual/CudaResidualOp.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Residual/CudaGatedResidualOp.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Embeddings/CudaNgramEmbeddingOp.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Embeddings/CudaPerLayerEmbeddingOp.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Convolutions/CudaCausalConv1dOp.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/DeltaNet/CudaGatedDeltaRuleOp.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Routing/CudaRouterOp.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Moe/CudaMoeOp.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Moe/CudaExpertStaging.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Moe/CudaExpertTrader.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Moe/CudaSharedExpertGateOp.ixx"
                
                "Src/Dnn/Compute/Devices/Cuda/Operations/Loss/CudaSoftmaxCrossEntropyOp.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Loss/CudaSoftmaxCrossEntropyOp.Dispatch.ixx"

                "Src/Dnn/Compute/Devices/Cuda/Optimizers/CudaAdamWOptimizer.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Tensors/Operations/CudaTensorOps.Zero.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Helpers/CudaDebug.ixx"
                
                "Src/Dnn/Compute/Devices/Cuda/Operations/Normalizations/RmsNorm/RmsNormOp.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Normalizations/RmsNorm/RmsNormOp.Dispatch.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Activations/Swiglu/CudaSwigluOp.Dispatch.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Tensors/Operations/CudaTensorOps.Random.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Tensors/Operations/CudaTensorOps.Structural.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Helpers/CublasLt.Utils.ixx"
                #"Src/Dnn/Compute/Devices/Cuda/Tensors/Operations/Kernels/Random.h"
                #"Src/Dnn/Compute/Devices/Cuda/Operations/Linear/CudaLinearOpTypeMap.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Common/CublasLtLinearPlan.ixx"

                # Relocated out of the core module set (Mila core file set): these are
                # CUDA modules that were erroneously listed among the always-compiled
                # core modules, which broke a CPU-only (MILA_ENABLE_CUDA=OFF) configure.
                # They belong with the rest of the CUDA backend and only build when CUDA
                # is enabled.
                "Src/Dnn/Compute/Devices/Cuda/Operations/Common/CublasLtPlan.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Common/CublasLtPlanCache.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Residual/CudaResidualOp.Dispatch.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Convolutions/CudaCausalConv1dOp.Dispatch.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/DeltaNet/CudaGatedDeltaRuleOp.Dispatch.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Routing/CudaRouterOp.Dispatch.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Activations/Gelu/CudaGeluOp.Dispatch.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/CudaLinearOp.Dispatch.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/CudaLinearOp.Plans.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Operations/Linear/CudaLinearOp.Quantize.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Profiling/NvtxRange.ixx"
                "Src/Dnn/Compute/Devices/Cuda/Tensors/CudaTensorDataTypes-CublasLtTypes.ixx"
    )

    # PUBLIC (like the Metal/ROCm backends below), not PRIVATE: Mila is a STATIC
    # library, so a consumer must (1) resolve cudart/cublas/curand symbols from
    # Mila's .cu objects at its own final link, and (2) get the CUDA toolkit include
    # dir as a usage requirement so the target that compiles Mila's CUDA module
    # units can find <cuda_fp16.h> etc.
    #
    # NOTHING HERE IS THE DRIVER LIBRARY, and that is load bearing rather than an
    # omission. CUDA::cuda_driver names libcuda, which ships with the NVIDIA driver
    # and is in none of the nvidia-* runtime wheels, so linking it gives the published
    # extension a load-time dependency no wheel can satisfy: `import mila` then fails
    # on any machine without a driver installed. That shipped at 0.20.0-rc.1+12 for one
    # cuMemGetAllocationGranularity call and was caught by the wheel clean room before
    # the tag. See kCudaAllocationGranularityBytes for what replaced the call.
    target_link_libraries( Mila PUBLIC
        CUDA::cudart
        CUDA::cublas
        CUDA::curand
        CUDA::nvtx3
    )

    target_compile_definitions(Mila PUBLIC MILA_HAS_CUDA)

    target_include_directories(Mila PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/Src/Dnn/Compute/Devices/Cuda/Helpers"
    )

    message(STATUS "Added CUDA backend modules")
endif()

# ----------------------------------------------------------------------------
# Metal backend modules
# ----------------------------------------------------------------------------
if(MILA_HAS_METAL)
    target_sources(Mila
        PUBLIC
            FILE_SET metal_modules
               TYPE CXX_MODULES FILES
                "Src/Dnn/Compute/Devices/Metal/MetalAllocationMap.ixx"
                "Src/Dnn/Compute/Devices/Metal/MetalBadAlloc.ixx"
                "Src/Dnn/Compute/Devices/Metal/MetalBufferLocation.ixx"
                "Src/Dnn/Compute/Devices/Metal/MetalCapabilities.ixx"
                "Src/Dnn/Compute/Devices/Metal/MetalDevice.ixx"
                "Src/Dnn/Compute/Devices/Metal/MetalDeviceRegistrar.ixx"
                "Src/Dnn/Compute/Devices/Metal/MetalDeviceTypeTraits.ixx"
                "Src/Dnn/Compute/Devices/Metal/MetalExecutionContext.ixx"
                "Src/Dnn/Compute/Devices/Metal/MetalExecutionContext.Traits.ixx"
                "Src/Dnn/Compute/Devices/Metal/MetalKernelLibrary.ixx"
                "Src/Dnn/Compute/Devices/Metal/MetalKernelLimits.ixx"
                "Src/Dnn/Compute/Devices/Metal/MetalMatrixView.ixx"
                "Src/Dnn/Compute/Devices/Metal/MetalMemoryResource.ixx"
                "Src/Dnn/Compute/Devices/Metal/Operations/Activations/Elementwise/MetalElementwiseActivationOp.ixx"
                "Src/Dnn/Compute/Devices/Metal/Operations/Activations/Geglu/MetalGegluOp.ixx"
                "Src/Dnn/Compute/Devices/Metal/Operations/Activations/Swiglu/MetalSwigluOp.ixx"
                "Src/Dnn/Compute/Devices/Metal/Operations/Attention/GQA/MetalGqaOp.ixx"
                "Src/Dnn/Compute/Devices/Metal/Operations/Attention/GQA/MetalSharedKvAttentionOp.ixx"
                "Src/Dnn/Compute/Devices/Metal/Operations/Attention/QSA/MetalQsaIndexerOp.ixx"
                "Src/Dnn/Compute/Devices/Metal/Operations/Convolutions/MetalCausalConv1dOp.ixx"
                "Src/Dnn/Compute/Devices/Metal/Operations/DeltaNet/MetalGatedDeltaRuleOp.ixx"
                "Src/Dnn/Compute/Devices/Metal/Operations/Embeddings/MetalNgramEmbeddingOp.ixx"
                "Src/Dnn/Compute/Devices/Metal/Operations/Embeddings/MetalPerLayerEmbeddingOp.ixx"
                "Src/Dnn/Compute/Devices/Metal/Operations/Embeddings/MetalTokenEmbeddingOp.ixx"
                "Src/Dnn/Compute/Devices/Metal/Operations/Encodings/Rope/MetalRopeOp.ixx"
                "Src/Dnn/Compute/Devices/Metal/Operations/Linear/MetalLinearOp.ixx"
                "Src/Dnn/Compute/Devices/Metal/Operations/Linear/MetalMatrixProduct.ixx"
                "Src/Dnn/Compute/Devices/Metal/Operations/Linear/MetalMatrixProductPipelines.ixx"
                "Src/Dnn/Compute/Devices/Metal/Operations/LogLikelihood/MetalNextTokenLogProbabilityOp.ixx"
                "Src/Dnn/Compute/Devices/Metal/Operations/Moe/MetalMoeOp.ixx"
                "Src/Dnn/Compute/Devices/Metal/Operations/Moe/MetalSharedExpertGateOp.ixx"
                "Src/Dnn/Compute/Devices/Metal/Operations/Routing/MetalRouterOp.ixx"
                "Src/Dnn/Compute/Devices/Metal/Operations/Sampling/MetalSamplingOp.ixx"
                "Src/Dnn/Compute/Devices/Metal/Operations/Normalizations/LayerNorm/MetalLayerNormOp.ixx"
                "Src/Dnn/Compute/Devices/Metal/Operations/Normalizations/RmsNorm/MetalRmsNormOp.ixx"
                "Src/Dnn/Compute/Devices/Metal/Operations/OperationTraits.Metal.ixx"
                "Src/Dnn/Compute/Devices/Metal/Operations/Residual/MetalGatedResidualOp.ixx"
                "Src/Dnn/Compute/Devices/Metal/Operations/Residual/MetalResidualOp.ixx"
                "Src/Dnn/Compute/Devices/Metal/Tensors/MetalTensorDataTypeMap.ixx"
                "Src/Dnn/Compute/Devices/Metal/Tensors/Operations/MetalTensorOps.ixx"
                "Src/Dnn/Compute/Devices/Metal/Tensors/Operations/MetalTensorOps.Fill.ixx"
                "Src/Dnn/Compute/Devices/Metal/Tensors/Operations/MetalTensorOps.HostConversion.ixx"
                "Src/Dnn/Compute/Devices/Metal/Tensors/Operations/MetalTensorOps.Math.ixx"
                "Src/Dnn/Compute/Devices/Metal/Tensors/Operations/MetalTensorOps.Random.ixx"
                "Src/Dnn/Compute/Devices/Metal/Tensors/Operations/MetalTensorOps.Scale.ixx"
                "Src/Dnn/Compute/Devices/Metal/Tensors/Operations/MetalTensorOps.Structural.ixx"
                "Src/Dnn/Compute/Devices/Metal/Tensors/Operations/MetalTensorOps.Traits.ixx"
                "Src/Dnn/Compute/Devices/Metal/Tensors/Operations/MetalTensorOps.Transfer.ixx"
                "Src/Dnn/Compute/Devices/Metal/Tensors/Operations/MetalTensorOps.Zero.ixx"
    )

    # metal-cpp's README asks for one file to hold its implementation, and this is that file. The kernel
    # library's bodies and the compiled kernels are in the other: a kernel edit rebuilds it alone.
    target_sources(Mila
        PRIVATE
            "Src/Dnn/Compute/Devices/Metal/MetalCppImplementation.cpp"
            "Src/Dnn/Compute/Devices/Metal/Implementation/MetalDevice.cpp"
            "Src/Dnn/Compute/Devices/Metal/Implementation/MetalGpuDriverMemory.cpp"
            "Src/Dnn/Compute/Devices/Metal/Implementation/MetalKernelLibrary.cpp"
    )

    target_include_directories(Mila PRIVATE "${metal_cpp_SOURCE_DIR}")

    # Kernels are compiled when Mila is built, by Xcode's Metal compiler as CUDA's are by nvcc, into one Metal
    # library that Implementation/MetalKernelLibrary.cpp embeds (MetalBackend.md section 4.3). Each lives in
    # Kernels/ beside the operation that launches it. This list is the only one: the files are included in
    # this order by one generated source, so a file may use what an earlier one declares, and
    # QuantizedCodes.metal, which the others read, is first.
    execute_process(
        COMMAND xcrun -sdk macosx -f metal
        RESULT_VARIABLE metal_compiler_result
        OUTPUT_QUIET ERROR_QUIET)

    if(NOT metal_compiler_result EQUAL 0)
        message(FATAL_ERROR
            "Mila compiles its Metal kernels when it is built, and found no Metal compiler. "
            "Install Xcode, then its Metal Toolchain: xcodebuild -downloadComponent metaltoolchain")
    endif()

    set(metal_source_directory "${CMAKE_CURRENT_SOURCE_DIR}/Src/Dnn/Compute/Devices/Metal")
    set(metal_kernel_directory "${CMAKE_CURRENT_BINARY_DIR}/MetalKernels")
    set(metal_kernel_library "${metal_kernel_directory}/MilaKernels.metallib")
    set(metal_kernel_includes "")
    set(metal_kernel_paths "")

    foreach(kernel_file
        "Kernels/QuantizedCodes.metal"
        "Tensors/Operations/Kernels/TensorOps.Fill.metal"
        "Tensors/Operations/Kernels/TensorOps.Math.metal"
        "Tensors/Operations/Kernels/TensorOps.Scale.metal"
        "Tensors/Operations/Kernels/TensorOps.Structural.metal"
        "Operations/Attention/GQA/Kernels/GroupedQueryAttention.metal"
        "Operations/Attention/GQA/Kernels/GroupedQueryAttention.Flash.metal"
        "Operations/Attention/GQA/Kernels/GroupedQueryAttention.Selected.metal"
        "Operations/Attention/QSA/Kernels/QsaIndexer.metal"
        "Operations/Sampling/Kernels/Sampling.metal"
        "Operations/LogLikelihood/Kernels/NextTokenLogProbability.metal"
        "Operations/Linear/Kernels/Linear.metal"
        "Operations/Linear/Kernels/LinearQuantized.metal"
        "Operations/Linear/Kernels/Quantization/WeightQuantization.metal"
        "Operations/Embeddings/Kernels/NgramEmbedding.metal"
        "Operations/Embeddings/Kernels/PerLayerEmbedding.metal"
        "Operations/Embeddings/Kernels/TokenEmbedding.metal"
        "Operations/Normalizations/LayerNorm/Kernels/LayerNorm.metal"
        "Operations/Normalizations/RmsNorm/Kernels/RmsNorm.metal"
        "Operations/Encodings/Rope/Kernels/Rope.metal"
        "Operations/Activations/Swiglu/Kernels/Swiglu.metal"
        "Operations/Activations/Geglu/Kernels/Geglu.metal"
        "Operations/Activations/Elementwise/Kernels/ElementwiseActivation.metal"
        "Operations/Convolutions/Kernels/CausalConv1d.metal"
        "Operations/DeltaNet/Kernels/GatedDeltaRule.metal"
        "Operations/Residual/Kernels/GatedResidual.metal"
        "Operations/Residual/Kernels/Residual.metal"
        "Operations/Routing/Kernels/Router.metal"
        "Operations/Moe/Kernels/Moe.metal"
        "Operations/Moe/Kernels/SharedExpertGate.metal")
        string(APPEND metal_kernel_includes "#include \"${kernel_file}\"\n")
        list(APPEND metal_kernel_paths "${metal_source_directory}/${kernel_file}")
    endforeach()

    file(CONFIGURE OUTPUT "${metal_kernel_directory}/MilaKernels.metal" CONTENT "${metal_kernel_includes}" @ONLY)

    # The options are stated, not left to the compiler's defaults: the kernels are written for fast math, and one
    # that needs exact arithmetic or a precise function says so itself.
    add_custom_command(
        OUTPUT "${metal_kernel_library}"
        COMMAND xcrun -sdk macosx metal
            -std=metal4.1 -mmacosx-version-min=27.0
            -fmetal-math-mode=fast -fmetal-math-fp32-functions=fast
            -I "${metal_source_directory}"
            -o "${metal_kernel_library}" "${metal_kernel_directory}/MilaKernels.metal"
        DEPENDS "${metal_kernel_directory}/MilaKernels.metal" ${metal_kernel_paths}
        COMMENT "Compiling Mila's Metal kernels"
        VERBATIM)

    # The target orders the library ahead of every step of Mila, the module scan that reads the #embed included;
    # the source properties rebuild the one file that embeds it when a kernel changes, and tell #embed where it
    # is, which an include directory does not.
    add_custom_target(MilaMetalKernels DEPENDS "${metal_kernel_library}")
    add_dependencies(Mila MilaMetalKernels)
    set_source_files_properties("Src/Dnn/Compute/Devices/Metal/Implementation/MetalKernelLibrary.cpp"
        PROPERTIES
            OBJECT_DEPENDS "${metal_kernel_library}"
            COMPILE_OPTIONS "--embed-dir=${metal_kernel_directory}")

    target_link_libraries(Mila PUBLIC
        ${METAL_FRAMEWORK}
        ${FOUNDATION_FRAMEWORK}
        ${IOKIT_FRAMEWORK}
        ${COREFOUNDATION_FRAMEWORK}
    )

    target_compile_definitions(Mila PUBLIC MILA_HAS_METAL )

    message(STATUS "Added Metal backend modules")
endif()

# ----------------------------------------------------------------------------
# Model distribution -- everything that does not move bytes
#
# The split is by dependency, not by theme, and the only optional thing is the
# transport. The store, schema, packaging and install are filesystem-only;
# ModelResolver::pull composes an IModelHub with the store; and HuggingFaceHub is
# here too, because URL shapes, the token file, the listing quirks and the meaning
# of a 403 are knowledge, not I/O. A build with no libcurl therefore still knows
# everything about HuggingFace and needs only bytes supplied from elsewhere -- which
# is exactly what the Python wheel does. See Specifications/Distribution/ModelDistribution.md.
# ----------------------------------------------------------------------------
target_sources(Mila
    PUBLIC
        FILE_SET module_files
        TYPE CXX_MODULES FILES
            "Src/Distribution/Sha256.ixx"
            "Src/Distribution/Environment.ixx"
            "Src/Distribution/MilaFolder.ixx"
            "Src/Distribution/Hub/ModelCoordinate.ixx"
            "Src/Distribution/Packaging/ModelFile.ixx"
            "Src/Distribution/Packaging/ModelCapabilities.ixx"
            "Src/Distribution/Packaging/SamplingRecommendation.ixx"
            "Src/Distribution/Packaging/ModelManifest.ixx"
            "Src/Distribution/Packaging/PackageValidation.ixx"
            "Src/Distribution/Packaging/PackageRequest.ixx"
            "Src/Distribution/Packaging/ModelPackage.ixx"
            "Src/Distribution/Hub/FetchOutcome.ixx"
            "Src/Distribution/Hub/FetchReport.ixx"
            "Src/Distribution/Store/ModelRecord.ixx"
            "Src/Distribution/Packaging/FamilySampling.ixx"
            "Src/Distribution/Store/StoredModel.ixx"
            "Src/Distribution/Store/RemovalReport.ixx"
            "Src/Distribution/Store/StoreUsage.ixx"
            "Src/Distribution/Store/InstallOptions.ixx"
            "Src/Distribution/Store/CleanOptions.ixx"
            "Src/Distribution/Store/TransferLock.ixx"
            "Src/Distribution/Store/TransferInProgressError.ixx"
            "Src/Distribution/Store/ModelStore.ixx"
            "Src/Distribution/Hub/HubModel.ixx"
            "Src/Distribution/Hub/HubTag.ixx"
            "Src/Distribution/Hub/ModelHub.ixx"
            "Src/Distribution/Hub/InstallableBuild.ixx"
            "Src/Distribution/Hub/PublishedModel.ixx"
            "Src/Distribution/Hub/LocalDirectoryHub.ixx"
            "Src/Distribution/Hub/ModelResolver.ixx"
            "Src/Distribution/Hub/HuggingFaceHub.ixx"
)

# ----------------------------------------------------------------------------
# Mila::Networking -- the outbound HTTP client, its transports, and the address checks a
# connection can be held to (Specifications/Networking/Network.md). It imports only Utils and
# the root (Publishing/hooks/check_layers.py).
# ----------------------------------------------------------------------------
target_sources(Mila
    PUBLIC
        FILE_SET module_files
        TYPE CXX_MODULES FILES
            "Src/Networking/HttpHeader.ixx"
            "Src/Networking/HttpFetch.ixx"
            "Src/Networking/HttpResponse.ixx"
            "Src/Networking/HttpTransport.ixx"
            "Src/Networking/HttpStatus.ixx"
            "Src/Networking/HttpRequest.ixx"
            "Src/Networking/HttpResult.ixx"
            "Src/Networking/HttpClient.ixx"
            "Src/Networking/HttpReplyReader.ixx"
            "Src/Networking/PublicAddress.ixx"
)

# ----------------------------------------------------------------------------
# Mila::Networking -- the HTTP transport
#
# Networking.HttpTransportBackend has three candidate source files and exactly one
# is compiled: libcurl's, a Mac's own (Apple), or none. Selecting by source file rather
# than by #ifdef means the OFF path is compiled code that a build actually checks, and
# `import Mila;` never varies by a preprocessor define. This is the whole of what libcurl
# is needed for, and a Mac does not build it (Specifications/Networking/HttpClient.md section 9).
# ----------------------------------------------------------------------------
if(MILA_ENABLE_NETWORKING AND APPLE)
    # Apple's URL loading by default, and Network.framework for a grant's checked network, behind C interfaces in
    # C and Objective-C (HttpClient.md section 9).
    target_sources(Mila
        PUBLIC
            FILE_SET module_files
            TYPE CXX_MODULES FILES
                "Src/Networking/Transports/Apple/UrlSessionHttpTransport.ixx"
                "Src/Networking/Transports/Apple/NetworkHttpTransport.ixx"
                "Src/Networking/Transports/HttpTransportBackend.Apple.ixx"
    )

    target_sources(Mila
        PRIVATE
            "Src/Networking/Transports/Apple/Implementation/UrlSessionHttpTransport.cpp"
            "Src/Networking/Transports/Apple/Implementation/UrlSessionFetch.m"
            "Src/Networking/Transports/Apple/Implementation/NetworkHttpTransport.cpp"
            "Src/Networking/Transports/Apple/Implementation/NetworkConnection.c"
    )

    set_source_files_properties("Src/Networking/Transports/Apple/Implementation/UrlSessionFetch.m" PROPERTIES COMPILE_OPTIONS "-fobjc-arc")

    find_library(MILA_FOUNDATION_FRAMEWORK Foundation REQUIRED)
    find_library(MILA_NETWORK_FRAMEWORK Network REQUIRED)
    find_library(MILA_SECURITY_FRAMEWORK Security REQUIRED)
    find_library(MILA_COREFOUNDATION_FRAMEWORK CoreFoundation REQUIRED)
    target_link_libraries(Mila PRIVATE
        ${MILA_FOUNDATION_FRAMEWORK} ${MILA_NETWORK_FRAMEWORK} ${MILA_SECURITY_FRAMEWORK} ${MILA_COREFOUNDATION_FRAMEWORK})

    message(STATUS "Added HTTP transport: Apple's URL loading, and Network.framework for a checked network")
elseif(MILA_ENABLE_NETWORKING)
    target_sources(Mila
        PUBLIC
            FILE_SET module_files
            TYPE CXX_MODULES FILES
                "Src/Networking/Transports/Curl/CurlHttpTransport.ixx"
                "Src/Networking/Transports/HttpTransportBackend.Curl.ixx"
    )

    # PRIVATE: libcurl is an implementation detail. Its headers appear only in a global
    # module fragment, so no consumer needs them.
    target_link_libraries(Mila PRIVATE CURL::libcurl)

    # No MILA_HAS_* define: a PUBLIC macro that decides what a module exports makes the BMI
    # depend on the preprocessor. Consumers ask Networking::kHttpTransportAvailable
    # instead, which is an exported constant the compiler checks.
    message(STATUS "Added HTTP transport: libcurl")
else()
    target_sources(Mila
        PUBLIC
            FILE_SET module_files
            TYPE CXX_MODULES FILES
                "Src/Networking/Transports/HttpTransportBackend.Null.ixx"
    )

    message(STATUS "Added HTTP transport: none (caller supplies one, or install from disk)")
endif()

# ----------------------------------------------------------------------------
# Mila::Agents -- a model at work in a program, with its session, its tools and the
# loop that runs their calls (Specifications/Direction/Direction.md 3.2). Nothing else in the
# library imports it (Publishing/hooks/check_layers.py).
# ----------------------------------------------------------------------------
target_sources(Mila
    PUBLIC
        FILE_SET module_files
        TYPE CXX_MODULES FILES
            "Src/Agents/Images/ImageDetails.ixx"
            "Src/Agents/Images/ImageDecoder.ixx"
            "Src/Agents/Tools/ToolNeeds.ixx"
            "Src/Agents/Tools/ResultOrigin.ixx"
            "Src/Agents/Tools/ToolResult.ixx"
            "Src/Agents/Tools/ExposureSource.ixx"
            "Src/Agents/Grants/FolderAccess.ixx"
            "Src/Agents/Grants/GrantFolder.ixx"
            "Src/Agents/Grants/FolderEntry.ixx"
            "Src/Agents/Grants/GrantPathForm.ixx"
            "Src/Agents/Grants/GrantPath.ixx"
            "Src/Agents/Grants/GrantFile.ixx"
            "Src/Agents/Grants/GrantRefusal.ixx"
            "Src/Agents/Programs/ProgramRequest.ixx"
            "Src/Agents/Programs/ProgramResult.ixx"
            "Src/Agents/Programs/ProgramFolders.ixx"
            "Src/Agents/Programs/ContainedRun.ixx"
            "Src/Agents/Programs/ProgramContainer.ixx"
            "Src/Agents/Grants/ResultRoom.ixx"
            "Src/Agents/Grants/ToolGrant.ixx"
            "Src/Agents/Tools/Tool.ixx"
            "Src/Agents/ProvidedTools/FileTools.ixx"
            "Src/Agents/ProvidedTools/HtmlText.ixx"
            "Src/Agents/ProvidedTools/WebPageReader.ixx"
            "Src/Agents/Tools/ToolQuestion.ixx"
            "Src/Agents/Tools/ToolAnswer.ixx"
            "Src/Agents/Tools/ToolPermission.ixx"
            "Src/Agents/Tools/ArgumentCondition.ixx"
            "Src/Agents/Tools/ToolRule.ixx"
            "Src/Agents/Tools/ToolRules.ixx"
            "Src/Agents/Tools/ToolDecision.ixx"
            "Src/Agents/Tools/ToolOutcome.ixx"
            "Src/Agents/Tools/ArgumentSchema.ixx"
            "Src/Agents/Tools/ToolGate.ixx"
            "Src/Agents/AgentEvent.ixx"
            "Src/Agents/AgentLimits.ixx"
            "Src/Agents/RepetitionGuard.ixx"
            "Src/Agents/CompactionOutcome.ixx"
            "Src/Agents/CompactionPolicy.ixx"
            "Src/Agents/Response.ixx"
            "Src/Agents/SamplingOverride.ixx"
            "Src/Agents/Session.ixx"
            "Src/Agents/TurnPriority.ixx"
            "Src/Agents/SharedModel.ixx"
            "Src/Agents/Agent.ixx"
)

# A program that makes an agent instantiates the model templates of every family, past
# MSVC's section limit (C1128). C++ alone: nvcc would read the flag as an input file.
if(MSVC)
    target_compile_options( Mila PUBLIC $<$<COMPILE_LANGUAGE:CXX>:/bigobj> )
endif()

# The bodies of plain classes whose interfaces every importer reads: an edit to a body rebuilds this file alone,
# not everything that imports Mila. The handle's file is where every family's model is instantiated.
target_sources(Mila
    PRIVATE
        "Src/Utils/Implementation/FilePath.cpp"
        "Src/Logging/Implementation/Logger.cpp"
        "Src/Dnn/Compute/ExecutionContext/Implementation/PrefillKeyBounds.cpp"
        "Src/Dnn/Compute/Registry/Implementation/DeviceRegistry.cpp"
        "Src/Data/Tokenizers/Implementation/UnicodeClass.cpp"
        "Src/Data/Tokenizers/Bpe/Implementation/BpePreTokenizer.cpp"
        "Src/Dnn/Serialization/Implementation/MappedFilePrefetch.cpp"
        "Src/Dnn/Serialization/Implementation/ParallelFileReader.cpp"
        "Src/Deployment/Implementation/InstalledModel.cpp"
        "Src/Deployment/Implementation/ModelHandle.cpp"
        "Src/Deployment/Implementation/PublishedModelFit.cpp"
        "Src/Deployment/Implementation/DeploymentChoice.cpp"
        "Src/Distribution/Implementation/Environment.cpp"
        "Src/Distribution/Implementation/PublishedModel.cpp"
        "Src/Distribution/Implementation/LocalDirectoryHub.cpp"
        "Src/Distribution/Implementation/TransferLock.cpp"
        "Src/Networking/Implementation/HttpClient.cpp"
        "Src/Networking/Implementation/HttpReplyReader.cpp"
        "Src/Agents/Implementation/Agent.cpp"
        "Src/Agents/Implementation/SharedModel.cpp"
        "Src/Agents/Images/Implementation/ImageDetails.cpp"
        "Src/Agents/Images/Implementation/ImageDecoder.cpp"
        "Src/Agents/ProvidedTools/Implementation/WebPageReader.cpp"
)

# ----------------------------------------------------------------------------
# Mila::Agents -- the system's picture decoder (Messages.md 4)
#
# Windows' own and macOS's own. Linux's (libjpeg-turbo and libpng) is not written: until it is, a picture is refused there
# by name.
# ----------------------------------------------------------------------------
if(WIN32)
    target_sources(Mila PRIVATE "Src/Agents/Images/Implementation/ImageDecoder.Windows.cpp")
    target_link_libraries(Mila PRIVATE ole32 windowscodecs)
elseif(APPLE)
    target_sources(Mila PRIVATE "Src/Agents/Images/Implementation/ImageDecoder.Apple.cpp")
    target_link_libraries(Mila PRIVATE "-framework CoreFoundation" "-framework CoreGraphics" "-framework ImageIO")
else()
    target_sources(Mila PRIVATE "Src/Agents/Images/Implementation/ImageDecoder.Absent.cpp")
endif()

# ----------------------------------------------------------------------------
# Mila::Agents -- the file calls a tool's grant makes
#
# Agents.GrantFileSystem has four candidate source files and exactly one is compiled, as
# Networking.HttpTransportBackend does. Windows, macOS and Linux hold a tool to its folders, each by
# its own calls; elsewhere every call refuses, so no folder can be granted where none can be enforced
# (ToolCalling.md 3.4).
# ----------------------------------------------------------------------------
if(WIN32)
    target_sources(Mila
        PUBLIC
            FILE_SET module_files
            TYPE CXX_MODULES FILES
                "Src/Agents/Grants/GrantFileSystem.Windows.ixx"
    )

    # NtCreateFile: creating a name inside a folder already opened, rather than by walking a path again.
    target_link_libraries(Mila PRIVATE ntdll)
elseif(APPLE)
    target_sources(Mila
        PUBLIC
            FILE_SET module_files
            TYPE CXX_MODULES FILES
                "Src/Agents/Grants/GrantFileSystem.Apple.ixx"
    )
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_sources(Mila
        PUBLIC
            FILE_SET module_files
            TYPE CXX_MODULES FILES
                "Src/Agents/Grants/GrantFileSystem.Linux.ixx"
    )
else()
    target_sources(Mila
        PUBLIC
            FILE_SET module_files
            TYPE CXX_MODULES FILES
                "Src/Agents/Grants/GrantFileSystem.Null.ixx"
    )
endif()

# ----------------------------------------------------------------------------
# Mila::Agents -- the container a grant runs programs through (ContainedPrograms.md 4.11)
#
# A tool's programs run in Microsoft's MXC container, loaded at run time from a file the application
# carries, never linked. Running commands is on by default on every platform (ContainedPrograms.md
# decision 16), so every build carries MXC: Agents.MxcProgramContainer has three candidate source files and
# exactly one is compiled, Windows' or macOS's; Linux's half is ContainedPrograms.md phase 4. Agents.SecondNameWatch and Agents.ToolDesktop are plain Windows.
# ----------------------------------------------------------------------------

# MXC's library for this platform, from Lib/Deps/mxc: on Windows an unrouted build of Mila's own, on macOS and
# Linux Microsoft's (ContainedPrograms.md 4.10, decision 13). Copied beside mila-session and carried by its
# package with MXC's licence. A developer may name another file; an empty value returns to the default.
if(WIN32 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|x86_64)$")
    set(mila_mxc_default "${CMAKE_CURRENT_SOURCE_DIR}/Deps/mxc/windows-x64/mxc_ffi.dll")
elseif(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$")
    set(mila_mxc_default "${CMAKE_CURRENT_SOURCE_DIR}/Deps/mxc/macos-arm64/libmxc_ffi.dylib")
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    set(mila_mxc_default "${CMAKE_CURRENT_SOURCE_DIR}/Deps/mxc/linux-x64/libmxc_ffi.so")
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
    set(mila_mxc_default "${CMAKE_CURRENT_SOURCE_DIR}/Deps/mxc/linux-arm64/libmxc_ffi.so")
else()
    set(mila_mxc_default "")
endif()

set(MILA_MXC_LIBRARY "" CACHE FILEPATH "MXC's library for this platform, carried beside mila-session (Lib/Deps/mxc).")

if(NOT MILA_MXC_LIBRARY)
    set(MILA_MXC_LIBRARY "${mila_mxc_default}" CACHE FILEPATH "MXC's library for this platform, carried beside mila-session (Lib/Deps/mxc)." FORCE)
endif()

if(NOT MILA_MXC_LIBRARY OR NOT EXISTS "${MILA_MXC_LIBRARY}")
    message(WARNING "No MXC library for this platform (${CMAKE_SYSTEM_NAME} ${CMAKE_SYSTEM_PROCESSOR}) in Lib/Deps/mxc: Mila runs no commands here.")
endif()

# The switch this replaces; a cache that still holds it would only mislead.
unset(MILA_ENABLE_MXC CACHE)

if(WIN32)
    target_sources(Mila
        PUBLIC
            FILE_SET module_files
            TYPE CXX_MODULES FILES
                "Src/Agents/Programs/SecondNameWatch.ixx"
                "Src/Agents/Programs/ToolDesktop.ixx"
    )
endif()

if(WIN32)
    target_sources(Mila
        PUBLIC
            FILE_SET module_files
            TYPE CXX_MODULES FILES
                "Src/Agents/Programs/MxcProgramContainer.Windows.ixx"
    )

    # The person's local application data folder, asked of the shell (SHGetKnownFolderPath).
    target_link_libraries(Mila PRIVATE shell32 ole32)

    # The program that runs a program Mila built in a console window of its own (Apps/Assistant/AssistantProjects.md 4.6.1), or
    # a program with a window beside Mila (Apps/Assistant/AssistantWindowPrograms.md 5). An application carries it beside MXC's
    # library.
    add_executable(mila-program-host
        "Src/Agents/Programs/Host/main.Windows.cpp"
        "Src/Agents/Programs/Host/Beside.Windows.cpp")
    set_target_properties(mila-program-host PROPERTIES CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF
        CXX_SCAN_FOR_MODULES OFF RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/ProgramHost")
    target_link_libraries(mila-program-host PRIVATE advapi32 user32 gdi32 dwmapi)

    message(STATUS "Added program container: MXC, loaded at run time")
elseif(APPLE)
    target_sources(Mila
        PUBLIC
            FILE_SET module_files
            TYPE CXX_MODULES FILES
                "Src/Agents/Programs/MxcProgramContainer.Apple.ixx"
                "Src/Networking/PublicProxy.ixx"
        PRIVATE
            "Src/Agents/Programs/Implementation/MxcProgramContainer.Apple.cpp"
            "Src/Networking/Implementation/PublicProxy.Posix.cpp"
    )

    # The program that starts each run and ends it when Mila is gone (ContainedPrograms.md 11.1). An application
    # carries it beside MXC's library, and so does the build, for the tests.
    add_executable(mila-program-host "Src/Agents/Programs/Host/main.cpp")
    set_target_properties(mila-program-host PROPERTIES CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF
        CXX_SCAN_FOR_MODULES OFF RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/ProgramHost")

    if(EXISTS "${MILA_MXC_LIBRARY}")
        add_custom_command(TARGET mila-program-host POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${MILA_MXC_LIBRARY}" "$<TARGET_FILE_DIR:mila-program-host>/libmxc_ffi.dylib"
            VERBATIM)
    endif()

    message(STATUS "Added program container: MXC, loaded at run time by mila-program-host")
else()
    target_sources(Mila
        PUBLIC
            FILE_SET module_files
            TYPE CXX_MODULES FILES
                "Src/Agents/Programs/MxcProgramContainer.Absent.ixx"
    )

    message(STATUS "Added program container: none")
endif()

# ----------------------------------------------------------------------------
# ROCm backend Modules
# ----------------------------------------------------------------------------
if(MILA_HAS_ROCM)
    target_sources(Mila
        PUBLIC
            FILE_SET rocm_modules
               TYPE CXX_MODULES FILES
                "Src/Dnn/Compute/Devices/Rocm/RocmExecutionContext.ixx"
                "Src/Dnn/Compute/Devices/Rocm/RocmMemoryResource.ixx"
                "Src/Dnn/Compute/Devices/Rocm/Tensors/RocmTensorTraits.ixx"
    )
    
    target_link_libraries( Mila PUBLIC 
        hip::host
        roc::rocblas
    )
    
    target_compile_definitions( Mila PUBLIC MILA_HAS_ROCM )

    message(STATUS "Added ROCm backend modules")
endif()

# ============================================================================
# Interface Component Targets (for user convenience)
# ============================================================================

# Convenience "everything" target
add_library(Mila::Mila ALIAS Mila)

# CPU component
if(MILA_HAS_CPU)
    add_library(Mila_Cpu INTERFACE)
    target_link_libraries(Mila_Cpu INTERFACE Mila)
    add_library(Mila::Cpu ALIAS Mila_Cpu)
endif()

# CUDA component
if(MILA_HAS_CUDA)
    add_library(Mila_Cuda INTERFACE)
    target_link_libraries(Mila_Cuda INTERFACE Mila)
    add_library(Mila::Cuda ALIAS Mila_Cuda)
endif()

# Metal component
if(MILA_HAS_METAL)
    add_library(Mila_Metal INTERFACE)
    target_link_libraries(Mila_Metal INTERFACE Mila)
    add_library(Mila::Metal ALIAS Mila_Metal)
endif()

# ROCm component
if(MILA_HAS_ROCM)
    add_library(Mila_Rocm INTERFACE)
    target_link_libraries(Mila_Rocm INTERFACE Mila)
    add_library(Mila::Rocm ALIAS Mila_Rocm)
endif()

# PUBLIC, not PRIVATE: Mila is a STATIC library, so a find_package consumer must
# resolve miniz's mz_zip_* symbols (referenced by ZipSerializer) at its own final
# link. Header propagation for the recompiled module is set up just below.
target_link_libraries( Mila
  PUBLIC
    miniz
    #sentencepiece-static
)

# ZipSerializer.ixx is re-exported by Mila.ixx, so every consumer recompiles it; it
# includes <miniz.h>, which is multi-header (pulls miniz_common/_tdef/_tinfl/_zip.h)
# plus a generated miniz_export.h in miniz's build dir. Propagate both the source and
# build include dirs so a subproject consumer's recompile resolves them.
target_include_directories( Mila INTERFACE
    $<BUILD_INTERFACE:${miniz_SOURCE_DIR}>
    $<BUILD_INTERFACE:${miniz_BINARY_DIR}>
)

# =============================================================================
# Versioning
# =============================================================================

# The version is parsed from Version.txt into project(VERSION ...) at the repo
# root, which populates PROJECT_VERSION_* here. The prerelease label cannot live
# in project(VERSION) (CMake accepts only numeric major.minor.patch), so it is
# carried in MILA_PRERELEASE_TAG (also set at the root).
#
# Both are defined for the one file that reads them, and never for the target: the
# counter in the label is raised before every commit, and a definition on the target
# is on the command line of every file of Mila and of whatever links it, the CUDA
# kernels included, so each raise would compile all of them again.
target_sources(Mila PRIVATE "Src/Implementation/Version.cpp")

set_source_files_properties("Src/Implementation/Version.cpp"
    PROPERTIES
        COMPILE_DEFINITIONS "MILA_VERSION_MAJOR=${PROJECT_VERSION_MAJOR};MILA_VERSION_MINOR=${PROJECT_VERSION_MINOR};MILA_VERSION_PATCH=${PROJECT_VERSION_PATCH};MILA_VERSION_PRERELEASE_TAG=\"${MILA_PRERELEASE_TAG}\"")

# =============================================================================
# Additional Targets and Subdirectories
# =============================================================================

# Generate documentation with Doxygen (opt-in: Doxygen is a hard requirement of the Docs target)
if(MILA_ENABLE_DOCS)
    add_subdirectory( Docs )
endif()

# The measurement harness the tests and Tools/ContextProfile share. Outside the Tools gate
# below, since the tests build without the tools.
if(MILA_ENABLE_TOOLS OR MILA_ENABLE_TESTING)
    add_subdirectory( Tools/Measurement )
endif()

# Developer tooling (tokenize.exe, the mila CLI, ExportArtifact). Defaults to
# PROJECT_IS_TOP_LEVEL; the option exists so a top-level build that packages nothing
# from Tools (the wheel presets) can drop it.
if(MILA_ENABLE_TOOLS)
    add_subdirectory( Tools )
endif()

# The runtime's Python binding surface: a runtime-adjacent projection of Mila into
# Python (module `Mila.Bindings`), consumer-blind -- consumed by the MIS server and by
# the parity/converter tooling alike, so it is a peer of the runtime, not an adaptor.
if(MILA_ENABLE_PYTHON_BINDINGS)
    add_subdirectory( Bindings/Python )
endif()

# mila-store, the model store from the shell. It needs only the store and the hub, so it builds on any backend.
if(MILA_ENABLE_APPS)
    add_subdirectory( Store )
endif()

if(MILA_ENABLE_PROFILING)
    add_subdirectory(Profiling)
endif()

if(MILA_ENABLE_TESTING)
    add_subdirectory(Tests)
endif()

if(MILA_ENABLE_SAMPLES)
     message(STATUS "MILA_ENABLE_SAMPLES is ON - adding Samples subdirectory")
     add_subdirectory(Samples)
else()
    message(STATUS "MILA_ENABLE_SAMPLES is OFF - skipping Samples")
endif()
