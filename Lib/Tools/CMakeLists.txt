# Mila Tools CMakeLists.txt
add_subdirectory( Tokenize )

# What a Mac's GPU reports, and whether Mila's kernels compile on it (Specifications/Dnn/Compute/Devices/Metal/MetalBackend.md).
if(MILA_HAS_METAL)
    add_subdirectory( MetalMatrixTiming )
    add_subdirectory( MetalModelTiming )
    add_subdirectory( MetalReport )
endif()

# Artifact export needs a built, weights-loaded model to read quantized weights off
# the device, so it is CUDA-only.
if(MILA_ENABLE_CUDA)
    add_subdirectory( ExportArtifact )
endif()

# The context profile measures real models on a real card (Specifications/Tools/ContextProfile.md), so it is
# CUDA-only for the same reason.
if(MILA_ENABLE_CUDA)
    add_subdirectory( ContextProfile )
endif()

# A conversation's state saved and restored, and the master's wait over a working agent
# (Specifications/Apps/Assistant/AssistantMasterSession.md 8.4), on either device.
if(MILA_ENABLE_CUDA OR MILA_HAS_METAL)
    add_subdirectory( SavedStateTiming )
endif()

# How long a reply takes to start deep in a conversation, and in which components (Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md 9),
# on either device.
if(MILA_ENABLE_CUDA OR MILA_HAS_METAL)
    add_subdirectory( ReplyLatency )
endif()

# Whether a draft model pays on a target (Specifications/Dnn/Models/Gemma/Gemma4Mtp.md section 5.1), timed on a real card.
if(MILA_ENABLE_CUDA)
    add_subdirectory( Drafting )
endif()

# Several agents decoded as one batch against the same agents taking turns (Specifications/Direction/DynamicDeployment.md 14.6).
if(MILA_ENABLE_CUDA)
    add_subdirectory( AgentBatch )
endif()

# Which experts a model routes each token to, for sizing the expert cache (Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md 7).
if(MILA_ENABLE_CUDA)
    add_subdirectory( ExpertRouting )
endif()

# How far each weight format moves a model from BF16 (Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md 9.2).
if(MILA_ENABLE_CUDA)
    add_subdirectory( QuantizationDivergence )
endif()

# What a compressed KV cache would cost a model at depth (Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md 9.9).
if(MILA_ENABLE_CUDA)
    add_subdirectory( KvCacheDivergence )
endif()
