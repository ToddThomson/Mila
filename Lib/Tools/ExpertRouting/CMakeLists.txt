# Which experts a model routes each token to, recorded for expert_cache_report.py (Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md 7).
add_executable( mila-expert-routing
    "ExpertRoutingRecorder.cpp" )

set_target_properties( mila-expert-routing PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

target_link_libraries( mila-expert-routing PRIVATE Mila )
