# What a compressed KV cache costs a model's next-token distribution (Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md 9.9).
add_executable( mila-kv-cache-divergence
    "KvCacheDivergence.cpp" )

set_target_properties( mila-kv-cache-divergence PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

target_link_libraries( mila-kv-cache-divergence PRIVATE Mila )
