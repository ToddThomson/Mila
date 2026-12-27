# How far each weight format moves a model's next-token distribution from BF16's (Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md 9.2).
add_executable( mila-quantization-divergence
    "QuantizationDivergence.cpp" )

set_target_properties( mila-quantization-divergence PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

target_link_libraries( mila-quantization-divergence PRIVATE Mila )
