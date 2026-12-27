add_executable( Drafting
    "Drafting.cpp"
)

target_compile_features( Drafting PRIVATE cxx_std_23 )

# The network instantiation lives in the module interface unit; Drafting.cpp only imports it, as in ContextProfile.
target_sources( Drafting
PUBLIC
    FILE_SET module_files
    TYPE CXX_MODULES FILES
        "Drafting.ixx"
)

set_target_properties( Drafting PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

target_compile_definitions( Drafting PRIVATE MILA_DATA_DIR="${MILA_DATA_DIR}" )

target_link_libraries( Drafting PRIVATE
    Mila
    MilaMeasurement
)

if(MSVC)
    target_compile_options( Drafting PRIVATE /bigobj )
endif()

# What Qwen 4's draft head reads, recorded for qwen4_draft_acceptance.py (Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md, decision 7).
add_executable( mila-qwen4-draft-recorder
    "Qwen4DraftRecorder.cpp" )

set_target_properties( mila-qwen4-draft-recorder PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

target_link_libraries( mila-qwen4-draft-recorder PRIVATE Mila )

# What checking several drafted tokens in one Qwen 4 pass costs, along a recorded reply (the same decision).
add_executable( mila-qwen4-verify-cost
    "Qwen4VerifyCost.cpp" )

set_target_properties( mila-qwen4-verify-cost PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

target_link_libraries( mila-qwen4-verify-cost PRIVATE Mila )

if(MSVC)
    target_compile_options( mila-qwen4-verify-cost PRIVATE /bigobj )
endif()

# Qwen 4's replies with and without its draft head, through the model's own loop (the same decision).
add_executable( mila-qwen4-draft-rate
    "Qwen4DraftRate.cpp" )

set_target_properties( mila-qwen4-draft-rate PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

target_link_libraries( mila-qwen4-draft-rate PRIVATE Mila )

if(MSVC)
    target_compile_options( mila-qwen4-draft-rate PRIVATE /bigobj )
endif()
