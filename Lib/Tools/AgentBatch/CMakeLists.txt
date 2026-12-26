# Several Qwen 4 agents decoded as one batch against the same agents taking turns (Specifications/Direction/DynamicDeployment.md 14.6).
add_executable( mila-agent-batch
    "AgentBatch.cpp" )

set_target_properties( mila-agent-batch PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

target_link_libraries( mila-agent-batch PRIVATE Mila MilaMeasurement )

if(MSVC)
    target_compile_options( mila-agent-batch PRIVATE /bigobj )
endif()
