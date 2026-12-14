# Through the library, so that a time is what an application gets from ModelHandle, Agent and SharedModel.
add_executable( mila-saved-state-timing
    "SavedStateTiming.cpp" )

set_target_properties( mila-saved-state-timing PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

target_link_libraries( mila-saved-state-timing PRIVATE Mila )
