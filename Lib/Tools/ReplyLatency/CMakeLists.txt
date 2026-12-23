# Through the library, so that a time is what an application gets from ModelHandle.
add_executable( mila-reply-latency
    "ReplyLatency.cpp" )

set_target_properties( mila-reply-latency PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

target_link_libraries( mila-reply-latency PRIVATE Mila )
