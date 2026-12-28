# The `mila-store` command. Named in lower case with hyphens because it is what a user types,
# not a target style (Specifications/Notebooks/MilaCommandLineReview.md section 4.1).
add_executable( mila-store
    "main.cpp"
)

target_compile_features( mila-store PRIVATE cxx_std_23 )

# Mila usage is confined to the module interface unit; main.cpp only imports it. Same
# arrangement as ExportArtifact and ProfileModel -- MSVC raises C2079 when a plain .cpp
# consumer instantiates Mila templates directly.
target_sources( mila-store
PUBLIC
    FILE_SET module_files
    TYPE CXX_MODULES FILES
        "Store.ixx"
)

mila_utf8_command_line( mila-store )

# Beside mila-chat at the build root, so the commands a user runs sit in one directory.
set_target_properties( mila-store PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

# Importing Mila alone emits enough COMDAT sections into Store.ixx.obj to cross MSVC's 65535-section
# object limit (C1128). /bigobj widens the COFF section count; it changes no code generation.
# MSVC-only: clang has no such limit.
if(MSVC)
    target_compile_options( mila-store PRIVATE /bigobj )
endif()

target_link_libraries( mila-store PRIVATE
    Mila
)

# The name comes back in the refusal, so it is seen to have arrived whole.
if(PROJECT_IS_TOP_LEVEL)
    add_test(
        NAME mila_store_keeps_a_name_outside_the_code_page
        COMMAND ${CMAKE_COMMAND} -D "PROGRAM=$<TARGET_FILE:mila-store>" -P "${CMAKE_CURRENT_SOURCE_DIR}/Tests/NameOutsideTheCodePage.cmake"
    )
endif()
