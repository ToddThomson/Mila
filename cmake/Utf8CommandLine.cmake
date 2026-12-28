# Windows converts a program's arguments to the process's code page before main() reads them, and the default one holds a
# single alphabet, so a model or folder named in another arrives as question marks. The manifest makes UTF-8 this process's
# code page (Windows 10 1903 and later), which also makes a std::filesystem::path of an argument right. macOS and Linux
# pass UTF-8 already.
set(MILA_UTF8_MANIFEST "${CMAKE_CURRENT_LIST_DIR}/Utf8CommandLine.manifest")

function(mila_utf8_command_line target)
    if(MSVC)
        target_sources(${target} PRIVATE "${MILA_UTF8_MANIFEST}")
    endif()
endfunction()
