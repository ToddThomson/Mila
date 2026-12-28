# Gives mila-store names no single Windows code page holds, and looks for each in its answer.
foreach(name IN ITEMS "日本語" "ελληνικά")
    execute_process(COMMAND "${PROGRAM}" show "${name}" ERROR_VARIABLE answer RESULT_VARIABLE result ENCODING UTF-8)
    string(FIND "${answer}" "${name} is not installed" found)

    if(NOT result EQUAL 1 OR found EQUAL -1)
        message(FATAL_ERROR "'${name}' did not arrive whole (exit code ${result}): ${answer}")
    endif()
endforeach()
