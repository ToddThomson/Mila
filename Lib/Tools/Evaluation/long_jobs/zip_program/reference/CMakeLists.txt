# Stands in for a correct program so that the hidden checks can be proven: Python's zipfile behind the same command line.
cmake_minimum_required(VERSION 3.20)
project(zipper NONE)
enable_testing()
configure_file(zipper.py ${CMAKE_BINARY_DIR}/zipper COPYONLY FILE_PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE)
add_test(NAME usage COMMAND sh -c "${CMAKE_BINARY_DIR}/zipper; test $? -eq 2")
