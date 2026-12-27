# The test program for a program with a window run beside Mila (Apps/Assistant/AssistantWindowPrograms.md 9): a plain Win32
# calculator, built for the tests only and never shipped. Windows only, where a window program runs beside Mila.

add_executable( mila-test-calculator WIN32 "Calculator.cpp" )
target_compile_definitions( mila-test-calculator PRIVATE UNICODE _UNICODE )
target_link_libraries( mila-test-calculator PRIVATE user32 shell32 )
