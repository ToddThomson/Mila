# Assistant.CommandShell has two candidate files, the shell a command runs in: Windows PowerShell, or zsh everywhere else
# (ContainedPrograms.md 11.5). Included by the session and by its tests, which are built without it in a CPU-only build.
# Sets MILA_SESSION_COMMAND_SHELL, relative to this folder.
if( WIN32 )
    set( MILA_SESSION_COMMAND_SHELL "Src/Tools/Assistant.CommandShell.Windows.ixx" )
else()
    set( MILA_SESSION_COMMAND_SHELL "Src/Tools/Assistant.CommandShell.Posix.ixx" )
endif()
