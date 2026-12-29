# Assistant.FilePlace asks the system whether a file the person attaches is on this computer (Messages.md 8.1). Windows' is
# written; macOS's and Linux's are not, and take no file until they are. Included by the session and by its tests.
if( WIN32 )
    set( MILA_SESSION_FILE_PLACE "Src/Tools/Assistant.FilePlace.Windows.ixx" )
else()
    set( MILA_SESSION_FILE_PLACE "Src/Tools/Assistant.FilePlace.Absent.ixx" )
endif()
