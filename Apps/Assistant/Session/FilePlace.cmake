# Assistant.FilePlace asks the system whether a file the person attaches is on this computer (Messages.md 8.1). Windows'
# and macOS's are written; Linux's is not, and takes no file until it is. Included by the session and by its tests.
if( WIN32 )
    set( MILA_SESSION_FILE_PLACE "Src/Tools/Assistant.FilePlace.Windows.ixx" )
elseif( APPLE )
    set( MILA_SESSION_FILE_PLACE "Src/Tools/Assistant.FilePlace.Apple.ixx" )
else()
    set( MILA_SESSION_FILE_PLACE "Src/Tools/Assistant.FilePlace.Absent.ixx" )
endif()
