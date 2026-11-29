# Assistant.FolderWatcher has one candidate file per platform, each watching a Project Explorer's root by that operating
# system's own mechanism (AssistantProjects.md 4.4): ReadDirectoryChangesW on Windows, FSEvents on macOS and inotify on
# Linux. Included by the session and by its tests. Sets MILA_SESSION_FOLDER_WATCHER, relative to this folder, and
# MILA_SESSION_FOLDER_WATCHER_LIBRARIES.
if( WIN32 )
    set( MILA_SESSION_FOLDER_WATCHER "Src/Explorer/Assistant.FolderWatcher.Windows.ixx" )
    set( MILA_SESSION_FOLDER_WATCHER_LIBRARIES "" )
elseif( APPLE )
    set( MILA_SESSION_FOLDER_WATCHER "Src/Explorer/Assistant.FolderWatcher.Apple.ixx" )
    set( MILA_SESSION_FOLDER_WATCHER_LIBRARIES "-framework CoreServices" )
else()
    set( MILA_SESSION_FOLDER_WATCHER "Src/Explorer/Assistant.FolderWatcher.Linux.ixx" )
    set( MILA_SESSION_FOLDER_WATCHER_LIBRARIES "" )
endif()
