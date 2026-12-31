# Mila Assistant's tests: its settings file, licence, prompt and workspace store (AssistantInterface.md 5.5 and 8, MilaAssistant.md
# 3.7), which need no model.
set(CMAKE_CXX_SCAN_FOR_MODULES ON)

include( GoogleTest )
include( "${CMAKE_CURRENT_SOURCE_DIR}/../KeyStore.cmake" )
include( "${CMAKE_CURRENT_SOURCE_DIR}/../FolderWatcher.cmake" )
include( "${CMAKE_CURRENT_SOURCE_DIR}/../FilePlace.cmake" )
include( "${CMAKE_CURRENT_SOURCE_DIR}/../CommandShell.cmake" )

add_executable( AssistantSessionTests
    "SettingsFile.cpp"
    "PromptFile.cpp"
    "MilaLicense.cpp"
    "ConversationSummary.cpp"
    "Creations.cpp"
    "ExposureRecord.cpp"
    "SearchKeyStore.cpp"
    "ConversationStore.cpp"
    "StoredContent.cpp"
    "AttachedPictures.cpp"
    "ProjectStore.cpp"
    "ProjectsFolder.cpp"
    "Journal.cpp"
    "ProjectPlacement.cpp"
    "ChatNaming.cpp"
    "Places.cpp"
    "SoughtWords.cpp"
    "ContentMarks.cpp"
    "SearchReach.cpp"
    "SearchResults.cpp"
    "WorkspaceSearch.cpp"
    "Offers.cpp"
    "CallSituation.cpp"
    "WorkspaceChanges.cpp"
    "Understanding.cpp"
    "PlantedNote.cpp"
    "AppLines.cpp"
    "SuggestedInstructions.cpp"
    "SetupSteps.cpp"
    "CommandTool.cpp"
    "RoundRecord.cpp"
    "PersonRecord.cpp"
    "TaskPlan.cpp"
    "ProjectPlan.cpp"
    "ProjectExplorer.cpp"
    "ProgramRunner.cpp"
    "ProgramKind.cpp"
    "WindowRuns.cpp"
    "ProgramTool.cpp"
    "GitStatus.cpp"
    "ProjectHistory.cpp"
    "MilaFolder.cpp"
    "ChangeRecorder.cpp"
    "ProjectData.cpp"
    "RecordMaker.cpp"
    "DataTools.cpp"
    "AppChanges.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Settings/Implementation/MilaLicense.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Implementation/ConversationSummary.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Implementation/Creations.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Implementation/ExposureRecord.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Store/Implementation/ConversationStore.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Store/Implementation/ProjectStore.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Store/Implementation/Journal.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Store/Implementation/ProjectPlacement.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Store/Implementation/StoreFile.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Store/Implementation/ChatPictures.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Store/Implementation/StoredContent.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Store/Implementation/StoredTime.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Store/Implementation/ContentMarks.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Tools/Implementation/AttachedPictures.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Store/Implementation/RoundRecord.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Store/Implementation/PersonRecord.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Store/Implementation/ProjectPlan.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Tools/Implementation/Places.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Tools/Implementation/SoughtWords.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Tools/Implementation/SearchReach.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Tools/Implementation/SearchResults.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Tools/Implementation/WorkspaceSearch.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Tools/Implementation/Offers.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Tools/Implementation/CallSituation.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Tools/Implementation/WorkspaceChanges.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Tools/Implementation/Understanding.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Tools/Implementation/AppLines.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Tools/Implementation/SuggestedInstructions.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Tools/Implementation/ProgramResults.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Tools/Implementation/ProgramTool.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Explorer/Implementation/IgnoreRules.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Explorer/Implementation/ProjectTree.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Explorer/Implementation/ProjectPrograms.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Explorer/Implementation/ProjectExplorer.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Explorer/Implementation/BuildIdentity.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Explorer/Implementation/ProgramKind.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Explorer/Implementation/WindowRuns.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Explorer/Implementation/ProgramRunner.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Explorer/Implementation/GitStatus.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/History/Implementation/ProjectHistory.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/History/Implementation/MilaFolder.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/History/Implementation/ChangeRecorder.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Data/Implementation/FilesConnector.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Data/Implementation/ProjectData.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Data/Implementation/ProjectApp.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Data/Implementation/RecordMaker.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Data/Implementation/DataTools.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Data/Implementation/AppChanges.cpp"
)

# The library's test pictures.
set_source_files_properties( "AttachedPictures.cpp" PROPERTIES
    COMPILE_DEFINITIONS "MILA_TEST_PICTURES_DIR=\"${CMAKE_SOURCE_DIR}/Lib/Tests/Agents/Pictures\"" )

# BASE_DIRS is explicit because a module file set otherwise roots itself at this directory, and the modules being tested
# are the session's own.
target_sources( AssistantSessionTests
PRIVATE
    FILE_SET module_files
    TYPE CXX_MODULES
    BASE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/../Src"
    FILES
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Settings/Assistant.Settings.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Settings/Assistant.SettingsFile.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Settings/Assistant.MilaLicense.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Tools/Assistant.PromptTool.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Tools/Assistant.PromptPart.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Tools/Assistant.PromptFile.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Tools/Assistant.ChatNaming.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Tools/Assistant.Places.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Tools/Assistant.WordsFound.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Tools/Assistant.SoughtWords.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Tools/Assistant.SearchPiece.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Tools/Assistant.SearchItem.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Tools/Assistant.SearchReach.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Tools/Assistant.SearchResults.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Tools/Assistant.SearchedFrom.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Tools/Assistant.WorkspaceSearch.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Tools/Assistant.Offers.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Tools/Assistant.WorkspaceTools.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Tools/Assistant.UnaskedRule.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Tools/Assistant.CallSituation.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Tools/Assistant.WorkspaceChanges.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Tools/Assistant.Understanding.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Tools/Assistant.AppLines.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Tools/Assistant.SuggestedInstructions.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Tools/Assistant.SetupSteps.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../${MILA_SESSION_COMMAND_SHELL}"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Tools/Assistant.CommandTool.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Tools/Assistant.ProgramResults.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Tools/Assistant.ProgramTool.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Tools/Assistant.TaskPlan.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Assistant.ConversationSummary.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Assistant.Creations.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Assistant.ExposureRecord.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Store/Assistant.ConversationStore.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Store/Assistant.ProjectStore.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Store/Assistant.Journal.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Store/Assistant.ProjectPlacement.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Store/Assistant.StoreFile.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Store/Assistant.ChatPictures.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Store/Assistant.StoredContent.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Store/Assistant.StoredTime.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Store/Assistant.ContentMarks.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Tools/Assistant.AttachedPictures.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../${MILA_SESSION_FILE_PLACE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Store/Assistant.WorkspaceFolder.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Store/Assistant.ProjectsFolder.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Store/Assistant.RoundRecord.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Store/Assistant.PersonRecord.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Store/Assistant.ProjectPlan.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../${MILA_SESSION_KEY_STORE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Explorer/Assistant.IgnoreRules.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Explorer/Assistant.ProjectTree.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Explorer/Assistant.ProjectPrograms.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Explorer/Assistant.ProjectExplorer.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Explorer/Assistant.BuildIdentity.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Explorer/Assistant.ProgramRunSetup.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Explorer/Assistant.ProgramKind.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Explorer/Assistant.WindowRuns.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Explorer/Assistant.ProgramRunner.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Explorer/Assistant.GitStatus.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/History/Assistant.VersionOrigin.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/History/Assistant.HistoryVersion.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/History/Assistant.FileChange.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/History/Assistant.ProjectHistory.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/History/Assistant.MilaFolder.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/History/Assistant.ChangeRecorder.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Data/Assistant.Connector.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Data/Assistant.FilesConnector.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Data/Assistant.ProjectData.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Data/Assistant.ProjectApp.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Data/Assistant.RecordMaker.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Data/Assistant.DataTools.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Src/Data/Assistant.AppChanges.ixx"
        "${CMAKE_CURRENT_SOURCE_DIR}/../${MILA_SESSION_FOLDER_WATCHER}"
)

set_target_properties( AssistantSessionTests PROPERTIES
    CXX_STANDARD 23
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)

if( MSVC )
    target_compile_options( AssistantSessionTests PRIVATE /bigobj )
endif()

target_include_directories( AssistantSessionTests SYSTEM PRIVATE "${libgit2_SOURCE_DIR}/include" )

target_link_libraries( AssistantSessionTests PRIVATE Mila libgit2package gtest gtest_main ${MILA_SESSION_KEY_STORE_LIBRARIES}
    ${MILA_SESSION_FOLDER_WATCHER_LIBRARIES} )

gtest_discover_tests( AssistantSessionTests
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    PROPERTIES
        VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)
