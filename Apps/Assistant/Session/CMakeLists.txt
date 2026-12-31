# Mila Assistant's session process (Specifications/Apps/Assistant/MilaAssistant.md section 6.1): an agent and its session,
# spoken to as JSON lines on stdio by the window. It links the Mila library alone.
add_executable( mila-session
    "Src/main.cpp"
)

set_target_properties( mila-session PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

mila_utf8_command_line( mila-session )

target_sources( mila-session
PUBLIC
	FILE_SET module_files
       TYPE CXX_MODULES FILES
        "Src/Assistant.SessionProcess.ixx"
        "Src/Assistant.SessionProcessDetail.ixx"
        "Src/Assistant.ResidentAgent.ixx"
        "Src/Settings/Assistant.Settings.ixx"
        "Src/Settings/Assistant.SettingsFile.ixx"
        "Src/Settings/Assistant.MilaLicense.ixx"
        "Src/Tools/Assistant.PromptTool.ixx"
        "Src/Tools/Assistant.PromptPart.ixx"
        "Src/Tools/Assistant.PromptFile.ixx"
        "Src/Assistant.Models.ixx"
        "Src/Assistant.RoundTimer.ixx"
        "Src/Assistant.MemoryHolder.ixx"
        "Src/Store/Assistant.ConversationStore.ixx"
        "Src/Store/Assistant.ProjectStore.ixx"
        "Src/Store/Assistant.Journal.ixx"
        "Src/Store/Assistant.ProjectPlacement.ixx"
        "Src/Store/Assistant.StoreFile.ixx"
        "Src/Store/Assistant.ChatPictures.ixx"
        "Src/Store/Assistant.StoredContent.ixx"
        "Src/Store/Assistant.StoredTime.ixx"
        "Src/Store/Assistant.ContentMarks.ixx"
        "Src/Tools/Assistant.AttachedPictures.ixx"
        "Src/Store/Assistant.WorkspaceFolder.ixx"
        "Src/Store/Assistant.ProjectsFolder.ixx"
        "Src/Store/Assistant.RoundRecord.ixx"
        "Src/Store/Assistant.PersonRecord.ixx"
        "Src/Store/Assistant.ProjectPlan.ixx"
        "Src/Assistant.ConversationSummary.ixx"
        "Src/Assistant.Creations.ixx"
        "Src/Assistant.ExposureRecord.ixx"
        "Src/Tools/Assistant.CommandTool.ixx"
        "Src/Tools/Assistant.ProgramResults.ixx"
        "Src/Tools/Assistant.ProgramTool.ixx"
        "Src/Tools/Assistant.TaskPlan.ixx"
        "Src/Tools/Assistant.SetupSteps.ixx"
        "Src/Tools/Assistant.ChatNaming.ixx"
        "Src/Tools/Assistant.Places.ixx"
        "Src/Tools/Assistant.WordsFound.ixx"
        "Src/Tools/Assistant.SoughtWords.ixx"
        "Src/Tools/Assistant.SearchPiece.ixx"
        "Src/Tools/Assistant.SearchItem.ixx"
        "Src/Tools/Assistant.SearchReach.ixx"
        "Src/Tools/Assistant.SearchResults.ixx"
        "Src/Tools/Assistant.SearchedFrom.ixx"
        "Src/Tools/Assistant.WorkspaceSearch.ixx"
        "Src/Tools/Assistant.Offers.ixx"
        "Src/Tools/Assistant.WorkspaceTools.ixx"
        "Src/Tools/Assistant.UnaskedRule.ixx"
        "Src/Tools/Assistant.CallSituation.ixx"
        "Src/Tools/Assistant.WorkspaceChanges.ixx"
        "Src/Tools/Assistant.Understanding.ixx"
        "Src/Tools/Assistant.AppLines.ixx"
        "Src/Tools/Assistant.SuggestedInstructions.ixx"
        "Src/Settings/Assistant.SearchKeyFile.ixx"
        "Src/Tools/Assistant.WebSearch.ixx"
        "Src/Explorer/Assistant.IgnoreRules.ixx"
        "Src/Explorer/Assistant.ProjectTree.ixx"
        "Src/Explorer/Assistant.ProjectPrograms.ixx"
        "Src/Explorer/Assistant.ProjectExplorer.ixx"
        "Src/Explorer/Assistant.BuildIdentity.ixx"
        "Src/Explorer/Assistant.ProgramRunSetup.ixx"
        "Src/Explorer/Assistant.ProgramKind.ixx"
        "Src/Explorer/Assistant.WindowRuns.ixx"
        "Src/Explorer/Assistant.ProgramRunner.ixx"
        "Src/Explorer/Assistant.GitStatus.ixx"
        "Src/History/Assistant.VersionOrigin.ixx"
        "Src/History/Assistant.HistoryVersion.ixx"
        "Src/History/Assistant.FileChange.ixx"
        "Src/History/Assistant.ProjectHistory.ixx"
        "Src/History/Assistant.MilaFolder.ixx"
        "Src/History/Assistant.ChangeRecorder.ixx"
        "Src/Data/Assistant.Connector.ixx"
        "Src/Data/Assistant.FilesConnector.ixx"
        "Src/Data/Assistant.ProjectData.ixx"
        "Src/Data/Assistant.ProjectApp.ixx"
        "Src/Data/Assistant.RecordMaker.ixx"
        "Src/Data/Assistant.DataTools.ixx"
        "Src/Data/Assistant.AppChanges.ixx"
)

target_sources( mila-session PRIVATE
    "Src/Settings/Implementation/MilaLicense.cpp"
    "Src/Implementation/SessionProcess.cpp"
    "Src/Implementation/SessionProcess.Turn.cpp"
    "Src/Implementation/SessionProcess.Conversations.cpp"
    "Src/Implementation/SessionProcess.ChatTools.cpp"
    "Src/Implementation/SessionProcess.ProjectData.cpp"
    "Src/Implementation/SessionProcess.Search.cpp"
    "Src/Implementation/SessionProcess.Models.cpp"
    "Src/Implementation/SessionProcess.Onboarding.cpp"
    "Src/Implementation/SessionProcess.Settings.cpp"
    "Src/Implementation/SessionProcess.Workspace.cpp"
    "Src/Implementation/SessionProcess.Projects.cpp"
    "Src/Implementation/SessionProcess.Offers.cpp"
    "Src/Store/Implementation/ConversationStore.cpp"
    "Src/Store/Implementation/ProjectStore.cpp"
    "Src/Store/Implementation/Journal.cpp"
    "Src/Store/Implementation/ProjectPlacement.cpp"
    "Src/Store/Implementation/StoreFile.cpp"
    "Src/Store/Implementation/ChatPictures.cpp"
    "Src/Store/Implementation/StoredContent.cpp"
    "Src/Store/Implementation/StoredTime.cpp"
    "Src/Store/Implementation/ContentMarks.cpp"
    "Src/Tools/Implementation/AttachedPictures.cpp"
    "Src/Store/Implementation/RoundRecord.cpp"
    "Src/Store/Implementation/PersonRecord.cpp"
    "Src/Store/Implementation/ProjectPlan.cpp"
    "Src/Implementation/ConversationSummary.cpp"
    "Src/Implementation/Creations.cpp"
    "Src/Implementation/ExposureRecord.cpp"
    "Src/Tools/Implementation/Places.cpp"
    "Src/Tools/Implementation/SoughtWords.cpp"
    "Src/Tools/Implementation/SearchReach.cpp"
    "Src/Tools/Implementation/SearchResults.cpp"
    "Src/Tools/Implementation/WorkspaceSearch.cpp"
    "Src/Tools/Implementation/Offers.cpp"
    "Src/Tools/Implementation/CallSituation.cpp"
    "Src/Tools/Implementation/WorkspaceChanges.cpp"
    "Src/Tools/Implementation/Understanding.cpp"
    "Src/Tools/Implementation/AppLines.cpp"
    "Src/Tools/Implementation/SuggestedInstructions.cpp"
    "Src/Tools/Implementation/ProgramResults.cpp"
    "Src/Tools/Implementation/ProgramTool.cpp"
    "Src/Explorer/Implementation/IgnoreRules.cpp"
    "Src/Explorer/Implementation/ProjectTree.cpp"
    "Src/Explorer/Implementation/ProjectPrograms.cpp"
    "Src/Explorer/Implementation/ProjectExplorer.cpp"
    "Src/Explorer/Implementation/BuildIdentity.cpp"
    "Src/Explorer/Implementation/ProgramKind.cpp"
    "Src/Explorer/Implementation/WindowRuns.cpp"
    "Src/Explorer/Implementation/ProgramRunner.cpp"
    "Src/Explorer/Implementation/GitStatus.cpp"
    "Src/History/Implementation/ProjectHistory.cpp"
    "Src/History/Implementation/MilaFolder.cpp"
    "Src/History/Implementation/ChangeRecorder.cpp"
    "Src/Data/Implementation/FilesConnector.cpp"
    "Src/Data/Implementation/ProjectData.cpp"
    "Src/Data/Implementation/ProjectApp.cpp"
    "Src/Data/Implementation/RecordMaker.cpp"
    "Src/Data/Implementation/DataTools.cpp"
    "Src/Data/Implementation/AppChanges.cpp"
)

include( "${CMAKE_CURRENT_SOURCE_DIR}/CommandShell.cmake" )

# Assistant.ProgramSetup has three candidate files, the build tools a command may use on each platform, and exactly one is
# compiled, as Agents.MxcProgramContainer does.

target_sources( mila-session PUBLIC FILE_SET module_files TYPE CXX_MODULES FILES "${MILA_SESSION_COMMAND_SHELL}" )

if( WIN32 )
    target_sources( mila-session PUBLIC FILE_SET module_files TYPE CXX_MODULES FILES
        "Src/Tools/Assistant.ProgramSetup.Windows.ixx"
    )
elseif( APPLE )
    target_sources( mila-session PUBLIC FILE_SET module_files TYPE CXX_MODULES FILES
        "Src/Tools/Assistant.ProgramSetup.Apple.ixx"
    )
else()
    target_sources( mila-session PUBLIC FILE_SET module_files TYPE CXX_MODULES FILES
        "Src/Tools/Assistant.ProgramSetup.Posix.ixx"
    )
endif()

include( "${CMAKE_CURRENT_SOURCE_DIR}/KeyStore.cmake" )

target_sources( mila-session PUBLIC FILE_SET module_files TYPE CXX_MODULES FILES "${MILA_SESSION_KEY_STORE}" )
target_link_libraries( mila-session PRIVATE ${MILA_SESSION_KEY_STORE_LIBRARIES} )

include( "${CMAKE_CURRENT_SOURCE_DIR}/FilePlace.cmake" )

target_sources( mila-session PUBLIC FILE_SET module_files TYPE CXX_MODULES FILES "${MILA_SESSION_FILE_PLACE}" )

include( "${CMAKE_CURRENT_SOURCE_DIR}/FolderWatcher.cmake" )

target_sources( mila-session PUBLIC FILE_SET module_files TYPE CXX_MODULES FILES "${MILA_SESSION_FOLDER_WATCHER}" )
target_link_libraries( mila-session PRIVATE ${MILA_SESSION_FOLDER_WATCHER_LIBRARIES} )

# The session builds the model templates of every family it can open, past MSVC's section limit (C1128) without it.
if( MSVC )
    target_compile_options( mila-session PRIVATE /bigobj )
endif()

# Mila carries CUDA's usage requirements when CUDA is on; relisting them would be an error when it is off.
target_link_libraries( mila-session PRIVATE Mila libgit2package )
target_include_directories( mila-session SYSTEM PRIVATE "${libgit2_SOURCE_DIR}/include" )

# The activities' prompts, beside the executable where the session looks for them.
add_custom_command( TARGET mila-session POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/../Prompts"
        "$<TARGET_FILE_DIR:mila-session>/Prompts"
)

# Mila's licence beside the executable, where the session reads it: nothing is used until it is accepted
# (AssistantOnboarding.md 4.1), so a package without it does not start.
set( MILA_SESSION_LICENSE "${CMAKE_CURRENT_SOURCE_DIR}/../../../License.md" )

add_custom_command( TARGET mila-session POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${MILA_SESSION_LICENSE}" "$<TARGET_FILE_DIR:mila-session>/License.md"
)

# The licence text of something the session carries, compiled in or beside it, installed under its own name in
# Licences/<name>/. The name is NOTICE.md's for it -- a fetched dependency's GitHub owner/repo, or the name in its
# table of what Mila Assistant carries -- and check_pins.py --verify-notice holds the two to each other; the window's
# About shows the folder's path as the name (Apps/Assistant/Window/src/licences.js). A text that is not there fails the
# install, so no package is made without it.
function( mila_session_licence name file )
    install( FILES "${file}" DESTINATION "Licences/${name}" COMPONENT mila-session EXCLUDE_FROM_ALL )
endfunction()

mila_session_licence( nlohmann/json "${nlohmann_json_SOURCE_DIR}/LICENSE.MIT" )
mila_session_licence( richgel999/miniz "${miniz_SOURCE_DIR}/LICENSE" )
mila_session_licence( libgit2/libgit2 "${libgit2_SOURCE_DIR}/COPYING" )

# In libgit2, under the LGPL, whose section 6 asks a notice of its use; libgit2's COPYING holds the LGPL and does not name it.
mila_session_licence( xdiff "${CMAKE_CURRENT_SOURCE_DIR}/Notices/xdiff.txt" )

# As the top level fetches curl: a Mac's transports are its own.
if( MILA_ENABLE_NETWORKING AND NOT APPLE )
    mila_session_licence( curl/curl "${curl_SOURCE_DIR}/COPYING" )
endif()

if( MILA_HAS_METAL )
    mila_session_licence( apple/metal-cpp "${metal_cpp_SOURCE_DIR}/LICENSE.txt" )
endif()

# NVIDIA's terms ask no notice, but that the terms the application is given under be consistent with them (EULA
# 1.1.2, item 5), so the libraries carry the EULA itself.
if( MILA_HAS_CUDA )
    cmake_path( SET mila_cuda_eula NORMALIZE "${CUDAToolkit_BIN_DIR}/../EULA.txt" )
    mila_session_licence( CUDA "${mila_cuda_eula}" )
endif()

# libc++, libc++abi and libunwind are linked in on a Mac (cmake/CxxRuntime.cmake). LLVM's exception may waive the
# notice for them; its text is carried whatever that reading.
if( APPLE AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang" )
    cmake_path( GET CMAKE_CXX_COMPILER PARENT_PATH mila_llvm_bin )
    cmake_path( SET mila_llvm_license NORMALIZE "${mila_llvm_bin}/../LICENSE.TXT" )
    mila_session_licence( LLVM "${mila_llvm_license}" )
endif()

# MXC's library beside the session, which loads it from there, since commands are on by default (ContainedPrograms.md
# 4.10, decision 16). Lib/Deps/mxc keeps MXC's licence one folder above the platform's library; a library named
# elsewhere carries it beside itself.
if( MILA_MXC_LIBRARY AND EXISTS "${MILA_MXC_LIBRARY}" )
    get_filename_component( mila_mxc_folder "${MILA_MXC_LIBRARY}" DIRECTORY )
    get_filename_component( mila_mxc_name "${MILA_MXC_LIBRARY}" NAME )

    if( WIN32 )
        set( mila_mxc_name "mxc_ffi.dll" )
    endif()

    if( EXISTS "${mila_mxc_folder}/LICENSE.md" )
        set( mila_mxc_license "${mila_mxc_folder}/LICENSE.md" )
    else()
        set( mila_mxc_license "${mila_mxc_folder}/../LICENSE.md" )
    endif()

    add_custom_command( TARGET mila-session POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${MILA_MXC_LIBRARY}" "$<TARGET_FILE_DIR:mila-session>/${mila_mxc_name}"
    )

    install( FILES "${MILA_MXC_LIBRARY}" DESTINATION . RENAME "${mila_mxc_name}" COMPONENT mila-session EXCLUDE_FROM_ALL )

    # mila-program-host lies beside the library it loads: on macOS it starts each run and ends it when the session is
    # gone, on Windows it runs a project's program in a console window of its own.
    if( APPLE OR WIN32 )
        add_dependencies( mila-session mila-program-host )
        add_custom_command( TARGET mila-session POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:mila-program-host>" "$<TARGET_FILE_DIR:mila-session>/$<TARGET_FILE_NAME:mila-program-host>"
        )
        install( PROGRAMS "$<TARGET_FILE:mila-program-host>" DESTINATION . COMPONENT mila-session EXCLUDE_FROM_ALL )
    endif()

    mila_session_licence( MXC "${mila_mxc_license}" )
endif()

# What the window's package carries (MilaAssistant.md 9.4): the session, its prompts, its licence and the third-party
# texts above, and the CUDA libraries it loads,
# found by reading the program's imports, so a toolkit that renames them needs no edit here. Installed only on request:
#   cmake --install <build directory> --component mila-session --prefix Apps/Assistant/Window/session
# The CUDA 13 toolkit keeps its Windows libraries in bin/x64.
install( TARGETS mila-session
    RUNTIME_DEPENDENCY_SET mila-session-libraries
    RUNTIME DESTINATION . COMPONENT mila-session EXCLUDE_FROM_ALL
)

install( DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../Prompts"
    DESTINATION . COMPONENT mila-session EXCLUDE_FROM_ALL
)

install( FILES "${MILA_SESSION_LICENSE}" DESTINATION . COMPONENT mila-session EXCLUDE_FROM_ALL )

# The filters come before the RUNTIME group: CMake 4.0 refuses them after it, whatever its documentation's order.
# macOS's own libraries are under /System and /usr/lib, which the package never carries.
set( mila_session_library_folders "" )

if( MILA_HAS_CUDA )
    set( mila_session_library_folders "${CUDAToolkit_BIN_DIR}/x64" "${CUDAToolkit_BIN_DIR}" "${CUDAToolkit_LIBRARY_DIR}" )
endif()

install( RUNTIME_DEPENDENCY_SET mila-session-libraries
    PRE_EXCLUDE_REGEXES "^api-ms-" "^ext-ms-"
    POST_EXCLUDE_REGEXES "[/\\\\][Ss]ystem32[/\\\\]" "^/lib" "^/usr/lib" "^/System/"
    DIRECTORIES ${mila_session_library_folders}
    RUNTIME DESTINATION . COMPONENT mila-session EXCLUDE_FROM_ALL
)

# The Visual C++ runtime, beside the session from the toolset's redistributable folder, so a machine whose installed
# runtime is older than this toolset's still starts it and the per-user installer needs no administrator. The set
# above cannot carry it: Windows resolution finds the System32 copies first.
if( MSVC )
    # A CMake that does not know the VS 2026 toolset (4.0 does not; Visual Studio's 4.3 does) reports it as VS 2022's
    # and would carry VS 2022's older runtime.
    if( MSVC_VERSION GREATER_EQUAL 1950 AND MSVC_TOOLSET_VERSION LESS 145 )
        message( WARNING "CMake ${CMAKE_VERSION} does not know the MSVC ${MSVC_VERSION} toolset: the mila-session component carries no Visual C++ runtime. Configure with Visual Studio's CMake." )
    else()
        set( CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS_SKIP TRUE )
        include( InstallRequiredSystemLibraries )

        install( PROGRAMS ${CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS}
            DESTINATION . COMPONENT mila-session EXCLUDE_FROM_ALL
        )
    endif()
endif()
