# Mila Assistant (Specifications/Apps/Assistant/MilaAssistant.md): the session process is a C++ target; the window and page are
# Node, packaged by Electron's builder. mila-app joins the two so the app builds as one target, and mila-app-store
# builds the package a Store is given the same way, so neither can carry a session staged by an earlier build.
add_subdirectory( Session )

# mila-app is part of ALL (2026-12-06: the build directory a person builds must make what they install), and runs
# only when something the package carries changed, since it takes about a minute and writes 525 to 650 MB. mila-app-store
# is built only when asked for.
find_program( MILA_NPM NAMES npm.cmd npm )

option( MILA_PACKAGE_ASSISTANT "Package Mila Assistant in every build whose session, prompts, page or window changed" ON )

if( WIN32 )
    set( package_script "build:windows" )
    set( store_package_script "build:windows:store" )
elseif( APPLE )
    set( package_script "build:mac" )
    set( store_package_script "" )
else()
    set( package_script "build:linux" )
    set( store_package_script "" )
endif()

function( mila_add_package_target target script comment )
    if( NOT MILA_NPM )
        add_custom_target( ${target}
            COMMAND ${CMAKE_COMMAND} -E echo "${target} needs Node.js: install it, put npm on the PATH and configure again."
            COMMAND ${CMAKE_COMMAND} -E false
            VERBATIM
        )
    elseif( script STREQUAL "" )
        add_custom_target( ${target}
            COMMAND ${CMAKE_COMMAND} -E echo "${target}: this platform's Store package is not built yet (BACKLOG.md, Mila Assistant and the Stores)."
            COMMAND ${CMAKE_COMMAND} -E false
            VERBATIM
        )
    else()
        add_custom_target( ${target}
            COMMAND ${CMAKE_COMMAND}
                -D "MILA_BUILD_DIRECTORY=${CMAKE_BINARY_DIR}"
                -D "MILA_WINDOW_DIRECTORY=${CMAKE_CURRENT_SOURCE_DIR}/Window"
                -D "MILA_NPM=${MILA_NPM}"
                -D "MILA_PACKAGE_SCRIPT=${script}"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/PackageApp.cmake"
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/Window"
            USES_TERMINAL
            COMMENT "${comment}"
            VERBATIM
        )
    endif()

    add_dependencies( ${target} mila-session )
endfunction()

mila_add_package_target( mila-app-store "${store_package_script}" "Packaging Mila Assistant for the Store into Apps/Assistant/Window/dist" )

if( MILA_PACKAGE_ASSISTANT AND MILA_NPM )
    # What the package carries, so a build repackages when one of them changes and never otherwise: the session's install
    # component (Session/CMakeLists.txt), the page the window loads (less its tests and mock, which it does not carry) and
    # the window itself. A file added to one of these folders is found at the next configure, which the glob asks for.
    set( window "${CMAKE_CURRENT_SOURCE_DIR}/Window" )

    file( GLOB_RECURSE mila_app_inputs CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/Prompts/*"
        "${CMAKE_CURRENT_SOURCE_DIR}/Ui/*"
        "${window}/src/*"
        "${window}/icons/*"
        "${window}/packaging/*"
    )

    list( FILTER mila_app_inputs EXCLUDE REGEX "/Ui/(tests|mock|node_modules)/" )
    list( APPEND mila_app_inputs "${window}/package.json" "${window}/package-lock.json"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../License.md" )

    if( MILA_MXC_LIBRARY AND EXISTS "${MILA_MXC_LIBRARY}" )
        list( APPEND mila_app_inputs "${MILA_MXC_LIBRARY}" )
    endif()

    set( mila_app_stamp "${CMAKE_CURRENT_BINARY_DIR}/mila-app.stamp" )

    add_custom_command(
        OUTPUT "${mila_app_stamp}"
        COMMAND ${CMAKE_COMMAND}
            -D "MILA_BUILD_DIRECTORY=${CMAKE_BINARY_DIR}"
            -D "MILA_WINDOW_DIRECTORY=${window}"
            -D "MILA_NPM=${MILA_NPM}"
            -D "MILA_PACKAGE_SCRIPT=${package_script}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/PackageApp.cmake"
        COMMAND ${CMAKE_COMMAND} -E touch "${mila_app_stamp}"
        DEPENDS mila-session "$<TARGET_FILE:mila-session>" ${mila_app_inputs} "${CMAKE_CURRENT_SOURCE_DIR}/PackageApp.cmake"
        WORKING_DIRECTORY "${window}"
        USES_TERMINAL
        COMMENT "Packaging Mila Assistant into Apps/Assistant/Window/dist"
        VERBATIM
    )

    add_custom_target( mila-app ALL DEPENDS "${mila_app_stamp}" )
else()
    # Asked for by name, it packages every time, as it did before it joined ALL.
    mila_add_package_target( mila-app "${package_script}" "Packaging Mila Assistant into Apps/Assistant/Window/dist" )
endif()
