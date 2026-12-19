# The machine product's desktop shell: our program, Nodus linked in (machine_shell.cpp). Built as a Nodus host: the
# Nodus tree adds this directory through NODUS_HOSTS, so the engine's targets and dependencies are at hand here.
find_package(OpenGL REQUIRED)

set(studio_shell_sources machine_shell.cpp)
include("${CMAKE_CURRENT_LIST_DIR}/shell_has_no_rows.cmake")
file(GLOB studio_shell_headers "${CMAKE_CURRENT_LIST_DIR}/*.h")
set(studio_shell_checked ${studio_shell_sources} studio_shell.cpp)
list(TRANSFORM studio_shell_checked PREPEND "${CMAKE_CURRENT_LIST_DIR}/" OUTPUT_VARIABLE studio_shell_paths)
list(APPEND studio_shell_paths ${studio_shell_headers})
studio_check_shell_has_no_rows("${studio_shell_paths}")

add_executable(machine_shell ${studio_shell_sources}
               ${CMAKE_SOURCE_DIR}/module_library/source/tools/canvas_row.cpp
               ${CMAKE_SOURCE_DIR}/src/headless/nodus_headless_abi.cpp
               ${CMAKE_SOURCE_DIR}/src/headless/machine_table.cpp)
target_compile_definitions(machine_shell PRIVATE NODUS_HEADLESS_BUILD=1 NOMINMAX
  NODUS_REPO_ROOT="${CMAKE_SOURCE_DIR}")  # a machine's `tool` stage is adopted at load: its wrapper built against the Nodus tree
target_link_libraries(machine_shell PRIVATE canvas_tables_static nodus_runtime SDL3::SDL3 OpenGL::GL)
target_compile_features(machine_shell PRIVATE cxx_std_20)
target_include_directories(machine_shell PRIVATE "${CMAKE_SOURCE_DIR}/module_library/source/tools")
if(WIN32)
  target_link_libraries(machine_shell PRIVATE ${NODUS_NET_LIBS})
  target_link_options(machine_shell PRIVATE "/INCLUDE:nodus_exec_row_source")
endif()

# Windows runs from the shell folder with its dependent DLLs alongside it.
if(WIN32)
  add_custom_command(TARGET machine_shell POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_RUNTIME_DLLS:machine_shell> $<TARGET_FILE_DIR:machine_shell>
    COMMAND_EXPAND_LISTS)
endif()

# The game's shell (studio_shell.cpp): the system-access proxy for the house canvas. The graph ticks itself
# (nodus_headless_run_start); the shell puts input on ports, takes frames off ports and presents them.
# Nodus is nodus_headless.dll, the one library every row of a saved house links: the shell carries no copy of its own,
# so the house's rows and the shell share one Nodus in the process. It is delay-loaded, at the shell's first Nodus
# call, after the shell has declared its exec rows (NODUS_EXEC_ROWS), which Nodus registers as it loads.
add_executable(studio_shell studio_shell.cpp)
target_compile_definitions(studio_shell PRIVATE NOMINMAX)
target_link_libraries(studio_shell PRIVATE nodus_headless nodus_tensor_core SDL3::SDL3 OpenGL::GL)
target_compile_features(studio_shell PRIVATE cxx_std_20)
target_include_directories(studio_shell PRIVATE "${CMAKE_SOURCE_DIR}/include" "${CMAKE_SOURCE_DIR}"
                           "${CMAKE_SOURCE_DIR}/module_library/source/tools")
if(WIN32)
  target_link_libraries(studio_shell PRIVATE delayimp)
  target_link_options(studio_shell PRIVATE "/DELAYLOAD:nodus_headless.dll")
endif()
# The HDR still save row's program, beside the shell (the host declares it in the exec rows; nodus_still_save).
if(TARGET nodus_still_save)
  add_dependencies(studio_shell nodus_still_save)
  add_custom_command(TARGET studio_shell POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_FILE:nodus_still_save> $<TARGET_FILE_DIR:studio_shell>)
endif()
if(WIN32)
  add_custom_command(TARGET studio_shell POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_RUNTIME_DLLS:studio_shell> $<TARGET_FILE_DIR:studio_shell>
    COMMAND_EXPAND_LISTS)
endif()
