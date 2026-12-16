# The machine product's desktop shell: our program, Nodus linked in (machine_shell.cpp). Built as a Nodus host: the
# Nodus tree adds this directory through NODUS_HOSTS, so the engine's targets and dependencies are at hand here.
find_package(OpenGL REQUIRED)
add_executable(machine_shell machine_shell.cpp studio_property_scene.cpp studio_property_view.cpp studio_blueprint_machine.cpp studio_view_rack.cpp studio_house_power.cpp
               studio_map_machine.cpp studio_route_trace.cpp ${CMAKE_SOURCE_DIR}/module_library/source/tools/canvas_row.cpp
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
