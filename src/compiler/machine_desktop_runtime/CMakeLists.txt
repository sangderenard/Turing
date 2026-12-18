# The machine product's desktop shell: our program, Nodus linked in (machine_shell.cpp). Built as a Nodus host: the
# Nodus tree adds this directory through NODUS_HOSTS, so the engine's targets and dependencies are at hand here.
find_package(OpenGL REQUIRED)

# The machines: every row the house runs. Built apart from the shell with STUDIO_MACHINE_ROW, under which every shell
# header refuses to open, so a machine can only read its pins, its own table and the system calls it drives.
add_library(studio_machines OBJECT machines/game_io_rows.cpp machines/board_timing_card.cpp machines/tone_sample_clock.cpp machines/estate_backbone.cpp machines/house_power_core.cpp machines/plant_coupling.cpp machines/energy_link.cpp machines/heavens_ephemeris.cpp machines/heavens_atmosphere.cpp machines/heavens_clouds.cpp machines/garden_irrigation.cpp machines/pond_fountain.cpp machines/pond_ground.cpp machines/card_asker.cpp machines/board_controls.cpp machines/generator_link.cpp machines/field_mail.cpp machines/hdr_board.cpp machines/light_board.cpp machines/phong_board.cpp machines/slime_rows.cpp machines/slime_core.cpp machines/timing_gates.cpp machines/house_clock.cpp machines/video_switch.cpp machines/avatar_projector.cpp machines/inventory.cpp machines/house_map.cpp machines/object_store.cpp machines/signal_relays.cpp machines/hal_panel.cpp machines/rest_rows.cpp machines/blueprint_rows.cpp machines/camera_rack.cpp machines/walk_world.cpp)
target_compile_definitions(studio_machines PRIVATE STUDIO_MACHINE_ROW=1 NODUS_HEADLESS_BUILD=1 NOMINMAX)
target_link_libraries(studio_machines PRIVATE canvas_tables_static nodus_runtime)
target_compile_features(studio_machines PRIVATE cxx_std_20)
target_include_directories(studio_machines PRIVATE "${CMAKE_SOURCE_DIR}/module_library/source/tools")

set(studio_shell_sources machine_shell.cpp studio_property_scene.cpp studio_property_view.cpp studio_blueprint_machine.cpp
    studio_view_rack.cpp studio_house_power.cpp studio_map_machine.cpp studio_route_trace.cpp)
include("${CMAKE_CURRENT_LIST_DIR}/machines/check_rows.cmake")
file(GLOB studio_shell_headers "${CMAKE_CURRENT_LIST_DIR}/*.h")
list(TRANSFORM studio_shell_sources PREPEND "${CMAKE_CURRENT_LIST_DIR}/" OUTPUT_VARIABLE studio_shell_paths)
list(APPEND studio_shell_paths ${studio_shell_headers})
studio_check_machine_rows("${studio_shell_paths}")

add_executable(machine_shell ${studio_shell_sources} $<TARGET_OBJECTS:studio_machines>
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
