# The barrier's gate. A machine row is a class that derives from ITool. Every one belongs in machines/, which is
# built with STUDIO_MACHINE_ROW so no shell header opens there. Rows still outside are the declared worklist in
# ROWS_OUTSIDE.txt; this check fails the configure when a new row appears outside machines/, and when a listed row
# has left, so the list can only shrink. The shell sources are configure dependencies: any edit re-runs the check.
function(studio_check_machine_rows shell_sources)
  file(STRINGS "${CMAKE_CURRENT_LIST_DIR}/machines/ROWS_OUTSIDE.txt" lines REGEX "^[A-Za-z]")
  set(declared "")
  foreach(line IN LISTS lines)
    string(REGEX MATCH "^[A-Za-z0-9_]+" name "${line}")
    list(APPEND declared "${name}")
  endforeach()
  set(found "")
  foreach(source IN LISTS shell_sources)
    file(STRINGS "${source}" rows REGEX "^[ \t]*(class|struct)[ \t]+[A-Za-z0-9_]+([ \t]+final)?[ \t]*:[ \t]*(public[ \t]+)?ITool")
    foreach(row IN LISTS rows)
      string(REGEX REPLACE "^[ \t]*(class|struct)[ \t]+([A-Za-z0-9_]+).*" "\\2" name "${row}")
      list(APPEND found "${name}")
      if(NOT name IN_LIST declared)
        message(FATAL_ERROR "Machine row ${name} (${source}) is outside machines/. A machine is built in machines/, "
                            "where it reads only its pins, its own table and the system calls it drives.")
      endif()
    endforeach()
  endforeach()
  foreach(name IN LISTS declared)
    if(NOT name IN_LIST found)
      message(FATAL_ERROR "Machine row ${name} is no longer outside machines/: remove it from machines/ROWS_OUTSIDE.txt.")
    endif()
  endforeach()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${shell_sources}
               "${CMAKE_CURRENT_LIST_DIR}/machines/ROWS_OUTSIDE.txt")
endfunction()
