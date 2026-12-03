# Developer tools. Every tools/*.cpp becomes one executable named after the file.
file(GLOB HIKQUAD_TOOL_SOURCES CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp"
)

foreach(_src ${HIKQUAD_TOOL_SOURCES})
  get_filename_component(_name "${_src}" NAME_WE)
  add_executable(${_name} "${_src}")
  target_link_libraries(${_name} PRIVATE hikquad_live hikquad_warnings)
  if(TARGET hikquad_gpu)
    target_link_libraries(${_name} PRIVATE hikquad_gpu)
  endif()
  hik_quad_configure_rpath(${_name})
endforeach()
