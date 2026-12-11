# Applications.
#
# The three legacy tools are unchanged; hik_quad_live is the realtime pipeline
# entry point and links the optional CUDA backend when it was built.
#
# Keep the executables in the build root (build/hik_quad_*) so the documented
# commands in README.md / docs / scripts keep working now that this directory
# defines the targets.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

foreach(_app capture calib stitch)
  add_executable(hik_quad_${_app} hik_quad_${_app}.cpp)
  target_include_directories(hik_quad_${_app} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(hik_quad_${_app} PRIVATE hikquad_core hikquad_warnings)
  hik_quad_configure_rpath(hik_quad_${_app})
endforeach()

add_executable(hik_quad_live hik_quad_live.cpp)
target_link_libraries(hik_quad_live PRIVATE hikquad_live hikquad_warnings)
if(TARGET hikquad_gpu)
  target_link_libraries(hik_quad_live PRIVATE hikquad_gpu)
endif()
hik_quad_configure_rpath(hik_quad_live)
