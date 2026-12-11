# CTest suite. Every tests/test_*.cpp becomes one test executable and one test.
# Tests must never require a physical camera; they use data/replay or synthetic
# frames. They run with the source tree as working directory so relative paths
# in config/live.json resolve exactly as in a normal demo run.
file(GLOB HIKQUAD_TEST_SOURCES CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/test_*.cpp"
)

if(NOT HIKQUAD_TEST_SOURCES)
  message(WARNING "HIK_QUAD_BUILD_TESTS=ON but tests/ has no test_*.cpp files")
endif()

foreach(_src ${HIKQUAD_TEST_SOURCES})
  get_filename_component(_name "${_src}" NAME_WE)
  add_executable(${_name} "${_src}")
  target_compile_definitions(${_name} PRIVATE
    HIK_QUAD_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
    HIK_QUAD_BINARY_DIR="${CMAKE_BINARY_DIR}"
    HIK_QUAD_CALIBRATION_DIR="${PROJECT_SOURCE_DIR}/../Calibration/2026-12-3_1"
  )
  target_link_libraries(${_name} PRIVATE hikquad_live hikquad_warnings)
  if(TARGET hikquad_gpu)
    target_link_libraries(${_name} PRIVATE hikquad_gpu)
  endif()
  hik_quad_configure_rpath(${_name})
  add_test(NAME ${_name} COMMAND ${_name})
  set_tests_properties(${_name} PROPERTIES
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
    TIMEOUT 120
  )
endforeach()
