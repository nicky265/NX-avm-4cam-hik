# CTest suite. One executable, one CTest case per scheme/module.
#
# The scenes are synthetic (tests/test_stitch_scene.hpp): no camera, no
# calibration run and no GPU are needed. The two GPU cases skip themselves when
# the CUDA backend was not built (gpuStitchAvailable() == false).
add_executable(avm_seam_tests
  main.cpp
  test_dynamic_seam.cpp
  test_gain.cpp
  test_stitch_validate.cpp
  test_config.cpp
)
target_link_libraries(avm_seam_tests PRIVATE avm_seam_core)
target_compile_options(avm_seam_tests PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>)
target_compile_definitions(avm_seam_tests PRIVATE
  AVM_TEST_TMP_DIR="${CMAKE_CURRENT_BINARY_DIR}/test-tmp")
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test-tmp")

foreach(case dynamic_seam gain validate config)
  add_test(NAME ${case} COMMAND avm_seam_tests ${case})
  set_tests_properties(${case} PROPERTIES
    TIMEOUT 120
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
endforeach()
