cmake_minimum_required(VERSION 3.18)

project(hik_quad LANGUAGES CXX
  DESCRIPTION "4-camera Hikrobot calibration and video stitching")

# ---------------------------------------------------------------------------
# Global settings
# ---------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(HIK_QUAD_BUILD_TESTS "Build the CTest suite" ON)
option(HIK_QUAD_BUILD_TOOLS "Build developer tools under tools/" ON)

# ---------------------------------------------------------------------------
# Toolchain / dependency discovery.  HikSDK also defines the shared
# hik_quad_configure_rpath() helper used by every executable.
# ---------------------------------------------------------------------------
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(HikSDK)
include(Cuda)
include(ProjectWarnings)

find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc imgcodecs calib3d videoio)
find_package(Threads REQUIRED)

message(STATUS "OpenCV: ${OpenCV_VERSION} (${OpenCV_DIR})")
message(STATUS "MVS SDK: ${HIK_SDK_ROOT}")

# ---------------------------------------------------------------------------
# Targets, one subdirectory each:
#   src/        hikquad_core, then src/live/{hikquad_live, gpu/hikquad_gpu}
#   apps/       hik_quad_capture / calib / stitch / live
#   tools/      one developer tool per tools/*.cpp
#   tests/      one CTest entry per tests/test_*.cpp
# ---------------------------------------------------------------------------
add_subdirectory(src)
add_subdirectory(apps)

if(HIK_QUAD_BUILD_TOOLS)
  add_subdirectory(tools)
endif()

if(HIK_QUAD_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
