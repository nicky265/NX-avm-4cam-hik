cmake_minimum_required(VERSION 3.18)

project(hik_quad LANGUAGES CXX
  DESCRIPTION "4-camera Hikrobot calibration and video stitching")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(HIK_QUAD_BUILD_TESTS "Build the CTest suite" ON)
option(HIK_QUAD_BUILD_TOOLS "Build developer tools under tools/" ON)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(HikSDK)
include(Cuda)

find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc imgcodecs calib3d videoio)
find_package(Threads REQUIRED)

message(STATUS "OpenCV: ${OpenCV_VERSION} (${OpenCV_DIR})")
message(STATUS "MVS SDK: ${HIK_SDK_ROOT}")

add_library(hikquad_warnings INTERFACE)
if(NOT MSVC)
  target_compile_options(hikquad_warnings INTERFACE -Wall -Wextra -Wpedantic)
endif()

# ---------------------------------------------------------------------------
# Layer 1: legacy core (the three existing apps depend on this).
# ---------------------------------------------------------------------------
add_library(hikquad_core STATIC
  src/calib_io.cpp
  src/calibration.cpp
  src/camera.cpp
  src/camera_array.cpp
  src/cli.cpp
  src/config.cpp
  src/device_info.cpp
  src/error.cpp
  src/log.cpp
  src/lut.cpp
  src/media.cpp
  src/pixel_format.cpp
  src/stitcher.cpp
)

target_include_directories(hikquad_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(hikquad_core
  PUBLIC
    ${OpenCV_LIBS}
    HikSDK::MvCameraControl
    Threads::Threads
  PRIVATE
    hikquad_warnings
)
target_compile_definitions(hikquad_core PRIVATE
  HIK_QUAD_MVS_ROOT="${HIK_SDK_ROOT}"
  HIK_QUAD_MVS_LIB_DIR="${HIK_SDK_LIB_DIR}"
)

# ---------------------------------------------------------------------------
# Layer 2: new live pipeline (pure C++; optional CUDA backend lives in
# src/live/gpu and is added by src/live/CMakeLists.txt as hikquad_gpu).
# ---------------------------------------------------------------------------
add_subdirectory(src/live)

# ---------------------------------------------------------------------------
# Legacy applications: unchanged behaviour.
# ---------------------------------------------------------------------------
foreach(_app capture calib stitch)
  add_executable(hik_quad_${_app} apps/hik_quad_${_app}.cpp)
  target_include_directories(hik_quad_${_app} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/apps")
  target_link_libraries(hik_quad_${_app} PRIVATE hikquad_core hikquad_warnings)
  hik_quad_configure_rpath(hik_quad_${_app})
endforeach()

# ---------------------------------------------------------------------------
# Layer 3: new live application.
# ---------------------------------------------------------------------------
add_executable(hik_quad_live apps/hik_quad_live.cpp)
target_link_libraries(hik_quad_live PRIVATE hikquad_live hikquad_warnings)
if(TARGET hikquad_gpu)
  target_link_libraries(hik_quad_live PRIVATE hikquad_gpu)
endif()
hik_quad_configure_rpath(hik_quad_live)

if(HIK_QUAD_BUILD_TOOLS)
  add_subdirectory(tools)
endif()

if(HIK_QUAD_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
