# Standalone packaging of the two AVM surround-view stitching schemes.
#
#   scheme A (static) : baked cylindrical LUT + baked DP seam weights +
#                       per-camera linear-light gain table
#   scheme B (dynamic): scheme A plus per-frame seam solving with the temporal
#                       stabiliser (CUDA only)
#
# Builds without any camera SDK, MJPEG or viewer code:
#   cmake -S avm_seam -B build && cmake --build build -j4 && ctest --test-dir build
#
# Targets:
#   avm_seam_core   static library (CPU always; CUDA backend when available)
#   avm_stitch      offline CLI (--static / --dynamic)
#   avm_bench       steady-state latency benchmark
#   avm_seam_tests  CTest suite (synthetic scenes, no camera, no calibration)
cmake_minimum_required(VERSION 3.16)
project(avm_seam VERSION 1.0.0 LANGUAGES CXX)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

option(AVM_WITH_OPENCV
  "Use OpenCV imgcodecs for png/jpg; OFF builds a built-in PPM-only image backend" ON)
option(AVM_BUILD_TOOLS "Build avm_stitch and avm_bench" ON)
option(AVM_BUILD_TESTS "Build the CTest suite" ON)
option(AVM_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)

include(AvmCuda)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "Build type" FORCE)
endif()

# cv::Mat is the image container of the extracted engine code, so OpenCV core
# and imgproc are hard requirements; imgcodecs is the optional part.
find_package(OpenCV 4 QUIET COMPONENTS core imgproc)
if(NOT OpenCV_FOUND)
  message(FATAL_ERROR
    "avm_seam needs OpenCV 4 (core, imgproc): the engine code uses cv::Mat. "
    "Install libopencv-dev or point OpenCV_DIR at an OpenCV 4 build.")
endif()

set(AVM_OPENCV_IMGCODECS OFF)
if(AVM_WITH_OPENCV)
  find_package(OpenCV 4 QUIET COMPONENTS imgcodecs)
  if(OpenCV_imgcodecs_FOUND)
    set(AVM_OPENCV_IMGCODECS ON)
    message(STATUS "Image IO: OpenCV imgcodecs (png/jpg/bmp)")
  else()
    message(WARNING
      "AVM_WITH_OPENCV=ON but OpenCV imgcodecs was not found; "
      "falling back to the built-in PPM backend")
    set(AVM_WITH_OPENCV OFF CACHE BOOL "Use OpenCV imgcodecs" FORCE)
  endif()
endif()
if(NOT AVM_OPENCV_IMGCODECS)
  message(STATUS "Image IO: built-in PPM (P6) backend; inputs/outputs must be .ppm")
endif()

set(AVM_CORE_SOURCES
  src/lut.cpp
  src/gain.cpp
  src/stitch_validate.cpp
  src/dynamic_seam.cpp
  src/adaptive_feather.cpp
  src/stitch_cpu.cpp
  src/frame.cpp
  src/calib_io.cpp
  src/config.cpp
  src/json.cpp
  src/image_io.cpp
)

add_library(avm_seam_core STATIC ${AVM_CORE_SOURCES})
add_library(avm::core ALIAS avm_seam_core)

target_include_directories(avm_seam_core
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src/gpu
)

target_link_libraries(avm_seam_core PUBLIC ${OpenCV_LIBS})
if(AVM_OPENCV_IMGCODECS)
  target_compile_definitions(avm_seam_core PUBLIC AVM_WITH_OPENCV=1)
else()
  target_compile_definitions(avm_seam_core PUBLIC AVM_WITH_OPENCV=0)
endif()
target_compile_definitions(avm_seam_core PUBLIC
  AVM_SEAM_VERSION="${PROJECT_VERSION}"
  AVM_ENABLE_GPU=$<BOOL:${AVM_CUDA_ENABLED}>
)

if(AVM_CUDA_ENABLED)
  target_sources(avm_seam_core PRIVATE
    src/gpu/gpu_stitch_engine.cpp
    src/gpu/gpu_dynamic_seam.cpp
    src/gpu/gpu_seam_test_hook.cpp
    src/gpu/kernels.cu
  )
  set_source_files_properties(src/gpu/kernels.cu PROPERTIES LANGUAGE CUDA)
  set_property(TARGET avm_seam_core PROPERTY CUDA_SEPARABLE_COMPILATION OFF)
  target_compile_definitions(avm_seam_core PUBLIC AVM_CUDA_ENABLED=1)
  target_link_libraries(avm_seam_core PRIVATE CUDA::cudart)
  message(STATUS "avm_seam_core: CPU + CUDA (dynamic seam available)")
else()
  target_sources(avm_seam_core PRIVATE src/gpu/gpu_stub_cpu.cpp)
  target_compile_definitions(avm_seam_core PUBLIC AVM_CUDA_ENABLED=0)
  message(STATUS "avm_seam_core: CPU only (--dynamic reports that CUDA is missing)")
endif()

# Warnings apply to C++ translation units only: nvcc front-ends host warnings
# differently and -Wpedantic trips over CUDA's own headers.
set(AVM_WARNING_FLAGS -Wall -Wextra -Wpedantic)
if(AVM_WARNINGS_AS_ERRORS)
  list(APPEND AVM_WARNING_FLAGS -Werror)
endif()
target_compile_options(avm_seam_core PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:${AVM_WARNING_FLAGS}>)

if(AVM_BUILD_TOOLS)
  add_subdirectory(tools)
endif()

if(AVM_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

message(STATUS "avm_seam ${PROJECT_VERSION}: CUDA=${AVM_CUDA_ENABLED}, "
               "imgcodecs=${AVM_OPENCV_IMGCODECS}, tools=${AVM_BUILD_TOOLS}, "
               "tests=${AVM_BUILD_TESTS}")
