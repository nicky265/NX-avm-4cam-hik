# Legacy core: camera SDK wrappers, calibration, LUT generation, stitcher.
# Depended on by both the legacy apps and the realtime live pipeline.

add_library(hikquad_core STATIC
  calib_io.cpp
  calibration.cpp
  camera.cpp
  camera_array.cpp
  cli.cpp
  config.cpp
  device_info.cpp
  error.cpp
  log.cpp
  lut.cpp
  media.cpp
  pixel_format.cpp
  stitcher.cpp
)

target_include_directories(hikquad_core PUBLIC "${PROJECT_SOURCE_DIR}/include")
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

# Optional CUDA backend (hikquad_gpu) is added from there when enabled.
add_subdirectory(live)
