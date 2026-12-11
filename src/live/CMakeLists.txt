# hikquad_live: the new, pure-C++ realtime pipeline library.
# New .cpp files dropped into this directory are picked up automatically.
file(GLOB HIKQUAD_LIVE_SOURCES CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp"
)

# The GPU factory has two mutually exclusive definitions:
#   CUDA ON  -> src/live/gpu/stitch_gpu_stub.cpp inside hikquad_gpu (dir03)
#   CUDA OFF -> src/live/stitch_gpu_stub_cpu.cpp inside hikquad_live
if(HIK_QUAD_ENABLE_CUDA)
  list(FILTER HIKQUAD_LIVE_SOURCES EXCLUDE REGEX "stitch_gpu_stub_cpu\\.cpp$")
  # JPEG encode helpers: only the BGRX->BGR kernel is CUDA; the encoder
  # wrappers themselves are plain C++ and always built.
  list(APPEND HIKQUAD_LIVE_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/jpeg_encoder_bgrx.cu")
endif()

add_library(hikquad_live STATIC ${HIKQUAD_LIVE_SOURCES})
target_include_directories(hikquad_live PUBLIC "${PROJECT_SOURCE_DIR}/include")
target_link_libraries(hikquad_live
  PUBLIC
    hikquad_core
)
# Apply the project warning set per-language instead of via the
# hikquad_warnings INTERFACE target: -Wpedantic on nvcc's generated host stub
# produces dozens of "line directive is a GCC extension" warnings.
target_compile_options(hikquad_live PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall>
  $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
  $<$<COMPILE_LANGUAGE:CXX>:-Wpedantic>)

if(HIK_QUAD_ENABLE_CUDA)
  # hikquad_live now owns a .cu file: keep the arch list and no RDC so plain
  # C++ targets can still link it without an nvcc device-link step.
  set_target_properties(hikquad_live PROPERTIES
    CUDA_ARCHITECTURES "${HIK_QUAD_CUDA_ARCH}"
    CUDA_SEPARABLE_COMPILATION OFF
  )
  target_link_libraries(hikquad_live PRIVATE CUDA::cudart)
  set(_hik_nvjpeg "NOTFOUND")
  find_library(_hik_nvjpeg
    NAMES nvjpeg
    PATHS /usr/local/cuda/lib64 /usr/local/cuda/targets/aarch64-linux/lib
          /usr/local/cuda/targets/sbsa-linux/lib
    NO_DEFAULT_PATH
  )
  if(_hik_nvjpeg)
    message(STATUS "nvJPEG: ${_hik_nvjpeg}")
    target_compile_definitions(hikquad_live PRIVATE HIKQUAD_HAVE_NVJPEG=1)
    target_include_directories(hikquad_live PRIVATE /usr/local/cuda/include)
    target_link_libraries(hikquad_live PRIVATE "${_hik_nvjpeg}")
  else()
    message(WARNING "CUDA is ON but libnvjpeg was not found; JPEG encode uses OpenCV only")
  endif()
  add_subdirectory(gpu)
endif()
