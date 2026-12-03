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
endif()

add_library(hikquad_live STATIC ${HIKQUAD_LIVE_SOURCES})
target_include_directories(hikquad_live PUBLIC "${CMAKE_SOURCE_DIR}/include")
target_link_libraries(hikquad_live
  PUBLIC
    hikquad_core
  PRIVATE
    hikquad_warnings
)

if(HIK_QUAD_ENABLE_CUDA)
  add_subdirectory(gpu)
endif()
