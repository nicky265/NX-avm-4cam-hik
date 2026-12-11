# hikquad_gpu: optional CUDA backend, built only when HIK_QUAD_ENABLE_CUDA=ON.
#
# dir03 owns this directory. Add .cu/.cpp files here; the glob picks them up.
# The P1 stub provides linkable gpuStitchAvailable()/createGpuStitchEngine()
# with available()==false; replace/delete the stub when the real engine lands.

file(GLOB HIKQUAD_GPU_SOURCES CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/*.cu"
  "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp"
)

if(NOT HIKQUAD_GPU_SOURCES)
  message(FATAL_ERROR "hikquad_gpu enabled but src/live/gpu has no sources")
endif()

add_library(hikquad_gpu STATIC ${HIKQUAD_GPU_SOURCES})
target_include_directories(hikquad_gpu PUBLIC "${PROJECT_SOURCE_DIR}/include")
# No cross-translation-unit __device__ calls: relocatable device code is not
# needed, and keeping it OFF lets the plain C++ executables (apps/tools/tests)
# link this static library without an nvcc -dlink step.
set_target_properties(hikquad_gpu PROPERTIES
  CUDA_ARCHITECTURES "${HIK_QUAD_CUDA_ARCH}"
  CUDA_SEPARABLE_COMPILATION OFF
)
target_link_libraries(hikquad_gpu
  PUBLIC
    ${OpenCV_LIBS}
    hikquad_core
    CUDA::cudart
  PRIVATE
    # The engine now calls loadGainTables()/scanInvalidWeightMap() from
    # hikquad_live (see src/live/gain.cpp, src/live/stitch_validate.cpp), so the
    # static archive has to come after hikquad_gpu on every link line.
    hikquad_live
)
