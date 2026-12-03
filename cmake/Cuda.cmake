# Optional CUDA backend setup for hikquad_gpu.
#
# CUDA is enabled by default, but a missing/broken toolkit must never break the
# CPU-only build: we downgrade to WARN + HIK_QUAD_ENABLE_CUDA=OFF.
#
# nvcc normally lives in /usr/local/cuda/bin and is not on PATH on the Jetson.

option(HIK_QUAD_ENABLE_CUDA "Build the optional CUDA stitch backend (hikquad_gpu)" ON)
set(HIK_QUAD_CUDA_ARCH "87" CACHE STRING "CUDA SM architecture for hikquad_gpu (Orin = 87)")

if(HIK_QUAD_ENABLE_CUDA)
  set(_hik_cuda_nvcc "/usr/local/cuda/bin/nvcc")
  if(NOT EXISTS "${_hik_cuda_nvcc}")
    unset(_hik_cuda_nvcc_found CACHE)
    find_program(_hik_cuda_nvcc_found nvcc)
    if(_hik_cuda_nvcc_found)
      set(_hik_cuda_nvcc "${_hik_cuda_nvcc_found}")
    else()
      set(_hik_cuda_nvcc "")
    endif()
  endif()

  set(_hik_cuda_ok TRUE)
  if(NOT _hik_cuda_nvcc OR NOT EXISTS "${_hik_cuda_nvcc}")
    message(WARNING "HIK_QUAD_ENABLE_CUDA=ON but nvcc was not found; building CPU-only")
    set(_hik_cuda_ok FALSE)
  else()
    execute_process(
      COMMAND "${_hik_cuda_nvcc}" --version
      RESULT_VARIABLE _hik_cuda_rc
      OUTPUT_VARIABLE _hik_cuda_out
      ERROR_VARIABLE _hik_cuda_err
    )
    if(NOT _hik_cuda_rc EQUAL 0)
      message(WARNING "HIK_QUAD_ENABLE_CUDA=ON but '${_hik_cuda_nvcc} --version' failed; building CPU-only")
      set(_hik_cuda_ok FALSE)
    endif()
  endif()

  if(_hik_cuda_ok)
    set(CMAKE_CUDA_COMPILER "${_hik_cuda_nvcc}" CACHE FILEPATH "CUDA compiler" FORCE)
    set(CMAKE_CUDA_ARCHITECTURES "${HIK_QUAD_CUDA_ARCH}" CACHE STRING "CUDA architectures" FORCE)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    enable_language(CUDA)
    find_package(CUDAToolkit QUIET)
    if(NOT TARGET CUDA::cudart)
      find_library(HIK_QUAD_CUDART_LIBRARY
        NAMES cudart
        PATHS /usr/local/cuda/lib64 /usr/local/cuda/targets/aarch64-linux/lib
        NO_DEFAULT_PATH
      )
      if(NOT HIK_QUAD_CUDART_LIBRARY)
        message(WARNING "HIK_QUAD_ENABLE_CUDA=ON but libcudart was not found; building CPU-only")
        set(_hik_cuda_ok FALSE)
      else()
        add_library(CUDA::cudart INTERFACE IMPORTED)
        set_target_properties(CUDA::cudart PROPERTIES
          INTERFACE_LINK_LIBRARIES "${HIK_QUAD_CUDART_LIBRARY}")
      endif()
    endif()
    if(_hik_cuda_ok)
      message(STATUS "CUDA: ${CMAKE_CUDA_COMPILER_VERSION} (${_hik_cuda_nvcc}), arch=${CMAKE_CUDA_ARCHITECTURES}")
      # Lets plain-C++ tools/tests (bench_gpu, future GPU-aware helpers) include
      # cuda_runtime.h and report "built without CUDA" cleanly otherwise.
      add_compile_definitions(HIK_QUAD_ENABLE_CUDA=1)
    endif()
  endif()

  if(NOT _hik_cuda_ok)
    set(HIK_QUAD_ENABLE_CUDA OFF CACHE BOOL "Build the optional CUDA stitch backend (hikquad_gpu)" FORCE)
  endif()
endif()

if(NOT HIK_QUAD_ENABLE_CUDA)
  message(STATUS "CUDA backend: OFF (CPU only)")
endif()
