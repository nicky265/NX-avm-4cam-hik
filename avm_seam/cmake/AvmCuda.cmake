# Optional CUDA backend setup for the standalone AVM seam package.
#
# Mirrors the live pipeline's rule: CUDA is ON by default, but a missing or
# broken toolkit must never break the CPU-only build. On failure we WARN and
# force AVM_ENABLE_GPU=OFF, which swaps in src/gpu/gpu_stub_cpu.cpp.
#
# nvcc normally lives in /usr/local/cuda/bin and is not on PATH on the Jetson.

option(AVM_ENABLE_GPU "Build the optional CUDA stitch backend" ON)
set(AVM_CUDA_ARCH "87" CACHE STRING "CUDA SM architecture (Jetson Orin NX = 87)")

set(AVM_CUDA_ENABLED OFF)

if(AVM_ENABLE_GPU)
  set(_avm_cuda_nvcc "/usr/local/cuda/bin/nvcc")
  if(NOT EXISTS "${_avm_cuda_nvcc}")
    unset(_avm_cuda_nvcc_found CACHE)
    find_program(_avm_cuda_nvcc_found nvcc)
    if(_avm_cuda_nvcc_found)
      set(_avm_cuda_nvcc "${_avm_cuda_nvcc_found}")
    else()
      set(_avm_cuda_nvcc "")
    endif()
  endif()

  set(_avm_cuda_ok TRUE)
  if(NOT _avm_cuda_nvcc OR NOT EXISTS "${_avm_cuda_nvcc}")
    message(WARNING "AVM_ENABLE_GPU=ON but nvcc was not found; building CPU-only")
    set(_avm_cuda_ok FALSE)
  else()
    execute_process(
      COMMAND "${_avm_cuda_nvcc}" --version
      RESULT_VARIABLE _avm_cuda_rc
      OUTPUT_VARIABLE _avm_cuda_out
      ERROR_VARIABLE _avm_cuda_err
    )
    if(NOT _avm_cuda_rc EQUAL 0)
      message(WARNING
        "AVM_ENABLE_GPU=ON but '${_avm_cuda_nvcc} --version' failed; building CPU-only")
      set(_avm_cuda_ok FALSE)
    endif()
  endif()

  if(_avm_cuda_ok)
    set(CMAKE_CUDA_COMPILER "${_avm_cuda_nvcc}" CACHE FILEPATH "CUDA compiler" FORCE)
    set(CMAKE_CUDA_ARCHITECTURES "${AVM_CUDA_ARCH}" CACHE STRING "CUDA architectures" FORCE)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    enable_language(CUDA)
    find_package(CUDAToolkit QUIET)
    if(NOT TARGET CUDA::cudart)
      find_library(AVM_CUDART_LIBRARY
        NAMES cudart
        PATHS /usr/local/cuda/lib64 /usr/local/cuda/targets/aarch64-linux/lib
        NO_DEFAULT_PATH
      )
      if(NOT AVM_CUDART_LIBRARY)
        message(WARNING "AVM_ENABLE_GPU=ON but libcudart was not found; building CPU-only")
        set(_avm_cuda_ok FALSE)
      else()
        add_library(CUDA::cudart INTERFACE IMPORTED)
        set_target_properties(CUDA::cudart PROPERTIES
          INTERFACE_LINK_LIBRARIES "${AVM_CUDART_LIBRARY}")
      endif()
    endif()
    if(_avm_cuda_ok)
      set(AVM_CUDA_ENABLED ON)
      message(STATUS
        "CUDA: ${CMAKE_CUDA_COMPILER_VERSION} (${_avm_cuda_nvcc}), arch=${CMAKE_CUDA_ARCHITECTURES}")
    endif()
  endif()

  if(NOT _avm_cuda_ok)
    set(AVM_ENABLE_GPU OFF CACHE BOOL "Build the optional CUDA stitch backend" FORCE)
  endif()
endif()

if(NOT AVM_CUDA_ENABLED)
  message(STATUS "CUDA backend: OFF (CPU only)")
endif()
