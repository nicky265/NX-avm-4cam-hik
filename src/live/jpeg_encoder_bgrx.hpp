// Private helper: drop the alpha byte from an interleaved BGRX device buffer
// into a packed 3-channel BGR device buffer. Compiled only when CUDA is on.
#pragma once

#include <cuda_runtime.h>

namespace hikquad::live {
namespace detail {

/// src: width*height uchar4 (BGRX, contiguous), dst: width*height*3 BGR.
/// Both launches and errors are checked synchronously; the kernel itself is
/// asynchronous on `stream` (the caller orders it before nvjpegEncodeImage).
bool bgrxToBgrGpu(const void* src, void* dst, int width, int height, cudaStream_t stream);

}  // namespace detail
}  // namespace hikquad::live
