// CUDA kernel: interleaved BGRX (uchar4) -> packed BGR (3 bytes/pixel).
//
// Used only for CV_8UC4 input to the nvJPEG encoder. The live display path
// feeds CV_8UC3, so this exists for API completeness and for the bench that
// compares "host cv::cvtColor" against "GPU-side channel drop".
#include <cuda_runtime.h>

#include "jpeg_encoder_bgrx.hpp"

namespace hikquad::live {
namespace detail {
namespace {

__global__ void bgrxToBgrKernel(const uchar4* __restrict__ src, unsigned char* __restrict__ dst,
                                int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }
    const std::size_t index = static_cast<std::size_t>(y) * width + x;
    const uchar4 pixel = src[index];
    unsigned char* out = dst + index * 3;
    out[0] = pixel.x;
    out[1] = pixel.y;
    out[2] = pixel.z;
}

}  // namespace

bool bgrxToBgrGpu(const void* src, void* dst, int width, int height, cudaStream_t stream) {
    if (src == nullptr || dst == nullptr || width <= 0 || height <= 0) {
        return false;
    }
    const dim3 block(32, 8);
    const dim3 grid((static_cast<unsigned>(width) + block.x - 1) / block.x,
                    (static_cast<unsigned>(height) + block.y - 1) / block.y);
    bgrxToBgrKernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const uchar4*>(src), reinterpret_cast<unsigned char*>(dst), width,
        height);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace detail
}  // namespace hikquad::live
