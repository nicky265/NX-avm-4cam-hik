// CPU-only build: hikquad_gpu is not built, so the GPU backend reports that it
// was compiled out. dir03 owns src/live/gpu/* and this file is replaced by the
// CUDA build variant when HIK_QUAD_ENABLE_CUDA=ON.
#include "hikquad/live/stitch_gpu.hpp"

namespace hikquad::live {

bool gpuStitchAvailable() noexcept { return false; }

std::string gpuStitchUnavailableReason() {
    return "GPU stitch backend was not built (HIK_QUAD_ENABLE_CUDA=OFF or CUDA not found); "
           "dir03 owns src/live/gpu/*";
}

std::unique_ptr<StitchEngine> createGpuStitchEngine(const GpuStitchConfig&) { return nullptr; }

}  // namespace hikquad::live
