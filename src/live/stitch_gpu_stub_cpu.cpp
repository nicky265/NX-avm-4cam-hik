// CPU-only build: hikquad_gpu is not built, so the GPU backend reports that it
// was compiled out. dir03 owns src/live/gpu/* and this file is replaced by the
// CUDA build variant when HIK_QUAD_ENABLE_CUDA=ON.
#include "hikquad/live/dynamic_seam.hpp"
#include "hikquad/live/stitch_gpu.hpp"

namespace hikquad::live {

bool gpuStitchAvailable() noexcept { return false; }

std::string gpuStitchUnavailableReason() {
    return "GPU stitch backend was not built (HIK_QUAD_ENABLE_CUDA=OFF or CUDA not found); "
           "dir03 owns src/live/gpu/*";
}

std::unique_ptr<StitchEngine> createGpuStitchEngine(const GpuStitchConfig&) { return nullptr; }

bool solveSeamPathGpuForTest(const std::vector<float>&, const std::vector<std::uint8_t>&,
                             const std::vector<float>&, int, int, int, double, double, int,
                             SeamPath* out, std::string* error) {
    if (out != nullptr) {
        *out = SeamPath{};
    }
    if (error != nullptr) {
        *error = "CUDA stitch backend was not built";
    }
    return false;
}

}  // namespace hikquad::live
