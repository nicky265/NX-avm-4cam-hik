// CPU-only build: hikquad_gpu is not built, so the GPU backend reports that it
// was compiled out. the standalone package ships this stub when AVM_ENABLE_GPU=OFF and this file is replaced by the
// CUDA build variant when AVM_ENABLE_GPU=ON.
#include "avm/dynamic_seam.hpp"
#include "avm/stitch_gpu.hpp"

namespace avm {

bool gpuStitchAvailable() noexcept { return false; }

std::string gpuStitchUnavailableReason() {
    return "GPU stitch backend was not built (AVM_ENABLE_GPU=OFF or CUDA not found); "
           "the standalone package ships this stub when AVM_ENABLE_GPU=OFF";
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

}  // namespace avm
