// P1 CUDA stub: hikquad_gpu links (so the app can select --stitch gpu and get a
// clean error), but no kernel exists yet. dir03 replaces this file with a real
// implementation under src/live/gpu/*.
#include "hikquad/live/stitch_gpu.hpp"

namespace hikquad::live {

bool gpuStitchAvailable() noexcept { return false; }

std::string gpuStitchUnavailableReason() {
    return "GPU stitch backend is not implemented in P1; dir03 owns src/live/gpu/*";
}

std::unique_ptr<StitchEngine> createGpuStitchEngine(const GpuStitchConfig&) { return nullptr; }

}  // namespace hikquad::live
