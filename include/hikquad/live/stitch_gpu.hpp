// Frozen interface: optional CUDA stitching backend.
//
// hikquad_gpu is built only when HIK_QUAD_ENABLE_CUDA=ON. In P1 it contains a
// linkable stub: gpuStitchAvailable()==false and createGpuStitchEngine()
// returns nullptr plus a human-readable reason. The rest of the pipeline
// (including `hik_quad_live --stitch gpu`) must report that error cleanly.
//
// P2 extension owner: dir03 (src/live/gpu/*)
#pragma once

#include <memory>
#include <string>

#include "hikquad/live/stitch.hpp"

namespace hikquad::live {

struct GpuStitchConfig {
    int device_id = 0;
    bool use_pinned_host = true;
    int streams = 1;
    /// Keep GPU frame uploads on device between stages (dir03).
    bool keep_device_inputs = false;
};

/// True only when a real CUDA implementation is linked.
bool gpuStitchAvailable() noexcept;

/// Why the GPU backend is unavailable (empty when available()).
std::string gpuStitchUnavailableReason();

/// Returns nullptr when the backend was not built or not implemented.
std::unique_ptr<StitchEngine> createGpuStitchEngine(const GpuStitchConfig& config);

}  // namespace hikquad::live
