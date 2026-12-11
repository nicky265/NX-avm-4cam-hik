// Frozen interface: stitching engines.
//
// Input is always a synchronized group of native frames (Bayer raw for the
// cameras); demosaic/remap/blend happen inside the engine. Output is written to
// a caller-provided cv::Mat that is reused every frame: engines must not
// allocate or clone the output in steady state.
//
// P2 extension owners:
//   - CPU demosaic/remap/blend, LUT v2, ROI: dir02 (src/live/stitch_cpu.cpp)
//   - CUDA engine: dir03 (src/live/gpu/*.cu, src/live/gpu/stitch_gpu_stub.cpp)
#pragma once

#include <memory>
#include <string>

#include <opencv2/core.hpp>

#include "avm/adaptive_feather.hpp"
#include "avm/dynamic_seam.hpp"
#include "avm/frame.hpp"

namespace avm {

struct StitchConfig {
    int camera_count = 4;
    /// Sensor geometry the calibration/LUT were built for. 0 = infer from the
    /// per-camera intrinsics during configure().
    int source_width = 0;
    int source_height = 0;
    int out_width = 2048;
    int out_height = 512;
    /// Directory containing camera_0...camera_N/{intrinsics.yml,lut.bin,weight.bin}
    std::string calibration_dir;
    /// Empty -> use calibration_dir for lut.bin/weight.bin.
    std::string lut_dir;
    /// LUT v2 flag consumed by dir02; P1 ignores it (v1 weights are used as-is).
    bool require_normalized_weights = false;
    /// Downgrade the "weight > 0 but map == -1" load-time failure to "zero
    /// those weights and renormalize" (with a warning). Default false: sampling
    /// an out-of-range map would silently pull a clamped border pixel into the
    /// seam, so refusing to start is the safe behaviour.
    bool allow_invalid_weight_map = false;
    /// stitch.adaptive_feather: switch from weight.bin (rest) to
    /// weight_motion.bin (wider feather) while the rack moves. Disabled by
    /// default; when disabled the engines load exactly one weight set.
    AdaptiveFeatherConfig adaptive_feather;
    /// stitch.dynamic_seam: per-frame seam finding. Only the GPU engine can
    /// honour it; the CPU engine rejects enabled=true at configure() time.
    DynamicSeamConfig dynamic_seam;
    /// Apply the optional per-camera linear-light gain (gain.json) after
    /// demosaic. true (default) is the production behaviour; false reproduces
    /// the legacy `hikquad::stitchFrames` math bit-for-bit so the standalone
    /// CLI can be diffed against the old tool (AVM-SEAM-README "equivalence").
    bool apply_gain = true;
};

class StitchEngine {
public:
    virtual ~StitchEngine() = default;

    virtual std::string name() const = 0;
    virtual bool available() const = 0;

    /// Load calibration/LUT/weights and preallocate internal buffers.
    /// Never throws on bad input: returns false and fills `error`.
    virtual bool configure(const StitchConfig& config, std::string* error) = 0;

    /// Stitch one synced group into `out_bgr` (CV_8UC3, out_width x out_height).
    /// `out_bgr` is preallocated by the caller and reused; an empty Mat may be
    /// allocated once. Never throws on data errors.
    virtual bool stitch(const SyncedSet& set, cv::Mat& out_bgr, std::string* error) = 0;
};

/// Per-phase wall-clock cost of the last stitch() call. Diagnostics only: it is
/// not part of the hot-path contract and may be reported by benchmarks.
struct StitchTimings {
    double demosaic_ms = 0.0;
    double blend_ms = 0.0;
    /// Adaptive-feather motion metric + hysteresis (0 when disabled).
    double motion_ms = 0.0;
    /// Dynamic seam (0 when disabled): GPU downsample source, energy map, DP,
    /// path smoothing/filter, host weight assembly + upload, and the frame-to-
    /// frame wait for the previous solve (0 in synchronous mode).
    double seam_downsample_ms = 0.0;
    double seam_energy_ms = 0.0;
    double seam_dp_ms = 0.0;
    double seam_smooth_ms = 0.0;
    double seam_weight_ms = 0.0;
    double seam_upload_ms = 0.0;
    double seam_wait_ms = 0.0;
    double total_ms = 0.0;
};

/// CPU engine (P2: ROI remap + fused per-pixel blend, zero steady-state alloc).
class CpuStitchEngine final : public StitchEngine {
public:
    CpuStitchEngine();
    ~CpuStitchEngine() override;
    CpuStitchEngine(const CpuStitchEngine&) = delete;
    CpuStitchEngine& operator=(const CpuStitchEngine&) = delete;

    std::string name() const override;
    bool available() const override;
    bool configure(const StitchConfig& config, std::string* error) override;
    bool stitch(const SyncedSet& set, cv::Mat& out_bgr, std::string* error) override;

    /// Timings of the most recent successful stitch(). Additive diagnostics
    /// accessor; frozen interfaces above are unchanged.
    const StitchTimings& lastTimings() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

std::unique_ptr<StitchEngine> createCpuStitchEngine();

}  // namespace avm
