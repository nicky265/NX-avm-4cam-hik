// Additive interface: per-camera linear-light gain produced by the offline
// AVM optimizer (avm_pipeline) as `gain.json`.
//
// The optimizer estimates multiplicative gains in linear light so that the four
// sensors agree inside the overlap regions (avm_pipeline/docs/01-optimization-spec.md
// §2.b). The runtime applies them as a per-camera, per-channel 256-entry uint8
// table, immediately after Bayer->BGR demosaic and before the LUT remap/blend:
//
//     LUT[i] = srgb_round(clamp(g * srgb_to_linear(i / 255), 0, 1))
//
// which is exactly the "three 256-entry tables, no pow() in the hot path"
// design the spec asks for. Both the CPU and the CUDA engine consume the same
// `CameraGain::table` bytes, so the two paths cannot drift.
//
// Backward compatibility is the hard requirement: no gain.json (the current
// state of every calibration directory) means identity gains, in which case no
// table lookup, no copy and no allocation happens at all.
#pragma once

#include <cstdint>
#include <string>

namespace hikquad::live {

inline constexpr int kMaxGainCameras = 8;

/// One camera's gain, pre-reduced to three 256-entry tables.
///
/// Channel order is B, G, R to match OpenCV's BGR samples and the demosaic
/// kernel's `uchar4(B, G, R, 255)` output; `gain.json` itself stores
/// `gain_bgr_linear` in the same B, G, R order.
struct CameraGain {
    bool configured = false;  ///< gain.json supplied values for this camera
    bool identity = true;     ///< tables are the identity map (skip everything)
    double luma = 1.0;        ///< gain_luma_linear, informational
    double bgr[3] = {1.0, 1.0, 1.0};  ///< linear-light gain, B, G, R
    std::uint8_t table[3][256] = {};  ///< table[0]=B, [1]=G, [2]=R

    /// 768 contiguous bytes, ready to upload to the GPU unchanged.
    const std::uint8_t* data() const noexcept { return &table[0][0]; }
};

struct GainTables {
    int count = 0;      ///< cameras covered (== the engine's camera_count)
    bool found = false; ///< at least one gain.json was loaded
    bool any = false;   ///< at least one camera has a non-identity gain
    CameraGain cameras[kMaxGainCameras];
};

/// Load gain tables for `camera_count` cameras from `lut_root` (the engine's
/// LUT/weight root: `lut_dir` when set, otherwise `calibration_dir`).
///
/// Per camera the search order is
///   1. `<lut_root>/camera_<k>/gain.json`  (preferred; may hold a single entry
///      object or a `per_camera` array), then
///   2. `<lut_root>/gain.json` with a `per_camera` array.
/// A camera with no entry keeps identity gains. A gain.json that is present but
/// cannot be honoured (broken JSON, non-finite/non-positive gain) is an error:
/// the spec requires failing loudly instead of silently running at 1.0.
///
/// Prints one `GAIN:` line per camera (luma plus B, G, R to 3 decimals) so the
/// applied values can be checked on site.
bool loadGainTables(const std::string& lut_root, int camera_count, GainTables* tables,
                    std::string* error);

/// Exposed for tests: srgb_to_linear() on an 8-bit value scaled to [0, 1].
double gainSrgbToLinear(double srgb) noexcept;
/// Exposed for tests: linear_to_srgb() on [0, 1].
double gainLinearToSrgb(double linear) noexcept;
/// Exposed for tests: one table entry for gain `g` and 8-bit input `value`.
std::uint8_t gainTableEntry(double g, int value) noexcept;

}  // namespace hikquad::live
