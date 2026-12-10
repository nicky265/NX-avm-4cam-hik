// Global master/slave software auto exposure (AE) for the four-camera ring.
//
// Why software AE instead of the camera's own ExposureAuto: the four cameras
// must change exposure *together*, otherwise their brightness ratio drifts over
// time and the (already 2-2.6x noisier) seam luminance step starts moving.
// Per-camera AE cannot guarantee that. This module therefore runs one PI
// controller on the master camera (cam0 by default) and broadcasts the single
// exposure/gain pair to every camera in the same update. The existing
// gain.json per-camera relative gain still handles the static four-camera
// brightness difference; AE only owns the global level.
//
// The header is deliberately free of MVS and CUDA types: the controller is a
// pure function of LumaStats and is unit-tested with a synthetic brightness
// sequence (tests/test_live_auto_exposure.cpp). Camera writes live in
// src/live/camera_source.cpp.
#pragma once

#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "hikquad/live/frame.hpp"

namespace hikquad::live {

struct AutoExposureConfig {
    bool enabled = false;
    /// "oneshot" (default): converge once at startup, then lock the pair -- no
    /// exposure change while the rack moves, so the seam brightness step is
    /// constant in time. "continuous": keep re-tuning (legacy). "master_slave"
    /// is accepted as a legacy alias of continuous. The master camera's
    /// measurement drives one setting written to all four cameras.
    std::string mode = "oneshot";
    int master_index = 0;  ///< which camera supplies the luma measurement
    double target_luma = 90.0;

    double exposure_min_us = 2000.0;
    /// Exposure is the anti-blur knob, not the brightness knob. 25 ms at the
    /// measured 25 deg/s rack speed is ~5.5 px of smear; 90 ms was ~19 px,
    /// worse than the seam it was meant to help. Above this cap the remaining
    /// EV goes to gain.
    double exposure_max_us = 25000.0;
    double gain_min_db = 0.0;
    /// Hardware ceiling measured 2026-12-09: MV-CB060-10UC-S rejects >23.694 dB
    /// (read-back clamps), so the usable range tops out at 23.5 dB.
    double gain_max_db = 23.5;

    /// Motion-aware exposure: when the frame-to-frame motion scalar (same
    /// 1/8-size gray MAD as stitch.adaptive_feather) exceeds
    /// motion_threshold, clamp exposure to motion_exposure_max_us and pay the
    /// missing EV with gain; restore after recover_frames without motion.
    /// Only meaningful in continuous mode: in oneshot the pair is frozen, so a
    /// moving rack cannot change exposure at all. Default off per 2026-12-10.
    bool motion_aware = false;
    double motion_exposure_max_us = 15000.0;
    int motion_recover_frames = 20;
    double motion_threshold = 3.0;

    /// Optional re-lock trigger (default off = "lock for the whole run"). While
    /// locked, a saturated fraction above rerun_frac for rerun_seconds re-arms
    /// one AE pass, at most rerun_max times (e.g. someone turns all lights on).
    bool rerun_enabled = false;
    double rerun_frac = 0.05;
    double rerun_seconds = 5.0;
    int rerun_max = 3;

    int update_interval_ms = 1500;
    double kp = 0.35;
    double ki = 0.05;
    /// p99_sat above this (fraction of pixels >= 250) forces exposure down.
    double saturation_limit = 0.005;
    /// Per-update EV clamp and sleep/wake hysteresis (fractions of target).
    double max_step_ev = 0.5;
    double sleep_band = 0.05;
    double wake_band = 0.15;
    int sleep_updates = 3;
    /// 1/8 downsampling by default: 1840x1840 -> 230x230 before the histogram.
    int downsample = 8;
    /// Optional per-camera gain offsets (dB). Empty or shorter than the camera
    /// count means 0 dB for the missing entries. Default 0 keeps all four
    /// identical; the relative camera difference is gain.json's job.
    std::vector<double> per_camera_offset_db;
    /// Optional CSV log (one row per update tick). Empty disables it.
    std::string csv_path;
};

/// One luma measurement from a frame.
struct LumaStats {
    double p50 = 0.0;          ///< median gray level (0..255)
    double p99_sat = 0.0;      ///< fraction of pixels >= saturation_level
    double mean = 0.0;         ///< arithmetic mean gray level
    int pixels = 0;            ///< number of downsampled samples
};

/// Convert one raw frame to gray, downsample by `downsample` (INTER_AREA), then
/// compute p50 / saturated fraction / mean. `format` is the frame's native
/// layout; Bayer is demosaiced, Mono8 is used as-is, BGR/RGB is converted.
LumaStats measureLuma(const cv::Mat& raw, PixelFormat format, int downsample = 8,
                      int saturation_level = 250);

/// Mean gray level only (cheaper than measureLuma): used for the per-camera
/// spread line of the AE log. Bayer is averaged as a mosaic, which is fine for
/// a relative four-camera comparison.
double measureMean(const cv::Mat& raw, PixelFormat format, int downsample = 8);

enum class AeReason {
    Disabled = 0,
    MasterUnavailable,
    Converged,   ///< asleep, no adjustment this tick
    Adjusted,    ///< a new exposure/gain pair was produced
    Saturated,   ///< p99_sat at/above limit drove (or bounded) the decision
};

struct AeDecision {
    bool apply = false;      ///< caller must write exposure_us/gain_db to all cameras
    bool asleep = false;     ///< controller is in the converged sleep state
    /// True when sleep was reached with p99_sat at the limit and p50 still below
    /// target: the target is not reachable without more clipping. The controller
    /// holds there (no hunting) until the scene brightness changes a lot.
    bool clip_limited = false;
    /// Motion scaler this tick and whether the reduced motion cap is active.
    double motion = 0.0;
    bool motion_limited = false;
    /// Oneshot mode: the pair is frozen at the converged value. No writes may
    /// ever follow a tick that reports this.
    bool locked = false;
    /// This tick re-armed the controller (rerun_on_sustained_saturation).
    bool unlocked = false;
    /// Motion exceeded the threshold but the exposure cut was skipped because
    /// there is not enough gain headroom to keep the brightness (seen in this
    /// room: gain already at the 23.5 dB ceiling).
    bool motion_blocked = false;
    double exposure_us = 0.0;
    double gain_db = 0.0;
    double ev = 0.0;         ///< EV delta applied this tick (natural-log units)
    LumaStats stats;
    AeReason reason = AeReason::Disabled;
};

/// Pure PI controller. All adjust/no-adjust decisions are here; no hardware.
class AutoExposureController {
public:
    explicit AutoExposureController(AutoExposureConfig config = {});

    /// Seed the controller with the exposure/gain the cameras currently hold.
    void reset(double exposure_us, double gain_db);

    /// One control tick. `update_interval_ms` is the caller's timing; the
    /// integral is per tick (kp/ki are tuned for the default 1500 ms).
    /// `motion` is the mean per-camera 1/8 gray MAD since the previous tick
    /// (0 = no measurement); motion_threshold uses the adaptive-feather scale.
    AeDecision update(const LumaStats& stats, double motion = 0.0);

    /// Adopt the value read back from the device (clamped by the camera) so the
    /// next tick starts from reality instead of the requested value.
    void setState(double exposure_us, double gain_db);

    const AutoExposureConfig& config() const noexcept { return config_; }
    double exposureUs() const noexcept { return exposure_us_; }
    double gainDb() const noexcept { return gain_db_; }
    bool asleep() const noexcept { return asleep_; }
    bool enabled() const noexcept { return config_.enabled; }
    /// True once a oneshot AE pass has locked the exposure/gain pair.
    bool locked() const noexcept { return locked_; }
    /// Total reruns granted by rerun_on_sustained_saturation.
    int reruns() const noexcept { return reruns_; }

private:
    AutoExposureConfig config_;
    double exposure_us_ = 0.0;
    double gain_db_ = 0.0;
    // Values actually requested from the camera last time. Device gain
    // read-back is quantised (asking 15.1 dB reads 15.1139 dB), so "did we
    // move?" must compare against the request, not the read-back.
    double applied_exposure_us_ = 0.0;
    double applied_gain_db_ = 0.0;
    double integral_ = 0.0;
    int stable_ticks_ = 0;
    bool asleep_ = false;
    bool locked_ = false;
    int reruns_ = 0;
    int sat_above_ticks_ = 0;
    bool clip_limited_ = false;
    bool motion_mode_ = false;
    int motion_above_ticks_ = 0;  ///< consecutive above-threshold samples
    int motion_below_ticks_ = 0;
    double sleep_p50_ = 0.0;  ///< p50 when clip-limited sleep was entered
    bool initialized_ = false;
};

}  // namespace hikquad::live
