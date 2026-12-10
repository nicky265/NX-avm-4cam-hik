// Runtime adaptive seam feathering (N=16 rest / N=32 motion).
//
// The offline runs ship two weight sets for the same seam/geometry: a 16 px
// feather that is sharpest when the rack is still, and a 32 px feather that
// absorbs the ~19 px inter-frame misalignment seen while the rack rotates.
// This gate picks one set from a cheap frame-to-frame motion metric and applies
// hysteresis so a single noisy frame cannot make the panorama flicker.
#pragma once

#include <array>
#include <string>

#include <opencv2/core.hpp>

#include "hikquad/live/frame.hpp"

namespace hikquad::live {

/// `stitch.adaptive_feather` in the live JSON config.
struct AdaptiveFeatherConfig {
    bool enabled = false;
    /// Brightness-normalized motion threshold:
    ///   d_norm = mean|I_t - I_{t-1}| / max(mean(I_t), mean(I_{t-1}), 1)
    /// measured on the existing 1/8-size gray frames, so the same motion has
    /// the same value at 15 ms and 25 ms exposures.
    double motion_threshold_rel = 0.035;
    /// Effective threshold = max(motion_threshold_rel, baseline * noise_floor_k),
    /// where `baseline` is the slow 10th-percentile of recent rest-frame d_norm.
    /// This keeps dark-scene noise from ever crossing the threshold on its own.
    double noise_floor_k = 3.0;
    /// Consecutive frames above/below the threshold before the set changes.
    int hysteresis_frames = 3;
    /// Alternative weight file, relative to each camera directory (or an
    /// absolute path shared by all cameras).
    std::string alt_weight_file = "weight_motion.bin";
    /// Legacy absolute threshold in 8-bit gray levels. Only a positive value
    /// selects the old absolute path (threshold, release = threshold * 0.5);
    /// 0 keeps the normalized path above.
    double motion_threshold = 0.0;
};

/// One gate update, for logging and tests.
struct MotionSample {
    /// Active metric: normalized d_norm on the relative path, absolute 8-bit
    /// gray MAD on the legacy path.
    double mean = 0.0;
    double max = 0.0;    ///< largest per-camera metric (diagnostic)
    std::array<double, 8> per_camera{};
    int camera_count = 0;
    bool valid = false;  ///< false on the first set (no previous frame yet)
    bool switched = false;
    bool motion_active = false;
    /// Threshold used for this frame (release threshold = 0.6 * this, or 0.5 *
    /// this on the legacy path).
    double threshold = 0.0;
    /// Current slow noise baseline (0 until the first rest window completes).
    double baseline = 0.0;
    bool baseline_ready = false;
    bool normalized = false;  ///< true when the normalized path is active
};

/// Computes the motion metric and applies the two-level hysteresis.
///
/// The metric is the mean absolute difference between the current and the
/// previous frame after a 1/8 INTER_NEAREST downscale and grayscale
/// conversion, averaged over the cameras. Bayer frames are downscaled as a
/// mosaic: the per-frame difference is still a valid motion signal and costs
/// no demosaic. All Mats are per camera and reused, so the steady-state pass
/// allocates nothing and can run across the OpenCV worker pool.
class MotionFeatherGate {
public:
    explicit MotionFeatherGate(const AdaptiveFeatherConfig& config = AdaptiveFeatherConfig());

    void reset();

    /// Consume one synced set and update the state machine. First call after
    /// reset() only records the reference frames (sample.valid == false).
    /// Returns true when a sample was produced.
    bool update(const SyncedSet& set, MotionSample* sample);

    bool motionActive() const { return motion_active_; }
    int consecutiveAbove() const { return above_count_; }
    int consecutiveBelow() const { return below_count_; }
    const AdaptiveFeatherConfig& config() const { return config_; }

    /// Gray 1/8 downscale + mean absolute difference. Previous/current may be
    /// any of the frame layouts the engines accept (1/3/4 channels, 8-bit).
    /// Returns -1 when the two frames are not comparable.
    static double frameDifference(const cv::Mat& previous, const cv::Mat& current);

    /// Brightness-normalized variant of frameDifference():
    /// mean|previous-current| / max(mean(previous), mean(current), 1).
    /// Returns -1 when the two frames are not comparable.
    static double normalizedFrameDifference(const cv::Mat& previous, const cv::Mat& current);

private:
    AdaptiveFeatherConfig config_;
    std::array<cv::Mat, 8> previous_small_;
    std::array<cv::Mat, 8> current_small_;
    std::array<cv::Mat, 8> color_scratch_;
    std::array<cv::Mat, 8> difference_;
    std::array<bool, 8> have_previous_{};
    std::array<double, 8> previous_mean_{};
    std::array<double, 32> rest_samples_{};
    int rest_count_ = 0;
    double baseline_ = 0.0;
    bool baseline_ready_ = false;
    bool trace_ = false;
    int camera_count_ = 0;
    int above_count_ = 0;
    int below_count_ = 0;
    bool motion_active_ = false;
};

}  // namespace hikquad::live
