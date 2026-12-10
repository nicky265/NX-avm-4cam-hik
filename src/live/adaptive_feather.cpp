#include "hikquad/live/adaptive_feather.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include <opencv2/imgproc.hpp>

namespace hikquad::live {
namespace {

constexpr int kDownscale = 8;
constexpr int kMaxCameras = 8;
/// Rest frames collected before the 10th-percentile noise baseline is updated.
constexpr int kBaselineWindow = 30;
/// Release threshold relative to the trigger threshold (normalized path).
constexpr double kReleaseRatio = 0.6;
/// Release threshold relative to the trigger threshold (legacy path).
constexpr double kLegacyReleaseRatio = 0.5;

/// Luma of one point-sampled pixel. BGR uses the usual integer approximation
/// (B + 2G + R) / 4; single-channel Bayer/Mono is used as-is.
inline int sampleLuma(const std::uint8_t* pixel, int channels) {
    if (channels == 1) {
        return pixel[0];
    }
    if (channels == 3) {
        return (static_cast<int>(pixel[0]) + 2 * static_cast<int>(pixel[1]) +
                static_cast<int>(pixel[2])) /
               4;
    }
    return (static_cast<int>(pixel[0]) + 2 * static_cast<int>(pixel[1]) +
            static_cast<int>(pixel[2]) + 2 * static_cast<int>(pixel[3])) /
           6;
}

}  // namespace

MotionFeatherGate::MotionFeatherGate(const AdaptiveFeatherConfig& config) : config_(config) {
    if (config_.hysteresis_frames < 1) {
        config_.hysteresis_frames = 1;
    }
    if (config_.motion_threshold < 0.0) {
        config_.motion_threshold = 0.0;
    }
    if (config_.motion_threshold_rel < 0.0) {
        config_.motion_threshold_rel = 0.0;
    }
    if (config_.noise_floor_k < 0.0) {
        config_.noise_floor_k = 0.0;
    }
    const char* trace = std::getenv("HIKQUAD_ADAPTIVE_FEATHER_TRACE");
    trace_ = trace != nullptr && trace[0] != '\0' && trace[0] != '0';
}

void MotionFeatherGate::reset() {
    for (cv::Mat& frame : previous_small_) {
        frame.release();
    }
    have_previous_.fill(false);
    camera_count_ = 0;
    above_count_ = 0;
    below_count_ = 0;
    motion_active_ = false;
    rest_count_ = 0;
    baseline_ = 0.0;
    baseline_ready_ = false;
    previous_mean_.fill(0.0);
}

// 1/8 INTER_NEAREST downscale + grayscale + mean absolute difference, the
// reference implementation used by tests and diagnostics. The hot path in
// update() does the same thing with preallocated per-camera Mats.
double MotionFeatherGate::frameDifference(const cv::Mat& previous, const cv::Mat& current) {
    if (previous.empty() || current.empty() || previous.depth() != CV_8U ||
        current.depth() != CV_8U || previous.channels() != current.channels() ||
        previous.size() != current.size()) {
        return -1.0;
    }
    const int channels = current.channels();
    if (channels != 1 && channels != 3 && channels != 4) {
        return -1.0;
    }
    const cv::Size small(std::max(1, current.cols / kDownscale),
                         std::max(1, current.rows / kDownscale));
    cv::Mat prev_gray;
    cv::Mat cur_gray;
    if (channels == 1) {
        cv::resize(previous, prev_gray, small, 0.0, 0.0, cv::INTER_NEAREST);
        cv::resize(current, cur_gray, small, 0.0, 0.0, cv::INTER_NEAREST);
    } else {
        cv::Mat prev_color;
        cv::Mat cur_color;
        cv::resize(previous, prev_color, small, 0.0, 0.0, cv::INTER_NEAREST);
        cv::resize(current, cur_color, small, 0.0, 0.0, cv::INTER_NEAREST);
        cv::cvtColor(prev_color, prev_gray,
                     channels == 3 ? cv::COLOR_BGR2GRAY : cv::COLOR_BGRA2GRAY);
        cv::cvtColor(cur_color, cur_gray,
                     channels == 3 ? cv::COLOR_BGR2GRAY : cv::COLOR_BGRA2GRAY);
    }
    cv::Mat diff;
    cv::absdiff(prev_gray, cur_gray, diff);
    return cv::mean(diff)[0];
}

double MotionFeatherGate::normalizedFrameDifference(const cv::Mat& previous,
                                                    const cv::Mat& current) {
    if (previous.empty() || current.empty() || previous.depth() != CV_8U ||
        current.depth() != CV_8U || previous.channels() != current.channels() ||
        previous.size() != current.size()) {
        return -1.0;
    }
    const int channels = current.channels();
    if (channels != 1 && channels != 3 && channels != 4) {
        return -1.0;
    }
    const cv::Size small(std::max(1, current.cols / kDownscale),
                         std::max(1, current.rows / kDownscale));
    cv::Mat prev_gray;
    cv::Mat cur_gray;
    if (channels == 1) {
        cv::resize(previous, prev_gray, small, 0.0, 0.0, cv::INTER_NEAREST);
        cv::resize(current, cur_gray, small, 0.0, 0.0, cv::INTER_NEAREST);
    } else {
        cv::Mat prev_color;
        cv::Mat cur_color;
        cv::resize(previous, prev_color, small, 0.0, 0.0, cv::INTER_NEAREST);
        cv::resize(current, cur_color, small, 0.0, 0.0, cv::INTER_NEAREST);
        cv::cvtColor(prev_color, prev_gray,
                     channels == 3 ? cv::COLOR_BGR2GRAY : cv::COLOR_BGRA2GRAY);
        cv::cvtColor(cur_color, cur_gray,
                     channels == 3 ? cv::COLOR_BGR2GRAY : cv::COLOR_BGRA2GRAY);
    }
    cv::Mat diff;
    cv::absdiff(prev_gray, cur_gray, diff);
    const double denominator =
        std::max({cv::mean(prev_gray)[0], cv::mean(cur_gray)[0], 1.0});
    return cv::mean(diff)[0] / denominator;
}

namespace {

/// 10th percentile of the first `count` entries (linear-free, nearest rank).
double tenthPercentile(const std::array<double, 32>& values, int count) {
    std::array<double, 32> sorted = values;
    std::sort(sorted.begin(), sorted.begin() + count);
    int index = static_cast<int>(std::ceil(0.10 * count)) - 1;
    index = std::clamp(index, 0, count - 1);
    return sorted[static_cast<std::size_t>(index)];
}

}  // namespace

bool MotionFeatherGate::update(const SyncedSet& set, MotionSample* sample) {
    MotionSample local;
    if (sample == nullptr) {
        sample = &local;
    }
    *sample = MotionSample{};

    const int count = static_cast<int>(set.frames.size());
    if (count <= 0 || count > kMaxCameras) {
        return false;
    }
    if (count != camera_count_) {
        reset();
        camera_count_ = count;
    }

    struct CameraWork {
        double absolute = 0.0;  ///< 8-bit gray MAD
        double normalized = 0.0;  ///< absolute / max(mean previous, mean current)
        bool ok = true;
        bool established = false;
    };
    std::array<CameraWork, kMaxCameras> work;

    // The cameras are independent; spreading the downscale over the worker pool
    // keeps the whole metric around 0.2 ms for 4x1840x1840 BGR replay frames.
    cv::parallel_for_(cv::Range(0, count), [&](const cv::Range& range) {
        for (int camera = range.start; camera < range.end; ++camera) {
            const cv::Mat& raw = set.frames[static_cast<std::size_t>(camera)].raw;
            if (raw.empty() || raw.depth() != CV_8U) {
                work[camera].ok = false;
                continue;
            }
            const int channels = raw.channels();
            if (channels != 1 && channels != 3 && channels != 4) {
                work[camera].ok = false;
                continue;
            }
            const cv::Size small(std::max(1, raw.cols / kDownscale),
                                 std::max(1, raw.rows / kDownscale));
            cv::Mat& current = current_small_[static_cast<std::size_t>(camera)];
            cv::Mat& color = color_scratch_[static_cast<std::size_t>(camera)];
            if (channels == 1) {
                cv::resize(raw, current, small, 0.0, 0.0, cv::INTER_NEAREST);
            } else {
                cv::resize(raw, color, small, 0.0, 0.0, cv::INTER_NEAREST);
                cv::cvtColor(color, current,
                             channels == 3 ? cv::COLOR_BGR2GRAY : cv::COLOR_BGRA2GRAY);
            }

            const double current_mean = cv::mean(current)[0];
            cv::Mat& previous = previous_small_[static_cast<std::size_t>(camera)];
            if (!have_previous_[static_cast<std::size_t>(camera)]) {
                current.copyTo(previous);
                previous_mean_[static_cast<std::size_t>(camera)] = current_mean;
                have_previous_[static_cast<std::size_t>(camera)] = true;
                work[camera].established = false;
                continue;
            }
            cv::Mat& diff = difference_[static_cast<std::size_t>(camera)];
            cv::absdiff(previous, current, diff);
            const double absolute = cv::mean(diff)[0];
            const double denominator =
                std::max({previous_mean_[static_cast<std::size_t>(camera)],
                          current_mean, 1.0});
            work[camera].absolute = absolute;
            work[camera].normalized = absolute / denominator;
            current.copyTo(previous);
            previous_mean_[static_cast<std::size_t>(camera)] = current_mean;
            work[camera].established = true;
        }
    });

    const bool legacy = config_.motion_threshold > 0.0;
    sample->normalized = !legacy;

    bool valid = true;
    double sum = 0.0;
    for (int camera = 0; camera < count; ++camera) {
        if (!work[camera].ok) {
            return false;
        }
        valid = valid && work[camera].established;
        const double metric = legacy ? work[camera].absolute : work[camera].normalized;
        sample->per_camera[static_cast<std::size_t>(camera)] = metric;
        sample->max = std::max(sample->max, metric);
        sum += metric;
    }
    sample->camera_count = count;
    sample->mean = sum / count;

    // The first set only establishes the reference frames.
    if (!valid) {
        sample->valid = false;
        sample->motion_active = motion_active_;
        sample->threshold = legacy ? config_.motion_threshold : config_.motion_threshold_rel;
        sample->baseline = baseline_;
        sample->baseline_ready = baseline_ready_;
        return true;
    }

    sample->valid = true;
    const int hysteresis = std::max(1, config_.hysteresis_frames);

    // Slow noise baseline: only rest frames contribute, so sustained motion
    // cannot raise the threshold. The first window bootstraps the baseline.
    if (!legacy && !motion_active_) {
        rest_samples_[static_cast<std::size_t>(rest_count_++)] = sample->mean;
        if (rest_count_ >= kBaselineWindow) {
            const double p10 = tenthPercentile(rest_samples_, rest_count_);
            baseline_ = baseline_ready_ ? 0.9 * baseline_ + 0.1 * p10 : p10;
            baseline_ready_ = true;
            rest_count_ = 0;
        }
    }

    double threshold = 0.0;
    if (legacy) {
        threshold = config_.motion_threshold;
    } else if (baseline_ready_) {
        threshold = std::max(config_.motion_threshold_rel,
                             baseline_ * config_.noise_floor_k);
    } else {
        // No noise reference yet: hold rest instead of trusting the startup
        // transient (dark-scene AGC/exposure settling reads as motion).
        threshold = config_.motion_threshold_rel;
    }
    sample->threshold = threshold;
    sample->baseline = baseline_;
    sample->baseline_ready = baseline_ready_;

    const bool warmup = !legacy && !baseline_ready_;

    const double release =
        threshold * (legacy ? kLegacyReleaseRatio : kReleaseRatio);

    if (warmup) {
        // Nothing to do: stay on the rest set until the noise reference exists.
    } else if (!motion_active_) {
        if (sample->mean > threshold) {
            ++above_count_;
            below_count_ = 0;
            if (above_count_ >= hysteresis) {
                motion_active_ = true;
                above_count_ = 0;
                sample->switched = true;
            }
        } else {
            above_count_ = 0;
        }
    } else {
        if (sample->mean < release) {
            ++below_count_;
            above_count_ = 0;
            if (below_count_ >= hysteresis) {
                motion_active_ = false;
                below_count_ = 0;
                sample->switched = true;
            }
        } else {
            below_count_ = 0;
        }
    }
    sample->motion_active = motion_active_;

    if (trace_) {
        std::fprintf(stderr,
                     "FEATHER motion=%.5f max=%.2f thr=%.5f base=%.5f ready=%d active=%d\n",
                     sample->mean, sample->max, sample->threshold, sample->baseline,
                     sample->baseline_ready ? 1 : 0, sample->motion_active ? 1 : 0);
    }
    return true;
}

}  // namespace hikquad::live
