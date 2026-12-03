// Internal helpers for the live capture path (dir01).
//
// Not part of the frozen public interface: this header is only included by
// src/live/camera_source.cpp, tools/capture_bench.cpp and the capture tests.
//
// Two pieces live here:
//   * TimestampMapper: maps a camera's `device_ts_ticks` to the host
//     CLOCK_MONOTONIC_RAW timebase. If the SDK reports
//     DeviceTimestampTickFrequency we only estimate the offset (median of a
//     sliding window, N=200); otherwise a least-squares line over the same
//     window estimates both offset and drift (ns per tick). It also converts
//     the host receive time to an *exposure start*: device_ts_ns is the
//     estimated exposure start, exposureMidNs() adds exposure/2.
//   * Nearest-neighbour pairing between per-camera rings.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <vector>

namespace hikquad::live::capture {

/// Window length for the offset/drift estimate (samples, ~10 s at 20 fps).
inline constexpr std::size_t kTimestampWindow = 200;
/// Samples required before the estimate is considered stable.
inline constexpr std::size_t kTimestampWarmup = 5;

struct TimestampEstimate {
    /// Estimated host CLOCK_MONOTONIC_RAW receive time of this frame, ns.
    std::int64_t mapped_rx_ns = 0;
    /// Estimated host CLOCK_MONOTONIC_RAW exposure start, ns. <=0 when the
    /// device timestamp is unusable (the sync layer then falls back to
    /// host_rx_ns).
    std::int64_t device_ts_ns = -1;
    /// SDK-reported tick frequency, or the regression estimate when the SDK
    /// node was not available.
    double device_tick_hz = 0.0;
    bool estimated_hz = false;
    bool warm = false;
};

class TimestampMapper {
public:
    explicit TimestampMapper(double known_tick_hz = 0.0)
        : known_hz_(known_tick_hz > 0.0 ? known_tick_hz : 0.0) {}

    /// Re-anchor after a reconnect: keeps the known frequency but forgets stale
    /// offset samples (old frames must not leak into the new mapping).
    void reset(double known_tick_hz) {
        known_hz_ = known_tick_hz > 0.0 ? known_tick_hz : 0.0;
        samples_.clear();
        ns_per_tick_ = known_hz_ > 0.0 ? 1.0e9 / known_hz_ : 0.0;
        estimated_hz_ = 0.0;
    }

    /// Records one grabbed frame. `host_rx_ns` must be sampled right after the
    /// SDK returned the frame. Returns the mapping for this frame.
    TimestampEstimate addSample(std::uint64_t ticks, double device_tick_hz_hint,
                                std::int64_t host_rx_ns, double exposure_us) {
        TimestampEstimate estimate;
        estimate.device_tick_hz = known_hz_ > 0.0 ? known_hz_ : device_tick_hz_hint;
        if (ticks == 0 || host_rx_ns <= 0) {
            // No usable device timestamp: callers fall back to host_rx_ns.
            return estimate;
        }

        if (known_hz_ <= 0.0 && device_tick_hz_hint > 0.0) {
            // The SDK became readable later (or the reconnect reported it).
            known_hz_ = device_tick_hz_hint;
            ns_per_tick_ = 1.0e9 / known_hz_;
        }

        samples_.push_back(Sample{ticks, host_rx_ns});
        while (samples_.size() > kTimestampWindow) {
            samples_.pop_front();
        }

        if (ns_per_tick_ <= 0.0) {
            ns_per_tick_ = 1.0;  // 1 ns per tick until regression has data
        }

        if (known_hz_ <= 0.0 && samples_.size() >= kTimestampWarmup) {
            double slope = 0.0;
            if (leastSquaresSlope(&slope) && slope > 0.0) {
                ns_per_tick_ = slope;
                estimated_hz_ = 1.0e9 / slope;
            }
            estimate.estimated_hz = estimated_hz_ > 0.0;
        }

        // Offset: robust median of (host_rx - ticks*ns_per_tick) over the
        // window. Drift shows up as a shifted offset as the window slides.
        offsets_.clear();
        offsets_.reserve(samples_.size());
        for (const Sample& sample : samples_) {
            offsets_.push_back(static_cast<double>(sample.host_rx_ns) -
                               ns_per_tick_ * static_cast<double>(sample.ticks));
        }
        const double offset = medianOf(offsets_);
        const double mapped = offset + ns_per_tick_ * static_cast<double>(ticks);

        estimate.mapped_rx_ns = static_cast<std::int64_t>(std::llround(mapped));
        const double exposure_ns = std::max(0.0, exposure_us) * 1000.0;
        // The SDK timestamp is taken after exposure + readout; subtracting the
        // exposure is the best available exposure-start estimate. Residual
        // transport latency stays in the mapping (constant per camera, so it
        // cancels for *relative* skew, which is what the sync layer needs).
        estimate.device_ts_ns =
            static_cast<std::int64_t>(std::llround(mapped - exposure_ns));
        estimate.warm = samples_.size() >= kTimestampWarmup;
        if (estimated_hz_ > 0.0) {
            estimate.device_tick_hz = estimated_hz_;
        } else if (device_tick_hz_hint > 0.0) {
            estimate.device_tick_hz = device_tick_hz_hint;
        }
        return estimate;
    }

    double knownTickHz() const { return known_hz_; }
    double estimatedTickHz() const { return estimated_hz_; }
    bool warm() const { return samples_.size() >= kTimestampWarmup; }

private:
    struct Sample {
        std::uint64_t ticks = 0;
        std::int64_t host_rx_ns = 0;
    };

    bool leastSquaresSlope(double* slope) const {
        if (samples_.size() < 2) {
            return false;
        }
        // Work on shifted values to keep the variance well conditioned: ticks
        // and monotonic ns are both large integers (~1e10..1e13).
        const double x0 = static_cast<double>(samples_.front().ticks);
        const double y0 = static_cast<double>(samples_.front().host_rx_ns);
        double mean_x = 0.0;
        double mean_y = 0.0;
        for (const Sample& sample : samples_) {
            mean_x += static_cast<double>(sample.ticks) - x0;
            mean_y += static_cast<double>(sample.host_rx_ns) - y0;
        }
        mean_x /= static_cast<double>(samples_.size());
        mean_y /= static_cast<double>(samples_.size());
        double cov = 0.0;
        double var = 0.0;
        for (const Sample& sample : samples_) {
            const double dx = static_cast<double>(sample.ticks) - x0 - mean_x;
            const double dy = static_cast<double>(sample.host_rx_ns) - y0 - mean_y;
            cov += dx * dy;
            var += dx * dx;
        }
        if (var <= 0.0) {
            return false;
        }
        *slope = cov / var;
        return std::isfinite(*slope);
    }

    static double medianOf(std::vector<double>& values) {
        const std::size_t mid = values.size() / 2;
        std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(mid),
                         values.end());
        return values[mid];
    }

    double known_hz_ = 0.0;
    double ns_per_tick_ = 0.0;
    double estimated_hz_ = 0.0;
    std::deque<Sample> samples_;
    std::vector<double> offsets_;
};

/// One candidate frame from a per-camera ring when pairing by nearest exposure
/// midpoint.
struct PairCandidate {
    std::int64_t mid_ns = -1;
    std::uint64_t sequence = 0;
    std::size_t ring_index = 0;
};

/// Median of the per-camera midpoints: robust against one camera being a whole
/// frame early or late (the odd one out does not drag the target).
inline std::int64_t medianMidpoint(std::vector<std::int64_t> values) {
    if (values.empty()) {
        return 0;
    }
    const std::size_t mid = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(mid),
                     values.end());
    if (values.size() % 2 == 1) {
        return values[mid];
    }
    const auto lower =
        *std::max_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(mid));
    return lower + (values[mid] - lower) / 2;
}

/// Picks the ring entry whose midpoint is closest to `target_ns`, ignoring
/// entries at or below `min_sequence` (already consumed). Returns ring.size()
/// when nothing newer is available.
inline std::size_t selectNearest(const std::vector<PairCandidate>& ring, std::int64_t target_ns,
                                 std::uint64_t min_sequence) {
    std::size_t best = ring.size();
    std::int64_t best_distance = 0;
    for (std::size_t i = 0; i < ring.size(); ++i) {
        const PairCandidate& candidate = ring[i];
        if (candidate.mid_ns <= 0 || candidate.sequence <= min_sequence) {
            continue;
        }
        const std::int64_t distance =
            candidate.mid_ns > target_ns ? candidate.mid_ns - target_ns : target_ns - candidate.mid_ns;
        if (best == ring.size() || distance < best_distance ||
            (distance == best_distance && candidate.sequence > ring[best].sequence)) {
            best = i;
            best_distance = distance;
        }
    }
    return best;
}

}  // namespace hikquad::live::capture
