#include "hikquad/live/sync.hpp"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace hikquad::live {

SyncSelector::SyncSelector(const SyncConfig& config) : config_(config) {
    if (config_.camera_count <= 0) {
        throw std::invalid_argument("SyncSelector: camera_count must be positive");
    }
}

bool SyncSelector::select(SyncedSet& set) {
    set.pair_ok = false;
    set.skew_ms = 0.0;
    set.target_ns = 0;
    set.drop_reason.clear();

    if (static_cast<int>(set.frames.size()) != config_.camera_count) {
        set.drop_reason = "expected " + std::to_string(config_.camera_count) +
                          " frames, got " + std::to_string(set.frames.size());
        ++stats_.rejected_incomplete;
        return false;
    }

    std::sort(set.frames.begin(), set.frames.end(), [](const Frame& a, const Frame& b) {
        return a.camera_index < b.camera_index;
    });

    const Frame& first = set.frames.front();
    for (int i = 0; i < config_.camera_count; ++i) {
        const Frame& frame = set.frames[static_cast<std::size_t>(i)];
        if (frame.camera_index != i) {
            set.drop_reason = "missing camera " + std::to_string(i) +
                              " (duplicate or unknown camera index)";
            ++stats_.rejected_incomplete;
            return false;
        }
        if (frame.empty()) {
            set.drop_reason = "camera " + std::to_string(i) + " frame is empty";
            ++stats_.rejected_incomplete;
            return false;
        }
        if (config_.require_complete && !frame.complete) {
            set.drop_reason = "camera " + std::to_string(i) + " frame incomplete";
            ++stats_.rejected_incomplete;
            return false;
        }
        if (frame.width != first.width || frame.height != first.height) {
            set.drop_reason = "camera " + std::to_string(i) + " geometry " +
                              std::to_string(frame.width) + "x" +
                              std::to_string(frame.height) + " differs from " +
                              std::to_string(first.width) + "x" +
                              std::to_string(first.height);
            ++stats_.rejected_geometry;
            return false;
        }
    }

    const bool all_device = config_.use_device_timestamps &&
                            std::all_of(set.frames.begin(), set.frames.end(),
                                        [](const Frame& f) { return f.device_ts_ns >= 0; });

    std::vector<std::int64_t> instants;
    instants.reserve(set.frames.size());
    for (const Frame& frame : set.frames) {
        std::int64_t t = all_device ? frame.device_ts_ns : frame.host_rx_ns;
        if (!all_device && t <= 0) {
            t = frame.host_time_ns;
        }
        if (t <= 0) {
            set.drop_reason = "camera " + std::to_string(frame.camera_index) +
                              " has no usable timestamp";
            ++stats_.rejected_incomplete;
            return false;
        }
        if (config_.exposure_midpoint && frame.exposure_us > 0.0) {
            t += static_cast<std::int64_t>(frame.exposure_us * 1000.0 * 0.5);
        }
        instants.push_back(t);
    }

    const auto minmax = std::minmax_element(instants.begin(), instants.end());
    set.target_ns = (*minmax.first + *minmax.second) / 2;
    set.skew_ms = static_cast<double>(*minmax.second - *minmax.first) / 1.0e6;

    // Staleness is judged per frame: a set is stale when *any* camera frame is
    // older than max_age_ms. Using the newest frame would let one wedged camera
    // pass forever as long as the others keep delivering.
    std::int64_t oldest_host_rx = 0;
    for (const Frame& frame : set.frames) {
        if (frame.host_rx_ns <= 0) {
            continue;
        }
        oldest_host_rx =
            oldest_host_rx == 0 ? frame.host_rx_ns : std::min(oldest_host_rx, frame.host_rx_ns);
    }
    if (oldest_host_rx > 0 && config_.max_age_ms > 0.0) {
        const double age_ms = static_cast<double>(monotonicNowNs() - oldest_host_rx) / 1.0e6;
        if (age_ms > config_.max_age_ms) {
            set.stale = true;
            set.drop_reason = "frame set is stale (" + std::to_string(age_ms) + " ms old)";
            ++stats_.rejected_stale;
            return false;
        }
    }
    set.stale = false;

    if (set.skew_ms > config_.max_skew_ms) {
        set.drop_reason = "skew " + std::to_string(set.skew_ms) + " ms exceeds " +
                          std::to_string(config_.max_skew_ms) + " ms";
        ++stats_.rejected_skew;
        return false;
    }

    set.pair_ok = true;
    ++stats_.selected;
    return true;
}

}  // namespace hikquad::live
