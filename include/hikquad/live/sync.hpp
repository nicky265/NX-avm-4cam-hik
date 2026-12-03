// Frozen interface: multi-camera synchronization.
//
// P1 implements a simple, deterministic nearest-neighbour decision on exposure
// midpoints (device timestamps when all cameras expose them, host receive time
// otherwise). It intentionally does NOT estimate per-camera clock offsets;
// dir01 owns the sliding-window mapping/regression CPU implementation.
//
// P2 extension owner: dir01 (src/live/sync_selector.cpp)
#pragma once

#include <cstdint>
#include <string>

#include "hikquad/live/frame.hpp"

namespace hikquad::live {

struct SyncConfig {
    int camera_count = 4;
    /// Maximum allowed spread of exposure midpoints. Free-run 20 fps cameras
    /// have a 50 ms frame period; the P1 gate accepts up to one frame period.
    double max_skew_ms = 50.0;
    /// Drop a set whose newest host_receive timestamp is older than this.
    double max_age_ms = 500.0;
    bool require_complete = true;
    bool use_device_timestamps = true;
    /// Add exposure/2 when computing the comparison instant.
    bool exposure_midpoint = true;
};

struct SyncStats {
    std::uint64_t selected = 0;
    std::uint64_t rejected_incomplete = 0;
    std::uint64_t rejected_skew = 0;
    std::uint64_t rejected_stale = 0;
    std::uint64_t rejected_geometry = 0;
};

/// Stateless decision unit over one already-collected frame group.
///
/// Future dir01 API can add push()/tryPair() without changing select().
class SyncSelector {
public:
    explicit SyncSelector(const SyncConfig& config = {});

    /// Fills pairing fields of `set` and returns set.pair_ok.
    /// On failure, set.drop_reason explains the decision and set.pair_ok=false.
    bool select(SyncedSet& set);

    const SyncConfig& config() const noexcept { return config_; }
    SyncStats stats() const noexcept { return stats_; }
    void resetStats() noexcept { stats_ = {}; }

private:
    SyncConfig config_;
    SyncStats stats_{};
};

}  // namespace hikquad::live
