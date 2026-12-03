// Frozen interface: pipeline statistics and CSV/JSON observability.
//
// P1 records timings and exposes percentiles + JSON. The /status HTTP server is
// deliberately interface-only: dir07 owns src/live/stats*.cpp and may implement
// the server, richer histograms and the watchdog policy without touching the
// pipeline. The pipeline already calls the hooks below.
//
// P2 extension owner: dir07 (src/live/stats.cpp, /status server)
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace hikquad::live {

/// One pipeline pass. All timestamps are CLOCK_MONOTONIC_RAW nanoseconds.
struct FrameRecord {
    std::uint64_t sequence = 0;
    std::int64_t capture_ns = 0;        ///< newest host receive in the set
    std::int64_t sync_ns = 0;           ///< pairing decision completed
    std::int64_t stitch_begin_ns = 0;
    std::int64_t stitch_end_ns = 0;
    std::int64_t display_begin_ns = 0;  ///< push() entered (enqueue)
    std::int64_t display_end_ns = 0;    ///< push() returned
    double skew_ms = 0.0;
    bool pair_ok = true;
    bool display_dropped = false;
    std::uint32_t source_dropped = 0;

    double capture_age_ms() const noexcept;  ///< sync - capture
    double stitch_ms() const noexcept;
    double display_ms() const noexcept;
    double end_to_end_ms() const noexcept;  ///< display_end - capture
};

struct Percentiles {
    double p50 = 0.0;
    double p95 = 0.0;
    double p99 = 0.0;
    double max = 0.0;
    double mean = 0.0;
    std::uint64_t count = 0;
};

/// Per-camera capture health, sampled about once per second from
/// capture::ChannelDiagnostics (src/live/camera_source_diagnostics.hpp).
///
/// The capture-layer counters are cumulative across reconnects. `fps`,
/// `last_complete_age_ms` and the derived rates are filled by Stats from
/// successive samples; a camera that has never produced a frame reports
/// last_complete_age_ms = -1.
struct CameraHealth {
    int index = -1;
    std::string serial;
    std::uint64_t frames = 0;
    double fps = 0.0;
    std::uint64_t incomplete = 0;
    std::uint64_t timeouts = 0;
    std::uint64_t reconnects = 0;
    std::uint64_t watchdog_reconnects = 0;
    std::uint64_t grab_errors = 0;
    std::uint64_t incomplete_run = 0;
    bool open = false;
    bool failed = false;
    std::uint64_t last_transport = 0;
    std::uint64_t last_expected = 0;
    double last_complete_age_ms = -1.0;
};

/// Global capture health derived from the per-camera samples.
///   healthy  - no camera reason active
///   degraded - exactly one camera has a reason (fps/incomplete/reconnect/
///              closed/truncation)
///   storm    - two or more cameras have reasons, or one camera exceeded the
///              reconnect-storm threshold within the 60 s window
enum class HealthState { Healthy, Degraded, Storm };

inline const char* healthStateName(HealthState state) noexcept {
    switch (state) {
        case HealthState::Healthy: return "healthy";
        case HealthState::Degraded: return "degraded";
        case HealthState::Storm: return "storm";
    }
    return "healthy";
}

struct StatsSnapshot {
    double elapsed_s = 0.0;
    std::uint64_t frames = 0;
    std::uint64_t pairs_ok = 0;
    std::uint64_t pairs_failed = 0;
    std::uint64_t dropped_display = 0;
    std::uint64_t timeouts = 0;
    double fps = 0.0;
    Percentiles capture_age_ms;
    Percentiles stitch_ms;
    Percentiles display_ms;
    Percentiles end_to_end_ms;
    Percentiles skew_ms;
    std::array<std::uint64_t, 4> camera_frames{};
    std::string csv_path;
    std::vector<CameraHealth> cameras;         ///< per-camera health (may be empty)
    HealthState health = HealthState::Healthy;  ///< global capture health
    std::vector<std::string> health_reasons;    ///< human-readable, e.g. "cam0 fps ..."
};

class Stats {
public:
    struct Config {
        bool enabled = true;
        std::size_t window = 300;  ///< rolling window for percentiles
        std::string csv_path;      ///< empty disables CSV
        int status_port = 0;       ///< 0 disables /status
    };

    using WatchdogCallback = std::function<void(const std::string& reason)>;
    using RestartCallback = std::function<void()>;

    Stats();
    explicit Stats(const Config& config);
    ~Stats();
    Stats(Stats&&) noexcept;
    Stats& operator=(Stats&&) noexcept;
    Stats(const Stats&) = delete;
    Stats& operator=(const Stats&) = delete;

    /// Thread-safe. Cheap enough for the 20 fps hot path (mutex + ring insert).
    void recordFrame(const FrameRecord& record);
    void recordTimeout();
    void recordPairFailed();
    void recordCameraFrame(int camera);

    /// Per-camera health sample (about 1 Hz, e.g. from snapshotCameraChannels).
    /// Counters are cumulative; Stats derives fps / rates / ages over trailing
    /// windows. monotonic_ns == 0 means "use the steady clock now"; tests pass an
    /// explicit monotonic timestamp so no wall-clock sleeps are needed.
    void recordCameraHealth(const CameraHealth& health, std::int64_t monotonic_ns = 0);
    void recordCameraHealth(const std::vector<CameraHealth>& cameras,
                            std::int64_t monotonic_ns = 0);

    StatsSnapshot snapshot() const;
    std::string snapshotJson() const;

    bool openCsv(const std::string& path, std::string* error);
    void closeCsv();
    bool csvOpen() const;

    /// P1 returns false ("not implemented, dir07"); app treats it as a warning.
    bool startStatusServer(int port, std::string* error);
    void stopStatusServer();

    /// dir01/dir07 hook: invoked by reportWatchdog(); P1 stores callbacks only.
    void setWatchdogCallback(WatchdogCallback callback);
    void setRestartCallback(RestartCallback callback);
    void reportWatchdog(const std::string& reason);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace hikquad::live
