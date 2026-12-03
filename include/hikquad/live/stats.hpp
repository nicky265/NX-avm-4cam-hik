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
