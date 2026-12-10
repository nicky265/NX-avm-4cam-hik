// Frozen interface: frame sources (camera and replay).
//
// P2 extension owners:
//   - CameraFrameSource internals / multi-threaded grab / USB tuning: dir01
//     (src/live/camera_source.cpp)
//   - ReplayFrameSource extra formats / speed control: dir01
//   - SyncSelector: dir01 (src/live/sync_selector.cpp)
//   - GPU should consume frames through StitchEngine, not source APIs: dir03
#pragma once

#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "hikquad/live/auto_exposure.hpp"
#include "hikquad/live/frame.hpp"

namespace hikquad::live {

struct CameraLiveConfig;  // config.hpp

enum class ReplayMode {
    Auto = 0,
    SyncedFrames,  ///< frame_000.../camN.png + meta.json (sync1440)
    Videos,        ///< camN.mp4 or camN/cam0.mp4 (fullres/live1440)
};

const char* replayModeName(ReplayMode mode) noexcept;
ReplayMode parseReplayMode(const std::string& text);

struct ReplaySourceOptions {
    std::string dir = "data/replay/live1440";
    ReplayMode mode = ReplayMode::Auto;
    bool loop = true;
    bool realtime = true;  ///< pace at fps; false = as fast as possible
    double fps = 20.0;
    /// Device tick frequency used to convert MVS ticks to nanoseconds. The
    /// Jetson cameras measure ~1.0e9 ticks/s (calibrated from sync1440).
    double device_tick_hz = 1.0e9;
};

struct FrameSourceConfig {
    int camera_count = 4;
    /// Expected geometry; 0 means "infer from the source and validate later".
    int width = 0;
    int height = 0;
    ReplaySourceOptions replay;
};

/// A blocking, latest-wins source of synchronized frame groups.
///
/// waitFrameSet() returns true for a fresh set and false on timeout, stop, or
/// end-of-stream; callers distinguish end-of-stream via exhausted(). Frames are
/// only valid while the set (and its Frame::buffer refs) are alive.
class FrameSource {
public:
    virtual ~FrameSource() = default;

    virtual void start(const FrameSourceConfig& config) = 0;
    virtual void stop() = 0;

    /// Wait up to `timeout` for the next set. Returns false on timeout/end.
    /// Implementations should prefer the newest complete set (latest-wins)
    /// rather than replaying a backlog.
    virtual bool waitFrameSet(SyncedSet& out, std::chrono::milliseconds timeout) = 0;

    virtual bool running() const = 0;
    virtual bool exhausted() const { return false; }
    virtual std::string name() const = 0;
    virtual int cameraCount() const = 0;
    virtual cv::Size frameSize() const = 0;
};

/// Replay source: no camera, no MVS dependency.
///
/// Auto-detection: if the directory contains frame_*/meta.json it is treated as
/// SyncedFrames; otherwise each camera is opened from camN.mp4 or camN/cam0.mp4
/// (and image-sequence variants).
class ReplayFrameSource final : public FrameSource {
public:
    explicit ReplayFrameSource(const ReplaySourceOptions& options);
    ~ReplayFrameSource() override;
    ReplayFrameSource(const ReplayFrameSource&) = delete;
    ReplayFrameSource& operator=(const ReplayFrameSource&) = delete;

    void start(const FrameSourceConfig& config) override;
    void stop() override;
    bool waitFrameSet(SyncedSet& out, std::chrono::milliseconds timeout) override;
    bool running() const override;
    bool exhausted() const override;
    std::string name() const override;
    int cameraCount() const override;
    cv::Size frameSize() const override;

    /// Number of distinct frame sets found (SyncedFrames mode; 0 otherwise).
    std::size_t setCount() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// Camera source: a thin wrapper around the existing hikquad::CameraArray.
///
/// P1 keeps the legacy capture once-per-set call path (blocking); dir01 replaces
/// the internals with a per-camera grab thread while preserving this interface.
class CameraFrameSource final : public FrameSource {
public:
    /// auto_exposure is applied by a dedicated control thread that measures the
    /// master camera once per update_interval_ms and writes the same exposure
    /// and gain to every camera. Default {} is disabled (previous behaviour).
    explicit CameraFrameSource(const CameraLiveConfig& camera_config,
                               const AutoExposureConfig& auto_exposure = {});
    ~CameraFrameSource() override;
    CameraFrameSource(const CameraFrameSource&) = delete;
    CameraFrameSource& operator=(const CameraFrameSource&) = delete;

    void start(const FrameSourceConfig& config) override;
    void stop() override;
    bool waitFrameSet(SyncedSet& out, std::chrono::milliseconds timeout) override;
    bool running() const override;
    bool exhausted() const override;
    std::string name() const override;
    int cameraCount() const override;
    cv::Size frameSize() const override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace hikquad::live
