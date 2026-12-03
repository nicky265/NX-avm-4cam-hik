// Frozen interface: display / output sinks.
//
// Contract for push(): non-blocking, queue depth 1, latest-wins: when a frame
// is already pending, the older one is dropped and *dropped reports it. This
// lets dir04 measure encode/network latency without stalling the pipeline.
//
// P1 implementations: NullSink and FileSink (file writing may be synchronous).
// MjpegSink/RtspSink/WebRtcSink are declared but start() returns a clear
// "not implemented in P1" error; dir04 owns all display*.cpp files.
//
// P2 extension owner: dir04 (src/live/display*.cpp)
#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include <opencv2/core.hpp>

namespace hikquad::live {

struct DisplaySinkConfig {
    std::string backend = "none";  // none|file|mjpeg|rtsp|webrtc
    std::string out_path = "output/live.mp4";
    int width = 2048;
    int height = 512;
    double fps = 20.0;
    int jpeg_quality = 80;
    int port = 8080;
    int bitrate_bps = 6000000;
    bool verbose = false;
};

struct DisplaySinkStats {
    std::uint64_t frames_pushed = 0;
    std::uint64_t frames_written = 0;
    std::uint64_t frames_dropped = 0;
    double last_push_ms = 0.0;
};

class DisplaySink {
public:
    virtual ~DisplaySink() = default;

    virtual std::string name() const = 0;
    virtual bool start(const DisplaySinkConfig& config, std::string* error) = 0;
    /// Non-blocking. Returns true when the frame was accepted (possibly
    /// replacing a pending older frame, reported via *dropped).
    virtual bool push(const cv::Mat& bgr, bool* dropped, std::string* error) = 0;
    virtual void stop() = 0;
    virtual DisplaySinkStats stats() const = 0;
};

class NullSink final : public DisplaySink {
public:
    NullSink();
    ~NullSink() override;
    std::string name() const override;
    bool start(const DisplaySinkConfig& config, std::string* error) override;
    bool push(const cv::Mat& bgr, bool* dropped, std::string* error) override;
    void stop() override;
    DisplaySinkStats stats() const override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class FileSink final : public DisplaySink {
public:
    FileSink();
    ~FileSink() override;
    std::string name() const override;
    bool start(const DisplaySinkConfig& config, std::string* error) override;
    bool push(const cv::Mat& bgr, bool* dropped, std::string* error) override;
    void stop() override;
    DisplaySinkStats stats() const override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class MjpegSink final : public DisplaySink {
public:
    MjpegSink();
    ~MjpegSink() override;
    std::string name() const override;
    bool start(const DisplaySinkConfig& config, std::string* error) override;
    bool push(const cv::Mat& bgr, bool* dropped, std::string* error) override;
    void stop() override;
    DisplaySinkStats stats() const override;

    // Additive dir04 helpers (P2): the actual port is useful when config.port==0
    // (ephemeral bind, tests) and the JSON is what GET /status serves, so dir07
    // or a page can merge pipeline stats with display stats in one place.
    int httpPort() const;
    std::string statusJson() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class RtspSink final : public DisplaySink {
public:
    RtspSink();
    ~RtspSink() override;
    std::string name() const override;
    bool start(const DisplaySinkConfig& config, std::string* error) override;
    bool push(const cv::Mat& bgr, bool* dropped, std::string* error) override;
    void stop() override;
    DisplaySinkStats stats() const override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class WebRtcSink final : public DisplaySink {
public:
    WebRtcSink();
    ~WebRtcSink() override;
    std::string name() const override;
    bool start(const DisplaySinkConfig& config, std::string* error) override;
    bool push(const cv::Mat& bgr, bool* dropped, std::string* error) override;
    void stop() override;
    DisplaySinkStats stats() const override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// nullptr + error for unknown backends; a sink whose start() reports the P1
/// unavailability for mjpeg/rtsp/webrtc.
std::unique_ptr<DisplaySink> createDisplaySink(const std::string& backend, std::string* error);

}  // namespace hikquad::live
