#include "hikquad/live/display.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <iomanip>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/videoio.hpp>

namespace hikquad::live {
namespace {

namespace fs = std::filesystem;

void setError(std::string* error, const std::string& message) {
    if (error != nullptr) {
        *error = message;
    }
}

double elapsedMs(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
        .count();
}

bool isImagePath(const std::string& path) {
    std::string ext = fs::path(path).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp" || ext == ".tif" ||
           ext == ".tiff";
}

int fourccFor(const std::string& path) {
    std::string ext = fs::path(path).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (ext == ".avi") {
        return cv::VideoWriter::fourcc('M', 'J', 'P', 'G');
    }
    return cv::VideoWriter::fourcc('m', 'p', '4', 'v');
}

}  // namespace

// ---------------------------------------------------------------------------
// NullSink
// ---------------------------------------------------------------------------
struct NullSink::Impl {
    DisplaySinkStats stats;
    bool started = false;
};

NullSink::NullSink() : impl_(std::make_unique<Impl>()) {}
NullSink::~NullSink() = default;
std::string NullSink::name() const { return "none"; }

bool NullSink::start(const DisplaySinkConfig&, std::string* error) {
    impl_->started = true;
    setError(error, "");
    return true;
}

bool NullSink::push(const cv::Mat& bgr, bool* dropped, std::string* error) {
    if (!impl_->started) {
        setError(error, "NullSink: push() before start()");
        return false;
    }
    if (bgr.empty()) {
        setError(error, "NullSink: empty frame");
        return false;
    }
    if (dropped != nullptr) {
        *dropped = false;
    }
    impl_->stats.frames_pushed++;
    impl_->stats.frames_written++;
    setError(error, "");
    return true;
}

void NullSink::stop() { impl_->started = false; }
DisplaySinkStats NullSink::stats() const { return impl_->stats; }

// ---------------------------------------------------------------------------
// FileSink: one background writer, queue depth 1, latest-wins.
// ---------------------------------------------------------------------------
struct FileSink::Impl {
    DisplaySinkConfig config;
    DisplaySinkStats stats;
    std::mutex mutex;
    std::condition_variable wake;
    std::thread worker;
    cv::Mat pending;
    bool started = false;
    bool stopping = false;
    std::string error;
    cv::VideoWriter writer;
    bool writer_open = false;
    bool image_mode = false;
    std::uint64_t image_index = 0;

    void fail(const std::string& message) {
        std::lock_guard<std::mutex> lock(mutex);
        if (error.empty()) {
            error = message;
        }
    }

    bool writeFrame(const cv::Mat& frame) {
        if (image_mode) {
            const fs::path base(config.out_path);
            std::ostringstream name;
            name << base.stem().string() << "_" << std::setw(6) << std::setfill('0')
                 << image_index++ << base.extension().string();
            const fs::path target = base.parent_path() / name.str();
            return cv::imwrite(target.string(), frame);
        }
        if (!writer_open) {
            return false;
        }
        writer.write(frame);
        return true;
    }

    void run() {
        for (;;) {
            cv::Mat frame;
            {
                std::unique_lock<std::mutex> lock(mutex);
                wake.wait(lock, [this] { return stopping || !pending.empty(); });
                if (stopping && pending.empty()) {
                    return;
                }
                frame = pending;
                pending.release();
            }
            if (frame.empty()) {
                continue;
            }
            const bool ok = writeFrame(frame);
            std::lock_guard<std::mutex> lock(mutex);
            if (ok) {
                stats.frames_written++;
            } else if (error.empty()) {
                error = image_mode ? "FileSink: imwrite failed for " + config.out_path
                                   : "FileSink: VideoWriter::write failed for " + config.out_path;
            }
        }
    }
};

FileSink::FileSink() : impl_(std::make_unique<Impl>()) {}
FileSink::~FileSink() { stop(); }
std::string FileSink::name() const { return "file"; }

bool FileSink::start(const DisplaySinkConfig& config, std::string* error) {
    if (impl_->started) {
        setError(error, "FileSink: already started");
        return false;
    }
    if (config.out_path.empty()) {
        setError(error, "FileSink: out_path is empty");
        return false;
    }
    impl_->config = config;
    impl_->image_mode = isImagePath(config.out_path);
    impl_->stats = DisplaySinkStats{};
    impl_->error.clear();

    std::error_code ec;
    const fs::path parent = fs::path(config.out_path).parent_path();
    if (!parent.empty()) {
        fs::create_directories(parent, ec);
        if (ec) {
            setError(error, "FileSink: cannot create " + parent.string() + ": " + ec.message());
            return false;
        }
    }

    if (!impl_->image_mode) {
        const double fps = config.fps > 0.0 ? config.fps : 20.0;
        const int width = config.width > 0 ? config.width : 2048;
        const int height = config.height > 0 ? config.height : 512;
        impl_->writer.open(config.out_path, fourccFor(config.out_path), fps,
                           cv::Size(width, height));
        if (!impl_->writer.isOpened()) {
            setError(error, "FileSink: cannot open VideoWriter for " + config.out_path +
                                " (mp4v/MJPG support missing?)");
            return false;
        }
        impl_->writer_open = true;
    }

    impl_->started = true;
    impl_->stopping = false;
    impl_->worker = std::thread([this] { impl_->run(); });
    setError(error, "");
    return true;
}

bool FileSink::push(const cv::Mat& bgr, bool* dropped, std::string* error) {
    const auto begin = std::chrono::steady_clock::now();
    bool replaced = false;
    if (!impl_->started) {
        setError(error, "FileSink: push() before start()");
        return false;
    }
    if (bgr.empty()) {
        setError(error, "FileSink: empty frame");
        return false;
    }
    if (bgr.type() != CV_8UC3) {
        setError(error, "FileSink: frame must be CV_8UC3");
        return false;
    }
    if (impl_->config.width > 0 && bgr.cols != impl_->config.width) {
        setError(error, "FileSink: frame width " + std::to_string(bgr.cols) +
                            " does not match configured " + std::to_string(impl_->config.width));
        return false;
    }
    if (impl_->config.height > 0 && bgr.rows != impl_->config.height) {
        setError(error, "FileSink: frame height " + std::to_string(bgr.rows) +
                            " does not match configured " + std::to_string(impl_->config.height));
        return false;
    }

    {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        if (!impl_->error.empty()) {
            setError(error, impl_->error);
            return false;
        }
        replaced = !impl_->pending.empty();
        if (replaced) {
            impl_->stats.frames_dropped++;
        }
        impl_->pending = bgr.clone();
        impl_->stats.frames_pushed++;
        impl_->stats.last_push_ms = elapsedMs(begin);
    }
    impl_->wake.notify_one();
    if (dropped != nullptr) {
        *dropped = replaced;
    }
    setError(error, "");
    return true;
}

void FileSink::stop() {
    if (!impl_ || !impl_->started) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        impl_->stopping = true;
    }
    impl_->wake.notify_all();
    if (impl_->worker.joinable()) {
        impl_->worker.join();
    }
    if (impl_->writer_open) {
        impl_->writer.release();
        impl_->writer_open = false;
    }
    impl_->started = false;
}

DisplaySinkStats FileSink::stats() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->stats;
}

// ---------------------------------------------------------------------------
// P1 stubs: dir04 implements these.
// ---------------------------------------------------------------------------
namespace {

struct UnavailableSink {
    DisplaySinkStats stats;
    std::string label;
};

std::string unavailableMessage(const std::string& name, const std::string& file) {
    return name + " display backend is not implemented in P1; dir04 owns " + file;
}

}  // namespace

struct MjpegSink::Impl : UnavailableSink {};
MjpegSink::MjpegSink() : impl_(std::make_unique<Impl>()) {}
MjpegSink::~MjpegSink() = default;
std::string MjpegSink::name() const { return "mjpeg"; }
bool MjpegSink::start(const DisplaySinkConfig&, std::string* error) {
    setError(error, unavailableMessage("mjpeg", "src/live/display_mjpeg.cpp"));
    return false;
}
bool MjpegSink::push(const cv::Mat&, bool* dropped, std::string* error) {
    if (dropped != nullptr) {
        *dropped = true;
    }
    setError(error, unavailableMessage("mjpeg", "src/live/display_mjpeg.cpp"));
    return false;
}
void MjpegSink::stop() {}
DisplaySinkStats MjpegSink::stats() const { return impl_->stats; }

struct RtspSink::Impl : UnavailableSink {};
RtspSink::RtspSink() : impl_(std::make_unique<Impl>()) {}
RtspSink::~RtspSink() = default;
std::string RtspSink::name() const { return "rtsp"; }
bool RtspSink::start(const DisplaySinkConfig&, std::string* error) {
    setError(error, unavailableMessage("rtsp", "src/live/display_rtsp.cpp"));
    return false;
}
bool RtspSink::push(const cv::Mat&, bool* dropped, std::string* error) {
    if (dropped != nullptr) {
        *dropped = true;
    }
    setError(error, unavailableMessage("rtsp", "src/live/display_rtsp.cpp"));
    return false;
}
void RtspSink::stop() {}
DisplaySinkStats RtspSink::stats() const { return impl_->stats; }

struct WebRtcSink::Impl : UnavailableSink {};
WebRtcSink::WebRtcSink() : impl_(std::make_unique<Impl>()) {}
WebRtcSink::~WebRtcSink() = default;
std::string WebRtcSink::name() const { return "webrtc"; }
bool WebRtcSink::start(const DisplaySinkConfig&, std::string* error) {
    setError(error, unavailableMessage("webrtc", "src/live/display_webrtc.cpp"));
    return false;
}
bool WebRtcSink::push(const cv::Mat&, bool* dropped, std::string* error) {
    if (dropped != nullptr) {
        *dropped = true;
    }
    setError(error, unavailableMessage("webrtc", "src/live/display_webrtc.cpp"));
    return false;
}
void WebRtcSink::stop() {}
DisplaySinkStats WebRtcSink::stats() const { return impl_->stats; }

// ---------------------------------------------------------------------------
std::unique_ptr<DisplaySink> createDisplaySink(const std::string& backend, std::string* error) {
    std::string key = backend;
    std::transform(key.begin(), key.end(), key.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (key.empty() || key == "none" || key == "null") {
        return std::make_unique<NullSink>();
    }
    if (key == "file") {
        return std::make_unique<FileSink>();
    }
    if (key == "mjpeg") {
        return std::make_unique<MjpegSink>();
    }
    if (key == "rtsp") {
        return std::make_unique<RtspSink>();
    }
    if (key == "webrtc") {
        return std::make_unique<WebRtcSink>();
    }
    setError(error, "unknown display backend '" + backend +
                        "' (expected none|file|mjpeg|rtsp|webrtc)");
    return nullptr;
}

}  // namespace hikquad::live
