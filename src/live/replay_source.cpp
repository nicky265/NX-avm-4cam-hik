#include "hikquad/live/frame_source.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/videoio.hpp>

namespace hikquad::live {

const char* replayModeName(ReplayMode mode) noexcept {
    switch (mode) {
        case ReplayMode::Auto: return "auto";
        case ReplayMode::SyncedFrames: return "synced";
        case ReplayMode::Videos: return "videos";
    }
    return "auto";
}

ReplayMode parseReplayMode(const std::string& text) {
    std::string key;
    key.reserve(text.size());
    for (char c : text) {
        key.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    if (key.empty() || key == "auto") {
        return ReplayMode::Auto;
    }
    if (key == "synced" || key == "frames" || key == "png") {
        return ReplayMode::SyncedFrames;
    }
    if (key == "videos" || key == "video" || key == "mp4") {
        return ReplayMode::Videos;
    }
    throw std::runtime_error("unknown replay mode '" + text + "' (expected auto|synced|videos)");
}

namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

std::string dirLabel(const std::string& dir) {
    const fs::path path(dir);
    const std::string name = path.filename().string();
    return name.empty() ? dir : name;
}

fs::path resolveCameraVideo(const fs::path& dir, int camera) {
    const std::string i = std::to_string(camera);
    const std::vector<fs::path> candidates = {
        dir / ("cam" + i + ".mp4"),
        dir / ("cam" + i + ".avi"),
        dir / ("cam" + i + ".mkv"),
        dir / ("cam" + i + ".mov"),
        dir / ("camera_" + i + ".mp4"),
        dir / ("cam" + i) / "cam0.mp4",
        dir / ("cam" + i) / "cam0.avi",
        dir / ("cam" + i) / ("cam" + i + ".mp4"),
        dir / ("camera_" + i) / "cam0.mp4",
    };
    for (const auto& candidate : candidates) {
        if (fs::is_regular_file(candidate)) {
            return candidate;
        }
    }
    std::string message = "ReplayFrameSource: no video for camera " + i + " under " + dir.string() + "\n  tried:";
    for (const auto& candidate : candidates) {
        message += "\n    " + candidate.string();
    }
    throw std::runtime_error(message);
}

struct MetaFrame {
    bool found = false;
    int camera_index = -1;
    std::uint64_t device_ticks = 0;
    double host_timestamp_ms = 0.0;
    double exposure_us = 0.0;
    double gain_db = 0.0;
    bool complete = true;
    std::uint32_t lost_packets = 0;
    std::uint64_t transport_bytes = 0;
    std::uint64_t expected_bytes = 0;
    std::uint64_t index = 0;
    std::string image;
};

double numberOr(const cv::FileNode& node, const char* key, double fallback) {
    cv::FileNode value = node[key];
    if (value.empty()) {
        return fallback;
    }
    return static_cast<double>(value);
}

std::string stringOr(const cv::FileNode& node, const char* key, const std::string& fallback) {
    cv::FileNode value = node[key];
    if (value.empty()) {
        return fallback;
    }
    return static_cast<std::string>(value);
}

bool readFile(const fs::path& path, std::vector<unsigned char>& buffer) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) {
        return false;
    }
    const std::streamsize size = input.tellg();
    if (size <= 0) {
        return false;
    }
    buffer.resize(static_cast<std::size_t>(size));
    input.seekg(0, std::ios::beg);
    input.read(reinterpret_cast<char*>(buffer.data()), size);
    return input.good() || input.eof();
}

bool rewind(cv::VideoCapture& capture, const fs::path& path) {
    capture.set(cv::CAP_PROP_POS_FRAMES, 0);
    if (capture.isOpened()) {
        return true;
    }
    capture.open(path.string());
    return capture.isOpened();
}

}  // namespace

struct ReplayFrameSource::Impl {
    ReplaySourceOptions options;
    FrameSourceConfig config;
    bool running = false;
    bool exhausted = false;
    bool synced = false;
    int camera_count = 4;
    cv::Size size{0, 0};
    double fps = 20.0;
    double tick_hz = 1.0e9;
    std::string label;

    std::vector<fs::path> set_dirs;
    std::size_t next_set = 0;

    std::vector<fs::path> video_paths;
    std::vector<cv::VideoCapture> captures;

    std::unique_ptr<FramePool> pool;
    std::array<std::vector<unsigned char>, 8> png_buffers;
    std::array<std::uint64_t, 8> camera_sequence{};
    std::uint64_t set_sequence = 0;

    // Global anchor that maps replay device ticks onto the host
    // CLOCK_MONOTONIC_RAW timebase (see docs/DESIGN_01_CAPTURE_SYNC.md).
    // The recorded device tick counters are approximately aligned across
    // cameras; anchoring once (from the first frame's host_timestamp_ms) keeps
    // relative skew equal to the device-tick spread instead of mixing the
    // ~37 ms host-arrival spread of the recording tool back in.
    bool anchor_valid = false;
    double anchor_host_mono_ns = 0.0;
    double anchor_device_ns = 0.0;
    double anchor_epoch_offset_ns = 0.0;

    Clock::time_point next_deadline{};

    bool waitForTick(std::chrono::milliseconds timeout) {
        if (!options.realtime) {
            return running;
        }
        const auto limit = Clock::now() + timeout;
        while (running) {
            const auto now = Clock::now();
            if (now >= next_deadline) {
                return true;
            }
            if (now >= limit) {
                return false;
            }
            auto sleep_until = std::min(next_deadline, limit);
            auto slice = std::chrono::duration_cast<std::chrono::milliseconds>(sleep_until - now);
            if (slice > std::chrono::milliseconds(5)) {
                slice = std::chrono::milliseconds(5);
            }
            if (slice.count() <= 0) {
                slice = std::chrono::milliseconds(1);
            }
            std::this_thread::sleep_for(slice);
        }
        return false;
    }

    void advanceTick() {
        if (!options.realtime) {
            return;
        }
        const auto period = std::chrono::duration_cast<Clock::duration>(
            std::chrono::duration<double>(1.0 / fps));
        next_deadline += period;
        const auto now = Clock::now();
        if (next_deadline < now) {
            // Fell behind: latest-wins, so do not accumulate a backlog and do
            // not sleep; the next set starts as soon as the pipeline is ready.
            next_deadline = now;
        }
    }

    void detectSyncedFrames() {
        std::vector<fs::path> found;
        for (const auto& entry : fs::directory_iterator(options.dir)) {
            if (!entry.is_directory()) {
                continue;
            }
            const std::string name = entry.path().filename().string();
            if (name.rfind("frame_", 0) != 0) {
                continue;
            }
            if (fs::is_regular_file(entry.path() / "meta.json")) {
                found.push_back(entry.path());
            }
        }
        std::sort(found.begin(), found.end());
        if (found.empty()) {
            throw std::runtime_error(
                "ReplayFrameSource: no frame_*/meta.json directories under " + options.dir);
        }
        set_dirs = std::move(found);
        synced = true;
        const fs::path first_image = set_dirs.front() / "cam0.png";
        if (!fs::is_regular_file(first_image)) {
            throw std::runtime_error("ReplayFrameSource: missing " + first_image.string());
        }
        const cv::Mat probe = cv::imread(first_image.string(), cv::IMREAD_COLOR);
        if (probe.empty()) {
            throw std::runtime_error("ReplayFrameSource: cannot decode " + first_image.string());
        }
        size = probe.size();
    }

    void openVideos() {
        for (int camera = 0; camera < camera_count; ++camera) {
            const fs::path path = resolveCameraVideo(options.dir, camera);
            cv::VideoCapture capture(path.string());
            if (!capture.isOpened()) {
                throw std::runtime_error("ReplayFrameSource: cannot open video " + path.string());
            }
            cv::Mat probe;
            if (!capture.read(probe) || probe.empty()) {
                throw std::runtime_error("ReplayFrameSource: cannot decode first frame of " +
                                         path.string());
            }
            if (size.width == 0) {
                size = probe.size();
            } else if (probe.size() != size) {
                throw std::runtime_error(
                    "ReplayFrameSource: video " + path.string() + " is " +
                    std::to_string(probe.cols) + "x" + std::to_string(probe.rows) +
                    ", expected " + std::to_string(size.width) + "x" +
                    std::to_string(size.height));
            }
            capture.set(cv::CAP_PROP_POS_FRAMES, 0);
            video_paths.push_back(path);
            captures.push_back(std::move(capture));
        }
    }

    bool loadMeta(const fs::path& frame_dir, std::array<MetaFrame, 8>& meta,
                  std::array<bool, 8>& present) {
        meta.fill(MetaFrame{});
        present.fill(false);
        const fs::path meta_path = frame_dir / "meta.json";
        cv::FileStorage storage(meta_path.string(),
                                cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
        if (!storage.isOpened()) {
            throw std::runtime_error("ReplayFrameSource: cannot open " + meta_path.string());
        }
        cv::FileNode frames = storage.root()["frames"];
        if (frames.empty()) {
            throw std::runtime_error("ReplayFrameSource: no 'frames' array in " +
                                     meta_path.string());
        }
        for (auto it = frames.begin(); it != frames.end(); ++it) {
            cv::FileNode node = *it;
            const int camera = static_cast<int>(numberOr(node, "camera_index", -1));
            if (camera < 0 || camera >= camera_count) {
                continue;
            }
            MetaFrame& item = meta[static_cast<std::size_t>(camera)];
            item.found = true;
            item.camera_index = camera;
            item.device_ticks = static_cast<std::uint64_t>(
                numberOr(node, "device_timestamp_ticks", 0.0));
            item.host_timestamp_ms = numberOr(node, "host_timestamp_ms", 0.0);
            item.exposure_us = numberOr(node, "exposure_us", 0.0);
            item.gain_db = numberOr(node, "gain_db", 0.0);
            item.complete = numberOr(node, "complete", 1.0) != 0.0;
            item.lost_packets = static_cast<std::uint32_t>(
                numberOr(node, "lost_packets", 0.0));
            item.transport_bytes = static_cast<std::uint64_t>(
                numberOr(node, "transport_bytes", 0.0));
            item.expected_bytes = static_cast<std::uint64_t>(
                numberOr(node, "expected_bytes", 0.0));
            item.index = static_cast<std::uint64_t>(numberOr(node, "index", 0.0));
            item.image = stringOr(node, "image", "cam" + std::to_string(camera) + ".png");
            present[static_cast<std::size_t>(camera)] = true;
        }
        return true;
    }

    bool readSynced(SyncedSet& set) {
        if (next_set >= set_dirs.size()) {
            if (!options.loop) {
                exhausted = true;
                return false;
            }
            next_set = 0;
            anchor_valid = false;  // re-anchor the next pass to the host clock
        }
        const fs::path frame_dir = set_dirs[next_set++];
        std::array<MetaFrame, 8> meta{};
        std::array<bool, 8> present{};
        loadMeta(frame_dir, meta, present);

        if (!anchor_valid && tick_hz > 0.0) {
            for (int camera = 0; camera < camera_count; ++camera) {
                if (!present[static_cast<std::size_t>(camera)]) {
                    continue;
                }
                const MetaFrame& item = meta[static_cast<std::size_t>(camera)];
                if (item.device_ticks == 0 || item.host_timestamp_ms <= 0.0) {
                    continue;
                }
                anchor_epoch_offset_ns =
                    static_cast<double>(monotonicNowNs() - systemNowNs());
                anchor_host_mono_ns =
                    item.host_timestamp_ms * 1.0e6 + anchor_epoch_offset_ns;
                anchor_device_ns = static_cast<double>(item.device_ticks) * 1.0e9 / tick_hz;
                anchor_valid = true;
                break;
            }
        }

        set.frames.clear();
        set.frames.reserve(static_cast<std::size_t>(camera_count));
        for (int camera = 0; camera < camera_count; ++camera) {
            if (!present[static_cast<std::size_t>(camera)]) {
                throw std::runtime_error("ReplayFrameSource: meta.json in " +
                                         frame_dir.string() + " has no camera " +
                                         std::to_string(camera));
            }
            const MetaFrame& item = meta[static_cast<std::size_t>(camera)];
            auto slot = pool->acquire();
            if (!slot) {
                throw std::runtime_error("ReplayFrameSource: frame pool exhausted");
            }
            fs::path image_path(item.image);
            if (image_path.is_relative()) {
                image_path = frame_dir / image_path;
            }
            std::vector<unsigned char>& buffer = png_buffers[static_cast<std::size_t>(camera)];
            if (!readFile(image_path, buffer)) {
                throw std::runtime_error("ReplayFrameSource: cannot read " +
                                         image_path.string());
            }
            if (cv::imdecode(buffer, cv::IMREAD_COLOR, &slot->image).empty()) {
                throw std::runtime_error("ReplayFrameSource: cannot decode " +
                                         image_path.string());
            }

            Frame frame;
            frame.camera_index = camera;
            frame.serial = "replay-cam" + std::to_string(camera);
            frame.sequence = camera_sequence[static_cast<std::size_t>(camera)]++;
            frame.width = static_cast<std::uint32_t>(slot->image.cols);
            frame.height = static_cast<std::uint32_t>(slot->image.rows);
            frame.format = PixelFormat::BGR8;
            frame.raw = slot->image;
            frame.buffer = std::move(slot);
            frame.device_ts_ticks = item.device_ticks;
            frame.device_tick_hz = tick_hz;
            frame.device_ts_ns = -1;
            if (anchor_valid && tick_hz > 0.0 && item.device_ticks > 0) {
                // Map device ticks -> host CLOCK_MONOTONIC_RAW, then subtract
                // the exposure to express an exposure start (same convention as
                // the live camera path).
                const double device_ns =
                    static_cast<double>(item.device_ticks) * 1.0e9 / tick_hz;
                const double mono_ns =
                    anchor_host_mono_ns + (device_ns - anchor_device_ns);
                frame.device_ts_ns = static_cast<std::int64_t>(
                    std::llround(mono_ns - std::max(0.0, item.exposure_us) * 1000.0));
            }
            frame.host_time_ns = static_cast<std::int64_t>(item.host_timestamp_ms * 1.0e6);
            frame.host_rx_ns = monotonicNowNs();
            frame.exposure_us = item.exposure_us;
            frame.gain_db = item.gain_db;
            frame.frame_number = item.index;
            frame.complete = item.complete;
            frame.lost_packets = item.lost_packets;
            frame.transport_size = item.transport_bytes;
            frame.expected_size = item.expected_bytes;
            set.frames.push_back(std::move(frame));
        }
        if (config.width > 0 && (size.width != config.width || size.height != config.height)) {
            throw std::runtime_error(
                "ReplayFrameSource: replay is " + std::to_string(size.width) + "x" +
                std::to_string(size.height) + ", config expects " +
                std::to_string(config.width) + "x" + std::to_string(config.height));
        }
        return true;
    }

    bool readVideos(SyncedSet& set) {
        set.frames.clear();
        set.frames.reserve(static_cast<std::size_t>(camera_count));
        for (int camera = 0; camera < camera_count; ++camera) {
            auto slot = pool->acquire();
            if (!slot) {
                throw std::runtime_error("ReplayFrameSource: frame pool exhausted");
            }
            cv::VideoCapture& capture = captures[static_cast<std::size_t>(camera)];
            if (!capture.read(slot->image) || slot->image.empty()) {
                if (!options.loop) {
                    exhausted = true;
                    return false;
                }
                if (!rewind(capture, video_paths[static_cast<std::size_t>(camera)])) {
                    throw std::runtime_error("ReplayFrameSource: cannot rewind " +
                                             video_paths[static_cast<std::size_t>(camera)].string());
                }
                if (!capture.read(slot->image) || slot->image.empty()) {
                    exhausted = true;
                    return false;
                }
            }
            Frame frame;
            frame.camera_index = camera;
            frame.serial = "replay-cam" + std::to_string(camera);
            frame.sequence = camera_sequence[static_cast<std::size_t>(camera)]++;
            frame.width = static_cast<std::uint32_t>(slot->image.cols);
            frame.height = static_cast<std::uint32_t>(slot->image.rows);
            frame.format = PixelFormat::BGR8;
            frame.raw = slot->image;
            frame.buffer = std::move(slot);
            frame.device_ts_ns = -1;
            frame.device_tick_hz = 0.0;
            // A video has no per-frame device timestamps. The four files are
            // replayed as one synchronized group, so all frames share the group
            // arrival time (skew 0). Sync logic on videos is therefore a
            // transport test; use sync1440/meta.json for real skew tests.
            frame.host_rx_ns = 0;  // filled after all cameras are read
            frame.host_time_ns = 0;
            frame.exposure_us = 0.0;
            frame.gain_db = 0.0;
            frame.frame_number = frame.sequence;
            frame.complete = true;
            set.frames.push_back(std::move(frame));
        }
        const std::int64_t now = monotonicNowNs();
        const std::int64_t wall = systemNowNs();
        for (Frame& frame : set.frames) {
            frame.host_rx_ns = now;
            frame.host_time_ns = wall;
        }
        return true;
    }
};

ReplayFrameSource::ReplayFrameSource(const ReplaySourceOptions& options)
    : impl_(std::make_unique<Impl>()) {
    impl_->options = options;
}

ReplayFrameSource::~ReplayFrameSource() { stop(); }

void ReplayFrameSource::start(const FrameSourceConfig& config) {
    impl_->config = config;
    impl_->camera_count = std::max(1, config.camera_count);
    if (impl_->camera_count > 8) {
        throw std::runtime_error("ReplayFrameSource: at most 8 cameras are supported");
    }
    impl_->fps = impl_->options.fps > 0.0 ? impl_->options.fps : 20.0;
    impl_->tick_hz = impl_->options.device_tick_hz > 0.0 ? impl_->options.device_tick_hz : 1.0e9;

    if (!fs::is_directory(impl_->options.dir)) {
        throw std::runtime_error("ReplayFrameSource: directory does not exist: " +
                                 impl_->options.dir);
    }

    ReplayMode mode = impl_->options.mode;
    if (mode == ReplayMode::Auto) {
        bool has_frames = false;
        for (const auto& entry : fs::directory_iterator(impl_->options.dir)) {
            const std::string name = entry.path().filename().string();
            if (entry.is_directory() && name.rfind("frame_", 0) == 0 &&
                fs::is_regular_file(entry.path() / "meta.json")) {
                has_frames = true;
                break;
            }
        }
        mode = has_frames ? ReplayMode::SyncedFrames : ReplayMode::Videos;
    }

    impl_->size = cv::Size(0, 0);
    impl_->synced = false;
    impl_->exhausted = false;
    impl_->next_set = 0;
    impl_->set_sequence = 0;
    impl_->camera_sequence.fill(0);

    if (mode == ReplayMode::SyncedFrames) {
        impl_->detectSyncedFrames();
        if (config.width > 0 &&
            (impl_->size.width != config.width || impl_->size.height != config.height)) {
            throw std::runtime_error(
                "ReplayFrameSource: synced replay is " + std::to_string(impl_->size.width) +
                "x" + std::to_string(impl_->size.height) + ", config expects " +
                std::to_string(config.width) + "x" + std::to_string(config.height));
        }
    } else {
        impl_->openVideos();
        if (config.width > 0 &&
            (impl_->size.width != config.width || impl_->size.height != config.height)) {
            throw std::runtime_error(
                "ReplayFrameSource: videos are " + std::to_string(impl_->size.width) + "x" +
                std::to_string(impl_->size.height) + ", config expects " +
                std::to_string(config.width) + "x" + std::to_string(config.height));
        }
    }

    if (impl_->size.width <= 0 || impl_->size.height <= 0) {
        throw std::runtime_error("ReplayFrameSource: could not determine frame geometry");
    }

    const std::size_t slots = std::max<std::size_t>(8, static_cast<std::size_t>(impl_->camera_count) * 2);
    impl_->pool = std::make_unique<FramePool>(impl_->size.width, impl_->size.height, CV_8UC3, slots);
    impl_->label = std::string("replay:") +
                   (impl_->synced ? "synced(" : "videos(") + dirLabel(impl_->options.dir) +
                   (impl_->synced ? ", " + std::to_string(impl_->set_dirs.size()) + " sets)"
                                  : ")");
    impl_->next_deadline = Clock::now();
    impl_->running = true;
}

void ReplayFrameSource::stop() {
    if (!impl_) {
        return;
    }
    impl_->running = false;
    for (auto& capture : impl_->captures) {
        capture.release();
    }
    impl_->captures.clear();
    impl_->video_paths.clear();
    impl_->pool.reset();
}

bool ReplayFrameSource::waitFrameSet(SyncedSet& out, std::chrono::milliseconds timeout) {
    out.frames.clear();
    out.pair_ok = false;
    out.stale = false;
    out.skew_ms = 0.0;
    out.drop_reason.clear();
    if (!impl_->running || impl_->exhausted) {
        return false;
    }
    if (!impl_->waitForTick(timeout)) {
        return false;
    }

    out.index = ++impl_->set_sequence;
    bool ok = impl_->synced ? impl_->readSynced(out) : impl_->readVideos(out);
    if (!ok) {
        out.frames.clear();
        return false;
    }
    impl_->advanceTick();
    return true;
}

bool ReplayFrameSource::running() const { return impl_->running; }
bool ReplayFrameSource::exhausted() const { return impl_->exhausted; }

std::string ReplayFrameSource::name() const {
    return impl_->running ? impl_->label : "replay(stopped)";
}

int ReplayFrameSource::cameraCount() const { return impl_->camera_count; }
cv::Size ReplayFrameSource::frameSize() const { return impl_->size; }
std::size_t ReplayFrameSource::setCount() const { return impl_->set_dirs.size(); }

}  // namespace hikquad::live
