#include "hikquad/live/stats.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace hikquad::live {
namespace {

namespace fs = std::filesystem;

void setError(std::string* error, const std::string& message) {
    if (error != nullptr) {
        *error = message;
    }
}

double nsToMs(std::int64_t ns) { return static_cast<double>(ns) / 1.0e6; }

Percentiles percentiles(const std::vector<double>& values) {
    Percentiles result;
    result.count = values.size();
    if (values.empty()) {
        return result;
    }
    std::vector<double> sorted = values;
    std::sort(sorted.begin(), sorted.end());
    result.max = sorted.back();
    double sum = 0.0;
    for (double value : sorted) {
        sum += value;
    }
    result.mean = sum / static_cast<double>(sorted.size());
    const auto rank = [&sorted](double p) {
        const double index = std::ceil(p * static_cast<double>(sorted.size())) - 1.0;
        const std::size_t clamped = static_cast<std::size_t>(
            std::max(0.0, std::min(index, static_cast<double>(sorted.size() - 1))));
        return sorted[clamped];
    };
    result.p50 = rank(0.50);
    result.p95 = rank(0.95);
    result.p99 = rank(0.99);
    return result;
}

}  // namespace

double FrameRecord::capture_age_ms() const noexcept {
    return sync_ns > 0 && capture_ns > 0 ? nsToMs(sync_ns - capture_ns) : 0.0;
}

double FrameRecord::stitch_ms() const noexcept {
    return stitch_end_ns > 0 && stitch_begin_ns > 0 ? nsToMs(stitch_end_ns - stitch_begin_ns)
                                                    : 0.0;
}

double FrameRecord::display_ms() const noexcept {
    return display_end_ns > 0 && display_begin_ns > 0
               ? nsToMs(display_end_ns - display_begin_ns)
               : 0.0;
}

double FrameRecord::end_to_end_ms() const noexcept {
    return display_end_ns > 0 && capture_ns > 0 ? nsToMs(display_end_ns - capture_ns) : 0.0;
}

struct Stats::Impl {
    mutable std::mutex mutex;
    Config config;
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    std::deque<FrameRecord> window;
    std::uint64_t frames = 0;
    std::uint64_t pairs_ok = 0;
    std::uint64_t pairs_failed = 0;
    std::uint64_t dropped_display = 0;
    std::uint64_t timeouts = 0;
    std::uint64_t source_dropped = 0;
    std::array<std::uint64_t, 4> camera_frames{};
    std::ofstream csv;
    std::string csv_path;
    WatchdogCallback watchdog;
    RestartCallback restart;

    mutable std::mutex callback_mutex;

    StatsSnapshot snapshotLocked() const {
        StatsSnapshot result;
        const auto now = std::chrono::steady_clock::now();
        result.elapsed_s = std::chrono::duration<double>(now - start).count();
        result.frames = frames;
        result.pairs_ok = pairs_ok;
        result.pairs_failed = pairs_failed;
        result.dropped_display = dropped_display;
        result.timeouts = timeouts;
        result.fps = result.elapsed_s > 0.0 ? static_cast<double>(frames) / result.elapsed_s : 0.0;
        result.camera_frames = camera_frames;
        result.csv_path = csv_path;

        std::vector<double> capture_age;
        std::vector<double> stitch;
        std::vector<double> display;
        std::vector<double> end_to_end;
        std::vector<double> skew;
        capture_age.reserve(window.size());
        stitch.reserve(window.size());
        display.reserve(window.size());
        end_to_end.reserve(window.size());
        skew.reserve(window.size());
        for (const FrameRecord& record : window) {
            capture_age.push_back(record.capture_age_ms());
            stitch.push_back(record.stitch_ms());
            display.push_back(record.display_ms());
            end_to_end.push_back(record.end_to_end_ms());
            skew.push_back(record.skew_ms);
        }
        result.capture_age_ms = percentiles(capture_age);
        result.stitch_ms = percentiles(stitch);
        result.display_ms = percentiles(display);
        result.end_to_end_ms = percentiles(end_to_end);
        result.skew_ms = percentiles(skew);
        return result;
    }
};

Stats::Stats() : impl_(std::make_unique<Impl>()) {}
Stats::Stats(const Config& config) : impl_(std::make_unique<Impl>()) { impl_->config = config; }
Stats::~Stats() = default;
Stats::Stats(Stats&&) noexcept = default;
Stats& Stats::operator=(Stats&&) noexcept = default;

void Stats::recordFrame(const FrameRecord& record) {
    if (!impl_->config.enabled) {
        return;
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->frames++;
    if (record.pair_ok) {
        impl_->pairs_ok++;
    } else {
        impl_->pairs_failed++;
    }
    if (record.display_dropped) {
        impl_->dropped_display++;
    }
    impl_->source_dropped += record.source_dropped;
    impl_->window.push_back(record);
    while (impl_->window.size() > std::max<std::size_t>(1, impl_->config.window)) {
        impl_->window.pop_front();
    }
    if (impl_->csv.is_open()) {
        impl_->csv << record.sequence << ',' << record.capture_ns << ',' << record.sync_ns << ','
                   << record.stitch_begin_ns << ',' << record.stitch_end_ns << ','
                   << record.display_begin_ns << ',' << record.display_end_ns << ','
                   << std::fixed << std::setprecision(3) << record.skew_ms << ','
                   << (record.pair_ok ? 1 : 0) << ',' << (record.display_dropped ? 1 : 0) << ','
                   << record.source_dropped << ',' << record.capture_age_ms() << ','
                   << record.stitch_ms() << ',' << record.display_ms() << ','
                   << record.end_to_end_ms() << '\n';
    }
}

void Stats::recordTimeout() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->timeouts++;
}

void Stats::recordPairFailed() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->pairs_failed++;
}

void Stats::recordCameraFrame(int camera) {
    if (camera < 0 || camera >= static_cast<int>(impl_->camera_frames.size())) {
        return;
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->camera_frames[static_cast<std::size_t>(camera)]++;
}

StatsSnapshot Stats::snapshot() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->snapshotLocked();
}

std::string Stats::snapshotJson() const {
    const StatsSnapshot snap = snapshot();
    const auto addPercentiles = [](std::ostringstream& out, const char* key,
                                   const Percentiles& p) {
        out << "\"" << key << "\":{\"p50\":" << std::fixed << std::setprecision(3) << p.p50
            << ",\"p95\":" << p.p95 << ",\"p99\":" << p.p99 << ",\"max\":" << p.max
            << ",\"mean\":" << p.mean << ",\"count\":" << p.count << "}";
    };
    std::ostringstream out;
    out << std::fixed << std::setprecision(3);
    out << "{";
    out << "\"elapsed_s\":" << snap.elapsed_s;
    out << ",\"frames\":" << snap.frames;
    out << ",\"pairs_ok\":" << snap.pairs_ok;
    out << ",\"pairs_failed\":" << snap.pairs_failed;
    out << ",\"dropped_display\":" << snap.dropped_display;
    out << ",\"timeouts\":" << snap.timeouts;
    out << ",\"fps\":" << snap.fps;
    out << ",";
    addPercentiles(out, "capture_age_ms", snap.capture_age_ms);
    out << ",";
    addPercentiles(out, "stitch_ms", snap.stitch_ms);
    out << ",";
    addPercentiles(out, "display_ms", snap.display_ms);
    out << ",";
    addPercentiles(out, "end_to_end_ms", snap.end_to_end_ms);
    out << ",";
    addPercentiles(out, "skew_ms", snap.skew_ms);
    out << ",\"camera_frames\":[";
    for (std::size_t i = 0; i < snap.camera_frames.size(); ++i) {
        if (i != 0) {
            out << ",";
        }
        out << snap.camera_frames[i];
    }
    out << "]";
    if (!snap.csv_path.empty()) {
        out << ",\"csv_path\":\"" << snap.csv_path << "\"";
    }
    out << "}";
    return out.str();
}

bool Stats::openCsv(const std::string& path, std::string* error) {
    if (path.empty()) {
        setError(error, "Stats: csv path is empty");
        return false;
    }
    std::error_code ec;
    const fs::path parent = fs::path(path).parent_path();
    if (!parent.empty()) {
        fs::create_directories(parent, ec);
        if (ec) {
            setError(error, "Stats: cannot create " + parent.string() + ": " + ec.message());
            return false;
        }
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (impl_->csv.is_open()) {
        impl_->csv.close();
    }
    impl_->csv.open(path, std::ios::out | std::ios::trunc);
    if (!impl_->csv.is_open()) {
        setError(error, "Stats: cannot open " + path);
        return false;
    }
    impl_->csv_path = path;
    impl_->csv << "sequence,capture_ns,sync_ns,stitch_begin_ns,stitch_end_ns,display_begin_ns,"
                  "display_end_ns,skew_ms,pair_ok,display_dropped,source_dropped,capture_age_ms,"
                  "stitch_ms,display_ms,end_to_end_ms\n";
    setError(error, "");
    return true;
}

void Stats::closeCsv() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (impl_->csv.is_open()) {
        impl_->csv.flush();
        impl_->csv.close();
    }
}

bool Stats::csvOpen() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->csv.is_open();
}

bool Stats::startStatusServer(int port, std::string* error) {
    if (port <= 0) {
        setError(error, "Stats: status port must be positive");
        return false;
    }
    setError(error, "Stats: /status HTTP server is not implemented in P1; dir07 owns "
                    "src/live/stats.cpp and the status server");
    return false;
}

void Stats::stopStatusServer() {}

void Stats::setWatchdogCallback(WatchdogCallback callback) {
    std::lock_guard<std::mutex> lock(impl_->callback_mutex);
    impl_->watchdog = std::move(callback);
}

void Stats::setRestartCallback(RestartCallback callback) {
    std::lock_guard<std::mutex> lock(impl_->callback_mutex);
    impl_->restart = std::move(callback);
}

void Stats::reportWatchdog(const std::string& reason) {
    WatchdogCallback callback;
    {
        std::lock_guard<std::mutex> lock(impl_->callback_mutex);
        callback = impl_->watchdog;
    }
    if (callback) {
        callback(reason);
    }
}

}  // namespace hikquad::live
