// dir07: observable + reliable stats core.
//
// Implements, inside this translation unit only (stats.hpp is frozen):
//   * fixed-capacity rolling window (Stats::Config::window, default 300 frames)
//     plus global counters; per-camera arrival rings for single-camera fps;
//     display-drop timestamps for backpressure detection;
//   * snapshot()/snapshotJson(): percentiles + stable JSON (+ system temps,
//     active watchdog alerts and thresholds as extra fields);
//   * per-second CSV rows (append + flush, optional hour/size rotation);
//   * a minimal POSIX /status HTTP server (GET /status, GET /, CORS);
//   * a 1 Hz watchdog thread that evaluates the documented thresholds,
//     rate-limits repeated alerts (>=5 s) and invokes the watchdog callback.
//
// Thresholds are configurable through environment variables because
// Stats::Config is frozen (see docs/DESIGN_07_OBSERVABILITY.md):
//   HIKQ_STATS_WATCHDOG=0|1            enable watchdog (default 1)
//   HIKQ_STATS_TICK_MS=1000            watchdog tick interval
//   HIKQ_STATS_STARTUP_GRACE_S=5       no no_frames/fps alert before this
//   HIKQ_STATS_STALL_S=2               no-new-frame stall threshold
//   HIKQ_STATS_FPS_MIN=18              pipeline fps floor
//   HIKQ_STATS_FPS_HOLD_S=5            sustained seconds below the floor
//   HIKQ_STATS_CAM_FPS_MIN=18          per-camera fps floor (0 disables)
//   HIKQ_STATS_CAM_FPS_WINDOW_S=5      per-camera fps averaging window
//   HIKQ_STATS_PAIR_FAIL_PCT=1.0       pair failure rate ceiling
//   HIKQ_STATS_PAIR_HOLD_S=2           sustained seconds above the ceiling
//   HIKQ_STATS_SKEW_P95_MS=20          skew p95 ceiling
//   HIKQ_STATS_E2E_P95_MS=250          end-to-end p95 ceiling
//   HIKQ_STATS_QUEUE_MAX=2             display-drop backlog proxy ceiling
//   HIKQ_STATS_TEMP_MAX_C=85           CPU/GPU temperature ceiling
//   HIKQ_STATS_ALERT_INTERVAL_S=5      same-alert log throttle
//   HIKQ_STATS_CSV_ROTATE=off|hour|size
//   HIKQ_STATS_CSV_MAX_BYTES=67108864  size rotation threshold
//
// Timing口径 (frozen FrameRecord, do not fake fields):
//   capture_ns        newest host_rx_ns in the synced set (host CLOCK_MONOTONIC_RAW)
//   sync_ns           after SyncSelector::select()
//   stitch_begin/end  StitchEngine::stitch() wall time; on GPU this INCLUDES
//                     H2D + kernels + output sync (there is no separate h2d/encode
//                     field in FrameRecord; dir03's internal CUDA events own that split)
//   display_begin/end DisplaySink::push() call; for MJPEG/RTSP/WebRTC this is the
//                     enqueue cost, not the client-visible decode latency
//   end_to_end_ms     display_end - capture; a true end-to-end number needs an
//                     external probe (display_probe.py / LED), not this field
//   queue             proxy: number of DisplaySink drops in the last second.
//                     The frozen DisplaySink contract is depth-1 latest-wins, so a
//                     literal queue depth is not observable here.

#include "hikquad/live/stats.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dirent.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <mutex>
#include <netinet/in.h>
#include <poll.h>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace hikquad::live {
namespace {

namespace fs = std::filesystem;

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

void setError(std::string* error, const std::string& message) {
    if (error != nullptr) {
        *error = message;
    }
}

double nsToMs(std::int64_t ns) { return static_cast<double>(ns) / 1.0e6; }

std::int64_t steadyNowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

double steadyElapsedS(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

// ---------------------------------------------------------------------------
// Environment-driven configuration (Stats::Config is frozen).
// ---------------------------------------------------------------------------
std::string envString(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr ? std::string(value) : std::string();
}

double envDouble(const char* name, double fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') {
        return fallback;
    }
    char* end = nullptr;
    const double parsed = std::strtod(value, &end);
    return end != value ? parsed : fallback;
}

bool envBool(const char* name, bool fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') {
        return fallback;
    }
    std::string text(value);
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (text == "0" || text == "false" || text == "no" || text == "off") {
        return false;
    }
    if (text == "1" || text == "true" || text == "yes" || text == "on") {
        return true;
    }
    return fallback;
}

struct Thresholds {
    bool watchdog = true;
    double tick_ms = 1000.0;
    double startup_grace_s = 5.0;
    double stall_s = 2.0;
    double fps_min = 18.0;
    double fps_hold_s = 5.0;
    double camera_fps_min = 18.0;
    double camera_fps_window_s = 5.0;
    double pair_fail_pct = 1.0;
    double pair_hold_s = 2.0;
    double skew_p95_ms = 20.0;
    double e2e_p95_ms = 250.0;
    double queue_max = 2.0;
    double temp_max_c = 85.0;
    double alert_interval_s = 5.0;
    int64_t csv_max_bytes = 64ll * 1024 * 1024;
};

Thresholds loadThresholds() {
    Thresholds t;
    t.watchdog = envBool("HIKQ_STATS_WATCHDOG", t.watchdog);
    t.tick_ms = std::max(20.0, envDouble("HIKQ_STATS_TICK_MS", t.tick_ms));
    t.startup_grace_s = std::max(0.0, envDouble("HIKQ_STATS_STARTUP_GRACE_S", t.startup_grace_s));
    t.stall_s = std::max(0.0, envDouble("HIKQ_STATS_STALL_S", t.stall_s));
    t.fps_min = std::max(0.0, envDouble("HIKQ_STATS_FPS_MIN", t.fps_min));
    t.fps_hold_s = std::max(0.0, envDouble("HIKQ_STATS_FPS_HOLD_S", t.fps_hold_s));
    t.camera_fps_min = std::max(0.0, envDouble("HIKQ_STATS_CAM_FPS_MIN", t.camera_fps_min));
    t.camera_fps_window_s =
        std::max(0.5, envDouble("HIKQ_STATS_CAM_FPS_WINDOW_S", t.camera_fps_window_s));
    t.pair_fail_pct = std::max(0.0, envDouble("HIKQ_STATS_PAIR_FAIL_PCT", t.pair_fail_pct));
    t.pair_hold_s = std::max(0.0, envDouble("HIKQ_STATS_PAIR_HOLD_S", t.pair_hold_s));
    t.skew_p95_ms = envDouble("HIKQ_STATS_SKEW_P95_MS", t.skew_p95_ms);
    t.e2e_p95_ms = envDouble("HIKQ_STATS_E2E_P95_MS", t.e2e_p95_ms);
    t.queue_max = envDouble("HIKQ_STATS_QUEUE_MAX", t.queue_max);
    t.temp_max_c = envDouble("HIKQ_STATS_TEMP_MAX_C", t.temp_max_c);
    t.alert_interval_s = std::max(0.0, envDouble("HIKQ_STATS_ALERT_INTERVAL_S", t.alert_interval_s));
    t.csv_max_bytes =
        static_cast<int64_t>(std::max(1024.0, envDouble("HIKQ_STATS_CSV_MAX_BYTES",
                                                        static_cast<double>(t.csv_max_bytes))));
    return t;
}

enum class CsvRotate { Off, Hour, Size };
CsvRotate loadCsvRotate() {
    const std::string text = envString("HIKQ_STATS_CSV_ROTATE");
    if (text == "hour" || text == "Hour" || text == "HOURLY") {
        return CsvRotate::Hour;
    }
    if (text == "size" || text == "Size" || text == "SIZE") {
        return CsvRotate::Size;
    }
    return CsvRotate::Off;
}

// ---------------------------------------------------------------------------
// Percentiles: nearest-rank, identical to the P1 definition so existing CSV /
// tests keep the same values.
// ---------------------------------------------------------------------------
Percentiles percentiles(std::vector<double> values) {
    Percentiles result;
    result.count = values.size();
    if (values.empty()) {
        return result;
    }
    std::sort(values.begin(), values.end());
    result.max = values.back();
    double sum = 0.0;
    for (double value : values) {
        sum += value;
    }
    result.mean = sum / static_cast<double>(values.size());
    const auto rank = [&values](double p) {
        const double index = std::ceil(p * static_cast<double>(values.size())) - 1.0;
        const std::size_t clamped = static_cast<std::size_t>(
            std::max(0.0, std::min(index, static_cast<double>(values.size() - 1))));
        return values[clamped];
    };
    result.p50 = rank(0.50);
    result.p95 = rank(0.95);
    result.p99 = rank(0.99);
    return result;
}

// ---------------------------------------------------------------------------
// System telemetry: thermal zones and GPU load (Jetson sysfs, best effort).
// ---------------------------------------------------------------------------
struct SystemInfo {
    double cpu_temp_c = kNaN;
    double gpu_temp_c = kNaN;
    double tj_temp_c = kNaN;
    double gpu_load_pct = kNaN;
};

std::string readTextFile(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        return std::string();
    }
    std::string text;
    std::getline(in, text);
    while (!text.empty() && (text.back() == '\n' || text.back() == '\r' || text.back() == ' ')) {
        text.pop_back();
    }
    return text;
}

bool readIntFile(const std::string& path, long long* value) {
    std::ifstream in(path);
    if (!in) {
        return false;
    }
    long long parsed = 0;
    in >> parsed;
    if (!in) {
        return false;
    }
    *value = parsed;
    return true;
}

SystemInfo readSystemInfo() {
    SystemInfo info;
    DIR* dir = ::opendir("/sys/class/thermal");
    if (dir != nullptr) {
        while (const dirent* entry = ::readdir(dir)) {
            const std::string name(entry->d_name);
            if (name.rfind("thermal_zone", 0) != 0) {
                continue;
            }
            const std::string base = "/sys/class/thermal/" + name;
            const std::string type = readTextFile(base + "/type");
            long long milli = 0;
            if (!readIntFile(base + "/temp", &milli)) {
                continue;
            }
            const double celsius = static_cast<double>(milli) / 1000.0;
            if (type == "cpu-thermal") {
                info.cpu_temp_c = celsius;
            } else if (type == "gpu-thermal") {
                info.gpu_temp_c = celsius;
            } else if (type == "tj-thermal") {
                info.tj_temp_c = std::isnan(info.tj_temp_c)
                                     ? celsius
                                     : std::max(info.tj_temp_c, celsius);
            }
        }
        ::closedir(dir);
    }
    if (std::isnan(info.cpu_temp_c) && !std::isnan(info.tj_temp_c)) {
        info.cpu_temp_c = info.tj_temp_c;
    }
    static const char* kGpuLoadPaths[] = {
        "/sys/devices/gpu.0/load",
        "/sys/devices/platform/gpu.0/load",
        "/sys/class/devfreq/17000000.gpu/load",
    };
    for (const char* path : kGpuLoadPaths) {
        long long value = 0;
        if (readIntFile(path, &value)) {
            // Both gpu.0/load and devfreq load are per-mille (0..1000).
            info.gpu_load_pct = std::max(0.0, std::min(100.0, static_cast<double>(value) / 10.0));
            break;
        }
    }
    return info;
}

// ---------------------------------------------------------------------------
// Small helpers for JSON/CSV.
// ---------------------------------------------------------------------------
std::string jsonEscape(const std::string& text) {
    std::string out;
    out.reserve(text.size() + 8);
    for (char c : text) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buffer[8];
                    std::snprintf(buffer, sizeof(buffer), "\\u%04x",
                                  static_cast<unsigned>(static_cast<unsigned char>(c)));
                    out += buffer;
                } else {
                    out += c;
                }
        }
    }
    return out;
}

std::string localTimestamp(bool with_date) {
    const std::time_t now = std::time(nullptr);
    std::tm tm_buf{};
    ::localtime_r(&now, &tm_buf);
    char buffer[32];
    if (with_date) {
        std::strftime(buffer, sizeof(buffer), "%Y-%m-%dT%H:%M:%S", &tm_buf);
    } else {
        std::strftime(buffer, sizeof(buffer), "%Y%m%d-%H", &tm_buf);
    }
    return std::string(buffer);
}

// ---------------------------------------------------------------------------
// Minimal POSIX HTTP server for /status (no third-party dependencies).
// ---------------------------------------------------------------------------
class StatusServer {
public:
    using JsonProvider = std::function<std::string()>;

    StatusServer(int port, JsonProvider provider)
        : port_(port), provider_(std::move(provider)) {}

    ~StatusServer() { stop(); }

    StatusServer(const StatusServer&) = delete;
    StatusServer& operator=(const StatusServer&) = delete;

    bool start(std::string* error) {
        if (running_.load()) {
            setError(error, "Stats: /status server already running");
            return false;
        }
        const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) {
            setError(error, std::string("Stats: socket() failed: ") + std::strerror(errno));
            return false;
        }
        int one = 1;
        ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_ANY);
        address.sin_port = htons(static_cast<uint16_t>(port_));
        if (::bind(fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) < 0) {
            const int saved = errno;
            ::close(fd);
            setError(error, "Stats: /status bind 0.0.0.0:" + std::to_string(port_) +
                                " failed: " + std::strerror(saved));
            return false;
        }
        if (::listen(fd, 16) < 0) {
            const int saved = errno;
            ::close(fd);
            setError(error, "Stats: /status listen failed: " + std::string(std::strerror(saved)));
            return false;
        }
        listen_fd_.store(fd);
        running_.store(true);
        accept_thread_ = std::thread([this] { acceptLoop(); });
        setError(error, "");
        return true;
    }

    void stop() {
        if (!running_.exchange(false) && listen_fd_.load() < 0) {
            return;
        }
        const int fd = listen_fd_.exchange(-1);
        if (fd >= 0) {
            // shutdown() wakes a blocking accept()/poll() before close().
            ::shutdown(fd, SHUT_RDWR);
            ::close(fd);
        }
        if (accept_thread_.joinable()) {
            accept_thread_.join();
        }
        {
            std::unique_lock<std::mutex> lock(worker_mutex_);
            worker_cv_.wait_for(lock, std::chrono::seconds(3),
                                [this] { return active_workers_ == 0; });
        }
    }

    bool running() const { return running_.load(); }

private:
    static constexpr int kMaxWorkers = 16;

    void acceptLoop() {
        while (running_.load()) {
            const int fd = listen_fd_.load();
            if (fd < 0) {
                return;
            }
            pollfd entry{};
            entry.fd = fd;
            entry.events = POLLIN;
            const int ready = ::poll(&entry, 1, 200);
            if (ready <= 0) {
                continue;
            }
            const int client = ::accept(fd, nullptr, nullptr);
            if (client < 0) {
                if (errno == EINTR) {
                    continue;
                }
                if (!running_.load()) {
                    return;
                }
                continue;
            }
            timeval timeout{};
            timeout.tv_sec = 1;
            timeout.tv_usec = 0;
            ::setsockopt(client, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
            ::setsockopt(client, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
            {
                std::lock_guard<std::mutex> lock(worker_mutex_);
                if (active_workers_ >= kMaxWorkers) {
                    ::close(client);
                    continue;
                }
                ++active_workers_;
            }
            std::thread([this, client] { serve(client); }).detach();
        }
    }

    void serve(int fd) {
        std::string request;
        char buffer[1024];
        while (request.size() < 8192) {
            const ssize_t got = ::recv(fd, buffer, sizeof(buffer), 0);
            if (got <= 0) {
                break;
            }
            request.append(buffer, static_cast<std::size_t>(got));
            if (request.find("\r\n\r\n") != std::string::npos ||
                request.find("\n\n") != std::string::npos) {
                break;
            }
        }

        std::string method;
        std::string target;
        {
            std::istringstream first_line(request);
            first_line >> method >> target;
        }
        std::string path = target;
        const std::size_t query = path.find('?');
        if (query != std::string::npos) {
            path.resize(query);
        }

        if (method == "OPTIONS") {
            sendAll(fd, response(204, "No Content", "text/plain", std::string(), false, false));
        } else if (method != "GET" && method != "HEAD") {
            sendAll(fd, response(405, "Method Not Allowed", "text/plain", "method not allowed\n",
                                 method == "HEAD"));
        } else if (path.empty() || path == "/") {
            sendAll(fd, response(200, "OK", "text/html; charset=utf-8", rootPage(), method == "HEAD"));
        } else if (path == "/status") {
            sendAll(fd, response(200, "OK", "application/json", provider_(), method == "HEAD",
                                 true));
        } else if (path == "/healthz") {
            sendAll(fd, response(200, "OK", "text/plain", "ok\n", method == "HEAD"));
        } else {
            sendAll(fd, response(404, "Not Found", "text/plain", "not found\n", method == "HEAD"));
        }

        ::close(fd);
        {
            std::lock_guard<std::mutex> lock(worker_mutex_);
            --active_workers_;
        }
        worker_cv_.notify_all();
    }

    static void sendAll(int fd, const std::string& data) {
        std::size_t sent = 0;
        while (sent < data.size()) {
            const ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, MSG_NOSIGNAL);
            if (n <= 0) {
                if (n < 0 && errno == EINTR) {
                    continue;
                }
                return;
            }
            sent += static_cast<std::size_t>(n);
        }
    }

    static std::string response(int code, const char* reason, const char* content_type,
                                const std::string& body, bool head_only,
                                bool cors_json = true) {
        std::ostringstream out;
        out << "HTTP/1.1 " << code << ' ' << reason << "\r\n";
        out << "Content-Type: " << content_type << "\r\n";
        out << "Content-Length: " << body.size() << "\r\n";
        if (cors_json) {
            out << "Access-Control-Allow-Origin: *\r\n";
            out << "Access-Control-Allow-Methods: GET, HEAD, OPTIONS\r\n";
        }
        out << "Cache-Control: no-store\r\n";
        out << "Connection: close\r\n";
        out << "\r\n";
        if (!head_only) {
            out << body;
        }
        return out.str();
    }

    static const char* rootPage() {
        return "<!doctype html><html><head><meta charset=\"utf-8\">"
               "<title>hikquad /status</title>"
               "<style>body{font-family:monospace;margin:1em}pre{white-space:pre-wrap}</style>"
               "</head><body><h1>hikquad live</h1>"
               "<p><a href=\"/status\">/status</a> (JSON) &middot; "
               "<a href=\"/healthz\">/healthz</a></p>"
               "<pre id=\"out\">loading...</pre>"
               "<script>async function tick(){try{const r=await fetch('/status',{cache:'no-store'});"
               "const j=await r.json();document.getElementById('out').textContent="
               "JSON.stringify(j,null,2);}catch(e){document.getElementById('out').textContent="
               "'error: '+e;}}tick();setInterval(tick,1000);</script></body></html>";
    }

    int port_ = 0;
    JsonProvider provider_;
    std::atomic<bool> running_{false};
    std::atomic<int> listen_fd_{-1};
    std::thread accept_thread_;
    std::mutex worker_mutex_;
    std::condition_variable worker_cv_;
    int active_workers_ = 0;
};

// ---------------------------------------------------------------------------
// Fixed-capacity rings.
// ---------------------------------------------------------------------------
struct FrameRing {
    explicit FrameRing(std::size_t capacity) : slots(std::max<std::size_t>(1, capacity)) {}

    void push(const FrameRecord& record) {
        slots[head] = record;
        head = (head + 1) % slots.size();
        if (count < slots.size()) {
            ++count;
        }
    }

    std::vector<FrameRecord> ordered() const {
        std::vector<FrameRecord> out;
        out.reserve(count);
        const std::size_t capacity = slots.size();
        const std::size_t begin = (head + capacity - count) % capacity;
        for (std::size_t i = 0; i < count; ++i) {
            out.push_back(slots[(begin + i) % capacity]);
        }
        return out;
    }

    void reset(std::size_t capacity) {
        slots.assign(std::max<std::size_t>(1, capacity), FrameRecord{});
        head = 0;
        count = 0;
    }

    std::vector<FrameRecord> slots;
    std::size_t head = 0;
    std::size_t count = 0;
};

struct TimeRing {
    explicit TimeRing(std::size_t capacity) : slots(std::max<std::size_t>(1, capacity), 0) {}

    void push(std::int64_t ns) {
        slots[head] = ns;
        head = (head + 1) % slots.size();
        if (count < slots.size()) {
            ++count;
        }
    }

    std::size_t countSince(std::int64_t since_ns) const {
        std::size_t seen = 0;
        const std::size_t capacity = slots.size();
        for (std::size_t i = 0; i < count; ++i) {
            const std::int64_t value = slots[(head + capacity - 1 - i) % capacity];
            if (value < since_ns) {
                break;
            }
            ++seen;
        }
        return seen;
    }

    std::int64_t newest() const {
        if (count == 0) {
            return 0;
        }
        return slots[(head + slots.size() - 1) % slots.size()];
    }

    std::vector<std::int64_t> slots;
    std::size_t head = 0;
    std::size_t count = 0;
};

}  // namespace

// ---------------------------------------------------------------------------
// FrameRecord helpers (unchanged对接口的语义).
// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// Stats::Impl
// ---------------------------------------------------------------------------
struct Stats::Impl {
    mutable std::mutex mutex;
    Config config;
    Thresholds limits = loadThresholds();
    CsvRotate rotate = loadCsvRotate();
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();

    FrameRing window{300};
    std::uint64_t frames = 0;
    std::uint64_t pairs_ok = 0;
    std::uint64_t pairs_failed = 0;
    std::uint64_t dropped_display = 0;
    std::uint64_t timeouts = 0;
    std::uint64_t source_dropped = 0;
    std::array<std::uint64_t, 4> camera_frames{};
    std::array<TimeRing, 4> camera_arrivals{
        TimeRing(2048), TimeRing(2048), TimeRing(2048), TimeRing(2048)};
    TimeRing display_drops{1024};
    std::int64_t last_frame_ns = 0;

    // System telemetry cache (1 s TTL so /status polling stays cheap).
    mutable std::mutex system_mutex;
    mutable SystemInfo system_info;
    mutable std::int64_t system_at_ns = 0;

    // Watchdog.
    std::thread watchdog_thread;
    std::mutex watchdog_mutex;
    std::condition_variable watchdog_cv;
    bool watchdog_running = false;
    // Thread-local (watchdog thread only):
    std::map<std::string, std::chrono::steady_clock::time_point> hold_since;
    std::map<std::string, double> last_emit_s;
    std::uint64_t tick_prev_frames = 0;
    std::uint64_t tick_prev_pairs = 0;
    std::uint64_t tick_prev_failed = 0;
    std::int64_t tick_prev_ns = 0;

    // Active alerts + emission counters (guarded by alert_mutex).
    mutable std::mutex alert_mutex;
    std::vector<std::string> active_alerts;
    std::uint64_t alert_count = 0;
    mutable std::mutex callback_mutex;
    WatchdogCallback watchdog_callback;
    RestartCallback restart_callback;

    // CSV.
    std::ofstream csv;
    std::string csv_path;
    std::thread csv_thread;
    std::mutex csv_mutex;
    std::condition_variable csv_cv;
    bool csv_running = false;
    bool csv_open = false;
    std::string csv_last_hour;
    std::uint64_t csv_rows = 0;
    std::uint64_t csv_rotate_index = 0;

    // /status HTTP server.
    std::unique_ptr<StatusServer> server;

    ~Impl() { stopAll(); }

    void init(const Config& new_config) {
        config = new_config;
        window.reset(config.window);
        limits = loadThresholds();
        rotate = loadCsvRotate();
        if (config.enabled && limits.watchdog) {
            startWatchdog();
        }
    }

    void stopAll() {
        stopWatchdog();
        stopCsvTicker();
        {
            std::lock_guard<std::mutex> lock(csv_mutex);
            if (csv.is_open()) {
                csv.flush();
                csv.close();
            }
            csv_open = false;
        }
        stopServer();
    }

    // -- gathering (lock held only while copying) --------------------------
    struct Gathered {
        std::vector<FrameRecord> records;
        std::uint64_t frames = 0;
        std::uint64_t pairs_ok = 0;
        std::uint64_t pairs_failed = 0;
        std::uint64_t dropped_display = 0;
        std::uint64_t timeouts = 0;
        std::uint64_t source_dropped = 0;
        std::array<std::uint64_t, 4> camera_frames{};
        std::array<double, 4> camera_fps{};
        std::uint64_t display_drops_1s = 0;
        double elapsed_s = 0.0;
    };

    Gathered gather() const {
        Gathered out;
        const std::int64_t now_ns = steadyNowNs();
        const double elapsed_now = steadyElapsedS(start);
        std::array<std::int64_t, 4> cam_newest{};
        std::array<std::size_t, 4> cam_count{};
        {
            std::lock_guard<std::mutex> lock(mutex);
            out.records = window.ordered();
            out.frames = frames;
            out.pairs_ok = pairs_ok;
            out.pairs_failed = pairs_failed;
            out.dropped_display = dropped_display;
            out.timeouts = timeouts;
            out.source_dropped = source_dropped;
            out.camera_frames = camera_frames;
            out.display_drops_1s = display_drops.countSince(now_ns - 1'000'000'000ll);
            for (std::size_t camera = 0; camera < camera_arrivals.size(); ++camera) {
                cam_newest[camera] = camera_arrivals[camera].newest();
                cam_count[camera] = camera_arrivals[camera].count;
            }
        }
        out.elapsed_s = elapsed_now;
        for (std::size_t camera = 0; camera < camera_arrivals.size(); ++camera) {
            // fps over the trailing window; if the camera never produced a frame
            // we cannot distinguish "absent" from "dead", so report 0 and let the
            // watchdog skip it (camera_fps_low only checks cameras seen before).
            const double window_s =
                std::min(limits.camera_fps_window_s, std::max(0.5, elapsed_now));
            const std::int64_t since_ns = now_ns - static_cast<std::int64_t>(window_s * 1.0e9);
            // Count arrivals inside the window without holding the stats lock.
            (void)cam_newest[camera];
            (void)cam_count[camera];
            std::size_t in_window = 0;
            {
                std::lock_guard<std::mutex> lock(mutex);
                in_window = camera_arrivals[camera].countSince(since_ns);
            }
            out.camera_fps[camera] = static_cast<double>(in_window) / window_s;
        }
        return out;
    }

    StatsSnapshot makeSnapshot() const {
        const Gathered data = gather();
        StatsSnapshot result;
        result.elapsed_s = data.elapsed_s;
        result.frames = data.frames;
        result.pairs_ok = data.pairs_ok;
        result.pairs_failed = data.pairs_failed;
        result.dropped_display = data.dropped_display;
        result.timeouts = data.timeouts;
        result.fps = data.elapsed_s > 0.0 ? static_cast<double>(data.frames) / data.elapsed_s : 0.0;
        result.camera_frames = data.camera_frames;
        {
            std::lock_guard<std::mutex> lock(mutex);
            result.csv_path = csv_path;
        }

        std::vector<double> capture_age;
        std::vector<double> stitch;
        std::vector<double> display;
        std::vector<double> end_to_end;
        std::vector<double> skew;
        capture_age.reserve(data.records.size());
        stitch.reserve(data.records.size());
        display.reserve(data.records.size());
        end_to_end.reserve(data.records.size());
        skew.reserve(data.records.size());
        for (const FrameRecord& record : data.records) {
            capture_age.push_back(record.capture_age_ms());
            stitch.push_back(record.stitch_ms());
            display.push_back(record.display_ms());
            end_to_end.push_back(record.end_to_end_ms());
            skew.push_back(record.skew_ms);
        }
        result.capture_age_ms = percentiles(std::move(capture_age));
        result.stitch_ms = percentiles(std::move(stitch));
        result.display_ms = percentiles(std::move(display));
        result.end_to_end_ms = percentiles(std::move(end_to_end));
        result.skew_ms = percentiles(std::move(skew));
        return result;
    }

    SystemInfo systemInfo() const {
        std::lock_guard<std::mutex> lock(system_mutex);
        const std::int64_t now_ns = steadyNowNs();
        if (system_at_ns == 0 || now_ns - system_at_ns >= 1'000'000'000ll) {
            system_info = readSystemInfo();
            system_at_ns = now_ns;
        }
        return system_info;
    }

    std::vector<std::string> alerts() const {
        std::lock_guard<std::mutex> lock(alert_mutex);
        return active_alerts;
    }

    std::string makeJson() const {
        const StatsSnapshot snap = makeSnapshot();
        const Gathered data = gather();
        const SystemInfo sys = systemInfo();
        std::vector<std::string> alerts_copy;
        std::uint64_t alert_emit_count = 0;
        {
            std::lock_guard<std::mutex> lock(alert_mutex);
            alerts_copy = active_alerts;
            alert_emit_count = alert_count;
        }

        const auto addPercentiles = [](std::ostringstream& out, const char* key,
                                       const Percentiles& p) {
            out << "\"" << key << "\":{\"p50\":" << p.p50 << ",\"p95\":" << p.p95
                << ",\"p99\":" << p.p99 << ",\"max\":" << p.max << ",\"mean\":" << p.mean
                << ",\"count\":" << p.count << "}";
        };
        const auto addNullable = [](std::ostringstream& out, const char* key, double value,
                                    int precision) {
            out << "\"" << key << "\":";
            if (std::isnan(value)) {
                out << "null";
            } else {
                out << std::fixed << std::setprecision(precision) << value;
            }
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
        out << ",\"source_dropped\":" << data.source_dropped;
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
        out << ",\"camera_fps\":[";
        for (std::size_t i = 0; i < data.camera_fps.size(); ++i) {
            if (i != 0) {
                out << ",";
            }
            out << std::fixed << std::setprecision(2) << data.camera_fps[i];
        }
        out << "]";
        out << ",\"display_drops_1s\":" << data.display_drops_1s;
        out << ",\"window\":" << snap.skew_ms.count;
        out << ",\"system\":{";
        addNullable(out, "cpu_temp_c", sys.cpu_temp_c, 2);
        out << ",";
        addNullable(out, "gpu_temp_c", sys.gpu_temp_c, 2);
        out << ",";
        addNullable(out, "tj_temp_c", sys.tj_temp_c, 2);
        out << ",";
        addNullable(out, "gpu_load_pct", sys.gpu_load_pct, 1);
        out << "}";
        out << ",\"alerts\":[";
        for (std::size_t i = 0; i < alerts_copy.size(); ++i) {
            if (i != 0) {
                out << ",";
            }
            out << "\"" << jsonEscape(alerts_copy[i]) << "\"";
        }
        out << "]";
        out << ",\"alert_count\":" << alert_emit_count;
        out << ",\"healthy\":" << (alerts_copy.empty() ? "true" : "false");
        out << ",\"watchdog\":{\"enabled\":"
            << ((config.enabled && limits.watchdog) ? "true" : "false")
            << ",\"tick_s\":" << (limits.tick_ms / 1000.0)
            << ",\"thresholds\":{"
            << "\"fps_min\":" << limits.fps_min
            << ",\"fps_hold_s\":" << limits.fps_hold_s
            << ",\"camera_fps_min\":" << limits.camera_fps_min
            << ",\"pair_fail_pct\":" << limits.pair_fail_pct
            << ",\"skew_p95_ms\":" << limits.skew_p95_ms
            << ",\"queue_max\":" << limits.queue_max
            << ",\"e2e_p95_ms\":" << limits.e2e_p95_ms
            << ",\"temp_max_c\":" << limits.temp_max_c
            << ",\"stall_s\":" << limits.stall_s
            << "}}";
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (!csv_path.empty()) {
                out << ",\"csv_path\":\"" << jsonEscape(csv_path) << "\"";
                out << ",\"csv_rows\":" << csv_rows;
            }
        }
        out << "}";
        return out.str();
    }

    // -- ingestion ---------------------------------------------------------
    void record(const FrameRecord& record) {
        if (!config.enabled) {
            return;
        }
        const std::int64_t now_ns = steadyNowNs();
        std::lock_guard<std::mutex> lock(mutex);
        ++frames;
        if (record.pair_ok) {
            ++pairs_ok;
        } else {
            ++pairs_failed;
        }
        if (record.display_dropped) {
            ++dropped_display;
            display_drops.push(now_ns);
        }
        source_dropped += record.source_dropped;
        window.push(record);
        last_frame_ns = now_ns;
    }

    void timeout() {
        if (!config.enabled) {
            return;
        }
        std::lock_guard<std::mutex> lock(mutex);
        ++timeouts;
    }

    void pairFailed() {
        if (!config.enabled) {
            return;
        }
        std::lock_guard<std::mutex> lock(mutex);
        ++pairs_failed;
    }

    void cameraFrame(int camera) {
        if (!config.enabled || camera < 0 || camera >= 4) {
            return;
        }
        const std::int64_t now_ns = steadyNowNs();
        std::lock_guard<std::mutex> lock(mutex);
        ++camera_frames[static_cast<std::size_t>(camera)];
        camera_arrivals[static_cast<std::size_t>(camera)].push(now_ns);
    }

    // -- watchdog ----------------------------------------------------------
    void startWatchdog() {
        if (watchdog_running) {
            return;
        }
        watchdog_running = true;
        tick_prev_ns = steadyNowNs();
        watchdog_thread = std::thread([this] { watchdogLoop(); });
    }

    void stopWatchdog() {
        {
            std::lock_guard<std::mutex> lock(watchdog_mutex);
            if (!watchdog_running) {
                return;
            }
            watchdog_running = false;
        }
        watchdog_cv.notify_all();
        if (watchdog_thread.joinable()) {
            watchdog_thread.join();
        }
    }

    void watchdogLoop() {
        const auto period = std::chrono::microseconds(
            static_cast<std::int64_t>(std::max(20.0, limits.tick_ms) * 1000.0));
        std::unique_lock<std::mutex> lock(watchdog_mutex);
        while (watchdog_running) {
            if (watchdog_cv.wait_for(lock, period, [this] { return !watchdog_running; })) {
                break;
            }
            lock.unlock();
            watchdogTick();
            lock.lock();
        }
    }

    bool sustained(const std::string& key, bool condition,
                   std::chrono::steady_clock::time_point now, double hold_s) {
        auto& since = hold_since[key];
        if (!condition) {
            hold_since.erase(key);
            return false;
        }
        if (since.time_since_epoch().count() == 0) {
            since = now;
        }
        return std::chrono::duration<double>(now - since).count() >= hold_s;
    }

    void watchdogTick() {
        const auto now = std::chrono::steady_clock::now();
        const std::int64_t now_ns = steadyNowNs();
        const Gathered data = gather();
        const SystemInfo sys = systemInfo();

        const double elapsed = data.elapsed_s;
        const bool in_grace = elapsed < limits.startup_grace_s;
        const double dt = std::max(1.0e-6, static_cast<double>(now_ns - tick_prev_ns) / 1.0e9);
        const std::uint64_t delta_frames = data.frames - tick_prev_frames;
        const double instant_fps = static_cast<double>(delta_frames) / dt;
        const std::uint64_t delta_pairs =
            (data.pairs_ok + data.pairs_failed) - (tick_prev_pairs + tick_prev_failed);
        const std::uint64_t delta_failed = data.pairs_failed - tick_prev_failed;

        struct Candidate {
            std::string key;
            std::string message;
        };
        std::vector<Candidate> candidates;

        // 1) No new frames for stall_s (startup grace applied only before the
        //    first frame; a stall after that always counts).
        const double since_last_s =
            data.frames == 0 ? elapsed : static_cast<double>(now_ns - last_frame_ns) / 1.0e9;
        bool no_frame_cond = false;
        if (data.frames == 0) {
            no_frame_cond = !in_grace && elapsed > limits.stall_s;
        } else {
            no_frame_cond = since_last_s > limits.stall_s;
        }
        if (sustained("no_frames", no_frame_cond, now, 0.0)) {
            std::ostringstream message;
            message << "no new frames for " << std::fixed << std::setprecision(2) << since_last_s
                    << "s (stall threshold " << limits.stall_s << "s)";
            candidates.push_back({"no_frames", message.str()});
        }

        // 2) Pipeline fps floor, sustained.
        const bool fps_cond =
            !in_grace && data.frames > 0 && instant_fps < limits.fps_min && limits.fps_min > 0.0;
        if (sustained("fps_low", fps_cond, now, limits.fps_hold_s)) {
            std::ostringstream message;
            message << "fps " << std::fixed << std::setprecision(2) << instant_fps << " < "
                    << limits.fps_min << " for >= " << limits.fps_hold_s << "s";
            candidates.push_back({"fps_low", message.str()});
        }

        // 3) Per-camera fps floor (only cameras that produced at least one frame).
        if (limits.camera_fps_min > 0.0) {
            for (std::size_t camera = 0; camera < 4; ++camera) {
                if (data.camera_frames[camera] == 0) {
                    continue;
                }
                const std::string key = "camera_fps_low";
                const bool cond = !in_grace && data.camera_fps[camera] < limits.camera_fps_min;
                if (sustained(key, cond, now, limits.fps_hold_s)) {
                    std::ostringstream message;
                    message << "camera " << camera << " fps " << std::fixed
                            << std::setprecision(2) << data.camera_fps[camera] << " < "
                            << limits.camera_fps_min << " for >= " << limits.fps_hold_s << "s";
                    // One alert key for all cameras; include the first offender.
                    bool exists = false;
                    for (const Candidate& c : candidates) {
                        exists = exists || c.key == key;
                    }
                    if (!exists) {
                        candidates.push_back({key, message.str()});
                    }
                }
            }
        }

        // 4) Pair failure rate over the last tick (>=10 pairs to avoid noise).
        const double pair_rate_pct =
            delta_pairs > 0 ? 100.0 * static_cast<double>(delta_failed) /
                                  static_cast<double>(delta_pairs)
                            : 0.0;
        const bool pair_cond =
            delta_pairs >= 10 && pair_rate_pct > limits.pair_fail_pct && limits.pair_fail_pct >= 0.0 &&
            !in_grace;
        if (sustained("pair_fail_rate", pair_cond, now, limits.pair_hold_s)) {
            std::ostringstream message;
            message << "pair failure " << std::fixed << std::setprecision(2) << pair_rate_pct
                    << "% > " << limits.pair_fail_pct << "% (" << delta_failed << "/"
                    << delta_pairs << " in last tick)";
            candidates.push_back({"pair_fail_rate", message.str()});
        }

        // 5) Skew p95 and end-to-end p95 from the rolling window.
        const StatsSnapshot snap = makeSnapshot();
        if (snap.skew_ms.count >= 20 && limits.skew_p95_ms >= 0.0 &&
            snap.skew_ms.p95 > limits.skew_p95_ms) {
            std::ostringstream message;
            message << "skew p95 " << std::fixed << std::setprecision(2) << snap.skew_ms.p95
                    << "ms > " << limits.skew_p95_ms << "ms";
            candidates.push_back({"skew_p95", message.str()});
        }
        if (snap.end_to_end_ms.count >= 20 && limits.e2e_p95_ms >= 0.0 &&
            snap.end_to_end_ms.p95 > limits.e2e_p95_ms) {
            std::ostringstream message;
            message << "end-to-end p95 " << std::fixed << std::setprecision(2)
                    << snap.end_to_end_ms.p95 << "ms > " << limits.e2e_p95_ms << "ms";
            candidates.push_back({"e2e_p95", message.str()});
        }

        // 6) Display backlog proxy: the frozen sink contract is depth-1, so a
        //    literal queue depth is not exposed; drops/s is the observable.
        if (limits.queue_max >= 0.0 &&
            static_cast<double>(data.display_drops_1s) > limits.queue_max) {
            std::ostringstream message;
            message << "display drops " << data.display_drops_1s << "/s > " << limits.queue_max
                    << "/s (depth-1 sink is oversubscribed)";
            candidates.push_back({"display_backpressure", message.str()});
        }

        // 7) Temperature.
        const double hottest = std::max({std::isnan(sys.cpu_temp_c) ? -1.0 : sys.cpu_temp_c,
                                         std::isnan(sys.gpu_temp_c) ? -1.0 : sys.gpu_temp_c});
        const bool temp_cond = limits.temp_max_c >= 0.0 && hottest > 0.0 &&
                               hottest > limits.temp_max_c;
        if (sustained("temp_high", temp_cond, now, 0.0)) {
            std::ostringstream message;
            message << "temperature " << std::fixed << std::setprecision(1) << hottest
                    << "C > " << limits.temp_max_c << "C (cpu=" << sys.cpu_temp_c
                    << ", gpu=" << sys.gpu_temp_c << ")";
            candidates.push_back({"temp_high", message.str()});
        }

        // Publish the active set.
        {
            std::vector<std::string> keys;
            keys.reserve(candidates.size());
            for (const Candidate& candidate : candidates) {
                keys.push_back(candidate.key);
            }
            std::lock_guard<std::mutex> lock(alert_mutex);
            active_alerts = std::move(keys);
        }

        // Emit throttled alerts. Callbacks are invoked with no lock held.
        WatchdogCallback callback;
        {
            std::lock_guard<std::mutex> lock(callback_mutex);
            callback = watchdog_callback;
        }
        for (const Candidate& candidate : candidates) {
            const auto last = last_emit_s.find(candidate.key);
            const bool due = last == last_emit_s.end() ||
                             elapsed - last->second >= limits.alert_interval_s;
            if (!due) {
                continue;
            }
            last_emit_s[candidate.key] = elapsed;
            {
                std::lock_guard<std::mutex> lock(alert_mutex);
                ++alert_count;
            }
            if (callback) {
                callback(candidate.key + ": " + candidate.message);
            }
        }

        tick_prev_frames = data.frames;
        tick_prev_pairs = data.pairs_ok;
        tick_prev_failed = data.pairs_failed;
        tick_prev_ns = now_ns;
    }

    // -- CSV ---------------------------------------------------------------
    void startCsvTicker() {
        std::lock_guard<std::mutex> lock(csv_mutex);
        if (csv_running) {
            return;
        }
        csv_running = true;
        csv_thread = std::thread([this] { csvLoop(); });
    }

    void stopCsvTicker() {
        {
            std::lock_guard<std::mutex> lock(csv_mutex);
            if (!csv_running) {
                return;
            }
            csv_running = false;
        }
        csv_cv.notify_all();
        if (csv_thread.joinable()) {
            csv_thread.join();
        }
    }

    void csvLoop() {
        std::unique_lock<std::mutex> lock(csv_mutex);
        auto next = std::chrono::steady_clock::now() + std::chrono::seconds(1);
        while (csv_running) {
            if (csv_cv.wait_until(lock, next, [this] { return !csv_running; })) {
                break;
            }
            lock.unlock();
            writeCsvRow();
            lock.lock();
            next += std::chrono::seconds(1);
            const auto now = std::chrono::steady_clock::now();
            if (next < now) {
                // Process was stalled; do not emit a burst of catch-up rows.
                next = now + std::chrono::seconds(1);
            }
        }
    }

    static std::string csvCell(double value, int precision) {
        if (std::isnan(value)) {
            return std::string();
        }
        std::ostringstream out;
        out << std::fixed << std::setprecision(precision) << value;
        return out.str();
    }

    void writeCsvRow() {
        const StatsSnapshot snap = makeSnapshot();
        const Gathered data = gather();
        const SystemInfo sys = systemInfo();
        std::ostringstream row;
        row << localTimestamp(true) << ',' << csvCell(snap.elapsed_s, 3) << ','
            << csvCell(snap.fps, 3) << ',' << snap.frames << ',' << snap.pairs_ok << ','
            << snap.pairs_failed << ',' << snap.timeouts << ',' << snap.dropped_display << ','
            << data.source_dropped << ',' << csvCell(snap.skew_ms.p50, 3) << ','
            << csvCell(snap.skew_ms.p95, 3) << ',' << csvCell(snap.stitch_ms.p50, 3) << ','
            << csvCell(snap.stitch_ms.p95, 3) << ',' << csvCell(snap.display_ms.p50, 3) << ','
            << csvCell(snap.display_ms.p95, 3) << ',' << csvCell(snap.end_to_end_ms.p50, 3) << ','
            << csvCell(snap.end_to_end_ms.p95, 3) << ',' << snap.camera_frames[0] << ','
            << snap.camera_frames[1] << ',' << snap.camera_frames[2] << ','
            << snap.camera_frames[3] << ',' << data.display_drops_1s << ','
            << csvCell(sys.cpu_temp_c, 2) << ',' << csvCell(sys.gpu_temp_c, 2) << ','
            << csvCell(sys.gpu_load_pct, 1) << '\n';

        std::lock_guard<std::mutex> lock(csv_mutex);
        if (!csv.is_open()) {
            return;
        }
        maybeRotateLocked();
        csv << row.str();
        csv.flush();
        ++csv_rows;
    }

    void maybeRotateLocked() {
        if (rotate == CsvRotate::Off || csv_path.empty()) {
            return;
        }
        const bool hour_changed =
            rotate == CsvRotate::Hour && !csv_last_hour.empty() &&
            localTimestamp(false) != csv_last_hour;
        bool size_exceeded = false;
        if (rotate == CsvRotate::Size) {
            const auto position = csv.tellp();
            size_exceeded = position >= static_cast<std::streampos>(limits.csv_max_bytes);
        }
        if (!hour_changed && !size_exceeded) {
            return;
        }
        rotateFileLocked();
    }

    void rotateFileLocked() {
        // Best effort: rename the current file to <stem>.<stamp>[-N]<ext> and
        // start a fresh one with a header. A failed rename never loses data.
        csv.flush();
        csv.close();
        const fs::path base(csv_path);
        const fs::path parent = base.parent_path();
        const std::string stem = base.stem().string();
        const std::string ext = base.extension().string();
        std::string target;
        for (int attempt = 0; attempt < 100; ++attempt) {
            std::ostringstream name;
            name << stem << "." << localTimestamp(false);
            if (csv_rotate_index++ > 0 || attempt > 0) {
                name << "-" << attempt;
            }
            name << ext;
            target = (parent / name.str()).string();
            std::error_code ec;
            if (!fs::exists(target, ec)) {
                break;
            }
        }
        std::error_code ec;
        fs::rename(csv_path, target, ec);
        if (ec) {
            // Could not rotate; keep appending to the original file.
            csv.open(csv_path, std::ios::out | std::ios::app);
            if (csv.is_open()) {
                csv.flush();
            }
            return;
        }
        csv.open(csv_path, std::ios::out | std::ios::app);
        if (csv.is_open()) {
            writeHeaderLocked();
            csv.flush();
        }
        csv_last_hour = localTimestamp(false);
    }

    static const char* header() {
        return "timestamp,elapsed_s,fps,frames,pairs_ok,pairs_failed,timeouts,dropped,"
               "source_dropped,skew_p50_ms,skew_p95_ms,stitch_p50_ms,stitch_p95_ms,"
               "display_p50_ms,display_p95_ms,e2e_p50_ms,e2e_p95_ms,cam_frames_0,cam_frames_1,"
               "cam_frames_2,cam_frames_3,queue,cpu_temp_c,gpu_temp_c,gpu_load_pct\n";
    }

    void writeHeaderLocked() { csv << header(); }

    // -- public API glue ---------------------------------------------------
    void stopServer() {
        if (server) {
            server->stop();
            server.reset();
        }
    }
};

// ---------------------------------------------------------------------------
// Stats public API.
// ---------------------------------------------------------------------------
Stats::Stats() : impl_(std::make_unique<Impl>()) { impl_->init(Config{}); }
Stats::Stats(const Config& config) : impl_(std::make_unique<Impl>()) { impl_->init(config); }
Stats::Stats(Stats&&) noexcept = default;
Stats& Stats::operator=(Stats&&) noexcept = default;
Stats::~Stats() = default;

void Stats::recordFrame(const FrameRecord& record) {
    if (!impl_) {
        return;
    }
    impl_->record(record);
}

void Stats::recordTimeout() {
    if (!impl_) {
        return;
    }
    impl_->timeout();
}

void Stats::recordPairFailed() {
    if (!impl_) {
        return;
    }
    impl_->pairFailed();
}

void Stats::recordCameraFrame(int camera) {
    if (!impl_) {
        return;
    }
    impl_->cameraFrame(camera);
}

StatsSnapshot Stats::snapshot() const {
    if (!impl_) {
        return StatsSnapshot{};
    }
    return impl_->makeSnapshot();
}

std::string Stats::snapshotJson() const {
    if (!impl_) {
        return "{}";
    }
    return impl_->makeJson();
}

bool Stats::openCsv(const std::string& path, std::string* error) {
    if (!impl_) {
        setError(error, "Stats: object was moved from");
        return false;
    }
    if (path.empty()) {
        setError(error, "Stats: csv path is empty");
        return false;
    }
    if (!impl_->config.enabled) {
        setError(error, "Stats: stats are disabled (stats.enabled=false)");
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

    // Stop a previous ticker before touching the stream.
    impl_->stopCsvTicker();

    {
        std::lock_guard<std::mutex> lock(impl_->csv_mutex);
        if (impl_->csv.is_open()) {
            impl_->csv.flush();
            impl_->csv.close();
        }
        impl_->csv.open(path, std::ios::out | std::ios::app);
        if (!impl_->csv.is_open()) {
            setError(error, "Stats: cannot open " + path);
            return false;
        }
        impl_->csv_path = path;
        impl_->csv_rows = 0;
        impl_->csv_last_hour = localTimestamp(false);
        impl_->csv_rotate_index = 0;
        std::error_code size_ec;
        const bool empty = fs::file_size(path, size_ec) == 0 || size_ec;
        if (empty) {
            impl_->writeHeaderLocked();
            impl_->csv.flush();
        }
        impl_->csv_open = true;
    }
    // startCsvTicker() takes csv_mutex itself: never call it while holding it.
    impl_->startCsvTicker();
    setError(error, "");
    return true;
}

void Stats::closeCsv() {
    if (!impl_) {
        return;
    }
    impl_->stopCsvTicker();
    std::lock_guard<std::mutex> lock(impl_->csv_mutex);
    if (impl_->csv.is_open()) {
        impl_->csv.flush();
        impl_->csv.close();
    }
    impl_->csv_open = false;
}

bool Stats::csvOpen() const {
    if (!impl_) {
        return false;
    }
    std::lock_guard<std::mutex> lock(impl_->csv_mutex);
    return impl_->csv.is_open();
}

bool Stats::startStatusServer(int port, std::string* error) {
    if (!impl_) {
        setError(error, "Stats: object was moved from");
        return false;
    }
    if (port <= 0 || port > 65535) {
        setError(error, "Stats: status port must be 1..65535, got " + std::to_string(port));
        return false;
    }
    impl_->stopServer();
    auto server = std::make_unique<StatusServer>(
        port, [impl = impl_.get()]() { return impl->makeJson(); });
    std::string start_error;
    if (!server->start(&start_error)) {
        setError(error, start_error);
        return false;
    }
    impl_->server = std::move(server);
    setError(error, "");
    return true;
}

void Stats::stopStatusServer() {
    if (!impl_) {
        return;
    }
    impl_->stopServer();
}

void Stats::setWatchdogCallback(WatchdogCallback callback) {
    if (!impl_) {
        return;
    }
    std::lock_guard<std::mutex> lock(impl_->callback_mutex);
    impl_->watchdog_callback = std::move(callback);
}

void Stats::setRestartCallback(RestartCallback callback) {
    if (!impl_) {
        return;
    }
    std::lock_guard<std::mutex> lock(impl_->callback_mutex);
    impl_->restart_callback = std::move(callback);
}

void Stats::reportWatchdog(const std::string& reason) {
    if (!impl_) {
        return;
    }
    WatchdogCallback callback;
    {
        std::lock_guard<std::mutex> lock(impl_->callback_mutex);
        callback = impl_->watchdog_callback;
    }
    {
        std::lock_guard<std::mutex> lock(impl_->alert_mutex);
        ++impl_->alert_count;
    }
    if (callback) {
        callback(reason);
    }
}

}  // namespace hikquad::live
