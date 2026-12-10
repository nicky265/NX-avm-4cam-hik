// MjpegSink: headless browser-visible MJPEG over a built-in HTTP server.
//
// Design (dir04, see docs/DESIGN_04_DISPLAY.md):
//   push()            non-blocking, queue depth 1, latest-wins (old frame dropped)
//   encoder thread     cv::imencode(".jpg", q80); publishes one shared JPEG
//   HTTP thread        /            embedded page (no CDN)
//                      /stream      multipart/x-mixed-replace
//                      /status      JSON (fps / latency / drops / queue / clients)
//                      /snapshot.jpg
//                      /cam/<i>     per-camera preview (multipart, i=0..3)
//                      /cam/<i>.jpg per-camera still
//   client threads     fan out the single encoded JPEG, so encoding cost does not
//                      scale with the number of viewers; slow viewers just skip
//                      frames instead of back-pressuring the encoder.
//
// Each multipart part carries X-Frame-Seq and X-Frame-Ts (Unix epoch ns at push,
// i.e. the moment the panorama entered the sink). tools/display_probe.py computes
// recv_ts - X-Frame-Ts, which covers encode wait + encode + socket + client read.
//
// POSIX sockets only; no third-party HTTP library. SIGPIPE is ignored and every
// send uses MSG_NOSIGNAL, so a vanished browser never kills the pipeline.
#include "hikquad/live/display.hpp"

#include <arpa/inet.h>
#include <cerrno>
#include <pthread.h>
#include <sys/time.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "hikquad/live/display_web_page.hpp"
#include "hikquad/live/jpeg_encoder.hpp"

namespace hikquad::live {
namespace {

using Clock = std::chrono::steady_clock;

constexpr std::size_t kSampleWindow = 300;
constexpr int kMaxClients = 16;
constexpr int kMaxCameraSlots = 4;
constexpr int kListenBacklog = 32;
constexpr int kSendTimeoutMs = 2000;
constexpr int kRequestTimeoutMs = 5000;

std::int64_t epochNsNow() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

double elapsedMs(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void setError(std::string* error, const std::string& message) {
    if (error != nullptr) {
        *error = message;
    }
}

// Percentile with linear-free nearest-rank on a sorted copy (0.5 / 0.95 / 0.99).
double percentile(std::vector<double> values, double p) {
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    const double index = p * static_cast<double>(values.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(index));
    return values[std::min(lo, values.size() - 1)];
}

void pushSample(std::deque<double>& samples, double value) {
    samples.push_back(value);
    while (samples.size() > kSampleWindow) {
        samples.pop_front();
    }
}

/// Native camera frame -> BGR preview. Bayer is demosaiced with OpenCV; BGR
/// frames are passed through untouched (callers only read the result).
cv::Mat cameraFrameToBgr(const cv::Mat& raw, PixelFormat format) {
    cv::Mat bgr;
    switch (format) {
        case PixelFormat::BGR8:
            return raw;
        case PixelFormat::RGB8:
            cv::cvtColor(raw, bgr, cv::COLOR_RGB2BGR);
            return bgr;
        case PixelFormat::Mono8:
            cv::cvtColor(raw, bgr, cv::COLOR_GRAY2BGR);
            return bgr;
        default: {
            const int code = openCvBayerCode(format);
            if (code < 0) {
                return cv::Mat();
            }
            cv::cvtColor(raw, bgr, code);
            return bgr;
        }
    }
}

std::string jsonEscape(const std::string& text) {
    std::string out;
    out.reserve(text.size() + 8);
    for (const char c : text) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out += c;
                }
        }
    }
    return out;
}

std::string fixed2(double value) {
    std::ostringstream out;
    out.setf(std::ios::fixed);
    out.precision(2);
    out << value;
    return out.str();
}

void setName(const char* name) {
#if defined(__linux__)
    pthread_setname_np(pthread_self(), name);
#endif
}

bool sendAll(int fd, const void* data, std::size_t size) {
    const char* cursor = static_cast<const char*>(data);
    std::size_t left = size;
    while (left > 0) {
        const ssize_t written = ::send(fd, cursor, left, MSG_NOSIGNAL);
        if (written > 0) {
            cursor += written;
            left -= static_cast<std::size_t>(written);
            continue;
        }
        if (written < 0 && (errno == EINTR)) {
            continue;
        }
        return false;  // EAGAIN (SO_SNDTIMEO) or peer closed
    }
    return true;
}

bool sendText(int fd, const std::string& text) {
    return sendAll(fd, text.data(), text.size());
}

struct HttpResponse {
    int code = 200;
    const char* reason = "OK";
    const char* content_type = "text/plain; charset=utf-8";
    std::string body;
    bool cache = false;
};

bool sendHttpResponse(int fd, const HttpResponse& response) {
    std::ostringstream head;
    head << "HTTP/1.1 " << response.code << ' ' << response.reason << "\r\n";
    head << "Content-Type: " << response.content_type << "\r\n";
    head << "Content-Length: " << response.body.size() << "\r\n";
    head << "Access-Control-Allow-Origin: *\r\n";
    head << "X-Content-Type-Options: nosniff\r\n";
    head << (response.cache ? "Cache-Control: no-store\r\n"
                            : "Cache-Control: no-cache, no-store, must-revalidate\r\n");
    head << "Connection: close\r\n\r\n";
    return sendText(fd, head.str()) && sendText(fd, response.body);
}

struct HttpRequest {
    std::string method;
    std::string path;   // query string stripped
    std::string raw;    // original target, for logging
};

// Reads until the end of the request headers. Returns false on timeout/close.
bool readRequest(int fd, HttpRequest* request) {
    std::string buffer;
    buffer.reserve(1024);
    char chunk[1024];
    const auto deadline = Clock::now() + std::chrono::milliseconds(kRequestTimeoutMs);
    while (buffer.find("\r\n\r\n") == std::string::npos) {
        const auto now = Clock::now();
        if (now >= deadline) {
            return false;
        }
        const int wait_ms = static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
        pollfd pfd{fd, POLLIN, 0};
        const int ready = ::poll(&pfd, 1, wait_ms);
        if (ready <= 0) {
            return false;
        }
        const ssize_t got = ::recv(fd, chunk, sizeof(chunk), 0);
        if (got <= 0) {
            return false;
        }
        buffer.append(chunk, static_cast<std::size_t>(got));
        if (buffer.size() > 16384) {
            return false;
        }
    }
    const std::size_t line_end = buffer.find("\r\n");
    if (line_end == std::string::npos) {
        return false;
    }
    std::istringstream first(buffer.substr(0, line_end));
    std::string version;
    std::string target;
    first >> request->method >> target >> version;
    if (request->method.empty() || target.empty()) {
        return false;
    }
    request->raw = target;
    const std::size_t query = target.find('?');
    request->path = query == std::string::npos ? target : target.substr(0, query);
    return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// MjpegSink
// ---------------------------------------------------------------------------
struct MjpegSink::Impl {
    // --- configuration / lifecycle ---
    DisplaySinkConfig config;
    std::atomic<bool> running{false};
    std::atomic<bool> stopping{false};
    std::atomic<bool> started{false};
    Clock::time_point start_time{};
    int listen_fd = -1;
    int bound_port = 0;

    // --- public push-side stats (guarded by stats_mutex) ---
    mutable std::mutex stats_mutex;
    DisplaySinkStats stats;
    std::string last_error;

    // --- frame queue (depth 1, latest wins) ---
    mutable std::mutex frame_mutex;
    std::condition_variable frame_cv;
    cv::Mat pending_frame;
    std::uint64_t pending_seq = 0;
    std::int64_t pending_ts_ns = 0;

    // --- encoded JPEG broadcast (single encode, many clients) ---
    mutable std::mutex jpeg_mutex;
    std::condition_variable jpeg_cv;
    std::shared_ptr<const std::vector<unsigned char>> latest_jpeg;
    std::uint64_t latest_seq = 0;
    std::int64_t latest_ts_ns = 0;
    double latest_encode_ms = 0.0;

    // --- timing samples (guarded by sample_mutex) ---
    mutable std::mutex sample_mutex;
    std::deque<double> encode_ms_samples;
    std::deque<double> ingest_latency_samples;
    std::deque<Clock::time_point> encode_times;
    std::uint64_t frames_encoded = 0;

    // --- HTTP-side counters ---
    std::atomic<std::uint64_t> http_requests{0};
    std::atomic<std::uint64_t> stream_frames_sent{0};
    std::atomic<std::uint64_t> stream_bytes_sent{0};
    std::atomic<std::uint64_t> encoder_errors{0};
    std::atomic<std::uint64_t> jpeg_fallbacks{0};  // nvjpeg -> opencv switches
    std::atomic<int> encoder_kind{1};              // 0 = opencv, 1 = nvjpeg
    std::string encoder_init_warning;
    std::atomic<int> clients{0};
    std::atomic<int> consecutive_errors{0};

    // --- per-camera previews (GET /cam/<i>) ------------------------------
    // One latest-wins slot per camera. pushCamera() stores a private clone of
    // the native frame; the camera thread demosaices/downscales/JPEG-encodes it
    // at <= camera_stream_fps and only while that camera has HTTP clients.
    struct CameraSlot {
        mutable std::mutex mutex;
        cv::Mat raw;
        PixelFormat format = PixelFormat::Unknown;
        std::uint64_t seq = 0;
        std::int64_t ts_ns = 0;
        bool fresh = false;
        std::shared_ptr<const std::vector<unsigned char>> jpeg;
        std::uint64_t jpeg_seq = 0;
        std::int64_t jpeg_ts_ns = 0;
        double jpeg_encode_ms = 0.0;
        std::condition_variable cv;
        std::atomic<int> clients{0};
    };
    std::array<std::unique_ptr<CameraSlot>, kMaxCameraSlots> camera_slots;
    std::thread camera_thread;
    std::atomic<std::uint64_t> camera_frames_pushed{0};
    std::atomic<std::uint64_t> camera_frames_encoded{0};
    std::atomic<std::uint64_t> camera_stream_frames_sent{0};
    std::mutex camera_wake_mutex;
    std::condition_variable camera_wake_cv;

    // Owned by the encoder thread once start() returns; only that thread
    // replaces it, so encode() needs no lock. statusJson reads the atomic kind.
    std::unique_ptr<JpegEncoder> encoder;

    std::thread encoder_thread;
    std::thread accept_thread;

    struct Client {
        int fd = -1;
        std::thread thread;
        std::atomic<bool> done{false};
    };
    std::mutex clients_mutex;
    std::vector<std::unique_ptr<Client>> client_list;

    // --- encoder ---------------------------------------------------------
    void encoderLoop() {
        setName("mjpeg-encode");
        bool logged_failure = false;
        for (;;) {
            cv::Mat frame;
            std::uint64_t seq = 0;
            std::int64_t ts_ns = 0;
            {
                std::unique_lock<std::mutex> lock(frame_mutex);
                frame_cv.wait(lock, [this] {
                    return stopping.load() || !pending_frame.empty();
                });
                if (stopping.load() && pending_frame.empty()) {
                    return;
                }
                frame = pending_frame;
                pending_frame.release();
                seq = pending_seq;
                ts_ns = pending_ts_ns;
            }
            if (frame.empty()) {
                continue;
            }

            const auto encode_begin = Clock::now();
            std::vector<unsigned char> jpeg;
            std::string encode_error;
            bool ok = encoder != nullptr && encoder->encode(frame, &jpeg, &encode_error);
            if (!ok && encoder_kind.load() == 1 && encoder != nullptr) {
                // A configured nvJPEG backend that fails at runtime (e.g. CUDA
                // OOM) must not kill the stream: switch to OpenCV once, loudly,
                // and keep the same quality/subsampling contract.
                std::fprintf(stderr,
                             "[mjpeg] WARN nvJPEG encode failed (%s); switching to OpenCV\n",
                             encode_error.empty() ? "unknown error" : encode_error.c_str());
                JpegEncoderConfig fallback;
                fallback.backend = "opencv";
                fallback.subsampling = config.jpeg_subsampling;
                fallback.quality = config.jpeg_quality;
                encoder = JpegEncoder::create(fallback, nullptr);
                encoder_kind.store(0);
                jpeg_fallbacks.fetch_add(1);
                encode_error.clear();
                ok = encoder != nullptr && encoder->encode(frame, &jpeg, &encode_error);
            }
            try {
                if (!ok) {
                    throw std::runtime_error(encode_error.empty() ? "JPEG encode failed"
                                                                  : encode_error);
                }
            } catch (const std::exception& error) {
                encoder_errors.fetch_add(1);
                consecutive_errors.fetch_add(1);
                lastError(std::string("MjpegSink: JPEG encode failed: ") + error.what());
                if (!logged_failure) {
                    std::fprintf(stderr,
                                 "[mjpeg] encode failed (%s); encoder recovers on next frame\n",
                                 error.what());
                    logged_failure = true;
                }
                // Back off briefly so a persistent fault cannot spin a core, then
                // carry on: the encoder is stateless, so recovery = next frame.
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                continue;
            }
            logged_failure = false;
            consecutive_errors.store(0);
            const double encode_ms = elapsedMs(encode_begin);
            const auto encoded_at = Clock::now();

            {
                std::lock_guard<std::mutex> lock(jpeg_mutex);
                latest_jpeg = std::make_shared<const std::vector<unsigned char>>(std::move(jpeg));
                latest_seq = seq;
                latest_ts_ns = ts_ns;
                latest_encode_ms = encode_ms;
            }
            {
                std::lock_guard<std::mutex> lock(sample_mutex);
                frames_encoded++;
                pushSample(encode_ms_samples, encode_ms);
                if (ts_ns > 0) {
                    const double ingest_ms =
                        static_cast<double>(epochNsNow() - ts_ns) / 1e6;
                    pushSample(ingest_latency_samples, std::max(0.0, ingest_ms));
                }
                encode_times.push_back(encoded_at);
                const auto cutoff = encoded_at - std::chrono::seconds(2);
                while (!encode_times.empty() && encode_times.front() < cutoff) {
                    encode_times.pop_front();
                }
            }
            {
                std::lock_guard<std::mutex> lock(stats_mutex);
                stats.frames_written++;
            }
            jpeg_cv.notify_all();
            if (config.verbose && (seq % 20 == 0)) {
                std::fprintf(stderr, "[mjpeg] seq=%llu encode=%.2fms q=%d backend=%s\n",
                             static_cast<unsigned long long>(seq), encode_ms,
                             config.jpeg_quality,
                             encoder != nullptr ? encoder->name() : "none");
            }
        }
    }

    int cameraClients() const {
        int total = 0;
        for (int i = 0; i < kMaxCameraSlots; ++i) {
            if (camera_slots[i]) {
                total += camera_slots[i]->clients.load();
            }
        }
        return total;
    }

    void pushCameraSlot(int index, const cv::Mat& raw, PixelFormat format) {
        if (index < 0 || index >= kMaxCameraSlots || !camera_slots[index]) {
            return;
        }
        if (!running.load() || raw.empty()) {
            return;
        }
        cv::Mat snapshot = raw.clone();
        if (snapshot.empty()) {
            return;
        }
        CameraSlot& slot = *camera_slots[index];
        {
            std::lock_guard<std::mutex> lock(slot.mutex);
            slot.raw = std::move(snapshot);
            slot.format = format;
            ++slot.seq;
            slot.ts_ns = epochNsNow();
            slot.fresh = true;
        }
        camera_frames_pushed.fetch_add(1);
        camera_wake_cv.notify_all();
    }

    void cameraLoop() {
        setName("mjpeg-cams");
        const int fps = std::clamp(config.camera_stream_fps <= 0 ? 5 : config.camera_stream_fps, 1,
                                   30);
        const auto period = std::chrono::milliseconds(1000 / fps);
        for (;;) {
            if (stopping.load()) {
                return;
            }
            if (cameraClients() == 0) {
                std::unique_lock<std::mutex> lock(camera_wake_mutex);
                camera_wake_cv.wait_for(lock, std::chrono::milliseconds(200), [this] {
                    return stopping.load() || cameraClients() > 0;
                });
                continue;
            }
            const auto round_begin = Clock::now();
            for (int i = 0; i < kMaxCameraSlots; ++i) {
                CameraSlot& slot = *camera_slots[i];
                if (slot.clients.load() == 0) {
                    continue;
                }
                bool fresh = false;
                {
                    std::lock_guard<std::mutex> lock(slot.mutex);
                    fresh = slot.fresh;
                    slot.fresh = false;
                }
                if (!fresh) {
                    continue;
                }
                cv::Mat raw;
                PixelFormat format = PixelFormat::Unknown;
                std::uint64_t seq = 0;
                std::int64_t ts_ns = 0;
                {
                    std::lock_guard<std::mutex> lock(slot.mutex);
                    raw = slot.raw;
                    format = slot.format;
                    seq = slot.seq;
                    ts_ns = slot.ts_ns;
                }
                if (raw.empty()) {
                    continue;
                }
                cv::Mat bgr = cameraFrameToBgr(raw, format);
                if (bgr.empty()) {
                    continue;
                }
                const int max_width = config.camera_stream_max_width;
                if (max_width > 0 && bgr.cols > max_width) {
                    const double scale = static_cast<double>(max_width) / bgr.cols;
                    cv::resize(bgr, bgr, cv::Size(), scale, scale, cv::INTER_AREA);
                }
                std::vector<unsigned char> jpeg;
                const int quality =
                    std::clamp(config.camera_stream_quality <= 0 ? 75 : config.camera_stream_quality,
                               1, 100);
                const auto encode_begin = Clock::now();
                try {
                    const std::vector<int> params{cv::IMWRITE_JPEG_QUALITY, quality};
                    if (!cv::imencode(".jpg", bgr, jpeg, params) || jpeg.empty()) {
                        continue;
                    }
                } catch (const std::exception&) {
                    continue;
                }
                const double encode_ms = elapsedMs(encode_begin);
                {
                    std::lock_guard<std::mutex> lock(slot.mutex);
                    slot.jpeg = std::make_shared<const std::vector<unsigned char>>(std::move(jpeg));
                    slot.jpeg_seq = seq;
                    slot.jpeg_ts_ns = ts_ns;
                    slot.jpeg_encode_ms = encode_ms;
                }
                slot.cv.notify_all();
                camera_frames_encoded.fetch_add(1);
            }
            const auto spent = Clock::now() - round_begin;
            if (spent < period) {
                std::unique_lock<std::mutex> lock(camera_wake_mutex);
                camera_wake_cv.wait_for(lock, std::chrono::duration_cast<std::chrono::milliseconds>(
                                                  period - spent),
                                        [this] { return stopping.load(); });
            }
        }
    }

    void lastError(const std::string& message) {
        std::lock_guard<std::mutex> lock(stats_mutex);
        if (last_error.empty()) {
            last_error = message;
        }
    }

    // --- HTTP ------------------------------------------------------------
    std::string statusJson() const {
        DisplaySinkStats snapshot;
        {
            std::lock_guard<std::mutex> lock(stats_mutex);
            snapshot = stats;
        }
        std::vector<double> encode_ms;
        std::vector<double> ingest_ms;
        std::uint64_t encoded = 0;
        double fps = 0.0;
        {
            std::lock_guard<std::mutex> lock(sample_mutex);
            encode_ms.assign(encode_ms_samples.begin(), encode_ms_samples.end());
            ingest_ms.assign(ingest_latency_samples.begin(), ingest_latency_samples.end());
            encoded = frames_encoded;
            if (encode_times.size() >= 2) {
                // Ring holds the last <=2 s of encode completions: a moving average.
                const double seconds =
                    std::chrono::duration<double>(encode_times.back() - encode_times.front())
                        .count();
                if (seconds > 0.0) {
                    fps = static_cast<double>(encode_times.size() - 1) / seconds;
                }
            }
        }
        int queue_depth = 0;
        {
            std::lock_guard<std::mutex> lock(frame_mutex);
            queue_depth = pending_frame.empty() ? 0 : 1;
        }
        const double uptime_s =
            started.load()
                ? std::chrono::duration<double>(Clock::now() - start_time).count()
                : 0.0;
        double last_encode_ms = 0.0;
        {
            std::lock_guard<std::mutex> lock(jpeg_mutex);
            last_encode_ms = latest_encode_ms;
        }
        std::string error;
        {
            std::lock_guard<std::mutex> lock(stats_mutex);
            error = last_error;
        }
        std::ostringstream json;
        json << "{\"backend\":\"mjpeg\""
             << ",\"width\":" << config.width
             << ",\"height\":" << config.height
             << ",\"jpeg_quality\":" << config.jpeg_quality
             << ",\"jpeg_backend\":\""
             << (encoder_kind.load() == 1 ? "nvjpeg" : "opencv") << "\""
             << ",\"jpeg_backend_configured\":\"" << jsonEscape(config.jpeg_backend) << "\""
             << ",\"jpeg_subsampling\":\"" << jsonEscape(config.jpeg_subsampling) << "\""
             << ",\"jpeg_fallbacks\":" << jpeg_fallbacks.load()
             << ",\"jpeg_init_warning\":\"" << jsonEscape(encoder_init_warning) << "\""
             << ",\"port\":" << bound_port
             << ",\"uptime_s\":" << fixed2(uptime_s)
             << ",\"frames_pushed\":" << snapshot.frames_pushed
             << ",\"frames_encoded\":" << encoded
             << ",\"frames_written\":" << snapshot.frames_written
             << ",\"frames_dropped\":" << snapshot.frames_dropped
             << ",\"encoder_errors\":" << encoder_errors.load()
             << ",\"encode_fps\":" << fixed2(fps)
             << ",\"encode_ms\":{\"p50\":" << fixed2(percentile(encode_ms, 0.5))
             << ",\"p95\":" << fixed2(percentile(encode_ms, 0.95))
             << ",\"p99\":" << fixed2(percentile(encode_ms, 0.99))
             << ",\"last\":" << fixed2(last_encode_ms) << "}"
             << ",\"ingest_to_encoded_ms\":{\"p50\":"
             << fixed2(percentile(ingest_ms, 0.5))
             << ",\"p95\":" << fixed2(percentile(ingest_ms, 0.95)) << "}"
             << ",\"queue_depth\":" << queue_depth
             << ",\"max_queue_depth\":" << 1
             << ",\"clients\":" << clients.load()
             << ",\"max_clients\":" << kMaxClients
             << ",\"stream_frames_sent\":" << stream_frames_sent.load()
             << ",\"stream_bytes_sent\":" << stream_bytes_sent.load()
             << ",\"camera_frames_pushed\":" << camera_frames_pushed.load()
             << ",\"camera_frames_encoded\":" << camera_frames_encoded.load()
             << ",\"camera_clients\":[";
        for (int i = 0; i < kMaxCameraSlots; ++i) {
            json << (i == 0 ? "" : ",") << (camera_slots[i] ? camera_slots[i]->clients.load() : 0);
        }
        json << "],\"camera_stream_frames_sent\":" << camera_stream_frames_sent.load()
             << ",\"http_requests\":" << http_requests.load()
             << ",\"last_error\":\"" << jsonEscape(error) << "\""
             << "}";
        return json.str();
    }

    bool serveIndex(int fd) {
        HttpResponse response;
        response.content_type = "text/html; charset=utf-8";
        response.body = kMjpegIndexHtml;
        return sendHttpResponse(fd, response);
    }

    bool serveStatus(int fd) {
        HttpResponse response;
        response.content_type = "application/json";
        response.body = statusJson();
        return sendHttpResponse(fd, response);
    }

    bool serveSnapshot(int fd) {
        std::shared_ptr<const std::vector<unsigned char>> jpeg;
        {
            std::unique_lock<std::mutex> lock(jpeg_mutex);
            jpeg_cv.wait_for(lock, std::chrono::milliseconds(1500),
                             [this] { return latest_jpeg != nullptr || stopping.load(); });
            jpeg = latest_jpeg;
        }
        if (!jpeg || jpeg->empty()) {
            HttpResponse response;
            response.code = 503;
            response.reason = "Service Unavailable";
            response.content_type = "application/json";
            response.body = "{\"error\":\"no frame encoded yet\"}";
            return sendHttpResponse(fd, response);
        }
        std::ostringstream head;
        head << "HTTP/1.1 200 OK\r\n"
             << "Content-Type: image/jpeg\r\n"
             << "Content-Length: " << jpeg->size() << "\r\n"
             << "Access-Control-Allow-Origin: *\r\n"
             << "Cache-Control: no-store\r\n"
             << "Connection: close\r\n\r\n";
        return sendText(fd, head.str()) &&
               sendAll(fd, jpeg->data(), jpeg->size());
    }

    bool serveStream(int fd) {
        static const char* kHead =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: multipart/x-mixed-replace; boundary=frame\r\n"
            "Cache-Control: no-cache, no-store, must-revalidate\r\n"
            "Pragma: no-cache\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "X-Accel-Buffering: no\r\n"
            "Connection: close\r\n\r\n";
        if (!sendText(fd, kHead)) {
            return false;
        }
        std::uint64_t last_seq = 0;
        for (;;) {
            std::shared_ptr<const std::vector<unsigned char>> jpeg;
            std::uint64_t seq = 0;
            std::int64_t ts_ns = 0;
            double encode_ms = 0.0;
            {
                std::unique_lock<std::mutex> lock(jpeg_mutex);
                jpeg_cv.wait_for(lock, std::chrono::milliseconds(500), [this, &last_seq] {
                    return stopping.load() || (latest_jpeg != nullptr && latest_seq != last_seq);
                });
                if (stopping.load()) {
                    return true;
                }
                if (!latest_jpeg || latest_seq == last_seq) {
                    continue;  // idle, or stream was torn down
                }
                jpeg = latest_jpeg;
                seq = latest_seq;
                ts_ns = latest_ts_ns;
                encode_ms = latest_encode_ms;
                last_seq = seq;
            }
            std::ostringstream part;
            part << "--frame\r\n"
                 << "Content-Type: image/jpeg\r\n"
                 << "Content-Length: " << jpeg->size() << "\r\n"
                 << "X-Frame-Seq: " << seq << "\r\n"
                 << "X-Frame-Ts: " << ts_ns << "\r\n"
                 << "X-Frame-Encode-Ms: " << fixed2(encode_ms) << "\r\n"
                 << "\r\n";
            const std::string header = part.str();
            if (!sendText(fd, header) || !sendAll(fd, jpeg->data(), jpeg->size()) ||
                !sendText(fd, "\r\n")) {
                return true;  // client went away; not an error for the pipeline
            }
            stream_frames_sent.fetch_add(1);
            stream_bytes_sent.fetch_add(header.size() + jpeg->size() + 2);
        }
    }

    bool serveCameraSnapshot(int fd, int index) {
        CameraSlot& slot = *camera_slots[index];
        std::shared_ptr<const std::vector<unsigned char>> jpeg;
        {
            std::unique_lock<std::mutex> lock(slot.mutex);
            slot.cv.wait_for(lock, std::chrono::milliseconds(1500),
                             [this, &slot] { return stopping.load() || slot.jpeg != nullptr; });
            jpeg = slot.jpeg;
        }
        if (!jpeg || jpeg->empty()) {
            // No preview client has driven the encoder yet: encode one frame
            // from the latest native frame on demand.
            cv::Mat raw;
            PixelFormat format = PixelFormat::Unknown;
            {
                std::lock_guard<std::mutex> lock(slot.mutex);
                raw = slot.raw;
                format = slot.format;
            }
            cv::Mat bgr = raw.empty() ? cv::Mat() : cameraFrameToBgr(raw, format);
            if (!bgr.empty()) {
                const int max_width = config.camera_stream_max_width;
                if (max_width > 0 && bgr.cols > max_width) {
                    const double scale = static_cast<double>(max_width) / bgr.cols;
                    cv::resize(bgr, bgr, cv::Size(), scale, scale, cv::INTER_AREA);
                }
                std::vector<unsigned char> encoded;
                const int quality = std::clamp(
                    config.camera_stream_quality <= 0 ? 75 : config.camera_stream_quality, 1, 100);
                if (cv::imencode(".jpg", bgr, encoded, {cv::IMWRITE_JPEG_QUALITY, quality})) {
                    jpeg = std::make_shared<const std::vector<unsigned char>>(std::move(encoded));
                    std::lock_guard<std::mutex> lock(slot.mutex);
                    slot.jpeg = jpeg;
                }
            }
        }
        if (!jpeg || jpeg->empty()) {
            HttpResponse response;
            response.code = 503;
            response.reason = "Service Unavailable";
            response.content_type = "application/json";
            response.body = "{\"error\":\"no frame available for this camera\"}";
            return sendHttpResponse(fd, response);
        }
        std::ostringstream head;
        head << "HTTP/1.1 200 OK\r\n"
             << "Content-Type: image/jpeg\r\n"
             << "Content-Length: " << jpeg->size() << "\r\n"
             << "Access-Control-Allow-Origin: *\r\n"
             << "Cache-Control: no-store\r\n"
             << "Connection: close\r\n\r\n";
        return sendText(fd, head.str()) && sendAll(fd, jpeg->data(), jpeg->size());
    }

    bool serveCameraStream(int fd, int index) {
        CameraSlot& slot = *camera_slots[index];
        slot.clients.fetch_add(1);
        camera_wake_cv.notify_all();
        struct ClientLease {
            CameraSlot* slot;
            ~ClientLease() { slot->clients.fetch_sub(1); }
        } lease{&slot};
        static const char* kHead =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: multipart/x-mixed-replace; boundary=frame\r\n"
            "Cache-Control: no-cache, no-store, must-revalidate\r\n"
            "Pragma: no-cache\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "X-Accel-Buffering: no\r\n"
            "Connection: close\r\n\r\n";
        if (!sendText(fd, kHead)) {
            return false;
        }
        std::uint64_t last_seq = 0;
        for (;;) {
            std::shared_ptr<const std::vector<unsigned char>> jpeg;
            std::uint64_t seq = 0;
            std::int64_t ts_ns = 0;
            double encode_ms = 0.0;
            {
                std::unique_lock<std::mutex> lock(slot.mutex);
                slot.cv.wait_for(lock, std::chrono::milliseconds(500), [this, &slot, &last_seq] {
                    return stopping.load() ||
                           (slot.jpeg != nullptr && slot.jpeg_seq != last_seq);
                });
                if (stopping.load()) {
                    return true;
                }
                if (!slot.jpeg || slot.jpeg_seq == last_seq) {
                    continue;
                }
                jpeg = slot.jpeg;
                seq = slot.jpeg_seq;
                ts_ns = slot.jpeg_ts_ns;
                encode_ms = slot.jpeg_encode_ms;
                last_seq = seq;
            }
            std::ostringstream part;
            part << "--frame\r\n"
                 << "Content-Type: image/jpeg\r\n"
                 << "Content-Length: " << jpeg->size() << "\r\n"
                 << "X-Frame-Seq: " << seq << "\r\n"
                 << "X-Frame-Ts: " << ts_ns << "\r\n"
                 << "X-Frame-Encode-Ms: " << fixed2(encode_ms) << "\r\n"
                 << "X-Camera-Index: " << index << "\r\n"
                 << "\r\n";
            const std::string header = part.str();
            if (!sendText(fd, header) || !sendAll(fd, jpeg->data(), jpeg->size()) ||
                !sendText(fd, "\r\n")) {
                return true;
            }
            camera_stream_frames_sent.fetch_add(1);
        }
    }

    bool serveCamera(const std::string& path, int fd) {
        std::string rest = path.substr(5);  // after "/cam/"
        std::string first = rest;
        bool snapshot = false;
        const std::size_t dot = first.find('.');
        if (dot != std::string::npos && first.substr(dot) == ".jpg") {
            snapshot = true;
            first.resize(dot);
        }
        char* end = nullptr;
        const long index = first.empty() ? -1 : std::strtol(first.c_str(), &end, 10);
        if (first.empty() || end == nullptr || *end != '\0' || index < 0 ||
            index >= kMaxCameraSlots || !camera_slots[index]) {
            HttpResponse response;
            response.code = 404;
            response.reason = "Not Found";
            response.content_type = "application/json";
            response.body = "{\"error\":\"unknown camera\",\"path\":\"" +
                            jsonEscape(path) + "\"}";
            return sendHttpResponse(fd, response);
        }
        return snapshot ? serveCameraSnapshot(fd, static_cast<int>(index))
                        : serveCameraStream(fd, static_cast<int>(index));
    }

    void handleClient(int fd) {
        setName("mjpeg-client");
        HttpRequest request;
        if (!readRequest(fd, &request)) {
            return;
        }
        http_requests.fetch_add(1);
        bool keep = true;
        if (request.method != "GET" && request.method != "HEAD") {
            HttpResponse response;
            response.code = 405;
            response.reason = "Method Not Allowed";
            response.content_type = "application/json";
            response.body = "{\"error\":\"method not allowed\"}";
            keep = sendHttpResponse(fd, response);
        } else if (request.path == "/" || request.path == "/index.html") {
            keep = serveIndex(fd);
        } else if (request.path == "/stream") {
            keep = serveStream(fd);
        } else if (request.path == "/status") {
            keep = serveStatus(fd);
        } else if (request.path == "/snapshot.jpg" || request.path == "/snapshot") {
            keep = serveSnapshot(fd);
        } else if (request.path.rfind("/cam/", 0) == 0) {
            keep = serveCamera(request.path, fd);
        } else {
            HttpResponse response;
            response.code = 404;
            response.reason = "Not Found";
            response.content_type = "application/json";
            response.body = "{\"error\":\"not found\",\"path\":\"" +
                            jsonEscape(request.path) + "\"}";
            keep = sendHttpResponse(fd, response);
        }
        (void)keep;
    }

    void acceptLoop() {
        setName("mjpeg-http");
        const int listen = listen_fd;
        while (running.load()) {
            pollfd pfd{listen, POLLIN, 0};
            const int ready = ::poll(&pfd, 1, 200);
            if (!running.load()) {
                break;
            }
            if (ready <= 0) {
                reapClients();
                continue;
            }
            sockaddr_in address{};
            socklen_t address_len = sizeof(address);
            const int fd = ::accept(listen, reinterpret_cast<sockaddr*>(&address), &address_len);
            if (fd < 0) {
                if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) {
                    continue;
                }
                reapClients();
                continue;
            }
            if (clients.load() >= kMaxClients) {
                HttpResponse response;
                response.code = 503;
                response.reason = "Service Unavailable";
                response.content_type = "application/json";
                response.body = "{\"error\":\"too many clients\"}";
                sendHttpResponse(fd, response);
                ::close(fd);
                continue;
            }
            int one = 1;
            ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
            timeval timeout{};
            timeout.tv_sec = kSendTimeoutMs / 1000;
            timeout.tv_usec = (kSendTimeoutMs % 1000) * 1000;
            ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
            ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));

            auto client = std::make_unique<Client>();
            client->fd = fd;
            Client* raw = client.get();
            clients.fetch_add(1);
            client->thread = std::thread([this, raw] {
                handleClient(raw->fd);
                raw->done.store(true);
                ::shutdown(raw->fd, SHUT_RDWR);
            });
            {
                std::lock_guard<std::mutex> lock(clients_mutex);
                client_list.push_back(std::move(client));
            }
            reapClients();
        }
    }

    void reapClients() {
        std::vector<std::unique_ptr<Client>> finished;
        {
            std::lock_guard<std::mutex> lock(clients_mutex);
            for (auto it = client_list.begin(); it != client_list.end();) {
                if ((*it)->done.load()) {
                    finished.push_back(std::move(*it));
                    it = client_list.erase(it);
                } else {
                    ++it;
                }
            }
        }
        for (auto& client : finished) {
            if (client->thread.joinable()) {
                client->thread.join();
            }
            ::close(client->fd);
            clients.fetch_sub(1);
        }
    }

    void closeAllClients() {
        std::vector<std::unique_ptr<Client>> remaining;
        {
            std::lock_guard<std::mutex> lock(clients_mutex);
            remaining.swap(client_list);
        }
        for (auto& client : remaining) {
            ::shutdown(client->fd, SHUT_RDWR);
        }
        for (auto& client : remaining) {
            if (client->thread.joinable()) {
                client->thread.join();
            }
            ::close(client->fd);
            clients.fetch_sub(1);
        }
    }

    bool openListener(std::string* error) {
        if (config.port < 0 || config.port > 65535) {
            setError(error, "MjpegSink: invalid port " + std::to_string(config.port));
            return false;
        }
        listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd < 0) {
            setError(error, std::string("MjpegSink: socket() failed: ") + std::strerror(errno));
            return false;
        }
        int one = 1;
        ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_ANY);
        address.sin_port = htons(static_cast<std::uint16_t>(config.port));
        if (::bind(listen_fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0) {
            const std::string why = std::strerror(errno);
            ::close(listen_fd);
            listen_fd = -1;
            setError(error, "MjpegSink: bind 0.0.0.0:" + std::to_string(config.port) +
                                " failed: " + why);
            return false;
        }
        if (::listen(listen_fd, kListenBacklog) != 0) {
            const std::string why = std::strerror(errno);
            ::close(listen_fd);
            listen_fd = -1;
            setError(error, std::string("MjpegSink: listen() failed: ") + why);
            return false;
        }
        sockaddr_in bound{};
        socklen_t len = sizeof(bound);
        if (::getsockname(listen_fd, reinterpret_cast<sockaddr*>(&bound), &len) == 0) {
            bound_port = ntohs(bound.sin_port);
        } else {
            bound_port = config.port;
        }
        return true;
    }
};

MjpegSink::MjpegSink() : impl_(std::make_unique<Impl>()) {}
MjpegSink::~MjpegSink() { stop(); }
std::string MjpegSink::name() const { return "mjpeg"; }

int MjpegSink::httpPort() const { return impl_->bound_port; }

std::string MjpegSink::statusJson() const { return impl_->statusJson(); }

bool MjpegSink::start(const DisplaySinkConfig& config, std::string* error) {
    if (impl_->started.load()) {
        setError(error, "MjpegSink: already started");
        return false;
    }
    if (config.width <= 0 || config.height <= 0) {
        setError(error, "MjpegSink: invalid frame size " + std::to_string(config.width) + "x" +
                            std::to_string(config.height));
        return false;
    }
    // A vanished or resetting browser must never raise SIGPIPE at the pipeline.
    static std::once_flag sigpipe_once;
    std::call_once(sigpipe_once, [] { ::signal(SIGPIPE, SIG_IGN); });

    impl_->config = config;
    if (impl_->config.jpeg_quality <= 0 || impl_->config.jpeg_quality > 100) {
        impl_->config.jpeg_quality = 80;
    }
    {
        JpegEncoderConfig encoder_config;
        encoder_config.backend = impl_->config.jpeg_backend;
        encoder_config.subsampling = impl_->config.jpeg_subsampling;
        encoder_config.quality = impl_->config.jpeg_quality;
        std::string warn;
        impl_->encoder = JpegEncoder::create(encoder_config, &warn);
        impl_->encoder_init_warning = warn;
        impl_->encoder_kind.store(impl_->encoder->name()[0] == 'n' ? 1 : 0);
        if (!warn.empty()) {
            std::fprintf(stderr, "[mjpeg] WARN %s\n", warn.c_str());
        }
        if (impl_->config.verbose) {
            std::fprintf(stderr,
                         "[mjpeg] jpeg backend=%s subsampling=%s quality=%d\n",
                         impl_->encoder->name(), impl_->config.jpeg_subsampling.c_str(),
                         impl_->config.jpeg_quality);
        }
    }
    impl_->stats = DisplaySinkStats{};
    impl_->last_error.clear();
    impl_->latest_jpeg.reset();
    impl_->latest_seq = 0;
    impl_->latest_ts_ns = 0;
    impl_->latest_encode_ms = 0.0;
    impl_->pending_frame.release();
    impl_->encoder_errors.store(0);
    impl_->consecutive_errors.store(0);
    impl_->jpeg_fallbacks.store(0);
    impl_->http_requests.store(0);
    impl_->stream_frames_sent.store(0);
    impl_->stream_bytes_sent.store(0);
    impl_->clients.store(0);
    {
        std::lock_guard<std::mutex> lock(impl_->sample_mutex);
        impl_->encode_ms_samples.clear();
        impl_->ingest_latency_samples.clear();
        impl_->encode_times.clear();
        impl_->frames_encoded = 0;
    }
    {
        std::lock_guard<std::mutex> lock(impl_->clients_mutex);
        impl_->client_list.clear();
    }

    if (!impl_->openListener(error)) {
        return false;
    }

    impl_->stopping.store(false);
    impl_->running.store(true);
    impl_->started.store(true);
    impl_->start_time = Clock::now();
    for (int i = 0; i < kMaxCameraSlots; ++i) {
        if (!impl_->camera_slots[i]) {
            impl_->camera_slots[i] = std::make_unique<MjpegSink::Impl::CameraSlot>();
        }
        impl_->camera_slots[i]->clients.store(0);
        impl_->camera_slots[i]->seq = 0;
        impl_->camera_slots[i]->fresh = false;
        impl_->camera_slots[i]->jpeg.reset();
    }
    impl_->camera_frames_pushed.store(0);
    impl_->camera_frames_encoded.store(0);
    impl_->camera_stream_frames_sent.store(0);
    impl_->encoder_thread = std::thread([this] { impl_->encoderLoop(); });
    impl_->accept_thread = std::thread([this] { impl_->acceptLoop(); });
    impl_->camera_thread = std::thread([this] { impl_->cameraLoop(); });
    setError(error, "");
    return true;
}

bool MjpegSink::push(const cv::Mat& bgr, bool* dropped, std::string* error) {
    const auto begin = Clock::now();
    if (!impl_->started.load()) {
        setError(error, "MjpegSink: push() before start()");
        return false;
    }
    if (bgr.empty()) {
        setError(error, "MjpegSink: empty frame");
        return false;
    }
    if (bgr.type() != CV_8UC3) {
        setError(error, "MjpegSink: frame must be CV_8UC3");
        return false;
    }
    if (impl_->config.width > 0 && bgr.cols != impl_->config.width) {
        setError(error, "MjpegSink: frame width " + std::to_string(bgr.cols) +
                            " does not match configured " + std::to_string(impl_->config.width));
        return false;
    }
    if (impl_->config.height > 0 && bgr.rows != impl_->config.height) {
        setError(error, "MjpegSink: frame height " + std::to_string(bgr.rows) +
                            " does not match configured " + std::to_string(impl_->config.height));
        return false;
    }

    bool replaced = false;
    {
        std::lock_guard<std::mutex> lock(impl_->frame_mutex);
        replaced = !impl_->pending_frame.empty();
        if (replaced) {
            std::lock_guard<std::mutex> stats_lock(impl_->stats_mutex);
            impl_->stats.frames_dropped++;
        }
        impl_->pending_frame = bgr.clone();
        ++impl_->pending_seq;
        impl_->pending_ts_ns = epochNsNow();
        {
            std::lock_guard<std::mutex> stats_lock(impl_->stats_mutex);
            impl_->stats.frames_pushed++;
            impl_->stats.last_push_ms = elapsedMs(begin);
        }
    }
    impl_->frame_cv.notify_one();
    if (dropped != nullptr) {
        *dropped = replaced;
    }
    setError(error, "");
    return true;
}

void MjpegSink::pushCamera(int index, const cv::Mat& raw, PixelFormat format) {
    if (!impl_ || !impl_->started.load()) {
        return;
    }
    impl_->pushCameraSlot(index, raw, format);
}

bool MjpegSink::cameraStreamsWanted() const {
    if (!impl_ || !impl_->running.load()) {
        return false;
    }
    return impl_->cameraClients() > 0;
}

void MjpegSink::stop() {
    if (!impl_ || !impl_->started.load()) {
        return;
    }
    impl_->stopping.store(true);
    impl_->running.store(false);
    impl_->frame_cv.notify_all();
    impl_->jpeg_cv.notify_all();
    impl_->camera_wake_cv.notify_all();
    for (int i = 0; i < kMaxCameraSlots; ++i) {
        if (impl_->camera_slots[i]) {
            impl_->camera_slots[i]->cv.notify_all();
        }
    }
    if (impl_->listen_fd >= 0) {
        ::shutdown(impl_->listen_fd, SHUT_RDWR);
        ::close(impl_->listen_fd);
        impl_->listen_fd = -1;
    }
    if (impl_->accept_thread.joinable()) {
        impl_->accept_thread.join();
    }
    impl_->closeAllClients();
    if (impl_->encoder_thread.joinable()) {
        impl_->encoder_thread.join();
    }
    if (impl_->camera_thread.joinable()) {
        impl_->camera_thread.join();
    }
    {
        std::lock_guard<std::mutex> lock(impl_->frame_mutex);
        impl_->pending_frame.release();
    }
    impl_->started.store(false);
}

DisplaySinkStats MjpegSink::stats() const {
    std::lock_guard<std::mutex> lock(impl_->stats_mutex);
    return impl_->stats;
}

}  // namespace hikquad::live
