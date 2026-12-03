// MjpegSink HTTP contract: /, /stream multipart framing, /status JSON, 404,
// multi-client fan-out, abrupt disconnect, SIGPIPE safety, clean stop.
// Loopback only: no camera, no browser, no external network.
#include "test_common.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>

#include <opencv2/core.hpp>

#include "hikquad/live/display.hpp"

namespace {

using Clock = std::chrono::steady_clock;

int connectTo(int port, int timeout_ms = 2000) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(static_cast<std::uint16_t>(port));
    ::inet_pton(AF_INET, "127.0.0.1", &address.sin_addr);
    const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
    for (;;) {
        if (::connect(fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0) {
            return fd;
        }
        if (Clock::now() >= deadline) {
            ::close(fd);
            return -1;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
}

bool sendAllFd(int fd, const std::string& text) {
    std::size_t left = text.size();
    const char* data = text.data();
    while (left > 0) {
        const ssize_t written = ::send(fd, data, left, MSG_NOSIGNAL);
        if (written <= 0) return false;
        data += written;
        left -= static_cast<std::size_t>(written);
    }
    return true;
}

std::string httpGet(int port, const std::string& path) {
    const int fd = connectTo(port);
    if (fd < 0) return "";
    sendAllFd(fd, "GET " + path + " HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n");
    std::string response;
    char chunk[4096];
    const auto deadline = Clock::now() + std::chrono::seconds(5);
    for (;;) {
        if (Clock::now() >= deadline || response.size() > (1u << 20)) break;
        pollfd pfd{fd, POLLIN, 0};
        if (::poll(&pfd, 1, 200) <= 0) continue;
        const ssize_t got = ::recv(fd, chunk, sizeof(chunk), 0);
        if (got <= 0) break;
        response.append(chunk, static_cast<std::size_t>(got));
    }
    ::close(fd);
    return response;
}

// Minimal multipart/x-mixed-replace reader that tolerates coalesced reads.
class MultipartReader {
public:
    explicit MultipartReader(int fd) : fd_(fd) {}

    bool next(std::string* headers, std::string* jpeg, int timeout_ms = 5000) {
        const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
        for (;;) {
            const std::size_t boundary = buffer_.find("--frame\r\n");
            if (boundary != std::string::npos) {
                if (boundary > 0) buffer_.erase(0, boundary);
                const std::size_t head_end = buffer_.find("\r\n\r\n");
                if (head_end != std::string::npos) {
                    const std::string head = buffer_.substr(0, head_end);
                    const std::size_t length = contentLength(head);
                    if (length == 0) {
                        buffer_.erase(0, head_end + 4);
                        continue;
                    }
                    if (buffer_.size() >= head_end + 4 + length + 2) {
                        *headers = head;
                        *jpeg = buffer_.substr(head_end + 4, length);
                        buffer_.erase(0, head_end + 4 + length + 2);
                        return true;
                    }
                }
            }
            if (Clock::now() >= deadline) return false;
            pollfd pfd{fd_, POLLIN, 0};
            if (::poll(&pfd, 1, 200) <= 0) continue;
            char chunk[16384];
            const ssize_t got = ::recv(fd_, chunk, sizeof(chunk), 0);
            if (got <= 0) return false;
            buffer_.append(chunk, static_cast<std::size_t>(got));
        }
    }

private:
    static std::size_t contentLength(const std::string& head) {
        const std::string key = "Content-Length:";
        const std::size_t at = head.find(key);
        if (at == std::string::npos) return 0;
        return static_cast<std::size_t>(std::strtoul(head.c_str() + at + key.size(), nullptr, 10));
    }

    int fd_ = -1;
    std::string buffer_;
};

cv::Mat makeFrame(int width, int height, int seq) {
    cv::Mat frame(height, width, CV_8UC3,
                  cv::Scalar(seq % 200, (seq * 7) % 255, (seq * 13) % 255));
    return frame;
}

}  // namespace

void run() {
    using hikquad::live::MjpegSink;
    using hikquad::live::DisplaySinkConfig;

    MjpegSink sink;
    DisplaySinkConfig config;
    config.width = 320;
    config.height = 160;
    config.port = 0;  // ephemeral, no port collisions when CTest runs in parallel
    config.jpeg_quality = 80;
    std::string error;
    CHECK_MSG(sink.start(config, &error), error);
    const int port = sink.httpPort();
    CHECK(port > 0);

    std::atomic<bool> feeding{true};
    std::atomic<int> pushed{0};
    std::thread feeder([&] {
        int seq = 0;
        while (feeding.load()) {
            bool dropped = false;
            if (sink.push(makeFrame(320, 160, seq++), &dropped, &error)) {
                pushed.fetch_add(1);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
        }
    });

    // Wait until at least one frame is encoded, then exercise the HTTP routes.
    for (int i = 0; i < 100 && sink.stats().frames_written == 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    CHECK_MSG(sink.stats().frames_written > 0, "encoder produced no JPEG");

    const std::string status = httpGet(port, "/status");
    CHECK_MSG(status.find("HTTP/1.1 200") != std::string::npos, status.substr(0, 60));
    CHECK(status.find("application/json") != std::string::npos);
    CHECK(status.find("\"backend\":\"mjpeg\"") != std::string::npos);
    CHECK(status.find("\"width\":320") != std::string::npos);
    CHECK(status.find("\"height\":160") != std::string::npos);
    CHECK(status.find("\"encode_fps\"") != std::string::npos);
    CHECK(status.find("\"encode_ms\"") != std::string::npos);
    CHECK(status.find("\"queue_depth\"") != std::string::npos);
    CHECK(status.find("\"clients\"") != std::string::npos);
    CHECK(status.find("\"frames_dropped\"") != std::string::npos);
    CHECK(status.find("Access-Control-Allow-Origin: *") != std::string::npos);

    const std::string missing = httpGet(port, "/does-not-exist");
    CHECK_MSG(missing.find("HTTP/1.1 404") != std::string::npos, missing.substr(0, 60));
    CHECK(missing.find("\"error\":\"not found\"" ) != std::string::npos);

    const std::string index = httpGet(port, "/");
    CHECK_MSG(index.find("HTTP/1.1 200") != std::string::npos, index.substr(0, 60));
    CHECK(index.find("text/html") != std::string::npos);
    CHECK(index.find("/stream") != std::string::npos);
    CHECK(index.find("<img") != std::string::npos);

    // Two simultaneous /stream clients, each must receive valid framed JPEGs.
    const int client_a = connectTo(port);
    const int client_b = connectTo(port);
    CHECK(client_a >= 0);
    CHECK(client_b >= 0);
    CHECK(sendAllFd(client_a, "GET /stream HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n"));
    CHECK(sendAllFd(client_b, "GET /stream HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n"));

    MultipartReader reader_a(client_a);
    MultipartReader reader_b(client_b);
    std::string head_a;
    std::string jpeg_a;
    std::string head_b;
    std::string jpeg_b;
    CHECK_MSG(reader_a.next(&head_a, &jpeg_a), "client A: no part");
    CHECK_MSG(reader_b.next(&head_b, &jpeg_b), "client B: no part");
    CHECK_MSG(jpeg_a.size() > 100, std::to_string(jpeg_a.size()));
    CHECK(static_cast<unsigned char>(jpeg_a[0]) == 0xff &&
          static_cast<unsigned char>(jpeg_a[1]) == 0xd8);
    CHECK(static_cast<unsigned char>(jpeg_a[jpeg_a.size() - 2]) == 0xff &&
          static_cast<unsigned char>(jpeg_a[jpeg_a.size() - 1]) == 0xd9);
    CHECK(head_a.find("X-Frame-Seq: ") != std::string::npos);
    CHECK_MSG(head_a.find("X-Frame-Ts: ") != std::string::npos, head_a);
    CHECK(head_a.find("Content-Type: image/jpeg") != std::string::npos);
    CHECK(head_a.find("Content-Length: ") != std::string::npos);

    // The sequence number must advance for the same client.
    std::string head_a2;
    std::string jpeg_a2;
    CHECK_MSG(reader_a.next(&head_a2, &jpeg_a2), "client A: second part");
    const auto seqOf = [](const std::string& head) -> long {
        const std::string key = "X-Frame-Seq: ";
        const std::size_t at = head.find(key);
        return at == std::string::npos ? -1 : std::strtol(head.c_str() + at + key.size(), nullptr, 10);
    };
    CHECK_MSG(seqOf(head_a2) > seqOf(head_a), head_a + " -> " + head_a2);
    CHECK(seqOf(head_b) >= 0);

    // Abruptly reset a client connection, then keep pushing: the sink must
    // survive (SIGPIPE ignored) and keep encoding.
    const int rude = connectTo(port);
    CHECK(rude >= 0);
    CHECK(sendAllFd(rude, "GET /stream HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n"));
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    linger reset{};
    reset.l_onoff = 1;
    reset.l_linger = 0;
    ::setsockopt(rude, SOL_SOCKET, SO_LINGER, &reset, sizeof(reset));
    ::close(rude);

    const std::uint64_t written_before = sink.stats().frames_written;
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    CHECK_MSG(sink.stats().frames_written > written_before, "encoder stalled after client reset");
    const std::string status_after = httpGet(port, "/status");
    CHECK_MSG(status_after.find("HTTP/1.1 200") != std::string::npos,
              status_after.substr(0, 60));

    ::close(client_a);
    ::close(client_b);

    // stop() must not hang with a live streaming client, and must be idempotent.
    const int lingering = connectTo(port);
    CHECK(lingering >= 0);
    CHECK(sendAllFd(lingering, "GET /stream HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n"));
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    const auto stop_begin = Clock::now();
    sink.stop();
    const double stop_ms = std::chrono::duration<double, std::milli>(Clock::now() - stop_begin)
                               .count();
    CHECK_MSG(stop_ms < 5000.0, std::to_string(stop_ms) + "ms");
    sink.stop();  // idempotent
    ::close(lingering);

    feeding.store(false);
    feeder.join();
    CHECK(pushed.load() > 0);
    CHECK(httpGet(port, "/status").empty());  // listener closed

    bool dropped = true;
    CHECK_MSG(!sink.push(makeFrame(320, 160, 0), &dropped, &error), "push after stop");
}

TEST_MAIN("test_display_mjpeg")
