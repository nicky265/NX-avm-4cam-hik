// dir07: minimal /status HTTP server — start/stop, GET, CORS, concurrency.
#include "test_common.hpp"

#include <arpa/inet.h>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "hikquad/live/stats.hpp"

namespace {

struct HttpResponse {
    int status = 0;
    std::string raw;
    std::string body;
};

HttpResponse request(int port, const std::string& path, const std::string& method) {
    HttpResponse out;
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        return out;
    }
    timeval timeout{};
    timeout.tv_sec = 2;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(static_cast<uint16_t>(port));
    ::inet_pton(AF_INET, "127.0.0.1", &address.sin_addr);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) < 0) {
        ::close(fd);
        return out;
    }
    const std::string requestText =
        method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
    std::size_t sent = 0;
    while (sent < requestText.size()) {
        const ssize_t n = ::send(fd, requestText.data() + sent, requestText.size() - sent, 0);
        if (n <= 0) {
            break;
        }
        sent += static_cast<std::size_t>(n);
    }
    char buffer[4096];
    for (;;) {
        const ssize_t n = ::recv(fd, buffer, sizeof(buffer), 0);
        if (n <= 0) {
            break;
        }
        out.raw.append(buffer, static_cast<std::size_t>(n));
    }
    ::close(fd);
    const std::size_t headers_end = out.raw.find("\r\n\r\n");
    if (headers_end != std::string::npos) {
        out.body = out.raw.substr(headers_end + 4);
    }
    if (out.raw.rfind("HTTP/1.1 ", 0) == 0) {
        out.status = std::atoi(out.raw.c_str() + 9);
    }
    return out;
}

std::string headerLine(const std::string& raw, const std::string& name) {
    const std::string needle = name + ":";
    std::size_t position = 0;
    while ((position = raw.find(needle, position)) != std::string::npos) {
        if (position == 0 || raw[position - 1] == '\n') {
            const std::size_t line_end = raw.find("\r\n", position);
            return raw.substr(position, line_end - position);
        }
        position += needle.size();
    }
    return std::string();
}

}  // namespace

void run() {
    using hikquad::live::FrameRecord;
    using hikquad::live::Stats;

    ::setenv("HIKQ_STATS_WATCHDOG", "0", 1);

    Stats::Config config;
    config.window = 64;
    Stats stats(config);
    for (int i = 0; i < 3; ++i) {
        FrameRecord record;
        record.sequence = static_cast<std::uint64_t>(i);
        record.capture_ns = 1'000'000;
        record.sync_ns = 2'000'000;
        record.stitch_begin_ns = 2'000'000;
        record.stitch_end_ns = 22'000'000;
        record.display_begin_ns = 22'000'000;
        record.display_end_ns = 23'000'000;
        record.skew_ms = 5.0;
        record.pair_ok = true;
        stats.recordFrame(record);
        stats.recordCameraFrame(i);
    }

    std::string error;
    constexpr int kPort = 19108;
    CHECK_MSG(stats.startStatusServer(kPort, &error), error);
    CHECK(error.empty());

    const HttpResponse status = request(kPort, "/status", "GET");
    CHECK_MSG(status.status == 200, "GET /status returns 200, got " + std::to_string(status.status));
    CHECK_MSG(status.raw.find("Access-Control-Allow-Origin: *") != std::string::npos,
              "CORS header present");
    CHECK(headerLine(status.raw, "Content-Type") == "Content-Type: application/json");
    CHECK_MSG(status.body.find("\"frames\":3") != std::string::npos,
              "body has frames: " + status.body.substr(0, 120));
    CHECK(status.body.find("\"skew_ms\":{") != std::string::npos);
    CHECK(status.body.find("\"camera_fps\":[") != std::string::npos);
    CHECK(status.body.find("\"alerts\":[") != std::string::npos);
    CHECK(status.body.find("\"cameras\":[") != std::string::npos);
    CHECK(status.body.find("\"health\":{\"state\":\"healthy\",\"reasons\":[")
          != std::string::npos);
    CHECK(status.body.find("\"system\":{") != std::string::npos);

    const HttpResponse root = request(kPort, "/", "GET");
    CHECK(root.status == 200);
    CHECK(root.raw.find("text/html") != std::string::npos);

    const HttpResponse missing = request(kPort, "/nope", "GET");
    CHECK(missing.status == 404);

    const HttpResponse post = request(kPort, "/status", "POST");
    CHECK(post.status == 405);

    // Concurrent GETs must all succeed (threaded accept).
    std::vector<int> statuses(6, 0);
    std::vector<std::thread> threads;
    for (std::size_t i = 0; i < statuses.size(); ++i) {
        threads.emplace_back([kPort, &statuses, i] {
            statuses[i] = request(kPort, "/status", "GET").status;
        });
    }
    for (std::thread& thread : threads) {
        thread.join();
    }
    for (int code : statuses) {
        CHECK(code == 200);
    }

    stats.stopStatusServer();
    // Port must be reusable immediately (SO_REUSEADDR + full shutdown/join).
    CHECK_MSG(stats.startStatusServer(kPort, &error), error);
    CHECK(request(kPort, "/status", "GET").status == 200);
    stats.stopStatusServer();

    CHECK_MSG(!stats.startStatusServer(70000, &error), "invalid port rejected");
    CHECK(error.find("port") != std::string::npos);

    // A bind conflict must fail cleanly instead of crashing.
    Stats other(Stats::Config{});
    CHECK_MSG(other.startStatusServer(19109, &error), error);
    CHECK_MSG(!stats.startStatusServer(19109, &error), "bind conflict must fail");
    CHECK(error.find("bind") != std::string::npos);
    other.stopStatusServer();
}

TEST_MAIN("test_stats_status")
