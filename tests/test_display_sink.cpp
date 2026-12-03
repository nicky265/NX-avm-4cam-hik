// Display sink factory + lifecycle semantics (no camera, no network client).
#include "test_common.hpp"

#include <chrono>
#include <cstdio>
#include <string>
#include <thread>

#include <opencv2/core.hpp>

#include "hikquad/live/display.hpp"

namespace {

cv::Mat makeFrame(int width, int height, int value) {
    cv::Mat frame(height, width, CV_8UC3, cv::Scalar(value, value / 2, 255 - value));
    return frame;
}

}  // namespace

void run() {
    using hikquad::live::createDisplaySink;
    using hikquad::live::DisplaySinkConfig;
    using hikquad::live::FileSink;
    using hikquad::live::MjpegSink;
    using hikquad::live::NullSink;

    std::string error = "stale";
    CHECK(createDisplaySink("bogus", &error) == nullptr);
    CHECK_MSG(error.find("unknown display backend") != std::string::npos, error);

    // NullSink: counts, rejects empty/wrong-type input, rejects push before start.
    {
        auto sink = createDisplaySink("none", &error);
        CHECK(sink != nullptr);
        CHECK(sink->name() == "none");
        CHECK(dynamic_cast<NullSink*>(sink.get()) != nullptr);
        DisplaySinkConfig config;
        config.width = 64;
        config.height = 32;
        CHECK_MSG(!sink->push(makeFrame(64, 32, 10), nullptr, &error), "push before start");
        CHECK_MSG(sink->start(config, &error), error);
        CHECK_MSG(!sink->push(cv::Mat(), nullptr, &error), "empty frame");
        bool dropped = true;
        CHECK_MSG(sink->push(makeFrame(64, 32, 10), &dropped, &error), error);
        CHECK(!dropped);
        // NullSink is a counting sink: one valid push, one counted frame.
        CHECK(sink->stats().frames_pushed == 1);
        CHECK(sink->stats().frames_written == 1);
        sink->stop();
        CHECK_MSG(!sink->push(makeFrame(64, 32, 10), nullptr, &error), "push after stop");
    }

    // FileSink: start/push/stop drains the depth-1 queue before returning.
    {
        auto sink = createDisplaySink("file", &error);
        CHECK(sink != nullptr);
        CHECK(sink->name() == "file");
        CHECK(dynamic_cast<FileSink*>(sink.get()) != nullptr);
        DisplaySinkConfig config;
        config.width = 64;
        config.height = 32;
        config.fps = 20.0;
        config.out_path = "/tmp/hikquad_display_sink_test.avi";
        CHECK_MSG(sink->start(config, &error), error);
        CHECK_MSG(sink->push(makeFrame(64, 32, 20), nullptr, &error), error);
        sink->stop();
        CHECK_MSG(sink->stats().frames_written == 1,
                  std::to_string(sink->stats().frames_written));
        std::remove(config.out_path.c_str());
    }

    // MjpegSink: config validation, lifecycle, ephemeral port, status JSON.
    {
        MjpegSink sink;
        DisplaySinkConfig config;
        config.width = 0;  // invalid on purpose
        config.height = 32;
        CHECK_MSG(!sink.start(config, &error), "invalid size must fail");
        CHECK_MSG(error.find("invalid frame size") != std::string::npos, error);

        config.width = 64;
        config.height = 32;
        config.port = 0;  // ephemeral: the test does not race for a fixed port
        config.jpeg_quality = 80;
        CHECK_MSG(sink.start(config, &error), error);
        CHECK(sink.httpPort() > 0);
        CHECK_MSG(!sink.start(config, &error), "double start must fail");
        bool dropped = true;
        CHECK_MSG(sink.push(makeFrame(64, 32, 90), &dropped, &error), error);
        CHECK(!dropped);
        for (int i = 0; i < 20; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            if (sink.stats().frames_written > 0) break;
        }
        CHECK_MSG(sink.stats().frames_written >= 1,
                  std::to_string(sink.stats().frames_written));
        const std::string json = sink.statusJson();
        CHECK(json.find("\"backend\":\"mjpeg\"") != std::string::npos);
        CHECK(json.find("\"width\":64") != std::string::npos);
        CHECK(json.find("\"encode_fps\"") != std::string::npos);
        CHECK(json.find("\"queue_depth\"") != std::string::npos);
        CHECK(json.find("\"clients\"") != std::string::npos);
        sink.stop();
        CHECK_MSG(!sink.push(makeFrame(64, 32, 90), nullptr, &error), "push after stop");
    }
}

TEST_MAIN("test_display_sink")
