#include "test_common.hpp"

#include <chrono>
#include <string>

#include <opencv2/imgproc.hpp>

#include "hikquad/live/frame_source.hpp"
#include "hikquad/live/stitch.hpp"

namespace {
const char* kRoot = HIK_QUAD_SOURCE_DIR;
}

void run() {
    hikquad::live::ReplaySourceOptions options;
    options.dir = std::string(kRoot) + "/data/replay/fullres";
    options.mode = hikquad::live::ReplayMode::Videos;
    options.loop = false;
    options.realtime = false;
    hikquad::live::ReplayFrameSource source(options);
    hikquad::live::FrameSourceConfig source_config;
    source_config.camera_count = 4;
    source.start(source_config);

    hikquad::live::SyncedSet set;
    CHECK(source.waitFrameSet(set, std::chrono::milliseconds(1000)));
    CHECK(set.frames.size() == 4);

    auto engine = hikquad::live::createCpuStitchEngine();
    CHECK(engine != nullptr);
    CHECK(engine->available());

    hikquad::live::StitchConfig config;
    config.camera_count = 4;
    config.source_width = 3072;
    config.source_height = 2048;
    config.out_width = 2048;
    config.out_height = 512;
    config.calibration_dir = std::string(kRoot) + "/../Calibration/2026-12-3_1";
    std::string error;
    CHECK_MSG(engine->configure(config, &error), error);

    cv::Mat panorama;
    CHECK_MSG(engine->stitch(set, panorama, &error), error);
    CHECK(panorama.size() == cv::Size(2048, 512));
    CHECK(panorama.type() == CV_8UC3);

    cv::Mat gray;
    cv::cvtColor(panorama, gray, cv::COLOR_BGR2GRAY);
    const int lit = cv::countNonZero(gray > 8);
    CHECK_MSG(static_cast<std::size_t>(lit) > panorama.total() / 10,
              "only " + std::to_string(lit) + " non-black pixels");

    // Same input, same reusable buffers -> deterministic output (no stale
    // accumulators), and the second pass must not need a new allocation.
    cv::Mat second;
    CHECK_MSG(engine->stitch(set, second, &error), error);
    CHECK(cv::norm(panorama, second, cv::NORM_INF) == 0.0);
    CHECK(second.data != panorama.data);

    // Wrong geometry must be rejected, not crash.
    hikquad::live::SyncedSet sliced = set;
    sliced.frames.pop_back();
    CHECK(!engine->stitch(sliced, second, &error));
    CHECK(!error.empty());

    source.stop();
}

TEST_MAIN("test_stitch_cpu")
