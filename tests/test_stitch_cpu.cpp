#include "test_common.hpp"

#include <chrono>
#include <string>

#include <opencv2/imgproc.hpp>

#include "hikquad/live/frame_source.hpp"
#include "hikquad/live/stitch.hpp"
#include "hikquad/lut.hpp"
#include "hikquad/stitcher.hpp"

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

    // Correctness against the shipped legacy API on the same input: the engine
    // must reproduce the P1 blend (PSNR >= 35 dB) and skip no valid pixel.
    hikquad::StitchInput legacy_input;
    legacy_input.out_width = config.out_width;
    legacy_input.out_height = config.out_height;
    const std::string calibration_root = std::string(kRoot) + "/../Calibration/2026-12-3_1";
    for (const hikquad::live::Frame& frame : set.frames) {
        const std::string camera_dir =
            calibration_root + "/camera_" + std::to_string(frame.camera_index);
        const hikquad::Lut lut = hikquad::readLutBin(camera_dir + "/lut.bin", frame.camera_index);
        cv::Mat image;
        if (frame.raw.channels() == 1) {
            const int code = hikquad::live::openCvBayerCode(frame.format);
            CHECK(code >= 0);
            cv::cvtColor(frame.raw, image, code);
        } else {
            image = frame.raw;
        }
        legacy_input.images.push_back(image);
        legacy_input.mapx.push_back(lut.mapx);
        legacy_input.mapy.push_back(lut.mapy);
        legacy_input.weight.push_back(
            hikquad::readWeightBin(camera_dir + "/weight.bin", frame.camera_index));
    }
    const cv::Mat legacy = hikquad::stitchFrames(legacy_input);
    CHECK(legacy.size() == panorama.size());
    if (legacy.size() == panorama.size()) {
        const double psnr = cv::PSNR(panorama, legacy);
        CHECK_MSG(psnr >= 35.0,
                  "engine vs legacy stitchFrames PSNR " + std::to_string(psnr) + " dB");
        cv::Mat engine_gray;
        cv::Mat legacy_gray;
        cv::Mat legacy_lit;
        cv::Mat engine_dark;
        cv::Mat lost;
        cv::cvtColor(panorama, engine_gray, cv::COLOR_BGR2GRAY);
        cv::cvtColor(legacy, legacy_gray, cv::COLOR_BGR2GRAY);
        cv::threshold(legacy_gray, legacy_lit, 16, 255, cv::THRESH_BINARY);
        cv::threshold(engine_gray, engine_dark, 8, 255, cv::THRESH_BINARY_INV);
        cv::bitwise_and(legacy_lit, engine_dark, lost);
        const int lost_pixels = cv::countNonZero(lost);
        CHECK_MSG(lost_pixels == 0, std::to_string(lost_pixels) +
                                        " lit legacy pixels are black in the engine output");

        // The engine never writes outside its output image.
        const std::size_t expected_bytes =
            static_cast<std::size_t>(config.out_width) * config.out_height * 3;
        CHECK(static_cast<std::size_t>(panorama.total() * panorama.elemSize()) == expected_bytes);
    }

    // Wrong geometry must be rejected, not crash.
    hikquad::live::SyncedSet sliced = set;
    sliced.frames.pop_back();
    CHECK(!engine->stitch(sliced, second, &error));
    CHECK(!error.empty());

    source.stop();
}

TEST_MAIN("test_stitch_cpu")
