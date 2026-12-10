// Adaptive-feather (plan A) unit test.
//
// Synthetic scene: two cameras split a 32x16 canvas. The rest weight set has a
// hard seam at column 16; the motion weight set is a wide 8-column linear
// feather (columns 12..20) whose per-pixel sum is exactly 1. Both maps are
// valid everywhere so the GPU's no-negative-weight rule holds.
//
// Flow:
//   1. static frames -> the gate keeps the rest set; output must equal a
//      single-set engine byte-for-byte (max|delta| == 0) on CPU and GPU.
//   2. alternating per-camera patterns -> frame difference 180 > threshold.
//      With hysteresis_frames=2 the switch to motion happens on the 3rd frame
//      (h+1) and the observable output changes.
//   3. the same frame twice -> difference 0 < threshold*0.5, switch back to
//      rest after 2 frames; output equals the single-set rest output again.

#include "test_common.hpp"

#include <algorithm>
#include <cmath>
#include <unistd.h>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "hikquad/live/adaptive_feather.hpp"
#include "hikquad/live/stitch.hpp"
#include "hikquad/live/stitch_gpu.hpp"
#include "hikquad/lut.hpp"
#include "test_stitch_scene.hpp"

namespace fs = std::filesystem;
using hikquad::live::StitchConfig;
using hikquad::live::StitchEngine;
using hikquad::live::SyncedSet;

namespace {

constexpr int kCameras = 2;
constexpr int kSrcW = 64;
constexpr int kSrcH = 48;
constexpr int kOutW = 32;
constexpr int kOutH = 16;
constexpr double kThreshold = 20.0;
constexpr int kHysteresis = 2;

struct AdaptiveScene {
    std::string dir;
};

void writeIntrinsics(const std::string& dir, int camera) {
    hikquad::Intrinsics intrinsics;
    intrinsics.width = kSrcW;
    intrinsics.height = kSrcH;
    intrinsics.K = cv::Mat::eye(3, 3, CV_64F);
    intrinsics.K.at<double>(0, 0) = 0.7 * kSrcW;
    intrinsics.K.at<double>(1, 1) = 0.7 * kSrcW;
    intrinsics.K.at<double>(0, 2) = 0.5 * kSrcW;
    intrinsics.K.at<double>(1, 2) = 0.5 * kSrcH;
    intrinsics.D = cv::Mat::zeros(1, 4, CV_64F);
    hikquad::writeIntrinsicsYml(
        (fs::path(dir) / ("camera_" + std::to_string(camera)) / "intrinsics.yml").string(),
        intrinsics);
}

AdaptiveScene makeScene() {
    AdaptiveScene scene;
    scene.dir = (fs::temp_directory_path() /
                 ("hikquad_adaptive_feather_" + std::to_string(::getpid())))
                    .string();
    std::error_code ec;
    fs::remove_all(scene.dir, ec);
    fs::create_directories(scene.dir, ec);

    for (int camera = 0; camera < kCameras; ++camera) {
        const fs::path cam_dir = fs::path(scene.dir) / ("camera_" + std::to_string(camera));
        fs::create_directories(cam_dir, ec);
        writeIntrinsics(scene.dir, camera);

        hikquad::Lut lut;
        lut.width = kOutW;
        lut.height = kOutH;
        lut.mapx = cv::Mat(kOutH, kOutW, CV_32F);
        lut.mapy = cv::Mat(kOutH, kOutW, CV_32F);
        lut.weight = cv::Mat(kOutH, kOutW, CV_32F);
        cv::Mat motion = cv::Mat(kOutH, kOutW, CV_32F);
        for (int y = 0; y < kOutH; ++y) {
            for (int x = 0; x < kOutW; ++x) {
                lut.mapx.at<float>(y, x) = static_cast<float>(2 * x + 1);
                lut.mapy.at<float>(y, x) = static_cast<float>(2 * y + 1);
                const float rest = (camera == 0) ? (x < 16 ? 1.0F : 0.0F)
                                                 : (x >= 16 ? 1.0F : 0.0F);
                lut.weight.at<float>(y, x) = rest;
                const float w0 =
                    std::clamp((20.0F - static_cast<float>(x)) / 8.0F, 0.0F, 1.0F);
                motion.at<float>(y, x) = (camera == 0) ? w0 : (1.0F - w0);
            }
        }
        hikquad::writeLutBin((cam_dir / "lut.bin").string(), lut, camera);
        hikquad::writeWeightBin((cam_dir / "weight.bin").string(), lut.weight, camera);
        hikquad::writeWeightBin((cam_dir / "weight_motion.bin").string(), motion, camera);
    }
    return scene;
}

StitchConfig makeConfig(const AdaptiveScene& scene, bool adaptive) {
    StitchConfig config;
    config.camera_count = kCameras;
    config.source_width = kSrcW;
    config.source_height = kSrcH;
    config.out_width = kOutW;
    config.out_height = kOutH;
    config.calibration_dir = scene.dir;
    config.lut_dir = "";
    config.adaptive_feather.enabled = adaptive;
    config.adaptive_feather.motion_threshold = kThreshold;
    config.adaptive_feather.hysteresis_frames = kHysteresis;
    config.adaptive_feather.alt_weight_file = "weight_motion.bin";
    return config;
}

// Per-camera constant BGR frames: `flip` swaps the two camera values. A flip
// between consecutive frames yields a frame difference of 180 for every
// camera (|200-20|), well above kThreshold.
SyncedSet makePatternFrames(bool flip) {
    const int values[kCameras] = {flip ? 20 : 200, flip ? 200 : 20};
    SyncedSet set;
    set.pair_ok = true;
    for (int camera = 0; camera < kCameras; ++camera) {
        hikquad::live::Frame frame;
        frame.camera_index = camera;
        frame.serial = "SIM" + std::to_string(camera);
        frame.width = kSrcW;
        frame.height = kSrcH;
        frame.format = hikquad::live::PixelFormat::BGR8;
        frame.raw = cv::Mat(kSrcH, kSrcW, CV_8UC3,
                            cv::Scalar(values[camera], values[camera], values[camera]));
        set.frames.push_back(std::move(frame));
    }
    return set;
}

bool configureEngine(StitchEngine& engine, const StitchConfig& config) {
    std::string error;
    if (!engine.configure(config, &error)) {
        std::cerr << "configure failed: " << error << "\n";
        return false;
    }
    return true;
}

bool stitch(StitchEngine& engine, const SyncedSet& set, cv::Mat& out) {
    std::string error;
    if (!engine.stitch(set, out, &error)) {
        std::cerr << "stitch failed: " << error << "\n";
        return false;
    }
    return true;
}

double maxAbsDiff(const cv::Mat& a, const cv::Mat& b) {
    return cv::norm(a, b, cv::NORM_INF);
}

void runEngineChecks(const char* label, const AdaptiveScene& scene,
                     StitchEngine& baseline, StitchEngine& adaptive) {
    // 1. Static frames: the gate never fires, output must be bit-identical to
    //    the single-set engine (the "rest mode is unchanged" contract).
    cv::Mat baseline_out;
    cv::Mat adaptive_out;
    for (int i = 0; i < 3; ++i) {
        const SyncedSet set = makePatternFrames(false);
        CHECK(stitch(baseline, set, baseline_out));
        CHECK(stitch(adaptive, set, adaptive_out));
        CHECK_MSG(maxAbsDiff(baseline_out, adaptive_out) == 0.0,
                  std::string(label) + " static frame " + std::to_string(i) +
                      " rest output differs from single-set");
    }

    // Reconfigure the adaptive engine so its gate restarts from a clean state.
    CHECK(configureEngine(adaptive, makeConfig(scene, true)));

    // 2. Motion sequence A, B, A, A, A with hysteresis_frames = 2.
    SyncedSet frames[5];
    frames[0] = makePatternFrames(false);  // A
    frames[1] = makePatternFrames(true);   // B  (diff 180 -> above 1)
    frames[2] = makePatternFrames(false);  // A  (diff 180 -> above 2 -> switch)
    frames[3] = makePatternFrames(false);  // A  (diff 0   -> below 1)
    frames[4] = makePatternFrames(false);  // A  (diff 0   -> below 2 -> rest)

    cv::Mat baseline_frames[5];
    cv::Mat adaptive_frames[5];
    for (int i = 0; i < 5; ++i) {
        CHECK(stitch(baseline, frames[i], baseline_frames[i]));
        CHECK(stitch(adaptive, frames[i], adaptive_frames[i]));
    }

    // Frames 1 and 2 must still be rest: identical to the single-set engine.
    CHECK_MSG(maxAbsDiff(adaptive_frames[0], baseline_frames[0]) == 0.0,
              std::string(label) + " frame 1 should still be rest");
    CHECK_MSG(maxAbsDiff(adaptive_frames[1], baseline_frames[1]) == 0.0,
              std::string(label) + " frame 2 should still be rest (hysteresis)");

    // Frame 3 (h+1) must have switched: the wide feather blends both cameras,
    // so it differs from the hard-seam rest output.
    CHECK_MSG(maxAbsDiff(adaptive_frames[2], baseline_frames[2]) > 0.0,
              std::string(label) +
                  " frame 3 (hysteresis+1) did not switch to the motion weights");

    // Frame 4 is still motion: identical input keeps identical motion output.
    CHECK_MSG(maxAbsDiff(adaptive_frames[3], adaptive_frames[2]) == 0.0,
              std::string(label) + " frame 4 should still use the motion weights");

    // Frame 5 is back to rest: byte-identical to the single-set rest output.
    CHECK_MSG(maxAbsDiff(adaptive_frames[4], baseline_frames[4]) == 0.0,
              std::string(label) + " frame 5 did not return to the rest weights");

    // Sanity: the motion output must not accidentally equal the rest output,
    // otherwise the switching assertion above would be vacuous.
    CHECK_MSG(maxAbsDiff(adaptive_frames[2], baseline_frames[2]) > 5.0,
              std::string(label) + " motion/rest outputs are too similar to tell apart");
}

uint8_t patternValue(int x, int y) {
    return static_cast<uint8_t>(16 + 24 * (((x / 4) + (y / 2)) % 2));
}

// The unshifted frame; makeShiftedGrayFrame is the same pattern shifted 2 px,
// which is the "motion" between the two frames.
cv::Mat makeGrayFrame(int brightness) {
    cv::Mat frame(kSrcH, kSrcW, CV_8UC1);
    for (int y = 0; y < kSrcH; ++y) {
        for (int x = 0; x < kSrcW; ++x) {
            const int value = brightness * patternValue(x, y);
            frame.at<uint8_t>(y, x) = static_cast<uint8_t>(std::min(value, 255));
        }
    }
    return frame;
}

cv::Mat makeShiftedGrayFrame(int brightness) {
    cv::Mat frame(kSrcH, kSrcW, CV_8UC1);
    for (int y = 0; y < kSrcH; ++y) {
        for (int x = 0; x < kSrcW; ++x) {
            const int shifted = x >= 2 ? x - 2 : 0;
            const int value = brightness * patternValue(shifted, y);
            frame.at<uint8_t>(y, x) = static_cast<uint8_t>(std::min(value, 255));
        }
    }
    return frame;
}

// 1. Brightness normalization: the same motion at 1x and 6x brightness must
//    produce the same normalized metric, while the legacy absolute MAD scales
//    with brightness (which is exactly what broke dark scenes).
void runBrightnessNormalizationChecks() {
    const cv::Mat prev_lo = makeShiftedGrayFrame(1);
    const cv::Mat cur_lo = makeGrayFrame(1);
    const cv::Mat prev_hi = makeShiftedGrayFrame(6);
    const cv::Mat cur_hi = makeGrayFrame(6);

    const double norm_lo =
        hikquad::live::MotionFeatherGate::normalizedFrameDifference(prev_lo, cur_lo);
    const double norm_hi =
        hikquad::live::MotionFeatherGate::normalizedFrameDifference(prev_hi, cur_hi);
    CHECK(norm_lo > 0.0);
    CHECK_MSG(std::fabs(norm_lo - norm_hi) < 1e-9,
              "normalized metric changed with brightness: " + std::to_string(norm_lo) +
                  " vs " + std::to_string(norm_hi));

    const double abs_lo = hikquad::live::MotionFeatherGate::frameDifference(prev_lo, cur_lo);
    const double abs_hi = hikquad::live::MotionFeatherGate::frameDifference(prev_hi, cur_hi);
    CHECK(abs_lo > 0.5);
    CHECK_MSG(std::fabs(abs_hi / abs_lo - 6.0) < 0.05,
              "legacy absolute metric should scale with brightness, ratio " +
                  std::to_string(abs_hi / abs_lo));
}

// 2. Dark-scene noise must never self-excite the gate: the slow 10th-percentile
//    baseline keeps the trigger threshold above the noise mean.
void runNoiseFloorChecks() {
    hikquad::live::AdaptiveFeatherConfig config;
    config.enabled = true;  // defaults: rel 0.035, k 3.0, hysteresis 3
    hikquad::live::MotionFeatherGate gate(config);

    cv::RNG rng(20261210);
    int switches = 0;
    double max_mean_after_warmup = 0.0;
    double last_threshold = 0.0;
    double last_baseline = 0.0;
    bool frame_20_ready = true;
    for (int i = 0; i < 150; ++i) {
        hikquad::live::SyncedSet set;
        set.pair_ok = true;
        for (int camera = 0; camera < 4; ++camera) {
            cv::Mat noise(kSrcH, kSrcW, CV_8UC1);
            rng.fill(noise, cv::RNG::UNIFORM, cv::Scalar(24), cv::Scalar(36));
            hikquad::live::Frame frame;
            frame.camera_index = camera;
            frame.serial = "SIM" + std::to_string(camera);
            frame.width = noise.cols;
            frame.height = noise.rows;
            frame.format = hikquad::live::PixelFormat::BayerRG8;
            frame.raw = std::move(noise);
            set.frames.push_back(std::move(frame));
        }
        hikquad::live::MotionSample sample;
        CHECK(gate.update(set, &sample));
        if (i == 20) {
            frame_20_ready = sample.baseline_ready;
        }
        if (sample.valid) {
            max_mean_after_warmup = std::max(max_mean_after_warmup, sample.mean);
            last_threshold = sample.threshold;
            last_baseline = sample.baseline;
            if (i > 60) {
                CHECK_MSG(sample.mean < sample.threshold,
                          "noise crossed the trigger threshold at frame " +
                              std::to_string(i));
            }
        }
        if (sample.switched) {
            ++switches;
        }
    }
    CHECK_MSG(switches == 0, "dark-scene noise triggered " + std::to_string(switches) +
                                 " feather switches");
    CHECK(!gate.motionActive());
    CHECK_MSG(!frame_20_ready, "baseline was ready before the first 30-frame window");
    CHECK(last_baseline > 0.5 * config.motion_threshold_rel);
    CHECK_MSG(last_threshold > 2.0 * config.motion_threshold_rel,
              "noise floor did not raise the threshold above the rel default: " +
                  std::to_string(last_threshold));
    CHECK_MSG(max_mean_after_warmup > config.motion_threshold_rel,
              "synthetic noise is not above the rel threshold; test is vacuous");
}

void run() {
    runBrightnessNormalizationChecks();
    runNoiseFloorChecks();
    const AdaptiveScene scene = makeScene();
    std::error_code cleanup_ec;

    {
        auto baseline = hikquad::live::createCpuStitchEngine();
        auto adaptive = hikquad::live::createCpuStitchEngine();
        CHECK(configureEngine(*baseline, makeConfig(scene, false)));
        CHECK(configureEngine(*adaptive, makeConfig(scene, true)));
        runEngineChecks("cpu", scene, *baseline, *adaptive);
    }

    hikquad::live::GpuStitchConfig gpu_config;
    auto gpu = hikquad::live::createGpuStitchEngine(gpu_config);
    if (!gpu || !gpu->available()) {
        std::cout << "gpu stitch unavailable; GPU adaptive-feather checks skipped\n";
        fs::remove_all(scene.dir, cleanup_ec);
        return;
    }
    auto gpu_baseline = hikquad::live::createGpuStitchEngine(gpu_config);
    auto gpu_adaptive = hikquad::live::createGpuStitchEngine(gpu_config);
    CHECK(configureEngine(*gpu_baseline, makeConfig(scene, false)));
    CHECK(configureEngine(*gpu_adaptive, makeConfig(scene, true)));
    runEngineChecks("gpu", scene, *gpu_baseline, *gpu_adaptive);
    fs::remove_all(scene.dir, cleanup_ec);
}

}  // namespace

TEST_MAIN("test_live_adaptive_feather")
