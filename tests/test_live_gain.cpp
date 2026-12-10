// Unit tests for the optional linear-light gain (avm_pipeline gain.json).
//
//   1. Identity: no gain.json, or a gain.json whose values are all 1.0, must
//      leave every byte unchanged (backward compatibility is the hard
//      requirement of the runtime spec).
//   2. Applied: when a gain.json is present the output must equal the manual
//      table application, i.e. LUT[i] = srgb_round(clamp(g*linear(i/255))),
//      for both the CPU and the CUDA engine.
//   3. The two backends must agree numerically on the gain step (max |delta|
//      is reported, asserted <= 1 LSB).
//
// The scene (see test_stitch_scene.hpp) uses exact integer maps and weight 1.0
// so an output pixel is literally one demosaiced source byte, which makes
// these comparisons exact instead of fuzzy.
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "hikquad/live/gain.hpp"
#include "hikquad/live/stitch.hpp"
#include "hikquad/live/stitch_gpu.hpp"
#include "test_common.hpp"
#include "test_stitch_scene.hpp"

using hikquad::live::GainTables;
using hikquad::live::StitchConfig;
using hikquad::live::StitchEngine;

namespace {

using namespace testscene;

StitchConfig makeConfig(const Scene& scene, bool allow_invalid) {
    StitchConfig config;
    config.camera_count = scene.cameras;
    config.source_width = scene.src_w;
    config.source_height = scene.src_h;
    config.out_width = scene.out_w;
    config.out_height = scene.out_h;
    config.calibration_dir = scene.dir;
    config.allow_invalid_weight_map = allow_invalid;
    return config;
}

cv::Mat stitchOnce(StitchEngine* engine, const SyncedSet& set) {
    cv::Mat out;
    std::string error;
    if (!engine->stitch(set, out, &error)) {
        throw std::runtime_error(engine->name() + " stitch failed: " + error);
    }
    return out.clone();
}

cv::Mat runCpu(const Scene& scene, const SyncedSet& set) {
    std::unique_ptr<StitchEngine> engine = hikquad::live::createCpuStitchEngine();
    std::string error;
    if (!engine->configure(makeConfig(scene, false), &error)) {
        throw std::runtime_error("CPU configure failed: " + error);
    }
    return stitchOnce(engine.get(), set);
}

cv::Mat runGpu(const Scene& scene, const SyncedSet& set) {
    std::unique_ptr<StitchEngine> engine =
        hikquad::live::createGpuStitchEngine(hikquad::live::GpuStitchConfig{});
    if (!engine) {
        return cv::Mat();
    }
    std::string error;
    if (!engine->configure(makeConfig(scene, false), &error)) {
        throw std::runtime_error("GPU configure failed: " + error);
    }
    return stitchOnce(engine.get(), set);
}

/// 1x256 CV_8UC3 table (B, G, R per entry) from the public per-entry helper.
cv::Mat makeTable(std::array<double, 3> bgr) {
    cv::Mat table(1, 256, CV_8UC3);
    for (int i = 0; i < 256; ++i) {
        table.at<cv::Vec3b>(0, i) =
            cv::Vec3b(hikquad::live::gainTableEntry(bgr[0], i),
                      hikquad::live::gainTableEntry(bgr[1], i),
                      hikquad::live::gainTableEntry(bgr[2], i));
    }
    return table;
}

int maxAbsDiff(const cv::Mat& a, const cv::Mat& b) {
    if (a.size() != b.size() || a.type() != b.type()) {
        return 1000000;
    }
    const cv::Mat diff = cv::abs(a - b);
    double worst = 0.0;
    cv::minMaxLoc(diff.reshape(1), nullptr, &worst);
    return static_cast<int>(worst);
}

std::size_t countDiff(const cv::Mat& a, const cv::Mat& b) {
    return static_cast<std::size_t>(cv::countNonZero(a.reshape(1) != b.reshape(1)));
}

void testIdentityGains(const Scene& base_scene) {
    // (a) The public helper is a true identity at gain 1.0 for every value.
    for (int value = 0; value < 256; ++value) {
        CHECK_MSG(hikquad::live::gainTableEntry(1.0, value) == value,
                  "identity table differs at " + std::to_string(value));
    }

    // (b) A gain.json full of 1.0 must not change a single byte.
    Scene gain_scene = base_scene;
    gain_scene.dir = base_scene.dir + "-identity-gain";
    writeScene(gain_scene);
    writeGain(gain_scene, {{1.0, 1.0, 1.0}, {1.0, 1.0, 1.0}}, {1.0, 1.0});

    const SyncedSet set = makeFrames(gain_scene, false);
    const cv::Mat reference = runCpu(base_scene, set);
    const cv::Mat with_identity = runCpu(gain_scene, set);
    CHECK(maxAbsDiff(reference, with_identity) == 0);
    CHECK(countDiff(reference, with_identity) == 0);

    // loadGainTables must report "found but nothing to do" for all-1.0 gains.
    GainTables tables;
    std::string error;
    CHECK(hikquad::live::loadGainTables(gain_scene.dir, gain_scene.cameras, &tables, &error));
    CHECK(tables.found);
    CHECK(!tables.any);
    CHECK(tables.cameras[0].identity);
    CHECK(tables.cameras[1].identity);
    CHECK(error.empty());
}

void testGainMatchesManualTable(const Scene& base_scene) {
    Scene gain_scene = base_scene;
    gain_scene.dir = base_scene.dir + "-gain";
    writeScene(gain_scene);
    // Camera 0 is identity, camera 1 gets a visible per-channel gain; luma is
    // reported but must not change the pixel math (the BGR gains are used).
    const std::array<double, 3> cam0{{1.0, 1.0, 1.0}};
    const std::array<double, 3> cam1{{1.20, 0.90, 1.05}};
    writeGain(gain_scene, {cam0, cam1}, {1.0, 1.10});

    GainTables tables;
    std::string error;
    CHECK(hikquad::live::loadGainTables(gain_scene.dir, gain_scene.cameras, &tables, &error));
    CHECK(tables.found);
    CHECK(tables.any);
    CHECK(tables.cameras[0].identity);
    CHECK(!tables.cameras[1].identity);
    CHECK(std::fabs(tables.cameras[1].luma - 1.10) < 1e-9);

    const SyncedSet set = makeFrames(gain_scene, false);
    const cv::Mat base = runCpu(base_scene, set);
    const cv::Mat gained = runCpu(gain_scene, set);
    CHECK(countDiff(base, gained) > 0);

    // Camera 0 covers columns [0,left_cols): identity table => identical.
    cv::Mat expected = base.clone();
    for (int y = 0; y < gain_scene.out_h; ++y) {
        for (int x = gain_scene.left_cols; x < gain_scene.out_w; ++x) {
            const cv::Vec3b in = base.at<cv::Vec3b>(y, x);
            expected.at<cv::Vec3b>(y, x) =
                cv::Vec3b(hikquad::live::gainTableEntry(cam1[0], in[0]),
                          hikquad::live::gainTableEntry(cam1[1], in[1]),
                          hikquad::live::gainTableEntry(cam1[2], in[2]));
        }
    }
    CHECK(maxAbsDiff(gained, expected) == 0);

    // The same relation must hold for the CUDA engine's own output (Bayer-free
    // path: no demosaic differences can mask a table mistake).
    if (!hikquad::live::gpuStitchAvailable()) {
        std::printf("test_live_gain: GPU backend unavailable (%s)\n",
                    hikquad::live::gpuStitchUnavailableReason().c_str());
        return;
    }
    const cv::Mat cpu_base = base;
    const cv::Mat gpu_base = runGpu(base_scene, set);
    const cv::Mat gpu_gained = runGpu(gain_scene, set);
    CHECK(!gpu_base.empty());
    CHECK(!gpu_gained.empty());
    cv::Mat gpu_expected = gpu_base.clone();
    for (int y = 0; y < gain_scene.out_h; ++y) {
        for (int x = gain_scene.left_cols; x < gain_scene.out_w; ++x) {
            const cv::Vec3b in = gpu_base.at<cv::Vec3b>(y, x);
            gpu_expected.at<cv::Vec3b>(y, x) =
                cv::Vec3b(hikquad::live::gainTableEntry(cam1[0], in[0]),
                          hikquad::live::gainTableEntry(cam1[1], in[1]),
                          hikquad::live::gainTableEntry(cam1[2], in[2]));
        }
    }
    CHECK(maxAbsDiff(gpu_gained, gpu_expected) == 0);

    const int cross_backend = maxAbsDiff(gained, gpu_gained);
    const int base_cross = maxAbsDiff(cpu_base, gpu_base);
    std::printf("test_live_gain: CPU vs GPU max|delta| base=%d gained=%d (limit 1)\n",
                base_cross, cross_backend);
    CHECK_MSG(base_cross <= 1, "CPU/GPU differ by more than 1 LSB without gain");
    CHECK_MSG(cross_backend <= 1, "CPU/GPU gain paths differ by more than 1 LSB");
}

void testBayerDemosaicEpilogue(const Scene& base_scene) {
    // The real pipeline feeds Bayer raw: the table must be applied to the
    // demosaiced bytes, so output(gain) == LUT(output(no gain)) per engine.
    Scene gain_scene = base_scene;
    gain_scene.dir = base_scene.dir + "-bayer-gain";
    writeScene(gain_scene);
    const std::array<double, 3> cam0{{1.05, 0.95, 1.10}};
    const std::array<double, 3> cam1{{1.20, 0.90, 1.05}};
    writeGain(gain_scene, {cam0, cam1}, {1.0, 1.0});

    const SyncedSet set = makeFrames(gain_scene, true);
    const cv::Mat base = runCpu(base_scene, set);
    const cv::Mat gained = runCpu(gain_scene, set);
    CHECK(countDiff(base, gained) > 0);

    for (int y = 0; y < gain_scene.out_h; ++y) {
        for (int x = 0; x < gain_scene.out_w; ++x) {
            const std::array<double, 3>& g = (x < gain_scene.left_cols) ? cam0 : cam1;
            const cv::Vec3b in = base.at<cv::Vec3b>(y, x);
            const cv::Vec3b out = gained.at<cv::Vec3b>(y, x);
            const cv::Vec3b want(hikquad::live::gainTableEntry(g[0], in[0]),
                                 hikquad::live::gainTableEntry(g[1], in[1]),
                                 hikquad::live::gainTableEntry(g[2], in[2]));
            if (out != want) {
                CHECK_MSG(false, "CPU Bayer gain mismatch at " + std::to_string(x) + "," +
                                     std::to_string(y));
                return;
            }
        }
    }

    if (hikquad::live::gpuStitchAvailable()) {
        const cv::Mat gpu_base = runGpu(base_scene, set);
        const cv::Mat gpu_gained = runGpu(gain_scene, set);
        CHECK(!gpu_base.empty());
        CHECK(!gpu_gained.empty());
        for (int y = 0; y < gain_scene.out_h; ++y) {
            for (int x = 0; x < gain_scene.out_w; ++x) {
                const std::array<double, 3>& g = (x < gain_scene.left_cols) ? cam0 : cam1;
                const cv::Vec3b in = gpu_base.at<cv::Vec3b>(y, x);
                const cv::Vec3b out = gpu_gained.at<cv::Vec3b>(y, x);
                const cv::Vec3b want(hikquad::live::gainTableEntry(g[0], in[0]),
                                     hikquad::live::gainTableEntry(g[1], in[1]),
                                     hikquad::live::gainTableEntry(g[2], in[2]));
                if (out != want) {
                    CHECK_MSG(false, "GPU Bayer gain mismatch at " + std::to_string(x) + "," +
                                         std::to_string(y));
                    return;
                }
            }
        }
    }
}

void testCameraLevelOverride(const Scene& base_scene) {
    // <lutRoot>/camera_k/gain.json must win over <lutRoot>/gain.json.
    Scene gain_scene = base_scene;
    gain_scene.dir = base_scene.dir + "-camera-gain";
    writeScene(gain_scene);
    writeGain(gain_scene, {{1.0, 1.0, 1.0}, {1.0, 1.0, 1.0}}, {1.0, 1.0});
    writeCameraGain(gain_scene, 1, 1.25, {{1.30, 0.85, 1.10}});

    GainTables tables;
    std::string error;
    CHECK(hikquad::live::loadGainTables(gain_scene.dir, gain_scene.cameras, &tables, &error));
    CHECK(tables.any);
    CHECK(tables.cameras[0].identity);
    CHECK(!tables.cameras[1].identity);
    CHECK(std::fabs(tables.cameras[1].bgr[0] - 1.30) < 1e-9);
    CHECK(std::fabs(tables.cameras[1].luma - 1.25) < 1e-9);
}

void run() {
    const std::string root = std::string(HIK_QUAD_SOURCE_DIR) + "/build-09-a/test-tmp";
    std::filesystem::create_directories(root);

    Scene base;
    base.dir = root + "/scene-gain-base";
    writeScene(base);

    testIdentityGains(base);
    testGainMatchesManualTable(base);
    testBayerDemosaicEpilogue(base);
    testCameraLevelOverride(base);
}

}  // namespace

TEST_MAIN("test_live_gain")
