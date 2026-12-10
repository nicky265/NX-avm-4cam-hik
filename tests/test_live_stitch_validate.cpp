// Unit tests for the load-time "weight > 0 but map = -1" hardening.
//
// The seam optimizer may hand the runtime a positive weight exactly where the
// camera's map is invalid; sampling that coordinate clamps to the sensor border
// and silently corrupts the seam. The engines must therefore refuse to start by
// default and only degrade when stitch.allow_invalid_weight_map is set.
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "hikquad/live/stitch.hpp"
#include "hikquad/live/stitch_gpu.hpp"
#include "hikquad/live/stitch_validate.hpp"
#include "test_common.hpp"
#include "test_stitch_scene.hpp"

using hikquad::live::InvalidWeightMapReport;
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

bool contains(const std::string& haystack, const std::string& needle) {
    return haystack.find(needle) != std::string::npos;
}

void testScanHelper() {
    cv::Mat mapx = cv::Mat::zeros(2, 4, CV_32F);
    cv::Mat mapy = cv::Mat::zeros(2, 4, CV_32F);
    cv::Mat weight = cv::Mat::zeros(2, 4, CV_32F);
    // Row 0: a normal covered pixel.
    mapx.at<float>(0, 0) = 5.0F;
    mapy.at<float>(0, 0) = 6.0F;
    weight.at<float>(0, 0) = 1.0F;
    // (2,1): weight 0.5 but both coordinates invalid (the defect).
    mapx.at<float>(1, 2) = -1.0F;
    mapy.at<float>(1, 2) = -1.0F;
    weight.at<float>(1, 2) = 0.5F;
    // (3,1): weight 0 with an invalid map is fine (outside the footprint).
    mapx.at<float>(1, 3) = -1.0F;
    mapy.at<float>(1, 3) = -1.0F;
    weight.at<float>(1, 3) = 0.0F;

    InvalidWeightMapReport report;
    const std::size_t found =
        hikquad::live::scanInvalidWeightMap(0, mapx, mapy, &weight, false, &report);
    CHECK(found == 1);
    CHECK(report.total == 1);
    CHECK(report.per_camera[0] == 1);
    CHECK(report.samples.size() == 1);
    if (!report.samples.empty()) {
        CHECK(report.samples[0].x == 2);
        CHECK(report.samples[0].y == 1);
    }
    // Reporting must not mutate the weights.
    CHECK(weight.at<float>(1, 2) == 0.5F);

    const std::string description = hikquad::live::describeInvalidWeightMap(report);
    CHECK(contains(description, "row 1"));
    CHECK(contains(description, "col 2"));
    CHECK(contains(description, "camera 0"));

    // Downgraded mode: same scan, but the offending weight is zeroed.
    InvalidWeightMapReport zeroed;
    const std::size_t found_zeroed =
        hikquad::live::scanInvalidWeightMap(0, mapx, mapy, &weight, true, &zeroed);
    CHECK(found_zeroed == 1);
    CHECK(weight.at<float>(1, 2) == 0.0F);
    CHECK(weight.at<float>(0, 0) == 1.0F);  // untouched
    CHECK(weight.at<float>(1, 3) == 0.0F);
}

void testCountWeightHoles() {
    cv::Mat sum = cv::Mat::ones(2, 4, CV_32F);
    CHECK(hikquad::live::countWeightHoles(sum) == 0);
    sum.at<float>(1, 1) = 0.0F;
    sum.at<float>(0, 3) = 5e-7F;  // below kWeightEpsilon
    CHECK(hikquad::live::countWeightHoles(sum) == 2);
}

void testEngineRefusesByDefault(const Scene& defective) {
    const SyncedSet set = makeFrames(defective, false);

    std::unique_ptr<StitchEngine> cpu = hikquad::live::createCpuStitchEngine();
    std::string error;
    CHECK(!cpu->configure(makeConfig(defective, false), &error));
    CHECK_MSG(contains(error, "Refusing to stitch"),
              "CPU configure error should refuse, got: " + error);
    CHECK_MSG(contains(error, "allow_invalid_weight_map"), "error should name the override");
    CHECK_MSG(contains(error, "row 1"), "error should include a sample location");
    std::printf("test_live_stitch_validate: CPU refusal: %s\n", error.c_str());

    if (!hikquad::live::gpuStitchAvailable()) {
        std::printf("test_live_stitch_validate: GPU backend unavailable (%s)\n",
                    hikquad::live::gpuStitchUnavailableReason().c_str());
        return;
    }
    std::unique_ptr<StitchEngine> gpu =
        hikquad::live::createGpuStitchEngine(hikquad::live::GpuStitchConfig{});
    std::string gpu_error;
    CHECK(!gpu->configure(makeConfig(defective, false), &gpu_error));
    CHECK_MSG(contains(gpu_error, "Refusing to stitch"),
              "GPU configure error should refuse, got: " + gpu_error);
    CHECK_MSG(contains(gpu_error, "row 1"), "GPU error should include a sample location");
    std::printf("test_live_stitch_validate: GPU refusal: %s\n", gpu_error.c_str());

    // The override must make the same scene configure and stitch.
    std::unique_ptr<StitchEngine> gpu_allowed =
        hikquad::live::createGpuStitchEngine(hikquad::live::GpuStitchConfig{});
    std::string allowed_error;
    CHECK(gpu_allowed->configure(makeConfig(defective, true), &allowed_error));
    if (!allowed_error.empty()) {
        std::printf("test_live_stitch_validate: unexpected GPU error: %s\n",
                    allowed_error.c_str());
    }
    cv::Mat gpu_out;
    CHECK(gpu_allowed->stitch(set, gpu_out, &allowed_error));
}

void testEngineZeroesAndRenormalizes(const Scene& defective) {
    const SyncedSet set = makeFrames(defective, false);

    std::unique_ptr<StitchEngine> cpu = hikquad::live::createCpuStitchEngine();
    StitchConfig config = makeConfig(defective, true);
    std::string error;
    CHECK(cpu->configure(config, &error));
    CHECK_MSG(error.empty(), "allow_invalid_weight_map should not be an error");

    cv::Mat out;
    CHECK(cpu->stitch(set, out, &error));
    CHECK(out.cols == defective.out_w && out.rows == defective.out_h);

    // Camera 0's half-weight at (2,1) was zeroed, so the renormalised blend is
    // pure camera 1: its map (5,3) in the source frame.
    const Frame& cam1 = set.frames[1];
    const cv::Vec3b expected = cam1.raw.ptr<cv::Vec3b>(3)[5];
    const cv::Vec3b actual = out.ptr<cv::Vec3b>(1)[2];
    CHECK_MSG(actual == expected,
              "pixel (2,1) should be camera 1 only after zeroing the invalid weight");
}

void testHoleIsNotSilent(const Scene& base) {
    // Camera 0 alone, with one pixel whose only contributor is invalid: after
    // zeroing, that pixel has sum(w) == 0 and must render black (the engine
    // warns; it must not crash or invent coverage).
    Scene scene = base;
    scene.dir = base.dir + "-hole";
    scene.cameras = 1;
    scene.invalid_map_pixel = false;
    writeScene(scene);

    // Rewrite camera 0's LUT so pixel (1,1) has weight 0.5 with an invalid map.
    hikquad::Lut lut = makeLut(scene, 0);
    lut.mapx.at<float>(1, 1) = -1.0F;
    lut.mapy.at<float>(1, 1) = -1.0F;
    lut.weight.at<float>(1, 1) = 0.5F;
    const std::filesystem::path camera_dir =
        std::filesystem::path(scene.dir) / "camera_0";
    hikquad::writeLutBin((camera_dir / "lut.bin").string(), lut, 0);
    hikquad::writeWeightBin((camera_dir / "weight.bin").string(), lut.weight, 0);

    const SyncedSet hole_set = makeFrames(scene, false);
    std::unique_ptr<StitchEngine> cpu = hikquad::live::createCpuStitchEngine();
    StitchConfig config = makeConfig(scene, true);
    std::string error;
    CHECK(cpu->configure(config, &error));
    cv::Mat out;
    CHECK(cpu->stitch(hole_set, out, &error));
    const cv::Vec3b hole = out.ptr<cv::Vec3b>(1)[1];
    CHECK_MSG(hole == cv::Vec3b(0, 0, 0), "an uncovered pixel must render black");
    // Neighbours stay covered.
    CHECK(out.ptr<cv::Vec3b>(0)[0] != cv::Vec3b(0, 0, 0));
}

void run() {
    const std::string root = std::string(HIK_QUAD_SOURCE_DIR) + "/build-09-a/test-tmp";
    std::filesystem::create_directories(root);

    Scene base;
    base.dir = root + "/scene-validate";
    writeScene(base);

    testScanHelper();
    testCountWeightHoles();

    Scene defective = base;
    defective.dir = root + "/scene-validate-defective";
    defective.invalid_map_pixel = true;
    writeScene(defective);

    testEngineRefusesByDefault(defective);
    testEngineZeroesAndRenormalizes(defective);
    testHoleIsNotSilent(base);
}

}  // namespace

TEST_MAIN("test_live_stitch_validate")
