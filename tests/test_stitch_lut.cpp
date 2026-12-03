// LUT normalization and weight-partition contract for the CPU stitcher.
//
// Covers:
//  * buildCylindricalLut returns a finite, non-negative weight map normalized to
//    max 1.0 per camera, with map == -1 exactly where weight == 0.
//  * write/read round trips and the load-time validation of weight.bin
//    (negative / non-finite values are rejected, max > 1 is normalized).
//  * CpuStitchEngine's cross-camera normalization: four cameras whose weights sum
//    to 2.0 must produce exactly the same panorama as weights summing to 1.0.
//
// Everything here is synthetic plus the shipped calibration directory; no GPU
// and no camera is required.

#include "test_common.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <string>
#include <system_error>
#include <unistd.h>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "hikquad/calib_io.hpp"
#include "hikquad/calibration.hpp"
#include "hikquad/live/frame.hpp"
#include "hikquad/live/stitch.hpp"
#include "hikquad/lut.hpp"
#include "hikquad/stitcher.hpp"

namespace {

std::string calibrationDir() {
#ifdef HIK_QUAD_CALIBRATION_DIR
    return HIK_QUAD_CALIBRATION_DIR;
#else
    return "../Calibration/2026-12-3_1";
#endif
}

/// Scratch directory removed on scope exit.
class TempDir {
public:
    explicit TempDir(const std::string& suffix) {
        path_ = std::filesystem::temp_directory_path() /
                ("hikquad_stitch_lut_" + suffix + "_" + std::to_string(::getpid()));
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
        std::filesystem::create_directories(path_, ec);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;

    std::string path() const {
        return path_.string();
    }
    std::string cameraDir(int camera) const {
        return (path_ / ("camera_" + std::to_string(camera))).string();
    }

private:
    std::filesystem::path path_;
};

void testBuilderNormalizesWeight() {
    const hikquad::Intrinsics intrinsics =
        hikquad::readIntrinsicsYml(calibrationDir() + "/camera_0/intrinsics.yml");
    const hikquad::Extrinsics extrinsics =
        hikquad::readExtrinsicsYml(calibrationDir() + "/camera_0/extrinsics.yml");

    const hikquad::Lut lut = hikquad::buildCylindricalLut(intrinsics, extrinsics, 256, 64, 180.0, 15.0);
    CHECK(lut.width == 256);
    CHECK(lut.height == 64);
    CHECK(lut.mapx.size() == cv::Size(256, 64));
    CHECK(lut.mapy.size() == cv::Size(256, 64));
    CHECK(lut.weight.size() == cv::Size(256, 64));
    CHECK(lut.mapx.type() == CV_32F);
    CHECK(lut.mapy.type() == CV_32F);
    CHECK(lut.weight.type() == CV_32F);
    CHECK(cv::checkRange(lut.mapx));
    CHECK(cv::checkRange(lut.mapy));
    CHECK(cv::checkRange(lut.weight));

    double min_weight = 0.0;
    double max_weight = 0.0;
    cv::minMaxLoc(lut.weight, &min_weight, &max_weight);
    CHECK(min_weight >= 0.0);
    CHECK_MSG(std::fabs(max_weight - 1.0) <= 1e-6,
              "max weight " + std::to_string(max_weight) + " is not normalized to 1.0");

    const int valid = cv::countNonZero(lut.weight > 0.0F);
    CHECK(valid > 0);
    CHECK(valid < lut.weight.rows * lut.weight.cols);
    // Weight and validity map are the same footprint: zero weight <=> map == -1.
    CHECK(cv::countNonZero(lut.mapx < 0.0F) == lut.weight.rows * lut.weight.cols - valid);
    CHECK(cv::countNonZero(lut.mapy < 0.0F) == lut.weight.rows * lut.weight.cols - valid);

    // Valid pixels project inside the source image.
    for (int y = 0; y < lut.height; ++y) {
        for (int x = 0; x < lut.width; ++x) {
            if (lut.weight.at<float>(y, x) <= 0.0F) {
                continue;
            }
            const float mx = lut.mapx.at<float>(y, x);
            const float my = lut.mapy.at<float>(y, x);
            if (!(mx >= 0.0F && mx <= intrinsics.width - 1 && my >= 0.0F &&
                  my <= intrinsics.height - 1)) {
                CHECK_MSG(false, "map out of bounds at " + std::to_string(x) + "," +
                                     std::to_string(y));
                y = lut.height;
                break;
            }
        }
    }
}

void testLutRoundTrip() {
    TempDir dir("roundtrip");
    hikquad::Lut lut;
    lut.width = 32;
    lut.height = 8;
    lut.mapx.create(lut.height, lut.width, CV_32F);
    lut.mapy.create(lut.height, lut.width, CV_32F);
    lut.weight.create(lut.height, lut.width, CV_32F);
    for (int y = 0; y < lut.height; ++y) {
        for (int x = 0; x < lut.width; ++x) {
            lut.mapx.at<float>(y, x) = static_cast<float>(x * 3 + 0.5);
            lut.mapy.at<float>(y, x) = static_cast<float>(y * 5 + 0.25);
            lut.weight.at<float>(y, x) = static_cast<float>(x) * 0.1F;
        }
    }
    const std::string path = dir.path() + "/lut.bin";
    hikquad::writeLutBin(path, lut, 2);

    const hikquad::Lut read = hikquad::readLutBin(path, 2);
    CHECK(read.width == lut.width);
    CHECK(read.height == lut.height);
    CHECK(cv::norm(read.mapx, lut.mapx, cv::NORM_INF) == 0.0);
    CHECK(cv::norm(read.mapy, lut.mapy, cv::NORM_INF) == 0.0);

    // A wrong camera index is rejected, not silently accepted.
    CHECK_THROWS_AS(hikquad::readLutBin(path, 1), std::runtime_error);
}

void testWeightValidation() {
    TempDir dir("weight_io");
    const std::string path = dir.path() + "/weight.bin";

    // max 2.0 -> read normalizes by max, so max becomes 1.0.
    cv::Mat weight(8, 16, CV_32F, cv::Scalar(2.0F));
    hikquad::writeWeightBin(path, weight, 0);
    cv::Mat read = hikquad::readWeightBin(path, 0);
    CHECK(read.size() == cv::Size(16, 8));
    CHECK(read.type() == CV_32F);
    double min_value = 0.0;
    double max_value = 0.0;
    cv::minMaxLoc(read, &min_value, &max_value);
    CHECK_MSG(std::fabs(max_value - 1.0) <= 1e-6,
              "readWeightBin did not normalize max weight, got " + std::to_string(max_value));

    // A normalized map (max <= 1) passes through untouched.
    cv::Mat quarter(4, 4, CV_32F, cv::Scalar(0.25F));
    hikquad::writeWeightBin(path, quarter, 0);
    read = hikquad::readWeightBin(path, 0);
    CHECK(std::fabs(read.at<float>(0, 0) - 0.25F) <= 1e-6F);

    // Negative weights are rejected.
    cv::Mat negative(4, 4, CV_32F, cv::Scalar(0.5F));
    negative.at<float>(1, 1) = -0.5F;
    hikquad::writeWeightBin(path, negative, 0);
    CHECK_THROWS_AS(hikquad::readWeightBin(path, 0), std::runtime_error);

    // Non-finite weights are rejected.
    cv::Mat non_finite(4, 4, CV_32F, cv::Scalar(0.5F));
    non_finite.at<float>(0, 0) = std::numeric_limits<float>::quiet_NaN();
    hikquad::writeWeightBin(path, non_finite, 0);
    CHECK_THROWS_AS(hikquad::readWeightBin(path, 0), std::runtime_error);
}

hikquad::Intrinsics makeIntrinsics(int width, int height) {
    hikquad::Intrinsics intrinsics;
    intrinsics.model = hikquad::CameraModel::Pinhole;
    intrinsics.K = (cv::Mat_<double>(3, 3) << 50.0, 0.0, width * 0.5, 0.0, 50.0, height * 0.5, 0.0,
                    0.0, 1.0);
    intrinsics.D = cv::Mat::zeros(1, 4, CV_64F);
    intrinsics.width = width;
    intrinsics.height = height;
    intrinsics.view_count = 1;
    intrinsics.rms = 0.1;
    return intrinsics;
}

/// Build a synthetic 4-camera rig whose weights are a constant `scale` per
/// camera (so the per-pixel sum is 4*scale) and whose LUT samples the source at
/// integer coordinates, which makes bilinear sampling exact.
hikquad::Lut syntheticLut(int out_width, int out_height, float scale) {
    hikquad::Lut lut;
    lut.width = out_width;
    lut.height = out_height;
    lut.mapx.create(out_height, out_width, CV_32F);
    lut.mapy.create(out_height, out_width, CV_32F);
    lut.weight.create(out_height, out_width, CV_32F);
    for (int y = 0; y < out_height; ++y) {
        for (int x = 0; x < out_width; ++x) {
            lut.mapx.at<float>(y, x) = static_cast<float>(x * 4 + 2);
            lut.mapy.at<float>(y, x) = static_cast<float>(y * 6 + 3);
            lut.weight.at<float>(y, x) = scale;
        }
    }
    return lut;
}

void testEngineNormalizesCrossCameraWeights() {
    constexpr int kSourceWidth = 64;
    constexpr int kSourceHeight = 48;
    constexpr int kOutWidth = 16;
    constexpr int kOutHeight = 8;

    TempDir dir("engine");
    const hikquad::Lut lut = syntheticLut(kOutWidth, kOutHeight, 0.5F);  // sum == 2.0
    const hikquad::Intrinsics intrinsics = makeIntrinsics(kSourceWidth, kSourceHeight);
    std::vector<cv::Mat> sources;
    for (int camera = 0; camera < 4; ++camera) {
        sources.push_back(cv::Mat(kSourceHeight, kSourceWidth, CV_8UC3,
                                  cv::Scalar(10.0 + camera * 40.0, 20.0 + camera * 10.0,
                                             30.0 + camera * 20.0)));
        hikquad::writeIntrinsicsYml(dir.cameraDir(camera) + "/intrinsics.yml", intrinsics);
        hikquad::writeLutBin(dir.cameraDir(camera) + "/lut.bin", lut, camera);
        hikquad::writeWeightBin(dir.cameraDir(camera) + "/weight.bin", lut.weight, camera);
    }

    auto make_frame_set = [&sources](hikquad::live::SyncedSet& set) {
        set.frames.clear();
        for (int camera = 0; camera < 4; ++camera) {
            hikquad::live::Frame frame;
            frame.camera_index = camera;
            frame.sequence = static_cast<uint64_t>(camera);
            frame.width = sources[static_cast<std::size_t>(camera)].cols;
            frame.height = sources[static_cast<std::size_t>(camera)].rows;
            frame.format = hikquad::live::PixelFormat::BGR8;
            frame.raw = sources[static_cast<std::size_t>(camera)];
            set.frames.push_back(frame);
        }
    };
    hikquad::live::SyncedSet set;
    make_frame_set(set);

    hikquad::live::StitchConfig config;
    config.camera_count = 4;
    config.source_width = kSourceWidth;
    config.source_height = kSourceHeight;
    config.out_width = kOutWidth;
    config.out_height = kOutHeight;
    config.calibration_dir = dir.path();
    config.lut_dir = dir.path();

    auto stitch_with = [&]() {
        hikquad::live::CpuStitchEngine engine;
        std::string error;
        const bool configured = engine.configure(config, &error);
        CHECK_MSG(configured, error);
        cv::Mat panorama;
        const bool stitched = configured && engine.stitch(set, panorama, &error);
        CHECK_MSG(stitched, error);
        return panorama;
    };

    // weights sum to 2.0 -> the engine must divide by the per-pixel sum, i.e.
    // behave exactly like weights of 0.25 that sum to 1.0.
    const cv::Mat unnormalized = stitch_with();
    CHECK(unnormalized.size() == cv::Size(kOutWidth, kOutHeight));
    CHECK(unnormalized.type() == CV_8UC3);

    // Four constant sources with 0.25 weight each -> the plain average.
    const cv::Vec3b expected(70, 35, 60);  // B, G, R
    for (int y = 0; y < kOutHeight; ++y) {
        for (int x = 0; x < kOutWidth; ++x) {
            const cv::Vec3b pixel = unnormalized.at<cv::Vec3b>(y, x);
            if (std::abs(pixel[0] - expected[0]) > 1 || std::abs(pixel[1] - expected[1]) > 1 ||
                std::abs(pixel[2] - expected[2]) > 1) {
                CHECK_MSG(false, "unexpected blend at " + std::to_string(x) + "," +
                                     std::to_string(y) + ": " + std::to_string(pixel[0]) + "/" +
                                     std::to_string(pixel[1]) + "/" + std::to_string(pixel[2]));
                y = kOutHeight;
                break;
            }
        }
    }

    // Rewrite the weights as already normalized (0.25 each) and configure a
    // fresh engine: normalization must not change the output at all.
    const hikquad::Lut normalized = syntheticLut(kOutWidth, kOutHeight, 0.25F);
    for (int camera = 0; camera < 4; ++camera) {
        hikquad::writeWeightBin(dir.cameraDir(camera) + "/weight.bin", normalized.weight, camera);
    }
    const cv::Mat already_normalized = stitch_with();
    CHECK(already_normalized.size() == unnormalized.size());
    if (already_normalized.size() == unnormalized.size()) {
        CHECK(cv::norm(already_normalized, unnormalized, cv::NORM_INF) == 0.0);
    }

    // The legacy API consumes the given weights as-is; the same LUT set must
    // still produce the same panorama (the shipped LUTs are normalized).
    hikquad::StitchInput legacy_input;
    legacy_input.out_width = kOutWidth;
    legacy_input.out_height = kOutHeight;
    for (int camera = 0; camera < 4; ++camera) {
        legacy_input.images.push_back(sources[static_cast<std::size_t>(camera)]);
        legacy_input.mapx.push_back(normalized.mapx);
        legacy_input.mapy.push_back(normalized.mapy);
        legacy_input.weight.push_back(normalized.weight);
    }
    const cv::Mat legacy = hikquad::stitchFrames(legacy_input);
    CHECK(legacy.size() == unnormalized.size());
    if (legacy.size() == unnormalized.size()) {
        CHECK(cv::norm(legacy, unnormalized, cv::NORM_INF) == 0.0);
    }
}

}  // namespace

void run() {
    testBuilderNormalizesWeight();
    testLutRoundTrip();
    testWeightValidation();
    testEngineNormalizesCrossCameraWeights();
}

TEST_MAIN("test_stitch_lut")
