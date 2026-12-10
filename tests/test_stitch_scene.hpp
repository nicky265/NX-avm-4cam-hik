// Synthetic stitch scene used by the runtime gain / hardening unit tests.
//
// The scene is deliberately tiny and exact: every output pixel samples the
// centre of one source pixel through an integer map with weight 1.0, so an
// output pixel is literally one demosaiced source byte. That makes "output with
// gain == manual LUT application" an exact byte comparison instead of a fuzzy
// image-difference test.
//
// Two cameras split the output in half: camera 0 covers output columns
// [0, left_cols), camera 1 the rest. Each camera maps its half into its own
// source half, so a wrong camera/weight pairing shows up immediately.
#pragma once

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "hikquad/calib_io.hpp"
#include "hikquad/live/frame.hpp"
#include "hikquad/lut.hpp"

namespace testscene {

namespace fs = std::filesystem;

using hikquad::live::Frame;
using hikquad::live::SyncedSet;

struct Scene {
    std::string dir;
    int cameras = 2;
    int src_w = 64;
    int src_h = 48;
    int out_w = 32;
    int out_h = 16;
    // Output columns [0, left_cols) are served by camera 0.
    int left_cols = 16;
    // When true, output pixel (2,1) carries weight 0.5 from camera 0 whose map
    // is -1 (the "weight > 0 but map = -1" defect the engines must reject).
    bool invalid_map_pixel = false;
};

inline void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

inline std::string cameraDir(const Scene& scene, int camera) {
    return (fs::path(scene.dir) / ("camera_" + std::to_string(camera))).string();
}

/// Intrinsics for one camera. Only the image size matters to the engines (they
/// derive the raw frame size and validate the LUT against it).
inline void writeIntrinsics(const Scene& scene, int camera) {
    hikquad::Intrinsics intrinsics;
    intrinsics.width = scene.src_w;
    intrinsics.height = scene.src_h;
    intrinsics.K = cv::Mat::eye(3, 3, CV_64F);
    intrinsics.K.at<double>(0, 0) = 0.7 * scene.src_w;
    intrinsics.K.at<double>(1, 1) = 0.7 * scene.src_w;
    intrinsics.K.at<double>(0, 2) = 0.5 * scene.src_w;
    intrinsics.K.at<double>(1, 2) = 0.5 * scene.src_h;
    intrinsics.D = cv::Mat::zeros(1, 4, CV_64F);
    hikquad::writeIntrinsicsYml((fs::path(cameraDir(scene, camera)) / "intrinsics.yml").string(),
                                intrinsics);
}

/// Integer map for one camera: its output half maps onto its own source half
/// with map = (2x+1, 2y+1) and weight 1.0; the other half is inert
/// (map = -1, weight = 0).
inline hikquad::Lut makeLut(const Scene& scene, int camera) {
    hikquad::Lut lut;
    lut.width = scene.out_w;
    lut.height = scene.out_h;
    lut.mapx = cv::Mat(scene.out_h, scene.out_w, CV_32F);
    lut.mapy = cv::Mat(scene.out_h, scene.out_w, CV_32F);
    lut.weight = cv::Mat(scene.out_h, scene.out_w, CV_32F);
    for (int y = 0; y < scene.out_h; ++y) {
        float* mx = lut.mapx.ptr<float>(y);
        float* my = lut.mapy.ptr<float>(y);
        float* w = lut.weight.ptr<float>(y);
        for (int x = 0; x < scene.out_w; ++x) {
            const bool active = (camera == 0) ? (x < scene.left_cols) : (x >= scene.left_cols);
            if (active) {
                mx[x] = static_cast<float>(2 * x + 1);
                my[x] = static_cast<float>(2 * y + 1);
                w[x] = 1.0F;
            } else {
                mx[x] = -1.0F;
                my[x] = -1.0F;
                w[x] = 0.0F;
            }
        }
    }
    if (scene.invalid_map_pixel && camera == 0) {
        // Positive weight pointing at an out-of-range sample: exactly the
        // defect the configure-time hardening has to catch.
        lut.mapx.at<float>(1, 2) = -1.0F;
        lut.mapy.at<float>(1, 2) = -1.0F;
        lut.weight.at<float>(1, 2) = 0.5F;
        // Keep the other half's share so the pair still covers the pixel.
        lut.weight.at<float>(1, 2) = 0.5F;
    }
    if (scene.invalid_map_pixel && camera == 1) {
        lut.mapx.at<float>(1, 2) = 5.0F;
        lut.mapy.at<float>(1, 2) = 3.0F;
        lut.weight.at<float>(1, 2) = 0.5F;
    }
    return lut;
}

/// (Re)create the scene directory: per camera intrinsics + lut.bin + weight.bin.
inline void writeScene(Scene& scene) {
    std::error_code ec;
    fs::remove_all(scene.dir, ec);
    fs::create_directories(scene.dir, ec);
    for (int camera = 0; camera < scene.cameras; ++camera) {
        const fs::path dir = cameraDir(scene, camera);
        fs::create_directories(dir, ec);
        writeIntrinsics(scene, camera);
        const hikquad::Lut lut = makeLut(scene, camera);
        hikquad::writeLutBin((dir / "lut.bin").string(), lut, camera);
        hikquad::writeWeightBin((dir / "weight.bin").string(), lut.weight, camera);
    }
}

/// Root-level gain.json (per_camera array), BGR order per camera.
inline void writeGain(const Scene& scene, const std::vector<std::array<double, 3>>& bgr,
                      const std::vector<double>& luma) {
    std::string json = "{\n  \"version\": 1,\n  \"domain\": \"linear_srgb\",\n";
    json += "  \"reference_camera\": 0,\n  \"normalization\": \"median1\",\n";
    json += "  \"flat_field\": null,\n  \"per_camera\": [\n";
    for (std::size_t camera = 0; camera < bgr.size(); ++camera) {
        char buffer[512];
        std::snprintf(buffer, sizeof(buffer),
                      "    {\"camera\": %zu, \"gain_luma_linear\": %.17g, "
                      "\"gain_bgr_linear\": [%.17g, %.17g, %.17g], "
                      "\"source\": \"unit_test\", \"inliers\": 0, \"closure_residual\": 0.0}%s\n",
                      camera, camera < luma.size() ? luma[camera] : 1.0, bgr[camera][0],
                      bgr[camera][1], bgr[camera][2],
                      (camera + 1 == bgr.size()) ? "" : ",");
        json += buffer;
    }
    json += "  ]\n}\n";
    std::FILE* file = std::fopen((fs::path(scene.dir) / "gain.json").string().c_str(), "wb");
    require(file != nullptr, "cannot create gain.json");
    std::fwrite(json.data(), 1, json.size(), file);
    std::fclose(file);
}

/// camera_<k>/gain.json for a single camera (takes precedence over the root one).
inline void writeCameraGain(const Scene& scene, int camera, double luma,
                            const std::array<double, 3>& bgr) {
    char buffer[512];
    std::snprintf(buffer, sizeof(buffer),
                  "{\n  \"version\": 1,\n  \"per_camera\": [\n"
                  "    {\"camera\": %d, \"gain_luma_linear\": %.17g, "
                  "\"gain_bgr_linear\": [%.17g, %.17g, %.17g]}\n  ]\n}\n",
                  camera, luma, bgr[0], bgr[1], bgr[2]);
    std::FILE* file =
        std::fopen((fs::path(cameraDir(scene, camera)) / "gain.json").string().c_str(), "wb");
    require(file != nullptr, "cannot create camera gain.json");
    std::fwrite(buffer, 1, std::string(buffer).size(), file);
    std::fclose(file);
}

/// One synced frame set. `bayer` selects BayerRG8 (exercises the demosaic
/// epilogue) instead of BGR8 (exercises the plain-copy path).
inline SyncedSet makeFrames(const Scene& scene, bool bayer) {
    SyncedSet set;
    set.pair_ok = true;
    set.frames.reserve(static_cast<std::size_t>(scene.cameras));
    for (int camera = 0; camera < scene.cameras; ++camera) {
        const int offset = 7 * camera;
        Frame frame;
        frame.camera_index = camera;
        frame.serial = "SIM" + std::to_string(camera);
        frame.width = scene.src_w;
        frame.height = scene.src_h;
        if (bayer) {
            frame.format = hikquad::live::PixelFormat::BayerRG8;
            frame.raw = cv::Mat(scene.src_h, scene.src_w, CV_8UC1);
            for (int y = 0; y < scene.src_h; ++y) {
                std::uint8_t* row = frame.raw.ptr<std::uint8_t>(y);
                for (int x = 0; x < scene.src_w; ++x) {
                    row[x] = static_cast<std::uint8_t>((x * 3 + y * 5 + offset * 4) & 0xFF);
                }
            }
        } else {
            frame.format = hikquad::live::PixelFormat::BGR8;
            frame.raw = cv::Mat(scene.src_h, scene.src_w, CV_8UC3);
            for (int y = 0; y < scene.src_h; ++y) {
                cv::Vec3b* row = frame.raw.ptr<cv::Vec3b>(y);
                for (int x = 0; x < scene.src_w; ++x) {
                    row[x][0] = static_cast<std::uint8_t>((x * 2 + offset) & 0xFF);
                    row[x][1] = static_cast<std::uint8_t>((y * 3 + 40 + offset) & 0xFF);
                    row[x][2] = static_cast<std::uint8_t>((x + y + 90 + offset) & 0xFF);
                }
            }
        }
        set.frames.push_back(std::move(frame));
    }
    return set;
}

}  // namespace testscene
