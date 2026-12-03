// dir03: CUDA stitch engine correctness. Skipped (exit 0) when the machine has
// no usable device, so the CPU-only build/CTest still passes everywhere.
#include "test_common.hpp"

#include <cmath>
#include <filesystem>
#include <string>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "hikquad/calib_io.hpp"
#include "hikquad/live/frame.hpp"
#include "hikquad/live/frame_source.hpp"
#include "hikquad/live/stitch_gpu.hpp"
#include "hikquad/lut.hpp"
#include "hikquad/stitcher.hpp"

namespace {

const char* kRoot = HIK_QUAD_SOURCE_DIR;
const char* kCalibration = HIK_QUAD_CALIBRATION_DIR;

double psnr(const cv::Mat& a, const cv::Mat& b) {
    if (a.size() != b.size() || a.type() != b.type()) {
        return 0.0;
    }
    double sum = 0.0;
    for (int y = 0; y < a.rows; ++y) {
        const std::uint8_t* pa = a.ptr<std::uint8_t>(y);
        const std::uint8_t* pb = b.ptr<std::uint8_t>(y);
        for (int x = 0; x < a.cols * a.channels(); ++x) {
            const double d = static_cast<double>(pa[x]) - static_cast<double>(pb[x]);
            sum += d * d;
        }
    }
    const double mse = sum / static_cast<double>(a.total() * a.channels());
    if (mse <= 0.0) {
        return 99.0;
    }
    return 10.0 * std::log10(255.0 * 255.0 / mse);
}

// Legacy (P1) CPU reference, independent of the live CPU engine that dir02 is
// rewriting: same LUT, same OpenCV demosaic, same normalised blend.
cv::Mat legacyStitch(const hikquad::live::SyncedSet& set, const std::string& calibration_dir,
                     int out_w, int out_h) {
    hikquad::StitchInput input;
    input.out_width = out_w;
    input.out_height = out_h;
    for (const hikquad::live::Frame& frame : set.frames) {
        const std::string camera_dir =
            calibration_dir + "/camera_" + std::to_string(frame.camera_index);
        const hikquad::Lut lut =
            hikquad::readLutBin(camera_dir + "/lut.bin", frame.camera_index);
        cv::Mat image;
        if (frame.raw.channels() == 1) {
            const int code = hikquad::live::openCvBayerCode(frame.format);
            CHECK(code >= 0);
            cv::cvtColor(frame.raw, image, code);
        } else {
            image = frame.raw;
        }
        input.images.push_back(image);
        input.mapx.push_back(lut.mapx);
        input.mapy.push_back(lut.mapy);
        input.weight.push_back(hikquad::readWeightBin(camera_dir + "/weight.bin",
                                                      frame.camera_index));
    }
    return hikquad::stitchFrames(input);
}

hikquad::live::SyncedSet syntheticSet(int width, int height, bool bayer) {
    hikquad::live::SyncedSet set;
    for (int camera = 0; camera < 4; ++camera) {
        cv::Mat scene(height, width, CV_8UC3);
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                scene.at<cv::Vec3b>(y, x) = cv::Vec3b(
                    static_cast<std::uint8_t>((x * 3 + camera * 40) & 0xFF),
                    static_cast<std::uint8_t>((y * 5 + camera * 25) & 0xFF),
                    static_cast<std::uint8_t>(((x + y) * 2 + camera * 60) & 0xFF));
            }
        }
        hikquad::live::Frame frame;
        frame.camera_index = camera;
        if (bayer) {
            // RGGB mosaic of BGR scene, as the camera would deliver it.
            frame.raw = cv::Mat(height, width, CV_8UC1);
            for (int y = 0; y < height; ++y) {
                for (int x = 0; x < width; ++x) {
                    const cv::Vec3b& p = scene.at<cv::Vec3b>(y, x);
                    std::uint8_t v = 0;
                    if ((y & 1) == 0 && (x & 1) == 0) {
                        v = p[2];  // R
                    } else if ((y & 1) == 1 && (x & 1) == 1) {
                        v = p[0];  // B
                    } else {
                        v = p[1];  // G
                    }
                    frame.raw.at<std::uint8_t>(y, x) = v;
                }
            }
            frame.format = hikquad::live::PixelFormat::BayerRG8;
        } else {
            frame.raw = scene;
            frame.format = hikquad::live::PixelFormat::BGR8;
        }
        frame.width = width;
        frame.height = height;
        set.frames.push_back(std::move(frame));
    }
    return set;
}

// A LUT that samples the whole (small) sensor, including border pixels and a
// few invalid entries, written in the same on-disk format the real one uses.
hikquad::Lut syntheticLut(int src_w, int src_h, int out_w, int out_h, int camera) {
    hikquad::Lut lut;
    lut.width = out_w;
    lut.height = out_h;
    lut.mapx = cv::Mat(out_h, out_w, CV_32F);
    lut.mapy = cv::Mat(out_h, out_w, CV_32F);
    lut.weight = cv::Mat(out_h, out_w, CV_32F);
    for (int y = 0; y < out_h; ++y) {
        for (int x = 0; x < out_w; ++x) {
            const float fx = 2.0F + static_cast<float>(x) * static_cast<float>(src_w - 5) /
                                        static_cast<float>(out_w - 1);
            const float fy = 2.0F + static_cast<float>(y) * static_cast<float>(src_h - 5) /
                                        static_cast<float>(out_h - 1);
            lut.mapx.at<float>(y, x) = fx;
            lut.mapy.at<float>(y, x) = fy;
            lut.weight.at<float>(y, x) = 0.25F;
        }
    }
    // A hole in every camera: invalid pixels must write black, not read a
    // stale neighbour. (A hole in one camera only would be blended away.)
    (void)camera;
    {
        for (int y = 0; y < out_h / 4; ++y) {
            for (int x = 0; x < out_w / 4; ++x) {
                lut.mapx.at<float>(y, x) = -1.0F;
                lut.weight.at<float>(y, x) = 0.0F;
            }
        }
    }
    return lut;
}

void writeSyntheticCalibration(const std::string& dir, int src_w, int src_h, int out_w,
                               int out_h) {
    std::filesystem::create_directories(dir);
    for (int camera = 0; camera < 4; ++camera) {
        const std::string camera_dir = dir + "/camera_" + std::to_string(camera);
        std::filesystem::create_directories(camera_dir);
        const hikquad::Lut lut = syntheticLut(src_w, src_h, out_w, out_h, camera);
        hikquad::writeLutBin(camera_dir + "/lut.bin", lut, camera);
        hikquad::writeWeightBin(camera_dir + "/weight.bin", lut.weight, camera);

        hikquad::Intrinsics intrinsics;
        intrinsics.model = hikquad::CameraModel::Fisheye;
        intrinsics.K = (cv::Mat_<double>(3, 3) << 100.0, 0.0, src_w * 0.5, 0.0, 100.0,
                        src_h * 0.5, 0.0, 0.0, 1.0);
        intrinsics.D = (cv::Mat_<double>(1, 4) << 0.0, 0.0, 0.0, 0.0);
        intrinsics.width = src_w;
        intrinsics.height = src_h;
        hikquad::writeIntrinsicsYml(camera_dir + "/intrinsics.yml", intrinsics);
    }
}

void testSynthetic(const hikquad::live::GpuStitchConfig& gpu_config, bool bayer) {
    const int src_w = 96;
    const int src_h = 64;
    const int out_w = 32;
    const int out_h = 16;
    const std::string dir = std::filesystem::temp_directory_path().string() +
                            "/hikquad_gpu_test_" + (bayer ? "bayer" : "bgr");
    std::filesystem::remove_all(dir);
    writeSyntheticCalibration(dir, src_w, src_h, out_w, out_h);

    auto engine = hikquad::live::createGpuStitchEngine(gpu_config);
    CHECK(engine != nullptr);
    if (engine == nullptr) {
        return;
    }
    CHECK(engine->available());

    hikquad::live::StitchConfig config;
    config.camera_count = 4;
    config.source_width = src_w;
    config.source_height = src_h;
    config.out_width = out_w;
    config.out_height = out_h;
    config.calibration_dir = dir;
    config.lut_dir = dir;
    std::string error;
    CHECK_MSG(engine->configure(config, &error), error);

    const hikquad::live::SyncedSet set = syntheticSet(src_w, src_h, bayer);
    cv::Mat panorama;
    CHECK_MSG(engine->stitch(set, panorama, &error), error);
    CHECK(panorama.size() == cv::Size(out_w, out_h));
    CHECK(panorama.type() == CV_8UC3);

    // Determinism: a second frame of the same input must give the same picture
    // (no stale accumulator, no per-frame re-allocation).
    cv::Mat second;
    CHECK_MSG(engine->stitch(set, second, &error), error);
    CHECK(cv::norm(panorama, second, cv::NORM_INF) == 0.0);

    // The LUT hole must be black, never a clamped edge sample.
    const cv::Vec3b hole = panorama.at<cv::Vec3b>(0, 0);
    CHECK(hole[0] == 0 && hole[1] == 0 && hole[2] == 0);

    const cv::Mat reference = legacyStitch(set, dir, out_w, out_h);
    const double quality = psnr(panorama, reference);
    std::cout << "  gpu " << (bayer ? "bayer" : "bgr") << " vs legacy: " << quality << " dB\n";
    CHECK_MSG(quality >= 35.0, "PSNR " + std::to_string(quality) + " dB < 35 dB");

    std::filesystem::remove_all(dir);
}

void testRealLut() {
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
    if (!source.waitFrameSet(set, std::chrono::milliseconds(2000))) {
        std::cout << "  replay frame unavailable, skipping real-LUT test\n";
        return;
    }
    CHECK(set.frames.size() == 4);

    hikquad::live::GpuStitchConfig gpu_config;
    gpu_config.streams = 2;
    auto engine = hikquad::live::createGpuStitchEngine(gpu_config);
    CHECK(engine != nullptr);
    if (engine == nullptr) {
        return;
    }
    hikquad::live::StitchConfig config;
    config.camera_count = 4;
    config.source_width = 3072;
    config.source_height = 2048;
    config.out_width = 2048;
    config.out_height = 512;
    config.calibration_dir = kCalibration;
    std::string error;
    CHECK_MSG(engine->configure(config, &error), error);

    cv::Mat panorama;
    CHECK_MSG(engine->stitch(set, panorama, &error), error);
    CHECK(panorama.size() == cv::Size(2048, 512));
    CHECK(panorama.type() == CV_8UC3);

    const cv::Mat reference = legacyStitch(set, kCalibration, config.out_width,
                                           config.out_height);
    const double quality = psnr(panorama, reference);
    std::cout << "  gpu real LUT vs legacy: " << quality << " dB\n";
    CHECK_MSG(quality >= 35.0, "PSNR " + std::to_string(quality) + " dB < 35 dB");
}

}  // namespace

int main() {
    if (!hikquad::live::gpuStitchAvailable()) {
        std::cout << "test_gpu_stitch: skipped ("
                  << hikquad::live::gpuStitchUnavailableReason() << ")\n";
        return 0;
    }

    std::cout << "test_gpu_stitch: cuda device present\n";

    hikquad::live::GpuStitchConfig bayer_gpu;
    bayer_gpu.streams = 1;
    testSynthetic(bayer_gpu, true);

    hikquad::live::GpuStitchConfig bgr_pinned;
    bgr_pinned.streams = 2;
    bgr_pinned.use_pinned_host = true;
    testSynthetic(bgr_pinned, false);

    hikquad::live::GpuStitchConfig bgr_pageable;
    bgr_pageable.streams = 2;
    bgr_pageable.use_pinned_host = false;  // also exercise the pageable ring path
    testSynthetic(bgr_pageable, false);

    testRealLut();

    return test::finish("test_gpu_stitch");
}
