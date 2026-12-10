// bench_stitch (dir02 / P2): CPU stitching benchmark.
//
// The replay decoder needs ~85 ms per frame, so this tool preloads four
// full-resolution stills from data/replay/fullres_frames and loops over them.
// It reports, for the new CpuStitchEngine and for the strict P1 algorithm:
//   * wall-clock total and per-phase P50/P95 (demosaic / remap / blend),
//   * fps from the engine P50,
//   * process RSS growth,
//   * heap allocation calls per frame (interposed malloc/free + new/delete),
//   * PSNR and max absolute error of the engine output against the strict P1
//     reference (and of the current legacy hikquad::stitchFrames against it).
//
// Build: it is picked up automatically by tools/CMakeLists.txt.
// Usage:
//   ./build-dir02/tools/bench_stitch [--iters N] [--warmup N] [--bayer]
//                                    [--frames DIR] [--calibration DIR]
//                                    [--json PATH] [--dynamic-seam] [--delay-frames N]
//                                    [--live-config CONFIG.json]
// --bayer synthesizes a BayerRG8 mosaic (RGGB) from the BGR stills, which is
// what the cameras deliver, so the demosaic path is measured and checked
// against a full-frame demosaic reference.

#include <malloc.h>
#include <unistd.h>

#include <cstddef>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <new>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "hikquad/calib_io.hpp"
#include "hikquad/live/frame.hpp"
#include "hikquad/live/config.hpp"
#include "hikquad/live/stitch.hpp"
#include "hikquad/live/stitch_gpu.hpp"
#include "hikquad/live/stitch_validate.hpp"
#include "hikquad/lut.hpp"
#include "hikquad/stitcher.hpp"

#ifdef HIK_QUAD_ENABLE_CUDA
#include <cuda_runtime.h>

#include "../src/live/gpu/gpu_stitch_internal.hpp"
#endif

// ---------------------------------------------------------------------------
// Heap allocation counter: interposing the libc allocator plus operator new.
// Only allocations that happen while g_count is set are counted, so the bench
// itself (preloading, reference buffers) does not pollute the numbers.
// ---------------------------------------------------------------------------
namespace {

std::atomic<bool> g_count_allocations{false};
std::atomic<long long> g_allocations{0};
std::atomic<long long> g_new_calls{0};

inline void noteAllocation() {
    if (g_count_allocations.load(std::memory_order_relaxed)) {
        g_allocations.fetch_add(1, std::memory_order_relaxed);
    }
}

extern "C" {
void* __libc_malloc(size_t);
void* __libc_calloc(size_t, size_t);
void* __libc_realloc(void*, size_t);
void* __libc_memalign(size_t, size_t);
void __libc_free(void*);
}


}  // namespace

extern "C" {
void* malloc(size_t size) {
    noteAllocation();
    return __libc_malloc(size);
}
void free(void* pointer) {
    __libc_free(pointer);
}
void* calloc(size_t count, size_t size) {
    noteAllocation();
    return __libc_calloc(count, size);
}
void* realloc(void* pointer, size_t size) {
    noteAllocation();
    return __libc_realloc(pointer, size);
}
void* memalign(size_t alignment, size_t size) {
    noteAllocation();
    return __libc_memalign(alignment, size);
}
void* aligned_alloc(size_t alignment, size_t size) {
    noteAllocation();
    return __libc_memalign(alignment, size);
}
int posix_memalign(void** result, size_t alignment, size_t size) {
    noteAllocation();
    *result = __libc_memalign(alignment, size);
    return *result == nullptr ? 12 /* ENOMEM */ : 0;
}
}

void* operator new(size_t size) {
    g_new_calls.fetch_add(1, std::memory_order_relaxed);
    void* pointer = std::malloc(size);  // the malloc interposer counts it
    if (pointer == nullptr) {
        throw std::bad_alloc();
    }
    return pointer;
}
void* operator new[](size_t size) {
    return operator new(size);
}
void operator delete(void* pointer) noexcept {
    std::free(pointer);
}
void operator delete[](void* pointer) noexcept {
    std::free(pointer);
}
void operator delete(void* pointer, size_t) noexcept {
    std::free(pointer);
}
void operator delete[](void* pointer, size_t) noexcept {
    std::free(pointer);
}
void* operator new(size_t size, std::align_val_t alignment) {
    (void)alignment;  // over-aligned allocations are rare and counted via malloc
    return operator new(size);
}
void* operator new[](size_t size, std::align_val_t alignment) {
    (void)alignment;
    return operator new(size);
}
void operator delete(void* pointer, std::align_val_t) noexcept {
    std::free(pointer);
}
void operator delete[](void* pointer, std::align_val_t) noexcept {
    std::free(pointer);
}

namespace {

using Clock = std::chrono::steady_clock;

double elapsedMs(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

struct Stats {
    double min = 0.0;
    double p50 = 0.0;
    double p95 = 0.0;
    double max = 0.0;
    double mean = 0.0;

    static Stats from(std::vector<double> samples) {
        Stats stats;
        if (samples.empty()) {
            return stats;
        }
        std::sort(samples.begin(), samples.end());
        stats.min = samples.front();
        stats.max = samples.back();
        stats.p50 = samples[samples.size() / 2];
        stats.p95 = samples[std::min(samples.size() - 1, static_cast<size_t>(samples.size() * 0.95))];
        double sum = 0.0;
        for (const double value : samples) {
            sum += value;
        }
        stats.mean = sum / static_cast<double>(samples.size());
        return stats;
    }
};

long residentBytes() {
    std::ifstream statm("/proc/self/statm");
    long total_pages = 0;
    long resident_pages = 0;
    statm >> total_pages >> resident_pages;
    return resident_pages * static_cast<long>(::sysconf(_SC_PAGESIZE));
}

// Strict P1 reference: identical to the pre-P2 hikquad::stitchFrames, kept here
// so the benchmark compares against the algorithm that shipped, not against the
// rewrite it is validating.
struct ReferenceTimings {
    double remap_ms = 0.0;
    double blend_ms = 0.0;
};

cv::Mat referenceStitch(const hikquad::StitchInput& input, ReferenceTimings* timings) {
    const auto remap_begin = Clock::now();
    cv::Mat accum = cv::Mat::zeros(input.out_height, input.out_width, CV_32FC3);
    cv::Mat weight_sum = cv::Mat::zeros(input.out_height, input.out_width, CV_32F);
    for (size_t i = 0; i < input.images.size(); ++i) {
        cv::Mat warped;
        cv::remap(input.images[i], warped, input.mapx[i], input.mapy[i], cv::INTER_LINEAR,
                  cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
        cv::Mat warped_f;
        warped.convertTo(warped_f, CV_32FC3);
        cv::Mat weight3;
        cv::merge(std::vector<cv::Mat>{input.weight[i], input.weight[i], input.weight[i]}, weight3);
        cv::multiply(warped_f, weight3, warped_f);
        cv::add(accum, warped_f, accum);
        cv::add(weight_sum, input.weight[i], weight_sum);
    }
    const auto blend_begin = Clock::now();

    cv::Mat panorama(input.out_height, input.out_width, CV_8UC3);
    for (int y = 0; y < input.out_height; ++y) {
        const float* weight_row = weight_sum.ptr<float>(y);
        const cv::Vec3f* accum_row = accum.ptr<cv::Vec3f>(y);
        uchar* dst = panorama.ptr<uchar>(y);
        for (int x = 0; x < input.out_width; ++x) {
            const float sum = weight_row[x];
            if (sum <= 1e-6F) {
                dst[3 * x + 0] = 0;
                dst[3 * x + 1] = 0;
                dst[3 * x + 2] = 0;
                continue;
            }
            const cv::Vec3f value = accum_row[x] / sum;
            dst[3 * x + 0] = cv::saturate_cast<uchar>(value[0]);
            dst[3 * x + 1] = cv::saturate_cast<uchar>(value[1]);
            dst[3 * x + 2] = cv::saturate_cast<uchar>(value[2]);
        }
    }
    const auto end = Clock::now();
    if (timings != nullptr) {
        timings->remap_ms = elapsedMs(remap_begin, blend_begin);
        timings->blend_ms = elapsedMs(blend_begin, end);
    }
    return panorama;
}

/// RGGB mosaic (what a BayerRG8 camera delivers) from a BGR still.
cv::Mat mosaicBayerRG8(const cv::Mat& bgr) {
    cv::Mat bayer(bgr.rows, bgr.cols, CV_8UC1);
    for (int y = 0; y < bgr.rows; ++y) {
        const uchar* row = bgr.ptr<uchar>(y);
        uchar* dst = bayer.ptr<uchar>(y);
        const bool even_row = (y % 2) == 0;
        for (int x = 0; x < bgr.cols; ++x) {
            const uchar b = row[3 * x + 0];
            const uchar g = row[3 * x + 1];
            const uchar r = row[3 * x + 2];
            const bool even_col = (x % 2) == 0;
            dst[x] = even_row ? (even_col ? r : g) : (even_col ? g : b);
        }
    }
    return bayer;
}

double litFraction(const cv::Mat& image) {
    cv::Mat gray;
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    return static_cast<double>(cv::countNonZero(gray)) / static_cast<double>(gray.total());
}

/// AVM run-directory mode: stitch straight from an avm_pipeline run directory
/// (camera_k/{intrinsics.yml,lut.bin,weight.bin,gain.json}) instead of the
/// 2048x512 dev calibration the legacy mode below is pinned to.
struct AvmOptions {
    bool enabled = false;
    std::string lut_root;
    std::string calib;
    int out_width = 0;
    int out_height = 0;
    std::string frames_dir = "data/replay/fullres_frames";
    int iterations = 30;
    int warmup = 3;
    std::string backend = "cpu";
    std::string save_path;
    std::string json_path;
    bool allow_invalid_weight_map = false;
    bool dynamic_seam = false;
    int delay_frames = 1;
    // Optional full live config: when set it supplies the stitch block
    // (dynamic_seam, adaptive_feather) and the calibration/lut roots.
    std::string live_config;
};

struct Options {
    int warmup = 10;
    std::string normalize_lut_out;
    int iters = 100;
    bool bayer = false;
    std::string frames_dir = "data/replay/fullres_frames";
    std::string calibration_dir = "../Calibration/2026-12-3_1";
    std::string json_path;
    AvmOptions avm;
};

bool parseArgs(int argc, char** argv, Options& options) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", name);
                return nullptr;
            }
            return argv[++i];
        };
        if (arg == "--iters") {
            const char* value = next("--iters");
            if (value == nullptr) return false;
            options.iters = std::max(1, std::atoi(value));
        } else if (arg == "--warmup") {
            const char* value = next("--warmup");
            if (value == nullptr) return false;
            options.warmup = std::max(0, std::atoi(value));
        } else if (arg == "--bayer") {
            options.bayer = true;
        } else if (arg == "--frames") {
            const char* value = next("--frames");
            if (value == nullptr) return false;
            options.frames_dir = value;
            options.avm.frames_dir = value;
        } else if (arg == "--calibration") {
            const char* value = next("--calibration");
            if (value == nullptr) return false;
            options.calibration_dir = value;
        } else if (arg == "--normalize-lut") {
            const char* value = next("--normalize-lut");
            if (value == nullptr) return false;
            options.normalize_lut_out = value;
        } else if (arg == "--lut-root") {
            const char* value = next("--lut-root");
            if (value == nullptr) return false;
            options.avm.enabled = true;
            options.avm.lut_root = value;
        } else if (arg == "--calib") {
            const char* value = next("--calib");
            if (value == nullptr) return false;
            options.avm.enabled = true;
            options.avm.calib = value;
        } else if (arg == "--out-width") {
            const char* value = next("--out-width");
            if (value == nullptr) return false;
            options.avm.enabled = true;
            options.avm.out_width = std::atoi(value);
        } else if (arg == "--out-height") {
            const char* value = next("--out-height");
            if (value == nullptr) return false;
            options.avm.enabled = true;
            options.avm.out_height = std::atoi(value);
        } else if (arg == "--iterations") {
            const char* value = next("--iterations");
            if (value == nullptr) return false;
            options.avm.enabled = true;
            options.avm.iterations = std::max(1, std::atoi(value));
            options.iters = options.avm.iterations;
        } else if (arg == "--backend") {
            const char* value = next("--backend");
            if (value == nullptr) return false;
            options.avm.enabled = true;
            options.avm.backend = value;
        } else if (arg == "--dynamic-seam") {
            options.avm.dynamic_seam = true;
        } else if (arg == "--delay-frames") {
            const char* value = next("--delay-frames");
            if (value == nullptr) {
                return false;
            }
            options.avm.delay_frames = std::atoi(value);
        } else if (arg == "--live-config") {
            const char* value = next("--live-config");
            if (value == nullptr) {
                return false;
            }
            options.avm.live_config = value;
        } else if (arg == "--allow-invalid-weight-map") {
            options.avm.enabled = true;
            options.avm.allow_invalid_weight_map = true;
        } else if (arg == "--save") {
            const char* value = next("--save");
            if (value == nullptr) return false;
            options.avm.enabled = true;
            options.avm.save_path = value;
        } else if (arg == "--json") {
            const char* value = next("--json");
            if (value == nullptr) return false;
            options.json_path = value;
            options.avm.json_path = value;
        } else if (arg == "-h" || arg == "--help") {
            std::printf(
                "usage: bench_stitch [--iters N] [--warmup N] [--bayer] [--frames DIR]\n"
                "                    [--calibration DIR] [--json PATH]\n"
                "                    [--normalize-lut OUTDIR]\n"
                "       bench_stitch --lut-root DIR [--calib DIR] [--out-width W]\n"
                "                    [--out-height H] [--frames DIR] [--iterations N]\n"
                "                    [--warmup N] [--backend cpu|gpu] [--save PNG]\n"
                "                    [--json PATH] [--dynamic-seam] [--delay-frames N]\n"
                "                    [--live-config CONFIG.json]\n"
                "  The --lut-root form benchmarks an avm_pipeline run directory: LUT,\n"
                "  weights and gain.json all come from DIR/camera_k/, intrinsics from\n"
                "  --calib (defaults to DIR). Output size is inferred from the LUT\n"
                "  header; 3072x2048 stills are centre-cropped to the calibrated size\n"
                "  and mosaic'd to BayerRG8 so demosaic is included. Reports stitch_ms\n"
                "  (p50/p95/max), upload_ms, total_ms, per-frame ms, active-camera\n"
                "  statistics, and writes one PNG with --save.\n"
                "  --allow-invalid-weight-map mirrors stitch.allow_invalid_weight_map:\n"
                "  without it, a LUT whose weight>0 sits on a map=-1 pixel is rejected.\n"
                "  --normalize-lut writes camera_N/{lut.bin,weight.bin} with unit-sum\n"
                "  weights to OUTDIR (input is left untouched) and exits.\n");
            return false;
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", arg.c_str());
            return false;
        }
    }
    return true;
}


/// Write a copy of the calibration LUTs whose four weight maps sum to 1.0 per
/// output pixel (the contract CpuStitchEngine enforces at configure time), so
/// the GPU direction has a guaranteeed-normalized LUT set to compare against.
int normalizeLutFiles(const std::string& calibration_dir, const std::string& output_dir) {
    constexpr int kCameras = 4;
    std::vector<hikquad::Lut> luts(static_cast<size_t>(kCameras));
    std::vector<cv::Mat> weights(static_cast<size_t>(kCameras));
    for (int camera = 0; camera < kCameras; ++camera) {
        const std::string dir = calibration_dir + "/camera_" + std::to_string(camera);
        try {
            luts[static_cast<size_t>(camera)] = hikquad::readLutBin(dir + "/lut.bin", camera);
            weights[static_cast<size_t>(camera)] =
                hikquad::readWeightBin(dir + "/weight.bin", camera);
        } catch (const std::exception& error) {
            std::fprintf(stderr, "cannot read calibration: %s\n", error.what());
            return 1;
        }
    }
    cv::Mat sum = cv::Mat::zeros(weights[0].size(), CV_32F);
    for (const cv::Mat& weight : weights) {
        if (weight.size() != sum.size()) {
            std::fprintf(stderr, "weight size mismatch\n");
            return 1;
        }
        sum += weight;
    }
    std::size_t bad = 0;
    double worst = 0.0;
    for (int y = 0; y < sum.rows; ++y) {
        const float* row = sum.ptr<float>(y);
        for (int x = 0; x < sum.cols; ++x) {
            const double deviation = std::fabs(static_cast<double>(row[x]) - 1.0);
            if (deviation > 1e-4) {
                ++bad;
                worst = std::max(worst, deviation);
            }
        }
    }
    std::printf("normalize-lut: %dx%d, %zu weights per pixel, |sum-1| > 1e-4 in %zu pixels (worst %.6f)\n",
                sum.cols, sum.rows, weights.size(), bad, worst);

    std::error_code ec;
    for (int camera = 0; camera < kCameras; ++camera) {
        const std::filesystem::path dir = std::filesystem::path(output_dir) / ("camera_" + std::to_string(camera));
        std::filesystem::create_directories(dir, ec);
        const std::string dir_string = dir.string();
        cv::Mat& weight = weights[static_cast<std::size_t>(camera)];
        for (int y = 0; y < weight.rows; ++y) {
            const float* sum_row = sum.ptr<float>(y);
            float* weight_row = weight.ptr<float>(y);
            for (int x = 0; x < weight.cols; ++x) {
                weight_row[x] = sum_row[x] > 1e-6F ? weight_row[x] / sum_row[x] : 0.0F;
            }
        }
        const std::filesystem::path source_dir =
            std::filesystem::path(calibration_dir) / ("camera_" + std::to_string(camera));
        for (const char* name : {"intrinsics.yml", "extrinsics.yml"}) {
            std::error_code copy_error;
            std::filesystem::copy_file(source_dir / name, dir / name,
                                       std::filesystem::copy_options::overwrite_existing,
                                       copy_error);
        }
        hikquad::writeLutBin(dir_string + "/lut.bin", luts[static_cast<std::size_t>(camera)], camera);
        hikquad::writeWeightBin(dir_string + "/weight.bin", weight, camera);
    }
    std::printf("normalize-lut: wrote %s/camera_{0..3}/{lut.bin,weight.bin}\n", output_dir.c_str());
    return 0;
}

void printStats(const char* label, const Stats& stats, const char* unit = "ms") {
    std::printf("  %-16s min %8.2f  P50 %8.2f  P95 %8.2f  mean %8.2f %s\n", label, stats.min,
                stats.p50, stats.p95, stats.mean, unit);
}

// ---------------------------------------------------------------------------
// AVM run-directory benchmark mode.
// ---------------------------------------------------------------------------
struct AvmActiveStats {
    long long pixels = 0;
    long long invalid_weight_map = 0;
    std::array<long long, 9> hist{};
    double mean = 0.0;
};

cv::Mat cropTo(const cv::Mat& image, int width, int height) {
    if (image.cols == width && image.rows == height) {
        return image;
    }
    if (image.cols < width || image.rows < height) {
        return cv::Mat();
    }
    const int x0 = (image.cols - width) / 2;
    const int y0 = (image.rows - height) / 2;
    return image(cv::Rect(x0, y0, width, height));
}

/// How many cameras contribute to each output pixel. This is the geometric
/// "active camera count": weights are already truncated (w < 1e-3 -> 0) by the
/// offline blend, so a seam-optimised LUT typically has 1-2 active cameras per
/// pixel while a pure ramp has 2-3. More active cameras means more texture/LDG
/// samplers per output pixel.
/// Fallback for run directories written without weight.bin: 0/1 weights from
/// the valid map (same rule as apps/hik_quad_stitch.cpp). The engine then
/// renormalizes, so this is only for LUT-only timing runs.
cv::Mat avmWeightFromLut(const hikquad::Lut& lut) {
    cv::Mat weight(lut.mapx.size(), CV_32F, cv::Scalar(0.0F));
    for (int y = 0; y < lut.mapx.rows; ++y) {
        const float* mx = lut.mapx.ptr<float>(y);
        const float* my = lut.mapy.ptr<float>(y);
        float* w = weight.ptr<float>(y);
        for (int x = 0; x < lut.mapx.cols; ++x) {
            w[x] = (mx[x] >= 0.0F && my[x] >= 0.0F) ? 1.0F : 0.0F;
        }
    }
    return weight;
}

bool measureActiveCameras(const std::string& lut_root, int cameras, int out_w, int out_h,
                          AvmActiveStats* stats, std::string* error) {
    std::vector<unsigned char> active(static_cast<size_t>(out_w) * static_cast<size_t>(out_h), 0);
    for (int camera = 0; camera < cameras; ++camera) {
        const std::string dir = lut_root + "/camera_" + std::to_string(camera);
        try {
            hikquad::Lut lut = hikquad::readLutBin(dir + "/lut.bin", camera);
            cv::Mat weight;
            if (std::filesystem::exists(dir + "/weight.bin")) {
                weight = hikquad::readWeightBin(dir + "/weight.bin", camera);
            } else {
                weight = avmWeightFromLut(lut);
            }
            if (weight.rows != out_h || weight.cols != out_w) {
                continue;
            }
            hikquad::live::InvalidWeightMapReport invalid;
            stats->invalid_weight_map += static_cast<long long>(hikquad::live::scanInvalidWeightMap(
                camera, lut.mapx, lut.mapy, &weight, false, &invalid));
            for (int y = 0; y < out_h; ++y) {
                const float* row = weight.ptr<float>(y);
                unsigned char* acc = active.data() + static_cast<size_t>(y) * static_cast<size_t>(out_w);
                for (int x = 0; x < out_w; ++x) {
                    if (row[x] >= 1e-3F) {
                        ++acc[x];
                    }
                }
            }
        } catch (const std::exception& e) {
            if (error != nullptr) {
                *error = std::string("active-camera scan: ") + e.what();
            }
            return false;
        }
    }
    double sum = 0.0;
    for (const unsigned char count : active) {
        ++stats->hist[std::min<size_t>(static_cast<size_t>(count), stats->hist.size() - 1)];
        sum += static_cast<double>(count);
    }
    stats->pixels = static_cast<long long>(active.size());
    stats->mean = stats->pixels == 0 ? 0.0 : sum / static_cast<double>(stats->pixels);
    return true;
}

int runAvmBench(AvmOptions options) {
    namespace fs = std::filesystem;

    if (options.lut_root.empty()) {
        std::fprintf(stderr, "error: --lut-root DIR is required\n");
        return 2;
    }
    const std::string lut_root = options.lut_root;
    const std::string calib = options.calib.empty() ? lut_root : options.calib;
    const std::string backend = options.backend == "gpu" ? "gpu" : "cpu";
    if (backend == "gpu") {
#ifdef HIK_QUAD_ENABLE_CUDA
        if (!hikquad::live::gpuStitchAvailable()) {
            std::fprintf(stderr, "error: --backend gpu requested but the GPU engine is unavailable: %s\n",
                         hikquad::live::gpuStitchUnavailableReason().c_str());
            return 2;
        }
#else
        std::fprintf(stderr, "error: this build has no CUDA backend (HIK_QUAD_ENABLE_CUDA=OFF)\n");
        return 2;
#endif
    }
    if (options.iterations < 1) {
        std::fprintf(stderr, "error: --iterations must be >= 1\n");
        return 2;
    }

    int cameras = 0;
    while (cameras < 8 &&
           fs::exists(fs::path(lut_root) / ("camera_" + std::to_string(cameras)) / "lut.bin")) {
        ++cameras;
    }
    if (cameras == 0) {
        std::fprintf(stderr, "error: %s holds no camera_*/lut.bin\n", lut_root.c_str());
        return 2;
    }

    hikquad::Lut lut0;
    try {
        lut0 = hikquad::readLutBin((fs::path(lut_root) / "camera_0" / "lut.bin").string(), 0);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: cannot read camera_0/lut.bin: %s\n", e.what());
        return 2;
    }
    int out_w = options.out_width > 0 ? options.out_width : lut0.width;
    int out_h = options.out_height > 0 ? options.out_height : lut0.height;
    if (out_w != lut0.width || out_h != lut0.height) {
        std::fprintf(stderr,
                     "error: --out-width/--out-height %dx%d do not match the LUT header %dx%d\n",
                     out_w, out_h, lut0.width, lut0.height);
        return 2;
    }
    if (out_w % 2 != 0) {
        // The fused kernel is a flat 1D map over out_w*out_h, and demosaic is
        // 2x2 aligned, so any size works; only the texture sampler benefits from
        // even dimensions. Keep the note instead of failing.
        std::fprintf(stderr, "note: out_width=%d is odd; supported, texture paths prefer even\n",
                     out_w);
    }

    int src_w = 0;
    int src_h = 0;
    try {
        const hikquad::Intrinsics intrinsics = hikquad::readIntrinsicsYml(
            (fs::path(calib) / "camera_0" / "intrinsics.yml").string());
        src_w = intrinsics.width;
        src_h = intrinsics.height;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: cannot read %s/camera_0/intrinsics.yml: %s\n", calib.c_str(),
                     e.what());
        return 2;
    }

    std::vector<hikquad::live::Frame> frames(static_cast<size_t>(cameras));
    std::vector<std::string> frame_paths;
    for (int camera = 0; camera < cameras; ++camera) {
        const std::string path =
            (fs::path(options.frames_dir) / ("cam" + std::to_string(camera) + ".png")).string();
        const cv::Mat image = cv::imread(path, cv::IMREAD_COLOR);
        if (image.empty()) {
            std::fprintf(stderr, "error: cannot read frame %s\n", path.c_str());
            return 2;
        }
        const cv::Mat cropped = cropTo(image, src_w, src_h);
        if (cropped.empty()) {
            std::fprintf(stderr, "error: %s is %dx%d but the calibration expects %dx%d\n",
                         path.c_str(), image.cols, image.rows, src_w, src_h);
            return 2;
        }
        hikquad::live::Frame& frame = frames[static_cast<size_t>(camera)];
        frame.camera_index = camera;
        frame.sequence = 0;
        frame.width = static_cast<std::uint32_t>(src_w);
        frame.height = static_cast<std::uint32_t>(src_h);
        frame.format = hikquad::live::PixelFormat::BayerRG8;
        frame.raw = mosaicBayerRG8(cropped);
        frame_paths.push_back(path);
    }
    hikquad::live::SyncedSet set;
    set.index = 0;
    set.frames = frames;
    set.pair_ok = true;
    set.skew_ms = 0.0;

    hikquad::live::StitchConfig config;
    config.camera_count = cameras;
    config.source_width = src_w;
    config.source_height = src_h;
    config.out_width = out_w;
    config.out_height = out_h;
    config.calibration_dir = calib;
    config.lut_dir = lut_root;
    config.allow_invalid_weight_map = options.allow_invalid_weight_map;
    if (options.dynamic_seam || !options.live_config.empty()) {
        if (!options.live_config.empty()) {
            try {
                const hikquad::live::LiveConfig live =
                    hikquad::live::loadLiveConfig(options.live_config);
                config.dynamic_seam = live.dynamic_seam;
                if (!live.adaptive_feather.alt_weight_file.empty()) {
                    config.adaptive_feather = live.adaptive_feather;
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "error: cannot load %s: %s\n",
                             options.live_config.c_str(), e.what());
                return 2;
            }
        }
        if (options.dynamic_seam) {
            config.dynamic_seam.enabled = true;
        }
        config.dynamic_seam.delay_frames = options.delay_frames;
    }

    struct AvmRunResult {
        bool ok = false;
        double configure_ms = 0.0;
        std::vector<double> stitch_ms;
        std::vector<double> upload_ms;
        std::vector<double> total_ms;
        std::vector<double> demosaic_ms;
        std::vector<double> blend_ms;
        std::vector<double> seam_downsample_ms, seam_energy_ms, seam_dp_ms;
        std::vector<double> seam_smooth_ms, seam_weight_ms, seam_upload_ms, seam_wait_ms;
        int seam_frames = 0;
        int seam_fallbacks = 0;
        cv::Mat out;
        long long checksum = 0;
    };

    // One configure + warmup + measure pass against a given LUT root. A lambda
    // so that the PVIG A/B below reuses the exact same code path.
    auto measure = [&](const std::string& lut_dir, AvmRunResult& result) -> bool {
        hikquad::live::StitchConfig local_config = config;
        local_config.lut_dir = lut_dir;
        std::unique_ptr<hikquad::live::StitchEngine> engine_holder;
        hikquad::live::CpuStitchEngine* cpu_engine = nullptr;
        if (backend == "gpu") {
            hikquad::live::GpuStitchConfig gpu_config;
            gpu_config.device_id = 0;
            gpu_config.use_pinned_host = true;
            gpu_config.streams = 1;
            engine_holder = hikquad::live::createGpuStitchEngine(gpu_config);
        } else {
            auto cpu = std::make_unique<hikquad::live::CpuStitchEngine>();
            cpu_engine = cpu.get();
            engine_holder = std::move(cpu);
        }
        hikquad::live::StitchEngine* engine = engine_holder.get();
#ifdef HIK_QUAD_ENABLE_CUDA
        if (backend == "gpu") {
            hikquad::live::gpu::gpuInternalSetTimingEnabled(true);
        }
#endif
        std::string error;
        const auto configure_begin = Clock::now();
        if (!engine->configure(local_config, &error)) {
            std::fprintf(stderr, "error: configure failed for %s: %s\n", lut_dir.c_str(),
                         error.c_str());
            return false;
        }
        result.configure_ms = elapsedMs(configure_begin, Clock::now());

        cv::Mat out;
        for (int iteration = 0; iteration < options.warmup; ++iteration) {
            if (!engine->stitch(set, out, &error)) {
                std::fprintf(stderr, "error: warmup stitch failed: %s\n", error.c_str());
                return false;
            }
        }
        result.stitch_ms.reserve(static_cast<size_t>(options.iterations));
        result.upload_ms.reserve(static_cast<size_t>(options.iterations));
        result.total_ms.reserve(static_cast<size_t>(options.iterations));
        for (int iteration = 0; iteration < options.iterations; ++iteration) {
            const auto begin = Clock::now();
            if (!engine->stitch(set, out, &error)) {
                std::fprintf(stderr, "error: stitch failed: %s\n", error.c_str());
                return false;
            }
            const double wall = elapsedMs(begin, Clock::now());
            result.stitch_ms.push_back(wall);
            if (backend == "gpu") {
#ifdef HIK_QUAD_ENABLE_CUDA
                hikquad::live::gpu::GpuStageTimers timers;
                if (hikquad::live::gpu::gpuInternalLastTimers(&timers) && timers.valid) {
                    result.upload_ms.push_back(timers.h2d_ms);
                    result.demosaic_ms.push_back(timers.demosaic_ms);
                    result.blend_ms.push_back(timers.fused_ms);
                    if (timers.seam_active) {
                        ++result.seam_frames;
                        result.seam_downsample_ms.push_back(timers.seam_downsample_ms);
                        result.seam_energy_ms.push_back(timers.seam_energy_ms);
                        result.seam_dp_ms.push_back(timers.seam_dp_ms);
                        result.seam_smooth_ms.push_back(timers.seam_smooth_ms);
                        result.seam_weight_ms.push_back(timers.seam_weight_ms);
                        result.seam_upload_ms.push_back(timers.seam_upload_ms);
                        result.seam_wait_ms.push_back(timers.seam_wait_ms);
                    }
                } else {
                    result.upload_ms.push_back(0.0);
                }
#endif
            } else {
                result.upload_ms.push_back(0.0);
                if (cpu_engine != nullptr) {
                    const hikquad::live::StitchTimings timings = cpu_engine->lastTimings();
                    result.demosaic_ms.push_back(timings.demosaic_ms);
                    result.blend_ms.push_back(timings.blend_ms);
                }
            }
            result.total_ms.push_back(wall);
        }
        result.out = out;
        for (int y = 0; y < out.rows; ++y) {
            const uchar* row = out.ptr<uchar>(y);
            for (int x = 0; x < out.cols * out.channels(); ++x) {
                result.checksum += row[x];
            }
        }
        result.ok = true;
        return true;
    };

    AvmRunResult primary;
    if (!measure(lut_root, primary)) {
        return 2;
    }
    const cv::Mat& out = primary.out;
    const double configure_ms = primary.configure_ms;
    const long long checksum = primary.checksum;
    std::vector<double>& stitch_ms = primary.stitch_ms;
    std::vector<double>& upload_ms = primary.upload_ms;
    std::vector<double>& total_ms = primary.total_ms;
    std::vector<double>& demosaic_ms = primary.demosaic_ms;
    std::vector<double>& blend_ms = primary.blend_ms;

    AvmActiveStats active;
    std::string active_error;
    if (!measureActiveCameras(lut_root, cameras, out_w, out_h, &active, &active_error)) {
        std::fprintf(stderr, "note: %s\n", active_error.c_str());
    }

    if (!options.save_path.empty()) {
        std::filesystem::path parent = fs::path(options.save_path).parent_path();
        if (!parent.empty()) {
            std::filesystem::create_directories(parent);
        }
        if (!cv::imwrite(options.save_path, out)) {
            std::fprintf(stderr, "error: cannot write %s\n", options.save_path.c_str());
        }
    }

    const Stats stitch_stats = Stats::from(stitch_ms);
    const Stats upload_stats = Stats::from(upload_ms);
    const Stats total_stats = Stats::from(total_ms);
    const Stats h2d_stats = Stats::from(upload_ms);  // h2d == upload for the GPU engine
    const Stats demosaic_stats = Stats::from(demosaic_ms);
    const Stats blend_stats = Stats::from(blend_ms);
    const double fps = stitch_stats.p50 > 0.0 ? 1000.0 / stitch_stats.p50 : 0.0;
    std::printf("bench_stitch (avm mode)\n");
    std::printf("  lut-root         %s\n", lut_root.c_str());
    std::printf("  calibration      %s\n", calib.c_str());
    std::printf("  backend          %s\n", backend.c_str());
    std::printf("  cameras          %d\n", cameras);
    std::printf("  source           %dx%d\n", src_w, src_h);
    std::printf("  output           %dx%d (%lld px)\n", out_w, out_h,
                static_cast<long long>(out_w) * out_h);
    std::printf("  invalid w/map    %lld  (allow_invalid_weight_map=%s)\n",
                active.invalid_weight_map, options.allow_invalid_weight_map ? "true" : "false");
    std::printf("  iterations       %d (warmup %d), configure %.1f ms\n", options.iterations,
                options.warmup, configure_ms);
    std::printf("  active cameras   mean %.3f  ", active.mean);
    for (size_t count = 0; count < active.hist.size(); ++count) {
        if (active.hist[count] == 0) {
            continue;
        }
        std::printf("%zu:%lld(%.1f%%) ", count, active.hist[count],
                    100.0 * static_cast<double>(active.hist[count]) /
                        static_cast<double>(active.pixels == 0 ? 1 : active.pixels));
    }
    std::printf("\n");
    printStats("stitch", stitch_stats);
    printStats("upload", upload_stats);
    printStats("total", total_stats);
    if (demosaic_stats.mean != 0.0) {
        printStats("demosaic", demosaic_stats);
        printStats("blend", blend_stats);
    }
    const bool seam_on = !primary.seam_downsample_ms.empty();
    std::printf("  dynamic seam     %s", seam_on ? "on" : "off");
    if (config.dynamic_seam.enabled) {
        std::printf(" (grid_div=%d delay=%d interval=%d)", config.dynamic_seam.grid_div,
                    config.dynamic_seam.delay_frames, config.dynamic_seam.interval_frames);
    }
    std::printf("\n");
    if (seam_on) {
        printStats("seam downsample", Stats::from(primary.seam_downsample_ms));
        printStats("seam energy", Stats::from(primary.seam_energy_ms));
        printStats("seam dp", Stats::from(primary.seam_dp_ms));
        printStats("seam smooth", Stats::from(primary.seam_smooth_ms));
        printStats("seam weight", Stats::from(primary.seam_weight_ms));
        printStats("seam upload", Stats::from(primary.seam_upload_ms));
        printStats("seam wait", Stats::from(primary.seam_wait_ms));
        std::printf("  %-16s %8d solved / %d iterations\n", "seam frames",
                    primary.seam_frames, options.iterations);
    }
    std::printf("  %-16s %8.2f fps\n", "fps (stitch p50)", fps);
    if (!options.save_path.empty()) {
        std::printf("  saved            %s\n", options.save_path.c_str());
    }

    std::ostringstream json;
    json.precision(6);
    json << std::fixed;
    json << "{\"tool\":\"bench_stitch\",\"mode\":\"avm\",\"lut_root\":\"" << lut_root
         << "\",\"calibration\":\"" << calib << "\",\"backend\":\"" << backend
         << "\",\"camera_count\":" << cameras << ",\"source_width\":" << src_w
         << ",\"source_height\":" << src_h << ",\"out_width\":" << out_w
         << ",\"out_height\":" << out_h << ",\"iterations\":" << options.iterations
         << ",\"warmup\":" << options.warmup << ",\"configure_ms\":" << configure_ms << ",\"stitch_ms\":{\"p50\":"
         << stitch_stats.p50 << ",\"p95\":" << stitch_stats.p95 << ",\"max\":" << stitch_stats.max
         << ",\"min\":" << stitch_stats.min << ",\"mean\":" << stitch_stats.mean
         << "},\"upload_ms\":{\"p50\":" << upload_stats.p50 << ",\"p95\":" << upload_stats.p95
         << "},\"total_ms\":{\"p50\":" << total_stats.p50 << ",\"p95\":" << total_stats.p95
         << "},\"fps\":" << fps << ",\"per_frame_ms\":[";
    for (size_t i = 0; i < stitch_ms.size(); ++i) {
        json << (i == 0 ? "" : ",") << stitch_ms[i];
    }
    json << "],\"gpu_stages_ms\":{\"h2d_p50\":" << h2d_stats.p50
         << ",\"demosaic_p50\":" << demosaic_stats.p50 << ",\"fused_p50\":" << blend_stats.p50
         << "},\"invalid_weight_map\":" << active.invalid_weight_map
         << ",\"active_cameras\":{\"mean\":" << active.mean << ",\"pixels\":" << active.pixels
         << ",\"hist\":[";
    for (size_t i = 0; i < active.hist.size(); ++i) {
        json << (i == 0 ? "" : ",") << active.hist[i];
    }
    json << "]},\"dynamic_seam\":{\"enabled\":" << (config.dynamic_seam.enabled ? "true" : "false")
         << ",\"grid_div\":" << config.dynamic_seam.grid_div
         << ",\"delay_frames\":" << config.dynamic_seam.delay_frames
         << ",\"interval_frames\":" << config.dynamic_seam.interval_frames
         << ",\"solved_frames\":" << primary.seam_frames << ",\"stages_ms\":{";
    if (seam_on) {
        const Stats ds = Stats::from(primary.seam_downsample_ms);
        const Stats en = Stats::from(primary.seam_energy_ms);
        const Stats dp = Stats::from(primary.seam_dp_ms);
        const Stats sm = Stats::from(primary.seam_smooth_ms);
        const Stats ww = Stats::from(primary.seam_weight_ms);
        const Stats up = Stats::from(primary.seam_upload_ms);
        const Stats wt = Stats::from(primary.seam_wait_ms);
        json << "\"downsample_p50\":" << ds.p50 << ",\"downsample_p95\":" << ds.p95
             << ",\"energy_p50\":" << en.p50 << ",\"energy_p95\":" << en.p95
             << ",\"dp_p50\":" << dp.p50 << ",\"dp_p95\":" << dp.p95
             << ",\"smooth_p50\":" << sm.p50 << ",\"weight_p50\":" << ww.p50
             << ",\"upload_p50\":" << up.p50 << ",\"wait_p50\":" << wt.p50;
    }
    json << "}},\"checksum\":" << checksum << "}";
    std::printf("  json %s\n", json.str().c_str());
    if (!options.json_path.empty()) {
        std::ofstream file(options.json_path);
        if (file) {
            file << json.str() << "\n";
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    Options options;
    if (!parseArgs(argc, argv, options)) {
        return 1;
    }

    if (!options.normalize_lut_out.empty()) {
        return normalizeLutFiles(options.calibration_dir, options.normalize_lut_out);
    }

    if (options.avm.enabled) {
        options.avm.warmup = options.avm.warmup > 0 ? options.avm.warmup : options.warmup;
        return runAvmBench(options.avm);
    }

    constexpr int kCameras = 4;
    const int out_width = 2048;
    const int out_height = 512;

    // Preload the four full-resolution stills once: replay decoding is far more
    // expensive than stitching, so it must not be measured here.
    std::vector<cv::Mat> bgr(static_cast<size_t>(kCameras));
    for (int camera = 0; camera < kCameras; ++camera) {
        const std::string path =
            options.frames_dir + "/cam" + std::to_string(camera) + ".png";
        bgr[static_cast<size_t>(camera)] = cv::imread(path, cv::IMREAD_COLOR);
        if (bgr[static_cast<size_t>(camera)].empty()) {
            std::fprintf(stderr, "cannot read %s\n", path.c_str());
            return 1;
        }
    }
    const int source_width = bgr[0].cols;
    const int source_height = bgr[0].rows;
    for (int camera = 1; camera < kCameras; ++camera) {
        if (bgr[static_cast<size_t>(camera)].size() != bgr[0].size()) {
            std::fprintf(stderr, "frame size mismatch: camera %d\n", camera);
            return 1;
        }
    }

    // Source images given to the engine and to the strict reference. In Bayer
    // mode the engine gets the mosaic and demosaics only its ROI, while the
    // reference gets a full-frame demosaic (the P1 input contract).
    std::vector<cv::Mat> bayer(static_cast<size_t>(kCameras));
    std::vector<cv::Mat> reference_source(static_cast<size_t>(kCameras));
    if (options.bayer) {
        for (int camera = 0; camera < kCameras; ++camera) {
            bayer[static_cast<size_t>(camera)] =
                mosaicBayerRG8(bgr[static_cast<size_t>(camera)]);
            cv::cvtColor(bayer[static_cast<size_t>(camera)],
                         reference_source[static_cast<size_t>(camera)],
                         cv::COLOR_BayerBG2BGR);  // equivalent RGGB
        }
    } else {
        for (int camera = 0; camera < kCameras; ++camera) {
            reference_source[static_cast<size_t>(camera)] = bgr[static_cast<size_t>(camera)];
        }
    }

    hikquad::StitchInput reference_input;
    reference_input.out_width = out_width;
    reference_input.out_height = out_height;
    for (int camera = 0; camera < kCameras; ++camera) {
        const std::string dir = options.calibration_dir + "/camera_" + std::to_string(camera);
        hikquad::Lut lut;
        try {
            lut = hikquad::readLutBin(dir + "/lut.bin", camera);
        } catch (const std::exception& error) {
            std::fprintf(stderr, "cannot read LUT: %s\n", error.what());
            return 1;
        }
        reference_input.images.push_back(reference_source[static_cast<size_t>(camera)]);
        reference_input.mapx.push_back(lut.mapx);
        reference_input.mapy.push_back(lut.mapy);
        try {
            reference_input.weight.push_back(hikquad::readWeightBin(dir + "/weight.bin", camera));
        } catch (const std::exception& error) {
            std::fprintf(stderr, "cannot read weight: %s\n", error.what());
            return 1;
        }
    }

    // A fair P1 baseline in Bayer mode: P1 demosaiced the whole frame inside
    // its pipeline, so that cost belongs to the reference total.
    std::vector<cv::Mat> full_demosaic(static_cast<size_t>(kCameras));
    if (options.bayer) {
        for (int camera = 0; camera < kCameras; ++camera) {
            full_demosaic[static_cast<size_t>(camera)].create(source_height, source_width, CV_8UC3);
        }
    }

    // Engine frames: the same raw views a live Frame would carry.
    std::vector<hikquad::live::Frame> frames(static_cast<size_t>(kCameras));
    hikquad::live::SyncedSet set;
    for (int camera = 0; camera < kCameras; ++camera) {
        hikquad::live::Frame& frame = frames[static_cast<size_t>(camera)];
        frame.camera_index = camera;
        frame.sequence = static_cast<uint64_t>(camera);
        frame.width = source_width;
        frame.height = source_height;
        if (options.bayer) {
            frame.format = hikquad::live::PixelFormat::BayerRG8;
            frame.raw = bayer[static_cast<size_t>(camera)];
        } else {
            frame.format = hikquad::live::PixelFormat::BGR8;
            frame.raw = bgr[static_cast<size_t>(camera)];
        }
        set.frames.push_back(frame);
    }

    hikquad::live::StitchConfig config;
    config.camera_count = kCameras;
    config.source_width = source_width;
    config.source_height = source_height;
    config.out_width = out_width;
    config.out_height = out_height;
    config.calibration_dir = options.calibration_dir;
    config.lut_dir = options.calibration_dir;

    hikquad::live::CpuStitchEngine engine;
    std::string error;
    if (!engine.configure(config, &error)) {
        std::fprintf(stderr, "CpuStitchEngine::configure failed: %s\n", error.c_str());
        return 1;
    }
    cv::Mat engine_out;
    cv::Mat reference_out;
    cv::Mat legacy_out;

    // Warm up both paths before timing anything.
    for (int i = 0; i < options.warmup; ++i) {
        if (!engine.stitch(set, engine_out, &error)) {
            std::fprintf(stderr, "CpuStitchEngine::stitch failed: %s\n", error.c_str());
            return 1;
        }
    }
    ReferenceTimings reference_timings;
    for (int i = 0; i < std::max(1, options.warmup / 2); ++i) {
        reference_out = referenceStitch(reference_input, &reference_timings);
    }
    const long rss_before = residentBytes();

    // Engine measurements.
    std::vector<double> engine_total;
    std::vector<double> engine_demosaic;
    std::vector<double> engine_blend;
    long long engine_allocations = 0;
    engine_total.reserve(static_cast<size_t>(options.iters));
    engine_demosaic.reserve(static_cast<size_t>(options.iters));
    engine_blend.reserve(static_cast<size_t>(options.iters));
    for (int i = 0; i < options.iters; ++i) {
        g_count_allocations.store(true, std::memory_order_relaxed);
        const auto begin = Clock::now();
        const bool ok = engine.stitch(set, engine_out, &error);
        const auto end = Clock::now();
        g_count_allocations.store(false, std::memory_order_relaxed);
        if (!ok) {
            std::fprintf(stderr, "CpuStitchEngine::stitch failed: %s\n", error.c_str());
            return 1;
        }
        engine_total.push_back(elapsedMs(begin, end));
        const hikquad::live::StitchTimings& timings = engine.lastTimings();
        engine_demosaic.push_back(timings.demosaic_ms);
        engine_blend.push_back(timings.blend_ms);
    }
    engine_allocations = g_allocations.load();
    const long rss_after_engine = residentBytes();

    // Strict P1 reference measurements.
    std::vector<double> reference_total;
    std::vector<double> reference_remap;
    std::vector<double> reference_blend;
    reference_total.reserve(static_cast<size_t>(options.iters));
    reference_remap.reserve(static_cast<size_t>(options.iters));
    reference_blend.reserve(static_cast<size_t>(options.iters));
    g_allocations.store(0);
    g_new_calls.store(0);
    long long reference_allocations = 0;
    std::vector<double> reference_demosaic;
    reference_demosaic.reserve(static_cast<size_t>(options.iters));
    for (int i = 0; i < options.iters; ++i) {
        double demosaic_ms = 0.0;
        if (options.bayer) {
            const auto demosaic_begin = Clock::now();
            for (int camera = 0; camera < kCameras; ++camera) {
                cv::cvtColor(bayer[static_cast<size_t>(camera)],
                             full_demosaic[static_cast<size_t>(camera)], cv::COLOR_BayerBG2BGR);
            }
            demosaic_ms = elapsedMs(demosaic_begin, Clock::now());
            reference_input.images.assign(full_demosaic.begin(), full_demosaic.end());
        }
        g_count_allocations.store(true, std::memory_order_relaxed);
        const auto begin = Clock::now();
        reference_out = referenceStitch(reference_input, &reference_timings);
        const auto end = Clock::now();
        g_count_allocations.store(false, std::memory_order_relaxed);
        reference_total.push_back(elapsedMs(begin, end) + demosaic_ms);
        reference_demosaic.push_back(demosaic_ms);
        reference_remap.push_back(reference_timings.remap_ms);
        reference_blend.push_back(reference_timings.blend_ms);
    }
    reference_allocations = g_allocations.load();
    const long long reference_new_calls = g_new_calls.load();
    (void)reference_new_calls;

    // Legacy hikquad::stitchFrames (the API the apps still call).
    std::vector<double> legacy_total;
    legacy_total.reserve(static_cast<size_t>(options.iters));
    for (int i = 0; i < options.iters; ++i) {
        const auto begin = Clock::now();
        legacy_out = hikquad::stitchFrames(reference_input);
        const auto end = Clock::now();
        legacy_total.push_back(elapsedMs(begin, end));
    }

    const long rss_after = residentBytes();

    // Correctness against the algorithm that shipped.
    double engine_psnr = 0.0;
    double engine_max_error = 0.0;
    double legacy_psnr = 0.0;
    double legacy_max_error = 0.0;
    if (!engine_out.empty() && !reference_out.empty()) {
        engine_psnr = cv::PSNR(engine_out, reference_out);
        cv::Mat diff;
        cv::absdiff(engine_out.reshape(1), reference_out.reshape(1), diff);
        double min_value = 0.0;
        double max_value = 0.0;
        cv::minMaxLoc(diff, &min_value, &max_value);
        engine_max_error = max_value;
    }
    if (!legacy_out.empty() && !reference_out.empty()) {
        legacy_psnr = cv::PSNR(legacy_out, reference_out);
        cv::Mat diff;
        cv::absdiff(legacy_out.reshape(1), reference_out.reshape(1), diff);
        double min_value = 0.0;
        double max_value = 0.0;
        cv::minMaxLoc(diff, &min_value, &max_value);
        legacy_max_error = max_value;
    }

    const Stats engine_total_stats = Stats::from(engine_total);
    const Stats engine_demosaic_stats = Stats::from(engine_demosaic);
    const Stats engine_blend_stats = Stats::from(engine_blend);
    const Stats reference_total_stats = Stats::from(reference_total);
    const Stats reference_demosaic_stats = Stats::from(reference_demosaic);
    const Stats reference_remap_stats = Stats::from(reference_remap);
    const Stats reference_blend_stats = Stats::from(reference_blend);
    const Stats legacy_total_stats = Stats::from(legacy_total);
    const double fps = engine_total_stats.p50 > 0.0 ? 1000.0 / engine_total_stats.p50 : 0.0;
    const double speedup =
        engine_total_stats.p50 > 0.0 ? reference_total_stats.p50 / engine_total_stats.p50 : 0.0;

    std::printf("bench_stitch: %s mode, %d cameras, %dx%d -> %dx%d, threads %d\n",
                options.bayer ? "bayer(RGGB)" : "bgr", kCameras, source_width, source_height,
                out_width, out_height, cv::getNumThreads());
    std::printf("frames: %s, calibration: %s, warmup %d, iters %d\n", options.frames_dir.c_str(),
                options.calibration_dir.c_str(), options.warmup, options.iters);
    if (FILE* loadavg = std::fopen("/proc/loadavg", "r")) {
        char line[128] = {};
        if (std::fgets(line, sizeof(line), loadavg) != nullptr) {
            std::printf("load average: %s", line);
        }
        std::fclose(loadavg);
    }
    std::printf("\nCpuStitchEngine (P2)\n");
    printStats("total", engine_total_stats);
    printStats("demosaic", engine_demosaic_stats);
    printStats("blend", engine_blend_stats);
    std::printf("  fps (1000/P50)   %8.2f\n", fps);
    std::printf("\nstrict P1 reference (total includes its full-frame demosaic)\n");
    printStats("total", reference_total_stats);
    printStats("demosaic", reference_demosaic_stats);
    printStats("remap", reference_remap_stats);
    printStats("blend", reference_blend_stats);
    std::printf("\nlegacy hikquad::stitchFrames (current build)\n");
    printStats("total", legacy_total_stats);
    std::printf("\ncorrectness vs strict P1 reference\n");
    std::printf("  engine  PSNR %.2f dB   max|diff| %.0f\n", engine_psnr, engine_max_error);
    std::printf("  legacy  PSNR %.2f dB   max|diff| %.0f\n", legacy_psnr, legacy_max_error);
    std::printf("  speedup engine vs reference P50: %.2fx\n", speedup);
    std::printf("\nheap allocations while stitching (steady state)\n");
    std::printf("  engine  %8.1f per frame (%lld over %d frames)\n",
                static_cast<double>(engine_allocations) / static_cast<double>(options.iters),
                engine_allocations, options.iters);
    std::printf("  reference %6.1f per frame (%lld over %d frames)\n",
                static_cast<double>(reference_allocations) / static_cast<double>(options.iters),
                reference_allocations, options.iters);
    std::printf("\nRSS engine run   %.1f MB -> %.1f MB (+%.2f MB)\n",
                static_cast<double>(rss_before) / (1024.0 * 1024.0),
                static_cast<double>(rss_after_engine) / (1024.0 * 1024.0),
                static_cast<double>(rss_after_engine - rss_before) / (1024.0 * 1024.0));
    std::printf("RSS whole run    %.1f MB -> %.1f MB (+%.2f MB)\n",
                static_cast<double>(rss_before) / (1024.0 * 1024.0),
                static_cast<double>(rss_after) / (1024.0 * 1024.0),
                static_cast<double>(rss_after - rss_before) / (1024.0 * 1024.0));
    std::printf("lit pixels: engine %.2f%% reference %.2f%%\n", litFraction(engine_out) * 100.0,
                litFraction(reference_out) * 100.0);

    if (!options.json_path.empty()) {
        std::ofstream json(options.json_path);
        if (json) {
            json.setf(std::ios::fixed);
            json.precision(2);
            json << "{\n";
            json << "  \"mode\": \"" << (options.bayer ? "bayer" : "bgr") << "\",\n";
            json << "  \"threads\": " << cv::getNumThreads() << ",\n";
            json << "  \"warmup\": " << options.warmup << ",\n";
            json << "  \"iters\": " << options.iters << ",\n";
            json << "  \"engine\": {\"total_p50_ms\": " << engine_total_stats.p50
                 << ", \"total_p95_ms\": " << engine_total_stats.p95
                 << ", \"total_min_ms\": " << engine_total_stats.min
                 << ", \"demosaic_p50_ms\": " << engine_demosaic_stats.p50
                 << ", \"blend_p50_ms\": " << engine_blend_stats.p50 << ", \"fps\": " << fps
                 << "},\n";
            json << "  \"reference\": {\"total_p50_ms\": " << reference_total_stats.p50
                 << ", \"demosaic_p50_ms\": " << reference_demosaic_stats.p50
                 << ", \"remap_p50_ms\": " << reference_remap_stats.p50
                 << ", \"blend_p50_ms\": " << reference_blend_stats.p50 << "},\n";
            json << "  \"legacy\": {\"total_p50_ms\": " << legacy_total_stats.p50 << "},\n";
            json << "  \"correctness\": {\"engine_psnr_db\": " << engine_psnr
                 << ", \"engine_max_abs_diff\": " << engine_max_error
                 << ", \"legacy_psnr_db\": " << legacy_psnr
                 << ", \"legacy_max_abs_diff\": " << legacy_max_error << "},\n";
            json << "  \"allocations\": {\"engine_per_frame\": "
                 << static_cast<double>(engine_allocations) / static_cast<double>(options.iters)
                 << ", \"reference_per_frame\": "
                 << static_cast<double>(reference_allocations) / static_cast<double>(options.iters)
                 << "},\n";
            json << "  \"rss_mb\": {\"before\": "
                 << static_cast<double>(rss_before) / (1024.0 * 1024.0) << ", \"after\": "
                 << static_cast<double>(rss_after) / (1024.0 * 1024.0) << "}\n";
            json << "}\n";
        }
    }

    const bool ok = engine_psnr >= 35.0 || (engine_psnr > 0.0 && engine_max_error <= 1.0);
    return ok ? 0 : 2;
}
