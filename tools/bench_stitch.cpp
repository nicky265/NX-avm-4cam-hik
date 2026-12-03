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
//                                    [--json PATH]
// --bayer synthesizes a BayerRG8 mosaic (RGGB) from the BGR stills, which is
// what the cameras deliver, so the demosaic path is measured and checked
// against a full-frame demosaic reference.

#include <malloc.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <new>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "hikquad/live/frame.hpp"
#include "hikquad/live/stitch.hpp"
#include "hikquad/lut.hpp"
#include "hikquad/stitcher.hpp"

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
    double mean = 0.0;

    static Stats from(std::vector<double> samples) {
        Stats stats;
        if (samples.empty()) {
            return stats;
        }
        std::sort(samples.begin(), samples.end());
        stats.min = samples.front();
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

struct Options {
    int warmup = 10;
    std::string normalize_lut_out;
    int iters = 100;
    bool bayer = false;
    std::string frames_dir = "data/replay/fullres_frames";
    std::string calibration_dir = "../Calibration/2026-12-3_1";
    std::string json_path;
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
        } else if (arg == "--calibration") {
            const char* value = next("--calibration");
            if (value == nullptr) return false;
            options.calibration_dir = value;
        } else if (arg == "--normalize-lut") {
            const char* value = next("--normalize-lut");
            if (value == nullptr) return false;
            options.normalize_lut_out = value;
        } else if (arg == "--json") {
            const char* value = next("--json");
            if (value == nullptr) return false;
            options.json_path = value;
        } else if (arg == "-h" || arg == "--help") {
            std::printf(
                "usage: bench_stitch [--iters N] [--warmup N] [--bayer] [--frames DIR]\n"
                "                    [--calibration DIR] [--json PATH]\n"
                "                    [--normalize-lut OUTDIR]\n"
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

}  // namespace

int main(int argc, char** argv) {
    Options options;
    if (!parseArgs(argc, argv, options)) {
        return 1;
    }

    if (!options.normalize_lut_out.empty()) {
        return normalizeLutFiles(options.calibration_dir, options.normalize_lut_out);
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
