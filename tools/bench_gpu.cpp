// bench_gpu: repeatable latency/quality benchmark for the CUDA stitch engine.
//
// It preloads 4 full-resolution frames from data/replay/fullres_frames (no
// decode in the loop), warms up, then times N stitched frames. Outputs P50/P95,
// fps, PSNR vs the CPU engine, the H2D/demosaic/remap+blend/D2H breakdown and
// device/host memory before/after the loop (leak check).
//
// Examples (from the repo root):
//   ./build-dir03/tools/bench_gpu --mode bayer --pinned 1 --streams 2
//   ./build-dir03/tools/bench_gpu --mode bgr --pinned 0 --sample ldg
//   HIKQUAD_GPU_VERBOSE=1 ./build-dir03/tools/bench_gpu --iters 3000
//   compute-sanitizer --tool memcheck ./build-dir03/tools/bench_gpu --iters 10 --warmup 0
//
// The tool builds with HIK_QUAD_ENABLE_CUDA=OFF too (it then prints a notice).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "hikquad/lut.hpp"
#include "hikquad/live/frame.hpp"
#include "hikquad/live/stitch.hpp"
#include "hikquad/live/stitch_gpu.hpp"

#ifdef HIK_QUAD_ENABLE_CUDA
#include <cuda_runtime.h>

#include "../src/live/gpu/gpu_stitch_internal.hpp"
#endif

namespace {

namespace fs = std::filesystem;
using namespace hikquad::live;

struct Options {
    std::string frames_dir = "data/replay/fullres_frames";
    std::string calibration_dir = "../Calibration/2026-12-3_1";
    std::string mode = "both";  // both|bayer|bgr
    int device = 0;
    bool pinned = true;
    int streams = 2;
    bool sample_texture = true;
    bool roi = true;
    int warmup = 20;
    int iters = 200;
    bool compare_cpu = true;
    std::string dump;  // optional prefix: writes <prefix>_{ref,gpu}.png
    std::string reference_png;  // optional precomputed reference; {mode} placeholder
    int camera_count = 4;
    bool micro = false;  // per-stage kernel micro benchmark instead of the frame loop
};

void usage() {
    std::printf(
        "bench_gpu [options]\n"
        "  --frames DIR       full-res frames dir (default data/replay/fullres_frames)\n"
        "  --calibration DIR  calibration dir with camera_N/lut.bin\n"
        "  --mode both|bayer|bgr   input format passes (default both)\n"
        "  --device N         CUDA device (0)\n"
        "  --pinned 0|1       transport frames in pinned host memory (1)\n"
        "  --streams N        camera streams 1..2 (2)\n"
        "  --sample texture|ldg   fused-kernel sampling (texture)\n"
        "  --roi 0|1          demosaic/upload only the LUT bbox (1)\n"
        "  --warmup N         warmup frames (20)\n"
        "  --iters N          measured frames (200)\n"
        "  --compare-cpu 0|1  compute PSNR vs CpuStitchEngine (1)\n"
        "  --dump PREFIX      write PREFIX_{ref,gpu}.png for the first measured frame\n"
        "  --ref-png FILE     compare against a precomputed reference PNG (may contain {mode});\n"
        "                     skips the live CPU engine (useful while it is being rewritten)\n"
        "  --micro            time each pipeline stage in isolation (no frame loop)\n");
}

bool parseArgs(int argc, char** argv, Options* options) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&](std::string* out) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", arg.c_str());
                return false;
            }
            *out = argv[++i];
            return true;
        };
        std::string value;
        if (arg == "--help" || arg == "-h") {
            return false;
        } else if (arg == "--frames" && next(&value)) {
            options->frames_dir = value;
        } else if (arg == "--calibration" && next(&value)) {
            options->calibration_dir = value;
        } else if (arg == "--mode" && next(&value)) {
            options->mode = value;
        } else if (arg == "--device" && next(&value)) {
            options->device = std::atoi(value.c_str());
        } else if (arg == "--pinned" && next(&value)) {
            options->pinned = std::atoi(value.c_str()) != 0;
        } else if (arg == "--streams" && next(&value)) {
            options->streams = std::atoi(value.c_str());
        } else if (arg == "--sample" && next(&value)) {
            options->sample_texture = value != "ldg";
        } else if (arg == "--roi" && next(&value)) {
            options->roi = std::atoi(value.c_str()) != 0;
        } else if (arg == "--warmup" && next(&value)) {
            options->warmup = std::atoi(value.c_str());
        } else if (arg == "--iters" && next(&value)) {
            options->iters = std::atoi(value.c_str());
        } else if (arg == "--compare-cpu" && next(&value)) {
            options->compare_cpu = std::atoi(value.c_str()) != 0;
        } else if (arg == "--dump" && next(&value)) {
            options->dump = value;
        } else if (arg == "--ref-png" && next(&value)) {
            options->reference_png = value;
        } else if (arg == "--micro") {
            options->micro = true;
        } else {
            std::fprintf(stderr, "unknown option: %s\n", arg.c_str());
            return false;
        }
    }
    return true;
}

std::string findExisting(const std::vector<std::string>& candidates) {
    for (const std::string& candidate : candidates) {
        std::error_code ec;
        if (fs::exists(candidate, ec)) {
            return candidate;
        }
    }
    return {};
}

double percentile(std::vector<double> samples, double q) {
    if (samples.empty()) {
        return 0.0;
    }
    std::sort(samples.begin(), samples.end());
    const double position = q * static_cast<double>(samples.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(position));
    const std::size_t hi = static_cast<std::size_t>(std::ceil(position));
    const double t = position - static_cast<double>(lo);
    return samples[lo] * (1.0 - t) + samples[hi] * t;
}

double psnrBgr(const cv::Mat& a, const cv::Mat& b) {
    cv::Mat diff;
    cv::absdiff(a, b, diff);
    diff.convertTo(diff, CV_32F);
    diff = diff.mul(diff);
    const cv::Scalar sums = cv::sum(diff);
    const double count = static_cast<double>(a.total() * a.channels());
    const double mse = (sums[0] + sums[1] + sums[2]) / count;
    if (mse <= 0.0) {
        return 99.0;
    }
    return 10.0 * std::log10((255.0 * 255.0) / mse);
}

/// RGGB mosaic (R at (0,0)) from a BGR image, i.e. what the sensor would see.
cv::Mat mosaicRggb(const cv::Mat& bgr) {
    std::vector<cv::Mat> channels;
    cv::split(bgr, channels);  // B,G,R
    cv::Mat raw(bgr.rows, bgr.cols, CV_8UC1);
    for (int y = 0; y < bgr.rows; ++y) {
        std::uint8_t* row = raw.ptr<std::uint8_t>(y);
        const std::uint8_t* b = channels[0].ptr<std::uint8_t>(y);
        const std::uint8_t* g = channels[1].ptr<std::uint8_t>(y);
        const std::uint8_t* r = channels[2].ptr<std::uint8_t>(y);
        const bool even_row = (y % 2) == 0;
        for (int x = 0; x < bgr.cols; ++x) {
            const bool even_col = (x % 2) == 0;
            row[x] = even_row ? (even_col ? r[x] : g[x]) : (even_col ? g[x] : b[x]);
        }
    }
    return raw;
}

long hostRssMb() {
    std::FILE* file = std::fopen("/proc/self/status", "r");
    if (file == nullptr) {
        return -1;
    }
    char line[256];
    long kb = -1;
    while (std::fgets(line, sizeof(line), file) != nullptr) {
        if (std::strncmp(line, "VmRSS:", 6) == 0) {
            std::sscanf(line + 6, "%ld", &kb);
            break;
        }
    }
    std::fclose(file);
    return kb < 0 ? -1 : kb / 1024;
}

#ifdef HIK_QUAD_ENABLE_CUDA

struct PinnedBuffer {
    std::uint8_t* data = nullptr;
    cv::Mat mat;

    PinnedBuffer() = default;
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
    PinnedBuffer(PinnedBuffer&& other) noexcept : data(other.data), mat(std::move(other.mat)) {
        other.data = nullptr;
    }
    PinnedBuffer& operator=(PinnedBuffer&& other) noexcept {
        if (this != &other) {
            if (data != nullptr) {
                (void)cudaFreeHost(data);
            }
            data = other.data;
            mat = std::move(other.mat);
            other.data = nullptr;
        }
        return *this;
    }
    ~PinnedBuffer() {
        if (data != nullptr) {
            (void)cudaFreeHost(data);
        }
    }
};

bool allocPinned(PinnedBuffer* buffer, int width, int height, int type) {
    const std::size_t bytes =
        static_cast<std::size_t>(width) * height * static_cast<std::size_t>(CV_ELEM_SIZE(type));
    if (cudaHostAlloc(reinterpret_cast<void**>(&buffer->data), bytes, cudaHostAllocDefault) !=
        cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    buffer->mat = cv::Mat(height, width, type, buffer->data);
    return true;
}

struct DeviceMemory {
    std::size_t used = 0;
    std::size_t total = 0;
};

DeviceMemory deviceMemory() {
    DeviceMemory memory;
    std::size_t free_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &memory.total) == cudaSuccess) {
        memory.used = memory.total - free_bytes;
    } else {
        (void)cudaGetLastError();
    }
    return memory;
}

struct PassResult {
    bool ok = false;
    double p50_ms = 0.0;
    double p95_ms = 0.0;
    double mean_ms = 0.0;
    double psnr_mean = 0.0;
    double psnr_min = 0.0;
    double max_abs_diff = 0.0;
    double cpu_p50_ms = 0.0;
    double stage_h2d = 0.0;
    double stage_demosaic = 0.0;
    double stage_fused = 0.0;
    double stage_d2h = 0.0;
    double stage_total = 0.0;
    double stage_upload_cpu = 0.0;
    std::size_t device_used_after_configure = 0;
    std::size_t device_used_after_loop = 0;
    long host_rss_mb = 0;
    std::string reference_source;
};

PassResult runPass(const Options& options, bool bayer, const std::vector<cv::Mat>& images,
                   int camera_count, const std::string& calibration_dir) {
    PassResult result;
    const int width = images[0].cols;
    const int height = images[0].rows;

    std::vector<cv::Mat> inputs(static_cast<std::size_t>(camera_count));
    std::vector<PinnedBuffer> pinned(static_cast<std::size_t>(camera_count));
    if (options.pinned) {
        pinned.resize(static_cast<std::size_t>(camera_count));
    }
    for (int camera = 0; camera < camera_count; ++camera) {
        cv::Mat image = images[static_cast<std::size_t>(camera)];
        if (bayer) {
            image = mosaicRggb(image);
        }
        if (!image.isContinuous()) {
            image = image.clone();
        }
        if (options.pinned) {
            PinnedBuffer& buffer = pinned[static_cast<std::size_t>(camera)];
            if (!allocPinned(&buffer, image.cols, image.rows, image.type())) {
                std::fprintf(stderr, "cudaHostAlloc failed (%d bytes)\n",
                             image.cols * image.rows * CV_ELEM_SIZE(image.type()));
                return result;
            }
            std::memcpy(buffer.mat.data, image.data,
                        static_cast<std::size_t>(image.cols) * image.rows *
                            static_cast<std::size_t>(CV_ELEM_SIZE(image.type())));
            inputs[static_cast<std::size_t>(camera)] = buffer.mat;
        } else {
            inputs[static_cast<std::size_t>(camera)] = image;
        }
    }

    SyncedSet set;
    set.index = 1;
    for (int camera = 0; camera < camera_count; ++camera) {
        Frame frame;
        frame.camera_index = camera;
        frame.width = static_cast<std::uint32_t>(width);
        frame.height = static_cast<std::uint32_t>(height);
        frame.format = bayer ? PixelFormat::BayerRG8 : PixelFormat::BGR8;
        frame.raw = inputs[static_cast<std::size_t>(camera)];
        set.frames.push_back(frame);
    }

    StitchConfig stitch_config;
    stitch_config.camera_count = camera_count;
    stitch_config.source_width = width;
    stitch_config.source_height = height;
    stitch_config.out_width = 2048;
    stitch_config.out_height = 512;
    stitch_config.calibration_dir = calibration_dir;

    // Reference first (quality oracle; the live CPU engine is the latency baseline).
    cv::Mat reference;
    std::string reference_source = "live CpuStitchEngine";
    if (!options.reference_png.empty()) {
        std::string path = options.reference_png;
        const std::string placeholder = "{mode}";
        const std::size_t pos = path.find(placeholder);
        if (pos != std::string::npos) {
            path.replace(pos, placeholder.size(), bayer ? "bayer" : "bgr");
        }
        reference = cv::imread(path, cv::IMREAD_COLOR);
        if (reference.empty()) {
            std::fprintf(stderr, "cannot read reference %s\n", path.c_str());
            return result;
        }
        reference_source = path;
    } else if (options.compare_cpu) {
        auto cpu = createCpuStitchEngine();
        std::string error;
        if (!cpu->configure(stitch_config, &error)) {
            std::fprintf(stderr, "CPU configure failed: %s\n", error.c_str());
            return result;
        }
        const auto begin = std::chrono::steady_clock::now();
        if (!cpu->stitch(set, reference, &error)) {
            std::fprintf(stderr, "CPU stitch failed: %s\n", error.c_str());
            return result;
        }
        result.cpu_p50_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - begin)
                                .count();
    }

    if (!options.sample_texture) {
        (void)setenv("HIKQUAD_GPU_SAMPLE_TEXTURE", "0", 1);
    }
    if (!options.roi) {
        (void)setenv("HIKQUAD_GPU_ROI", "0", 1);
    }

    GpuStitchConfig gpu_config;
    gpu_config.device_id = options.device;
    gpu_config.use_pinned_host = options.pinned;
    gpu_config.streams = options.streams;
    auto engine = createGpuStitchEngine(gpu_config);
    if (engine == nullptr) {
        std::fprintf(stderr, "GPU backend unavailable: %s\n",
                     gpuStitchUnavailableReason().c_str());
        return result;
    }
    std::string error;
    if (!engine->configure(stitch_config, &error)) {
        std::fprintf(stderr, "GPU configure failed: %s\n", error.c_str());
        return result;
    }
    result.reference_source = reference_source;
    result.device_used_after_configure = deviceMemory().used;

    hikquad::live::gpu::gpuInternalSetTimingEnabled(true);

    cv::Mat out;
    for (int i = 0; i < options.warmup; ++i) {
        if (!engine->stitch(set, out, &error)) {
            std::fprintf(stderr, "GPU warmup stitch failed: %s\n", error.c_str());
            return result;
        }
    }

    std::vector<double> times;
    times.reserve(static_cast<std::size_t>(std::max(options.iters, 0)));
    double psnr_sum = 0.0;
    double psnr_min = 99.0;
    double max_abs_diff = 0.0;
    int psnr_count = 0;
    const double inv_iters = options.iters > 0 ? 1.0 / options.iters : 0.0;
    for (int i = 0; i < options.iters; ++i) {
        const auto begin = std::chrono::steady_clock::now();
        if (!engine->stitch(set, out, &error)) {
            std::fprintf(stderr, "GPU stitch failed at iteration %d: %s\n", i, error.c_str());
            return result;
        }
        const auto end = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(end - begin).count());

        hikquad::live::gpu::GpuStageTimers timers;
        if (hikquad::live::gpu::gpuInternalLastTimers(&timers)) {
            result.stage_h2d += timers.h2d_ms * inv_iters;
            result.stage_demosaic += timers.demosaic_ms * inv_iters;
            result.stage_fused += timers.fused_ms * inv_iters;
            result.stage_d2h += timers.d2h_ms * inv_iters;
            result.stage_total += timers.total_ms * inv_iters;
            result.stage_upload_cpu += timers.upload_cpu_ms * inv_iters;
        }

        if (!options.dump.empty() && i == 0) {
            const std::string suffix = bayer ? "bayer" : "bgr";
            if (!reference.empty()) {
                cv::imwrite(options.dump + "_ref_" + suffix + ".png", reference);
            }
            cv::imwrite(options.dump + "_gpu_" + suffix + ".png", out);
        }
        if (!reference.empty() && psnr_count < 4) {
            const double psnr = psnrBgr(out, reference);
            psnr_sum += psnr;
            psnr_min = std::min(psnr_min, psnr);
            cv::Mat diff;
            cv::absdiff(out, reference, diff);
            double max_diff = 0.0;
            cv::minMaxLoc(diff.reshape(1), nullptr, &max_diff);
            max_abs_diff = std::max(max_abs_diff, max_diff);
            ++psnr_count;
        }
    }

    result.device_used_after_loop = deviceMemory().used;
    result.host_rss_mb = hostRssMb();
    if (!times.empty()) {
        result.p50_ms = percentile(times, 0.50);
        result.p95_ms = percentile(times, 0.95);
        double sum = 0.0;
        for (double value : times) {
            sum += value;
        }
        result.mean_ms = sum / static_cast<double>(times.size());
    }
    if (psnr_count > 0) {
        result.psnr_mean = psnr_sum / psnr_count;
        result.psnr_min = psnr_min;
        result.max_abs_diff = max_abs_diff;
    } else {
        result.psnr_mean = -1.0;
        result.psnr_min = -1.0;
    }
    result.ok = !times.empty();
    return result;
}


namespace {

struct MicroResult {
    double ms = 0.0;
    double bytes = 0.0;
};

MicroResult microTime(cudaStream_t stream, int iterations, const char* name,
                      const std::function<void()>& body) {
    cudaEvent_t begin = nullptr;
    cudaEvent_t end = nullptr;
    (void)cudaEventCreate(&begin);
    (void)cudaEventCreate(&end);
    for (int i = 0; i < 3; ++i) {
        body();
    }
    {
        const cudaError_t st = cudaGetLastError();
        if (st != cudaSuccess) {
            std::printf("  [%s warmup: %s]\n", name, cudaGetErrorString(st));
        }
    }
    (void)cudaEventRecord(begin, stream);
    for (int i = 0; i < iterations; ++i) {
        body();
    }
    (void)cudaEventRecord(end, stream);
    (void)cudaEventSynchronize(end);
    float elapsed = 0.0F;
    (void)cudaEventElapsedTime(&elapsed, begin, end);
    (void)cudaEventDestroy(begin);
    (void)cudaEventDestroy(end);
    MicroResult result;
    result.ms = static_cast<double>(elapsed) / static_cast<double>(iterations);
    return result;
}

void printMicro(const char* name, const MicroResult& result) {
    {
        const cudaError_t st = cudaGetLastError();
        if (st != cudaSuccess) {
            std::printf("  [%s: %s]", name, cudaGetErrorString(st));
        }
    }
    const double gbps = (result.bytes > 0.0 && result.ms > 0.0)
                            ? result.bytes / (result.ms * 1e6)
                            : 0.0;
    std::printf("  %-22s %8.3f ms", name, result.ms);
    if (gbps > 0.0) {
        std::printf("   %7.1f GB/s", gbps);
    }
    std::printf("\n");
}

int runMicroBench(const Options& options, const std::vector<cv::Mat>& images, int camera_count,
                  const std::string& calibration) {
    const int width = images[0].cols;
    const int height = images[0].rows;
    const int iterations = options.iters > 0 ? options.iters : 50;

    struct CamPlan {
        hikquad::Lut lut;
        cv::Mat weight;
        int x0 = 0;
        int y0 = 0;
        int roi_w = 0;
        int roi_h = 0;
    };
    std::vector<CamPlan> plans(static_cast<std::size_t>(camera_count));
    int out_w = 0;
    int out_h = 0;
    for (int camera = 0; camera < camera_count; ++camera) {
        CamPlan& plan = plans[static_cast<std::size_t>(camera)];
        const std::string dir = (fs::path(calibration) / ("camera_" + std::to_string(camera))).string();
        plan.lut = hikquad::readLutBin((fs::path(dir) / "lut.bin").string(), camera);
        plan.weight = hikquad::readWeightBin((fs::path(dir) / "weight.bin").string(), camera);
        out_w = plan.lut.width;
        out_h = plan.lut.height;
        // The ROI is the source-space bounding box of the coordinates the maps
        // sample (not of the output pixels that are valid).
        float min_x = static_cast<float>(width);
        float min_y = static_cast<float>(height);
        float max_x = 0.0F;
        float max_y = 0.0F;
        for (int y = 0; y < plan.lut.height; ++y) {
            const float* mx = plan.lut.mapx.ptr<float>(y);
            const float* my = plan.lut.mapy.ptr<float>(y);
            for (int x = 0; x < plan.lut.width; ++x) {
                if (!(mx[x] >= 0.0F) || !std::isfinite(mx[x]) || !std::isfinite(my[x])) {
                    continue;
                }
                min_x = std::min(min_x, mx[x]);
                max_x = std::max(max_x, mx[x]);
                min_y = std::min(min_y, my[x]);
                max_y = std::max(max_y, my[x]);
            }
        }
        int x0 = static_cast<int>(std::floor(min_x));
        int y0 = static_cast<int>(std::floor(min_y));
        int x1 = static_cast<int>(std::ceil(max_x));
        int y1 = static_cast<int>(std::ceil(max_y));
        if (!options.roi) {
            x0 = 0;
            y0 = 0;
            x1 = width - 1;
            y1 = height - 1;
        }
        plan.x0 = std::max(0, x0 - 2);
        plan.y0 = std::max(0, y0 - 2);
        plan.roi_w = std::min(width, x1 + 3) - plan.x0;
        plan.roi_h = std::min(height, y1 + 3) - plan.y0;
    }

    // Device buffers.
    std::vector<hikquad::live::gpu::CameraBuffers> cams(static_cast<std::size_t>(camera_count));
    std::size_t map_bytes = 0;
    int max_roi_w = 0;
    int max_roi_h = 0;
    for (int camera = 0; camera < camera_count; ++camera) {
        CamPlan& plan = plans[static_cast<std::size_t>(camera)];
        max_roi_w = std::max(max_roi_w, plan.roi_w);
        max_roi_h = std::max(max_roi_h, plan.roi_h);
        ushort2* map = nullptr;
        float* weight = nullptr;
        (void)cudaMalloc(reinterpret_cast<void**>(&map), sizeof(ushort2) * out_w * out_h);
        (void)cudaMalloc(reinterpret_cast<void**>(&weight), sizeof(float) * out_w * out_h);
        // Device memory is not CPU-writable on every platform: build on the host
        // and copy, exactly like the engine's configure().
        std::vector<ushort2> host_map(static_cast<std::size_t>(out_w) * out_h);
        for (int y = 0; y < out_h; ++y) {
            const float* mx = plan.lut.mapx.ptr<float>(y);
            const float* my = plan.lut.mapy.ptr<float>(y);
            for (int x = 0; x < out_w; ++x) {
                host_map[static_cast<std::size_t>(y) * out_w + x] =
                    make_ushort2(hikquad::live::gpu::encodeMapCoord(mx[x]),
                                 hikquad::live::gpu::encodeMapCoord(my[x]));
            }
        }
        (void)cudaMemcpy(map, host_map.data(), sizeof(ushort2) * out_w * out_h,
                         cudaMemcpyHostToDevice);
        (void)cudaMemcpy(weight, plan.weight.ptr<float>(0), sizeof(float) * out_w * out_h,
                         cudaMemcpyHostToDevice);
        map_bytes += sizeof(ushort2) * out_w * out_h + sizeof(float) * out_w * out_h;
        cams[static_cast<std::size_t>(camera)].map = map;
        cams[static_cast<std::size_t>(camera)].weight = weight;
    }
    std::printf("micro: out=%dx%d cams=%d roi=%dx%d map/weight device=%.1f MB\n", out_w, out_h,
                camera_count, max_roi_w, max_roi_h,
                static_cast<double>(map_bytes) / (1024.0 * 1024.0));

    uchar4* d_image = nullptr;
    std::size_t image_pitch = 0;
    (void)cudaMallocPitch(reinterpret_cast<void**>(&d_image), &image_pitch,
                          static_cast<std::size_t>(width) * 4, static_cast<std::size_t>(height));
    std::uint8_t* d_bayer = nullptr;
    (void)cudaMalloc(reinterpret_cast<void**>(&d_bayer), static_cast<std::size_t>(width) * height);
    std::uint8_t* d_stage = nullptr;
    std::size_t stage_pitch = 0;
    (void)cudaMallocPitch(reinterpret_cast<void**>(&d_stage), &stage_pitch,
                          static_cast<std::size_t>(width) * 3,
                          static_cast<std::size_t>(max_roi_h));
    uchar3* d_out = nullptr;
    (void)cudaMalloc(reinterpret_cast<void**>(&d_out),
                     static_cast<std::size_t>(out_w) * out_h * 3);

    std::uint8_t* host_bayer = nullptr;
    std::uint8_t* host_bgr = nullptr;
    std::uint8_t* host_out = nullptr;
    (void)cudaHostAlloc(reinterpret_cast<void**>(&host_bayer),
                        static_cast<std::size_t>(max_roi_w) * max_roi_h, cudaHostAllocDefault);
    (void)cudaHostAlloc(reinterpret_cast<void**>(&host_bgr),
                        static_cast<std::size_t>(max_roi_w) * max_roi_h * 3, cudaHostAllocDefault);
    (void)cudaHostAlloc(reinterpret_cast<void**>(&host_out),
                        static_cast<std::size_t>(out_w) * out_h * 3, cudaHostAllocDefault);
    std::memset(host_bayer, 128, static_cast<std::size_t>(max_roi_w) * max_roi_h);
    std::memset(host_bgr, 128, static_cast<std::size_t>(max_roi_w) * max_roi_h * 3);

    // Packed host ROIs (already in source geometry, so the H2D copy is a plain 2D copy).
    std::vector<std::vector<std::uint8_t>> bayer_rois(static_cast<std::size_t>(camera_count));
    std::vector<std::vector<std::uint8_t>> bgr_rois(static_cast<std::size_t>(camera_count));
    for (int camera = 0; camera < camera_count; ++camera) {
        const CamPlan& plan = plans[static_cast<std::size_t>(camera)];
        const cv::Mat& image = images[static_cast<std::size_t>(camera)];
        bayer_rois[static_cast<std::size_t>(camera)].resize(
            static_cast<std::size_t>(plan.roi_w) * plan.roi_h);
        bgr_rois[static_cast<std::size_t>(camera)].resize(
            static_cast<std::size_t>(plan.roi_w) * plan.roi_h * 3);
        for (int y = 0; y < plan.roi_h; ++y) {
            const std::uint8_t* src_row = image.ptr<std::uint8_t>(plan.y0 + y) + plan.x0 * 3;
            std::memcpy(bgr_rois[static_cast<std::size_t>(camera)].data() +
                            static_cast<std::size_t>(y) * plan.roi_w * 3,
                        src_row, static_cast<std::size_t>(plan.roi_w) * 3);
            std::uint8_t* bayer_row =
                bayer_rois[static_cast<std::size_t>(camera)].data() +
                static_cast<std::size_t>(y) * plan.roi_w;
            for (int x = 0; x < plan.roi_w; ++x) {
                const std::uint8_t* px = src_row + x * 3;
                const int parity = (((plan.y0 + y) & 1) << 1) | ((plan.x0 + x) & 1);
                bayer_row[x] = (parity == 0) ? px[2] : ((parity == 3) ? px[0] : px[1]);
            }
        }
    }
    // Pinned full-width row bands: the engine uploads whole source rows for the
    // ROI span because narrow strided 2D copies are throttled on this platform.
    std::vector<std::uint8_t*> bayer_bands(static_cast<std::size_t>(camera_count), nullptr);
    std::vector<std::uint8_t*> bgr_bands(static_cast<std::size_t>(camera_count), nullptr);
    for (int camera = 0; camera < camera_count; ++camera) {
        const CamPlan& plan = plans[static_cast<std::size_t>(camera)];
        const cv::Mat& image = images[static_cast<std::size_t>(camera)];
        const std::size_t band_b = static_cast<std::size_t>(plan.roi_h) * width;
        const std::size_t band_g = static_cast<std::size_t>(plan.roi_h) * width * 3U;
        (void)cudaHostAlloc(reinterpret_cast<void**>(&bayer_bands[static_cast<std::size_t>(camera)]),
                            band_b, cudaHostAllocDefault);
        (void)cudaHostAlloc(reinterpret_cast<void**>(&bgr_bands[static_cast<std::size_t>(camera)]),
                            band_g, cudaHostAllocDefault);
        for (int y = 0; y < plan.roi_h; ++y) {
            const std::uint8_t* src_row = image.ptr<std::uint8_t>(plan.y0 + y);
            std::memcpy(bayer_bands[static_cast<std::size_t>(camera)] +
                            static_cast<std::size_t>(y) * width,
                        src_row, static_cast<std::size_t>(width));
            std::memcpy(bgr_bands[static_cast<std::size_t>(camera)] +
                            static_cast<std::size_t>(y) * width * 3U,
                        src_row, static_cast<std::size_t>(width) * 3U);
        }
    }

    for (int camera = 0; camera < camera_count; ++camera) {
        cams[static_cast<std::size_t>(camera)].image = d_image;
        cams[static_cast<std::size_t>(camera)].image_pitch = image_pitch;
        cams[static_cast<std::size_t>(camera)].texture =
            hikquad::live::gpu::createImageTexture(d_image, image_pitch, width, height);
    }

    // The kernel reads the CameraBuffers array from device memory (host pointers
    // are not dereferenceable on the GPU).
    hikquad::live::gpu::CameraBuffers* d_cams = nullptr;
    (void)cudaMalloc(reinterpret_cast<void**>(&d_cams),
                     sizeof(hikquad::live::gpu::CameraBuffers) * camera_count);

    cudaStream_t stream = nullptr;
    (void)cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    (void)cudaMemcpy(d_cams, cams.data(),
                     sizeof(hikquad::live::gpu::CameraBuffers) * camera_count,
                     cudaMemcpyHostToDevice);

    std::size_t bayer_upload_bytes = 0;
    std::size_t bgr_upload_bytes = 0;
    std::size_t bgrx_bytes = 0;
    std::size_t bayer_bytes = 0;
    for (int camera = 0; camera < camera_count; ++camera) {
        const CamPlan& plan = plans[static_cast<std::size_t>(camera)];
        bayer_upload_bytes += static_cast<std::size_t>(plan.roi_h) * width;
        bgr_upload_bytes += static_cast<std::size_t>(plan.roi_h) * width * 3U;
        bgrx_bytes += static_cast<std::size_t>(plan.roi_w) * plan.roi_h * 4;
        bayer_bytes += static_cast<std::size_t>(plan.roi_w) * plan.roi_h;
    }
    const std::size_t fused_bytes =
        map_bytes + static_cast<std::size_t>(out_w) * out_h * 3;

    MicroResult result;
    std::printf("\n--- micro benchmark (%d iterations, one stream, no overlap) ---\n",
                iterations);

    result = microTime(stream, iterations, "h2d_bayer", [&]() {
        for (int camera = 0; camera < camera_count; ++camera) {
            const CamPlan& plan = plans[static_cast<std::size_t>(camera)];
            (void)cudaMemcpyAsync(d_bayer + static_cast<std::size_t>(plan.y0) * width,
                                  bayer_bands[static_cast<std::size_t>(camera)],
                                  static_cast<std::size_t>(plan.roi_h) * width,
                                  cudaMemcpyHostToDevice, stream);
        }
    });
    result.bytes = static_cast<double>(bayer_upload_bytes);
    printMicro("h2d bayer (ROI 1B/px)", result);

    {
        // Ceiling probes: one large contiguous pinned->device copy and a
        // device->device copy of the same size as the four ROI uploads.
        std::size_t big = 0;
        for (int camera = 0; camera < camera_count; ++camera) {
            big += static_cast<std::size_t>(plans[static_cast<std::size_t>(camera)].roi_w) *
                   plans[static_cast<std::size_t>(camera)].roi_h;
        }
        std::uint8_t* host_big = nullptr;
        std::uint8_t* dev_big = nullptr;
        (void)cudaHostAlloc(reinterpret_cast<void**>(&host_big), big, cudaHostAllocDefault);
        (void)cudaMalloc(reinterpret_cast<void**>(&dev_big), big);
        if (host_big != nullptr && dev_big != nullptr) {
            std::memset(host_big, 128, big);
            MicroResult probe = microTime(stream, iterations, "probe1d", [&]() {
                (void)cudaMemcpyAsync(dev_big, host_big, big, cudaMemcpyHostToDevice, stream);
            });
            probe.bytes = static_cast<double>(big);
            printMicro("h2d 1d contiguous", probe);
            probe = microTime(stream, iterations, "probed2d", [&]() {
                (void)cudaMemcpyAsync(dev_big, d_bayer, big, cudaMemcpyDeviceToDevice, stream);
            });
            probe.bytes = static_cast<double>(big);
            printMicro("d2d contiguous", probe);
        }
        (void)cudaFreeHost(host_big);
        (void)cudaFree(dev_big);
    }

    result = microTime(stream, iterations, "h2d_bgr", [&]() {
        for (int camera = 0; camera < camera_count; ++camera) {
            const CamPlan& plan = plans[static_cast<std::size_t>(camera)];
            (void)cudaMemcpyAsync(d_stage, bgr_bands[static_cast<std::size_t>(camera)],
                                  static_cast<std::size_t>(plan.roi_h) * width * 3U,
                                  cudaMemcpyHostToDevice, stream);
        }
    });
    result.bytes = static_cast<double>(bgr_upload_bytes);
    printMicro("h2d bgr (ROI 3B/px)", result);

    result = microTime(stream, iterations, "demosaic", [&]() {
        for (int camera = 0; camera < camera_count; ++camera) {
            const CamPlan& plan = plans[static_cast<std::size_t>(camera)];
            (void)hikquad::live::gpu::launchDemosaic(d_bayer, width, height, width, d_image,
                                                     image_pitch, plan.x0, plan.y0, plan.roi_w,
                                                     plan.roi_h, 0, nullptr, stream);
        }
    });
    result.bytes = static_cast<double>(bayer_bytes * 5);  // 1 B read + 4 B write per ROI pixel
    printMicro("demosaic bayer->bgrx", result);

    result = microTime(stream, iterations, "bgr2bgrx", [&]() {
        for (int camera = 0; camera < camera_count; ++camera) {
            const CamPlan& plan = plans[static_cast<std::size_t>(camera)];
            (void)hikquad::live::gpu::launchBgrToBgrx(d_stage, stage_pitch, d_image, image_pitch,
                                                      plan.x0, plan.y0, plan.roi_w, plan.roi_h,
                                                      plan.x0, nullptr, stream);
        }
    });
    result.bytes = static_cast<double>(bayer_bytes * 7);  // 3 B read + 4 B write per ROI pixel
    printMicro("bgr->bgrx expand", result);

    result = microTime(stream, iterations, "fused_tex", [&]() {
        (void)hikquad::live::gpu::launchFusedRemapBlend(d_cams, camera_count, out_w, out_h,
                                                        width, height, true, nullptr, d_out,
                                                        stream);
    });
    result.bytes = static_cast<double>(fused_bytes);
    printMicro("fused remap+blend tex", result);

    result = microTime(stream, iterations, "fused_ldg", [&]() {
        (void)hikquad::live::gpu::launchFusedRemapBlend(d_cams, camera_count, out_w, out_h,
                                                        width, height, false, nullptr, d_out,
                                                        stream);
    });
    result.bytes = static_cast<double>(fused_bytes);
    printMicro("fused remap+blend ldg", result);

    result = microTime(stream, iterations, "d2h", [&]() {
        (void)cudaMemcpy2DAsync(host_out, static_cast<std::size_t>(out_w) * 3, d_out,
                                static_cast<std::size_t>(out_w) * 3,
                                static_cast<std::size_t>(out_w) * 3, out_h,
                                cudaMemcpyDeviceToHost, stream);
    });
    result.bytes = static_cast<double>(static_cast<std::size_t>(out_w) * out_h * 3);
    printMicro("d2h out (3B/px)", result);

    // Full chains, sequential on one stream (upper bound; the engine overlaps cameras).
    result = microTime(stream, iterations, "h2d_bayer", [&]() {
        for (int camera = 0; camera < camera_count; ++camera) {
            const CamPlan& plan = plans[static_cast<std::size_t>(camera)];
            (void)cudaMemcpyAsync(d_bayer + static_cast<std::size_t>(plan.y0) * width,
                                  bayer_bands[static_cast<std::size_t>(camera)],
                                  static_cast<std::size_t>(plan.roi_h) * width,
                                  cudaMemcpyHostToDevice, stream);
            (void)hikquad::live::gpu::launchDemosaic(d_bayer, width, height, width, d_image,
                                                     image_pitch, plan.x0, plan.y0, plan.roi_w,
                                                     plan.roi_h, 0, nullptr, stream);
        }
        (void)hikquad::live::gpu::launchFusedRemapBlend(d_cams, camera_count, out_w, out_h,
                                                        width, height, true, nullptr, d_out,
                                                        stream);
        (void)cudaMemcpy2DAsync(host_out, static_cast<std::size_t>(out_w) * 3, d_out,
                                static_cast<std::size_t>(out_w) * 3,
                                static_cast<std::size_t>(out_w) * 3, out_h,
                                cudaMemcpyDeviceToHost, stream);
    });
    printMicro("chain bayer (1 stream)", result);

    {
        // Ceiling probes: one large contiguous pinned->device copy and a
        // device->device copy of the same size as the four ROI uploads.
        std::size_t big = 0;
        for (int camera = 0; camera < camera_count; ++camera) {
            big += static_cast<std::size_t>(plans[static_cast<std::size_t>(camera)].roi_w) *
                   plans[static_cast<std::size_t>(camera)].roi_h;
        }
        std::uint8_t* host_big = nullptr;
        std::uint8_t* dev_big = nullptr;
        (void)cudaHostAlloc(reinterpret_cast<void**>(&host_big), big, cudaHostAllocDefault);
        (void)cudaMalloc(reinterpret_cast<void**>(&dev_big), big);
        if (host_big != nullptr && dev_big != nullptr) {
            std::memset(host_big, 128, big);
            MicroResult probe = microTime(stream, iterations, "probe1d", [&]() {
                (void)cudaMemcpyAsync(dev_big, host_big, big, cudaMemcpyHostToDevice, stream);
            });
            probe.bytes = static_cast<double>(big);
            printMicro("h2d 1d contiguous", probe);
            probe = microTime(stream, iterations, "probed2d", [&]() {
                (void)cudaMemcpyAsync(dev_big, d_bayer, big, cudaMemcpyDeviceToDevice, stream);
            });
            probe.bytes = static_cast<double>(big);
            printMicro("d2d contiguous", probe);
        }
        (void)cudaFreeHost(host_big);
        (void)cudaFree(dev_big);
    }

    result = microTime(stream, iterations, "h2d_bgr", [&]() {
        for (int camera = 0; camera < camera_count; ++camera) {
            const CamPlan& plan = plans[static_cast<std::size_t>(camera)];
            (void)cudaMemcpyAsync(d_stage, bgr_bands[static_cast<std::size_t>(camera)],
                                  static_cast<std::size_t>(plan.roi_h) * width * 3U,
                                  cudaMemcpyHostToDevice, stream);
            (void)hikquad::live::gpu::launchBgrToBgrx(d_stage, stage_pitch, d_image, image_pitch,
                                                      plan.x0, plan.y0, plan.roi_w, plan.roi_h,
                                                      plan.x0, nullptr, stream);
        }
        (void)hikquad::live::gpu::launchFusedRemapBlend(d_cams, camera_count, out_w, out_h,
                                                        width, height, true, nullptr, d_out,
                                                        stream);
        (void)cudaMemcpy2DAsync(host_out, static_cast<std::size_t>(out_w) * 3, d_out,
                                static_cast<std::size_t>(out_w) * 3,
                                static_cast<std::size_t>(out_w) * 3, out_h,
                                cudaMemcpyDeviceToHost, stream);
    });
    printMicro("chain bgr (1 stream)", result);

    for (int camera = 0; camera < camera_count; ++camera) {
        hikquad::live::gpu::destroyTexture(cams[static_cast<std::size_t>(camera)].texture);
        (void)cudaFree(cams[static_cast<std::size_t>(camera)].map);
        (void)cudaFree(cams[static_cast<std::size_t>(camera)].weight);
    }
    for (int camera = 0; camera < camera_count; ++camera) {
        if (bayer_bands[static_cast<std::size_t>(camera)] != nullptr) {
            (void)cudaFreeHost(bayer_bands[static_cast<std::size_t>(camera)]);
        }
        if (bgr_bands[static_cast<std::size_t>(camera)] != nullptr) {
            (void)cudaFreeHost(bgr_bands[static_cast<std::size_t>(camera)]);
        }
    }
    (void)cudaFreeHost(host_bayer);
    (void)cudaFreeHost(host_bgr);
    (void)cudaFreeHost(host_out);
    (void)cudaFree(d_out);
    (void)cudaFree(d_stage);
    (void)cudaFree(d_bayer);
    (void)cudaFree(d_image);
    (void)cudaFree(d_cams);
    (void)cudaStreamDestroy(stream);
    (void)cudaGetLastError();
    return 0;
}

}  // namespace

int deviceCount() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    return count;
}

#endif  // HIK_QUAD_ENABLE_CUDA

}  // namespace

int main(int argc, char** argv) {
    Options options;
    if (!parseArgs(argc, argv, &options)) {
        usage();
        return 2;
    }
#ifdef HIK_QUAD_ENABLE_CUDA
    if (deviceCount() <= 0) {
        std::printf("bench_gpu: no CUDA device; nothing to benchmark\n");
        return 0;
    }

    const std::string frames_dir =
        findExisting({options.frames_dir, "../" + options.frames_dir,
                      "../../" + options.frames_dir});
    if (frames_dir.empty()) {
        std::fprintf(stderr, "frames dir not found (tried %s)\n", options.frames_dir.c_str());
        return 1;
    }
    const std::string calibration =
        findExisting({options.calibration_dir, "../" + options.calibration_dir,
                      "../../" + options.calibration_dir});
    if (calibration.empty()) {
        std::fprintf(stderr, "calibration dir not found (tried %s)\n",
                     options.calibration_dir.c_str());
        return 1;
    }

    std::vector<cv::Mat> images;
    for (int camera = 0; camera < options.camera_count; ++camera) {
        const std::string path =
            (fs::path(frames_dir) / ("cam" + std::to_string(camera) + ".png")).string();
        cv::Mat image = cv::imread(path, cv::IMREAD_COLOR);
        if (image.empty()) {
            std::fprintf(stderr, "cannot read %s\n", path.c_str());
            return 1;
        }
        images.push_back(image);
    }
    std::printf("bench_gpu: frames=%s (%dx%d x%d) calibration=%s\n", frames_dir.c_str(),
                images[0].cols, images[0].rows, options.camera_count, calibration.c_str());

    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, options.device) == cudaSuccess) {
        std::printf("device: %s cc=%d.%d sm=%d L2=%dKB mem=%.1fGB\n", properties.name,
                    properties.major, properties.minor, properties.multiProcessorCount,
                    static_cast<int>(properties.l2CacheSize / 1024),
                    static_cast<double>(properties.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
    }
    const DeviceMemory before = deviceMemory();
    std::printf("device mem used before engine: %.1f MB\n",
                static_cast<double>(before.used) / (1024.0 * 1024.0));

    if (options.micro) {
        return runMicroBench(options, images, options.camera_count, calibration);
    }

    bool did_any = false;
    for (const std::string mode : {"bayer", "bgr"}) {
        if (options.mode != "both" && options.mode != mode) {
            continue;
        }
        const bool bayer = mode == "bayer";
        const PassResult result =
            runPass(options, bayer, images, options.camera_count, calibration);
        if (!result.ok) {
            std::fprintf(stderr, "pass %s failed\n", mode.c_str());
            return 1;
        }
        did_any = true;
        std::printf(
            "\n=== mode=%s pinned=%d sample=%s roi=%d streams=%d cams=%d warmup=%d iters=%d\n",
            mode.c_str(), options.pinned ? 1 : 0, options.sample_texture ? "texture" : "ldg",
            options.roi ? 1 : 0, options.streams, options.camera_count, options.warmup,
            options.iters);
        std::printf("latency: P50=%.3f ms  P95=%.3f ms  mean=%.3f ms  fps(P50)=%.1f  fps(mean)=%.1f\n",
                    result.p50_ms, result.p95_ms, result.mean_ms,
                    1000.0 / std::max(result.p50_ms, 1e-9),
                    1000.0 / std::max(result.mean_ms, 1e-9));
        std::printf(
            "stages : h2d=%.3f demosaic=%.3f remap+blend=%.3f d2h=%.3f | engine_total=%.3f "
            "upload_cpu=%.3f (ms, avg)\n",
            result.stage_h2d, result.stage_demosaic, result.stage_fused, result.stage_d2h,
            result.stage_total, result.stage_upload_cpu);
        if (result.psnr_mean > 0.0) {
            std::printf("quality: PSNR mean=%.2f dB min=%.2f dB max|diff|=%d  (ref %s, CPU %.2f ms)\n",
                        result.psnr_mean, result.psnr_min, static_cast<int>(result.max_abs_diff),
                        result.reference_source.c_str(), result.cpu_p50_ms);
            if (result.psnr_mean < 35.0) {
                std::printf("WARNING: PSNR below the 35 dB acceptance target\n");
            }
        } else {
            std::printf("quality: CPU reference unavailable, PSNR skipped\n");
        }
        std::printf(
            "memory : device_used after_configure=%.1f MB after_loop=%.1f MB delta=%.1f MB | "
            "host_rss=%ld MB\n",
            static_cast<double>(result.device_used_after_configure) / (1024.0 * 1024.0),
            static_cast<double>(result.device_used_after_loop) / (1024.0 * 1024.0),
            static_cast<double>(result.device_used_after_loop) /
                    (1024.0 * 1024.0) -
                static_cast<double>(result.device_used_after_configure) / (1024.0 * 1024.0),
            result.host_rss_mb);
        if (result.p50_ms > 5.0) {
            std::printf("WARNING: P50 above the 5 ms (20 fps) target\n");
        }
    }
    if (!did_any) {
        std::fprintf(stderr, "no pass selected by --mode %s\n", options.mode.c_str());
        return 2;
    }
    (void)cudaGetLastError();
    return 0;
#else
    std::printf("bench_gpu: built without CUDA (HIK_QUAD_ENABLE_CUDA=OFF); nothing to benchmark\n");
    return 0;
#endif
}
