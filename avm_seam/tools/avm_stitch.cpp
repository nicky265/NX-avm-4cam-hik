// avm_stitch: offline stitcher for the two packaged schemes.
//
//   scheme A (--static) : baked cylindrical LUT + baked DP seam weights +
//                         per-camera gain table, CPU or CUDA backend.
//   scheme B (--dynamic): scheme A plus per-frame seam solving with the
//                         temporal stabiliser; CUDA only.
//
// Input is a directory holding one image per camera (cam0..cam3 by default) in
// any format the active image backend reads (png/jpg, or PPM when the project
// is built with AVM_WITH_OPENCV=OFF). The tool replays those frames N times,
// which is what makes the temporal stabiliser meaningful on a static set: each
// repetition is a new frame with a fresh sequence number.
//
// The tool deliberately does NOT depend on the live camera, display or sync
// code; a frame here is just a cv::Mat plus camera index and sequence.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "avm/config.hpp"
#include "avm/dynamic_seam.hpp"
#include "avm/frame.hpp"
#include "avm/gain.hpp"
#include "avm/image_io.hpp"
#include "avm/stitch.hpp"
#include "avm/stitch_gpu.hpp"

namespace {

struct Options {
    std::string calib;
    std::string input;
    std::string out;
    std::string config;
    std::string lut_dir;
    std::string backend;
    bool dynamic = false;
    bool no_gain = false;
    bool verbose = false;
    int frames = 0;
    int cameras = 0;
};

void usage() {
    std::printf(
        "avm_stitch --calib <run_dir> --input <dir> --out <file|frames_%%04d.png>\n"
        "           [--static|--dynamic] [--config cfg.json] [--frames N]\n"
        "           [--backend cpu|gpu] [--lut-dir DIR] [--no-gain] [--cameras N]\n"
        "           [--verbose]\n"
        "\n"
        "  --calib    calibration run directory (camera_<k>/{intrinsics.yml,lut.bin,\n"
        "             weight.bin,weight_motion.bin,gain.json})\n"
        "  --input    directory with one image per camera (cam0.png ... cam3.png)\n"
        "  --out      output image, or a printf pattern like frames_%%04d.png\n"
        "  --static   scheme A: baked LUT + baked seam weights (default)\n"
        "  --dynamic  scheme B: per-frame seam + temporal stabiliser (needs CUDA)\n"
        "  --config   JSON config (see config/*.json); CLI flags win over it\n"
        "  --frames   number of frames to replay; REQUIRED for --dynamic (>= 2)\n"
        "  --backend  cpu|gpu; default cpu for --static, gpu for --dynamic\n"
        "  --no-gain  skip gain.json (bit-for-bit legacy hik_quad_stitch parity)\n"
        "  --cameras  camera count override (default 4)\n");
}

bool parseOptions(int argc, char** argv, Options* options, std::string* error) {
    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        auto value = [&](std::string* out) {
            if (i + 1 >= argc) {
                *error = "missing value for " + argument;
                return false;
            }
            *out = argv[++i];
            return true;
        };
        if (argument == "--help" || argument == "-h") {
            usage();
            std::exit(0);
        } else if (argument == "--calib") {
            if (!value(&options->calib)) {
                return false;
            }
        } else if (argument == "--input") {
            if (!value(&options->input)) {
                return false;
            }
        } else if (argument == "--out") {
            if (!value(&options->out)) {
                return false;
            }
        } else if (argument == "--config") {
            if (!value(&options->config)) {
                return false;
            }
        } else if (argument == "--lut-dir") {
            if (!value(&options->lut_dir)) {
                return false;
            }
        } else if (argument == "--backend") {
            if (!value(&options->backend)) {
                return false;
            }
        } else if (argument == "--static") {
            options->dynamic = false;
        } else if (argument == "--dynamic") {
            options->dynamic = true;
        } else if (argument == "--no-gain") {
            options->no_gain = true;
        } else if (argument == "--verbose") {
            options->verbose = true;
        } else if (argument == "--frames") {
            std::string text;
            if (!value(&text)) {
                return false;
            }
            try {
                options->frames = std::stoi(text);
            } catch (const std::exception&) {
                *error = "--frames expects an integer, got '" + text + "'";
                return false;
            }
        } else if (argument == "--cameras") {
            std::string text;
            if (!value(&text)) {
                return false;
            }
            try {
                options->cameras = std::stoi(text);
            } catch (const std::exception&) {
                *error = "--cameras expects an integer, got '" + text + "'";
                return false;
            }
        } else {
            *error = "unknown argument: " + argument;
            return false;
        }
    }
    if (options->calib.empty()) {
        *error = "--calib is required";
        return false;
    }
    if (options->input.empty()) {
        *error = "--input is required";
        return false;
    }
    if (options->out.empty()) {
        *error = "--out is required";
        return false;
    }
    return true;
}

/// Find the image of one camera under `directory`: cam0.png, cam_0.png, ...
bool findCameraImage(const std::string& directory, int camera, std::string* path) {
    static const char* kExtensions[] = {".png", ".jpg", ".jpeg", ".bmp", ".ppm", ".tif", ".tiff"};
    static const char* kPatterns[] = {"cam", "cam_", "camera_", "camera"};
    for (const char* pattern : kPatterns) {
        for (const char* extension : kExtensions) {
            const std::string candidate =
                directory + "/" + pattern + std::to_string(camera) + extension;
            std::FILE* file = std::fopen(candidate.c_str(), "rb");
            if (file != nullptr) {
                std::fclose(file);
                *path = candidate;
                return true;
            }
        }
    }
    return false;
}

double percentile(std::vector<double> samples, double fraction) {
    if (samples.empty()) {
        return 0.0;
    }
    std::sort(samples.begin(), samples.end());
    const double position = fraction * static_cast<double>(samples.size() - 1);
    const std::size_t low = static_cast<std::size_t>(std::floor(position));
    const std::size_t high = std::min(low + 1, samples.size() - 1);
    const double weight = position - static_cast<double>(low);
    return samples[low] * (1.0 - weight) + samples[high] * weight;
}

bool isPatternOutput(const std::string& path) {
    return path.find('%') != std::string::npos;
}

}  // namespace

int main(int argc, char** argv) {
    Options options;
    std::string error;
    if (!parseOptions(argc, argv, &options, &error)) {
        std::fprintf(stderr, "avm_stitch: %s\n\n", error.c_str());
        usage();
        return 2;
    }

    // 1. Configuration: scheme defaults <- JSON file <- CLI flags.
    avm::SeamConfig config =
        options.dynamic ? avm::defaultDynamicConfig() : avm::defaultStaticConfig();
    std::string config_error;
    if (!options.config.empty() &&
        !avm::loadSeamConfig(options.config, &config, &config_error)) {
        std::fprintf(stderr, "avm_stitch: %s\n", config_error.c_str());
        return 1;
    }
    config.stitch.calibration_dir = options.calib;
    if (!options.lut_dir.empty()) {
        config.stitch.lut_dir = options.lut_dir;
    }
    if (!options.backend.empty()) {
        config.backend = options.backend;
    }
    if (options.no_gain) {
        config.gain = false;
    }
    if (options.cameras > 0) {
        config.stitch.camera_count = options.cameras;
    }
    config.stitch.apply_gain = config.gain;
    avm::resolveRunRelativePaths(&config);
    if (options.dynamic) {
        config.stitch.dynamic_seam.enabled = true;
        if (config.backend != "gpu") {
            std::fprintf(stderr,
                         "avm_stitch: --dynamic requires the CUDA backend "
                         "(backend=%s); the per-frame seam solver is GPU-only. "
                         "Use --static for the CPU path.\n",
                         config.backend.c_str());
            return 2;
        }
    } else {
        config.stitch.dynamic_seam.enabled = false;
    }

    // 2. Frame count. Scheme B needs at least delay_frames+1 frames or the
    //    weights have no solved seam to use; make that explicit instead of
    //    silently falling back to the static weights (the historical trap).
    int frames = options.frames;
    if (frames <= 0) {
        frames = config.frames > 0 ? config.frames : 1;
    }
    if (options.dynamic && frames < 2) {
        std::fprintf(stderr,
                     "avm_stitch: --dynamic needs an explicit --frames N with N >= 2 "
                     "(delay_frames=%d blends frame N with the seam solved on frame N-1); "
                     "got %d. Refusing to fall back silently to the static weights.\n",
                     config.stitch.dynamic_seam.delay_frames, frames);
        return 2;
    }

    // 3. Input images.
    const int camera_count = config.stitch.camera_count;
    std::vector<cv::Mat> images(static_cast<std::size_t>(camera_count));
    for (int camera = 0; camera < camera_count; ++camera) {
        std::string path;
        if (!findCameraImage(options.input, camera, &path)) {
            std::fprintf(stderr,
                         "avm_stitch: no image for camera %d under %s "
                         "(looked for cam%d.png, cam_%d.png, ...)\n",
                         camera, options.input.c_str(), camera, camera);
            return 1;
        }
        std::string read_error;
        if (!avm::readImageBgr(path, &images[static_cast<std::size_t>(camera)], &read_error)) {
            std::fprintf(stderr, "avm_stitch: %s\n", read_error.c_str());
            return 1;
        }
        if (options.verbose) {
            std::printf("input cam%d: %s (%dx%d)\n", camera, path.c_str(),
                        images[static_cast<std::size_t>(camera)].cols,
                        images[static_cast<std::size_t>(camera)].rows);
        }
    }
    const int source_width = images[0].cols;
    const int source_height = images[0].rows;
    for (int camera = 0; camera < camera_count; ++camera) {
        if (images[static_cast<std::size_t>(camera)].size() != images[0].size()) {
            std::fprintf(stderr, "avm_stitch: camera %d is %dx%d but camera 0 is %dx%d\n",
                         camera, images[static_cast<std::size_t>(camera)].cols,
                         images[static_cast<std::size_t>(camera)].rows, source_width,
                         source_height);
            return 1;
        }
    }
    if (config.stitch.source_width == 0) {
        config.stitch.source_width = source_width;
    }
    if (config.stitch.source_height == 0) {
        config.stitch.source_height = source_height;
    }
    if (config.stitch.source_width != source_width ||
        config.stitch.source_height != source_height) {
        std::fprintf(stderr,
                     "avm_stitch: config expects %dx%d sources but the input is %dx%d\n",
                     config.stitch.source_width, config.stitch.source_height, source_width,
                     source_height);
        return 1;
    }

    // 4. Engine.
    std::unique_ptr<avm::StitchEngine> engine;
    if (config.backend == "gpu") {
        if (!avm::gpuStitchAvailable()) {
            std::fprintf(stderr,
                         "avm_stitch: CUDA backend is not available: %s\n"
                         "Rebuild with -DAVM_ENABLE_GPU=ON (and a working nvcc) or use "
                         "--backend cpu --static.\n",
                         avm::gpuStitchUnavailableReason().c_str());
            return 2;
        }
        engine = avm::createGpuStitchEngine(avm::GpuStitchConfig{});
    } else if (config.backend == "cpu") {
        engine = avm::createCpuStitchEngine();
    } else {
        std::fprintf(stderr, "avm_stitch: unknown backend '%s' (cpu|gpu)\n",
                     config.backend.c_str());
        return 2;
    }
    if (!engine) {
        std::fprintf(stderr, "avm_stitch: engine creation failed\n");
        return 1;
    }
    std::string configure_error;
    if (!engine->configure(config.stitch, &configure_error)) {
        std::fprintf(stderr, "avm_stitch: configure failed: %s\n", configure_error.c_str());
        return 1;
    }
    std::printf("engine: %s | scheme: %s | image io: %s\n", engine->name().c_str(),
                options.dynamic ? "dynamic (per-frame seam + stabiliser)" : "static (baked)",
                avm::imageIoName());
    std::printf("calib: %s (lut root: %s)\n", config.stitch.calibration_dir.c_str(),
                (config.stitch.lut_dir.empty() ? config.stitch.calibration_dir
                                               : config.stitch.lut_dir)
                    .c_str());
    std::printf("output: %dx%d | source: %dx%d | cameras: %d | frames: %d | gain: %s\n",
                config.stitch.out_width, config.stitch.out_height, source_width, source_height,
                camera_count, frames, config.gain ? "on" : "off (legacy parity)");
    if (config.stitch.adaptive_feather.enabled) {
        std::printf("adaptive feather: on (rest weight.bin / motion %s)\n",
                    config.stitch.adaptive_feather.alt_weight_file.c_str());
    }

    // 5. Replay loop.
    cv::Mat out;
    out.create(config.stitch.out_height, config.stitch.out_width, CV_8UC3);
    std::vector<double> timings;
    timings.reserve(static_cast<std::size_t>(frames));
    const bool pattern = isPatternOutput(options.out);
    int written = 0;
    for (int frame_index = 0; frame_index < frames; ++frame_index) {
        avm::SyncedSet set;
        set.index = static_cast<std::uint64_t>(frame_index);
        set.target_ns = static_cast<std::int64_t>(frame_index) * 33333333;
        set.pair_ok = true;
        set.frames.resize(static_cast<std::size_t>(camera_count));
        for (int camera = 0; camera < camera_count; ++camera) {
            avm::Frame& frame = set.frames[static_cast<std::size_t>(camera)];
            frame.camera_index = camera;
            frame.serial = "cam" + std::to_string(camera);
            frame.sequence = static_cast<std::uint64_t>(frame_index);
            frame.width = static_cast<std::uint32_t>(source_width);
            frame.height = static_cast<std::uint32_t>(source_height);
            frame.format = avm::PixelFormat::BGR8;
            frame.raw = images[static_cast<std::size_t>(camera)];
            frame.complete = true;
            frame.host_rx_ns = set.target_ns;
            frame.host_time_ns = set.target_ns;
        }
        const auto begin = std::chrono::steady_clock::now();
        std::string stitch_error;
        if (!engine->stitch(set, out, &stitch_error)) {
            std::fprintf(stderr, "avm_stitch: frame %d failed: %s\n", frame_index,
                         stitch_error.c_str());
            return 1;
        }
        const auto end = std::chrono::steady_clock::now();
        const double elapsed_ms =
            std::chrono::duration<double, std::milli>(end - begin).count();
        timings.push_back(elapsed_ms);
        if (options.verbose) {
            std::printf("frame %4d: %7.2f ms\n", frame_index, elapsed_ms);
        }
        if (pattern || frame_index == frames - 1) {
            std::string output = options.out;
            if (pattern) {
                char buffer[1024];
                std::snprintf(buffer, sizeof(buffer), options.out.c_str(), frame_index);
                output = buffer;
            }
            std::string write_error;
            if (!avm::writeImageBgr(output, out, &write_error)) {
                std::fprintf(stderr, "avm_stitch: %s\n", write_error.c_str());
                return 1;
            }
            ++written;
        }
    }

    const double mean = [&]() {
        double sum = 0.0;
        for (double value : timings) {
            sum += value;
        }
        return timings.empty() ? 0.0 : sum / static_cast<double>(timings.size());
    }();
    std::printf("stitched %d frame(s): p50 %.2f ms, p95 %.2f ms, mean %.2f ms; wrote %d image(s)\n",
                frames, percentile(timings, 0.5), percentile(timings, 0.95), mean, written);
    if (options.dynamic) {
        avm::DynamicSeamStatus status;
        if (avm::lastDynamicSeamStatus(&status)) {
            std::printf(
                "dynamic seam: active=%d residual(baked cut) p95 %.2f px, "
                "residual(unsupported) p95 %.2f px, path %.1f..%.1f px\n",
                status.active ? 1 : 0, status.residual_baked_cut_px,
                status.residual_unsupported_px, status.path_min, status.path_max);
        }
    }
    std::printf("output size: %dx%d\n", out.cols, out.rows);
    return 0;
}
