// avm_bench: steady-state latency benchmark for the two schemes.
//
// Feeds the same 4 images `--frames` times through the configured engine and
// reports the wall-clock distribution of stitch() plus, when the backend
// exposes it (CPU), the per-stage breakdown. No camera, no display, no sync.
//
//   avm_bench --calib <run> --input <dir> --static  --frames 60
//   avm_bench --calib <run> --input <dir> --dynamic --frames 60
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "avm/config.hpp"
#include "avm/frame.hpp"
#include "avm/image_io.hpp"
#include "avm/stitch.hpp"
#include "avm/stitch_gpu.hpp"

namespace {

struct Options {
    std::string calib;
    std::string input;
    std::string config;
    std::string json;
    std::string backend;
    bool dynamic = false;
    bool no_gain = false;
    int frames = 30;
    int warmup = 3;
    int cameras = 0;
};

void usage() {
    std::printf(
        "avm_bench --calib <run_dir> --input <dir> [--static|--dynamic]\n"
        "          [--config cfg.json] [--frames N] [--warmup N] [--backend cpu|gpu]\n"
        "          [--json out.json] [--no-gain] [--cameras N]\n");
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
            if (!value(&options->calib)) return false;
        } else if (argument == "--input") {
            if (!value(&options->input)) return false;
        } else if (argument == "--config") {
            if (!value(&options->config)) return false;
        } else if (argument == "--json") {
            if (!value(&options->json)) return false;
        } else if (argument == "--backend") {
            if (!value(&options->backend)) return false;
        } else if (argument == "--frames") {
            std::string text;
            if (!value(&text)) return false;
            options->frames = std::max(1, std::stoi(text));
        } else if (argument == "--warmup") {
            std::string text;
            if (!value(&text)) return false;
            options->warmup = std::max(0, std::stoi(text));
        } else if (argument == "--cameras") {
            std::string text;
            if (!value(&text)) return false;
            options->cameras = std::stoi(text);
        } else if (argument == "--static") {
            options->dynamic = false;
        } else if (argument == "--dynamic") {
            options->dynamic = true;
        } else if (argument == "--no-gain") {
            options->no_gain = true;
        } else {
            *error = "unknown argument: " + argument;
            return false;
        }
    }
    if (options->calib.empty() || options->input.empty()) {
        *error = "--calib and --input are required";
        return false;
    }
    return true;
}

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

}  // namespace

int main(int argc, char** argv) {
    Options options;
    std::string error;
    if (!parseOptions(argc, argv, &options, &error)) {
        std::fprintf(stderr, "avm_bench: %s\n\n", error.c_str());
        usage();
        return 2;
    }
    avm::SeamConfig config =
        options.dynamic ? avm::defaultDynamicConfig() : avm::defaultStaticConfig();
    std::string config_error;
    if (!options.config.empty() &&
        !avm::loadSeamConfig(options.config, &config, &config_error)) {
        std::fprintf(stderr, "avm_bench: %s\n", config_error.c_str());
        return 1;
    }
    config.stitch.calibration_dir = options.calib;
    if (!options.backend.empty()) {
        config.backend = options.backend;
    }
    if (options.cameras > 0) {
        config.stitch.camera_count = options.cameras;
    }
    if (options.no_gain) {
        config.gain = false;
    }
    config.stitch.apply_gain = config.gain;
    avm::resolveRunRelativePaths(&config);
    config.stitch.dynamic_seam.enabled = options.dynamic;

    const int camera_count = config.stitch.camera_count;
    std::vector<cv::Mat> images(static_cast<std::size_t>(camera_count));
    for (int camera = 0; camera < camera_count; ++camera) {
        std::string path;
        if (!findCameraImage(options.input, camera, &path)) {
            std::fprintf(stderr, "avm_bench: no image for camera %d under %s\n", camera,
                         options.input.c_str());
            return 1;
        }
        std::string read_error;
        if (!avm::readImageBgr(path, &images[static_cast<std::size_t>(camera)], &read_error)) {
            std::fprintf(stderr, "avm_bench: %s\n", read_error.c_str());
            return 1;
        }
    }
    if (config.stitch.source_width == 0) {
        config.stitch.source_width = images[0].cols;
        config.stitch.source_height = images[0].rows;
    }

    std::unique_ptr<avm::StitchEngine> engine;
    if (config.backend == "gpu") {
        if (!avm::gpuStitchAvailable()) {
            std::fprintf(stderr, "avm_bench: CUDA backend unavailable: %s\n",
                         avm::gpuStitchUnavailableReason().c_str());
            return 2;
        }
        engine = avm::createGpuStitchEngine(avm::GpuStitchConfig{});
    } else {
        engine = avm::createCpuStitchEngine();
    }
    if (!engine) {
        std::fprintf(stderr, "avm_bench: engine creation failed\n");
        return 1;
    }
    std::string configure_error;
    if (!engine->configure(config.stitch, &configure_error)) {
        std::fprintf(stderr, "avm_bench: configure failed: %s\n", configure_error.c_str());
        return 1;
    }

    cv::Mat out;
    out.create(config.stitch.out_height, config.stitch.out_width, CV_8UC3);
    std::vector<double> samples;
    std::vector<double> demosaic;
    std::vector<double> blend;
    std::vector<double> seam;
    auto* cpu = dynamic_cast<avm::CpuStitchEngine*>(engine.get());

    const int total = options.warmup + options.frames;
    for (int frame_index = 0; frame_index < total; ++frame_index) {
        avm::SyncedSet set;
        set.index = static_cast<std::uint64_t>(frame_index);
        set.target_ns = static_cast<std::int64_t>(frame_index) * 33333333;
        set.pair_ok = true;
        set.frames.resize(static_cast<std::size_t>(camera_count));
        for (int camera = 0; camera < camera_count; ++camera) {
            avm::Frame& frame = set.frames[static_cast<std::size_t>(camera)];
            frame.camera_index = camera;
            frame.sequence = static_cast<std::uint64_t>(frame_index);
            frame.width = static_cast<std::uint32_t>(images[static_cast<std::size_t>(camera)].cols);
            frame.height = static_cast<std::uint32_t>(images[static_cast<std::size_t>(camera)].rows);
            frame.format = avm::PixelFormat::BGR8;
            frame.raw = images[static_cast<std::size_t>(camera)];
            frame.complete = true;
            frame.host_rx_ns = set.target_ns;
            frame.host_time_ns = set.target_ns;
        }
        const auto begin = std::chrono::steady_clock::now();
        std::string stitch_error;
        if (!engine->stitch(set, out, &stitch_error)) {
            std::fprintf(stderr, "avm_bench: frame %d failed: %s\n", frame_index,
                         stitch_error.c_str());
            return 1;
        }
        const auto end = std::chrono::steady_clock::now();
        const double elapsed_ms =
            std::chrono::duration<double, std::milli>(end - begin).count();
        if (frame_index < options.warmup) {
            continue;
        }
        samples.push_back(elapsed_ms);
        if (cpu != nullptr) {
            const avm::StitchTimings& timings = cpu->lastTimings();
            demosaic.push_back(timings.demosaic_ms);
            blend.push_back(timings.blend_ms);
            seam.push_back(timings.seam_dp_ms + timings.seam_energy_ms +
                           timings.seam_weight_ms + timings.seam_smooth_ms);
        }
    }

    double sum = 0.0;
    for (double value : samples) {
        sum += value;
    }
    const double mean = sum / static_cast<double>(samples.size());
    const double p50 = percentile(samples, 0.5);
    const double p95 = percentile(samples, 0.95);
    const double minimum = *std::min_element(samples.begin(), samples.end());
    const double maximum = *std::max_element(samples.begin(), samples.end());
    std::printf("engine: %s | scheme: %s | %dx%d -> %dx%d | frames: %d (+%d warmup)\n",
                engine->name().c_str(), options.dynamic ? "dynamic" : "static",
                config.stitch.source_width, config.stitch.source_height,
                config.stitch.out_width, config.stitch.out_height, options.frames,
                options.warmup);
    std::printf("stitch: p50 %.2f ms, p95 %.2f ms, mean %.2f ms, min %.2f ms, max %.2f ms "
                "~ %.1f fps\n",
                p50, p95, mean, minimum, maximum, 1000.0 / std::max(p50, 1e-9));
    if (cpu != nullptr) {
        std::printf("cpu stages (p50): demosaic %.2f ms, blend %.2f ms, seam %.2f ms\n",
                    percentile(demosaic, 0.5), percentile(blend, 0.5),
                    percentile(seam, 0.5));
    }
    if (!options.json.empty()) {
        std::ofstream stream(options.json);
        if (!stream) {
            std::fprintf(stderr, "avm_bench: cannot write %s\n", options.json.c_str());
            return 1;
        }
        stream << "{\n"
               << "  \"scheme\": \"" << (options.dynamic ? "dynamic" : "static") << "\",\n"
               << "  \"engine\": \"" << engine->name() << "\",\n"
               << "  \"frames\": " << options.frames << ",\n"
               << "  \"p50_ms\": " << p50 << ",\n"
               << "  \"p95_ms\": " << p95 << ",\n"
               << "  \"mean_ms\": " << mean << ",\n"
               << "  \"min_ms\": " << minimum << ",\n"
               << "  \"max_ms\": " << maximum << "\n"
               << "}\n";
        std::printf("wrote %s\n", options.json.c_str());
    }
    return 0;
}
