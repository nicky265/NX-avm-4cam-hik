// hik_quad_live: P1 realtime pipeline skeleton.
//
// Source -> SyncSelector -> StitchEngine -> DisplaySink, with Stats wired at
// every stage. P1 purposes: prove the layered interfaces, replay the recorded
// data end-to-end, and produce baseline numbers. Direction work (CUDA, capture
// threading, WebRTC, LUT v2, watchdog) belongs to P2 and replaces the stubs
// marked in docs/ARCHITECTURE.md.
#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "hikquad/live/config.hpp"
#include "hikquad/live/display.hpp"
#include "hikquad/live/frame.hpp"
#include "hikquad/live/frame_source.hpp"
#include "hikquad/live/stats.hpp"
#include "hikquad/live/stitch.hpp"
#include "hikquad/live/stitch_gpu.hpp"
#include "hikquad/live/sync.hpp"
// Internal header: the app target only exposes include/, not src/ (CMakeLists is
// out of scope for this change). ReplayFrameSource reports no channel snapshot.
#include "../src/live/camera_source_diagnostics.hpp"

namespace {

std::atomic<bool> g_stop{false};

void onSignal(int) { g_stop.store(true); }

void printUsage() {
    std::cout
        << "usage: hik_quad_live [options]\n"
        << "  --config PATH        live config (default: config/live.json)\n"
        << "  --source MODE        camera|replay (override config)\n"
        << "  --replay-dir PATH    replay directory (override config)\n"
        << "  --replay-mode MODE   auto|synced|videos (default: auto)\n"
        << "  --realtime BOOL      replay pacing: 1=20fps wall clock, 0=as fast as possible\n"
        << "  --loop BOOL          replay loop (default: config)\n"
        << "  --stitch MODE        cpu|gpu|none (none = capture+sync only; no display)\n"
        << "  --display MODE       none|file|mjpeg|rtsp|webrtc\n"
        << "  --out PATH           output file for --display file\n"
        << "  --duration SECONDS   stop after N seconds (0 = until SIGINT/end)\n"
        << "  --status-port PORT   /status HTTP port (0 = off)\n"
        << "  --stats-csv PATH     write per-second stats CSV (append)\n"
        << "  --calib PATH         calibration directory (overrides config)\n"
        << "  --lut-dir PATH       LUT root (default: calibration dir)\n"
        << "  --verbose            per-frame log line\n"
        << "  --help               this text\n"
        << "\n"
        << "examples:\n"
        << "  hik_quad_live --source replay --replay-dir data/replay/fullres \\\n"
        << "      --stitch cpu --display file --duration 5 --out /tmp/p1_pano.mp4\n"
        << "  hik_quad_live --source replay --replay-dir data/replay/live1440 \\\n"
        << "      --stitch none --display none --realtime 1 --duration 5\n";
}

struct Options {
    std::string config_path;
    std::string source;
    std::string replay_dir;
    std::string replay_mode;
    std::string stitch;
    std::string display;
    std::string out_path;
    std::string stats_csv;
    std::string calib_dir;
    std::string lut_dir;
    double duration_s = 0.0;
    int status_port = -1;
    int realtime = -1;
    int loop = -1;
    bool verbose = false;
};

bool takeValue(int argc, char** argv, int* index, std::string* value, std::string* error) {
    if (*index + 1 >= argc) {
        *error = std::string("missing value for ") + argv[*index];
        return false;
    }
    *value = argv[++(*index)];
    return true;
}

bool parseBool(const std::string& text, bool* value) {
    if (text == "1" || text == "true" || text == "yes" || text == "on") {
        *value = true;
        return true;
    }
    if (text == "0" || text == "false" || text == "no" || text == "off") {
        *value = false;
        return true;
    }
    return false;
}

bool parseArgs(int argc, char** argv, Options* options, std::string* error) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        std::string value;
        if (arg == "--help" || arg == "-h") {
            printUsage();
            std::exit(0);
        } else if (arg == "--verbose") {
            options->verbose = true;
        } else if (arg == "--config") {
            if (!takeValue(argc, argv, &i, &value, error)) return false;
            options->config_path = value;
        } else if (arg == "--source") {
            if (!takeValue(argc, argv, &i, &value, error)) return false;
            options->source = value;
        } else if (arg == "--replay-dir") {
            if (!takeValue(argc, argv, &i, &value, error)) return false;
            options->replay_dir = value;
        } else if (arg == "--replay-mode") {
            if (!takeValue(argc, argv, &i, &value, error)) return false;
            options->replay_mode = value;
        } else if (arg == "--stitch") {
            if (!takeValue(argc, argv, &i, &value, error)) return false;
            options->stitch = value;
        } else if (arg == "--display") {
            if (!takeValue(argc, argv, &i, &value, error)) return false;
            options->display = value;
        } else if (arg == "--out") {
            if (!takeValue(argc, argv, &i, &value, error)) return false;
            options->out_path = value;
        } else if (arg == "--stats-csv") {
            if (!takeValue(argc, argv, &i, &value, error)) return false;
            options->stats_csv = value;
        } else if (arg == "--calib") {
            if (!takeValue(argc, argv, &i, &value, error)) return false;
            options->calib_dir = value;
        } else if (arg == "--lut-dir") {
            if (!takeValue(argc, argv, &i, &value, error)) return false;
            options->lut_dir = value;
        } else if (arg == "--duration") {
            if (!takeValue(argc, argv, &i, &value, error)) return false;
            try {
                options->duration_s = std::stod(value);
            } catch (const std::exception&) {
                *error = "invalid --duration: " + value;
                return false;
            }
        } else if (arg == "--status-port") {
            if (!takeValue(argc, argv, &i, &value, error)) return false;
            options->status_port = std::atoi(value.c_str());
        } else if (arg == "--realtime") {
            if (!takeValue(argc, argv, &i, &value, error)) return false;
            bool flag = false;
            if (!parseBool(value, &flag)) {
                *error = "invalid --realtime (use 0|1)";
                return false;
            }
            options->realtime = flag ? 1 : 0;
        } else if (arg == "--loop") {
            if (!takeValue(argc, argv, &i, &value, error)) return false;
            bool flag = false;
            if (!parseBool(value, &flag)) {
                *error = "invalid --loop (use 0|1)";
                return false;
            }
            options->loop = flag ? 1 : 0;
        } else {
            *error = "unknown option: " + arg;
            return false;
        }
    }
    return true;
}

std::string lower(std::string text) {
    for (char& c : text) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return text;
}

void printPercentiles(const char* label, const hikquad::live::Percentiles& p) {
    std::printf("  %-22s p50=%8.3f  p95=%8.3f  p99=%8.3f  max=%8.3f  mean=%8.3f  (n=%llu)\n",
                label, p.p50, p.p95, p.p99, p.max, p.mean,
                static_cast<unsigned long long>(p.count));
}

}  // namespace

int main(int argc, char** argv) {
    Options options;
    std::string error;
    if (!parseArgs(argc, argv, &options, &error)) {
        std::cerr << "error: " << error << "\n";
        printUsage();
        return 2;
    }

    std::signal(SIGINT, onSignal);
    std::signal(SIGTERM, onSignal);

    try {
        hikquad::live::LiveConfig config = options.config_path.empty()
                                                ? hikquad::live::loadDefaultLiveConfig()
                                                : hikquad::live::loadLiveConfig(options.config_path);

        if (!options.source.empty()) config.source = lower(options.source);
        if (!options.replay_dir.empty()) config.replay.dir = options.replay_dir;
        if (!options.replay_mode.empty()) {
            config.replay.mode = hikquad::live::parseReplayMode(lower(options.replay_mode));
        }
        if (!options.stitch.empty()) config.stitch_backend = lower(options.stitch);
        if (!options.display.empty()) config.display.backend = lower(options.display);
        if (!options.out_path.empty()) config.display.out_path = options.out_path;
        if (!options.stats_csv.empty()) config.stats.csv_path = options.stats_csv;
        if (!options.calib_dir.empty()) config.calibration_dir = options.calib_dir;
        if (!options.lut_dir.empty()) config.lut_dir = options.lut_dir;
        if (options.realtime >= 0) config.replay.realtime = options.realtime != 0;
        if (options.loop >= 0) config.replay.loop = options.loop != 0;
        if (options.status_port >= 0) config.stats.status_port = options.status_port;
        if (config.stitch_backend == "none" && config.display.backend != "none") {
            throw std::runtime_error("--stitch none only supports --display none");
        }
        if (config.source != "camera" && config.source != "replay") {
            throw std::runtime_error("source must be camera|replay, got '" + config.source + "'");
        }
        if (config.stitch_backend != "cpu" && config.stitch_backend != "gpu" &&
            config.stitch_backend != "none") {
            throw std::runtime_error("stitch must be cpu|gpu|none, got '" +
                                     config.stitch_backend + "'");
        }

        // Fail before touching a camera if the GPU backend was not built.
        if (config.stitch_backend == "gpu" && !hikquad::live::gpuStitchAvailable()) {
            throw std::runtime_error("GPU stitch unavailable: " +
                                     hikquad::live::gpuStitchUnavailableReason());
        }

        // Size validation: config == intrinsics == LUT. `--stitch none` is a
        // diagnostic capture+sync mode used to time replay sources without a
        // calibration set (e.g. live1440), so it skips calibration entirely.
        if (config.stitch_backend != "none") {
            hikquad::live::validateLiveConfig(config);
        }

        hikquad::live::FrameSourceConfig source_config;
        source_config.camera_count = config.camera.count > 0 ? config.camera.count
                                                             : config.camera_count;
        if (config.stitch_backend != "none") {
            // --stitch none times the source/sync path for recordings that have
            // no matching calibration (live1440); let the replay probe decide.
            source_config.width = config.camera.width;
            source_config.height = config.camera.height;
        }
        source_config.replay = config.replay;

        std::unique_ptr<hikquad::live::FrameSource> source;
        if (config.source == "camera") {
            source = std::make_unique<hikquad::live::CameraFrameSource>(config.camera,
                                                                        config.auto_exposure);
        } else {
            source = std::make_unique<hikquad::live::ReplayFrameSource>(config.replay);
        }
        source->start(source_config);
        const cv::Size source_size = source->frameSize();
        if (source_size.width <= 0 || source_size.height <= 0) {
            throw std::runtime_error("source reported an empty frame size");
        }
        if (config.stitch_backend != "none" &&
            (source_size.width != config.camera.width ||
             source_size.height != config.camera.height)) {
            throw std::runtime_error(
                "source frame size " + std::to_string(source_size.width) + "x" +
                std::to_string(source_size.height) + " does not match config camera " +
                std::to_string(config.camera.width) + "x" +
                std::to_string(config.camera.height));
        }

        std::unique_ptr<hikquad::live::StitchEngine> engine;
        if (config.stitch_backend == "cpu") {
            engine = hikquad::live::createCpuStitchEngine();
        } else if (config.stitch_backend == "gpu") {
            if (!hikquad::live::gpuStitchAvailable()) {
                throw std::runtime_error("GPU stitch unavailable: " +
                                         hikquad::live::gpuStitchUnavailableReason());
            }
            hikquad::live::GpuStitchConfig gpu_config;
            gpu_config.device_id = config.gpu.device_id;
            gpu_config.use_pinned_host = config.gpu.use_pinned_host;
            gpu_config.streams = std::max(1, config.gpu.streams);
            engine = hikquad::live::createGpuStitchEngine(gpu_config);
            if (!engine) {
                throw std::runtime_error("GPU stitch unavailable: " +
                                         hikquad::live::gpuStitchUnavailableReason());
            }
        }

        cv::Mat panorama;
        if (engine) {
            hikquad::live::StitchConfig stitch_config;
            stitch_config.camera_count = source->cameraCount();
            stitch_config.source_width = source_size.width;
            stitch_config.source_height = source_size.height;
            stitch_config.out_width = config.out_width;
            stitch_config.out_height = config.out_height;
            stitch_config.calibration_dir = config.calibration_dir;
            stitch_config.lut_dir = config.lut_dir;
            stitch_config.allow_invalid_weight_map = config.allow_invalid_weight_map;
            stitch_config.adaptive_feather = config.adaptive_feather;
            stitch_config.dynamic_seam = config.dynamic_seam;
            std::string stitch_error;
            if (!engine->configure(stitch_config, &stitch_error)) {
                throw std::runtime_error("stitch configure failed: " + stitch_error);
            }
            panorama.create(cv::Size(config.out_width, config.out_height), CV_8UC3);
        }

        auto sink = hikquad::live::createDisplaySink(config.display.backend, &error);
        if (!sink) {
            throw std::runtime_error(error);
        }
        config.display.width = config.out_width;
        config.display.height = config.out_height;
        if (!sink->start(config.display, &error)) {
            throw std::runtime_error("display start failed: " + error);
        }

        // Derive the stats watchdog thresholds from the configured capture
        // rate: the built-in 18/18/20 defaults assume 20 fps and report a
        // healthy 10 fps pipeline as a permanent fps/skew storm. Explicit
        // HIKQ_STATS_* variables still win (overwrite = 0).
        {
            char value[32];
            const auto set_derived = [&value](const char* name, double derived) {
                std::snprintf(value, sizeof(value), "%.3f", derived);
                ::setenv(name, value, 0);
            };
            if (config.camera.fps > 0.0) {
                set_derived("HIKQ_STATS_FPS_MIN", 0.9 * config.camera.fps);
                set_derived("HIKQ_STATS_CAM_FPS_MIN", 0.85 * config.camera.fps);
            }
            if (config.sync_max_skew_configured) {
                set_derived("HIKQ_STATS_SKEW_P95_MS", config.sync_max_skew_ms);
            }
        }
        hikquad::live::Stats stats(config.stats);
        stats.setWatchdogCallback([](const std::string& reason) {
            std::cerr << "[watchdog] " << reason << "\n";
        });
        stats.setRestartCallback([]() { std::cerr << "[watchdog] restart requested\n"; });
        if (!config.stats.csv_path.empty()) {
            std::string csv_error;
            if (!stats.openCsv(config.stats.csv_path, &csv_error)) {
                std::cerr << "warning: " << csv_error << "\n";
            }
        }
        if (config.stats.status_port > 0) {
            std::string status_error;
            if (!stats.startStatusServer(config.stats.status_port, &status_error)) {
                std::cerr << "warning: " << status_error << "\n";
            }
        }
        // P2-C: capture channel diagnostics once per second and feed the
        // per-camera health view. Replay sources report false; nothing changes.
        auto last_channel_snapshot = std::chrono::steady_clock::now() -
                                     std::chrono::seconds(1);

        hikquad::live::SyncConfig sync_config;
        sync_config.camera_count = source->cameraCount();
        sync_config.max_skew_ms = config.sync_max_skew_ms;
        sync_config.max_age_ms = config.sync_max_age_ms;
        hikquad::live::SyncSelector selector(sync_config);

        std::printf("[live] source=%s (%s) stitch=%s display=%s size=%dx%d -> %dx%d\n",
                    source->name().c_str(), config.source.c_str(),
                    config.stitch_backend.c_str(), sink->name().c_str(), source_size.width,
                    source_size.height, config.out_width, config.out_height);
        std::fflush(stdout);

        const auto wall_start = std::chrono::steady_clock::now();
        std::uint64_t records = 0;
        std::uint64_t stitch_failures = 0;
        bool printed_first_error = false;
        std::string first_error;

        while (!g_stop.load()) {
            if (options.duration_s > 0.0) {
                const double elapsed =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start)
                        .count();
                if (elapsed >= options.duration_s) {
                    break;
                }
            }

            // Per-camera / global health (P2-C): poll the capture layer at 1 Hz.
            const auto now_ns = std::chrono::steady_clock::now();
            if (now_ns - last_channel_snapshot >= std::chrono::seconds(1)) {
                last_channel_snapshot = now_ns;
                std::vector<hikquad::live::capture::ChannelDiagnostics> channels;
                if (hikquad::live::capture::snapshotCameraChannels(*source, &channels)) {
                    std::vector<hikquad::live::CameraHealth> health;
                    health.reserve(channels.size());
                    for (const auto& channel : channels) {
                        hikquad::live::CameraHealth camera;
                        camera.index = channel.camera_index;
                        camera.serial = channel.serial;
                        camera.frames = channel.frames;
                        camera.incomplete = channel.incomplete;
                        camera.timeouts = channel.timeouts;
                        camera.reconnects = channel.reconnects;
                        camera.watchdog_reconnects = channel.watchdog_reconnects;
                        camera.grab_errors = channel.grab_errors;
                        camera.incomplete_run = channel.incomplete_run;
                        camera.open = channel.open;
                        camera.failed = channel.failed;
                        camera.last_transport = channel.last_transport;
                        camera.last_expected = channel.last_expected;
                        health.push_back(std::move(camera));
                    }
                    stats.recordCameraHealth(health);
                }
            }

            hikquad::live::SyncedSet set;
            if (!source->waitFrameSet(set, std::chrono::milliseconds(1000))) {
                if (source->exhausted()) {
                    break;
                }
                stats.recordTimeout();
                continue;
            }
            const std::int64_t sync_ns = hikquad::live::monotonicNowNs();

            hikquad::live::FrameRecord record;
            record.sequence = set.index;
            record.capture_ns = 0;
            for (const hikquad::live::Frame& frame : set.frames) {
                record.capture_ns = std::max(record.capture_ns, frame.host_rx_ns);
                stats.recordCameraFrame(frame.camera_index);
            }
            record.sync_ns = sync_ns;

            const bool pair_ok = selector.select(set);
            if (!pair_ok) {
                record.pair_ok = false;
                record.skew_ms = set.skew_ms;
                stats.recordFrame(record);
                if (options.verbose || !printed_first_error) {
                    std::cerr << "[sync] dropped set " << set.index << ": " << set.drop_reason
                              << " (skew=" << set.skew_ms << " ms)\n";
                    printed_first_error = true;
                }
                continue;
            }

            record.pair_ok = true;
            record.skew_ms = set.skew_ms;
            // Per-camera preview feeds (GET /cam/<i> on the MJPEG sink): the
            // sink clones the raw frames only while a preview client is
            // connected, so normal live viewing pays nothing for them.
            if (sink->cameraStreamsWanted()) {
                for (const hikquad::live::Frame& frame : set.frames) {
                    sink->pushCamera(frame.camera_index, frame.raw, frame.format);
                }
            }
            if (engine) {
                record.stitch_begin_ns = hikquad::live::monotonicNowNs();
                std::string stitch_error;
                const bool ok = engine->stitch(set, panorama, &stitch_error);
                record.stitch_end_ns = hikquad::live::monotonicNowNs();
                if (!ok) {
                    stitch_failures++;
                    if (first_error.empty()) {
                        first_error = stitch_error;
                    }
                    stats.recordPairFailed();
                    if (options.verbose || stitch_failures <= 3) {
                        std::cerr << "[stitch] failed: " << stitch_error << "\n";
                    }
                    continue;
                }
            } else {
                record.stitch_begin_ns = hikquad::live::monotonicNowNs();
                record.stitch_end_ns = record.stitch_begin_ns;
            }

            if (!engine) {
                // Capture+sync diagnostics: no panorama to display.
                record.display_begin_ns = record.stitch_end_ns;
                record.display_end_ns = record.stitch_end_ns;
                stats.recordFrame(record);
                records++;
                continue;
            }

            record.display_begin_ns = hikquad::live::monotonicNowNs();
            bool dropped = false;
            std::string display_error;
            const bool pushed = sink->push(panorama, &dropped, &display_error);
            record.display_end_ns = hikquad::live::monotonicNowNs();
            record.display_dropped = dropped;
            if (!pushed && first_error.empty()) {
                first_error = display_error;
            }
            stats.recordFrame(record);
            records++;

            if (options.verbose) {
                std::printf(
                    "set=%-6llu skew=%6.2fms stitch=%7.3fms display=%7.3fms e2e=%7.2fms%s\n",
                    static_cast<unsigned long long>(set.index), set.skew_ms, record.stitch_ms(),
                    record.display_ms(), record.end_to_end_ms(), dropped ? " DROPPED" : "");
                std::fflush(stdout);
            }
        }

        source->stop();
        sink->stop();

        const double elapsed =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start).count();
        const hikquad::live::StatsSnapshot snap = stats.snapshot();
        std::printf("\n[summary] frames=%llu elapsed=%.2fs fps=%.2f pairs_ok=%llu "
                    "pairs_failed=%llu dropped=%llu timeouts=%llu\n",
                    static_cast<unsigned long long>(snap.frames), elapsed, snap.fps,
                    static_cast<unsigned long long>(snap.pairs_ok),
                    static_cast<unsigned long long>(snap.pairs_failed),
                    static_cast<unsigned long long>(snap.dropped_display),
                    static_cast<unsigned long long>(snap.timeouts));
        std::printf("[summary] camera_frames=%llu,%llu,%llu,%llu stitch_failures=%llu\n",
                    static_cast<unsigned long long>(snap.camera_frames[0]),
                    static_cast<unsigned long long>(snap.camera_frames[1]),
                    static_cast<unsigned long long>(snap.camera_frames[2]),
                    static_cast<unsigned long long>(snap.camera_frames[3]),
                    static_cast<unsigned long long>(stitch_failures));
        std::printf("[summary] health=%s health_reasons=%zu cameras=%zu\n",
                    hikquad::live::healthStateName(snap.health), snap.health_reasons.size(),
                    snap.cameras.size());
        printPercentiles("capture_age_ms", snap.capture_age_ms);
        printPercentiles("stitch_ms", snap.stitch_ms);
        printPercentiles("display_ms", snap.display_ms);
        printPercentiles("end_to_end_ms", snap.end_to_end_ms);
        printPercentiles("skew_ms", snap.skew_ms);
        std::printf("[summary] stats_json=%s\n", stats.snapshotJson().c_str());
        if (!first_error.empty()) {
            std::printf("[summary] first_error=%s\n", first_error.c_str());
        }
        stats.closeCsv();

        if (records == 0) {
            std::cerr << "error: no frames were processed\n";
            return 1;
        }
        return g_stop.load() ? 130 : 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
