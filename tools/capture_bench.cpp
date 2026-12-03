// capture_bench: measures the capture + pairing path of the live pipeline.
//
// Usage:
//   capture_bench [--config config/live.json] [--source camera|replay]
//                 [--replay-dir data/replay/sync1440] [--replay-mode auto|synced|videos]
//                 [--duration 10] [--width 1440] [--height 1080] [--fps 20]
//                 [--csv data/bench/capture_camera.csv]
//
// It never stitches or displays; the goal is to isolate capture jitter, pairing
// decisions and buffer recycling. CSV rows contain one row per frame set.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <cstdint>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

#include "hikquad/live/config.hpp"
#include "hikquad/live/frame_source.hpp"
#include "hikquad/live/sync.hpp"

namespace {

std::atomic<bool> g_stop{false};

void onSignal(int) {
    g_stop = true;
}

struct Options {
    std::string config;
    std::string source = "camera";
    std::string replay_dir;
    std::string replay_mode = "auto";
    std::string csv;
    double duration = 10.0;
    int width = 0;
    int height = 0;
    double fps = 0.0;
    int count = 0;
    std::string serials;
};

std::string argValue(int argc, char** argv, int* index) {
    const std::string arg = argv[*index];
    const std::size_t eq = arg.find('=');
    if (eq != std::string::npos) {
        return arg.substr(eq + 1);
    }
    if (*index + 1 >= argc) {
        throw std::runtime_error("missing value for " + arg);
    }
    return argv[++(*index)];
}

Options parseOptions(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const std::string key = arg.substr(0, arg.find('='));
        if (key == "--config") {
            options.config = argValue(argc, argv, &i);
        } else if (key == "--source") {
            options.source = argValue(argc, argv, &i);
        } else if (key == "--replay-dir") {
            options.replay_dir = argValue(argc, argv, &i);
        } else if (key == "--replay-mode") {
            options.replay_mode = argValue(argc, argv, &i);
        } else if (key == "--duration") {
            options.duration = std::stod(argValue(argc, argv, &i));
        } else if (key == "--width") {
            options.width = std::stoi(argValue(argc, argv, &i));
        } else if (key == "--height") {
            options.height = std::stoi(argValue(argc, argv, &i));
        } else if (key == "--fps") {
            options.fps = std::stod(argValue(argc, argv, &i));
        } else if (key == "--count") {
            options.count = std::stoi(argValue(argc, argv, &i));
        } else if (key == "--serials") {
            options.serials = argValue(argc, argv, &i);
        } else if (key == "--csv") {
            options.csv = argValue(argc, argv, &i);
        } else if (key == "--help" || key == "-h") {
            std::cout
                << "usage: capture_bench [--config FILE] [--source camera|replay]\n"
                   "       [--replay-dir DIR] [--replay-mode auto|synced|videos]\n"
                   "       [--duration SEC] [--width W] [--height H] [--fps F]\n"
                   "       [--count N] [--serials s1,s2,...] [--csv FILE]\n";
            std::exit(0);
        } else {
            throw std::runtime_error("unknown option: " + arg);
        }
    }
    if (options.source != "camera" && options.source != "replay") {
        throw std::runtime_error("--source must be camera|replay");
    }
    if (options.duration <= 0.0) {
        throw std::runtime_error("--duration must be positive");
    }
    return options;
}

struct Percentiles {
    double p50 = 0.0;
    double p95 = 0.0;
    double p99 = 0.0;
    double max = 0.0;
    double mean = 0.0;
    std::size_t count = 0;
};

Percentiles percentiles(std::vector<double> values) {
    Percentiles result;
    if (values.empty()) {
        return result;
    }
    std::sort(values.begin(), values.end());
    result.count = values.size();
    auto at = [&values](double fraction) {
        const std::size_t n = values.size();
        std::size_t index = static_cast<std::size_t>(std::ceil(fraction * double(n)));
        index = index == 0 ? 0 : index - 1;
        return values[std::min(index, n - 1)];
    };
    result.p50 = at(0.50);
    result.p95 = at(0.95);
    result.p99 = at(0.99);
    result.max = values.back();
    double sum = 0.0;
    for (double value : values) {
        sum += value;
    }
    result.mean = sum / double(values.size());
    return result;
}

long residentBytes() {
    std::ifstream statm("/proc/self/statm");
    long total_pages = 0;
    long resident_pages = 0;
    if (!(statm >> total_pages >> resident_pages)) {
        return 0;
    }
    (void)total_pages;
    return resident_pages * static_cast<long>(::sysconf(_SC_PAGESIZE));
}

std::string timestamp() {
    const std::time_t now = std::time(nullptr);
    std::tm tm{};
    localtime_r(&now, &tm);
    char buffer[32];
    std::strftime(buffer, sizeof(buffer), "%Y%m%d_%H%M%S", &tm);
    return buffer;
}

std::string csvPathFor(const Options& options) {
    if (!options.csv.empty()) {
        return options.csv;
    }
    return "data/bench/capture_" + options.source + "_" + timestamp() + ".csv";
}

void ensureParentDirectory(const std::string& path) {
    const std::size_t slash = path.find_last_of('/');
    if (slash == std::string::npos || slash == 0) {
        return;
    }
    const std::string parent = path.substr(0, slash);
    std::string current;
    for (std::size_t i = 0; i < parent.size(); ++i) {
        current.push_back(parent[i]);
        if (parent[i] == '/' || i + 1 == parent.size()) {
            if (current == "/" || current.empty()) {
                continue;
            }
            ::mkdir(current.c_str(), 0755);
        }
    }
}

std::vector<std::string> splitComma(const std::string& text) {
    std::vector<std::string> parts;
    std::string part;
    for (char c : text) {
        if (c == ',') {
            if (!part.empty()) {
                parts.push_back(part);
            }
            part.clear();
        } else if (c != ' ') {
            part.push_back(c);
        }
    }
    if (!part.empty()) {
        parts.push_back(part);
    }
    return parts;
}

struct CameraAccumulator {
    std::vector<double> intervals_ms;
    std::uint64_t frames = 0;
    std::int64_t first_mid_ns = -1;
    std::int64_t last_mid_ns = -1;
};

double ms(double ns_value) {
    return ns_value / 1.0e6;
}

}  // namespace

int main(int argc, char** argv) {
    ::signal(SIGINT, onSignal);
    ::signal(SIGTERM, onSignal);
    try {
        const Options options = parseOptions(argc, argv);
        hikquad::live::LiveConfig live;
        if (!options.config.empty()) {
            live = hikquad::live::loadLiveConfig(options.config);
        } else if (!hikquad::live::findDefaultLiveConfigPath().empty()) {
            live = hikquad::live::loadDefaultLiveConfig();
        }

        auto& camera_config = live.camera;
        if (options.width > 0) {
            camera_config.width = options.width;
        }
        if (options.height > 0) {
            camera_config.height = options.height;
        }
        if (options.fps > 0.0) {
            camera_config.fps = options.fps;
        }
        if (options.count > 0) {
            camera_config.count = options.count;
            live.camera_count = options.count;
        }
        if (!options.serials.empty()) {
            camera_config.serials = splitComma(options.serials);
            if (options.count <= 0) {
                camera_config.count = static_cast<int>(camera_config.serials.size());
                live.camera_count = camera_config.count;
            }
        }

        hikquad::live::FrameSourceConfig source_config;
        source_config.camera_count = camera_config.count;
        live.replay.fps = options.fps > 0.0 ? options.fps : camera_config.fps;
        if (!options.replay_dir.empty()) {
            live.replay.dir = options.replay_dir;
        }
        live.replay.mode = hikquad::live::parseReplayMode(options.replay_mode);
        live.replay.loop = true;
        live.replay.realtime = true;

        std::unique_ptr<hikquad::live::FrameSource> source;
        if (options.source == "camera") {
            source_config.width = camera_config.width;
            source_config.height = camera_config.height;
            source = std::make_unique<hikquad::live::CameraFrameSource>(camera_config);
        } else {
            source_config.width = 0;
            source_config.height = 0;
            source = std::make_unique<hikquad::live::ReplayFrameSource>(live.replay);
        }

        hikquad::live::SyncConfig sync_config;
        sync_config.camera_count = source_config.camera_count;
        hikquad::live::SyncSelector selector(sync_config);

        source->start(source_config);
        std::cout << "capture_bench source=" << source->name()
                  << " cameras=" << source->cameraCount()
                  << " size=" << source->frameSize().width << "x" << source->frameSize().height
                  << " duration=" << options.duration << "s\n";

        const std::string csv_path = csvPathFor(options);
        ensureParentDirectory(csv_path);
        std::ofstream csv(csv_path);
        if (!csv) {
            throw std::runtime_error("cannot open csv for writing: " + csv_path);
        }
        csv << "set,index,wall_time_ns,latency_ms,skew_ms,pair_ok,stale,drop_reason,"
               "distinct_buffers,frames";
        for (int camera = 0; camera < source_config.camera_count; ++camera) {
            csv << ",cam" << camera << "_mid_ms,cam" << camera
                << "_rx_ms,cam" << camera << "_device_ns,cam" << camera
                << "_ticks,cam" << camera << "_tick_hz,cam" << camera
                << "_exposure_us,cam" << camera << "_complete,cam" << camera
                << "_interval_ms";
        }
        csv << "\n";

        std::vector<CameraAccumulator> cameras(static_cast<std::size_t>(source_config.camera_count));
        std::vector<double> skews;
        std::vector<double> paired_skews;
        std::vector<double> latencies;
        std::map<std::string, std::uint64_t> drop_reasons;
        std::vector<const void*> distinct_buffers;
        std::uint64_t sets = 0;
        std::uint64_t pair_ok = 0;
        std::uint64_t stale = 0;
        std::uint64_t timeouts = 0;
        std::uint64_t empty = 0;
        std::uint64_t dropped_frames = 0;
        std::uint64_t reused_slot_events = 0;
        std::int64_t last_mid[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
        const long rss_start = residentBytes();
        long rss_peak = rss_start;

        const auto begin = std::chrono::steady_clock::now();
        const auto deadline = begin + std::chrono::duration<double>(options.duration);
        while (!g_stop && std::chrono::steady_clock::now() < deadline) {
            hikquad::live::SyncedSet set;
            const bool got = source->waitFrameSet(set, std::chrono::milliseconds(500));
            if (!got) {
                if (source->exhausted()) {
                    break;
                }
                ++timeouts;
                continue;
            }
            const std::int64_t now_ns = hikquad::live::monotonicNowNs();
            if (set.frames.empty()) {
                ++empty;
                continue;
            }
            if (!selector.select(set)) {
                ++drop_reasons[set.drop_reason.empty() ? std::string("unknown") : set.drop_reason];
            }
            if (set.pair_ok) {
                ++pair_ok;
                paired_skews.push_back(set.skew_ms);
            }
            if (set.stale) {
                ++stale;
            }
            skews.push_back(set.skew_ms);
            std::int64_t newest_rx = 0;
            for (const auto& frame : set.frames) {
                newest_rx = std::max(newest_rx, frame.host_rx_ns);
            }
            const double latency_ms = ms(now_ns - newest_rx);
            latencies.push_back(latency_ms);

            // Track pool slot reuse: a healthy zero-copy path keeps cycling a
            // handful of preallocated buffers (slot count), never one per set.
            for (const auto& frame : set.frames) {
                const void* key = frame.buffer.get();
                if (key == nullptr) {
                    continue;
                }
                if (std::find(distinct_buffers.begin(), distinct_buffers.end(), key) !=
                    distinct_buffers.end()) {
                    ++reused_slot_events;
                } else {
                    distinct_buffers.push_back(key);
                }
            }

            ++sets;
            csv << sets << "," << set.index << "," << now_ns << "," << std::fixed
                << std::setprecision(3) << latency_ms << "," << set.skew_ms << ","
                << (set.pair_ok ? 1 : 0) << "," << (set.stale ? 1 : 0) << ",\""
                << set.drop_reason << "\"," << distinct_buffers.size() << ","
                << set.frames.size();
            for (int camera = 0; camera < source_config.camera_count; ++camera) {
                const hikquad::live::Frame* frame = nullptr;
                for (const auto& candidate : set.frames) {
                    if (candidate.camera_index == camera) {
                        frame = &candidate;
                        break;
                    }
                }
                if (frame == nullptr) {
                    csv << ",,,,,,";
                    continue;
                }
                const std::int64_t mid = frame->exposureMidNs();
                if (mid <= 0) {
                    ++dropped_frames;
                }
                const double interval =
                    last_mid[camera] > 0 && mid > 0 ? ms(mid - last_mid[camera]) : 0.0;
                if (interval > 0.0) {
                    cameras[static_cast<std::size_t>(camera)].intervals_ms.push_back(interval);
                }
                last_mid[camera] = mid;
                CameraAccumulator& acc = cameras[static_cast<std::size_t>(camera)];
                ++acc.frames;
                if (acc.first_mid_ns < 0 && mid > 0) {
                    acc.first_mid_ns = mid;
                }
                if (mid > 0) {
                    acc.last_mid_ns = mid;
                }
                csv << "," << ms(mid) << "," << ms(frame->host_rx_ns) << ","
                    << frame->device_ts_ns << "," << frame->device_ts_ticks
                    << "," << frame->device_tick_hz
                    << "," << frame->exposure_us << ","
                    << (frame->complete ? 1 : 0) << "," << std::fixed
                    << std::setprecision(3) << interval;
            }
            csv << "\n";

            if ((sets % 20) == 0) {
                rss_peak = std::max(rss_peak, residentBytes());
            }
        }
        const double elapsed_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        source->stop();
        rss_peak = std::max(rss_peak, residentBytes());
        csv.flush();

        const Percentiles skew_stats = percentiles(skews);
        const Percentiles skew_paired = percentiles(paired_skews);
        const Percentiles latency_stats = percentiles(latencies);
        std::cout << std::fixed << std::setprecision(3);
        std::cout << "\n== capture_bench summary ==\n";
        std::cout << "elapsed_s=" << elapsed_s << " sets=" << sets << " pair_ok=" << pair_ok
                  << " (" << (sets ? 100.0 * double(pair_ok) / double(sets) : 0.0) << "%)"
                  << " stale=" << stale << " timeouts=" << timeouts
                  << " empty_sets=" << empty << " csv=" << csv_path << "\n";
        std::cout << "skew_ms: p50=" << skew_stats.p50 << " p95=" << skew_stats.p95
                  << " p99=" << skew_stats.p99 << " max=" << skew_stats.max
                  << " n=" << skew_stats.count << "\n";
        if (skew_paired.count > 0) {
            std::cout << "skew_ms(paired): p50=" << skew_paired.p50
                      << " p95=" << skew_paired.p95 << " p99=" << skew_paired.p99 << " max="
                      << skew_paired.max << " n=" << skew_paired.count << "\n";
        }
        std::cout << "capture_to_set_ms: p50=" << latency_stats.p50
                  << " p95=" << latency_stats.p95 << " p99=" << latency_stats.p99
                  << " max=" << latency_stats.max << "\n";
        std::cout << "buffers: distinct=" << distinct_buffers.size()
                  << " reused_slot_events=" << reused_slot_events
                  << " sets/buffer=" << (distinct_buffers.empty() ? 0.0
                                                                  : double(sets) / double(distinct_buffers.size()))
                  << "\n";
        std::cout << "rss_bytes: start=" << rss_start << " peak=" << rss_peak
                  << " delta=" << (rss_peak - rss_start) << "\n";
        std::cout << "drop_reasons:";
        for (const auto& item : drop_reasons) {
            std::cout << " " << item.first << "=" << item.second;
        }
        if (drop_reasons.empty()) {
            std::cout << " none";
        }
        std::cout << "\n";

        std::cout << "\ncamera,frames,fps,interval_p50_ms,interval_p95_ms,interval_p99_ms\n";
        for (int camera = 0; camera < source_config.camera_count; ++camera) {
            const CameraAccumulator& acc = cameras[static_cast<std::size_t>(camera)];
            const Percentiles interval = percentiles(acc.intervals_ms);
            double fps = 0.0;
            if (acc.first_mid_ns > 0 && acc.last_mid_ns > acc.first_mid_ns) {
                fps = double(acc.frames - 1) * 1.0e9 / double(acc.last_mid_ns - acc.first_mid_ns);
            }
            std::cout << camera << "," << acc.frames << "," << fps << ","
                      << interval.p50 << "," << interval.p95 << "," << interval.p99 << "\n";
        }
        return sets == 0 ? 2 : 0;
    } catch (const std::exception& error) {
        std::cerr << "capture_bench: " << error.what() << "\n";
        return 1;
    }
}
