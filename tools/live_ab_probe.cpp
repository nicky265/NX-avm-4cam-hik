// live_ab_probe: capture-side A/B for the 09 four-camera USB investigation.
//
// hik_quad_capture is *not* a usable capture-side reference because it feeds
// the live pipeline through CameraFrameSource.  This tool drives hikquad::Camera
// directly (open all -> start all, like CameraArray) and measures the grab path
// in isolation:
//
//   live_ab_probe --config config/live-09-ab-1840.json --mode raw --duration 600
//   live_ab_probe --config config/live-09-ab-1840.json --mode bgr --duration 600
//
// raw  : Camera::grabRaw()  -> zero-copy Bayer path used by CameraFrameSource,
//        incomplete_frame_retries forced to 0 (what live does).
// bgr  : Camera::grab()     -> Bayer->BGR conversion, what hik_quad_capture's
//        CameraArray::captureOnce() calls, retries from --retries/config (3).
//
// It saves no images; --csv writes one row per frame with per-camera status.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/core.hpp>

#include "hikquad/camera.hpp"
#include "hikquad/config.hpp"
#include "hikquad/log.hpp"

namespace {

using Clock = std::chrono::steady_clock;

std::atomic<bool> g_stop{false};

void onSignal(int) { g_stop = true; }

struct Options {
    std::string config;
    std::string mode = "raw";
    std::string csv;
    double duration = 600.0;
    int count = 0;
    int retries = -1;
    int width = 0;
    int height = 0;
    int offset_x = 0;
    int offset_y = 0;
    double fps = 0.0;
};

void printUsage() {
    std::cout << "usage: live_ab_probe --config <json> --mode raw|bgr [options]\n"
                 "  --duration <s>   run time in seconds (default 600)\n"
                 "  --count <n>      stop after n frame sets (duration still applies)\n"
                 "  --csv <path>     write one row per frame set\n"
                 "  --width/--height/--offset-x/--offset-y  ROI override for all cameras\n"
                 "  --fps <n>        free-run rate used for pacing (default from config)\n"
                 "  --retries <n>    incomplete_frame_retries (default raw=0, bgr=config)\n";
}

std::string argValue(int argc, char** argv, int* index) {
    const std::string arg = argv[*index];
    const std::string flag = arg.substr(0, arg.find('='));
    const std::string::size_type eq = arg.find('=');
    if (eq != std::string::npos) {
        return arg.substr(eq + 1);
    }
    if (*index + 1 >= argc) {
        throw std::runtime_error("missing value for " + flag);
    }
    ++*index;
    return argv[*index];
}

int argInt(int argc, char** argv, int* index) {
    return std::stoi(argValue(argc, argv, index));
}

double argDouble(int argc, char** argv, int* index) {
    return std::stod(argValue(argc, argv, index));
}

Options parseArgs(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const std::string flag = arg.substr(0, arg.find('='));
        if (flag == "--help" || flag == "-h") {
            printUsage();
            std::exit(0);
        } else if (flag == "--config") {
            options.config = argValue(argc, argv, &i);
        } else if (flag == "--mode") {
            options.mode = argValue(argc, argv, &i);
        } else if (flag == "--csv") {
            options.csv = argValue(argc, argv, &i);
        } else if (flag == "--duration") {
            options.duration = argDouble(argc, argv, &i);
        } else if (flag == "--count") {
            options.count = argInt(argc, argv, &i);
        } else if (flag == "--retries") {
            options.retries = argInt(argc, argv, &i);
        } else if (flag == "--width") {
            options.width = argInt(argc, argv, &i);
        } else if (flag == "--height") {
            options.height = argInt(argc, argv, &i);
        } else if (flag == "--offset-x") {
            options.offset_x = argInt(argc, argv, &i);
        } else if (flag == "--offset-y") {
            options.offset_y = argInt(argc, argv, &i);
        } else if (flag == "--fps") {
            options.fps = argDouble(argc, argv, &i);
        } else {
            throw std::runtime_error("unknown argument: " + arg);
        }
    }
    if (options.config.empty()) {
        throw std::runtime_error("--config is required");
    }
    if (options.mode != "raw" && options.mode != "bgr") {
        throw std::runtime_error("--mode must be raw or bgr");
    }
    return options;
}

double msBetween(Clock::time_point from, Clock::time_point to) {
    return std::chrono::duration<double, std::milli>(to - from).count();
}

double percentile(std::vector<double> values, double fraction) {
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    const size_t index = static_cast<size_t>(std::llround(fraction * (values.size() - 1)));
    return values[std::min(index, values.size() - 1)];
}

struct CameraStats {
    std::string serial;
    uint64_t ok = 0;
    uint64_t incomplete = 0;
    uint64_t timeout = 0;
    uint64_t error = 0;
    uint64_t max_incomplete_run = 0;
    uint64_t incomplete_run = 0;
    std::vector<std::string> samples;
};

struct GrabResult {
    hikquad::RawGrabStatus status = hikquad::RawGrabStatus::NoData;
    bool ok = false;
    bool threw = false;
    std::string error;
    double latency_ms = 0.0;
    hikquad::Frame frame;
};

void recordIncomplete(CameraStats* stats, const GrabResult& result) {
    ++stats->incomplete;
    ++stats->incomplete_run;
    stats->max_incomplete_run = std::max(stats->max_incomplete_run, stats->incomplete_run);
    if (stats->samples.size() < 8) {
        std::ostringstream line;
        line << "transport=" << result.frame.transport_size
             << " expected=" << result.frame.expected_size
             << " lost=" << result.frame.lost_packets;
        stats->samples.push_back(line.str());
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parseArgs(argc, argv);
        hikquad::AppConfig config = hikquad::loadConfig(options.config);

        const bool raw_mode = options.mode == "raw";
        for (auto& camera : config.array.cameras) {
            if (options.width > 0 && options.height > 0) {
                camera.width = options.width;
                camera.height = options.height;
            }
            if (options.offset_x != 0 || options.offset_y != 0) {
                camera.offset_x = options.offset_x;
                camera.offset_y = options.offset_y;
            }
            if (options.fps > 0.0) {
                camera.frame_rate_enable = true;
                camera.frame_rate = options.fps;
            }
            camera.keep_raw = false;
            if (options.retries >= 0) {
                camera.incomplete_frame_retries = options.retries;
            } else if (raw_mode) {
                camera.incomplete_frame_retries = 0;
            }
        }

        const int count = config.array.camera_count;
        const int timeout_ms = config.array.grab_timeout_ms;
        const double period_s = 1.0 / (options.fps > 0.0 ? options.fps
                                                         : config.array.cameras.front().frame_rate);

        std::vector<std::unique_ptr<hikquad::Camera>> cameras;
        cameras.reserve(count);
        std::vector<CameraStats> stats(count);
        std::vector<cv::Mat> raw_mats(count);
        for (int i = 0; i < count; ++i) {
            cameras.push_back(std::make_unique<hikquad::Camera>());
            cameras.back()->open(config.array.cameras[i]);
        }
        const std::vector<hikquad::CameraSettings> settings = [&] {
            std::vector<hikquad::CameraSettings> out;
            for (const auto& camera : cameras) {
                out.push_back(camera->settings());
            }
            return out;
        }();
        for (int i = 0; i < count; ++i) {
            stats[i].serial = settings[i].serial;
            const int width = settings[i].width > 0 ? settings[i].width : config.array.cameras[i].width;
            const int height = settings[i].height > 0 ? settings[i].height : config.array.cameras[i].height;
            raw_mats[i] = cv::Mat(height, width, CV_8UC1);
            std::cout << "camera " << i << " [" << settings[i].serial << "]: " << width << "x"
                      << height << " " << settings[i].pixel_format
                      << " exp=" << settings[i].exposure_us << "us gain=" << settings[i].gain_db
                      << "dB fps=" << settings[i].frame_rate
                      << " resulting=" << settings[i].resulting_frame_rate
                      << " retries=" << config.array.cameras[i].incomplete_frame_retries << "\n";
        }
        for (auto& camera : cameras) {
            camera->start();
        }

        std::signal(SIGINT, onSignal);
        std::signal(SIGTERM, onSignal);

        std::ofstream csv;
        if (!options.csv.empty()) {
            csv.open(options.csv, std::ios::out | std::ios::trunc);
            if (!csv) {
                throw std::runtime_error("cannot open csv: " + options.csv);
            }
            csv << "elapsed_s,index";
            for (int i = 0; i < count; ++i) {
                csv << ",cam" << i;
            }
            csv << ",latency_max_ms,skew_ms\n";
        }

        std::vector<double> frame_latency;
        std::vector<double> frame_skew;
        const Clock::time_point started = Clock::now();
        uint64_t attempted = 0;
        uint64_t pairs_ok = 0;
        uint64_t pairs_failed = 0;
        uint64_t printed_incomplete = 0;

        while (!g_stop.load()) {
            const double elapsed =
                std::chrono::duration<double>(Clock::now() - started).count();
            if (elapsed >= options.duration) {
                break;
            }
            if (options.count > 0 && attempted >= static_cast<uint64_t>(options.count)) {
                break;
            }

            std::vector<GrabResult> results(static_cast<size_t>(count));
            std::vector<std::thread> threads;
            threads.reserve(static_cast<size_t>(count));
            for (int i = 0; i < count; ++i) {
                threads.emplace_back([&, i] {
                    const Clock::time_point t0 = Clock::now();
                    try {
                        if (raw_mode) {
                            results[static_cast<size_t>(i)].status =
                                cameras[static_cast<size_t>(i)]->grabRaw(
                                    results[static_cast<size_t>(i)].frame,
                                    raw_mats[static_cast<size_t>(i)], timeout_ms);
                            results[static_cast<size_t>(i)].ok =
                                results[static_cast<size_t>(i)].status == hikquad::RawGrabStatus::Ok;
                        } else {
                            results[static_cast<size_t>(i)].ok =
                                cameras[static_cast<size_t>(i)]->grab(
                                    results[static_cast<size_t>(i)].frame, timeout_ms);
                            results[static_cast<size_t>(i)].status =
                                results[static_cast<size_t>(i)].ok ? hikquad::RawGrabStatus::Ok
                                                                  : hikquad::RawGrabStatus::NoData;
                        }
                    } catch (const std::exception& error) {
                        results[static_cast<size_t>(i)].threw = true;
                        results[static_cast<size_t>(i)].error = error.what();
                        results[static_cast<size_t>(i)].status = hikquad::RawGrabStatus::NoData;
                    }
                    results[static_cast<size_t>(i)].latency_ms =
                        msBetween(t0, Clock::now());
                });
            }
            for (auto& thread : threads) {
                thread.join();
            }

            ++attempted;
            bool all_ok = true;
            double latency_max = 0.0;
            double skew_ms = 0.0;
            int64_t first_host_ns = 0;
            int64_t last_host_ns = 0;
            for (int i = 0; i < count; ++i) {
                const GrabResult& result = results[static_cast<size_t>(i)];
                CameraStats& stat = stats[static_cast<size_t>(i)];
                latency_max = std::max(latency_max, result.latency_ms);
                if (result.ok) {
                    ++stat.ok;
                    stat.incomplete_run = 0;
                    const int64_t host_ns =
                        std::chrono::duration_cast<std::chrono::nanoseconds>(
                            result.frame.host_time.time_since_epoch())
                            .count();
                    if (first_host_ns == 0 || host_ns < first_host_ns) {
                        first_host_ns = host_ns;
                    }
                    if (host_ns > last_host_ns) {
                        last_host_ns = host_ns;
                    }
                } else {
                    all_ok = false;
                    if (result.threw) {
                        ++stat.error;
                        std::cout << "ERROR cam" << i << " frame=" << attempted
                                  << " error=" << result.error << "\n";
                    } else if (result.status == hikquad::RawGrabStatus::Incomplete) {
                        recordIncomplete(&stat, result);
                        if (printed_incomplete < 40) {
                            ++printed_incomplete;
                            std::cout << "INCOMPLETE cam" << i << " frame=" << attempted
                                      << " transport=" << result.frame.transport_size
                                      << " expected=" << result.frame.expected_size
                                      << " lost=" << result.frame.lost_packets << "\n";
                        }
                    } else {
                        ++stat.timeout;
                    }
                }
            }
            if (first_host_ns != 0) {
                skew_ms = static_cast<double>(last_host_ns - first_host_ns) / 1e6;
            }
            frame_latency.push_back(latency_max);
            frame_skew.push_back(skew_ms);
            if (all_ok) {
                ++pairs_ok;
            } else {
                ++pairs_failed;
            }

            if (csv) {
                csv << std::fixed << std::setprecision(3)
                    << std::chrono::duration<double>(Clock::now() - started).count() << ","
                    << attempted;
                for (int i = 0; i < count; ++i) {
                    const GrabResult& result = results[static_cast<size_t>(i)];
                    csv << ",";
                    if (result.ok) {
                        csv << "ok";
                    } else if (result.threw) {
                        csv << "error";
                    } else if (result.status == hikquad::RawGrabStatus::Incomplete) {
                        csv << "incomplete";
                    } else {
                        csv << "timeout";
                    }
                }
                csv << "," << latency_max << "," << skew_ms << "\n";
            }

            const Clock::time_point deadline =
                started + std::chrono::duration_cast<Clock::duration>(
                              std::chrono::duration<double>(attempted * period_s));
            if (deadline > Clock::now()) {
                std::this_thread::sleep_until(deadline);
            }
        }

        const double elapsed =
            std::chrono::duration<double>(Clock::now() - started).count();
        for (auto& camera : cameras) {
            camera->stop();
        }

        std::cout << std::fixed << std::setprecision(3);
        std::cout << "AB_SUMMARY mode=" << options.mode << " config=" << options.config
                  << " attempted=" << attempted << " elapsed_s=" << elapsed
                  << " fps=" << (elapsed > 0.0 ? attempted / elapsed : 0.0)
                  << " pairs_ok=" << pairs_ok << " pairs_failed=" << pairs_failed << "\n";
        for (int i = 0; i < count; ++i) {
            const CameraStats& stat = stats[static_cast<size_t>(i)];
            std::cout << "AB_CAMERA index=" << i << " serial=" << stat.serial
                      << " ok=" << stat.ok << " incomplete=" << stat.incomplete
                      << " timeout=" << stat.timeout << " error=" << stat.error
                      << " max_incomplete_run=" << stat.max_incomplete_run;
            for (const auto& sample : stat.samples) {
                std::cout << " sample[" << sample << "]";
            }
            std::cout << "\n";
        }
        std::cout << "AB_LATENCY_MS frame_max p50=" << percentile(frame_latency, 0.50)
                  << " p95=" << percentile(frame_latency, 0.95)
                  << " p99=" << percentile(frame_latency, 0.99)
                  << " max=" << percentile(frame_latency, 1.0) << "\n";
        std::cout << "AB_SKEW_MS p50=" << percentile(frame_skew, 0.50)
                  << " p95=" << percentile(frame_skew, 0.95)
                  << " max=" << percentile(frame_skew, 1.0) << "\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << "\n";
        return 1;
    }
}
