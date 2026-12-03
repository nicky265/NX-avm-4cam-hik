// display_bench: drive a DisplaySink with a synthetic 2048x512@20fps source.
//
// Purpose: prove the encode path can hold 20 fps without a camera or a stitcher,
// and report encode cost / CPU / memory / drops. It also replays an already
// stitched panorama (data/replay/baseline_panorama.mp4 by default, or a single
// image) when --source panorama is selected.
//
// The frame generator writes the sequence number and wall-clock timestamp into
// the picture, so a human screenshot / browser can see frames advancing.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <sys/resource.h>
#include <unistd.h>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "hikquad/live/display.hpp"

namespace {

using Clock = std::chrono::steady_clock;

std::atomic<bool> g_stop{false};
void onSignal(int) { g_stop.store(true); }

double elapsedMs(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

double percentile(std::vector<double> values, double p) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const double index = p * static_cast<double>(values.size() - 1);
    return values[std::min(static_cast<std::size_t>(std::floor(index)), values.size() - 1)];
}

struct CpuSample {
    double cpu_pct_one_core = 0.0;   // 100% == one saturated core (top's %CPU)
    double cpu_pct_machine = 0.0;    // 100% == all cores saturated
};

CpuSample cpuNow(Clock::time_point start) {
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    const double cpu_s = static_cast<double>(usage.ru_utime.tv_sec + usage.ru_stime.tv_sec) +
                         static_cast<double>(usage.ru_utime.tv_usec + usage.ru_stime.tv_usec) / 1e6;
    const double wall_s = std::chrono::duration<double>(Clock::now() - start).count();
    CpuSample sample;
    if (wall_s > 0.0) {
        sample.cpu_pct_one_core = 100.0 * cpu_s / wall_s;
        const long cores = std::max(1L, sysconf(_SC_NPROCESSORS_ONLN));
        sample.cpu_pct_machine = sample.cpu_pct_one_core / static_cast<double>(cores);
    }
    return sample;
}

long rssKb() {
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            long kb = 0;
            std::sscanf(line.c_str(), "VmRSS: %ld kB", &kb);
            return kb;
        }
    }
    return 0;
}

struct Options {
    std::string backend = "mjpeg";
    std::string source = "synth";        // synth|panorama
    std::string panorama = "data/replay/baseline_panorama.mp4";
    int width = 2048;
    int height = 512;
    double fps = 20.0;
    double duration_s = 60.0;
    int port = 8080;
    int jpeg_quality = 80;
    int bitrate_bps = 6000000;
    std::string report_json;
    bool verbose = false;
    bool loop = true;
};

void usage() {
    std::cout
        << "usage: display_bench [options]\n"
        << "  --backend NAME     mjpeg|none|file (default mjpeg)\n"
        << "  --source MODE      synth|panorama (default synth)\n"
        << "  --panorama PATH    video or image replayed with --source panorama\n"
        << "                     (default data/replay/baseline_panorama.mp4)\n"
        << "  --width N          frame width  (default 2048)\n"
        << "  --height N         frame height (default 512)\n"
        << "  --fps F            push rate (default 20)\n"
        << "  --duration S       seconds to run (default 60; 0 = until SIGINT)\n"
        << "  --port N           MJPEG HTTP port (default 8080)\n"
        << "  --jpeg-quality Q   JPEG quality (default 80)\n"
        << "  --loop 0|1         loop the panorama (default 1)\n"
        << "  --report-json PATH write the summary JSON here\n"
        << "  --verbose          per-second progress\n"
        << "  --help             this text\n";
}

bool takeValue(int argc, char** argv, int* index, std::string* value) {
    if (*index + 1 >= argc) return false;
    *value = argv[++(*index)];
    return true;
}

bool parseArgs(int argc, char** argv, Options* options) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        std::string value;
        if (arg == "--help" || arg == "-h") {
            usage();
            std::exit(0);
        } else if (arg == "--backend") {
            if (!takeValue(argc, argv, &i, &value)) return false;
            options->backend = value;
        } else if (arg == "--source") {
            if (!takeValue(argc, argv, &i, &value)) return false;
            options->source = value;
        } else if (arg == "--panorama") {
            if (!takeValue(argc, argv, &i, &value)) return false;
            options->panorama = value;
        } else if (arg == "--width") {
            if (!takeValue(argc, argv, &i, &value)) return false;
            options->width = std::atoi(value.c_str());
        } else if (arg == "--height") {
            if (!takeValue(argc, argv, &i, &value)) return false;
            options->height = std::atoi(value.c_str());
        } else if (arg == "--fps") {
            if (!takeValue(argc, argv, &i, &value)) return false;
            options->fps = std::atof(value.c_str());
        } else if (arg == "--duration") {
            if (!takeValue(argc, argv, &i, &value)) return false;
            options->duration_s = std::atof(value.c_str());
        } else if (arg == "--port") {
            if (!takeValue(argc, argv, &i, &value)) return false;
            options->port = std::atoi(value.c_str());
        } else if (arg == "--jpeg-quality") {
            if (!takeValue(argc, argv, &i, &value)) return false;
            options->jpeg_quality = std::atoi(value.c_str());
        } else if (arg == "--bitrate") {
            if (!takeValue(argc, argv, &i, &value)) return false;
            options->bitrate_bps = std::atoi(value.c_str());
        } else if (arg == "--loop") {
            if (!takeValue(argc, argv, &i, &value)) return false;
            options->loop = value != "0";
        } else if (arg == "--report-json") {
            if (!takeValue(argc, argv, &i, &value)) return false;
            options->report_json = value;
        } else if (arg == "--verbose") {
            options->verbose = true;
        } else {
            std::cerr << "display_bench: unknown argument " << arg << "\n";
            return false;
        }
    }
    if (options->width <= 0 || options->height <= 0 || options->fps <= 0.0) {
        std::cerr << "display_bench: need positive width/height/fps\n";
        return false;
    }
    return true;
}

// Synthetic frame: static gradient + moving markers + seq/timestamp text. The
// generator is deliberately cheap so the reported CPU is dominated by encode.
class SynthSource {
public:
    SynthSource(int width, int height) : width_(width), height_(height) {
        base_.create(height, width, CV_8UC3);
        for (int y = 0; y < height; ++y) {
            auto* row = base_.ptr<cv::Vec3b>(y);
            for (int x = 0; x < width; ++x) {
                row[x][0] = static_cast<uchar>((x * 255) / std::max(1, width - 1));   // B
                row[x][1] = static_cast<uchar>((y * 255) / std::max(1, height - 1));  // G
                row[x][2] = static_cast<uchar>(40 + ((x / 16 + y / 16) % 2) * 40);    // R
            }
        }
        for (int x = 0; x < width; x += 64) {
            cv::line(base_, {x, 0}, {x, height - 1}, cv::Scalar(60, 60, 60), 1);
        }
    }

    void next(std::uint64_t seq, std::int64_t wall_ms, cv::Mat* out) {
        base_.copyTo(*out);
        const int x = static_cast<int>(seq * 9 % static_cast<std::uint64_t>(width_ - 120));
        const int y = height_ / 2 - 40;
        cv::rectangle(*out, {x, y, 120, 80}, cv::Scalar(30, 220, 30), cv::FILLED);
        char text[128];
        std::snprintf(text, sizeof(text), "seq %llu  %lld ms  %dx%d@%.0f",
                      static_cast<unsigned long long>(seq),
                      static_cast<long long>(wall_ms), width_, height_, fps_);
        cv::putText(*out, text, {20, 44}, cv::FONT_HERSHEY_SIMPLEX, 1.0,
                    cv::Scalar(0, 0, 0), 4, cv::LINE_AA);
        cv::putText(*out, text, {20, 44}, cv::FONT_HERSHEY_SIMPLEX, 1.0,
                    cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
        const double sweep = (static_cast<double>(seq) / fps_) * 200.0;
        const int px = static_cast<int>(std::fmod(sweep, static_cast<double>(width_)));
        cv::line(*out, {px, 0}, {px, height_ - 1}, cv::Scalar(0, 0, 255), 2);
    }

    void setFps(double fps) { fps_ = fps; }

private:
    int width_ = 2048;
    int height_ = 512;
    double fps_ = 20.0;
    cv::Mat base_;
};

class PanoramaSource {
public:
    PanoramaSource(std::string path, int width, int height)
        : path_(std::move(path)), width_(width), height_(height) {
        const bool image = path_.find(".png") != std::string::npos ||
                           path_.find(".jpg") != std::string::npos ||
                           path_.find(".jpeg") != std::string::npos ||
                           path_.find(".bmp") != std::string::npos;
        if (image) {
            image_ = cv::imread(path_, cv::IMREAD_COLOR);
            ok_ = !image_.empty();
            frame_ = image_;
        } else {
            capture_.open(path_);
            ok_ = capture_.isOpened();
        }
        if (ok_) {
            resize(image_.empty() ? cv::Mat() : image_, &frame_);
        }
    }

    bool ok() const { return ok_; }
    const std::string& error() const { return error_; }
    int frames() const { return frames_; }

    bool next(cv::Mat* out) {
        if (!ok_) {
            return false;
        }
        if (!image_.empty()) {
            image_.copyTo(*out);
            frames_++;
            return true;
        }
        cv::Mat frame;
        if (!capture_.read(frame) || frame.empty()) {
            if (!loop_) {
                return false;
            }
            capture_.set(cv::CAP_PROP_POS_FRAMES, 0);
            if (!capture_.read(frame) || frame.empty()) {
                return false;
            }
        }
        if (frame.cols != width_ || frame.rows != height_) {
            cv::resize(frame, frame, cv::Size(width_, height_));
        }
        if (frame.type() != CV_8UC3) {
            cv::cvtColor(frame, frame, cv::COLOR_GRAY2BGR);
        }
        frame.copyTo(*out);
        frames_++;
        return true;
    }

    void setLoop(bool loop) { loop_ = loop; }

private:
    void resize(const cv::Mat& src, cv::Mat* dst) {
        if (!src.empty() && (src.cols != width_ || src.rows != height_)) {
            cv::resize(src, *dst, cv::Size(width_, height_));
        } else {
            *dst = src;
        }
    }

    std::string path_;
    std::string error_;
    int width_ = 2048;
    int height_ = 512;
    bool ok_ = false;
    bool loop_ = true;
    int frames_ = 0;
    cv::Mat image_;
    cv::Mat frame_;
    cv::VideoCapture capture_;
};

std::string jsonEscape(const std::string& text) {
    std::string out;
    for (char c : text) {
        if (c == '"' || c == '\\') out += '\\';
        out += c;
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    Options options;
    if (!parseArgs(argc, argv, &options)) {
        usage();
        return 1;
    }
    std::signal(SIGINT, onSignal);
    std::signal(SIGTERM, onSignal);

    hikquad::live::DisplaySinkConfig config;
    config.backend = options.backend;
    config.width = options.width;
    config.height = options.height;
    config.fps = options.fps;
    config.jpeg_quality = options.jpeg_quality;
    config.port = options.port;
    config.bitrate_bps = options.bitrate_bps;
    config.verbose = options.verbose;
    config.out_path = "output/display_bench.mp4";

    std::string error;
    auto sink = hikquad::live::createDisplaySink(options.backend, &error);
    if (!sink) {
        std::cerr << "display_bench: " << error << "\n";
        return 1;
    }
    if (!sink->start(config, &error)) {
        std::cerr << "display_bench: start failed: " << error << "\n";
        return 1;
    }

    auto* mjpeg = dynamic_cast<hikquad::live::MjpegSink*>(sink.get());
    if (mjpeg != nullptr) {
        std::printf("[bench] backend=mjpeg http://0.0.0.0:%d/  (port %d)\n", mjpeg->httpPort(),
                    mjpeg->httpPort());
        std::printf("[bench] stream http://<jetson-ip>:%d/stream  status /status\n",
                    mjpeg->httpPort());
        std::fflush(stdout);
    }

    SynthSource synth(options.width, options.height);
    synth.setFps(options.fps);
    PanoramaSource panorama(options.panorama, options.width, options.height);
    panorama.setLoop(options.loop);
    const bool use_panorama = options.source == "panorama";
    if (use_panorama && !panorama.ok()) {
        std::cerr << "display_bench: cannot open panorama " << options.panorama << "\n";
        sink->stop();
        return 1;
    }

    const auto run_start = Clock::now();
    const double frame_period_s = 1.0 / options.fps;
    auto next_deadline = run_start;
    std::uint64_t seq = 0;
    std::uint64_t pushed = 0;
    std::uint64_t dropped_count = 0;
    std::uint64_t push_failures = 0;
    std::vector<double> push_ms;
    std::vector<double> gen_ms;
    cv::Mat frame;
    auto last_report = run_start;
    auto last_stats = run_start;
    std::uint64_t last_encoded = 0;

    while (!g_stop.load()) {
        if (options.duration_s > 0.0 &&
            std::chrono::duration<double>(Clock::now() - run_start).count() >=
                options.duration_s) {
            break;
        }
        const auto gen_begin = Clock::now();
        if (use_panorama) {
            if (!panorama.next(&frame)) {
                break;
            }
        } else {
            synth.next(seq + 1, static_cast<std::int64_t>(elapsedMs(run_start)), &frame);
        }
        gen_ms.push_back(elapsedMs(gen_begin));

        bool dropped = false;
        const auto push_begin = Clock::now();
        const bool ok = sink->push(frame, &dropped, &error);
        push_ms.push_back(elapsedMs(push_begin));
        if (!ok) {
            push_failures++;
            if (push_failures <= 3) {
                std::cerr << "[bench] push failed: " << error << "\n";
            }
        } else {
            pushed++;
            if (dropped) dropped_count++;
        }
        seq++;

        const auto now = Clock::now();
        if (options.verbose && now - last_report >= std::chrono::seconds(1)) {
            const auto stats = sink->stats();
            const double fps = static_cast<double>(stats.frames_written - last_encoded) /
                               std::chrono::duration<double>(now - last_stats).count();
            const CpuSample cpu = cpuNow(run_start);
            std::printf("[bench] t=%5.1fs pushed=%llu encoded=%llu dropped=%llu "
                        "enc_fps=%5.1f cpu=%.1f%%(1core) %.1f%%(machine) rss=%ldMiB\n",
                        std::chrono::duration<double>(now - run_start).count(),
                        static_cast<unsigned long long>(stats.frames_pushed),
                        static_cast<unsigned long long>(stats.frames_written),
                        static_cast<unsigned long long>(stats.frames_dropped), fps,
                        cpu.cpu_pct_one_core, cpu.cpu_pct_machine, rssKb() / 1024);
            std::fflush(stdout);
            last_report = now;
            last_stats = now;
            last_encoded = stats.frames_written;
        }

        next_deadline += std::chrono::duration_cast<Clock::duration>(
            std::chrono::duration<double>(frame_period_s));
        const auto after = Clock::now();
        if (after < next_deadline) {
            std::this_thread::sleep_until(next_deadline);
        } else {
            next_deadline = after;  // overran: do not accumulate a backlog
        }
    }

    const double wall_s = std::chrono::duration<double>(Clock::now() - run_start).count();
    const auto stats = sink->stats();
    const CpuSample cpu = cpuNow(run_start);
    const long rss = rssKb();
    const double encode_fps = wall_s > 0.0 ? static_cast<double>(stats.frames_written) / wall_s : 0.0;
    const double push_fps = wall_s > 0.0 ? static_cast<double>(pushed) / wall_s : 0.0;

    std::string mjpeg_json;
    if (mjpeg != nullptr) {
        mjpeg_json = mjpeg->statusJson();
    }

    std::printf("\n=== display_bench summary ===\n");
    std::printf("backend          : %s  source=%s  %dx%d@%.1f  duration=%.2fs\n",
                options.backend.c_str(), options.source.c_str(), options.width, options.height,
                options.fps, wall_s);
    std::printf("pushed           : %llu (%.2f/s)\n",
                static_cast<unsigned long long>(pushed), push_fps);
    std::printf("encoded          : %llu (%.2f/s)\n",
                static_cast<unsigned long long>(stats.frames_written), encode_fps);
    std::printf("dropped (queue)  : %llu  push_failures=%llu\n",
                static_cast<unsigned long long>(stats.frames_dropped),
                static_cast<unsigned long long>(push_failures));
    std::printf("push ms          : p50 %.3f  p95 %.3f  max %.3f\n",
                percentile(push_ms, 0.5), percentile(push_ms, 0.95),
                percentile(push_ms, 1.0));
    std::printf("frame gen ms     : p50 %.3f  p95 %.3f\n", percentile(gen_ms, 0.5),
                percentile(gen_ms, 0.95));
    std::printf("CPU              : %.1f%% of one core  (%.1f%% of %ld cores)\n",
                cpu.cpu_pct_one_core, cpu.cpu_pct_machine,
                std::max(1L, sysconf(_SC_NPROCESSORS_ONLN)));
    std::printf("RSS              : %ld MiB\n", rss / 1024);
    if (!mjpeg_json.empty()) {
        std::printf("mjpeg /status    : %s\n", mjpeg_json.c_str());
    }
    std::fflush(stdout);

    if (!options.report_json.empty()) {
        std::ofstream out(options.report_json);
        if (out) {
            out << "{\"backend\":\"" << jsonEscape(options.backend) << "\""
                << ",\"source\":\"" << jsonEscape(options.source) << "\""
                << ",\"width\":" << options.width << ",\"height\":" << options.height
                << ",\"target_fps\":" << options.fps
                << ",\"duration_s\":" << wall_s
                << ",\"pushed\":" << pushed
                << ",\"encoded\":" << stats.frames_written
                << ",\"queue_dropped\":" << stats.frames_dropped
                << ",\"push_failures\":" << push_failures
                << ",\"push_ms_p50\":" << percentile(push_ms, 0.5)
                << ",\"push_ms_p95\":" << percentile(push_ms, 0.95)
                << ",\"gen_ms_p50\":" << percentile(gen_ms, 0.5)
                << ",\"cpu_pct_one_core\":" << cpu.cpu_pct_one_core
                << ",\"cpu_pct_machine\":" << cpu.cpu_pct_machine
                << ",\"rss_kib\":" << rss
                << ",\"mjpeg\":" << (mjpeg_json.empty() ? "null" : mjpeg_json)
                << "}\n";
        }
    }

    sink->stop();
    return pushed == 0 ? 1 : 0;
}
