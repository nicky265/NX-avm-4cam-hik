// bench_encode: A/B the JPEG backends on one real panorama frame.
//
//   * nvJPEG GPU backend, chroma 420/422/444 x quality 80/82;
//   * OpenCV cv::imencode 420/80/82;
//   * BGRX input either converted on the host (cv::cvtColor) or by the
//     encoder's CUDA kernel.
//
// Emits a CSV, a 2x2 1:1 crop comparison PNG and a stdout table. Timing is
// the full encode() call (H2D + kernel + bitstream retrieval + sync), i.e. the
// same span MjpegSink reports as encode_ms.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "hikquad/live/jpeg_encoder.hpp"

namespace {

using Clock = std::chrono::steady_clock;

struct Options {
    std::string input =
        "/home/a1/hik-4/avm_pipeline/output/20261204-1400_base_v1/"
        "20261204-1400_base_v1_pano_ramp8_audit1840.png";
    std::string out_dir = ".";
    int iterations = 80;
    int warmup = 15;
};

struct Result {
    std::string label;
    std::string backend;
    std::string css;
    int quality = 0;
    std::string input;
    double p50_ms = 0.0;
    double p95_ms = 0.0;
    double mean_ms = 0.0;
    std::size_t bytes = 0;
    double psnr = 0.0;
    double crop_psnr = 0.0;
};

double percentile(std::vector<double> values, double p) {
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    const double index = p * static_cast<double>(values.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(index));
    return values[std::min(lo, values.size() - 1)];
}

double psnr(const cv::Mat& a, const cv::Mat& b) {
    if (a.empty() || b.empty() || a.size() != b.size() || a.type() != b.type()) {
        return 0.0;
    }
    cv::Mat diff;
    cv::absdiff(a, b, diff);
    diff.convertTo(diff, CV_32F);
    diff = diff.mul(diff);
    const cv::Scalar mse = cv::mean(diff);
    const double value = (mse[0] + mse[1] + mse[2]) / 3.0;
    if (value <= 0.0) {
        return 99.0;
    }
    return 10.0 * std::log10(255.0 * 255.0 / value);
}

void putLabel(cv::Mat* tile, const std::string& text) {
    cv::Mat bar(24, tile->cols, CV_8UC3, cv::Scalar(20, 20, 20));
    cv::putText(bar, text, cv::Point(6, 17), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                cv::Scalar(230, 230, 230), 1, cv::LINE_AA);
    cv::Mat out(tile->rows + 24, tile->cols, CV_8UC3);
    bar.copyTo(out.rowRange(0, 24));
    tile->copyTo(out.rowRange(24, out.rows));
    *tile = out;
}

Result runOne(const std::string& label, const std::string& backend, const std::string& css,
              int quality, const std::string& input_kind, const cv::Mat& frame,
              const cv::Mat& reference, const cv::Rect& crop, const Options& options,
              bool host_cvt_from_bgrx) {
    hikquad::live::JpegEncoderConfig config;
    config.backend = backend;
    config.subsampling = css;
    config.quality = quality;
    std::string warn;
    auto encoder = hikquad::live::JpegEncoder::create(config, &warn);
    if (!encoder || std::string(encoder->name()) != backend) {
        std::fprintf(stderr, "[bench] %s: backend unavailable (%s); skipped\n", label.c_str(),
                     warn.c_str());
        Result skipped;
        skipped.label = label + " (unavailable)";
        return skipped;
    }
    if (!warn.empty()) {
        std::fprintf(stderr, "[bench] %s: %s\n", label.c_str(), warn.c_str());
    }

    cv::Mat bgrx;
    if (host_cvt_from_bgrx) {
        cv::cvtColor(frame, bgrx, cv::COLOR_BGR2BGRA);
    }

    std::vector<unsigned char> jpeg;
    std::string error;
    std::vector<double> times;
    times.reserve(static_cast<std::size_t>(options.iterations));
    for (int i = 0; i < options.warmup; ++i) {
        if (host_cvt_from_bgrx) {
            cv::Mat bgr;
            cv::cvtColor(bgrx, bgr, cv::COLOR_BGRA2BGR);
            encoder->encode(bgr, &jpeg, &error);
        } else {
            encoder->encode(frame, &jpeg, &error);
        }
    }
    for (int i = 0; i < options.iterations; ++i) {
        const auto begin = Clock::now();
        bool ok = false;
        if (host_cvt_from_bgrx) {
            cv::Mat bgr;
            cv::cvtColor(bgrx, bgr, cv::COLOR_BGRA2BGR);
            ok = encoder->encode(bgr, &jpeg, &error);
        } else {
            ok = encoder->encode(frame, &jpeg, &error);
        }
        const double ms =
            std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
        if (!ok) {
            std::fprintf(stderr, "[bench] %s encode failed: %s\n", label.c_str(), error.c_str());
            return Result{};
        }
        times.push_back(ms);
    }

    Result result;
    result.label = label;
    result.backend = backend;
    result.css = css;
    result.quality = quality;
    result.input = input_kind;
    result.p50_ms = percentile(times, 0.50);
    result.p95_ms = percentile(times, 0.95);
    double sum = 0.0;
    for (double t : times) sum += t;
    result.mean_ms = sum / static_cast<double>(times.size());
    result.bytes = jpeg.size();

    cv::Mat decoded = cv::imdecode(jpeg, cv::IMREAD_COLOR);
    result.psnr = psnr(reference, decoded);
    result.crop_psnr = psnr(reference(crop), decoded(crop));
    if (label == "nvjpeg-420-q80") {
        // Stash the encoded bitstream for the comparison image.
        std::ofstream out(options.out_dir + "/_bench_nvjpeg420q80.jpg", std::ios::binary);
        out.write(reinterpret_cast<const char*>(jpeg.data()),
                  static_cast<std::streamsize>(jpeg.size()));
    }
    if (label == "opencv-420-q82") {
        std::ofstream out(options.out_dir + "/_bench_opencv420q82.jpg", std::ios::binary);
        out.write(reinterpret_cast<const char*>(jpeg.data()),
                  static_cast<std::streamsize>(jpeg.size()));
    }
    if (label == "nvjpeg-444-q80") {
        std::ofstream out(options.out_dir + "/_bench_nvjpeg444q80.jpg", std::ios::binary);
        out.write(reinterpret_cast<const char*>(jpeg.data()),
                  static_cast<std::streamsize>(jpeg.size()));
    }
    return result;
}

void printTable(const std::vector<Result>& results) {
    std::printf("%-22s %-8s %-4s %3s %-9s %8s %8s %8s %9s %7s %7s\n", "label", "backend", "css",
                "q", "input", "p50_ms", "p95_ms", "mean_ms", "bytes", "psnr", "crop_psnr");
    for (const Result& r : results) {
        if (r.label.empty()) {
            continue;
        }
        std::printf("%-22s %-8s %-4s %3d %-9s %8.2f %8.2f %8.2f %9zu %7.2f %7.2f\n",
                    r.label.c_str(), r.backend.c_str(), r.css.c_str(), r.quality,
                    r.input.c_str(), r.p50_ms, r.p95_ms, r.mean_ms, r.bytes, r.psnr,
                    r.crop_psnr);
    }
}

}  // namespace

int main(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--input" && i + 1 < argc) {
            options.input = argv[++i];
        } else if (arg == "--out-dir" && i + 1 < argc) {
            options.out_dir = argv[++i];
        } else if (arg == "--iters" && i + 1 < argc) {
            options.iterations = std::max(1, std::atoi(argv[++i]));
        } else if (arg == "--warmup" && i + 1 < argc) {
            options.warmup = std::max(0, std::atoi(argv[++i]));
        } else if (arg == "--help") {
            std::printf("usage: %s [--input IMG] [--out-dir DIR] [--iters N] [--warmup N]\n",
                        argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", arg.c_str());
            return 2;
        }
    }

    cv::Mat frame = cv::imread(options.input, cv::IMREAD_COLOR);
    if (frame.empty()) {
        std::fprintf(stderr, "cannot read %s\n", options.input.c_str());
        return 1;
    }
    if (frame.type() != CV_8UC3) {
        cv::cvtColor(frame, frame, cv::COLOR_BGRA2BGR);
    }
    std::printf("[bench] input %s %dx%d\n", options.input.c_str(), frame.cols, frame.rows);
    const cv::Rect crop(std::min(1216, std::max(0, frame.cols - 640)),
                        std::min(204, std::max(0, frame.rows - 360)), 640, 360);

    std::vector<Result> results;
    for (const char* css : {"420", "422", "444"}) {
        for (int quality : {80, 82}) {
            const std::string label =
                std::string("nvjpeg-") + css + "-q" + std::to_string(quality);
            results.push_back(runOne(label, "nvjpeg", css, quality, "BGR", frame, frame, crop,
                                     options, false));
        }
    }
    for (int quality : {80, 82}) {
        const std::string label = std::string("opencv-420-q") + std::to_string(quality);
        results.push_back(runOne(label, "opencv", "420", quality, "BGR", frame, frame, crop,
                                 options, false));
    }
    // BGRX input: host cv::cvtColor(BGRA2BGR) vs the encoder's CUDA kernel.
    results.push_back(runOne("bgrx-host-cvt-420-q80", "nvjpeg", "420", 80, "BGRX->host", frame,
                             frame, crop, options, true));
    {
        hikquad::live::JpegEncoderConfig config;
        config.backend = "nvjpeg";
        config.subsampling = "420";
        config.quality = 80;
        std::string warn;
        auto encoder = hikquad::live::JpegEncoder::create(config, &warn);
        cv::Mat bgrx;
        cv::cvtColor(frame, bgrx, cv::COLOR_BGR2BGRA);
        std::vector<unsigned char> jpeg;
        std::string error;
        for (int i = 0; i < options.warmup; ++i) encoder->encode(bgrx, &jpeg, &error);
        std::vector<double> times;
        for (int i = 0; i < options.iterations; ++i) {
            const auto begin = Clock::now();
            const bool ok = encoder->encode(bgrx, &jpeg, &error);
            const double ms =
                std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
            if (!ok) {
                std::fprintf(stderr, "bgrx gpu kernel failed: %s\n", error.c_str());
                break;
            }
            times.push_back(ms);
        }
        Result r;
        r.label = "bgrx-gpu-kernel-420-q80";
        r.backend = "nvjpeg";
        r.css = "420";
        r.quality = 80;
        r.input = "BGRX->kernel";
        r.p50_ms = percentile(times, 0.50);
        r.p95_ms = percentile(times, 0.95);
        double sum = 0.0;
        for (double t : times) sum += t;
        r.mean_ms = times.empty() ? 0.0 : sum / static_cast<double>(times.size());
        r.bytes = jpeg.size();
        cv::Mat decoded = cv::imdecode(jpeg, cv::IMREAD_COLOR);
        r.psnr = psnr(frame, decoded);
        r.crop_psnr = psnr(frame(crop), decoded(crop));
        results.push_back(r);
    }

    printTable(results);

    const std::string csv_path = options.out_dir + "/bench_encode.csv";
    std::ofstream csv(csv_path);
    csv << "label,backend,css,quality,input,p50_ms,p95_ms,mean_ms,bytes,psnr_db,crop_psnr_db\n";
    for (const Result& r : results) {
        if (r.label.empty()) continue;
        csv << r.label << ',' << r.backend << ',' << r.css << ',' << r.quality << ','
            << r.input << ',' << r.p50_ms << ',' << r.p95_ms << ',' << r.mean_ms << ','
            << r.bytes << ',' << r.psnr << ',' << r.crop_psnr << '\n';
    }
    csv.close();
    std::printf("[bench] wrote %s\n", csv_path.c_str());

    // 2x2 quality A/B on the same 1:1 crop.
    cv::Mat source_crop = frame(crop).clone();
    cv::Mat opencv_jpeg = cv::imread(options.out_dir + "/_bench_opencv420q82.jpg");
    cv::Mat nv420_jpeg = cv::imread(options.out_dir + "/_bench_nvjpeg420q80.jpg");
    cv::Mat nv444_jpeg = cv::imread(options.out_dir + "/_bench_nvjpeg444q80.jpg");
    if (!opencv_jpeg.empty() && !nv420_jpeg.empty() && !nv444_jpeg.empty()) {
        cv::Mat top_left = source_crop.clone();
        cv::Mat top_right = opencv_jpeg(crop).clone();
        cv::Mat bottom_left = nv420_jpeg(crop).clone();
        cv::Mat bottom_right = nv444_jpeg(crop).clone();
        putLabel(&top_left, "source 3072x768 1:1 crop");
        putLabel(&top_right, "opencv q82 4:2:0");
        putLabel(&bottom_left, "nvJPEG q80 4:2:0");
        putLabel(&bottom_right, "nvJPEG q80 4:4:4");
        cv::Mat top;
        cv::hconcat(top_left, top_right, top);
        cv::Mat bottom;
        cv::hconcat(bottom_left, bottom_right, bottom);
        cv::Mat grid;
        cv::vconcat(top, bottom, grid);
        const std::string png = options.out_dir + "/bench_encode_quality_ab.png";
        if (!cv::imwrite(png, grid)) {
            std::fprintf(stderr, "[bench] failed to write %s\n", png.c_str());
        } else {
            std::printf("[bench] wrote %s\n", png.c_str());
        }
    }
    return 0;
}
