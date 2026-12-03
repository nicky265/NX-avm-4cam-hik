// CPU stitch engine (dir02 / P2).
//
// P1 ported hikquad::stitchFrames naively: every frame remapped all four full
// 3072x2048 sources into a 2048x512 panorama (4x the valid pixels), merged each
// weight into a 3-channel float Mat, converted the warped image to float and
// accumulated a weight_sum used for a per-pixel division.
//
// The weights shipped with the calibration already form a partition of unity
// (|sum(weight[0..3]) - 1| <= 1e-4 on every pixel, measured), so the division is
// dead code. This engine instead:
//   1. crops the Bayer demosaic to the source-space bbox the LUT actually
//      samples (about 36% of the sensor) instead of demosaicing 3072x2048;
//   2. precomputes, per output row, the x-ranges each camera contributes to
//      (<= 2 ranges per row for this lens layout) so the blend only touches the
//      ~49% valid pixels instead of remapping/weighting all of them;
//   3. fuses bilinear sampling and BGR weighted accumulation into one loop over
//      active pixels, writing the final 8U pixel directly - no intermediate
//      float Mats, no merge/multiply/convertTo, no division;
//   4. runs the demosaic and the blend on cv::parallel_for_ (4 cores) and keeps
//      every buffer preallocated in configure() (zero steady-state allocation).
//
// The LUT is still read as PLUT/PWGT v1; mapx/mapy are packed into one CV_32FC2
// plane (single sequential load per sample) and weights are validated and, if a
// future calibration is not normalized, normalized once at load time with a
// warning.

#include "hikquad/live/stitch.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "hikquad/calib_io.hpp"
#include "hikquad/lut.hpp"

namespace hikquad::live {
namespace {

namespace fs = std::filesystem;

constexpr int kMaxCameras = 8;

struct Segment {
    int x0 = 0;
    int x1 = 0;
};

/// Everything the per-frame blend needs for one camera, prepared once.
struct CameraLut {
    int camera = 0;
    cv::Mat map2;    // CV_32FC2: absolute (mapx, mapy), clamped into the source
    cv::Mat weight;  // CV_32F: normalized output-geometry weight
    // Flattened per-row active ranges (only pixels with weight > 0).
    std::vector<int> row_begin;  // out_height + 1 entries
    std::vector<Segment> segs;
    // Bayer demosaic source crop (even-aligned, padded for the demosaic taps).
    cv::Rect crop;
    cv::Mat demosaic;  // CV_8UC3, crop.size(), preallocated
};

/// A read-only source image the blend samples.
struct CamView {
    const uchar* data = nullptr;
    int step = 0;
    int ox = 0;
    int oy = 0;
};

void setError(std::string* error, const std::string& message) {
    if (error != nullptr) {
        *error = message;
    }
}

std::string cameraDir(const StitchConfig& config, int camera) {
    return (fs::path(config.calibration_dir) / ("camera_" + std::to_string(camera))).string();
}

std::string lutRoot(const StitchConfig& config) {
    return config.lut_dir.empty() ? config.calibration_dir : config.lut_dir;
}

/// Mirrors apps/hik_quad_stitch.cpp: calibration dirs without weight.bin.
cv::Mat weightFromLut(const hikquad::Lut& lut) {
    const cv::Mat mask = lut.mapx >= 0.0F;  // 0 or 255
    cv::Mat weight;
    mask.convertTo(weight, CV_32F, 1.0 / 255.0);
    return weight;
}

int bayerCode(PixelFormat format) {
    switch (format) {
        case PixelFormat::BayerRG8: return cv::COLOR_BayerBG2BGR;
        case PixelFormat::BayerBG8: return cv::COLOR_BayerRG2BGR;
        case PixelFormat::BayerGB8: return cv::COLOR_BayerGR2BGR;
        case PixelFormat::BayerGR8: return cv::COLOR_BayerGB2BGR;
        default: return -1;
    }
}

inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

struct Interval {
    int x0 = 0;
    int x1 = 0;
    unsigned char mask = 0;  // bit c set: camera c contributes on [x0, x1)
};

/// Per-row pointers into the packed maps and the weights.
struct RowView {
    const float* weight[kMaxCameras] = {};
    const cv::Vec2f* map[kMaxCameras] = {};
};

#define HIKQUAD_ACCUMULATE_CAM(C)                                                        \
    do {                                                                                 \
        const CamView& view = views[C];                                                  \
        const cv::Vec2f m = row.map[C][x];                                               \
        const float sx = m[0] - static_cast<float>(view.ox);                             \
        const float sy = m[1] - static_cast<float>(view.oy);                             \
        const int ix = static_cast<int>(sx);                                             \
        const int iy = static_cast<int>(sy);                                             \
        const float ax = sx - static_cast<float>(ix);                                    \
        const float ay = sy - static_cast<float>(iy);                                    \
        const float w00 = (1.0F - ax) * (1.0F - ay);                                     \
        const float w10 = ax * (1.0F - ay);                                              \
        const float w01 = (1.0F - ax) * ay;                                              \
        const float w11 = ax * ay;                                                       \
        const uchar* p0 = view.data + static_cast<std::size_t>(iy) * view.step + ix * 3;  \
        const uchar* p1 = p0 + view.step;                                                \
        const float w = row.weight[C][x];                                                \
        fb += w * (w00 * p0[0] + w10 * p0[3] + w01 * p1[0] + w11 * p1[3]);                \
        fg += w * (w00 * p0[1] + w10 * p0[4] + w01 * p1[1] + w11 * p1[4]);                \
        fr += w * (w00 * p0[2] + w10 * p0[5] + w01 * p1[2] + w11 * p1[5]);                \
    } while (false)

/// Blend one interval of constant camera mask (1..15 -> compile-time set).
template <int MASK>
inline void accumulateSpan(const RowView& row, const CamView* views, int x0, int x1,
                           uchar* dst) {
    for (int x = x0; x < x1; ++x) {
        float fb = 0.0F;
        float fg = 0.0F;
        float fr = 0.0F;
        if constexpr ((MASK & 1) != 0) HIKQUAD_ACCUMULATE_CAM(0);
        if constexpr ((MASK & 2) != 0) HIKQUAD_ACCUMULATE_CAM(1);
        if constexpr ((MASK & 4) != 0) HIKQUAD_ACCUMULATE_CAM(2);
        if constexpr ((MASK & 8) != 0) HIKQUAD_ACCUMULATE_CAM(3);
        dst[3 * x + 0] = cv::saturate_cast<uchar>(fb);
        dst[3 * x + 1] = cv::saturate_cast<uchar>(fg);
        dst[3 * x + 2] = cv::saturate_cast<uchar>(fr);
    }
}

/// Fallback for configurations with more than four cameras (mask > 15).
inline void accumulateGenericSpan(const RowView& row, const CamView* views, int count,
                                  unsigned char mask, int x0, int x1, uchar* dst) {
    for (int x = x0; x < x1; ++x) {
        float fb = 0.0F;
        float fg = 0.0F;
        float fr = 0.0F;
        for (int c = 0; c < count; ++c) {
            if ((mask & (1 << c)) == 0) {
                continue;
            }
            const CamView& view = views[c];
            const cv::Vec2f m = row.map[c][x];
            const float sx = m[0] - static_cast<float>(view.ox);
            const float sy = m[1] - static_cast<float>(view.oy);
            const int ix = static_cast<int>(sx);
            const int iy = static_cast<int>(sy);
            const float ax = sx - static_cast<float>(ix);
            const float ay = sy - static_cast<float>(iy);
            const uchar* p0 = view.data + static_cast<std::size_t>(iy) * view.step + ix * 3;
            const uchar* p1 = p0 + view.step;
            const float w = row.weight[c][x];
            fb += w * ((1.0F - ax) * (1.0F - ay) * p0[0] + ax * (1.0F - ay) * p0[3] +
                       (1.0F - ax) * ay * p1[0] + ax * ay * p1[3]);
            fg += w * ((1.0F - ax) * (1.0F - ay) * p0[1] + ax * (1.0F - ay) * p0[4] +
                       (1.0F - ax) * ay * p1[1] + ax * ay * p1[4]);
            fr += w * ((1.0F - ax) * (1.0F - ay) * p0[2] + ax * (1.0F - ay) * p0[5] +
                       (1.0F - ax) * ay * p1[2] + ax * ay * p1[5]);
        }
        dst[3 * x + 0] = cv::saturate_cast<uchar>(fb);
        dst[3 * x + 1] = cv::saturate_cast<uchar>(fg);
        dst[3 * x + 2] = cv::saturate_cast<uchar>(fr);
    }
}

#undef HIKQUAD_ACCUMULATE_CAM

/// Fused blend: every output row is a short list of intervals with a constant
/// camera mask, so the inner loop has no coverage branches and samples only the
/// cameras that actually contribute (two of four for this layout).
class BlendBody : public cv::ParallelLoopBody {
public:
    BlendBody(const CameraLut* cams, int count, const Interval* intervals,
              const int* interval_begin, const CamView* views, uchar* out, size_t out_step)
        : cams_(cams),
          count_(count),
          intervals_(intervals),
          interval_begin_(interval_begin),
          out_(out),
          out_step_(out_step) {
        for (int c = 0; c < count; ++c) {
            views_[c] = views[c];
        }
    }

    void operator()(const cv::Range& range) const override {
        RowView row;
        for (int y = range.start; y < range.end; ++y) {
            for (int c = 0; c < count_; ++c) {
                row.weight[c] = cams_[c].weight.ptr<float>(y);
                row.map[c] = cams_[c].map2.ptr<cv::Vec2f>(y);
            }
            uchar* dst = out_ + static_cast<std::size_t>(y) * out_step_;
            for (int i = interval_begin_[y]; i < interval_begin_[y + 1]; ++i) {
                const Interval& iv = intervals_[i];
                if (iv.mask == 0) {
                    std::memset(dst + static_cast<std::size_t>(iv.x0) * 3, 0,
                                static_cast<std::size_t>(iv.x1 - iv.x0) * 3);
                    continue;
                }
                switch (iv.mask) {
                    case 1: accumulateSpan<1>(row, views_, iv.x0, iv.x1, dst); break;
                    case 2: accumulateSpan<2>(row, views_, iv.x0, iv.x1, dst); break;
                    case 3: accumulateSpan<3>(row, views_, iv.x0, iv.x1, dst); break;
                    case 4: accumulateSpan<4>(row, views_, iv.x0, iv.x1, dst); break;
                    case 5: accumulateSpan<5>(row, views_, iv.x0, iv.x1, dst); break;
                    case 6: accumulateSpan<6>(row, views_, iv.x0, iv.x1, dst); break;
                    case 7: accumulateSpan<7>(row, views_, iv.x0, iv.x1, dst); break;
                    case 8: accumulateSpan<8>(row, views_, iv.x0, iv.x1, dst); break;
                    case 9: accumulateSpan<9>(row, views_, iv.x0, iv.x1, dst); break;
                    case 10: accumulateSpan<10>(row, views_, iv.x0, iv.x1, dst); break;
                    case 11: accumulateSpan<11>(row, views_, iv.x0, iv.x1, dst); break;
                    case 12: accumulateSpan<12>(row, views_, iv.x0, iv.x1, dst); break;
                    case 13: accumulateSpan<13>(row, views_, iv.x0, iv.x1, dst); break;
                    case 14: accumulateSpan<14>(row, views_, iv.x0, iv.x1, dst); break;
                    case 15: accumulateSpan<15>(row, views_, iv.x0, iv.x1, dst); break;
                    default:
                        accumulateGenericSpan(row, views_, count_, iv.mask, iv.x0, iv.x1, dst);
                        break;
                }
            }
        }
    }

private:
    const CameraLut* cams_;
    int count_;
    const Interval* intervals_;
    const int* interval_begin_;
    uchar* out_;
    size_t out_step_;
    CamView views_[kMaxCameras];
};

}  // namespace

/// Demosaic / convert every camera source into the views the blend samples.
/// This is a ParallelLoopBody object rather than a lambda because
/// cv::parallel_for_ allocates a wrapper for lambdas, and the streaming loop
/// must not allocate at all.
class PrepareBody : public cv::ParallelLoopBody {
public:
    PrepareBody(const Frame* const* ordered, const int* demosaic_code, CameraLut* cams,
                cv::Mat* converted, CamView* views, cv::Size source_size)
        : ordered_(ordered),
          demosaic_code_(demosaic_code),
          cams_(cams),
          converted_(converted),
          views_(views),
          source_size_(source_size) {}

    void operator()(const cv::Range& range) const override {
        for (int camera = range.start; camera < range.end; ++camera) {
            const Frame* frame = ordered_[camera];
            CameraLut& entry = cams_[camera];
            CamView view;
            const int code = demosaic_code_[camera];
            if (code >= 0) {
                // Demosaic only the source-space bbox the LUT samples.
                const cv::Mat roi = frame->raw(entry.crop);
                cv::cvtColor(roi, entry.demosaic, code);
                view.data = entry.demosaic.data;
                view.step = static_cast<int>(entry.demosaic.step);
                view.ox = entry.crop.x;
                view.oy = entry.crop.y;
            } else if (frame->format == PixelFormat::RGB8) {
                cv::Mat& buffer = converted_[camera];
                if (buffer.empty()) {
                    buffer.create(source_size_, CV_8UC3);
                }
                cv::cvtColor(frame->raw, buffer, cv::COLOR_RGB2BGR);
                view.data = buffer.data;
                view.step = static_cast<int>(buffer.step);
            } else {
                view.data = frame->raw.data;
                view.step = static_cast<int>(frame->raw.step);
            }
            views_[camera] = view;
        }
    }

private:
    const Frame* const* ordered_;
    const int* demosaic_code_;
    CameraLut* cams_;
    cv::Mat* converted_;
    CamView* views_;
    cv::Size source_size_;
};

struct CpuStitchEngine::Impl {
    StitchConfig config;
    std::vector<CameraLut> cams;
    std::vector<cv::Mat> converted;  // lazily allocated RGB8 -> BGR buffers
    // Per-row intervals with a constant set of contributing cameras.
    std::vector<Interval> intervals;
    std::vector<int> interval_begin;  // out_height + 1 entries
    StitchTimings timings;
    bool configured = false;
};

CpuStitchEngine::CpuStitchEngine() : impl_(std::make_unique<Impl>()) {}
CpuStitchEngine::~CpuStitchEngine() = default;

std::string CpuStitchEngine::name() const { return "cpu"; }
bool CpuStitchEngine::available() const { return true; }
const StitchTimings& CpuStitchEngine::lastTimings() const { return impl_->timings; }

bool CpuStitchEngine::configure(const StitchConfig& config, std::string* error) {
    impl_->configured = false;
    impl_->cams.clear();
    impl_->converted.clear();

    if (config.calibration_dir.empty()) {
        setError(error, "CpuStitchEngine: calibration_dir is empty");
        return false;
    }
    if (config.camera_count <= 0 || config.camera_count > kMaxCameras) {
        setError(error, "CpuStitchEngine: camera_count must be 1..8");
        return false;
    }
    if (config.out_width <= 0 || config.out_height <= 0) {
        setError(error, "CpuStitchEngine: output size must be positive");
        return false;
    }

    int source_width = config.source_width;
    int source_height = config.source_height;
    std::vector<hikquad::Intrinsics> intrinsics(static_cast<std::size_t>(config.camera_count));
    for (int camera = 0; camera < config.camera_count; ++camera) {
        const std::string path =
            (fs::path(cameraDir(config, camera)) / "intrinsics.yml").string();
        try {
            intrinsics[static_cast<std::size_t>(camera)] = hikquad::readIntrinsicsYml(path);
        } catch (const std::exception& e) {
            setError(error, "CpuStitchEngine: cannot read " + path + ": " + e.what());
            return false;
        }
        const hikquad::Intrinsics& intr = intrinsics[static_cast<std::size_t>(camera)];
        if (source_width == 0 && source_height == 0) {
            source_width = intr.width;
            source_height = intr.height;
        }
        if (intr.width != source_width || intr.height != source_height) {
            std::ostringstream message;
            message << "CpuStitchEngine: " << path << " is " << intr.width << "x" << intr.height
                    << " but frames are " << source_width << "x" << source_height;
            setError(error, message.str());
            return false;
        }
    }
    if (source_width <= 0 || source_height <= 0) {
        setError(error, "CpuStitchEngine: source size could not be determined from calibration");
        return false;
    }
    if (source_width > 32767 || source_height > 32767) {
        setError(error, "CpuStitchEngine: source size is too large for ROI int16 coordinates");
        return false;
    }

    const cv::Size source_size(source_width, source_height);
    const cv::Size out_size(config.out_width, config.out_height);
    impl_->cams.resize(static_cast<std::size_t>(config.camera_count));
    impl_->converted.resize(static_cast<std::size_t>(config.camera_count));

    // Load LUT + weight for every camera first: the weights have to be
    // normalized across cameras before the active ranges are built.
    std::vector<cv::Mat> weights(static_cast<std::size_t>(config.camera_count));
    const std::string root = lutRoot(config);
    for (int camera = 0; camera < config.camera_count; ++camera) {
        CameraLut& entry = impl_->cams[static_cast<std::size_t>(camera)];
        entry.camera = camera;
        const std::string dir = (fs::path(root) / ("camera_" + std::to_string(camera))).string();
        const std::string lut_path = (fs::path(dir) / "lut.bin").string();
        hikquad::Lut lut;
        try {
            lut = hikquad::readLutBin(lut_path, camera);
        } catch (const std::exception& e) {
            setError(error, "CpuStitchEngine: cannot read " + lut_path + ": " + e.what());
            return false;
        }
        if (lut.width != config.out_width || lut.height != config.out_height) {
            std::ostringstream message;
            message << "CpuStitchEngine: " << lut_path << " is " << lut.width << "x" << lut.height
                    << " but output is " << config.out_width << "x" << config.out_height;
            setError(error, message.str());
            return false;
        }
        if (lut.mapx.type() != CV_32F || lut.mapy.type() != CV_32F) {
            setError(error, "CpuStitchEngine: " + lut_path + " maps must be CV_32F");
            return false;
        }
        if (!cv::checkRange(lut.mapx) || !cv::checkRange(lut.mapy)) {
            setError(error, "CpuStitchEngine: " + lut_path + " contains non-finite coordinates");
            return false;
        }
        double min_x = 0.0;
        double max_x = 0.0;
        double min_y = 0.0;
        double max_y = 0.0;
        cv::minMaxLoc(lut.mapx, &min_x, &max_x);
        cv::minMaxLoc(lut.mapy, &min_y, &max_y);
        if (max_x < 0.0 || max_y < 0.0 || max_x > static_cast<double>(source_width) ||
            max_y > static_cast<double>(source_height)) {
            std::ostringstream message;
            message << "CpuStitchEngine: " << lut_path << " maps up to (" << max_x << ", " << max_y
                    << ") but source is " << source_width << "x" << source_height
                    << " (LUT was built for another resolution)";
            setError(error, message.str());
            return false;
        }

        const std::string weight_path = (fs::path(dir) / "weight.bin").string();
        if (fs::exists(weight_path)) {
            try {
                weights[static_cast<std::size_t>(camera)] =
                    hikquad::readWeightBin(weight_path, camera);
            } catch (const std::exception& e) {
                setError(error, "CpuStitchEngine: cannot read " + weight_path + ": " + e.what());
                return false;
            }
        } else {
            weights[static_cast<std::size_t>(camera)] = weightFromLut(lut);
        }
        if (weights[static_cast<std::size_t>(camera)].size() != out_size) {
            setError(error, "CpuStitchEngine: weight geometry mismatch for camera " +
                                std::to_string(camera));
            return false;
        }
        if (weights[static_cast<std::size_t>(camera)].type() != CV_32F) {
            weights[static_cast<std::size_t>(camera)].convertTo(
                weights[static_cast<std::size_t>(camera)], CV_32F);
        }
        if (!cv::checkRange(weights[static_cast<std::size_t>(camera)], true, nullptr, -1e-6,
                            std::numeric_limits<double>::infinity())) {
            setError(error, "CpuStitchEngine: camera " + std::to_string(camera) +
                                " weight contains negative or non-finite values");
            return false;
        }

        // Pack mapx/mapy into one interleaved plane and clamp into the source so
        // the blend never has to bounds-check a tap.
        std::vector<cv::Mat> planes(2);
        planes[0] = lut.mapx;
        planes[1] = lut.mapy;
        cv::merge(planes, entry.map2);
        const float max_sx = static_cast<float>(source_width - 1) - 1e-3F;
        const float max_sy = static_cast<float>(source_height - 1) - 1e-3F;
        float* packed = entry.map2.ptr<float>();
        const std::size_t pixels = entry.map2.total();
        for (std::size_t i = 0; i < pixels; ++i) {
            packed[2 * i + 0] = clampf(packed[2 * i + 0], 0.0F, max_sx);
            packed[2 * i + 1] = clampf(packed[2 * i + 1], 0.0F, max_sy);
        }
    }

    // Cross-camera partition of unity: validate, normalize + warn if needed.
    {
        cv::Mat sum = cv::Mat::zeros(out_size, CV_32F);
        for (int camera = 0; camera < config.camera_count; ++camera) {
            cv::add(sum, weights[static_cast<std::size_t>(camera)], sum);
        }
        std::size_t bad = 0;
        std::size_t uncovered = 0;
        double worst = 0.0;
        for (int y = 0; y < out_size.height; ++y) {
            const float* s = sum.ptr<float>(y);
            for (int x = 0; x < out_size.width; ++x) {
                const double deviation = std::fabs(static_cast<double>(s[x]) - 1.0);
                if (s[x] > 1e-6F) {
                    if (deviation > 1e-4) {
                        ++bad;
                        worst = std::max(worst, deviation);
                    }
                } else {
                    ++uncovered;
                }
            }
        }
        if (bad != 0) {
            std::fprintf(stderr,
                         "WARN CpuStitchEngine: weights are not normalized (%zu pixels with "
                         "|sum-1|>1e-4, worst %.6f); normalizing per pixel\n",
                         bad, worst);
            for (int camera = 0; camera < config.camera_count; ++camera) {
                cv::Mat& weight = weights[static_cast<std::size_t>(camera)];
                for (int y = 0; y < out_size.height; ++y) {
                    const float* s = sum.ptr<float>(y);
                    float* w = weight.ptr<float>(y);
                    for (int x = 0; x < out_size.width; ++x) {
                        w[x] = s[x] > 1e-6F ? w[x] / s[x] : 0.0F;
                    }
                }
            }
        }
        if (uncovered != 0) {
            std::fprintf(stderr,
                         "WARN CpuStitchEngine: %zu output pixels are not covered by any camera "
                         "(rendered black)\n",
                         uncovered);
        }
    }

    // Build the active ranges and the demosaic crop from the final weights.
    for (int camera = 0; camera < config.camera_count; ++camera) {
        CameraLut& entry = impl_->cams[static_cast<std::size_t>(camera)];
        entry.weight = weights[static_cast<std::size_t>(camera)];
        entry.row_begin.assign(static_cast<std::size_t>(out_size.height) + 1, 0);
        entry.segs.clear();

        cv::Mat valid(out_size, CV_8U, cv::Scalar(0));
        int total_segs = 0;
        for (int y = 0; y < out_size.height; ++y) {
            const float* w = entry.weight.ptr<float>(y);
            uchar* v = valid.ptr<uchar>(y);
            int x = 0;
            while (x < out_size.width) {
                if (w[x] <= 0.0F) {
                    ++x;
                    continue;
                }
                const int x0 = x;
                while (x < out_size.width && w[x] > 0.0F) {
                    v[x] = 255;
                    ++x;
                }
                entry.segs.push_back(Segment{x0, x});
                ++total_segs;
            }
            entry.row_begin[static_cast<std::size_t>(y) + 1] = total_segs;
        }

        // Source-space bbox actually sampled (weight > 0) + demosaic pad.
        double min_sx = 0.0;
        double max_sx = 0.0;
        double min_sy = 0.0;
        double max_sy = 0.0;
        {
            std::vector<cv::Mat> planes(2);
            cv::split(entry.map2, planes);
            cv::minMaxLoc(planes[0], &min_sx, &max_sx, nullptr, nullptr, valid);
            cv::minMaxLoc(planes[1], &min_sy, &max_sy, nullptr, nullptr, valid);
        }
        constexpr int kDemosaicPad = 4;
        int sx0 = static_cast<int>(std::floor(min_sx)) - kDemosaicPad;
        int sy0 = static_cast<int>(std::floor(min_sy)) - kDemosaicPad;
        int sx1 = static_cast<int>(std::ceil(max_sx)) + kDemosaicPad + 1;
        int sy1 = static_cast<int>(std::ceil(max_sy)) + kDemosaicPad + 1;
        sx0 = std::max(0, sx0) & ~1;
        sy0 = std::max(0, sy0) & ~1;
        sx1 = std::min(source_width, (sx1 + 1) & ~1);
        sy1 = std::min(source_height, (sy1 + 1) & ~1);
        if (sx1 <= sx0 || sy1 <= sy0) {
            // Degenerate LUT (nothing valid): keep the buffers non-empty.
            sx0 = 0;
            sy0 = 0;
            sx1 = std::min(source_width, 2);
            sy1 = std::min(source_height, 2);
        }
        entry.crop = cv::Rect(sx0, sy0, sx1 - sx0, sy1 - sy0);
        entry.demosaic.create(entry.crop.size(), CV_8UC3);
    }

    // Merge the per-camera ranges into per-row intervals of constant camera
    // mask. This is the only coverage bookkeeping the blend does per frame.
    impl_->interval_begin.assign(static_cast<std::size_t>(out_size.height) + 1, 0);
    impl_->intervals.clear();
    {
        std::vector<int> bounds;
        bounds.reserve(static_cast<std::size_t>(config.camera_count) * 2 + 2);
        for (int y = 0; y < out_size.height; ++y) {
            bounds.assign(1, 0);
            bounds.push_back(out_size.width);
            for (int camera = 0; camera < config.camera_count; ++camera) {
                const CameraLut& entry = impl_->cams[static_cast<std::size_t>(camera)];
                const int begin = entry.row_begin[static_cast<std::size_t>(y)];
                const int end = entry.row_begin[static_cast<std::size_t>(y) + 1];
                for (int i = begin; i < end; ++i) {
                    bounds.push_back(entry.segs[static_cast<std::size_t>(i)].x0);
                    bounds.push_back(entry.segs[static_cast<std::size_t>(i)].x1);
                }
            }
            std::sort(bounds.begin(), bounds.end());
            bounds.erase(std::unique(bounds.begin(), bounds.end()), bounds.end());
            for (std::size_t i = 0; i + 1 < bounds.size(); ++i) {
                const int x0 = bounds[i];
                const int x1 = bounds[i + 1];
                if (x1 <= x0) {
                    continue;
                }
                unsigned char mask = 0;
                for (int camera = 0; camera < config.camera_count; ++camera) {
                    const CameraLut& entry = impl_->cams[static_cast<std::size_t>(camera)];
                    const int begin = entry.row_begin[static_cast<std::size_t>(y)];
                    const int end = entry.row_begin[static_cast<std::size_t>(y) + 1];
                    for (int j = begin; j < end; ++j) {
                        const Segment& seg = entry.segs[static_cast<std::size_t>(j)];
                        if (seg.x0 <= x0 && x1 <= seg.x1) {
                            mask = static_cast<unsigned char>(mask | (1 << camera));
                            break;
                        }
                    }
                }
                if (!impl_->intervals.empty() &&
                    impl_->intervals.back().mask == mask &&
                    impl_->intervals.back().x1 == x0) {
                    impl_->intervals.back().x1 = x1;
                } else {
                    impl_->intervals.push_back(Interval{x0, x1, mask});
                }
            }
            impl_->interval_begin[static_cast<std::size_t>(y) + 1] =
                static_cast<int>(impl_->intervals.size());
        }
    }

    impl_->config = config;
    impl_->config.source_width = source_width;
    impl_->config.source_height = source_height;
    impl_->timings = StitchTimings{};
    impl_->configured = true;
    return true;
}

bool CpuStitchEngine::stitch(const SyncedSet& set, cv::Mat& out_bgr, std::string* error) {
    if (!impl_->configured) {
        setError(error, "CpuStitchEngine: stitch() called before configure()");
        return false;
    }
    using Clock = std::chrono::steady_clock;
    const auto frame_begin = Clock::now();

    const int count = impl_->config.camera_count;
    if (static_cast<int>(set.frames.size()) != count) {
        setError(error, "CpuStitchEngine: expected " + std::to_string(count) + " frames, got " +
                            std::to_string(set.frames.size()));
        return false;
    }

    const cv::Size source_size(impl_->config.source_width, impl_->config.source_height);
    const cv::Size out_size(impl_->config.out_width, impl_->config.out_height);
    if (out_bgr.empty()) {
        out_bgr.create(out_size, CV_8UC3);
    }
    if (out_bgr.type() != CV_8UC3 || out_bgr.size() != out_size) {
        setError(error, "CpuStitchEngine: out_bgr must be a preallocated CV_8UC3 " +
                            std::to_string(out_size.width) + "x" +
                            std::to_string(out_size.height) + " image");
        return false;
    }

    std::array<const Frame*, kMaxCameras> ordered{};
    for (const Frame& frame : set.frames) {
        if (frame.camera_index < 0 || frame.camera_index >= count) {
            setError(error, "CpuStitchEngine: frame camera_index " +
                                std::to_string(frame.camera_index) + " out of range");
            return false;
        }
        if (ordered[static_cast<std::size_t>(frame.camera_index)] != nullptr) {
            setError(error, "CpuStitchEngine: duplicate frame for camera " +
                                std::to_string(frame.camera_index));
            return false;
        }
        ordered[static_cast<std::size_t>(frame.camera_index)] = &frame;
    }

    // Validate every frame and decide how each source is produced. Conversion
    // codes stay -1 for 3-channel BGR/RGB frames handled without demosaic.
    std::array<int, kMaxCameras> demosaic_code;
    demosaic_code.fill(-1);
    for (int camera = 0; camera < count; ++camera) {
        const Frame* frame = ordered[static_cast<std::size_t>(camera)];
        if (frame == nullptr) {
            setError(error, "CpuStitchEngine: missing frame for camera " + std::to_string(camera));
            return false;
        }
        if (frame->raw.empty()) {
            setError(error, "CpuStitchEngine: camera " + std::to_string(camera) + " has empty raw");
            return false;
        }
        if (frame->raw.size() != source_size) {
            setError(error, "CpuStitchEngine: camera " + std::to_string(camera) + " frame is " +
                                std::to_string(frame->raw.cols) + "x" +
                                std::to_string(frame->raw.rows) + " but calibration expects " +
                                std::to_string(source_size.width) + "x" +
                                std::to_string(source_size.height));
            return false;
        }
        const int channels = frame->raw.channels();
        if (channels == 1) {
            demosaic_code[static_cast<std::size_t>(camera)] = bayerCode(frame->format);
            if (demosaic_code[static_cast<std::size_t>(camera)] < 0) {
                setError(error, "CpuStitchEngine: camera " + std::to_string(camera) +
                                    " has unsupported single-channel format " +
                                    std::string(pixelFormatName(frame->format)));
                return false;
            }
        } else if (channels != 3) {
            setError(error, "CpuStitchEngine: camera " + std::to_string(camera) +
                                " raw has unsupported channel count");
            return false;
        }
    }

    const auto demosaic_begin = Clock::now();
    std::array<CamView, kMaxCameras> views{};
    PrepareBody prepare(ordered.data(), demosaic_code.data(), impl_->cams.data(),
                        impl_->converted.data(), views.data(), source_size);
    cv::parallel_for_(cv::Range(0, count), prepare);
    const auto blend_begin = Clock::now();

    BlendBody body(impl_->cams.data(), count, impl_->intervals.data(),
                   impl_->interval_begin.data(), views.data(), out_bgr.data,
                   static_cast<std::size_t>(out_bgr.step));
    cv::parallel_for_(cv::Range(0, out_size.height), body);

    const auto end = Clock::now();
    impl_->timings.demosaic_ms =
        std::chrono::duration<double, std::milli>(blend_begin - demosaic_begin).count();
    impl_->timings.blend_ms =
        std::chrono::duration<double, std::milli>(end - blend_begin).count();
    impl_->timings.total_ms =
        std::chrono::duration<double, std::milli>(end - frame_begin).count();
    return true;
}

std::unique_ptr<StitchEngine> createCpuStitchEngine() {
    return std::make_unique<CpuStitchEngine>();
}

}  // namespace hikquad::live
