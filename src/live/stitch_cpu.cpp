#include "hikquad/live/stitch.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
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

struct CameraLut {
    int camera = 0;
    hikquad::Lut lut;
    cv::Mat weight;    // CV_32F, output geometry
    cv::Mat weight3;   // CV_32FC3, output geometry (pre-merged)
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

}  // namespace

struct CpuStitchEngine::Impl {
    StitchConfig config;
    std::vector<CameraLut> luts;
    std::vector<cv::Mat> converted;  // per camera CV_8UC3 (RGB->BGR buffer)
    std::vector<cv::Mat> bayer_bgr;  // per camera CV_8UC3 demosaic buffer
    cv::Mat warped;                  // CV_8UC3 source geometry
    cv::Mat warped_f;                // CV_32FC3 source geometry
    cv::Mat weighted_f;              // CV_32FC3 source geometry
    cv::Mat accum;                   // CV_32FC3 output geometry
    cv::Mat weight_sum;              // CV_32F output geometry
    bool configured = false;
};

CpuStitchEngine::CpuStitchEngine() : impl_(std::make_unique<Impl>()) {}
CpuStitchEngine::~CpuStitchEngine() = default;

std::string CpuStitchEngine::name() const { return "cpu"; }
bool CpuStitchEngine::available() const { return true; }

bool CpuStitchEngine::configure(const StitchConfig& config, std::string* error) {
    impl_->configured = false;
    impl_->luts.clear();

    if (config.calibration_dir.empty()) {
        setError(error, "CpuStitchEngine: calibration_dir is empty");
        return false;
    }
    if (config.camera_count <= 0 || config.camera_count > 8) {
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

    const cv::Size source_size(source_width, source_height);
    const cv::Size out_size(config.out_width, config.out_height);
    impl_->luts.resize(static_cast<std::size_t>(config.camera_count));
    impl_->converted.resize(static_cast<std::size_t>(config.camera_count));
    impl_->bayer_bgr.resize(static_cast<std::size_t>(config.camera_count));

    for (int camera = 0; camera < config.camera_count; ++camera) {
        CameraLut& entry = impl_->luts[static_cast<std::size_t>(camera)];
        entry.camera = camera;
        const std::string root = lutRoot(config);
        const std::string dir = (fs::path(root) / ("camera_" + std::to_string(camera))).string();
        const std::string lut_path = (fs::path(dir) / "lut.bin").string();
        try {
            entry.lut = hikquad::readLutBin(lut_path, camera);
        } catch (const std::exception& e) {
            setError(error, "CpuStitchEngine: cannot read " + lut_path + ": " + e.what());
            return false;
        }
        if (entry.lut.width != config.out_width || entry.lut.height != config.out_height) {
            std::ostringstream message;
            message << "CpuStitchEngine: " << lut_path << " is " << entry.lut.width << "x"
                    << entry.lut.height << " but output is " << config.out_width << "x"
                    << config.out_height;
            setError(error, message.str());
            return false;
        }
        if (entry.lut.mapx.type() != CV_32F || entry.lut.mapy.type() != CV_32F) {
            setError(error, "CpuStitchEngine: " + lut_path + " maps must be CV_32F");
            return false;
        }
        if (!cv::checkRange(entry.lut.mapx) || !cv::checkRange(entry.lut.mapy)) {
            setError(error, "CpuStitchEngine: " + lut_path + " contains non-finite coordinates");
            return false;
        }
        double min_x = 0.0;
        double max_x = 0.0;
        double min_y = 0.0;
        double max_y = 0.0;
        cv::minMaxLoc(entry.lut.mapx, &min_x, &max_x);
        cv::minMaxLoc(entry.lut.mapy, &min_y, &max_y);
        (void)min_x;
        (void)min_y;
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
                entry.weight = hikquad::readWeightBin(weight_path, camera);
            } catch (const std::exception& e) {
                setError(error, "CpuStitchEngine: cannot read " + weight_path + ": " + e.what());
                return false;
            }
        } else {
            entry.weight = weightFromLut(entry.lut);
        }
        if (entry.weight.size() != out_size) {
            setError(error, "CpuStitchEngine: weight geometry mismatch for camera " +
                                std::to_string(camera));
            return false;
        }
        if (entry.weight.type() != CV_32F) {
            entry.weight.convertTo(entry.weight, CV_32F);
        }
        if (config.require_normalized_weights) {
            const double sum = cv::sum(entry.weight)[0];
            if (sum < 0.5 || sum > 1.5) {
                std::ostringstream message;
                message << "CpuStitchEngine: camera " << camera << " weight sum is " << sum
                        << " (expected ~1.0 per camera)";
                setError(error, message.str());
                return false;
            }
        }
        cv::merge(std::vector<cv::Mat>{entry.weight, entry.weight, entry.weight}, entry.weight3);
        impl_->bayer_bgr[static_cast<std::size_t>(camera)].create(source_size, CV_8UC3);
        impl_->converted[static_cast<std::size_t>(camera)].create(source_size, CV_8UC3);
    }

    impl_->warped.create(source_size, CV_8UC3);
    impl_->warped_f.create(source_size, CV_32FC3);
    impl_->weighted_f.create(source_size, CV_32FC3);
    impl_->accum.create(out_size, CV_32FC3);
    impl_->weight_sum.create(out_size, CV_32F);

    impl_->config = config;
    impl_->config.source_width = source_width;
    impl_->config.source_height = source_height;
    impl_->configured = true;
    return true;
}

bool CpuStitchEngine::stitch(const SyncedSet& set, cv::Mat& out_bgr, std::string* error) {
    if (!impl_->configured) {
        setError(error, "CpuStitchEngine: stitch() called before configure()");
        return false;
    }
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

    std::vector<const Frame*> ordered(static_cast<std::size_t>(count), nullptr);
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

    impl_->accum.setTo(cv::Scalar(0, 0, 0));
    impl_->weight_sum.setTo(cv::Scalar(0));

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

        const cv::Mat* image = &frame->raw;
        if (frame->raw.channels() == 3) {
            if (frame->format == PixelFormat::RGB8) {
                cv::cvtColor(frame->raw, impl_->converted[static_cast<std::size_t>(camera)],
                             cv::COLOR_RGB2BGR);
                image = &impl_->converted[static_cast<std::size_t>(camera)];
            } else {
                image = &frame->raw;  // BGR8 or 3-channel fallback
            }
        } else if (frame->raw.channels() == 1) {
            const int code = bayerCode(frame->format);
            if (code < 0) {
                setError(error, "CpuStitchEngine: camera " + std::to_string(camera) +
                                    " has unsupported single-channel format " +
                                    std::string(pixelFormatName(frame->format)));
                return false;
            }
            cv::cvtColor(frame->raw, impl_->bayer_bgr[static_cast<std::size_t>(camera)], code);
            image = &impl_->bayer_bgr[static_cast<std::size_t>(camera)];
        } else {
            setError(error, "CpuStitchEngine: camera " + std::to_string(camera) +
                                " raw has unsupported channel count");
            return false;
        }

        const CameraLut& entry = impl_->luts[static_cast<std::size_t>(camera)];
        cv::remap(*image, impl_->warped, entry.lut.mapx, entry.lut.mapy, cv::INTER_LINEAR,
                  cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
        impl_->warped.convertTo(impl_->warped_f, CV_32FC3);
        cv::multiply(impl_->warped_f, entry.weight3, impl_->weighted_f);
        cv::add(impl_->accum, impl_->weighted_f, impl_->accum);
        cv::add(impl_->weight_sum, entry.weight, impl_->weight_sum);
    }

    for (int y = 0; y < out_size.height; ++y) {
        const cv::Vec3f* accum = impl_->accum.ptr<cv::Vec3f>(y);
        const float* weight = impl_->weight_sum.ptr<float>(y);
        uchar* dst = out_bgr.ptr<uchar>(y);
        for (int x = 0; x < out_size.width; ++x) {
            const float w = weight[x];
            if (w > 1e-6F) {
                dst[3 * x + 0] = cv::saturate_cast<uchar>(accum[x][0] / w);
                dst[3 * x + 1] = cv::saturate_cast<uchar>(accum[x][1] / w);
                dst[3 * x + 2] = cv::saturate_cast<uchar>(accum[x][2] / w);
            } else {
                dst[3 * x + 0] = 0;
                dst[3 * x + 1] = 0;
                dst[3 * x + 2] = 0;
            }
        }
    }
    return true;
}

std::unique_ptr<StitchEngine> createCpuStitchEngine() {
    return std::make_unique<CpuStitchEngine>();
}

}  // namespace hikquad::live
