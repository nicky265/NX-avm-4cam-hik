#include "hikquad/live/stitch_validate.hpp"

#include <cstdio>
#include <sstream>
#include <string>

namespace hikquad::live {
namespace {

inline bool isWeighted(float weight) noexcept { return weight > kWeightEpsilon; }
inline bool isInvalidCoord(float value) noexcept { return !(value >= 0.0F); }

bool sameGeometry(const cv::Mat& mapx, const cv::Mat& mapy, const cv::Mat& weight,
                  const char* what, std::string* detail) {
    if (mapx.type() != CV_32F || mapy.type() != CV_32F || weight.type() != CV_32F) {
        if (detail != nullptr) {
            *detail = std::string("weight-map check needs CV_32F maps and weights (") + what + ")";
        }
        return false;
    }
    if (mapx.size() != mapy.size() || mapx.size() != weight.size()) {
        if (detail != nullptr) {
            *detail = std::string("weight-map check geometry mismatch (") + what + ")";
        }
        return false;
    }
    return true;
}

}  // namespace

std::size_t scanInvalidWeightMap(int camera, const cv::Mat& mapx, const cv::Mat& mapy,
                                 cv::Mat* weight, bool zero, InvalidWeightMapReport* report) {
    if (weight == nullptr || mapx.empty() || mapy.empty() || weight->empty()) {
        return 0;
    }
    std::string ignored;
    if (!sameGeometry(mapx, mapy, *weight, "scanInvalidWeightMap", &ignored)) {
        // Both engines already validate their inputs far more strictly than
        // this; treat an unexpected layout as "nothing to report" rather than
        // throwing from a configure() helper.
        return 0;
    }

    std::size_t found = 0;
    for (int y = 0; y < mapx.rows; ++y) {
        const float* row_x = mapx.ptr<float>(y);
        const float* row_y = mapy.ptr<float>(y);
        float* row_w = weight->ptr<float>(y);
        for (int x = 0; x < mapx.cols; ++x) {
            if (!isWeighted(row_w[x])) {
                continue;
            }
            if (!isInvalidCoord(row_x[x]) && !isInvalidCoord(row_y[x])) {
                continue;
            }
            const float original = row_w[x];
            ++found;
            if (zero) {
                row_w[x] = 0.0F;
            }
            if (report != nullptr) {
                ++report->total;
                if (camera >= 0 && camera < kMaxGainCameras) {
                    ++report->per_camera[camera];
                }
                if (report->samples.size() < report->sample_limit) {
                    InvalidWeightMapSample sample;
                    sample.camera = camera;
                    sample.x = x;
                    sample.y = y;
                    sample.weight = original;
                    report->samples.push_back(sample);
                }
            }
        }
    }
    return found;
}

std::size_t countWeightHoles(const cv::Mat& weight_sum) {
    if (weight_sum.empty() || weight_sum.type() != CV_32F) {
        return 0;
    }
    std::size_t holes = 0;
    for (int y = 0; y < weight_sum.rows; ++y) {
        const float* row = weight_sum.ptr<float>(y);
        for (int x = 0; x < weight_sum.cols; ++x) {
            if (!isWeighted(row[x])) {
                ++holes;
            }
        }
    }
    return holes;
}

std::string describeInvalidWeightMap(const InvalidWeightMapReport& report) {
    if (report.total == 0) {
        return std::string();
    }
    std::ostringstream message;
    message << report.total
            << " output pixels have weight>1e-6 from a camera whose map is out of range "
               "(map=-1)";
    bool any_camera = false;
    for (int camera = 0; camera < kMaxGainCameras; ++camera) {
        if (report.per_camera[camera] == 0) {
            continue;
        }
        message << (any_camera ? ", " : " [") << "camera " << camera << ": "
                << report.per_camera[camera];
        any_camera = true;
    }
    if (any_camera) {
        message << "]";
    }
    if (!report.samples.empty()) {
        message << "; e.g.";
        bool first = true;
        for (const InvalidWeightMapSample& sample : report.samples) {
            message << (first ? " " : ", ") << "camera " << sample.camera << " row "
                    << sample.y << " col " << sample.x;
            if (sample.weight > 0.0F) {
                char buffer[32];
                std::snprintf(buffer, sizeof(buffer), " w=%.3f", static_cast<double>(sample.weight));
                message << buffer;
            }
            first = false;
        }
    }
    return message.str();
}

}  // namespace hikquad::live
