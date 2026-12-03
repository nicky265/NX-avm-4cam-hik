// Legacy CPU stitching entry point (hikquad::stitchFrames).
//
// P2 rewrite of the P1 implementation: the P1 code allocated two float Mats per
// frame, remapped the full panorama for every camera, merged each weight into a
// 3-channel float Mat, multiplied and accumulated, and then divided by
// weight_sum pixel by pixel. This implementation fuses bilinear sampling and
// weighted accumulation into one pass and writes the 8-bit output directly, so
// a frame costs one output allocation (the API returns a cv::Mat by value) and
// nothing else.
//
// Weight convention: the delivered PLUT/PWGT pairs form a partition of unity
// (sum of the N camera weights == 1 on every pixel, |sum-1| <= 1e-4), which is
// what makes the per-pixel division unnecessary. A non-partition-normalized
// LUT set is normalized with a warning by CpuStitchEngine::configure(); this
// legacy entry point, like the frozen contract, consumes the weights as given.
// Observable behaviour kept from P1: pixels not covered by any camera are black.

#include "hikquad/stitcher.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <vector>

namespace hikquad {
namespace {

constexpr int kMaxCameras = 8;

struct CamView {
    const uchar* data = nullptr;
    int step = 0;
    int width = 0;
    int height = 0;
};

class BlendBody : public cv::ParallelLoopBody {
public:
    BlendBody(const std::vector<CamView>& views, const std::vector<const cv::Mat*>& mapx,
              const std::vector<const cv::Mat*>& mapy, const std::vector<const cv::Mat*>& weight,
              cv::Mat* out)
        : views_(views), mapx_(mapx), mapy_(mapy), weight_(weight), out_(out) {}

    void operator()(const cv::Range& range) const override {
        const int count = static_cast<int>(views_.size());
        const int width = out_->cols;
        for (int y = range.start; y < range.end; ++y) {
            const float* mx[kMaxCameras] = {};
            const float* my[kMaxCameras] = {};
            const float* wt[kMaxCameras] = {};
            float max_sx[kMaxCameras] = {};
            float max_sy[kMaxCameras] = {};
            for (int c = 0; c < count; ++c) {
                mx[c] = mapx_[c]->ptr<float>(y);
                my[c] = mapy_[c]->ptr<float>(y);
                wt[c] = weight_[c]->ptr<float>(y);
                max_sx[c] = static_cast<float>(views_[static_cast<std::size_t>(c)].width - 1) - 1e-3F;
                max_sy[c] = static_cast<float>(views_[static_cast<std::size_t>(c)].height - 1) - 1e-3F;
            }
            uchar* dst = out_->ptr<uchar>(y);
            for (int x = 0; x < width; ++x) {
                float fb = 0.0F;
                float fg = 0.0F;
                float fr = 0.0F;
                for (int c = 0; c < count; ++c) {
                    const float w = wt[c][x];
                    if (w <= 0.0F) {
                        continue;
                    }
                    const float map_x = mx[c][x];
                    const float map_y = my[c][x];
                    if (map_x < 0.0F || map_y < 0.0F) {
                        continue;
                    }
                    const CamView& view = views_[static_cast<std::size_t>(c)];
                    const float sx = std::min(map_x, max_sx[c]);
                    const float sy = std::min(map_y, max_sy[c]);
                    const int ix = static_cast<int>(sx);
                    const int iy = static_cast<int>(sy);
                    const float ax = sx - static_cast<float>(ix);
                    const float ay = sy - static_cast<float>(iy);
                    const float w00 = (1.0F - ax) * (1.0F - ay);
                    const float w10 = ax * (1.0F - ay);
                    const float w01 = (1.0F - ax) * ay;
                    const float w11 = ax * ay;
                    const uchar* p0 = view.data + static_cast<std::size_t>(iy) * view.step + ix * 3;
                    const uchar* p1 = p0 + view.step;
                    fb += w * (w00 * p0[0] + w10 * p0[3] + w01 * p1[0] + w11 * p1[3]);
                    fg += w * (w00 * p0[1] + w10 * p0[4] + w01 * p1[1] + w11 * p1[4]);
                    fr += w * (w00 * p0[2] + w10 * p0[5] + w01 * p1[2] + w11 * p1[5]);
                }
                dst[3 * x + 0] = cv::saturate_cast<uchar>(fb);
                dst[3 * x + 1] = cv::saturate_cast<uchar>(fg);
                dst[3 * x + 2] = cv::saturate_cast<uchar>(fr);
            }
        }
    }

private:
    const std::vector<CamView>& views_;
    const std::vector<const cv::Mat*>& mapx_;
    const std::vector<const cv::Mat*>& mapy_;
    const std::vector<const cv::Mat*>& weight_;
    cv::Mat* out_;
};

}  // namespace

cv::Mat stitchFrames(const StitchInput& input) {
    const size_t count = input.images.size();
    if (count == 0) {
        throw std::invalid_argument("stitchFrames: no input images");
    }
    if (input.mapx.size() != count || input.mapy.size() != count || input.weight.size() != count) {
        throw std::invalid_argument("stitchFrames: LUT/weight count does not match image count");
    }
    if (input.out_width <= 0 || input.out_height <= 0) {
        throw std::invalid_argument("stitchFrames: invalid output size");
    }
    if (count > static_cast<size_t>(kMaxCameras)) {
        throw std::invalid_argument("stitchFrames: too many cameras");
    }
    const cv::Size out_size(input.out_width, input.out_height);
    for (size_t i = 0; i < count; ++i) {
        if (input.mapx[i].empty() && input.mapy[i].empty() && input.weight[i].empty()) {
            continue;
        }
        if (input.mapx[i].size() != out_size || input.mapy[i].size() != out_size ||
            input.weight[i].size() != out_size) {
            throw std::invalid_argument("stitchFrames: LUT/weight size mismatch");
        }
    }

    // Gray inputs are converted once into buffers that must outlive the blend.
    std::vector<cv::Mat> gray_bgr(count);
    std::vector<CamView> views;
    std::vector<const cv::Mat*> mapx;
    std::vector<const cv::Mat*> mapy;
    std::vector<const cv::Mat*> weight;
    views.reserve(count);
    mapx.reserve(count);
    mapy.reserve(count);
    weight.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        if (input.images[i].empty() || input.mapx[i].empty() || input.mapy[i].empty() ||
            input.weight[i].empty()) {
            continue;
        }
        const cv::Mat& image = input.images[i];
        if (image.channels() == 1) {
            cv::cvtColor(image, gray_bgr[i], cv::COLOR_GRAY2BGR);
        } else if (image.channels() != 3) {
            throw std::invalid_argument("stitchFrames: image must be 1 or 3 channels");
        }
        const cv::Mat& source = gray_bgr[i].empty() ? image : gray_bgr[i];
        CamView view;
        view.data = source.data;
        view.step = static_cast<int>(source.step);
        view.width = source.cols;
        view.height = source.rows;
        views.push_back(view);
        mapx.push_back(&input.mapx[i]);
        mapy.push_back(&input.mapy[i]);
        weight.push_back(&input.weight[i]);
    }
    if (views.empty()) {
        return cv::Mat::zeros(input.out_height, input.out_width, CV_8UC3);
    }

    cv::Mat panorama(input.out_height, input.out_width, CV_8UC3, cv::Scalar(0, 0, 0));
    BlendBody body(views, mapx, mapy, weight, &panorama);
    cv::parallel_for_(cv::Range(0, input.out_height), body);
    return panorama;
}

}  // namespace hikquad
