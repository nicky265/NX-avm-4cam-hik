// Additive interface: load-time hardening for "weight > 0 but map == -1".
//
// The seam optimizer can hand the runtime a weight map whose weight is positive
// exactly where the corresponding map is invalid (-1, i.e. outside that camera's
// footprint). The blend would then sample a *clamped* border pixel and pull a
// wrong colour into the seam, with no visible failure anywhere else. Both
// engines therefore scan for this condition at configure() time and refuse to
// run by default; `stitch.allow_invalid_weight_map: true` downgrades the hard
// failure to "zero those weights and renormalize", which is what the existing
// |sum(w) - 1| <= 1e-4 normalisation pass then fixes up.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "hikquad/live/gain.hpp"  // kMaxGainCameras

namespace hikquad::live {

/// Weights below this are treated as "this camera does not contribute".
inline constexpr float kWeightEpsilon = 1e-6F;

struct InvalidWeightMapSample {
    int camera = -1;
    int x = 0;
    int y = 0;
    float weight = 0.0F;
};

struct InvalidWeightMapReport {
    std::size_t total = 0;
    std::size_t per_camera[kMaxGainCameras] = {};
    std::size_t sample_limit = 8;
    std::vector<InvalidWeightMapSample> samples;
};

/// Scan one camera's *raw* (unclamped) maps and weights.
///
/// Counts output pixels where `weight > kWeightEpsilon` and `mapx < 0 ||
/// mapy < 0`. When `zero` is true the offending weights are cleared in `weight`
/// (the caller owns that Mat), which is the downgraded behaviour.
///
/// Must be called before the maps are clamped / merged, otherwise the -1 marker
/// is already gone.
std::size_t scanInvalidWeightMap(int camera, const cv::Mat& mapx, const cv::Mat& mapy,
                                 cv::Mat* weight, bool zero, InvalidWeightMapReport* report);

/// Count output pixels whose total weight is <= kWeightEpsilon (rendered black).
/// `weight_sum` is the per-pixel sum over all cameras (CV_32F, out geometry).
std::size_t countWeightHoles(const cv::Mat& weight_sum);

/// Human-readable summary used for both the hard error and the downgraded warn:
/// the global total, the per-camera breakdown and up to a few (x, y, w) samples.
std::string describeInvalidWeightMap(const InvalidWeightMapReport& report);

}  // namespace hikquad::live
