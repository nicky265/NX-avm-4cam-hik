#include "gpu_dynamic_seam.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/core/persistence.hpp>

#include "hikquad/live/dynamic_seam.hpp"

namespace hikquad::live::gpu {
namespace {

constexpr int kBandSlack = 4;
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

using Clock = std::chrono::steady_clock;

float msSince(const Clock::time_point& start) {
    return std::chrono::duration<float, std::milli>(Clock::now() - start).count();
}

bool cudaOk(cudaError_t status, const char* what, bool warn) {
    if (status == cudaSuccess) {
        return true;
    }
    if (warn) {
        (void)dynamicSeamWarnOnce(std::string(what) + " failed (" + cudaGetErrorName(status) +
                                  ": " + cudaGetErrorString(status) + ")");
    }
    (void)cudaGetLastError();
    return false;
}

/// Calibration problems must never be silent: the shared warn-once channel is
/// already spent by the adaptive_feather notice in most live runs, so the
/// fixed-norm / disparity fallbacks print on every start.
void warnCalibration(const std::string& message) {
    std::fprintf(stderr, "WARN dynamic_seam: %s\n", message.c_str());
}

/// Offline SEAM_PAIRS order: the pair list is only used to enumerate which two
/// cameras share a seam; the left/right role is detected from the weights.
std::vector<std::pair<int, int>> seamPairsFor(int camera_count) {
    if (camera_count == 4) {
        return {{1, 0}, {0, 3}, {3, 2}, {2, 1}};
    }
    if (camera_count == 2) {
        return {{1, 0}};
    }
    return {};
}

std::vector<cv::Mat> makeValidMasks(const std::vector<cv::Mat>& weights, int count) {
    std::vector<cv::Mat> masks(static_cast<std::size_t>(count));
    for (int camera = 0; camera < count; ++camera) {
        const cv::Mat& weight = weights[static_cast<std::size_t>(camera)];
        cv::Mat mask(weight.rows, weight.cols, CV_8U);
        for (int y = 0; y < weight.rows; ++y) {
            const float* src = weight.ptr<float>(y);
            std::uint8_t* dst = mask.ptr<std::uint8_t>(y);
            for (int x = 0; x < weight.cols; ++x) {
                dst[x] = src[x] > 0.0F ? 255U : 0U;
            }
        }
        masks[static_cast<std::size_t>(camera)] = std::move(mask);
    }
    return masks;
}

/// Fixed per-pair energy constants read from `seam_energy_norm.json`
/// (avm_pipeline/tools/dynenergy_calib.py). The pair order in the file is the
/// offline SEAM_PAIRS order; lookups match the unordered camera pair so the
/// runtime's left/right orientation swap cannot mix planes up.
struct SeamEnergyCalib {
    int a = -1;
    int b = -1;
    float color_lo = 0.0F;
    float color_hi = 255.0F;
    float grad_lo = 0.0F;
    float grad_hi = 128.0F;
};

bool parsePair(const std::string& text, int* a, int* b) {
    int first = -1;
    int second = -1;
    if (std::sscanf(text.c_str(), "%d-%d", &first, &second) != 2) {
        return false;
    }
    *a = first;
    *b = second;
    return true;
}

bool loadEnergyNorm(const std::string& path, int grid_div, int gw, int gh,
                    std::vector<SeamEnergyCalib>* calib) {
    cv::FileStorage fs(path, cv::FileStorage::READ);
    if (!fs.isOpened()) {
        warnCalibration("energy.norm_json cannot be opened: " + path);
        return false;
    }
    const int file_div = static_cast<int>(fs["grid"]["grid_div"]);
    const int file_gw = static_cast<int>(fs["grid"]["gw"]);
    const int file_gh = static_cast<int>(fs["grid"]["gh"]);
    if (file_div != grid_div || file_gw != gw || file_gh != gh) {
        warnCalibration("energy.norm_json grid " + std::to_string(file_div) + "x" +
                                  std::to_string(file_gw) + "x" + std::to_string(file_gh) +
                                  " does not match this run (" + std::to_string(grid_div) + "x" +
                                  std::to_string(gw) + "x" + std::to_string(gh) + ")");
        return false;
    }
    std::vector<float> color_lo;
    std::vector<float> color_hi;
    std::vector<float> grad_lo;
    std::vector<float> grad_hi;
    fs["color"]["lo"] >> color_lo;
    fs["color"]["hi"] >> color_hi;
    fs["grad"]["lo"] >> grad_lo;
    fs["grad"]["hi"] >> grad_hi;
    const cv::FileNode pairs = fs["pairs"];
    if (!pairs.isSeq() || color_lo.size() != pairs.size() || color_hi.size() != pairs.size() ||
        grad_lo.size() != pairs.size() || grad_hi.size() != pairs.size()) {
        warnCalibration("energy.norm_json is malformed (pairs/constant count mismatch)");
        return false;
    }
    calib->clear();
    std::size_t index = 0;
    for (auto it = pairs.begin(); it != pairs.end(); ++it, ++index) {
        SeamEnergyCalib entry;
        if (!parsePair((*it).string(), &entry.a, &entry.b)) {
            warnCalibration("energy.norm_json has an unparsable pair name");
            calib->clear();
            return false;
        }
        entry.color_lo = color_lo[index];
        entry.color_hi = color_hi[index];
        entry.grad_lo = grad_lo[index];
        entry.grad_hi = grad_hi[index];
        if (!std::isfinite(entry.color_lo) || !std::isfinite(entry.color_hi) ||
            !std::isfinite(entry.grad_lo) || !std::isfinite(entry.grad_hi) ||
            entry.color_hi <= entry.color_lo || entry.grad_hi <= entry.grad_lo) {
            warnCalibration("energy.norm_json has a degenerate normalisation range");
            calib->clear();
            return false;
        }
        calib->push_back(entry);
    }
    return !calib->empty();
}

/// Baked static disparity planes (`seam_disparity.bin`): 5x int32 header
/// (magic "SDSP", version, gw, gh, planes) + 2x float32 (sigma_d_px, threshold)
/// + `planes` uint8 planes of gw*gh values equal to round(Ed*255). The field is
/// rescaled from the baked sigma to the configured one here, once, so the
/// kernel only reads a float in [0,1).
bool loadDisparity(const std::string& path, int gw, int gh, int planes, float sigma_target,
                   std::vector<std::vector<float>>* out) {
    std::FILE* file = std::fopen(path.c_str(), "rb");
    if (file == nullptr) {
        warnCalibration("energy.disp_bin cannot be opened: " + path);
        return false;
    }
    std::int32_t header[5] = {};
    float tail[2] = {};
    const bool header_ok = std::fread(header, sizeof(header), 1, file) == 1;
    const bool tail_ok = std::fread(tail, sizeof(tail), 1, file) == 1;
    if (!header_ok || !tail_ok || std::memcmp(&header[0], "SDSP", 4) != 0 || header[1] != 1 ||
        header[2] != gw || header[3] != gh || header[4] != planes) {
        warnCalibration("energy.disp_bin header does not match this run");
        (void)std::fclose(file);
        return false;
    }
    const float baked_sigma = tail[0];
    float gain = 1.0F;
    if (sigma_target > 0.0F && baked_sigma > 0.0F && std::fabs(sigma_target - baked_sigma) > 1.0e-6F) {
        gain = (baked_sigma / sigma_target) * (baked_sigma / sigma_target);
    }
    const std::size_t cells = static_cast<std::size_t>(gw) * static_cast<std::size_t>(gh);
    std::vector<std::uint8_t> raw(cells);
    out->assign(static_cast<std::size_t>(planes), std::vector<float>(cells, 0.0F));
    for (int plane = 0; plane < planes; ++plane) {
        if (std::fread(raw.data(), 1, cells, file) != cells) {
            warnCalibration("energy.disp_bin is truncated");
            (void)std::fclose(file);
            out->clear();
            return false;
        }
        std::vector<float>& dst = (*out)[static_cast<std::size_t>(plane)];
        for (std::size_t i = 0; i < cells; ++i) {
            float ed = static_cast<float>(raw[i]) * (1.0F / 255.0F);
            if (gain != 1.0F) {
                ed = 1.0F - std::pow(1.0F - ed, gain);
            }
            dst[i] = ed;
        }
    }
    (void)std::fclose(file);
    std::fprintf(stderr,
                 "INFO dynamic_seam: static disparity field loaded planes=%d sigma_baked=%.1f "
                 "sigma_used=%.1f\n",
                 planes, static_cast<double>(baked_sigma), static_cast<double>(sigma_target));
    return true;
}

}  // namespace


DynamicSeamRuntime::DynamicSeamRuntime() = default;

DynamicSeamRuntime::~DynamicSeamRuntime() { shutdown(); }

bool DynamicSeamRuntime::init(const Params& params) {
    shutdown();
    params_ = params;
    cfg_ = params.config;
    if (!cfg_.enabled) {
        return false;
    }
    camera_count_ = params.camera_count;
    out_w_ = params.out_w;
    out_h_ = params.out_h;
    src_w_ = params.src_w;
    src_h_ = params.src_h;
    grid_div_ = cfg_.grid_div;
    const auto bail = [](const std::string& reason) {
        (void)dynamicSeamWarnOnce(reason + " -- dynamic seam stays off, static weights are used");
        return false;
    };
    if (camera_count_ < 2 || camera_count_ > kMaxCameras || out_w_ <= 0 || out_h_ <= 0 ||
        src_w_ <= 0 || src_h_ <= 0) {
        return bail("invalid engine geometry");
    }
    if (grid_div_ < 1 || grid_div_ > 16) {
        return bail("grid_div out of range");
    }
    if (static_cast<int>(params.static_weights.size()) < camera_count_ ||
        params.host_table == nullptr || params.device_table == nullptr) {
        return bail("static weights or camera table missing");
    }
    const std::vector<std::pair<int, int>> pairs = seamPairsFor(camera_count_);
    if (pairs.empty()) {
        return bail("dynamic seam supports 2 or 4 cameras");
    }
    gw_ = (out_w_ + grid_div_ - 1) / grid_div_;
    gh_ = (out_h_ + grid_div_ - 1) / grid_div_;
    rows_ = gh_;
    cols_ = gw_;
    seam_count_ = static_cast<int>(pairs.size());
    stability_.clear();
    stability_.resize(static_cast<std::size_t>(seam_count_));

    // Static base copies: the weight synthesis always restarts from these.
    static_host_.assign(static_cast<std::size_t>(camera_count_), cv::Mat());
    for (int camera = 0; camera < camera_count_; ++camera) {
        static_host_[static_cast<std::size_t>(camera)] =
            params.static_weights[static_cast<std::size_t>(camera)].clone();
        static_planes_[camera] = params_.host_table[camera].weight;
    }
    valid_masks_ = params.valid_masks.size() >= static_cast<std::size_t>(camera_count_)
                       ? std::vector<cv::Mat>(params.valid_masks.begin(),
                                              params.valid_masks.begin() + camera_count_)
                       : makeValidMasks(static_host_, camera_count_);
    for (int camera = 0; camera < camera_count_; ++camera) {
        const cv::Mat& mask = valid_masks_[static_cast<std::size_t>(camera)];
        if (mask.type() != CV_8U || mask.rows != out_h_ || mask.cols != out_w_) {
            return bail("map support masks do not match the output geometry");
        }
    }
    corridor_px_ = std::max(1, cfg_.corridor_px);
    corridor_cells_ = std::max(1, seamPxToCells(corridor_px_, grid_div_, false));

    // ---- offline energy calibration ----------------------------------------
    // Both files come from avm_pipeline/tools/dynenergy_calib.py and are fixed
    // for the run: the p5/p95 normalisation constants replace the per-frame
    // percentile (which made the cost landscape breathe from frame to frame)
    // and the disparity planes are the baked STATIC field, never a live match
    // (a live term measurably increased jitter without improving alignment).
    std::vector<SeamEnergyCalib> energy_calib;
    std::vector<std::vector<float>> disparity_planes;
    bool norm_loaded = false;
    bool disparity_loaded = false;
    if (cfg_.energy.use_fixed_norm) {
        if (cfg_.energy.norm_json.empty()) {
            (void)dynamicSeamWarnOnce(
                "stitch.dynamic_seam.energy.norm_json is not set: using the legacy per-frame "
                "energy scale (set it to <run>/seam_energy_norm.json)");
        } else {
            norm_loaded =
                loadEnergyNorm(cfg_.energy.norm_json, grid_div_, gw_, gh_, &energy_calib);
            if (norm_loaded) {
                std::fprintf(stderr,
                             "INFO dynamic_seam: fixed energy norm loaded pairs=%zu from %s\n",
                             energy_calib.size(), cfg_.energy.norm_json.c_str());
            }
        }
    }
    if (!cfg_.energy.disp_bin.empty()) {
        disparity_loaded = loadDisparity(cfg_.energy.disp_bin, gw_, gh_, seam_count_,
                                         static_cast<float>(cfg_.energy.sigma_d_px),
                                         &disparity_planes);
    }

    // ---- geometry: equal-weight locus and geometric support ----------------
    // The corridor is defined by the intersection of the two cameras' map
    // support (where both LUT coordinates land inside the source frame), NOT by
    // the baked hard cut: the baked feather band is only ~N px wide, while the
    // support is the real range the DP may move the seam through.
    const Clock::time_point geometry_begin = Clock::now();
    float support_build_ms = 0.0F;
    seams_.clear();
    for (const auto& pair : pairs) {
        Seam seam;
        seam.camera_a = pair.first;
        seam.camera_b = pair.second;
        seam.x_eq_full.assign(static_cast<std::size_t>(out_h_), kNaN);
        for (int y = 0; y < out_h_; ++y) {
            const float* wa = static_host_[static_cast<std::size_t>(seam.camera_a)].ptr<float>(y);
            const float* wb = static_host_[static_cast<std::size_t>(seam.camera_b)].ptr<float>(y);
            float best = std::numeric_limits<float>::infinity();
            int best_col = -1;
            for (int x = 0; x < out_w_; ++x) {
                if (wa[x] > 0.0F && wb[x] > 0.0F) {
                    const float diff = std::fabs(wa[x] - wb[x]);
                    if (diff < best) {
                        best = diff;
                        best_col = x;
                    }
                }
            }
            if (best_col >= 0) {
                seam.x_eq_full[static_cast<std::size_t>(y)] = static_cast<float>(best_col);
            }
        }
        seam.x_eq_grid.assign(static_cast<std::size_t>(rows_), kNaN);
        seam.band.assign(static_cast<std::size_t>(rows_) * cols_, 0);
        seam.support_lo.assign(static_cast<std::size_t>(rows_), -1);
        seam.support_hi.assign(static_cast<std::size_t>(rows_), -1);
        const Clock::time_point support_begin = Clock::now();
        int band_cells = 0;
        for (int r = 0; r < rows_; ++r) {
            const int oy = std::min(r * grid_div_ + grid_div_ / 2, out_h_ - 1);
            if (std::isfinite(seam.x_eq_full[static_cast<std::size_t>(oy)])) {
                seam.x_eq_grid[static_cast<std::size_t>(r)] =
                    seam.x_eq_full[static_cast<std::size_t>(oy)] / static_cast<float>(grid_div_);
            }
            // Without a baked seam column on this row there is nothing to
            // move: keep the row out of the DP (supports can overlap where the
            // static partition never produced a seam, e.g. a camera whose
            // weight is zero everywhere).
            if (!std::isfinite(seam.x_eq_grid[static_cast<std::size_t>(r)])) {
                continue;
            }
            const std::uint8_t* allow_a =
                valid_masks_[static_cast<std::size_t>(seam.camera_a)].ptr<std::uint8_t>(oy);
            const std::uint8_t* allow_b =
                valid_masks_[static_cast<std::size_t>(seam.camera_b)].ptr<std::uint8_t>(oy);
            for (int c = 0; c < cols_; ++c) {
                const int ox = std::min(c * grid_div_ + grid_div_ / 2, out_w_ - 1);
                if (allow_a[ox] != 0 && allow_b[ox] != 0) {
                    seam.band[static_cast<std::size_t>(r) * cols_ + c] = 1;
                    if (seam.support_lo[static_cast<std::size_t>(r)] < 0) {
                        seam.support_lo[static_cast<std::size_t>(r)] = c;
                    }
                    seam.support_hi[static_cast<std::size_t>(r)] = c;
                    ++band_cells;
                }
            }
        }
        support_build_ms += msSince(support_begin);
        // Orientation: the left camera must own the higher weight left of x_eq.
        for (int y = 0; y < out_h_; ++y) {
            const float xeq = seam.x_eq_full[static_cast<std::size_t>(y)];
            if (!std::isfinite(xeq)) {
                continue;
            }
            const int probe = std::max(0, static_cast<int>(xeq) - 4);
            const float wa = static_host_[static_cast<std::size_t>(seam.camera_a)]
                                 .ptr<float>(y)[probe];
            const float wb = static_host_[static_cast<std::size_t>(seam.camera_b)]
                                 .ptr<float>(y)[probe];
            if (wa < wb) {
                std::swap(seam.camera_a, seam.camera_b);
            }
            break;
        }
        // Fixed per-pair energy constants (matched on the unordered camera
        // pair, so the orientation swap above cannot pick the wrong entry).
        seam.norm_on = 0;
        if (norm_loaded) {
            for (const SeamEnergyCalib& entry : energy_calib) {
                const bool same = (entry.a == seam.camera_a && entry.b == seam.camera_b) ||
                                  (entry.a == seam.camera_b && entry.b == seam.camera_a);
                if (same) {
                    seam.color_lo = entry.color_lo;
                    seam.color_hi = entry.color_hi;
                    seam.grad_lo = entry.grad_lo;
                    seam.grad_hi = entry.grad_hi;
                    seam.norm_on = 1;
                    break;
                }
            }
            if (seam.norm_on == 0) {
                warnCalibration("energy.norm_json has no constants for seam " +
                                          std::to_string(seam.camera_a) + "|" +
                                          std::to_string(seam.camera_b) +
                                          " -- falling back to the legacy scale");
            }
        }
        seam.disparity_plane = -1;
        if (disparity_loaded) {
            for (int plane = 0; plane < seam_count_; ++plane) {
                const auto& pair = pairs[static_cast<std::size_t>(plane)];
                if ((pair.first == seam.camera_a && pair.second == seam.camera_b) ||
                    (pair.first == seam.camera_b && pair.second == seam.camera_a)) {
                    seam.disparity_plane = plane;
                    break;
                }
            }
        }
        seam.previous_full.assign(static_cast<std::size_t>(out_h_), kNaN);
        seam.applied_lo.assign(static_cast<std::size_t>(out_h_), -1);
        seam.applied_hi.assign(static_cast<std::size_t>(out_h_), -1);
        // Baked seam geometry, fixed for the run: the cam_a 0.5 crossing (the
        // column the static pipeline hard-cut) and the first/last column of the
        // baked blend. Both are needed because the baked feather is a 16 px
        // ramp, not a one-pixel cut, and the residue detector must find the
        // whole ramp, not just its centre.
        seam.baked_cut_lo.assign(static_cast<std::size_t>(out_h_), -1);
        seam.baked_cut_hi.assign(static_cast<std::size_t>(out_h_), -1);
        seam.baked_trans_lo.assign(static_cast<std::size_t>(out_h_), -1);
        seam.baked_trans_hi.assign(static_cast<std::size_t>(out_h_), -1);
        {
            const cv::Mat& base_left = static_host_[static_cast<std::size_t>(seam.camera_a)];
            const cv::Mat& base_right = static_host_[static_cast<std::size_t>(seam.camera_b)];
            int cut_rows = 0;
            int trans_rows = 0;
            for (int y = 0; y < out_h_; ++y) {
                const float* a = base_left.ptr<float>(y);
                const float* b = base_right.ptr<float>(y);
                int cut_lo = -1;
                int cut_hi = -1;
                int trans_lo = -1;
                int trans_hi = -1;
                for (int x = 1; x < out_w_; ++x) {
                    if (a[x - 1] >= 0.5F && a[x] < 0.5F) {
                        if (cut_lo < 0) {
                            cut_lo = x;
                        }
                        cut_hi = x;
                    }
                    const bool blended =
                        a[x] > 1e-3F && a[x] < 0.999F && b[x] > 1e-3F && b[x] < 0.999F;
                    const bool hard_step = std::fabs(a[x] - a[x - 1]) > 0.5F &&
                                           b[x] > 1e-3F && b[x - 1] > 1e-3F;
                    if (blended || hard_step) {
                        if (trans_lo < 0) {
                            trans_lo = x;
                        }
                        trans_hi = x;
                    }
                }
                seam.baked_cut_lo[static_cast<std::size_t>(y)] = cut_lo;
                seam.baked_cut_hi[static_cast<std::size_t>(y)] = cut_hi;
                seam.baked_trans_lo[static_cast<std::size_t>(y)] = trans_lo;
                seam.baked_trans_hi[static_cast<std::size_t>(y)] = trans_hi;
                cut_rows += cut_lo >= 0 ? 1 : 0;
                trans_rows += trans_lo >= 0 ? 1 : 0;
            }
            std::fprintf(stderr,
                         "INFO dynamic_seam: baked cut seam %d cameras %d|%d cut_rows=%d "
                         "trans_rows=%d\n",
                         static_cast<int>(seams_.size()), seam.camera_a, seam.camera_b,
                         cut_rows, trans_rows);
        }
        seam.row_lo.assign(static_cast<std::size_t>(rows_), -1);
        seam.row_hi.assign(static_cast<std::size_t>(rows_), -1);
        computeSeamRowBounds(seam.band.data(), seam.x_eq_grid.data(), rows_, cols_,
                             cfg_.feather_px, corridor_px_, grid_div_, &seam.row_lo,
                             &seam.row_hi, &seam.pinned_rows, &seam.empty_rows);
        {
            int finite_rows = 0;
            for (float value : seam.x_eq_full) {
                finite_rows += std::isfinite(value) ? 1 : 0;
            }
            // Support width distribution over the rows that have shared
            // support: the offline report quotes p5/p50/p95 per seam.
            std::vector<int> widths;
            widths.reserve(static_cast<std::size_t>(rows_));
            int lo_min = out_w_;
            int lo_max = -1;
            int hi_min = out_w_;
            int hi_max = -1;
            int window_cells = 0;
            int support_rows = 0;
            for (int r = 0; r < rows_; ++r) {
                const int lo = seam.support_lo[static_cast<std::size_t>(r)];
                const int hi = seam.support_hi[static_cast<std::size_t>(r)];
                if (lo < 0) {
                    continue;
                }
                ++support_rows;
                widths.push_back(hi - lo + 1);
                lo_min = std::min(lo_min, lo);
                lo_max = std::max(lo_max, lo);
                hi_min = std::min(hi_min, hi);
                hi_max = std::max(hi_max, hi);
                if (seam.row_lo[static_cast<std::size_t>(r)] >= 0) {
                    window_cells += seam.row_hi[static_cast<std::size_t>(r)] -
                                    seam.row_lo[static_cast<std::size_t>(r)] + 1;
                }
            }
            const auto percentile = [](const std::vector<int>& sorted, double q) {
                if (sorted.empty()) {
                    return 0;
                }
                std::size_t index = static_cast<std::size_t>(
                    std::llround(q * static_cast<double>(sorted.size() - 1)));
                index = std::min(index, sorted.size() - 1);
                return sorted[index];
            };
            std::vector<int> sorted = widths;
            std::sort(sorted.begin(), sorted.end());
            const int window_min = support_rows > 0 ? window_cells / support_rows : 0;
            std::fprintf(stderr,
                         "INFO dynamic_seam: seam %d cameras %d|%d grid=%dx%d band_cells=%d "
                         "x_eq_rows=%d support_rows=%d support_lo=%d..%d support_hi=%d..%d "
                         "support_px[lo,hi]=[%d,%d] width_cells_p5/p50/p95=%d/%d/%d "
                         "width_px_p50=%d corridor_cells=%d window_cells_mean=%d pinned_rows=%d "
                         "empty_rows=%d support_build_ms=%.2f\n",
                         static_cast<int>(seams_.size()), pair.first, pair.second, cols_, rows_,
                         band_cells, finite_rows, support_rows, lo_min, lo_max, hi_min, hi_max,
                         lo_min * grid_div_, (hi_max + 1) * grid_div_ - 1,
                         percentile(sorted, 0.05), percentile(sorted, 0.50),
                         percentile(sorted, 0.95),
                         percentile(sorted, 0.50) * grid_div_, corridor_cells_,
                         window_min, seam.pinned_rows, seam.empty_rows, support_build_ms);
        }
        seams_.push_back(std::move(seam));
    }

    std::fprintf(stderr,
                 "INFO dynamic_seam: init support_build_ms=%.2f geometry_ms=%.2f "
                 "corridor_cells=%d corridor_px=%d grid_div=%d feather_px=%d\n",
                 support_build_ms, msSince(geometry_begin), corridor_cells_, corridor_px_,
                 grid_div_, cfg_.feather_px);

    // ---- device buffers -----------------------------------------------------
    const std::size_t cells = static_cast<std::size_t>(rows_) * cols_;
    if (!cudaOk(cudaMalloc(reinterpret_cast<void**>(&d_gray_),
                           sizeof(float) * cells * static_cast<std::size_t>(camera_count_)),
                "cudaMalloc(seam gray)", true)) {
        releaseDevice();
        return false;
    }
    if (!cudaOk(cudaMalloc(reinterpret_cast<void**>(&d_box_rows_), sizeof(float) * cells),
                "cudaMalloc(seam box rows)", true) ||
        !cudaOk(cudaMalloc(reinterpret_cast<void**>(&d_box_),
                           sizeof(float) * cells * static_cast<std::size_t>(camera_count_)),
                "cudaMalloc(seam box)", true)) {
        releaseDevice();
        return false;
    }
    for (Seam& seam : seams_) {
        if (!cudaOk(cudaMalloc(reinterpret_cast<void**>(&seam.d_energy),
                               sizeof(float) * cells),
                    "cudaMalloc(seam energy)", true) ||
            !cudaOk(cudaMalloc(reinterpret_cast<void**>(&seam.d_band),
                               sizeof(std::uint8_t) * cells),
                    "cudaMalloc(seam band)", true) ||
            !cudaOk(cudaMalloc(reinterpret_cast<void**>(&seam.d_x_eq),
                               sizeof(float) * static_cast<std::size_t>(rows_)),
                    "cudaMalloc(seam x_eq)", true) ||
            !cudaOk(cudaMalloc(reinterpret_cast<void**>(&seam.d_path),
                               sizeof(float) * static_cast<std::size_t>(rows_)),
                    "cudaMalloc(seam path)", true) ||
            !cudaOk(cudaMalloc(reinterpret_cast<void**>(&seam.d_back),
                               sizeof(std::int8_t) * cells),
                    "cudaMalloc(seam back)", true) ||
            !cudaOk(cudaMalloc(reinterpret_cast<void**>(&seam.d_parent),
                               sizeof(int) * static_cast<std::size_t>(rows_)),
                    "cudaMalloc(seam parent)", true) ||
            !cudaOk(cudaMalloc(reinterpret_cast<void**>(&seam.d_row_lo),
                               sizeof(int) * static_cast<std::size_t>(rows_)),
                    "cudaMalloc(seam row_lo)", true) ||
            !cudaOk(cudaMalloc(reinterpret_cast<void**>(&seam.d_row_hi),
                               sizeof(int) * static_cast<std::size_t>(rows_)),
                    "cudaMalloc(seam row_hi)", true)) {
            releaseDevice();
            return false;
        }
        // Baked static disparity plane for this pair (null when no calibration
        // is loaded: the energy kernel then skips the term).
        if (seam.disparity_plane >= 0 &&
            seam.disparity_plane < static_cast<int>(disparity_planes.size())) {
            if (!cudaOk(cudaMalloc(reinterpret_cast<void**>(&seam.d_disp),
                                   sizeof(float) * cells),
                        "cudaMalloc(seam disparity)", true) ||
                !cudaOk(cudaMemcpy(seam.d_disp,
                                   disparity_planes[static_cast<std::size_t>(seam.disparity_plane)]
                                       .data(),
                                   sizeof(float) * cells, cudaMemcpyHostToDevice),
                        "cudaMemcpy(seam disparity)", true)) {
                releaseDevice();
                return false;
            }
        }
        // Temporal prior reference: seeded with the baked locus, rewritten with
        // the filtered path of every applied frame.
        if (!cudaOk(cudaMalloc(reinterpret_cast<void**>(&seam.d_prev),
                               sizeof(float) * static_cast<std::size_t>(rows_)),
                    "cudaMalloc(seam previous path)", true) ||
            !cudaOk(cudaMemcpy(seam.d_prev, seam.x_eq_grid.data(),
                               sizeof(float) * static_cast<std::size_t>(rows_),
                               cudaMemcpyHostToDevice),
                    "cudaMemcpy(seam previous path)", true)) {
            releaseDevice();
            return false;
        }
        if (cfg_.stability.enabled) {
            seam.applied_grid.assign(static_cast<std::size_t>(rows_), kNaN);
            seam.cost_solved.assign(static_cast<std::size_t>(rows_), kNaN);
            seam.cost_anchor.assign(static_cast<std::size_t>(rows_), kNaN);
            stability_[static_cast<std::size_t>(&seam - seams_.data())].reset(rows_,
                                                                             seam.x_eq_grid);
            if (!cudaOk(cudaMalloc(reinterpret_cast<void**>(&seam.d_anchor),
                                   sizeof(float) * static_cast<std::size_t>(rows_)),
                        "cudaMalloc(seam anchor)", true) ||
                !cudaOk(cudaMalloc(reinterpret_cast<void**>(&seam.d_cost_solved),
                                   sizeof(float) * static_cast<std::size_t>(rows_)),
                        "cudaMalloc(seam cost solved)", true) ||
                !cudaOk(cudaMalloc(reinterpret_cast<void**>(&seam.d_cost_anchor),
                                   sizeof(float) * static_cast<std::size_t>(rows_)),
                        "cudaMalloc(seam cost anchor)", true) ||
                !cudaOk(cudaMemcpy(seam.d_anchor, seam.x_eq_grid.data(),
                                   sizeof(float) * static_cast<std::size_t>(rows_),
                                   cudaMemcpyHostToDevice),
                        "cudaMemcpy(seam anchor)", true)) {
                releaseDevice();
                return false;
            }
        }
        // Band and x_eq never change after init; the per-row search window was
        // derived above so the DP only walks ~corridor cells per row.
        if (!cudaOk(cudaMemcpy(seam.d_band, seam.band.data(), sizeof(std::uint8_t) * cells,
                               cudaMemcpyHostToDevice),
                    "cudaMemcpy(seam band)", true) ||
            !cudaOk(cudaMemcpy(seam.d_x_eq, seam.x_eq_grid.data(),
                               sizeof(float) * static_cast<std::size_t>(rows_),
                               cudaMemcpyHostToDevice),
                    "cudaMemcpy(seam x_eq)", true) ||
            !cudaOk(cudaMemcpy(seam.d_row_lo, seam.row_lo.data(),
                               sizeof(int) * static_cast<std::size_t>(rows_),
                               cudaMemcpyHostToDevice),
                    "cudaMemcpy(seam row low)", true) ||
            !cudaOk(cudaMemcpy(seam.d_row_hi, seam.row_hi.data(),
                               sizeof(int) * static_cast<std::size_t>(rows_),
                               cudaMemcpyHostToDevice),
                    "cudaMemcpy(seam row high)", true)) {
            releaseDevice();
            return false;
        }
    }

    h_path_.assign(static_cast<std::size_t>(seam_count_) * rows_, kNaN);
    if (!cudaOk(cudaHostAlloc(reinterpret_cast<void**>(&h_path_ptr_),
                              sizeof(float) * h_path_.size(), cudaHostAllocDefault),
                "cudaHostAlloc(seam path)", true)) {
        releaseDevice();
        return false;
    }

    // ---- double-buffered weight planes + pinned staging strip ---------------
    scratch_.clear();
    for (int camera = 0; camera < camera_count_; ++camera) {
        scratch_.push_back(static_host_[static_cast<std::size_t>(camera)].clone());
    }
    const std::size_t plane_bytes =
        sizeof(float) * static_cast<std::size_t>(out_w_) * static_cast<std::size_t>(out_h_);
    for (int i = 0; i < 2 * camera_count_; ++i) {
        if (!cudaOk(cudaMalloc(reinterpret_cast<void**>(&d_planes_[i]), plane_bytes),
                    "cudaMalloc(seam weight plane)", true)) {
            releaseDevice();
            return false;
        }
    }
    // One upload covers a single seam's whole band: the per-row path range is
    // bounded by 2*corridor plus the row-to-row drift of the band centre, so
    // size the strip with an extra margin and let the ring wrap (with a
    // stream sync) in the unlikely case a band is wider than this.
    const int slack_px = std::max(0, cfg_.feather_px / 2 + kBandSlack);
    staging_cols_ = std::min(
        out_w_, 2 * cfg_.corridor_px + 2 * slack_px + 64);
    staging_row_bytes_ = sizeof(float) * static_cast<std::size_t>(staging_cols_);
    staging_bytes_ = staging_row_bytes_ * static_cast<std::size_t>(out_h_);
    // One slot per queued copy; the common case is one chunk per (seam, camera)
    // per frame, i.e. 2 * seam_count slots, and the ring wrap is guarded.
    upload_slots_ = std::max(2, 2 * seam_count_);
    if (!cudaOk(cudaHostAlloc(reinterpret_cast<void**>(&staging_),
                              staging_bytes_ * static_cast<std::size_t>(upload_slots_),
                              cudaHostAllocDefault),
                "cudaHostAlloc(seam staging)", true)) {
        releaseDevice();
        return false;
    }

    // ---- stream + events ----------------------------------------------------
    if (!cudaOk(cudaStreamCreateWithFlags(&seam_stream_, cudaStreamNonBlocking),
                "cudaStreamCreate(seam)", true)) {
        releaseDevice();
        return false;
    }
    if (!cudaOk(cudaEventCreateWithFlags(&ev_images_, cudaEventDisableTiming),
                "cudaEventCreate(seam)", true)) {
        releaseDevice();
        return false;
    }
    for (cudaEvent_t& event : ev_stage_) {
        if (!cudaOk(cudaEventCreate(&event), "cudaEventCreate(seam stage)", true)) {
            releaseDevice();
            return false;
        }
    }
    if (!cudaOk(cudaEventCreate(&ev_copy_begin_), "cudaEventCreate(seam copy)", true) ||
        !cudaOk(cudaEventCreate(&ev_copy_end_), "cudaEventCreate(seam copy)", true)) {
        releaseDevice();
        return false;
    }
    events_ready_ = true;

    // Both buffers start as the static weights (a solve on frame N populates
    // the other buffer before it becomes visible).
    for (int i = 0; i < 2 * camera_count_; ++i) {
        const cv::Mat& base = static_host_[static_cast<std::size_t>(i % camera_count_)];
        if (!cudaOk(cudaMemcpy2DAsync(d_planes_[i],
                                      sizeof(float) * static_cast<std::size_t>(out_w_),
                                      base.ptr<float>(0),
                                      sizeof(float) * static_cast<std::size_t>(base.cols),
                                      sizeof(float) * static_cast<std::size_t>(out_w_),
                                      static_cast<std::size_t>(out_h_), cudaMemcpyHostToDevice,
                                      seam_stream_),
                    "cudaMemcpy2DAsync(static seam plane)", true)) {
            releaseDevice();
            return false;
        }
    }
    if (!cudaOk(cudaStreamSynchronize(seam_stream_), "cudaStreamSynchronize(seam init)", true)) {
        releaseDevice();
        return false;
    }

    if (const char* trace_path = std::getenv("HIKQUAD_SEAM_TRACE");
        trace_path != nullptr && trace_path[0] != '\0') {
        trace_file_ = std::fopen(trace_path, "w");
        if (trace_file_ != nullptr) {
            std::fprintf(trace_file_, "frame,seam,row,x_grid,x_full\n");
            std::fflush(trace_file_);
            std::fprintf(stderr, "INFO dynamic_seam: path trace -> %s\n", trace_path);
        } else {
            std::fprintf(stderr, "WARN dynamic_seam: cannot open trace file %s\n", trace_path);
        }
    }
    ready_ = true;
    failed_ = false;
    pending_ = false;
    buf_ = 0;
    applied_buffer_ = -1;
    solved_frames_ = 0;
    applied_frames_ = 0;
    fallback_count_ = 0;
    timers_ = SeamStageTimers{};
    filtered_.clear();
    return true;
}

void DynamicSeamRuntime::shutdown() {
    if (trace_file_ != nullptr) {
        std::fclose(trace_file_);
        trace_file_ = nullptr;
    }
    if (seam_stream_ != nullptr) {
        (void)cudaStreamSynchronize(seam_stream_);
    }
    restoreStaticWeights(0);
    if (seam_stream_ != nullptr) {
        (void)cudaStreamSynchronize(0);
    }
    if (events_ready_) {
        (void)cudaEventDestroy(ev_images_);
        for (cudaEvent_t& event : ev_stage_) {
            (void)cudaEventDestroy(event);
        }
        (void)cudaEventDestroy(ev_copy_begin_);
        (void)cudaEventDestroy(ev_copy_end_);
        events_ready_ = false;
    }
    ev_images_ = nullptr;
    ev_copy_begin_ = nullptr;
    ev_copy_end_ = nullptr;
    for (cudaEvent_t& event : ev_stage_) {
        event = nullptr;
    }
    if (seam_stream_ != nullptr) {
        (void)cudaStreamDestroy(seam_stream_);
        seam_stream_ = nullptr;
    }
    releaseDevice();
    ready_ = false;
    pending_ = false;
    failed_ = false;
    applied_buffer_ = -1;
    have_weights_ = false;
}

void DynamicSeamRuntime::releaseDevice() {
    for (int i = 0; i < 2 * camera_count_; ++i) {
        if (d_planes_[i] != nullptr) {
            (void)cudaFree(d_planes_[i]);
            d_planes_[i] = nullptr;
        }
    }
    if (staging_ != nullptr) {
        (void)cudaFreeHost(staging_);
        staging_ = nullptr;
    }
    if (d_gray_ != nullptr) {
        (void)cudaFree(d_gray_);
        d_gray_ = nullptr;
    }
    for (Seam& seam : seams_) {
        if (seam.d_energy != nullptr) {
            (void)cudaFree(seam.d_energy);
        }
        if (seam.d_band != nullptr) {
            (void)cudaFree(seam.d_band);
        }
        if (seam.d_x_eq != nullptr) {
            (void)cudaFree(seam.d_x_eq);
        }
        if (seam.d_path != nullptr) {
            (void)cudaFree(seam.d_path);
        }
        if (seam.d_back != nullptr) {
            (void)cudaFree(seam.d_back);
        }
        if (seam.d_parent != nullptr) {
            (void)cudaFree(seam.d_parent);
        }
        if (seam.d_row_lo != nullptr) {
            (void)cudaFree(seam.d_row_lo);
        }
        if (seam.d_row_hi != nullptr) {
            (void)cudaFree(seam.d_row_hi);
        }
        if (seam.d_disp != nullptr) {
            (void)cudaFree(seam.d_disp);
        }
        if (seam.d_prev != nullptr) {
            (void)cudaFree(seam.d_prev);
        }
        if (seam.d_anchor != nullptr) {
            (void)cudaFree(seam.d_anchor);
        }
        if (seam.d_cost_solved != nullptr) {
            (void)cudaFree(seam.d_cost_solved);
        }
        if (seam.d_cost_anchor != nullptr) {
            (void)cudaFree(seam.d_cost_anchor);
        }
        seam.d_energy = nullptr;
        seam.d_band = nullptr;
        seam.d_x_eq = nullptr;
        seam.d_path = nullptr;
        seam.d_back = nullptr;
        seam.d_parent = nullptr;
        seam.d_row_lo = nullptr;
        seam.d_row_hi = nullptr;
        seam.d_disp = nullptr;
        seam.d_prev = nullptr;
        seam.d_anchor = nullptr;
        seam.d_cost_solved = nullptr;
        seam.d_cost_anchor = nullptr;
    }
    if (d_box_ != nullptr) {
        (void)cudaFree(d_box_);
        d_box_ = nullptr;
    }
    if (d_box_rows_ != nullptr) {
        (void)cudaFree(d_box_rows_);
        d_box_rows_ = nullptr;
    }
    if (h_path_ptr_ != nullptr) {
        (void)cudaFreeHost(h_path_ptr_);
        h_path_ptr_ = nullptr;
    }
    h_path_.clear();
    scratch_.clear();
    static_host_.clear();
    valid_masks_.clear();
    for (float*& plane : static_planes_) {
        plane = nullptr;
    }
}

void DynamicSeamRuntime::restoreStaticWeights(cudaStream_t stream) {
    if (params_.host_table == nullptr || params_.device_table == nullptr) {
        return;
    }
    for (int camera = 0; camera < camera_count_; ++camera) {
        if (static_planes_[camera] != nullptr) {
            params_.host_table[camera].weight = static_planes_[camera];
        }
    }
    const std::size_t bytes = sizeof(CameraBuffers) * static_cast<std::size_t>(camera_count_);
    if (stream != nullptr) {
        (void)cudaMemcpyAsync(params_.device_table, params_.host_table, bytes,
                              cudaMemcpyHostToDevice, stream);
    } else {
        (void)cudaMemcpy(params_.device_table, params_.host_table, bytes,
                         cudaMemcpyHostToDevice);
    }
    applied_buffer_ = -1;
    have_weights_ = false;
}

bool DynamicSeamRuntime::fail(const char* what, cudaStream_t compute) {
    if (failed_) {
        return false;
    }
    failed_ = true;
    ready_ = false;
    pending_ = false;
    ++fallback_count_;
    restoreStaticWeights(compute);
    (void)dynamicSeamWarnOnce(std::string(what) + " -- falling back to static weights");
    return false;
}

bool DynamicSeamRuntime::beginFrame(cudaStream_t compute) {
    if (!ready_) {
        return false;
    }
    if (!pending_) {
        return true;
    }
    const Clock::time_point wait_begin = Clock::now();
    const cudaError_t status = cudaEventSynchronize(ev_stage_[4]);
    timers_.wait_ms = msSince(wait_begin);
    if (status != cudaSuccess) {
        return fail("CUDA seam solve failed", compute);
    }
    float downsample = 0.0F;
    float energy = 0.0F;
    float dp = 0.0F;
    (void)cudaEventElapsedTime(&downsample, ev_stage_[0], ev_stage_[1]);
    (void)cudaEventElapsedTime(&energy, ev_stage_[1], ev_stage_[2]);
    (void)cudaEventElapsedTime(&dp, ev_stage_[2], ev_stage_[3]);
    timers_.downsample_ms = downsample;
    timers_.energy_ms = energy;
    timers_.dp_ms = dp;
    pending_ = false;
    return apply(compute);
}

void DynamicSeamRuntime::afterImages(int frame_index, cudaStream_t compute,
                                     const cudaEvent_t* image_ready) {
    if (!ready_ || pending_ || image_ready == nullptr) {
        return;
    }
    if (cfg_.interval_frames > 1 && frame_index % cfg_.interval_frames != 0) {
        return;
    }
    (void)cudaGetLastError();
    if (!cudaOk(cudaEventRecord(ev_stage_[0], seam_stream_), "cudaEventRecord(seam start)",
                true)) {
        (void)fail("cannot start seam solve", compute);
        return;
    }
    for (int camera = 0; camera < camera_count_; ++camera) {
        if (!cudaOk(cudaStreamWaitEvent(seam_stream_, image_ready[camera], 0),
                    "cudaStreamWaitEvent(seam)", true)) {
            (void)fail("cannot order seam solve behind the camera uploads", compute);
            return;
        }
    }
    (void)cudaEventRecord(ev_images_, seam_stream_);

    const bool use_texture = params_.host_table[0].texture != 0;
    const std::size_t cells = static_cast<std::size_t>(rows_) * cols_;
    if (!cudaOk(launchSeamGray(params_.device_table, camera_count_, out_w_, out_h_, src_w_, src_h_,
                               grid_div_, gw_, gh_, d_gray_, use_texture, seam_stream_),
                "seam gray kernel", true)) {
        (void)fail("seam downsample kernel failed", compute);
        return;
    }
    // Sepaable 5x5 (17 px) box means per camera: the step-matched colour term
    // samples a box `step_shift_cells` left of the candidate column for camera
    // a and as many right of it for camera b.
    for (int camera = 0; camera < camera_count_; ++camera) {
        const float* gray_camera = d_gray_ + static_cast<std::size_t>(camera) * cells;
        if (!cudaOk(launchSeamBox(gray_camera, gw_, gh_, d_box_rows_,
                                  d_box_ + static_cast<std::size_t>(camera) * cells,
                                  seam_stream_),
                    "seam box kernel", true)) {
            (void)fail("seam box kernel failed", compute);
            return;
        }
    }
    (void)cudaEventRecord(ev_stage_[1], seam_stream_);

    double weight_sum = cfg_.energy.w_color + cfg_.energy.w_grad + cfg_.energy.w_disparity;
    if (!(weight_sum > 0.0)) {
        weight_sum = 1.0;
    }
    const float inv_scale = static_cast<float>(1.0 / weight_sum);
    for (int k = 0; k < seam_count_; ++k) {
        Seam& seam = seams_[static_cast<std::size_t>(k)];
        const float* gray_a = d_gray_ + static_cast<std::size_t>(seam.camera_a) * cells;
        const float* gray_b = d_gray_ + static_cast<std::size_t>(seam.camera_b) * cells;
        const float* box_a = d_box_ + static_cast<std::size_t>(seam.camera_a) * cells;
        const float* box_b = d_box_ + static_cast<std::size_t>(seam.camera_b) * cells;
        SeamEnergyArgs args;
        args.w_color = static_cast<float>(cfg_.energy.w_color);
        args.w_grad = static_cast<float>(cfg_.energy.w_grad);
        args.w_disp = static_cast<float>(cfg_.energy.w_disparity);
        args.inv_scale = inv_scale;
        args.color_lo = seam.color_lo;
        args.color_hi = seam.color_hi;
        args.grad_lo = seam.grad_lo;
        args.grad_hi = seam.grad_hi;
        args.norm_on = seam.norm_on;
        args.step_shift = cfg_.energy.step_shift_cells;
        if (!cudaOk(launchSeamEnergy(box_a, box_b, gray_a, gray_b, seam.d_disp, gw_, gh_, args,
                                     seam.d_energy, seam_stream_),
                    "seam energy kernel", true)) {
            (void)fail("seam energy kernel failed", compute);
            return;
        }
    }
    (void)cudaEventRecord(ev_stage_[2], seam_stream_);

    for (int k = 0; k < seam_count_; ++k) {
        Seam& seam = seams_[static_cast<std::size_t>(k)];
        const std::size_t path_bytes = sizeof(float) * static_cast<std::size_t>(rows_);
        // All bits set = NaN: rows the DP leaves untouched stay missing.
        if (!cudaOk(cudaMemsetAsync(seam.d_path, 0xFF, path_bytes, seam_stream_),
                    "cudaMemsetAsync(seam path)", true)) {
            (void)fail("seam path reset failed", compute);
            return;
        }
        const bool stability_on = cfg_.stability.enabled;
        if (!cudaOk(launchSeamDp(seam.d_energy, seam.d_band, seam.d_x_eq, seam.d_row_lo,
                                 seam.d_row_hi, rows_, cols_, static_cast<float>(cfg_.lambda),
                                 static_cast<float>(cfg_.kappa), corridor_cells_, seam.d_prev,
                                 static_cast<float>(cfg_.lambda_t),
                                 stability_on ? seam.d_anchor : nullptr,
                                 stability_on ? static_cast<float>(cfg_.stability.anchor_lambda)
                                              : 0.0F,
                                 seam.d_path, seam.d_back, seam.d_parent, seam_stream_),
                    "seam DP kernel", true)) {
            (void)fail("seam DP kernel failed", compute);
            return;
        }
        if (stability_on) {
            // Per-row data energy at the freshly solved path and at the current
            // anchor; the dead-band test compares the sums on the host.
            if (!cudaOk(launchSeamPathCost(seam.d_energy, seam.d_band, rows_, cols_, seam.d_path,
                                           seam.d_anchor, seam.d_cost_solved,
                                           seam.d_cost_anchor, seam_stream_),
                        "seam path cost kernel", true)) {
                (void)fail("seam path cost kernel failed", compute);
                return;
            }
        }
        if (!cudaOk(cudaMemcpyAsync(h_path_ptr_ + static_cast<std::size_t>(k) * rows_,
                                    seam.d_path, path_bytes, cudaMemcpyDeviceToHost,
                                    seam_stream_),
                    "cudaMemcpyAsync(seam path)", true)) {
            (void)fail("seam path read-back failed", compute);
            return;
        }
    }
    (void)cudaEventRecord(ev_stage_[3], seam_stream_);
    (void)cudaEventRecord(ev_stage_[4], seam_stream_);
    ++solved_frames_;
    pending_ = true;

    if (cfg_.delay_frames <= 0) {
        // Synchronous mode: the caller gets frame N's seams for frame N.
        const Clock::time_point wait_begin = Clock::now();
        if (!cudaOk(cudaEventSynchronize(ev_stage_[4]), "cudaEventSynchronize(seam solve)",
                    true)) {
            (void)fail("seam solve failed", compute);
            return;
        }
        timers_.wait_ms = msSince(wait_begin);
        float downsample = 0.0F;
        float energy = 0.0F;
        float dp = 0.0F;
        (void)cudaEventElapsedTime(&downsample, ev_stage_[0], ev_stage_[1]);
        (void)cudaEventElapsedTime(&energy, ev_stage_[1], ev_stage_[2]);
        (void)cudaEventElapsedTime(&dp, ev_stage_[2], ev_stage_[3]);
        timers_.downsample_ms = downsample;
        timers_.energy_ms = energy;
        timers_.dp_ms = dp;
        pending_ = false;
        (void)apply(compute);
    }
}

bool DynamicSeamRuntime::apply(cudaStream_t compute) {
    // Drain the previous frame's band uploads before the staging slots are
    // overwritten. The copies precede the blend kernels of their own frame on
    // the compute stream, so this is normally a no-op; it is what keeps the
    // slot ring safe when the host runs ahead of the GPU.
    if (staging_in_use_) {
        if (events_ready_) {
            float upload = 0.0F;
            if (cudaEventSynchronize(ev_copy_end_) == cudaSuccess &&
                cudaEventElapsedTime(&upload, ev_copy_begin_, ev_copy_end_) == cudaSuccess) {
                timers_.upload_ms = upload;
            }
        }
        staging_in_use_ = false;
        copy_events_pending_ = false;
    }
    const Clock::time_point smooth_begin = Clock::now();
    std::vector<std::vector<float>> path_full(static_cast<std::size_t>(seam_count_));
    filtered_.assign(static_cast<std::size_t>(seam_count_), SeamPath{});
    for (int k = 0; k < seam_count_; ++k) {
        Seam& seam = seams_[static_cast<std::size_t>(k)];
        const float* raw = h_path_ptr_ + static_cast<std::size_t>(k) * rows_;
        SeamPath filtered;
        filterSeamPath(raw, rows_, cols_, seam.x_eq_grid.data(), corridor_cells_, &filtered.path,
                       cfg_.row_smooth_cells);
        filtered.missing_rows = 0;
        int finite = 0;
        // ---- stability layers (anchor / dead band / vote) ------------------
        // Applied to the filtered grid path right after the solve. With the
        // master switch off this block is a no-op and the historical path is
        // blended unchanged.
        if (cfg_.stability.enabled) {
            if (!cudaOk(cudaMemcpy(seam.cost_solved.data(), seam.d_cost_solved,
                                   sizeof(float) * static_cast<std::size_t>(rows_),
                                   cudaMemcpyDeviceToHost),
                        "seam cost solved read-back", true) ||
                !cudaOk(cudaMemcpy(seam.cost_anchor.data(), seam.d_cost_anchor,
                                   sizeof(float) * static_cast<std::size_t>(rows_),
                                   cudaMemcpyDeviceToHost),
                        "seam cost anchor read-back", true)) {
                return fail("stability cost read-back failed", compute);
            }
            std::vector<float> applied;
            (void)stability_[static_cast<std::size_t>(k)].update(
                cfg_.stability, filtered.path, seam.cost_solved, seam.cost_anchor, &applied);
            // Hard clamp relative to the baked locus before anything downstream
            // sees the path (grid space, so the full-res clamp below is the
            // authoritative one; this keeps the trace/grid prior consistent).
            if (cfg_.stability.anchor_px_max > 0) {
                const float max_cells =
                    static_cast<float>(cfg_.stability.anchor_px_max) /
                    static_cast<float>(std::max(1, grid_div_));
                clampSeamPathDeviation(&applied, seam.x_eq_grid, max_cells);
            }
            filtered.path = applied;
            seam.applied_grid = applied;
        }
        for (float value : filtered.path) {
            if (!std::isfinite(value)) {
                ++filtered.missing_rows;
            } else {
                ++finite;
            }
        }
        std::vector<float>& full = path_full[static_cast<std::size_t>(k)];
        full.assign(static_cast<std::size_t>(out_h_), kNaN);
        const float step = std::fabs(static_cast<float>(cfg_.max_step_px));
        for (int y = 0; y < out_h_; ++y) {
            const int r = std::min(y / grid_div_, rows_ - 1);
            const float grid = filtered.path[static_cast<std::size_t>(r)];
            if (!std::isfinite(grid)) {
                continue;
            }
            float x = grid * static_cast<float>(grid_div_) +
                      static_cast<float>(grid_div_) * 0.5F;
            x = std::clamp(x, 0.0F, static_cast<float>(out_w_ - 1));
            const float previous = seam.previous_full[static_cast<std::size_t>(y)];
            if (step > 0.0F && std::isfinite(previous)) {
                const float delta = x - previous;
                if (std::fabs(delta) > step) {
                    x = previous + (delta > 0.0F ? step : -step);
                }
            }
            full[static_cast<std::size_t>(y)] = x;
            seam.previous_full[static_cast<std::size_t>(y)] = x;
        }
        // Row-direction clamp on the OUTPUT grid as well: each output row may
        // move at most `row_smooth_cells` px from its neighbour. The grid-level
        // clamp above works in 1/grid_div cells, so on its own it still allows
        // a full cell step between two output rows (4 px at grid_div=4), which
        // is what read on site as a staircase. Forward + backward pass.
        if (cfg_.row_smooth_cells > 0) {
            const float limit = static_cast<float>(cfg_.row_smooth_cells);
            for (int y = 1; y < out_h_; ++y) {
                float& cur = full[static_cast<std::size_t>(y)];
                const float prev = full[static_cast<std::size_t>(y - 1)];
                if (std::isfinite(cur) && std::isfinite(prev)) {
                    cur = std::clamp(cur, prev - limit, prev + limit);
                }
            }
            for (int y = out_h_ - 2; y >= 0; --y) {
                float& cur = full[static_cast<std::size_t>(y)];
                const float next = full[static_cast<std::size_t>(y + 1)];
                if (std::isfinite(cur) && std::isfinite(next)) {
                    cur = std::clamp(cur, next - limit, next + limit);
                }
            }
        }
        // Full-resolution hard clamp (authoritative): the blended path may not
        // be farther than anchor_px_max from the baked seam locus.
        if (cfg_.stability.enabled && cfg_.stability.anchor_px_max > 0) {
            clampSeamPathDeviation(
                &full, seam.x_eq_full,
                static_cast<float>(cfg_.stability.anchor_px_max));
        }
        if (cfg_.stability.enabled) {
            // The next frame's temporal step clamp must use the path that was
            // actually blended, after the row clamp and the hard clamp.
            for (int y = 0; y < out_h_; ++y) {
                seam.previous_full[static_cast<std::size_t>(y)] =
                    full[static_cast<std::size_t>(y)];
            }
        }
        (void)static_cast<int>(finite);
        seam.filtered = std::move(filtered);
        filtered_[static_cast<std::size_t>(k)] = seam.filtered;
        // Publish this frame's filtered grid path as the next frame's temporal
        // prior. Same stream as the DP, so the next solve (enqueued later on
        // seam_stream_) cannot read it early. Missing rows stay NaN and are
        // skipped by the kernel.
        if (seam.d_prev != nullptr) {
            (void)cudaMemcpyAsync(seam.d_prev, seam.filtered.path.data(),
                                  sizeof(float) * static_cast<std::size_t>(rows_),
                                  cudaMemcpyHostToDevice, seam_stream_);
        }
    }
    timers_.smooth_ms = msSince(smooth_begin);

    // ---- restore the previous frame's feather ramps -------------------------
    // `scratch_` persists between frames and applySeamBandWeights only repaints
    // its own +/- (feather/2 + 4) window, so a seam that moved away would leave
    // the previous frame's 1-t/t ramp in the plane (and, because only the new
    // rect is uploaded, on the device as well). Put the old window back to the
    // baked weights first; the new band is painted on top afterwards.
    const int band_slack = std::max(0, cfg_.feather_px / 2 + kBandSlack);
    const int half_feather = std::max(1, cfg_.feather_px) / 2;
    for (Seam& seam : seams_) {
        if (static_cast<int>(seam.applied_lo.size()) != out_h_ ||
            static_cast<int>(seam.applied_hi.size()) != out_h_) {
            continue;
        }
        cv::Mat& plane_a = scratch_[static_cast<std::size_t>(seam.camera_a)];
        cv::Mat& plane_b = scratch_[static_cast<std::size_t>(seam.camera_b)];
        const cv::Mat& base_a = static_host_[static_cast<std::size_t>(seam.camera_a)];
        const cv::Mat& base_b = static_host_[static_cast<std::size_t>(seam.camera_b)];
        for (int y = 0; y < out_h_; ++y) {
            const int left = seam.applied_lo[static_cast<std::size_t>(y)];
            const int right = seam.applied_hi[static_cast<std::size_t>(y)];
            if (left < 0 || right < left) {
                continue;
            }
            float* row_a = plane_a.ptr<float>(y);
            float* row_b = plane_b.ptr<float>(y);
            const float* base_row_a = base_a.ptr<float>(y);
            const float* base_row_b = base_b.ptr<float>(y);
            const std::size_t bytes =
                sizeof(float) * static_cast<std::size_t>(right - left + 1);
            std::memcpy(row_a + left, base_row_a + left, bytes);
            std::memcpy(row_b + left, base_row_b + left, bytes);
        }
    }

    // ---- rewrite the feather band of the scratch planes ---------------------
    const Clock::time_point weight_begin = Clock::now();
    int blocked_third_camera = 0;
    for (int k = 0; k < seam_count_; ++k) {
        const Seam& seam = seams_[static_cast<std::size_t>(k)];
        const SeamBandStats stats =
            applySeamBandWeights(&scratch_, valid_masks_, static_host_, seam.camera_a,
                                 seam.camera_b, path_full[static_cast<std::size_t>(k)],
                                 cfg_.feather_px, seam.baked_cut_lo.data(),
                                 seam.baked_cut_hi.data());
        blocked_third_camera += stats.pixels_blocked_third_camera;
    }
    for (int k = 0; k < seam_count_; ++k) {
        const Seam& seam = seams_[static_cast<std::size_t>(k)];
        const SeamWeightCheck check = checkSeamWeights(
            scratch_, valid_masks_, static_host_, seam.camera_a, seam.camera_b,
            path_full[static_cast<std::size_t>(k)], cfg_.feather_px);
        if (!check.ok) {
            std::fprintf(stderr,
                         "WARN dynamic_seam: weight check seam %d bad_sum=%lld bad_map=%lld "
                         "max_sum_error=%.3g\n",
                         k, static_cast<long long>(check.bad_sum),
                         static_cast<long long>(check.bad_map), check.max_sum_error);
            return fail("dynamic seam weights violate sum-to-one or map validity", compute);
        }
    }
    timers_.weight_write_ms = msSince(weight_begin);

    // ---- record the painted union and count baked-cut residue --------------
    // `applied_lo/hi` is exactly what applySeamBandWeights painted, so next
    // frame's restore can put the static weights back over the whole union (the
    // old path-only window would leave the flattened plateau behind after the
    // seam moves back). The residue detector reads the LIVE plane: a pixel of
    // the baked feather that is farther than feather/2+slack from the new path
    // and still has a >0.5 weight swing across the feather window means the
    // union rewrite missed it. Pixels the rewrite cannot touch (invalid map or
    // a third camera) are reported separately.
    long long residual_baked = 0;
    long long residual_unsupported = 0;
    for (int k = 0; k < seam_count_; ++k) {
        Seam& seam = seams_[static_cast<std::size_t>(k)];
        const std::vector<float>& full = path_full[static_cast<std::size_t>(k)];
        std::vector<int> new_lo(static_cast<std::size_t>(out_h_), -1);
        std::vector<int> new_hi(static_cast<std::size_t>(out_h_), -1);
        const cv::Mat& live_a = scratch_[static_cast<std::size_t>(seam.camera_a)];
        const cv::Mat& live_b = scratch_[static_cast<std::size_t>(seam.camera_b)];
        int upload_lo = out_w_;
        int upload_hi = -1;
        for (int y = 0; y < out_h_; ++y) {
            const float x = full[static_cast<std::size_t>(y)];
            if (!std::isfinite(x)) {
                continue;
            }
            const int path_first =
                std::max(0, static_cast<int>(std::floor(x)) - half_feather - kBandSlack);
            const int path_last = std::min(
                out_w_ - 1, static_cast<int>(std::ceil(x)) + half_feather + kBandSlack);
            int first = path_first;
            int last = path_last;
            seamBandUnion(path_first, path_last, seam.baked_cut_lo[static_cast<std::size_t>(y)],
                          seam.baked_cut_hi[static_cast<std::size_t>(y)], cfg_.feather_px,
                          kBandSlack, out_w_, &first, &last);
            new_lo[static_cast<std::size_t>(y)] = first;
            new_hi[static_cast<std::size_t>(y)] = last;
            upload_lo = std::min(upload_lo, first);
            upload_hi = std::max(upload_hi, last);
            const int old_lo = seam.applied_lo.empty() ? -1 : seam.applied_lo[y];
            const int old_hi = seam.applied_hi.empty() ? -1 : seam.applied_hi[y];
            if (old_lo >= 0) {
                upload_lo = std::min(upload_lo, old_lo);
                upload_hi = std::max(upload_hi, old_hi);
            }

            const int trans_lo = seam.baked_trans_lo[static_cast<std::size_t>(y)];
            const int trans_hi = seam.baked_trans_hi[static_cast<std::size_t>(y)];
            if (trans_lo < 0 || trans_hi < trans_lo) {
                continue;
            }
            const std::uint8_t* allow_a =
                valid_masks_[static_cast<std::size_t>(seam.camera_a)].ptr<std::uint8_t>(y);
            const std::uint8_t* allow_b =
                valid_masks_[static_cast<std::size_t>(seam.camera_b)].ptr<std::uint8_t>(y);
            const float* base_row_a =
                static_host_[static_cast<std::size_t>(seam.camera_a)].ptr<float>(y);
            const float* base_row_b =
                static_host_[static_cast<std::size_t>(seam.camera_b)].ptr<float>(y);
            const int guard = half_feather + band_slack;
            for (int c = trans_lo; c <= trans_hi; ++c) {
                if (std::fabs(static_cast<float>(c) - x) <= static_cast<float>(guard)) {
                    continue;  // inside the new feather: its own ramp is expected
                }
                // Coverage test, not a weight-range test: every column of the
                // union that the rewrite did not skip was written as a pure
                // 0/1 plateau (or as the new ramp, which the guard excludes).
                // So a baked-transition column outside the painted union is
                // exactly a surviving baked cut.
                if (c >= first && c <= last) {
                    continue;
                }
                if (allow_a[c] == 0 || allow_b[c] == 0 ||
                    base_row_a[c] + base_row_b[c] < 1.0F - 1e-6F) {
                    ++residual_unsupported;
                    continue;
                }
                ++residual_baked;
            }
        }
        seam.applied_lo = std::move(new_lo);
        seam.applied_hi = std::move(new_hi);
        seam.upload_lo = upload_lo;
        seam.upload_hi = upload_hi;
        if (const char* dump = std::getenv("HIKQUAD_SEAM_DUMP"); dump != nullptr) {
            static int dump_count = 0;
            if (dump_count < seam_count_) {
                char name[512];
                std::snprintf(name, sizeof(name), "%s/seam%d_%dx%d.bin", dump, k, out_w_, out_h_);
                if (std::FILE* f = std::fopen(name, "wb")) {
                    const cv::Mat& pa = scratch_[static_cast<std::size_t>(seam.camera_a)];
                    const cv::Mat& pb = scratch_[static_cast<std::size_t>(seam.camera_b)];
                    const cv::Mat& ba = static_host_[static_cast<std::size_t>(seam.camera_a)];
                    const cv::Mat& bb = static_host_[static_cast<std::size_t>(seam.camera_b)];
                    std::fwrite(seam.applied_lo.data(), sizeof(int), out_h_, f);
                    std::fwrite(seam.applied_hi.data(), sizeof(int), out_h_, f);
                    std::fwrite(full.data(), sizeof(float), out_h_, f);
                    for (int y = 0; y < out_h_; ++y) {
                        std::fwrite(pa.ptr<float>(y), sizeof(float), out_w_, f);
                        std::fwrite(pb.ptr<float>(y), sizeof(float), out_w_, f);
                        std::fwrite(ba.ptr<float>(y), sizeof(float), out_w_, f);
                        std::fwrite(bb.ptr<float>(y), sizeof(float), out_w_, f);
                    }
                    std::fclose(f);
                }
                ++dump_count;
            }
        }
    }
    diag_residual_baked_cut_px_ = residual_baked;
    diag_residual_unsupported_px_ = residual_unsupported;
    {
        DynamicSeamStatus status;
        status.active = true;
        status.residual_baked_cut_px = residual_baked;
        status.residual_unsupported_px = residual_unsupported;
        status.path_min = diag_path_min_;
        status.path_max = diag_path_max_;
        publishDynamicSeamStatus(status);
    }

    bool full_upload = false;
    // ---- sum-to-one self check (stitch.dynamic_seam.sum_check) ------------
    // The baked planes sum to 1 over the whole canvas (verified once in init),
    // so a per-frame check only has to cover the rectangles that the band
    // rewrite and the upload actually touch; a full-canvas cv::add costs
    // 10-12 ms and would blow the +0.5 ms budget. The band core is additionally
    // validated every frame by checkSeamWeights() above.
    if (cfg_.sum_check && camera_count_ >= 2) {
        const Clock::time_point sum_begin = Clock::now();
        double rect_min = 1.0;
        double rect_max = 1.0;
        bool any = false;
        // Per-row union scan (not the whole bounding rect: the seam wanders
        // across rows, so the rect is nearly the full canvas). The loop is
        // written for the 4-camera runtime so the compiler unrolls it; other
        // counts fall back to the generic inner loop.
        for (int k = 0; k < seam_count_; ++k) {
            const Seam& seam = seams_[static_cast<std::size_t>(k)];
            for (int y = 0; y < out_h_; ++y) {
                const int left = seam.applied_lo.empty() ? -1 : seam.applied_lo[y];
                const int right = seam.applied_hi.empty() ? -1 : seam.applied_hi[y];
                if (left < 0 || right < left) {
                    continue;
                }
                float row_min = 1.0F;
                float row_max = 1.0F;
                bool first = true;
                if (camera_count_ == 4) {
                    const float* r0 = scratch_[0].ptr<float>(y);
                    const float* r1 = scratch_[1].ptr<float>(y);
                    const float* r2 = scratch_[2].ptr<float>(y);
                    const float* r3 = scratch_[3].ptr<float>(y);
                    for (int c = left; c <= right; ++c) {
                        const float sum = r0[c] + r1[c] + r2[c] + r3[c];
                        if (first) {
                            row_min = sum;
                            row_max = sum;
                            first = false;
                        } else {
                            row_min = std::min(row_min, sum);
                            row_max = std::max(row_max, sum);
                        }
                    }
                } else {
                    for (int c = left; c <= right; ++c) {
                        float sum = 0.0F;
                        for (int camera = 0; camera < camera_count_; ++camera) {
                            sum += scratch_[static_cast<std::size_t>(camera)].ptr<float>(y)[c];
                        }
                        if (first) {
                            row_min = sum;
                            row_max = sum;
                            first = false;
                        } else {
                            row_min = std::min(row_min, sum);
                            row_max = std::max(row_max, sum);
                        }
                    }
                }
                if (!first) {
                    rect_min = any ? std::min(rect_min, static_cast<double>(row_min))
                                   : static_cast<double>(row_min);
                    rect_max = any ? std::max(rect_max, static_cast<double>(row_max))
                                   : static_cast<double>(row_max);
                    any = true;
                }
            }
        }
        if (any) {
            diag_sumw_min_ = static_cast<float>(rect_min);
            diag_sumw_max_ = static_cast<float>(rect_max);
        }
        if (any && (std::fabs(rect_min - 1.0) > 1e-3 || std::fabs(rect_max - 1.0) > 1e-3)) {
            ++diag_sum_bad_frames_;
            if (!sum_warned_) {
                sum_warned_ = true;
                std::fprintf(stderr,
                             "WARN dynamic_seam: sum_check found |sum w - 1| > 1e-3 in a "
                             "rewritten band (min=%.6f max=%.6f); normalising the affected "
                             "pixels\n",
                             rect_min, rect_max);
            }
            for (int y = 0; y < out_h_; ++y) {
                float* row0 = scratch_[0].ptr<float>(y);
                for (int c = 0; c < out_w_; ++c) {
                    double sum = 0.0;
                    for (int camera = 0; camera < camera_count_; ++camera) {
                        sum += scratch_[static_cast<std::size_t>(camera)].ptr<float>(y)[c];
                    }
                    if (std::fabs(sum - 1.0) <= 1e-3) {
                        continue;
                    }
                    const double denom = std::max(sum, 1e-6);
                    for (int camera = 0; camera < camera_count_; ++camera) {
                        scratch_[static_cast<std::size_t>(camera)].ptr<float>(y)[c] /=
                            static_cast<float>(denom);
                    }
                }
                (void)row0;
            }
            full_upload = true;
        }
        diag_sum_check_ms_ = msSince(sum_begin);
    }

    // ---- upload only the changed column bands ------------------------------
    // One async H2D copy per (seam, camera, chunk), each from its own pinned
    // staging slot (see `staging_`). The previous version refilled ONE shared
    // strip inside the chunk loop while the async copy of the previous chunk
    // was still reading it: for the first ~100 rows cam0 received the columns
    // of the next chunk, i.e. the (0,3) feather ramp at x~2015 was published
    // at x~1791..1810 where cam3 has no weight, so the blend multiplied a
    // black pixel instead of a blend (the "16 px black band at x~1806").
    if (events_ready_) {
        (void)cudaEventRecord(ev_copy_begin_, compute);
    }
    const int target = buf_ * camera_count_;
    const int slack = std::max(0, cfg_.feather_px / 2 + kBandSlack);
    int upload_slot = 0;
    int unpaired_cols = 0;  // guard-margin pixels left at the baked value
    int unpaired_core_px = 0;  // pixels of the feather band itself that could not be paired
    int path_min = out_w_;
    int path_max = -1;
    // Copy columns [lo, hi] of one camera plane through a private staging slot.
    auto upload_band = [&](int camera, int lo, int hi) -> bool {
        const cv::Mat& plane = scratch_[static_cast<std::size_t>(camera)];
        for (int start = lo; start <= hi; start += staging_cols_) {
            const int width = std::min(staging_cols_, hi - start + 1);
            if (upload_slot >= upload_slots_) {
                // The ring wrapped (a path wider than the staging width): drain
                // the copies already queued before reusing a slot.
                if (!cudaOk(cudaStreamSynchronize(compute),
                            "cudaStreamSynchronize(seam staging ring)", true)) {
                    return false;
                }
                upload_slot = 0;
            }
            std::uint8_t* strip =
                staging_ + static_cast<std::size_t>(upload_slot) * staging_bytes_;
            ++upload_slot;
            for (int y = 0; y < out_h_; ++y) {
                std::memcpy(strip + static_cast<std::size_t>(y) * staging_row_bytes_,
                            plane.ptr<float>(y) + start,
                            sizeof(float) * static_cast<std::size_t>(width));
            }
            if (!cudaOk(cudaMemcpy2DAsync(
                            d_planes_[target + camera] + static_cast<std::size_t>(start),
                            sizeof(float) * static_cast<std::size_t>(out_w_), strip,
                            staging_row_bytes_,
                            sizeof(float) * static_cast<std::size_t>(width),
                            static_cast<std::size_t>(out_h_), cudaMemcpyHostToDevice,
                            compute),
                        "cudaMemcpy2DAsync(seam band)", true)) {
                return false;
            }
        }
        return true;
    };
    for (int k = 0; k < seam_count_; ++k) {
        Seam& seam = seams_[static_cast<std::size_t>(k)];
        const std::vector<float>& full = path_full[static_cast<std::size_t>(k)];
        for (int y = 0; y < out_h_; ++y) {
            const float x = full[static_cast<std::size_t>(y)];
            if (!std::isfinite(x)) {
                continue;
            }
            path_min = std::min(path_min, static_cast<int>(std::lround(x)));
            path_max = std::max(path_max, static_cast<int>(std::lround(x)));
        }
        // `upload_lo/hi` already covers this frame's union and last frame's
        // union (the restore above rewrote that range back to the base weights).
        int lo = seam.upload_lo;
        int hi = seam.upload_hi;
        if (hi < lo) {
            seam.first_col = 0;
            seam.last_col = -1;
            continue;
        }
        lo = std::max(0, lo);
        hi = std::min(out_w_ - 1, hi);
        seam.first_col = lo;
        seam.last_col = hi;
        // Columns whose band has a row where only one of the two cameras is
        // valid: applySeamBandWeights leaves such columns at the baked value,
        // so a non-zero count is expected only where the static support and
        // the path disagree (it must be 0 for this replay).
        for (int y = 0; y < out_h_; ++y) {
            const float x = full[static_cast<std::size_t>(y)];
            if (!std::isfinite(x)) {
                continue;
            }
            const int left = seam.applied_lo.empty() ? -1 : seam.applied_lo[y];
            const int right = seam.applied_hi.empty() ? -1 : seam.applied_hi[y];
            if (left < 0 || right < left) {
                continue;
            }
            const int core_left =
                std::max(left, static_cast<int>(std::floor(x)) - half_feather);
            const int core_right =
                std::min(right, static_cast<int>(std::ceil(x)) + half_feather);
            const std::uint8_t* allow_a =
                valid_masks_[static_cast<std::size_t>(seam.camera_a)].ptr<std::uint8_t>(y);
            const std::uint8_t* allow_b =
                valid_masks_[static_cast<std::size_t>(seam.camera_b)].ptr<std::uint8_t>(y);
            for (int c = left; c <= right; ++c) {
                if (allow_a[c] == 0 || allow_b[c] == 0) {
                    ++unpaired_cols;
                    if (c >= core_left && c <= core_right) {
                        ++unpaired_core_px;
                    }
                }
            }
        }
        for (int camera : {seam.camera_a, seam.camera_b}) {
            if (!upload_band(camera, lo, hi)) {
                return fail("seam weight upload failed", compute);
            }
        }
    }
    if (full_upload) {
        for (int camera = 0; camera < camera_count_; ++camera) {
            if (!upload_band(camera, 0, out_w_ - 1)) {
                return fail("seam weight upload failed", compute);
            }
        }
    }
    if (events_ready_) {
        (void)cudaEventRecord(ev_copy_end_, compute);
        staging_in_use_ = true;
    }
    copy_events_pending_ = true;
    diag_unpaired_cols_ += unpaired_cols + blocked_third_camera;
    diag_unpaired_core_px_ += unpaired_core_px;
    diag_path_min_ = path_min;
    diag_path_max_ = path_max;

    // ---- publish: point the camera table at the freshly written buffer ------
    for (int camera = 0; camera < camera_count_; ++camera) {
        params_.host_table[camera].weight = d_planes_[target + camera];
    }
    if (!cudaOk(cudaMemcpyAsync(params_.device_table, params_.host_table,
                                sizeof(CameraBuffers) * static_cast<std::size_t>(camera_count_),
                                cudaMemcpyHostToDevice, compute),
                "cudaMemcpyAsync(seam table)", true)) {
        return fail("camera table switch failed", compute);
    }
    applied_buffer_ = buf_;
    have_weights_ = true;
    buf_ ^= 1;
    ++applied_frames_;
    // Per-frame, per-seam diagnostics: proves on site whether the seam is
    // actually moving (the old build converged to one column every frame).
    for (int k = 0; k < seam_count_; ++k) {
        const Seam& seam = seams_[static_cast<std::size_t>(k)];
        const std::vector<float>& full = path_full[static_cast<std::size_t>(k)];
        int seam_min = out_w_;
        int seam_max = -1;
        for (float x : full) {
            if (!std::isfinite(x)) {
                continue;
            }
            seam_min = std::min(seam_min, static_cast<int>(std::lround(x)));
            seam_max = std::max(seam_max, static_cast<int>(std::lround(x)));
        }
        if (seam_max < 0) {
            seam_min = -1;
        }
        std::fprintf(stderr,
                     "INFO dynamic_seam: frame=%d seam=%d cameras=%d|%d path_min=%d path_max=%d "
                     "span_px=%d support_px=[%d,%d]\n",
                     applied_frames_, k, seam.camera_a, seam.camera_b, seam_min, seam_max,
                     seam_max >= 0 ? seam_max - seam_min : 0,
                     seam.support_lo.empty() ? -1 : *std::min_element(seam.support_lo.begin(),
                                                                     seam.support_lo.end()) *
                                                          grid_div_,
                     seam.support_hi.empty() ? -1
                                             : (*std::max_element(seam.support_hi.begin(),
                                                                  seam.support_hi.end()) +
                                                1) *
                                                       grid_div_ -
                                                   1);
    }
    if (trace_file_ != nullptr) {
        for (int k = 0; k < seam_count_; ++k) {
            const Seam& seam = seams_[static_cast<std::size_t>(k)];
            const std::vector<float>& full = path_full[static_cast<std::size_t>(k)];
            for (int y = 0; y < out_h_; ++y) {
                const float x = full[static_cast<std::size_t>(y)];
                if (!std::isfinite(x)) {
                    continue;
                }
                const int r = std::min(y / grid_div_, rows_ - 1);
                const float grid = seam.filtered.path[static_cast<std::size_t>(r)];
                std::fprintf(trace_file_, "%d,%d,%d,%.3f,%.3f\n", applied_frames_, k, y,
                             static_cast<double>(grid), static_cast<double>(x));
            }
        }
        std::fflush(trace_file_);
    }
    if ((applied_frames_ % 10) == 0) {
        int clamped_rows = 0;
        for (const SeamPath& path : filtered_) {
            clamped_rows += path.missing_rows;
        }
        std::fprintf(stderr,
                     "INFO dynamic_seam: frame=%d path_min=%d path_max=%d sumw_min=%.6f "
                     "effective_sumw_min=%.6f clamped_rows=%d unpaired_cols=%d "
                     "sum_bad_frames=%d unpaired_core_px=%d residual_baked_cut_px=%lld "
                     "residual_unsupported_px=%lld sum_check_ms=%.3f upload_ms=%.3f\n",
                     applied_frames_, diag_path_min_, diag_path_max_, diag_sumw_min_,
                     diag_sumw_min_, clamped_rows, diag_unpaired_cols_, diag_sum_bad_frames_,
                     diag_unpaired_core_px_, diag_residual_baked_cut_px_,
                     diag_residual_unsupported_px_, diag_sum_check_ms_, timers_.upload_ms);
        diag_unpaired_cols_ = 0;
        diag_unpaired_core_px_ = 0;
    }
    timers_.solved = true;
    return true;
}

}  // namespace hikquad::live::gpu
