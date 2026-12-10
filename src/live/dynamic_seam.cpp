// Per-frame dynamic seam finding: exact online port of the offline DP
// (avm_pipeline/src/seam.py::_solve_single) plus the hard-cut feather rewrite
// (seam.py::weights_from_seam, pair case). Everything here is CPU, float64, and
// deliberately allocation-light so the tests can drive it synchronously.
#include "hikquad/live/dynamic_seam.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>

namespace hikquad::live {
namespace {

constexpr double kBig = 1e6;
constexpr int kMedianWidth = 9;
constexpr int kAverageWidth = 9;

int lastValidRow(const std::vector<std::uint8_t>& valid, int start) {
    for (int index = start; index >= 0; --index) {
        if (valid[static_cast<std::size_t>(index)]) {
            return index;
        }
    }
    return -1;
}

// numpy.median over a 9-wide edge-padded window.
float median9(const float* padded, int row) {
    float window[kMedianWidth];
    for (int i = 0; i < kMedianWidth; ++i) {
        window[i] = padded[row + i];
    }
    std::sort(window, window + kMedianWidth);
    return window[kMedianWidth / 2];
}

}  // namespace

int seamPxToCells(int pixels, int grid_div, bool round_up) noexcept {
    const int divisor = std::max(1, grid_div);
    const int value = std::max(0, pixels);
    if (round_up) {
        return (value + divisor - 1) / divisor;
    }
    return value / divisor;
}

void computeSeamRowBounds(const std::uint8_t* band, const float* x_eq, int rows, int cols,
                          int feather_px, int corridor_px, int grid_div, std::vector<int>* low,
                          std::vector<int>* high, int* pinned_rows, int* empty_rows) {
    low->assign(static_cast<std::size_t>(rows), -1);
    high->assign(static_cast<std::size_t>(rows), -1);
    if (pinned_rows != nullptr) {
        *pinned_rows = 0;
    }
    if (empty_rows != nullptr) {
        *empty_rows = 0;
    }
    const int divisor = std::max(1, grid_div);
    // A 16 px feather on a 1/4 grid is 2 cells per side, not 8 cells.
    const int half_cells = seamPxToCells(std::max(0, feather_px), 2 * divisor, true);
    const int corridor_cells = seamPxToCells(std::max(0, corridor_px), divisor, false);
    for (int row = 0; row < rows; ++row) {
        const std::uint8_t* band_row = band + static_cast<std::size_t>(row) * cols;
        int band_lo = -1;
        int band_hi = -1;
        for (int col = 0; col < cols; ++col) {
            if (band_row[col] != 0) {
                if (band_lo < 0) {
                    band_lo = col;
                }
                band_hi = col;
            }
        }
        const float center = x_eq[row];
        if (band_lo < 0) {
            // No shared map support on this row: hard cut at the baked seam.
            if (!std::isfinite(center)) {
                continue;
            }
            const int pinned = std::clamp(static_cast<int>(std::lround(center)), 0, cols - 1);
            (*low)[static_cast<std::size_t>(row)] = pinned;
            (*high)[static_cast<std::size_t>(row)] = pinned;
            if (empty_rows != nullptr) {
                ++*empty_rows;
            }
            continue;
        }
        const bool finite_center = std::isfinite(center);
        int lo = band_lo + half_cells;
        int hi = band_hi - half_cells;
        if (finite_center) {
            lo = std::max(lo, static_cast<int>(std::ceil(center)) - corridor_cells);
            hi = std::min(hi, static_cast<int>(std::floor(center)) + corridor_cells);
        }
        lo = std::max(lo, 0);
        hi = std::min(hi, cols - 1);
        if (lo > hi) {
            if (!finite_center) {
                continue;
            }
            // No usable freedom on this row: pin the DP to the baked seam
            // column (a hard cut) instead of the old band_lo+1..band_hi-1
            // fallback, which on a narrow band collapsed to a single cell and
            // made every frame look static.
            const int pinned = std::clamp(static_cast<int>(std::lround(center)), band_lo, band_hi);
            if (pinned < 0 || pinned >= cols) {
                continue;
            }
            lo = pinned;
            hi = pinned;
            if (pinned_rows != nullptr) {
                ++*pinned_rows;
            }
        }
        (*low)[static_cast<std::size_t>(row)] = lo;
        (*high)[static_cast<std::size_t>(row)] = hi;
    }
}

void filterSeamPath(const float* raw_path, int rows, int cols, const float* x_eq, int corridor,
                    std::vector<float>* path) {
    path->assign(static_cast<std::size_t>(rows), std::numeric_limits<float>::quiet_NaN());
    if (rows <= 0 || cols <= 0 || raw_path == nullptr) {
        return;
    }

    std::vector<int> valid_rows;
    valid_rows.reserve(static_cast<std::size_t>(rows));
    for (int row = 0; row < rows; ++row) {
        if (std::isfinite(raw_path[row])) {
            valid_rows.push_back(row);
        }
    }
    if (valid_rows.empty()) {
        return;
    }

    // np.interp over the valid rows (only band-less rows are interpolated).
    std::vector<float> interpolated(static_cast<std::size_t>(rows), 0.0F);
    std::size_t cursor = 0;
    for (int row = 0; row < rows; ++row) {
        while (cursor + 1 < valid_rows.size() && valid_rows[cursor + 1] < row) {
            ++cursor;
        }
        if (row <= valid_rows.front()) {
            interpolated[static_cast<std::size_t>(row)] =
                raw_path[valid_rows.front()];
        } else if (row >= valid_rows.back()) {
            interpolated[static_cast<std::size_t>(row)] = raw_path[valid_rows.back()];
        } else {
            const int lo_row = valid_rows[cursor];
            const int hi_row = valid_rows[cursor + 1];
            const float span = static_cast<float>(hi_row - lo_row);
            const float alpha = span > 0.0F ? static_cast<float>(row - lo_row) / span : 0.0F;
            interpolated[static_cast<std::size_t>(row)] =
                raw_path[lo_row] + alpha * (raw_path[hi_row] - raw_path[lo_row]);
        }
    }

    const int pad = kMedianWidth / 2;
    std::vector<float> padded(static_cast<std::size_t>(rows + 2 * pad), 0.0F);
    for (int i = 0; i < pad; ++i) {
        padded[static_cast<std::size_t>(i)] = interpolated.front();
        padded[static_cast<std::size_t>(rows + pad + i)] = interpolated.back();
    }
    for (int row = 0; row < rows; ++row) {
        padded[static_cast<std::size_t>(pad + row)] = interpolated[static_cast<std::size_t>(row)];
    }

    std::vector<float> smoothed(static_cast<std::size_t>(rows), 0.0F);
    for (int row = 0; row < rows; ++row) {
        smoothed[static_cast<std::size_t>(row)] = median9(padded.data(), row);
    }

    // Moving average 9, edge padding (same window as offline MA9):
    // window(row) = smoothed[clamp(row-4..row+4)].
    std::vector<float> averaged(static_cast<std::size_t>(rows), 0.0F);
    const int half = kAverageWidth / 2;
    float sum = 0.0F;
    for (int i = 0; i < kAverageWidth; ++i) {
        sum += smoothed[static_cast<std::size_t>(std::clamp(i - half, 0, rows - 1))];
    }
    for (int row = 0; row < rows; ++row) {
        const float center =
            x_eq != nullptr ? x_eq[row] : std::numeric_limits<float>::quiet_NaN();
        float value = sum / static_cast<float>(kAverageWidth);
        if (std::isfinite(center)) {
            value = std::clamp(value, center - static_cast<float>(corridor),
                               center + static_cast<float>(corridor));
        }
        averaged[static_cast<std::size_t>(row)] =
            std::clamp(value, 0.0F, static_cast<float>(cols - 1));
        sum += smoothed[static_cast<std::size_t>(std::clamp(row + half + 1, 0, rows - 1))];
        sum -= smoothed[static_cast<std::size_t>(std::clamp(row - half, 0, rows - 1))];
    }

    for (int row = 0; row < rows; ++row) {
        if (std::isfinite(raw_path[row])) {
            (*path)[static_cast<std::size_t>(row)] = averaged[static_cast<std::size_t>(row)];
        }
    }
}

SeamPath solveSeamPathCpu(const std::vector<float>& energy,
                          const std::vector<std::uint8_t>& band,
                          const std::vector<float>& x_eq, int rows, int cols, int feather,
                          double lambda, double kappa, int corridor) {
    SeamPath result;
    if (rows <= 0 || cols <= 0 || energy.size() < static_cast<std::size_t>(rows) * cols ||
        band.size() < static_cast<std::size_t>(rows) * cols) {
        result.path.assign(static_cast<std::size_t>(std::max(rows, 0)),
                           std::numeric_limits<float>::quiet_NaN());
        result.missing_rows = std::max(rows, 0);
        return result;
    }

    std::vector<float> raw(static_cast<std::size_t>(rows),
                           std::numeric_limits<float>::quiet_NaN());
    std::vector<std::int8_t> back(static_cast<std::size_t>(rows) * cols, 127);
    std::vector<int> parent(static_cast<std::size_t>(rows), -1);
    std::vector<int> row_lo(static_cast<std::size_t>(rows), -1);
    std::vector<int> row_hi(static_cast<std::size_t>(rows), -1);
    std::vector<std::uint8_t> valid(static_cast<std::size_t>(rows), 0);

    std::vector<double> previous_cost;
    int previous_lo = 0;
    int previous_hi = -1;
    int previous_row = -1;
    const double half = static_cast<double>(feather) / 2.0;

    for (int row = 0; row < rows; ++row) {
        const std::size_t base = static_cast<std::size_t>(row) * cols;
        int band_lo = -1;
        int band_hi = -1;
        for (int col = 0; col < cols; ++col) {
            if (band[base + col]) {
                if (band_lo < 0) {
                    band_lo = col;
                }
                band_hi = col;
            }
        }
        if (band_lo < 0) {
            continue;
        }
        const double center = static_cast<double>(x_eq[static_cast<std::size_t>(row)]);
        const bool finite_center = std::isfinite(center);
        int low = static_cast<int>(std::ceil(band_lo + half));
        int high = static_cast<int>(std::floor(band_hi - half));
        if (finite_center) {
            low = std::max(low, static_cast<int>(std::ceil(center - corridor)));
            high = std::min(high, static_cast<int>(std::floor(center + corridor)));
        }
        low = std::max(low, 0);
        high = std::min(high, cols - 1);
        if (low > high) {
            low = std::max(band_lo + 1, 0);
            high = std::min(band_hi - 1, cols - 1);
            if (finite_center) {
                low = std::max(low, static_cast<int>(std::ceil(center - corridor)));
                high = std::min(high, static_cast<int>(std::floor(center + corridor)));
            }
        }
        if (low > high) {
            continue;
        }

        const int count = high - low + 1;
        std::vector<double> costs(static_cast<std::size_t>(count));
        for (int i = 0; i < count; ++i) {
            const int col = low + i;
            double value = static_cast<double>(energy[base + col]);
            if (!band[base + col] || !std::isfinite(value)) {
                value = kBig;
            }
            costs[static_cast<std::size_t>(i)] = value;
        }

        if (previous_cost.empty()) {
            if (finite_center) {
                const double scale = kappa / static_cast<double>(std::max(corridor, 1));
                for (int i = 0; i < count; ++i) {
                    costs[static_cast<std::size_t>(i)] +=
                        scale * std::abs(static_cast<double>(low + i) - center);
                }
            }
            for (int i = 0; i < count; ++i) {
                back[base + static_cast<std::size_t>(low + i)] = 0;
            }
        } else {
            const std::size_t previous_size = previous_cost.size();
            std::vector<double> best(static_cast<std::size_t>(count),
                                     std::numeric_limits<double>::infinity());
            std::vector<std::int8_t> choice(static_cast<std::size_t>(count), 0);
            for (int shift = -1; shift <= 1; ++shift) {
                const double penalty = shift == 0 ? 0.0 : lambda;
                for (int i = 0; i < count; ++i) {
                    const int parent_col = low + i + shift;
                    if (parent_col < previous_lo || parent_col > previous_hi) {
                        continue;
                    }
                    const std::size_t index =
                        static_cast<std::size_t>(parent_col - previous_lo);
                    if (index >= previous_size) {
                        continue;
                    }
                    const double candidate = previous_cost[index] + penalty;
                    if (candidate < best[static_cast<std::size_t>(i)]) {
                        best[static_cast<std::size_t>(i)] = candidate;
                        choice[static_cast<std::size_t>(i)] = static_cast<std::int8_t>(shift);
                    }
                }
            }
            for (int i = 0; i < count; ++i) {
                costs[static_cast<std::size_t>(i)] += best[static_cast<std::size_t>(i)];
                back[base + static_cast<std::size_t>(low + i)] =
                    choice[static_cast<std::size_t>(i)];
            }
        }

        previous_cost = std::move(costs);
        previous_lo = low;
        previous_hi = high;
        previous_row = row;
        row_lo[static_cast<std::size_t>(row)] = low;
        row_hi[static_cast<std::size_t>(row)] = high;
        valid[static_cast<std::size_t>(row)] = 1;
        if (row > 0) {
            parent[static_cast<std::size_t>(row)] = lastValidRow(valid, row - 1);
        }
    }

    if (previous_cost.empty()) {
        result.missing_rows = rows;
        result.path = raw;
        return result;
    }

    std::size_t best_index = 0;
    for (std::size_t i = 1; i < previous_cost.size(); ++i) {
        if (previous_cost[i] < previous_cost[best_index]) {
            best_index = i;
        }
    }
    int column = previous_lo + static_cast<int>(best_index);
    int row = previous_row;
    int guard = 0;
    while (row >= 0 && guard < rows + 1) {
        ++guard;
        raw[static_cast<std::size_t>(row)] = static_cast<float>(column);
        if (row == 0) {
            break;
        }
        const int back_parent = parent[static_cast<std::size_t>(row)];
        if (back_parent < 0) {
            break;
        }
        int offset = column - row_lo[static_cast<std::size_t>(row)];
        if (offset < 0 || offset >= cols) {
            break;
        }
        const int shift = static_cast<int>(
            back[static_cast<std::size_t>(row) * cols + static_cast<std::size_t>(row_lo[static_cast<std::size_t>(row)] + offset)]);
        column += shift;
        row = back_parent;
    }

    filterSeamPath(raw.data(), rows, cols, x_eq.data(), corridor, &result.path);
    result.missing_rows = 0;
    for (int r = 0; r < rows; ++r) {
        if (!std::isfinite(result.path[static_cast<std::size_t>(r)])) {
            ++result.missing_rows;
        }
    }
    return result;
}

SeamBandStats applySeamBandWeights(std::vector<cv::Mat>* weights,
                                   const std::vector<cv::Mat>& valid_masks,
                                   const std::vector<cv::Mat>& static_weights, int camera_a,
                                   int camera_b, const std::vector<float>& path_full,
                                   int feather_px) {
    SeamBandStats stats;
    if (weights == nullptr || camera_a < 0 || camera_b < 0 ||
        static_cast<std::size_t>(camera_a) >= weights->size() ||
        static_cast<std::size_t>(camera_b) >= weights->size() ||
        static_cast<std::size_t>(camera_a) >= valid_masks.size() ||
        static_cast<std::size_t>(camera_b) >= valid_masks.size() ||
        static_cast<std::size_t>(camera_a) >= static_weights.size() ||
        static_cast<std::size_t>(camera_b) >= static_weights.size()) {
        return stats;
    }
    if (feather_px < 2) {
        feather_px = 2;
    }
    cv::Mat& weight_a = (*weights)[static_cast<std::size_t>(camera_a)];
    cv::Mat& weight_b = (*weights)[static_cast<std::size_t>(camera_b)];
    const cv::Mat& valid_a = valid_masks[static_cast<std::size_t>(camera_a)];
    const cv::Mat& valid_b = valid_masks[static_cast<std::size_t>(camera_b)];
    const cv::Mat& base_a = static_weights[static_cast<std::size_t>(camera_a)];
    const cv::Mat& base_b = static_weights[static_cast<std::size_t>(camera_b)];
    // Any camera other than the pair is baked in place; writing 1-t/t on top of
    // a pixel a third camera already owns would make the canvas sum to >1.
    std::vector<std::size_t> others;
    others.reserve(static_weights.size());
    for (std::size_t camera = 0; camera < static_weights.size(); ++camera) {
        if (camera != static_cast<std::size_t>(camera_a) &&
            camera != static_cast<std::size_t>(camera_b) &&
            static_weights[camera].size() == base_a.size()) {
            others.push_back(camera);
        }
    }
    const int height = std::min(weight_a.rows, static_cast<int>(path_full.size()));
    const int width = weight_a.cols;
    const int slack = 4;
    const float feather = static_cast<float>(feather_px);
    stats.min_col = width;
    stats.max_col = -1;

    for (int row = 0; row < height; ++row) {
        const float seam = path_full[static_cast<std::size_t>(row)];
        if (!std::isfinite(seam)) {
            continue;
        }
        const float left = seam - feather / 2.0F;
        const float right = seam + feather / 2.0F;
        const int first = std::max(0, static_cast<int>(std::floor(left)) - slack);
        const int last = std::min(width - 1, static_cast<int>(std::ceil(right)) + slack);
        const std::uint8_t* allow_a = valid_a.ptr<std::uint8_t>(row);
        const std::uint8_t* allow_b = valid_b.ptr<std::uint8_t>(row);
        float* row_a = weight_a.ptr<float>(row);
        float* row_b = weight_b.ptr<float>(row);
        const float* base_row_a = base_a.ptr<float>(row);
        const float* base_row_b = base_b.ptr<float>(row);
        bool row_written = false;
        for (int col = first; col <= last; ++col) {
            if (allow_a[col] == 0 || allow_b[col] == 0) {
                ++stats.pixels_skipped_invalid_map;
                continue;
            }
            if (col < static_cast<int>(std::floor(left)) ||
                col > static_cast<int>(std::ceil(right))) {
                // Idempotence guard band: keep the static partition of unity.
                row_a[col] = base_row_a[col];
                row_b[col] = base_row_b[col];
                continue;
            }
            const float t = std::clamp((static_cast<float>(col) - left) / feather, 0.0F, 1.0F);
            bool blocked = false;
            for (std::size_t other : others) {
                if (static_weights[other].ptr<float>(row)[col] > 1e-6F) {
                    blocked = true;
                    break;
                }
            }
            if (blocked) {
                // Keep the baked partition of unity; the band ramps around the
                // pixel instead of through it.
                ++stats.pixels_blocked_third_camera;
                row_a[col] = base_row_a[col];
                row_b[col] = base_row_b[col];
                continue;
            }
            row_a[col] = 1.0F - t;
            row_b[col] = t;
            ++stats.pixels_written;
            row_written = true;
            stats.min_col = std::min(stats.min_col, col);
            stats.max_col = std::max(stats.max_col, col);
        }
        if (row_written) {
            ++stats.rows_written;
        }
    }
    if (stats.max_col < 0) {
        stats.min_col = 0;
    }
    return stats;
}

SeamWeightCheck checkSeamWeights(const std::vector<cv::Mat>& weights,
                                 const std::vector<cv::Mat>& valid_masks,
                                 const std::vector<cv::Mat>& static_weights, int camera_a,
                                 int camera_b, const std::vector<float>& path_full,
                                 int feather_px) {
    (void)static_weights;  // kept for API symmetry / diagnostics callers
    SeamWeightCheck check;
    if (camera_a < 0 || camera_b < 0 || static_cast<std::size_t>(camera_a) >= weights.size() ||
        static_cast<std::size_t>(camera_b) >= weights.size() ||
        static_cast<std::size_t>(camera_a) >= valid_masks.size() ||
        static_cast<std::size_t>(camera_b) >= valid_masks.size()) {
        check.ok = false;
        return check;
    }
    const int height = std::min(weights[static_cast<std::size_t>(camera_a)].rows,
                                static_cast<int>(path_full.size()));
    const int width = weights[static_cast<std::size_t>(camera_a)].cols;
    if (feather_px < 2) {
        feather_px = 2;
    }
    const float feather = static_cast<float>(feather_px);
    const int slack = 4;

    for (int row = 0; row < height; ++row) {
        const float seam = path_full[static_cast<std::size_t>(row)];
        if (!std::isfinite(seam)) {
            continue;
        }
        const int first =
            std::max(0, static_cast<int>(std::floor(seam - feather / 2.0F)) - slack);
        const int last =
            std::min(width - 1, static_cast<int>(std::ceil(seam + feather / 2.0F)) + slack);
        for (int col = first; col <= last; ++col) {
            double sum = 0.0;
            for (const cv::Mat& weight : weights) {
                sum += static_cast<double>(weight.ptr<float>(row)[col]);
            }
            const double error = std::abs(sum - 1.0);
            if (error > 1e-4) {
                ++check.bad_sum;
                check.max_sum_error = std::max(check.max_sum_error, error);
            }
            for (std::size_t camera = 0; camera < weights.size(); ++camera) {
                const float value = weights[camera].ptr<float>(row)[col];
                if (value > 1e-6F && camera < valid_masks.size() &&
                    valid_masks[camera].ptr<std::uint8_t>(row)[col] == 0) {
                    ++check.bad_map;
                }
            }
        }
    }
    check.ok = check.bad_sum == 0 && check.bad_map == 0;
    return check;
}

bool dynamicSeamWarnOnce(const std::string& message) {
    static bool warned = false;
    if (!warned) {
        warned = true;
        std::fprintf(stderr, "WARN dynamic_seam: %s\n", message.c_str());
    }
    return false;
}

}  // namespace hikquad::live
