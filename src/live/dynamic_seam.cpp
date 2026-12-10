// Per-frame dynamic seam finding: exact online port of the offline DP
// (avm_pipeline/src/seam.py::_solve_single) plus the hard-cut feather rewrite
// (seam.py::weights_from_seam, pair case). Everything here is CPU, float64, and
// deliberately allocation-light so the tests can drive it synchronously.
#include "hikquad/live/dynamic_seam.hpp"

#include <algorithm>
#include <atomic>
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
                    std::vector<float>* path, int row_smooth_cells) {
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

    // Row-direction Lipschitz clamp (stitch.dynamic_seam.row_smooth_cells):
    // the median9 + MA9 smooth out single-row spikes but a band that changes
    // width abruptly can still produce a staircase path, which reads on site as
    // "many seams in one region". Limiting |path[r]-path[r-1]| to N cells turns
    // that into at most N*grid_div output px per band row (2 px per output row
    // at the default grid_div=4 / N=2). A forward then backward pass makes the
    // clamp hold in both directions.
    if (row_smooth_cells > 0) {
        const float limit = static_cast<float>(row_smooth_cells);
        for (int row = 1; row < rows; ++row) {
            const float previous = averaged[static_cast<std::size_t>(row - 1)];
            averaged[static_cast<std::size_t>(row)] = std::clamp(
                averaged[static_cast<std::size_t>(row)], previous - limit, previous + limit);
        }
        for (int row = rows - 2; row >= 0; --row) {
            const float next = averaged[static_cast<std::size_t>(row + 1)];
            averaged[static_cast<std::size_t>(row)] = std::clamp(
                averaged[static_cast<std::size_t>(row)], next - limit, next + limit);
        }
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

void seamBandUnion(int path_first, int path_last, int baked_lo, int baked_hi,
                   int feather_px, int slack, int width, int* first, int* last) {
    if (feather_px < 2) {
        feather_px = 2;
    }
    const int half = feather_px / 2;
    int out_first = path_first;
    int out_last = path_last;
    if (baked_lo >= 0) {
        out_first = std::min(out_first, baked_lo - half - slack);
        out_last = std::max(out_last, baked_hi + half + slack);
    }
    out_first = std::max(0, out_first);
    out_last = std::min(std::max(0, width - 1), out_last);
    *first = out_first;
    *last = out_last;
}

SeamBandStats applySeamBandWeights(std::vector<cv::Mat>* weights,
                                   const std::vector<cv::Mat>& valid_masks,
                                   const std::vector<cv::Mat>& static_weights, int camera_a,
                                   int camera_b, const std::vector<float>& path_full,
                                   int feather_px, const int* baked_cut_lo,
                                   const int* baked_cut_hi) {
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
    const int height = std::min(weight_a.rows, static_cast<int>(path_full.size()));
    const int width = weight_a.cols;
    const int slack = 4;
    const float feather = static_cast<float>(feather_px);

    // Baked cut per row: min/max column where the static cam_a weight crosses
    // 0.5 (possibly several times on a row with a third camera in between).
    // Derived here only for callers that do not pass the precomputed arrays
    // (tests, tools); the live runtime caches them at init.
    std::vector<int> cut_lo_local;
    std::vector<int> cut_hi_local;
    const int* cut_lo = baked_cut_lo;
    const int* cut_hi = baked_cut_hi;
    if (cut_lo == nullptr || cut_hi == nullptr) {
        cut_lo_local.assign(static_cast<std::size_t>(height), -1);
        cut_hi_local.assign(static_cast<std::size_t>(height), -1);
        for (int row = 0; row < height; ++row) {
            const float* row_base_a = base_a.ptr<float>(row);
            int lo = -1;
            int hi = -1;
            for (int col = 1; col < width; ++col) {
                if (row_base_a[col - 1] >= 0.5F && row_base_a[col] < 0.5F) {
                    if (lo < 0) {
                        lo = col;
                    }
                    hi = col;
                }
            }
            cut_lo_local[static_cast<std::size_t>(row)] = lo;
            cut_hi_local[static_cast<std::size_t>(row)] = hi;
        }
        cut_lo = cut_lo_local.data();
        cut_hi = cut_hi_local.data();
    }

    stats.min_col = width;
    stats.max_col = -1;

    for (int row = 0; row < height; ++row) {
        const float seam = path_full[static_cast<std::size_t>(row)];
        if (!std::isfinite(seam)) {
            continue;
        }
        const float left = seam - feather / 2.0F;
        const int first_path = std::max(0, static_cast<int>(std::floor(left)) - slack);
        const int last_path =
            std::min(width - 1, static_cast<int>(std::ceil(seam + feather / 2.0F)) + slack);
        // Union with the baked cut band: the old baked feather ramp has to be
        // inside the rewrite or it survives as a second edge next to the new
        // one. Extending by feather/2+slack also guarantees the plateau meets
        // the pure 0/1 static weights at the union border (no hard step).
        const int baked_lo = cut_lo != nullptr ? cut_lo[row] : -1;
        const int baked_hi = cut_hi != nullptr ? cut_hi[row] : -1;
        int first = first_path;
        int last = last_path;
        seamBandUnion(first_path, last_path, baked_lo, baked_hi, feather_px, slack, width,
                      &first, &last);
        const std::uint8_t* allow_a = valid_a.ptr<std::uint8_t>(row);
        const std::uint8_t* allow_b = valid_b.ptr<std::uint8_t>(row);
        float* row_a = weight_a.ptr<float>(row);
        float* row_b = weight_b.ptr<float>(row);
        const float* base_row_a = base_a.ptr<float>(row);
        const float* base_row_b = base_b.ptr<float>(row);
        // The baked planes sum to exactly 1, so a pair sum below 1 means a third
        // camera owns part of this pixel and the rewrite must not touch it.
        // (Cheaper than testing each other camera, and exact for unit-sum base.)
        // Fast path: in the common case every column of the union belongs to the
        // pair and both maps are valid; the profile is then three plain runs and
        // the compiler can vectorise it (the old code paid a divide per pixel).
        bool fast = true;
        for (int col = first; col <= last; ++col) {
            if (allow_a[col] == 0 || allow_b[col] == 0 ||
                base_row_a[col] + base_row_b[col] < 1.0F - 1e-6F) {
                fast = false;
                break;
            }
        }
        const int ramp_begin = static_cast<int>(std::ceil(left));
        const int ramp_end = ramp_begin + feather_px;
        const float inv_feather = 1.0F / feather;
        if (fast) {
            const int flat_hi = std::min(last, ramp_begin - 1);
            for (int col = first; col <= flat_hi; ++col) {
                row_a[col] = 1.0F;
                row_b[col] = 0.0F;
            }
            const int ramp_lo = std::max(first, ramp_begin);
            const int ramp_hi = std::min(last, ramp_end - 1);
            float t = static_cast<float>(ramp_lo) - left;
            t = std::clamp(t * inv_feather, 0.0F, 1.0F);
            for (int col = ramp_lo; col <= ramp_hi; ++col) {
                row_a[col] = 1.0F - t;
                row_b[col] = t;
                t += inv_feather;
            }
            const int flat_lo = std::max(first, ramp_end);
            for (int col = flat_lo; col <= last; ++col) {
                row_a[col] = 0.0F;
                row_b[col] = 1.0F;
            }
            stats.pixels_written += last - first + 1;
            stats.min_col = std::min(stats.min_col, first);
            stats.max_col = std::max(stats.max_col, last);
            ++stats.rows_written;
            continue;
        }
        bool row_written = false;
        for (int col = first; col <= last; ++col) {
            if (allow_a[col] == 0 || allow_b[col] == 0) {
                ++stats.pixels_skipped_invalid_map;
                continue;
            }
            if (base_row_a[col] + base_row_b[col] < 1.0F - 1e-6F) {
                // Keep the baked partition of unity; the band ramps around the
                // pixel instead of through it.
                ++stats.pixels_blocked_third_camera;
                continue;
            }
            const float t =
                std::clamp((static_cast<float>(col) - left) * inv_feather, 0.0F, 1.0F);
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

namespace {
std::atomic<bool> g_seam_status_active{false};
std::atomic<long long> g_seam_residual{0};
std::atomic<long long> g_seam_residual_unsupported{0};
std::atomic<int> g_seam_path_min{-1};
std::atomic<int> g_seam_path_max{-1};
}  // namespace

void clampSeamPathDeviation(std::vector<float>* path, const std::vector<float>& baked,
                            float max_dev_px) {
    if (path == nullptr || !(max_dev_px > 0.0F)) {
        return;
    }
    const std::size_t count = std::min(path->size(), baked.size());
    for (std::size_t i = 0; i < count; ++i) {
        float& value = (*path)[i];
        const float center = baked[i];
        if (!std::isfinite(value) || !std::isfinite(center)) {
            continue;
        }
        value = std::clamp(value, center - max_dev_px, center + max_dev_px);
    }
}

void SeamStabilityState::reset(int rows, const std::vector<float>& baked_grid) {
    rows_ = std::max(0, rows);
    anchor_.assign(static_cast<std::size_t>(rows_), std::numeric_limits<float>::quiet_NaN());
    sticky_.assign(static_cast<std::size_t>(rows_), std::numeric_limits<float>::quiet_NaN());
    const std::size_t count =
        std::min(anchor_.size(), baked_grid.size());
    for (std::size_t i = 0; i < count; ++i) {
        anchor_[i] = baked_grid[i];
        sticky_[i] = baked_grid[i];
    }
    ring_.clear();
    accepted_frames_ = 0;
    held_frames_ = 0;
}

double SeamStabilityState::update(const DynamicSeamStabilityConfig& config,
                                  const std::vector<float>& solved,
                                  const std::vector<float>& solved_cost,
                                  const std::vector<float>& anchor_cost,
                                  std::vector<float>* applied, bool* accepted) {
    if (applied == nullptr || rows_ <= 0) {
        return 0.0;
    }
    if (static_cast<int>(solved.size()) != rows_) {
        applied->assign(solved.begin(), solved.end());
        if (accepted != nullptr) {
            *accepted = true;
        }
        return 0.0;
    }
    applied->assign(static_cast<std::size_t>(rows_),
                    std::numeric_limits<float>::quiet_NaN());

    // Historical behaviour: no state, no vote, no dead band.
    if (!config.enabled) {
        *applied = solved;
        if (accepted != nullptr) {
            *accepted = true;
        }
        return 0.0;
    }

    // 1. vote: median over the last K solves, per row.
    const int vote_k = std::max(1, config.vote_k);
    if (static_cast<int>(ring_.size()) >= vote_k) {
        ring_.erase(ring_.begin());
    }
    ring_.push_back(solved);
    while (static_cast<int>(ring_.size()) > vote_k) {
        ring_.erase(ring_.begin());
    }
    std::vector<float> voted(static_cast<std::size_t>(rows_),
                             std::numeric_limits<float>::quiet_NaN());
    std::vector<float> samples;
    samples.reserve(ring_.size());
    for (int row = 0; row < rows_; ++row) {
        samples.clear();
        for (const auto& frame : ring_) {
            const float value = frame[static_cast<std::size_t>(row)];
            if (std::isfinite(value)) {
                samples.push_back(value);
            }
        }
        if (samples.empty()) {
            continue;
        }
        std::sort(samples.begin(), samples.end());
        const std::size_t n = samples.size();
        voted[static_cast<std::size_t>(row)] =
            (n % 2 == 1) ? samples[n / 2]
                         : 0.5F * (samples[n / 2 - 1] + samples[n / 2]);
    }

    // 2. dead band: is the solved path a real improvement over the anchor?
    double solved_sum = 0.0;
    double anchor_sum = 0.0;
    const std::size_t cost_count =
        std::min(solved_cost.size(), anchor_cost.size());
    for (std::size_t i = 0; i < cost_count; ++i) {
        const double a = anchor_cost[i];
        const double b = solved_cost[i];
        if (!std::isfinite(a) || !std::isfinite(b)) {
            continue;
        }
        anchor_sum += a;
        solved_sum += b;
    }
    const double relative =
        (anchor_sum > 1e-9) ? (anchor_sum - solved_sum) / anchor_sum : 0.0;
    const bool dead_band_on = config.dead_band_tau > 0.0;
    const bool move = !dead_band_on || relative > config.dead_band_tau;

    // 3. apply / hold. A held frame keeps the last blended path (sticky), not
    // the lagging anchor: snapping back to the anchor would itself be a jump.
    if (move) {
        for (int row = 0; row < rows_; ++row) {
            const float value = voted[static_cast<std::size_t>(row)];
            if (std::isfinite(value)) {
                sticky_[static_cast<std::size_t>(row)] = value;
            }
        }
        ++accepted_frames_;
    } else {
        ++held_frames_;
    }
    // The anchor is a slow EMA of the applied path, so it trails a real move
    // instead of leading it.
    const double alpha = std::clamp(config.anchor_alpha, 0.0, 1.0);
    for (int row = 0; row < rows_; ++row) {
        const std::size_t i = static_cast<std::size_t>(row);
        if (!std::isfinite(sticky_[i])) {
            continue;
        }
        anchor_[i] = std::isfinite(anchor_[i])
                         ? static_cast<float>((1.0 - alpha) * anchor_[i] +
                                              alpha * sticky_[i])
                         : sticky_[i];
    }
    *applied = sticky_;
    if (accepted != nullptr) {
        *accepted = move;
    }
    return relative;
}

void publishDynamicSeamStatus(const DynamicSeamStatus& status) {
    g_seam_status_active.store(status.active, std::memory_order_relaxed);
    g_seam_residual.store(status.residual_baked_cut_px, std::memory_order_relaxed);
    g_seam_residual_unsupported.store(status.residual_unsupported_px,
                                      std::memory_order_relaxed);
    g_seam_path_min.store(status.path_min, std::memory_order_relaxed);
    g_seam_path_max.store(status.path_max, std::memory_order_relaxed);
}

bool lastDynamicSeamStatus(DynamicSeamStatus* status) {
    if (status == nullptr || !g_seam_status_active.load(std::memory_order_relaxed)) {
        return false;
    }
    status->active = true;
    status->residual_baked_cut_px = g_seam_residual.load(std::memory_order_relaxed);
    status->residual_unsupported_px =
        g_seam_residual_unsupported.load(std::memory_order_relaxed);
    status->path_min = g_seam_path_min.load(std::memory_order_relaxed);
    status->path_max = g_seam_path_max.load(std::memory_order_relaxed);
    return true;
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
