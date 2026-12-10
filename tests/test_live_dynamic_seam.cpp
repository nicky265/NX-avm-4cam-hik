// Dynamic-seam unit test (plan: per-frame DP seam, 20261210-2100).
//
// Three layers:
//   1. solveSeamPathCpu against an independent float64 reference (the offline
//      avm_pipeline/src/seam.py algorithm written out in the test), per row;
//   2. the CUDA DP used by the live runtime (solveSeamPathGpuForTest) against
//      solveSeamPathCpu on the same synthetic energy map, per row;
//   3. the weight rewrite contract (sum(w)==1, weight>0 -> map valid) and the
//      engine wiring: disabled == byte-identical to the previous static path,
//      enabled runs, and a scene with no seam coverage falls back to static.
//
// The CPU reference and the CPU solver are float64; the GPU DP is float32, so
// the CPU/GPU comparison allows rounding ties (<= 1 px, zero rows > 1 px).

#include "test_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include <unistd.h>

#include <opencv2/core.hpp>

#include "hikquad/calib_io.hpp"
#include "hikquad/live/dynamic_seam.hpp"
#include "hikquad/live/stitch.hpp"
#include "hikquad/live/stitch_gpu.hpp"
#include "hikquad/lut.hpp"

namespace fs = std::filesystem;
using hikquad::live::DynamicSeamConfig;
using hikquad::live::DynamicSeamStabilityConfig;
using hikquad::live::SeamStabilityState;
using hikquad::live::clampSeamPathDeviation;
using hikquad::live::SeamBandStats;
using hikquad::live::SeamPath;
using hikquad::live::SeamWeightCheck;
using hikquad::live::StitchConfig;
using hikquad::live::StitchEngine;
using hikquad::live::SyncedSet;
using hikquad::live::applySeamBandWeights;
using hikquad::live::checkSeamWeights;
using hikquad::live::solveSeamPathCpu;

namespace {

constexpr double kBig = 1e6;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// ---------------------------------------------------------------- reference
// Straightforward float64 transcription of seam.py _solve_single + the shared
// post-DP filter (interpolate over valid rows, median9, MA9, corridor clamp).
std::vector<double> referenceSolve(const std::vector<float>& energy,
                                   const std::vector<std::uint8_t>& band,
                                   const std::vector<float>& x_eq, int height, int width,
                                   int feather, double lambda, double kappa, int corridor) {
    std::vector<double> path(static_cast<std::size_t>(height), kNaN);
    std::vector<int> back(static_cast<std::size_t>(height) * width, 0);
    std::vector<int> parent(static_cast<std::size_t>(height), -1);
    std::vector<int> row_lo(static_cast<std::size_t>(height), -1);
    std::vector<int> row_hi(static_cast<std::size_t>(height), -1);
    std::vector<int> raw(static_cast<std::size_t>(height), -1);
    std::vector<int> columns(static_cast<std::size_t>(width));
    for (int x = 0; x < width; ++x) {
        columns[static_cast<std::size_t>(x)] = x;
    }
    const double half = 0.5 * feather;
    int previous_lo = -1;
    int previous_hi = -1;
    int previous_row = -1;
    std::vector<double> previous_cost;
    int last_valid_row = -1;
    for (int y = 0; y < height; ++y) {
        const std::uint8_t* band_row = &band[static_cast<std::size_t>(y) * width];
        int band_lo = -1;
        int band_hi = -1;
        for (int x = 0; x < width; ++x) {
            if (band_row[x]) {
                if (band_lo < 0) {
                    band_lo = x;
                }
                band_hi = x;
            }
        }
        if (band_lo < 0) {
            continue;
        }
        int lo = static_cast<int>(std::ceil(band_lo + half));
        int hi = static_cast<int>(std::floor(band_hi - half));
        const double center = x_eq[static_cast<std::size_t>(y)];
        if (std::isfinite(center)) {
            lo = std::max(lo, static_cast<int>(std::ceil(center - corridor)));
            hi = std::min(hi, static_cast<int>(std::floor(center + corridor)));
        }
        if (lo > hi) {
            lo = std::max(band_lo + 1, 0);
            hi = std::min(band_hi - 1, width - 1);
            if (std::isfinite(center)) {
                lo = std::max(lo, static_cast<int>(std::ceil(center - corridor)));
                hi = std::min(hi, static_cast<int>(std::floor(center + corridor)));
            }
        }
        if (lo > hi) {
            continue;
        }
        std::vector<double> cost(static_cast<std::size_t>(hi - lo + 1), 0.0);
        for (int x = lo; x <= hi; ++x) {
            const double value = energy[static_cast<std::size_t>(y) * width + x];
            if (!band_row[x] || !std::isfinite(value)) {
                cost[static_cast<std::size_t>(x - lo)] = kBig;
            } else {
                cost[static_cast<std::size_t>(x - lo)] = value;
            }
        }
        std::vector<double> best(cost.size(), 0.0);
        if (previous_cost.empty()) {
            for (int x = lo; x <= hi; ++x) {
                const double prior =
                    std::isfinite(center) ? kappa * std::abs(x - center) / std::max(1, corridor)
                                          : 0.0;
                best[static_cast<std::size_t>(x - lo)] = prior;
                back[static_cast<std::size_t>(y) * width + x] = 0;
            }
            previous_cost = cost;
            for (std::size_t i = 0; i < cost.size(); ++i) {
                previous_cost[i] += best[i];
            }
        } else {
            const int prev_lo = previous_lo;
            const int prev_hi = previous_hi;
            for (int x = lo; x <= hi; ++x) {
                double best_cost = std::numeric_limits<double>::infinity();
                int best_shift = 0;
                for (int shift = -1; shift <= 1; ++shift) {
                    const int source = x + shift;
                    double candidate = std::numeric_limits<double>::infinity();
                    if (source >= prev_lo && source <= prev_hi) {
                        candidate = previous_cost[static_cast<std::size_t>(source - prev_lo)];
                    }
                    const double penalty = shift == 0 ? 0.0 : lambda;
                    if (candidate + penalty < best_cost) {
                        best_cost = candidate + penalty;
                        best_shift = shift;
                    }
                }
                best[static_cast<std::size_t>(x - lo)] = best_cost;
                back[static_cast<std::size_t>(y) * width + x] = best_shift;
            }
            for (std::size_t i = 0; i < cost.size(); ++i) {
                cost[i] += best[i];
            }
            previous_cost = cost;
        }
        previous_lo = lo;
        previous_hi = hi;
        previous_row = y;
        row_lo[static_cast<std::size_t>(y)] = lo;
        row_hi[static_cast<std::size_t>(y)] = hi;
        parent[static_cast<std::size_t>(y)] = last_valid_row;
        last_valid_row = y;
    }
    if (last_valid_row >= 0) {
        std::size_t best_index = 0;
        double best_cost = std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < previous_cost.size(); ++i) {
            if (previous_cost[i] < best_cost) {
                best_cost = previous_cost[i];
                best_index = i;
            }
        }
        int column = previous_lo + static_cast<int>(best_index);
        int row = previous_row;
        int guard = 0;
        while (row >= 0 && guard < height + 1) {
            raw[static_cast<std::size_t>(row)] = column;
            const int shift = back[static_cast<std::size_t>(row) * width + column];
            column += shift;
            row = parent[static_cast<std::size_t>(row)];
            ++guard;
        }
    }
    // Interpolate across missing rows, then median9 + MA9 + clamp.
    std::vector<double> filled(static_cast<std::size_t>(height), kNaN);
    for (int y = 0; y < height; ++y) {
        if (raw[static_cast<std::size_t>(y)] >= 0) {
            filled[static_cast<std::size_t>(y)] = raw[static_cast<std::size_t>(y)];
        }
    }
    int first = -1;
    for (int y = 0; y < height; ++y) {
        if (std::isfinite(filled[static_cast<std::size_t>(y)])) {
            first = y;
            break;
        }
    }
    if (first >= 0) {
        int last = height - 1;
        for (int y = height - 1; y >= 0; --y) {
            if (std::isfinite(filled[static_cast<std::size_t>(y)])) {
                last = y;
                break;
            }
        }
        for (int y = 0; y < first; ++y) {
            filled[static_cast<std::size_t>(y)] = filled[static_cast<std::size_t>(first)];
        }
        for (int y = last + 1; y < height; ++y) {
            filled[static_cast<std::size_t>(y)] = filled[static_cast<std::size_t>(last)];
        }
        for (int y = first + 1; y <= last; ++y) {
            if (std::isfinite(filled[static_cast<std::size_t>(y)])) {
                continue;
            }
            int upper = y;
            while (upper <= last && !std::isfinite(filled[static_cast<std::size_t>(upper)])) {
                ++upper;
            }
            const int lower = y - 1;
            const double a = filled[static_cast<std::size_t>(lower)];
            const double b = filled[static_cast<std::size_t>(upper)];
            for (int fill = lower + 1; fill < upper; ++fill) {
                const double t = static_cast<double>(fill - lower) / (upper - lower);
                filled[static_cast<std::size_t>(fill)] = a + t * (b - a);
            }
            y = upper;
        }
    }
    const auto median_window = [&](const std::vector<double>& in, int y) {
        std::vector<double> window;
        for (int k = -4; k <= 4; ++k) {
            window.push_back(in[static_cast<std::size_t>(std::clamp(y + k, 0, height - 1))]);
        }
        std::sort(window.begin(), window.end());
        return window[4];
    };
    std::vector<double> median(static_cast<std::size_t>(height), kNaN);
    for (int y = 0; y < height; ++y) {
        if (std::isfinite(filled[static_cast<std::size_t>(y)])) {
            median[static_cast<std::size_t>(y)] = median_window(filled, y);
        }
    }
    for (int y = 0; y < height; ++y) {
        if (!std::isfinite(median[static_cast<std::size_t>(y)])) {
            continue;
        }
        double sum = 0.0;
        int count = 0;
        for (int k = -4; k <= 4; ++k) {
            const int ry = std::clamp(y + k, 0, height - 1);
            if (std::isfinite(median[static_cast<std::size_t>(ry)])) {
                sum += median[static_cast<std::size_t>(ry)];
                ++count;
            }
        }
        double value = count > 0 ? sum / count : median[static_cast<std::size_t>(y)];
        if (std::isfinite(x_eq[static_cast<std::size_t>(y)])) {
            const double center = x_eq[static_cast<std::size_t>(y)];
            value = std::clamp(value, center - corridor, center + corridor);
        }
        path[static_cast<std::size_t>(y)] = std::clamp(value, 0.0, static_cast<double>(width - 1));
    }
    // Offline solve_seam marks rows without any band cell as missing (NaN).
    for (int y = 0; y < height; ++y) {
        bool has_band = false;
        for (int x = 0; x < width; ++x) {
            has_band = has_band || band[static_cast<std::size_t>(y) * width + x] != 0;
        }
        if (!has_band) {
            path[static_cast<std::size_t>(y)] = kNaN;
        }
    }
    return path;
}

// -------------------------------------------------------------- synthetic map
struct Synthetic {
    int rows = 0;
    int cols = 0;
    std::vector<float> energy;
    std::vector<std::uint8_t> band;
    std::vector<float> x_eq;
};

Synthetic makeSynthetic(int rows, int cols, int band_lo, int band_hi, int x_eq_value,
                        int hole_begin, int hole_end, int dip_shift) {
    Synthetic s;
    s.rows = rows;
    s.cols = cols;
    s.energy.assign(static_cast<std::size_t>(rows) * cols, 0.0F);
    s.band.assign(static_cast<std::size_t>(rows) * cols, 0);
    s.x_eq.assign(static_cast<std::size_t>(rows), static_cast<float>(x_eq_value));
    for (int y = 0; y < rows; ++y) {
        for (int x = band_lo; x <= band_hi; ++x) {
            s.band[static_cast<std::size_t>(y) * cols + x] = 1;
            // Texture: a bright dip that drifts right with y, plus mild noise;
            // the DP must follow the dip.
            const int center = band_lo + dip_shift + y / 8;
            const double distance = std::abs(x - center);
            s.energy[static_cast<std::size_t>(y) * cols + x] =
                static_cast<float>(distance);
        }
        if (y >= hole_begin && y < hole_end) {
            for (int x = 0; x < cols; ++x) {
                s.band[static_cast<std::size_t>(y) * cols + x] = 0;
            }
        }
    }
    return s;
}

void comparePaths(const char* label, const std::vector<double>& expected,
                  const std::vector<float>& actual, int rows) {
    int compared = 0;
    int nan_mismatch = 0;
    int over_limit = 0;
    double max_abs = 0.0;
    for (int y = 0; y < rows; ++y) {
        const bool expected_nan = !std::isfinite(expected[static_cast<std::size_t>(y)]);
        const bool actual_nan = !std::isfinite(actual[static_cast<std::size_t>(y)]);
        if (expected_nan || actual_nan) {
            nan_mismatch += (expected_nan != actual_nan) ? 1 : 0;
            continue;
        }
        ++compared;
        const double delta =
            std::abs(expected[static_cast<std::size_t>(y)] -
                     static_cast<double>(actual[static_cast<std::size_t>(y)]));
        max_abs = std::max(max_abs, delta);
        over_limit += delta > 1.0 ? 1 : 0;
    }
    std::printf("  %-28s rows=%d nan_mismatch=%d max|delta|=%.4f rows>1px=%d\n", label,
                compared, nan_mismatch, max_abs, over_limit);
    CHECK_MSG(over_limit == 0, std::string(label) + " has rows differing by more than 1 px");
    CHECK_MSG(nan_mismatch == 0, std::string(label) + " disagrees on the rows with no band");
}

// Unit: the pixel <-> grid-cell contract and the DP row window. Regression
// for "dynamic seam never moves": the DP window used to be derived by
// subtracting `feather/2` *pixels* from a *cell* index, so a 16 px band on a
// 1/4 grid collapsed to +-1 cell and every frame converged to the same column.
void runConversionChecks() {
    std::printf("pixel<->cell unit conversion\n");
    using hikquad::live::computeSeamRowBounds;
    using hikquad::live::seamPxToCells;

    CHECK(seamPxToCells(16, 4, true) == 4);   // ceil(16/4)
    CHECK(seamPxToCells(16, 4, false) == 4);  // floor(16/4)
    CHECK(seamPxToCells(16, 8, true) == 2);
    CHECK(seamPxToCells(17, 4, true) == 5);   // conservative round-up
    CHECK(seamPxToCells(96, 4, false) == 24);
    CHECK(seamPxToCells(96, 3, false) == 32);
    CHECK(seamPxToCells(0, 4, true) == 0);
    // Round-trip: 2 cells on a 1/4 grid are exactly one 8 px half-feather.
    CHECK(seamPxToCells(16, 2 * 4, true) * 4 == 8);

    constexpr int kRows = 4;
    constexpr int kCols = 480;  // 1920 px / 4
    std::vector<std::uint8_t> band(static_cast<std::size_t>(kRows) * kCols, 0);
    std::vector<float> x_eq(kRows, 100.0F);
    std::vector<int> low;
    std::vector<int> high;
    int pinned = 0;
    int empty = 0;

    // Wide geometric support (the new corridor source), baked seam at cell 100:
    // feather 16 px -> 2 cells inset each side, corridor 96 px -> 24 cells.
    for (int r = 0; r < kRows; ++r) {
        for (int c = 64; c <= 371; ++c) {
            band[static_cast<std::size_t>(r) * kCols + c] = 1;
        }
    }
    computeSeamRowBounds(band.data(), x_eq.data(), kRows, kCols, 16, 96, 4, &low, &high, &pinned,
                         &empty);
    CHECK(pinned == 0);
    CHECK(empty == 0);
    for (int r = 0; r < kRows; ++r) {
        // center +- corridor, intersected with the support inset by 2 cells.
        CHECK(low[static_cast<std::size_t>(r)] == 76);
        CHECK(high[static_cast<std::size_t>(r)] == 124);
        CHECK(high[static_cast<std::size_t>(r)] - low[static_cast<std::size_t>(r)] + 1 == 49);
    }

    // Old-code regression: a 16 px *baked band* (4 cells wide) must now pin to a
    // single column instead of silently becoming a +-1 cell window. The window
    // comes from the support band, not from the baked hard cut.
    std::fill(band.begin(), band.end(), 0);
    for (int r = 0; r < kRows; ++r) {
        for (int c = 98; c <= 101; ++c) {
            band[static_cast<std::size_t>(r) * kCols + c] = 1;
        }
    }
    pinned = 0;
    empty = 0;
    computeSeamRowBounds(band.data(), x_eq.data(), kRows, kCols, 16, 96, 4, &low, &high, &pinned,
                         &empty);
    for (int r = 0; r < kRows; ++r) {
        CHECK(low[static_cast<std::size_t>(r)] == 100);
        CHECK(high[static_cast<std::size_t>(r)] == 100);
    }
    CHECK(pinned == kRows);

    // Empty support intersection: hard cut at x_eq, counted, never skipped.
    std::fill(band.begin(), band.end(), 0);
    pinned = 0;
    empty = 0;
    computeSeamRowBounds(band.data(), x_eq.data(), kRows, kCols, 16, 96, 4, &low, &high, &pinned,
                         &empty);
    for (int r = 0; r < kRows; ++r) {
        CHECK(low[static_cast<std::size_t>(r)] == 100);
        CHECK(high[static_cast<std::size_t>(r)] == 100);
    }
    CHECK(empty == kRows);
    CHECK(pinned == 0);
}

void runSolverChecks() {
    std::printf("solveSeamPathCpu vs reference, then CUDA DP vs CPU\n");
    struct Case {
        const char* name;
        Synthetic map;
        int feather;
        int corridor;
    };
    const Case cases[] = {
        {"contiguous band", makeSynthetic(96, 128, 40, 88, 64, -1, -1, 0), 8, 24},
        {"drifting dip", makeSynthetic(96, 128, 40, 88, 64, -1, -1, 6), 8, 24},
        {"band hole", makeSynthetic(96, 128, 40, 88, 64, 30, 50, 6), 8, 24},
        {"corridor caged", makeSynthetic(96, 128, 40, 88, 64, -1, -1, 18), 8, 12},
    };
    const bool gpu = hikquad::live::gpuStitchAvailable();
    for (const Case& c : cases) {
        const SeamPath cpu = solveSeamPathCpu(c.map.energy, c.map.band, c.map.x_eq, c.map.rows,
                                              c.map.cols, c.feather, 0.05, 0.05, c.corridor);
        std::string error;
        const std::vector<double> reference = referenceSolve(
            c.map.energy, c.map.band, c.map.x_eq, c.map.rows, c.map.cols, c.feather, 0.05, 0.05,
            c.corridor);
        comparePaths((std::string(c.name) + " cpu").c_str(), reference, cpu.path, c.map.rows);
        if (!gpu) {
            continue;
        }
        SeamPath device;
        const bool ok = hikquad::live::solveSeamPathGpuForTest(
            c.map.energy, c.map.band, c.map.x_eq, c.map.rows, c.map.cols, c.feather, 0.05, 0.05,
            c.corridor, &device, &error);
        CHECK_MSG(ok, std::string(c.name) + ": GPU DP failed: " + error);
        comparePaths((std::string(c.name) + " gpu").c_str(), reference, device.path, c.map.rows);
    }
}

// ------------------------------------------------------------- weight rewrite
void runWeightChecks() {
    std::printf("weight rewrite contract\n");
    constexpr int kOutW = 64;
    constexpr int kOutH = 16;
    constexpr int kFeather = 8;
    constexpr float kCenter = 32.0F;
    const auto make_planes = [&](std::vector<cv::Mat>* weights,
                                 std::vector<cv::Mat>* masks) {
        weights->clear();
        masks->clear();
        for (int camera = 0; camera < 2; ++camera) {
            cv::Mat weight(kOutH, kOutW, CV_32F);
            cv::Mat valid(kOutH, kOutW, CV_8U, cv::Scalar(255));
            for (int y = 0; y < kOutH; ++y) {
                for (int x = 0; x < kOutW; ++x) {
                    const float t = std::clamp(
                        (static_cast<float>(x) - (kCenter - kFeather / 2)) / kFeather, 0.0F, 1.0F);
                    weight.at<float>(y, x) = (camera == 0) ? 1.0F - t : t;
                }
            }
            weights->push_back(weight);
            masks->push_back(valid);
        }
    };
    std::vector<cv::Mat> static_weights;
    std::vector<cv::Mat> masks;
    make_planes(&static_weights, &masks);
    std::vector<cv::Mat> scratch = static_weights;
    std::vector<float> path(static_cast<std::size_t>(kOutH), 34.0F);
    const SeamBandStats stats = applySeamBandWeights(&scratch, masks, static_weights, 0, 1, path,
                                                      kFeather);
    CHECK_MSG(stats.pixels_written > 0, "weight rewrite touched no pixels");
    double max_sum_error = 0.0;
    for (int y = 0; y < kOutH; ++y) {
        for (int x = 0; x < kOutW; ++x) {
            const double sum = static_cast<double>(scratch[0].at<float>(y, x)) +
                               static_cast<double>(scratch[1].at<float>(y, x));
            max_sum_error = std::max(max_sum_error, std::abs(sum - 1.0));
        }
    }
    std::printf("  sum(w) max error %.3e over %d pixels (%.1f px written/row)\n", max_sum_error,
                kOutW * kOutH, static_cast<double>(stats.pixels_written) / kOutH);
    CHECK_MSG(max_sum_error < 1e-4, "dynamic weights do not sum to 1");
    const SeamWeightCheck good = checkSeamWeights(scratch, masks, static_weights, 0, 1, path,
                                                 kFeather);
    CHECK_MSG(good.ok, "checkSeamWeights rejects a correct rewrite");

    // Corrupt one pixel: weight > 0 where the map is invalid. The guard must
    // report it instead of silently blending an out-of-range sample.
    std::vector<cv::Mat> corrupted = scratch;
    corrupted[1].at<float>(2, 34) = 0.25F;
    corrupted[0].at<float>(2, 34) = 0.75F;
    masks[1].at<std::uint8_t>(2, 34) = 0;
    const SeamWeightCheck bad = checkSeamWeights(corrupted, masks, static_weights, 0, 1, path,
                                                kFeather);
    CHECK_MSG(!bad.ok, "checkSeamWeights missed a weight on an invalid map pixel");
    CHECK_MSG(bad.bad_map > 0, "checkSeamWeights did not count the invalid-map pixel");

    // A seam that vanished (all NaN) must restore the static planes, which is
    // the same route the runtime takes on a solver failure.
    std::vector<cv::Mat> restored = static_weights;
    for (auto& plane : restored) {
        plane.setTo(0.0F);
    }
    std::vector<float> missing(static_cast<std::size_t>(kOutH), std::numeric_limits<float>::quiet_NaN());
    (void)applySeamBandWeights(&restored, masks, static_weights, 0, 1, missing, kFeather);
    CHECK_MSG(cv::norm(restored[0], static_weights[0], cv::NORM_INF) == 0.0,
              "a vanished seam did not keep the static weights");
}

// ------------------------------------------------ baked-cut union + row clamp
void runUnionChecks() {
    std::printf("baked-cut union rewrite\n");
    constexpr int kW = 160;
    constexpr int kH = 12;
    constexpr int kFeather = 16;
    constexpr int kBakedCut = 50;  // baked 0.5 crossing, 16 px ramp
    constexpr float kNewPath = 110.0F;

    std::vector<cv::Mat> base(2);
    std::vector<cv::Mat> masks(2);
    for (int camera = 0; camera < 2; ++camera) {
        base[static_cast<std::size_t>(camera)] = cv::Mat(kH, kW, CV_32F);
        masks[static_cast<std::size_t>(camera)] = cv::Mat(kH, kW, CV_8U, cv::Scalar(255));
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                const float t = std::clamp(
                    (static_cast<float>(x) - (kBakedCut - kFeather / 2)) / kFeather, 0.0F,
                    1.0F);
                base[static_cast<std::size_t>(camera)].at<float>(y, x) =
                    camera == 0 ? 1.0F - t : t;
            }
        }
    }
    std::vector<cv::Mat> live = base;
    std::vector<float> path(static_cast<std::size_t>(kH), kNewPath);
    std::vector<int> cut_lo(static_cast<std::size_t>(kH), kBakedCut);
    std::vector<int> cut_hi(static_cast<std::size_t>(kH), kBakedCut);
    const SeamBandStats stats = applySeamBandWeights(&live, masks, base, 0, 1, path, kFeather,
                                                     cut_lo.data(), cut_hi.data());
    CHECK_MSG(stats.pixels_written > 0, "union rewrite touched no pixels");

    double max_sum_error = 0.0;
    int baked_blend_left = 0;
    int new_ramp = 0;
    for (int y = 0; y < kH; ++y) {
        for (int x = 0; x < kW; ++x) {
            const float a = live[0].at<float>(y, x);
            const float b = live[1].at<float>(y, x);
            max_sum_error = std::max(max_sum_error, std::abs(static_cast<double>(a + b) - 1.0));
            // Baked ramp columns are all outside the new feather band: they
            // must be pure 0/1 now (the old 16 px blend is flattened).
            if (x >= kBakedCut - kFeather / 2 && x <= kBakedCut + kFeather / 2 &&
                std::abs(static_cast<float>(x) - kNewPath) > kFeather / 2 + 4) {
                if ((a > 1e-4F && a < 1.0F - 1e-4F)) {
                    ++baked_blend_left;
                }
            }
            if (std::abs(static_cast<float>(x) - kNewPath) <= kFeather / 2 &&
                a > 1e-4F && a < 1.0F - 1e-4F) {
                ++new_ramp;
            }
        }
    }
    std::printf("  sum(w) max error %.3e, baked blend pixels left=%d, new ramp pixels=%d\n",
                max_sum_error, baked_blend_left, new_ramp);
    CHECK_MSG(max_sum_error < 1e-4, "union rewrite breaks sum(w)==1");
    CHECK_MSG(baked_blend_left == 0, "baked feather blend survived the union rewrite");
    CHECK_MSG(new_ramp > 0, "union rewrite removed the new path feather");
    const SeamWeightCheck good =
        checkSeamWeights(live, masks, base, 0, 1, path, kFeather);
    CHECK_MSG(good.ok, "checkSeamWeights rejects the union rewrite");

    // Row clamp: a sharp band step must be limited to row_smooth_cells cells.
    std::printf("row-direction clamp\n");
    constexpr int kRows = 48;
    constexpr int kCols = 128;
    std::vector<float> raw(static_cast<std::size_t>(kRows), 40.0F);
    for (int y = 24; y < kRows; ++y) {
        raw[static_cast<std::size_t>(y)] = 80.0F;
    }
    std::vector<float> xeq(static_cast<std::size_t>(kRows), 60.0F);
    std::vector<float> clamped;
    hikquad::live::filterSeamPath(raw.data(), kRows, kCols, xeq.data(), 60, &clamped, 2);
    float max_jump = 0.0F;
    for (int y = 1; y < kRows; ++y) {
        max_jump = std::max(max_jump, std::fabs(clamped[static_cast<std::size_t>(y)] -
                                                clamped[static_cast<std::size_t>(y - 1)]));
    }
    std::printf("  max adjacent row jump %.3f cells (limit 2)\n", max_jump);
    CHECK_MSG(max_jump <= 2.0F + 1e-4F, "row_smooth_cells did not clamp the path");

    std::vector<float> unclamped;
    hikquad::live::filterSeamPath(raw.data(), kRows, kCols, xeq.data(), 60, &unclamped, 0);
    float raw_jump = 0.0F;
    for (int y = 1; y < kRows; ++y) {
        raw_jump = std::max(raw_jump, std::fabs(unclamped[static_cast<std::size_t>(y)] -
                                                unclamped[static_cast<std::size_t>(y - 1)]));
    }
    CHECK_MSG(raw_jump > 2.0F, "row clamp test input does not exercise the clamp");
}

// ---------------------------------------------------------------- gameplay
constexpr int kSrcW = 128;
constexpr int kSrcH = 64;
constexpr int kOutW = 64;
constexpr int kOutH = 32;

struct Scene {
    std::string dir;
    bool empty_second_camera = false;
};

void writeIntrinsics(const Scene& scene, int camera) {
    hikquad::Intrinsics intrinsics;
    intrinsics.width = kSrcW;
    intrinsics.height = kSrcH;
    intrinsics.K = cv::Mat::eye(3, 3, CV_64F);
    intrinsics.K.at<double>(0, 0) = 0.7 * kSrcW;
    intrinsics.K.at<double>(1, 1) = 0.7 * kSrcW;
    intrinsics.K.at<double>(0, 2) = 0.5 * kSrcW;
    intrinsics.K.at<double>(1, 2) = 0.5 * kSrcH;
    intrinsics.D = cv::Mat::zeros(1, 4, CV_64F);
    hikquad::writeIntrinsicsYml(
        (fs::path(scene.dir) / ("camera_" + std::to_string(camera)) / "intrinsics.yml").string(),
        intrinsics);
}

Scene makeScene(const std::string& name, bool empty_second_camera) {
    Scene scene;
    scene.dir = (fs::temp_directory_path() / ("hikquad_dynamic_seam_" + name + "_" +
                                              std::to_string(::getpid())))
                    .string();
    scene.empty_second_camera = empty_second_camera;
    std::error_code ec;
    fs::remove_all(scene.dir, ec);
    fs::create_directories(scene.dir, ec);
    for (int camera = 0; camera < 2; ++camera) {
        const fs::path dir = fs::path(scene.dir) / ("camera_" + std::to_string(camera));
        fs::create_directories(dir, ec);
        writeIntrinsics(scene, camera);
        hikquad::Lut lut;
        lut.width = kOutW;
        lut.height = kOutH;
        lut.mapx = cv::Mat(kOutH, kOutW, CV_32F);
        lut.mapy = cv::Mat(kOutH, kOutW, CV_32F);
        lut.weight = cv::Mat(kOutH, kOutW, CV_32F);
        for (int y = 0; y < kOutH; ++y) {
            for (int x = 0; x < kOutW; ++x) {
                lut.mapx.at<float>(y, x) = static_cast<float>(2 * x + 1);
                lut.mapy.at<float>(y, x) = static_cast<float>(2 * y + 1);
                const float t = std::clamp((static_cast<float>(x) - 28.0F) / 8.0F, 0.0F, 1.0F);
                lut.weight.at<float>(y, x) = (camera == 0) ? 1.0F - t : t;
            }
        }
        if (empty_second_camera && camera == 1) {
            lut.weight.setTo(0.0F);
        }
        hikquad::writeLutBin((dir / "lut.bin").string(), lut, camera);
        hikquad::writeWeightBin((dir / "weight.bin").string(), lut.weight, camera);
    }
    return scene;
}

StitchConfig makeConfig(const Scene& scene, bool dynamic) {
    StitchConfig config;
    config.camera_count = 2;
    config.source_width = kSrcW;
    config.source_height = kSrcH;
    config.out_width = kOutW;
    config.out_height = kOutH;
    config.calibration_dir = scene.dir;
    config.lut_dir = "";
    config.dynamic_seam.enabled = dynamic;
    config.dynamic_seam.grid_div = 2;
    config.dynamic_seam.corridor_px = 16;
    config.dynamic_seam.feather_px = 8;
    config.dynamic_seam.interval_frames = 1;
    config.dynamic_seam.delay_frames = 0;
    return config;
}

SyncedSet makeFrames(int frame_index) {
    SyncedSet set;
    set.pair_ok = true;
    for (int camera = 0; camera < 2; ++camera) {
        hikquad::live::Frame frame;
        frame.camera_index = camera;
        frame.serial = "SIM" + std::to_string(camera);
        frame.width = kSrcW;
        frame.height = kSrcH;
        frame.format = hikquad::live::PixelFormat::BGR8;
        frame.raw = cv::Mat(kSrcH, kSrcW, CV_8UC3);
        for (int y = 0; y < kSrcH; ++y) {
            for (int x = 0; x < kSrcW; ++x) {
                // Texture so the DP has a real gradient to follow, and a slow
                // horizontal drift between frames.
                const int v = (x + 2 * frame_index) / 3 % 2 == 0 ? 40 : 200;
                frame.raw.at<cv::Vec3b>(y, x) =
                    cv::Vec3b(static_cast<std::uint8_t>(v + camera * 7),
                              static_cast<std::uint8_t>(v), static_cast<std::uint8_t>(255 - v));
            }
        }
        set.frames.push_back(std::move(frame));
    }
    return set;
}

bool configure(StitchEngine& engine, const StitchConfig& config) {
    std::string error;
    if (!engine.configure(config, &error)) {
        std::cerr << "configure failed: " << error << "\n";
        return false;
    }
    return true;
}

void runEngineChecks() {
    std::printf("engine wiring\n");
    const Scene scene = makeScene("coverage", false);
    std::unique_ptr<StitchEngine> cpu = hikquad::live::createCpuStitchEngine();
    CHECK(cpu != nullptr);
    CHECK(configure(*cpu, makeConfig(scene, false)));
    SyncedSet frame = makeFrames(0);
    cv::Mat static_out;
    CHECK(cpu->stitch(frame, static_out, nullptr));
    cv::Mat second_static;
    CHECK(cpu->stitch(frame, second_static, nullptr));
    CHECK_MSG(cv::norm(static_out, second_static, cv::NORM_INF) == 0.0,
              "static CPU output is not deterministic");

    // dynamic_seam on the CPU engine is a configuration error, not a crash.
    std::string error;
    CHECK_MSG(!cpu->configure(makeConfig(scene, true), &error),
              "CPU engine accepted dynamic_seam");
    CHECK_MSG(error.find("backend=gpu") != std::string::npos,
              "CPU engine error does not mention the GPU requirement: " + error);

    const bool gpu = hikquad::live::gpuStitchAvailable();
    if (!gpu) {
        std::printf("  GPU unavailable (%s); skipping GPU equality checks\n",
                    hikquad::live::gpuStitchUnavailableReason().c_str());
        return;
    }
    auto gpu_disabled = hikquad::live::createGpuStitchEngine({});
    CHECK(gpu_disabled != nullptr);
    CHECK(configure(*gpu_disabled, makeConfig(scene, false)));
    cv::Mat gpu_static;
    CHECK(gpu_disabled->stitch(frame, gpu_static, nullptr));
    CHECK_MSG(cv::norm(static_out, gpu_static, cv::NORM_INF) == 0.0,
              "GPU static output differs from the CPU static output");

    auto gpu_dynamic = hikquad::live::createGpuStitchEngine({});
    CHECK(gpu_dynamic != nullptr);
    CHECK(configure(*gpu_dynamic, makeConfig(scene, true)));
    for (int i = 0; i < 4; ++i) {
        const SyncedSet current = makeFrames(i);
        cv::Mat dynamic_out;
        CHECK_MSG(gpu_dynamic->stitch(current, dynamic_out, &error),
                  std::string("dynamic stitch failed: ") + error);
        CHECK(dynamic_out.size() == static_out.size());
    }

    // No seam coverage (camera 1 weight is zero everywhere -> no band, no
    // x_eq): the runtime has nothing to rewrite and must keep the static table.
    const Scene empty = makeScene("nocoverage", true);
    cv::Mat static_empty;
    CHECK(cpu->configure(makeConfig(empty, false), &error));
    CHECK(cpu->stitch(makeFrames(0), static_empty, &error));
    auto gpu_empty = hikquad::live::createGpuStitchEngine({});
    CHECK(gpu_empty != nullptr);
    CHECK(configure(*gpu_empty, makeConfig(empty, true)));
    cv::Mat dynamic_empty;
    CHECK_MSG(gpu_empty->stitch(makeFrames(0), dynamic_empty, &error),
              std::string("no-coverage dynamic stitch failed: ") + error);
    CHECK_MSG(cv::norm(static_empty, dynamic_empty, cv::NORM_INF) == 0.0,
              "dynamic_seam without a usable seam changed the output (fallback broken)");
}


// ---------------------------------------------------------------- stability
// Three layers: anchor EMA, dead-band acceptance, K-frame median vote, plus the
// hard clamp. These are pure CPU semantics, so they are checked without CUDA.
void runStabilityChecks() {
    const std::vector<float> baked{10.0F, 10.0F, 10.0F, 10.0F};
    const std::vector<float> anchor_cost{10.0F, 10.0F, 10.0F, 10.0F};

    // Disabled: the solved path passes through untouched, no state kept.
    {
        SeamStabilityState state;
        state.reset(4, baked);
        DynamicSeamStabilityConfig cfg;  // enabled == false
        std::vector<float> applied;
        std::vector<float> solved{3.0F, 4.0F, 5.0F, 6.0F};
        std::vector<float> solved_cost{1.0F, 1.0F, 1.0F, 1.0F};
        state.update(cfg, solved, solved_cost, anchor_cost, &applied);
        CHECK(applied == solved);
        CHECK(state.anchor() == baked);
    }

    // Anchor EMA + dead band accept: a 10% energy win moves and the anchor
    // follows at alpha. A second frame with no win holds the anchor.
    {
        SeamStabilityState state;
        state.reset(4, baked);
        DynamicSeamStabilityConfig cfg;
        cfg.enabled = true;
        cfg.anchor_alpha = 0.5;
        cfg.dead_band_tau = 0.03;
        cfg.vote_k = 1;
        std::vector<float> applied;
        std::vector<float> solved{14.0F, 14.0F, 14.0F, 14.0F};
        std::vector<float> solved_cost{5.0F, 5.0F, 5.0F, 5.0F};  // 50% win
        const double gain = state.update(cfg, solved, solved_cost, anchor_cost, &applied);
        CHECK(gain > 0.45 && gain < 0.55);
        CHECK(applied == solved);
        for (float value : state.anchor()) {
            CHECK_MSG(std::fabs(value - 12.0F) < 1e-6F, "anchor EMA must be 12");
        }
        // No improvement -> hold the anchor, not the solved path.
        std::vector<float> noisy{12.5F, 12.5F, 12.5F, 12.5F};
        std::vector<float> worse_cost{9.9F, 9.9F, 9.9F, 9.9F};
        bool accepted = true;
        const std::vector<float> anchor_now{10.0F, 10.0F, 10.0F, 10.0F};
        const double held = state.update(cfg, noisy, worse_cost, anchor_now, &applied, &accepted);
        CHECK(!accepted);
        CHECK(held < cfg.dead_band_tau);
        for (float value : applied) {
            CHECK_MSG(std::fabs(value - 14.0F) < 1e-6F,
                      "dead band must hold the last applied path, not snap to the anchor");
        }
        // The anchor is the EMA of the *final* path (which stayed at 14), not
        // of the rejected solve, so it keeps trailing toward the held path.
        for (float value : state.anchor()) {
            CHECK_MSG(std::fabs(value - 13.0F) < 1e-6F,
                      "a held frame must keep the anchor on the final-path EMA");
        }
    }

    // Vote: K=3, alpha=1. Two old samples + one outlier -> median keeps 10.
    {
        SeamStabilityState state;
        state.reset(1, {10.0F});
        DynamicSeamStabilityConfig cfg;
        cfg.enabled = true;
        cfg.anchor_alpha = 1.0;
        cfg.dead_band_tau = 0.0;  // always accept
        cfg.vote_k = 3;
        std::vector<float> applied;
        std::vector<float> cost{1.0F};
        state.update(cfg, {10.0F}, cost, cost, &applied);
        state.update(cfg, {10.0F}, cost, cost, &applied);
        state.update(cfg, {14.0F}, cost, cost, &applied);
        CHECK_MSG(std::fabs(applied[0] - 10.0F) < 1e-6F,
                  "one outlier in three frames must not move the median path");
        state.update(cfg, {14.0F}, cost, cost, &applied);
        state.update(cfg, {14.0F}, cost, cost, &applied);
        CHECK_MSG(std::fabs(applied[0] - 14.0F) < 1e-6F,
                  "a sustained move must pass the vote within K frames");
    }

    // Responsiveness: a sustained 12 px move must land within 15 frames even
    // with the K-frame median vote held on (acceptance criterion).
    {
        SeamStabilityState state;
        state.reset(1, {10.0F});
        DynamicSeamStabilityConfig cfg;
        cfg.enabled = true;
        cfg.anchor_alpha = 0.03;
        cfg.dead_band_tau = 0.03;
        cfg.vote_k = 5;
        std::vector<float> applied;
        std::vector<float> cheap{1.0F};
        std::vector<float> pricey{10.0F};
        for (int i = 0; i < 5; ++i) {
            state.update(cfg, {10.0F}, cheap, cheap, &applied);
        }
        int settle = -1;
        for (int i = 0; i < 30; ++i) {
            state.update(cfg, {22.0F}, cheap, pricey, &applied);
            if (settle < 0 && std::fabs(applied[0] - 22.0F) < 0.5F) {
                settle = i + 1;
            }
        }
        std::printf("  vote settle frames after a 12 px move: %d\n", settle);
        CHECK_MSG(settle > 0 && settle <= 15,
                  "a real move must settle within 15 frames (K=5 vote)");
    }

    // Hard clamp: never farther than anchor_px_max from the baked locus.
    {
        std::vector<float> path{0.0F, 10.0F, 100.0F, kNaN};
        const std::vector<float> baked_path{0.0F, 10.0F, 0.0F, 50.0F};
        clampSeamPathDeviation(&path, baked_path, 5.0F);
        CHECK(path[0] == 0.0F);
        CHECK(path[1] == 10.0F);
        CHECK(path[2] == 5.0F);
        CHECK(std::isnan(path[3]));
    }
}

}  // namespace

int main() {
    try {
        runConversionChecks();
        runSolverChecks();
        runWeightChecks();
        runUnionChecks();
        runEngineChecks();
        runStabilityChecks();
    } catch (const std::exception& e) {
        std::cerr << "FAILED: " << e.what() << "\n";
        return 1;
    }
    return test::finish("test_live_dynamic_seam");
}
