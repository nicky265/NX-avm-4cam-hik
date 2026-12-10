// Per-frame dynamic seam finding for the live pipeline (default: disabled).
//
// Online counterpart of avm_pipeline/src/seam.py + weights.py:
//   * the DP is the exact `_solve_single` algorithm (same band inset, |dx|<=1
//     penalty lambda, soft prior kappa, hard corridor, band-less rows, median9 +
//     MA9 + corridor clip), ported to double precision;
//   * weights use the offline hard-cut feather semantics: inside the band both
//     cameras are valid and w_a = 1-t, w_b = t with
//     t = clip((x - (x_s - N/2)) / N, 0, 1); outside the band the static
//     (partition-of-unity) weights are kept.
//
// Units: the solver runs on a 1/grid_div grid. `path` columns are grid columns
// (offline convention: x_eq is also divided by grid_div). The runtime maps a
// grid column c back to the full-resolution seam centre x_s = c*grid_div +
// grid_div/2 before synthesising weights.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace hikquad::live {

/// `stitch.dynamic_seam.energy{}` in the live JSON config.
struct DynamicSeamEnergyConfig {
    /// Fixed combination weights. `w_disparity` only matters when a baked
    /// disparity field is loaded (`disp_bin`); without one it is ignored.
    double w_color = 0.4;
    double w_grad = 0.4;
    double w_disparity = 0.2;
    /// Gaussian width of the offline Ed term. The baked field is stored at
    /// sigma_d_px=24; a different value rescales it on load, it does not
    /// re-measure the scene.
    double sigma_d_px = 24.0;
    /// Offline-calibrated fixed normalisation (`seam_energy_norm.json` from
    /// avm_pipeline/tools/dynenergy_calib.py): per-pair p5/p95 constants for
    /// the colour and gradient terms on the 1/grid_div grid. Empty -> legacy
    /// per-frame scaling plus one WARN.
    std::string norm_json;
    /// Offline baked static disparity field (`seam_disparity.bin`, uint8 planes,
    /// 1/grid_div grid, one plane per seam pair). Empty -> no disparity term.
    /// This is deliberately a STATIC offline field: the dynablate ablation
    /// measured that a per-frame match adds jitter (p95 175 -> 211 px) without
    /// improving alignment.
    std::string disp_bin;
    /// False forces the legacy energy scale even when norm_json is set.
    bool use_fixed_norm = true;
    /// Step-matched comparison: camera a (the left one) is read this many grid
    /// cells to the LEFT of the candidate column and camera b as many to the
    /// right, on 5x5 (17 px) box means. 0 compares the same column (no step
    /// matching). Offline this was the largest single win.
    int step_shift_cells = 1;
};

/// `stitch.dynamic_seam.stability{}` in the live JSON config. Three layers that
/// turn the per-frame DP into a sticky seam. Every layer defaults to "off":
/// `enabled==false` reproduces the historical per-frame behaviour exactly.
struct DynamicSeamStabilityConfig {
    /// Master switch. When false the runtime does not even copy the stability
    /// state to the GPU, so the output is byte-identical to the old path.
    bool enabled = false;
    /// Slow anchor: anchor(row) = (1-alpha)*anchor(row) + alpha*voted(row) after
    /// an accepted move. 0.02-0.05 is the useful range (larger = less sticky).
    double anchor_alpha = 0.03;
    /// Cost added to every DP cell: lambda_anchor*|col - anchor(row)|. This is
    /// a prior like lambda_t, not a clamp: it biases the solve toward the
    /// anchor without forbidding a real move.
    double anchor_lambda = 0.10;
    /// Dead band: a new path is accepted only when its data energy improves on
    /// the anchor's by more than this RELATIVE fraction; otherwise the anchor
    /// is held (the seam does not move). <= 0 disables the dead band (every
    /// solve is accepted). 0.03 = 3%.
    double dead_band_tau = 0.03;
    /// Vote: median over the last K solved paths (per row, before the anchor
    /// update). 1 = off (median of one path is that path). Even K averages the
    /// two middle samples.
    int vote_k = 5;
    /// Hard clamp (full-resolution px): the applied path may not be farther
    /// than this from the baked seam locus. <= 0 disables the clamp.
    int anchor_px_max = 24;
};

/// `stitch.dynamic_seam{}` in the live JSON config.
struct DynamicSeamConfig {
    bool enabled = false;
    /// Solve the DP on a 1/grid_div grid (4 -> 768x192 for a 3072x768 output).
    int grid_div = 4;
    /// Hard corridor (full-resolution px) around the equal-weight locus.
    int corridor_px = 96;
    /// Hard-cut feather width (full-resolution px), matching offline N.
    int feather_px = 16;
    /// Solve one seam set every interval_frames frames.
    int interval_frames = 1;
    /// 0: blend frame N with frame N's seams (solve on the critical path).
    /// 1: blend frame N with frame N-1's seams (solve fully overlapped).
    int delay_frames = 1;
    /// |dx| penalty of a one-column move in the DP (offline lambda). 0.2 is the
    /// value the offline seam solver and the dynablate ablation used.
    double lambda = 0.2;
    /// Soft prior strength toward the equal-weight locus (offline kappa).
    double kappa = 0.05;
    /// Temporal prior: added to every cell cost as lambda_t*|col - prev_path|,
    /// where prev_path is last frame's filtered path (the baked locus on the
    /// first frame). 0 disables it. This is a COST, not a clamp: clamping the
    /// path instead (the old max_step_px only) just saturated the jitter into a
    /// constant-speed crawl.
    double lambda_t = 0.10;
    /// Temporal clamp in full-resolution px: a new path may not move more than
    /// this from the previous path. <= 0 disables the clamp. With the temporal
    /// prior in place a small value (8-12) is enough.
    double max_step_px = 10.0;
    /// Row-direction smoothing: after the median9 + MA9 pass the path can still
    /// jump between adjacent band rows. Clamp |path[r]-path[r-1]| to this many
    /// grid cells (grid_div=4 -> 2 cells = 8 grid-row px = 2 px per output
    /// row). 0 disables the clamp.
    int row_smooth_cells = 2;
    /// Full-canvas sum-to-one self check of the weight planes every applied
    /// frame. A pixel whose weights do not sum to 1 is logged once and then
    /// renormalised (the blend assumes sum w == 1 and the kernel does not
    /// normalise when the baked set sums to 1). Default on; costs one pass
    /// over the planes per frame.
    bool sum_check = true;
    /// Kernel-side normalisation guard I = sum(w*I)/max(sum w, 1e-6). The
    /// host path above already guarantees sum w == 1, so the kernel variant is
    /// not implemented yet: the flag is parsed and reported, see TODO.
    bool normalize_guard = false;
    DynamicSeamStabilityConfig stability;
    DynamicSeamEnergyConfig energy;
};

/// CPU state machine behind the three stability layers (one instance per seam,
/// grid resolution). Kept independent of CUDA so the sticky semantics are
/// unit-testable: the runtime feeds it the per-row solved path plus the data
/// energy sampled at the solved path and at the current anchor, and it returns
/// the path that should actually be applied this frame.
///
/// Per frame:
///   1. vote   - push the solved path into the K-frame ring, take the per-row
///               median -> V;
///   2. dead band - accept only if (E_anchor - E_solved)/E_anchor > tau;
///   3. anchor - on accept, anchor = (1-alpha)*anchor + alpha*V; on hold the
///               anchor (and therefore the applied path) does not move.
/// With `enabled==false` the applied path is the solved path (historical
/// behaviour) and the state is left untouched.
class SeamStabilityState {
public:
    /// Seed the anchor with the baked locus. Must be called before update().
    void reset(int rows, const std::vector<float>& baked_grid);
    bool ready() const { return rows_ > 0; }
    int rows() const { return rows_; }
    const std::vector<float>& anchor() const { return anchor_; }
    /// Last path that was actually blended (the sticky value). Equal to the
    /// anchor until the first accepted move and kept unchanged while the dead
    /// band holds, so a held frame never snaps back to the lagging anchor.
    const std::vector<float>& sticky() const { return sticky_; }
    /// Frames whose solve was accepted (moved); diagnostic only.
    int acceptedFrames() const { return accepted_frames_; }
    int heldFrames() const { return held_frames_; }

    /// `solved` is the filtered grid path; `solved_cost`/`anchor_cost` are the
    /// per-row data energy at the solved path and at the current anchor (NaN
    /// rows are ignored). `applied` receives the path to blend with. Returns
    /// the relative energy improvement of the solve over the anchor.
    double update(const DynamicSeamStabilityConfig& config, const std::vector<float>& solved,
                  const std::vector<float>& solved_cost,
                  const std::vector<float>& anchor_cost, std::vector<float>* applied,
                  bool* accepted = nullptr);

private:
    int rows_ = 0;
    std::vector<float> anchor_;
    std::vector<float> sticky_;
    std::vector<std::vector<float>> ring_;
    int accepted_frames_ = 0;
    int held_frames_ = 0;
};

/// Clamp `path` so it stays within +/- `max_dev_px` of `baked` (full-resolution
/// px, one entry per output row). Rows where `baked` is NaN are left alone.
void clampSeamPathDeviation(std::vector<float>* path, const std::vector<float>& baked,
                            float max_dev_px);

/// Per-seam geometry derived once from the static weights.
struct SeamGeometry {
    int camera_a = -1;  ///< camera left of the seam (weight 1 - t inside band)
    int camera_b = -1;  ///< camera right of the seam (weight t inside band)
    int grid_rows = 0;
    int grid_cols = 0;
    /// Equal-weight lane at grid resolution, one entry per grid row (NaN when
    /// the row has no overlap: exactly the offline "no band" row).
    std::vector<float> x_eq_grid;
    /// Band mask (rows*grid_cols): both cameras geometrically valid at that
    /// grid column's full-resolution centre.
    std::vector<std::uint8_t> band;
};

/// Path in grid columns; NaN marks a row without a usable band.
struct SeamPath {
    std::vector<float> path;
    int missing_rows = 0;
};

/// Distribution of the band rewrite (diagnostics).
struct SeamBandStats {
    int rows_written = 0;
    int pixels_written = 0;
    int pixels_skipped_invalid_map = 0;
    /// Pixels of the feather core left at the baked value because a third
    /// camera also owns that pixel (writing the pair would break Σw==1).
    int pixels_blocked_third_camera = 0;
    int min_col = 0;
    int max_col = -1;
};

/// Aggregate result of the post-rewrite assertions (Σw=1, w>1e-6 => map valid).
struct SeamWeightCheck {
    bool ok = true;
    long long bad_sum = 0;
    long long bad_map = 0;
    double max_sum_error = 0.0;
};

/// Pixel -> grid-cell conversion shared by every dynamic-seam quantity. The
/// live config is in full-resolution pixels while the DP runs on a 1/grid_div
/// grid; every conversion must go through here so the DP window, the filter
/// clamp and the weight write cannot drift apart. (The original bug subtracted
/// `feather/2` pixels from a cell index, collapsing a 16 px band to +-1 cell on
/// a 1/4 grid.)
/// `round_up` picks the conservative side: true for lengths that must not grow
/// (the band inset), false for the hard corridor.
int seamPxToCells(int pixels, int grid_div, bool round_up) noexcept;

/// Per-row DP search window, all in grid cells. The band extent is shrunk by
/// feather/2 px (converted to cells) and clamped to x_eq +/- corridor_px. A row
/// with no shared support is pinned to x_eq (hard cut) and counted in
/// `empty_rows`; a row whose window collapses is pinned to the baked seam
/// column and counted in `pinned_rows`.
void computeSeamRowBounds(const std::uint8_t* band, const float* x_eq, int rows, int cols,
                          int feather_px, int corridor_px, int grid_div,
                          std::vector<int>* low, std::vector<int>* high,
                          int* pinned_rows = nullptr, int* empty_rows = nullptr);

/// Solve one seam exactly like seam.py::_solve_single (float64, median9 + MA9 +
/// corridor clip included). `band` is rows*cols, `x_eq` is rows (NaN allowed).
SeamPath solveSeamPathCpu(const std::vector<float>& energy,
                          const std::vector<std::uint8_t>& band,
                          const std::vector<float>& x_eq, int rows, int cols, int feather,
                          double lambda, double kappa, int corridor);

/// The post-DP half of _solve_single: interpolate over rows without band,
/// median9, MA9, clip to x_eq+-corridor and to [0, cols-1]. Used on the raw
/// path produced by the GPU DP so both backends share the exact filter.
/// `row_smooth_cells` > 0 additionally clamps the row-to-row change to that
/// many grid cells (applied after the MA9; 0 keeps the historical behaviour).
void filterSeamPath(const float* raw_path, int rows, int cols, const float* x_eq,
                    int corridor, std::vector<float>* path, int row_smooth_cells = 0);

/// Union of the new path band and the baked cut band, in output columns:
/// first/last include the +/- (feather/2 + slack) margin on both ends, where
/// `slack` is the historical 4 px guard. `baked_lo/hi` < 0 means the row has no
/// baked cut and the result is the path band only. Shared by the weight writer
/// and the runtime so the painted/restored/uploaded rect cannot drift apart.
void seamBandUnion(int path_first, int path_last, int baked_lo, int baked_hi,
                   int feather_px, int slack, int width, int* first, int* last);

/// Rewrite the hard-cut feather for one camera pair, in place, in full-
/// resolution output geometry. The rewritten band is the UNION of the new path
/// band [x_s-N/2-slack, x_s+N/2+slack] and the baked cut band
/// [baked_cut-N/2-slack, baked_cut+N/2+slack]: every pixel of the union gets
/// the monotone 1-t/t profile centred on the new path, so the columns between
/// the new and the baked seam become pure 0/1 and the old baked ramp (the
/// second edge a moving seam leaves behind) is flattened. A pixel is only
/// modified when BOTH cameras are geometrically valid there (offline
/// `pair_valid`) and no third camera owns it; everything else keeps the static
/// weights.
/// `path_full` is one seam centre per output row (NaN = no seam that row).
/// `baked_cut_lo/hi` are one entry per output row (min/max column where the
/// baked cam_a weight crosses 0.5, -1 = none); pass null to derive them from
/// `static_weights` inside the call.
SeamBandStats applySeamBandWeights(std::vector<cv::Mat>* weights,
                                   const std::vector<cv::Mat>& valid_masks,
                                   const std::vector<cv::Mat>& static_weights, int camera_a,
                                   int camera_b, const std::vector<float>& path_full,
                                   int feather_px, const int* baked_cut_lo = nullptr,
                                   const int* baked_cut_hi = nullptr);

/// Assert the two contracts on the rewritten band: Σw==1 within 1e-4 and
/// w>1e-6 => the camera's map is valid. `weights` are the live planes,
/// `valid_masks` the map>=0 bitmaps, `static_weights` the pre-rewrite set.
SeamWeightCheck checkSeamWeights(const std::vector<cv::Mat>& weights,
                                 const std::vector<cv::Mat>& valid_masks,
                                 const std::vector<cv::Mat>& static_weights, int camera_a,
                                 int camera_b, const std::vector<float>& path_full,
                                 int feather_px);

/// Test hook: run the CUDA DP + the shared post-DP filter on a synthetic cost
/// map. Implemented by the GPU backend; CPU-only builds link a stub that
/// returns false. Used by tests only (never by the live pipeline).
bool solveSeamPathGpuForTest(const std::vector<float>& energy,
                             const std::vector<std::uint8_t>& band,
                             const std::vector<float>& x_eq, int rows, int cols, int feather,
                             double lambda, double kappa, int corridor, SeamPath* out,
                             std::string* error);

/// WARN-once-on-failure helper used by the engines: returns false (and logs
/// once per process) when a dynamic-seam stage has to fall back to static.
bool dynamicSeamWarnOnce(const std::string& message);

/// Per-frame dynamic-seam residue observable, published by the GPU runtime and
/// read by the /status JSON (Stats::snapshotJson). Process-global on purpose:
/// Stats::Config is frozen and takes no engine handle.
struct DynamicSeamStatus {
    bool active = false;
    /// Pixels of the live weight plane that still carry the baked feather
    /// blend (a >0.5 weight swing inside one feather window) farther than
    /// feather/2+slack from the new path. After the union rewrite this is 0.
    long long residual_baked_cut_px = 0;
    /// Subset of the above the rewrite cannot legally touch: a map is invalid
    /// there or a third camera owns the pixel (kept at the baked value).
    long long residual_unsupported_px = 0;
    int path_min = -1;
    int path_max = -1;
};

void publishDynamicSeamStatus(const DynamicSeamStatus& status);
bool lastDynamicSeamStatus(DynamicSeamStatus* status);

}  // namespace hikquad::live
