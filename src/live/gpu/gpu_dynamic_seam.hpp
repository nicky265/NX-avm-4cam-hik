// Per-frame dynamic seam runtime for the GPU stitch engine.
//
// The offline pipeline solves four seam paths on a downsampled grid, filters
// them (median9 + moving average9) and rewrites a narrow feather band of the
// per-pixel weights. This module reproduces that contract on the GPU: every
// `interval_frames` it downsamples the remapped luminance, builds colour +
// gradient energies, solves one DP per seam on a dedicated stream, filters the
// paths on the CPU and uploads only the changed +/-(feather+4) column bands of
// the weight planes. Two weight planes per camera are kept so the blend of the
// current frame never races with the next solve.
//
// Everything here is optional: `init()` never throws, and any CUDA failure
// disables the feature permanently for that engine (the caller keeps using the
// static weights) instead of interrupting the live stream.
#pragma once

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <opencv2/core.hpp>

#include "gpu_stitch_internal.hpp"
#include "hikquad/live/dynamic_seam.hpp"

namespace hikquad::live::gpu {

struct SeamStageTimers {
    bool solved = false;
    float downsample_ms = 0.0F;
    float energy_ms = 0.0F;
    float dp_ms = 0.0F;
    float smooth_ms = 0.0F;
    float weight_write_ms = 0.0F;
    float upload_ms = 0.0F;
    float wait_ms = 0.0F;
};

class DynamicSeamRuntime {
public:
    struct Params {
        DynamicSeamConfig config;
        int camera_count = 0;
        int out_w = 0;
        int out_h = 0;
        int src_w = 0;
        int src_h = 0;
        // Static per-camera weight planes (CV_32F) and the geometric support
        // masks (CV_8U, 255 where that camera's LUT coordinate lands inside the
        // source frame, i.e. mapx/mapy >= 0 and < src_w/src_h). The support --
        // not the baked weight>0 band -- defines the dynamic corridor. Owned by
        // the caller; only read during init().
        std::vector<cv::Mat> static_weights;
        std::vector<cv::Mat> valid_masks;
        // The engine's host mirror of the camera table and its device copy.
        // The runtime flips `weight` between the static plane and its own
        // double-buffered planes and re-uploads the table itself.
        CameraBuffers* host_table = nullptr;
        CameraBuffers* device_table = nullptr;
    };

    DynamicSeamRuntime();
    ~DynamicSeamRuntime();
    DynamicSeamRuntime(const DynamicSeamRuntime&) = delete;
    DynamicSeamRuntime& operator=(const DynamicSeamRuntime&) = delete;

    /// Returns true when the dynamic path is armed. Never throws; on any
    /// failure it prints one WARN and leaves the engine on static weights.
    bool init(const Params& params);
    void shutdown();

    bool ready() const { return ready_; }
    bool requested() const { return params_.config.enabled; }

    /// Called at the start of every stitch(): consumes the solve requested on
    /// the previous frame (delay_frames >= 1), rewrites the weight planes and
    /// uploads them on `compute` before the blend is enqueued. Returns false
    /// when the feature fell back to static weights during this call.
    bool beginFrame(cudaStream_t compute);

    /// Called after the per-camera upload/demosaic work of this frame has been
    /// enqueued: `image_ready[i]` is the event that orders camera i's image.
    /// With delay_frames == 0 the solve runs and is applied for this same
    /// frame; with delay_frames == 1 it stays in flight until beginFrame().
    void afterImages(int frame_index, cudaStream_t compute, const cudaEvent_t* image_ready);

    /// Host mirror / device copy of the camera table after the latest switch.
    bool weightsActive() const { return applied_buffer_ >= 0; }
    int appliedBuffer() const { return applied_buffer_; }
    int solvedFrames() const { return solved_frames_; }
    int fallbackCount() const { return fallback_count_; }
    const std::vector<SeamPath>& filteredPaths() const { return filtered_; }
    const SeamStageTimers& lastTimers() const { return timers_; }
    long long residualBakedCutPx() const { return diag_residual_baked_cut_px_; }
    long long residualUnsupportedPx() const { return diag_residual_unsupported_px_; }

private:
    struct Seam {
        int camera_a = 0;
        int camera_b = 0;
        // Full-resolution expectation column per output row (NaN when the row
        // has no shared coverage) and its 1/grid_div version used by the DP.
        std::vector<float> x_eq_full;
        std::vector<float> x_eq_grid;
        // rows*cols byte mask: the maps of both cameras are valid at that grid
        // cell (the geometric support intersection, not the baked hard cut).
        std::vector<std::uint8_t> band;
        // First/last valid cell per grid row (-1 when the row has no shared
        // map support). Derived from `band` at init for diagnostics only.
        std::vector<int> support_lo;
        std::vector<int> support_hi;
        // Rows the corridor/feather shrank to a single column (hard cut).
        int pinned_rows = 0;
        // Rows with an empty support intersection (hard cut at x_eq).
        int empty_rows = 0;
        // Cached DP window (grid cells), computed once in init().
        std::vector<int> row_lo;
        std::vector<int> row_hi;
        SeamPath filtered;
        float* d_energy = nullptr;   // gw*gh
        std::uint8_t* d_band = nullptr;
        float* d_x_eq = nullptr;
        float* d_path = nullptr;     // gh raw path
        std::int8_t* d_back = nullptr;  // gh*gw
        int* d_parent = nullptr;     // gh
        int* d_row_lo = nullptr;
        int* d_row_hi = nullptr;
        // Changed column ranges of the last applied update (full resolution).
        int first_col = 0;
        int last_col = -1;
        // Previous full-resolution path (temporal clamp), NaN where unknown.
        std::vector<float> previous_full;
        // Offline-calibrated fixed energy constants for this pair (p5/p95 of
        // the step-matched colour and gradient terms on the 1/grid_div grid).
        // norm_on == 0 keeps the legacy per-frame energy scale.
        float color_lo = 0.0F;
        float color_hi = 255.0F;
        float grad_lo = 0.0F;
        float grad_hi = 128.0F;
        int norm_on = 0;
        // Baked static disparity plane for this pair (gw*gh floats in [0,1)),
        // null when no calibration was loaded.
        float* d_disp = nullptr;
        int disparity_plane = -1;
        // Last applied filtered path in grid columns (NaN where unknown): the
        // temporal DP prior lambda_t*|col - d_prev[row]|. Seeded with x_eq_grid
        // so the first frame is anchored to the baked locus.
        float* d_prev = nullptr;
        // Stability layers (stitch.dynamic_seam.stability{}): slow anchor path
        // for the DP prior, and per-row data energy at the solved path / at
        // that anchor for the dead-band accept test. Null when disabled.
        float* d_anchor = nullptr;
        float* d_cost_solved = nullptr;
        float* d_cost_anchor = nullptr;
        std::vector<float> applied_grid;  // final grid path actually blended
        std::vector<float> cost_solved;
        std::vector<float> cost_anchor;
        // Last applied union band per output row (-1 = no band): restore writes
        // the static weights back over exactly these columns, and the upload
        // covers the union of this and last frame's range.
        std::vector<int> applied_lo;
        std::vector<int> applied_hi;
        // Upload rect of the last update: union of this and last frame's band.
        int upload_lo = 0;
        int upload_hi = -1;
        // Baked seam derived once from the static weights: the min/max column
        // where cam_a crosses 0.5 (per row) and the first/last column of the
        // baked blend (fractional pair weights), both -1 when absent.
        std::vector<int> baked_cut_lo;
        std::vector<int> baked_cut_hi;
        std::vector<int> baked_trans_lo;
        std::vector<int> baked_trans_hi;
    };

    bool fail(const char* what, cudaStream_t compute);
    void restoreStaticWeights(cudaStream_t stream);
    bool apply(cudaStream_t compute);
    void releaseDevice();

    Params params_;
    DynamicSeamConfig cfg_;
    bool ready_ = false;
    bool failed_ = false;
    bool warned_ = false;
    bool pending_ = false;
    bool have_weights_ = false;

    int camera_count_ = 0;
    int out_w_ = 0;
    int out_h_ = 0;
    int src_w_ = 0;
    int src_h_ = 0;
    int grid_div_ = 4;
    int gw_ = 0;
    int gh_ = 0;
    int rows_ = 0;
    int cols_ = 0;
    int seam_count_ = 0;
    int corridor_cells_ = 1;
    int corridor_px_ = 0;

    std::vector<Seam> seams_;
    float* d_gray_ = nullptr;  // camera_count * gw * gh
    // Separable step-matched box pass: shared row-sum scratch (gw*gh) and one
    // 17 px box mean per camera (camera_count * gw * gh).
    float* d_box_rows_ = nullptr;
    float* d_box_ = nullptr;
    std::vector<float> h_path_;  // seam_count * rows, pinned
    float* h_path_ptr_ = nullptr;

    // Double-buffered device weight planes, two per camera. The host side is a
    // single scratch plane per camera (rewritten band-by-band from the static
    // base) plus a pinned staging strip used by the async band upload.
    std::vector<cv::Mat> scratch_;      // camera_count CV_32F planes
    std::vector<cv::Mat> static_host_;  // camera_count static planes (copy)
    std::vector<cv::Mat> valid_masks_;  // camera_count CV_8U validity masks
    float* d_planes_[kMaxCameras * 2] = {};
    int buf_ = 0;
    int applied_buffer_ = -1;
    // Pinned staging slots for the async band upload. One slot per queued
    // (seam, camera, chunk) copy: a shared strip made the copy of chunk k+1
    // overwrite chunk k while the DMA was still reading it, which published
    // the neighbour seam's feather ramp and blacked out the seam column.
    std::uint8_t* staging_ = nullptr;
    std::size_t staging_row_bytes_ = 0;
    std::size_t staging_bytes_ = 0;  // one slot
    int staging_cols_ = 0;
    int upload_slots_ = 0;
    bool staging_in_use_ = false;

    float* static_planes_[kMaxCameras] = {};

    cudaStream_t seam_stream_ = nullptr;
    cudaEvent_t ev_images_ = nullptr;
    cudaEvent_t ev_stage_[5] = {};  // start, after gray, after energy, after dp, after copy
    cudaEvent_t ev_copy_begin_ = nullptr;
    cudaEvent_t ev_copy_end_ = nullptr;
    bool copy_events_pending_ = false;
    bool events_ready_ = false;

    int solved_frames_ = 0;
    int applied_frames_ = 0;
    int fallback_count_ = 0;
    // Diagnostics (printed every 10 applied frames, see apply()).
    cv::Mat sum_plane_;
    bool sum_warned_ = false;
    int diag_unpaired_cols_ = 0;
    int diag_unpaired_core_px_ = 0;
    float diag_sum_check_ms_ = 0.0F;
    int diag_sum_bad_frames_ = 0;
    int diag_path_min_ = 0;
    int diag_path_max_ = 0;
    float diag_sumw_min_ = 1.0F;
    float diag_sumw_max_ = 1.0F;
    long long diag_residual_baked_cut_px_ = 0;
    long long diag_residual_unsupported_px_ = 0;
    SeamStageTimers timers_;
    std::vector<SeamPath> filtered_;
    std::vector<SeamStabilityState> stability_;
    // Optional per-frame path trace (env HIKQUAD_SEAM_TRACE=<csv>): one row per
    // (applied frame, seam, output row) so offline tools can plot the trajectory.
    std::FILE* trace_file_ = nullptr;
};

}  // namespace hikquad::live::gpu
