// Internal (non-public) declarations shared between the CUDA kernels and the
// GpuStitchEngine host implementation. dir03 owns this file; nothing outside
// src/live/gpu/ should include it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <cuda_runtime.h>

namespace hikquad::live::gpu {

/// Maximum cameras the engine supports (mirrors StitchConfig ranges).
constexpr int kMaxCameras = 8;

/// Physical Bayer 2x2 layout, named by the top-left 2x2 block:
///   kRggb: R G / G B      kGrbg: G R / B G
///   kGbrg: G B / R G      kBggr: B G / G R
enum BayerPattern : int {
    kRggb = 0,
    kGrbg = 1,
    kGbrg = 2,
    kBggr = 3,
};

/// Per-camera device resources consumed by the fused kernel. This struct is
/// uploaded once per configure(); it must stay trivially copyable and layout
/// stable between the host and device compilations (both include this header).
struct CameraBuffers {
    ushort2* map = nullptr;          ///< [out_h*out_w] (x,y) in 1/16 px, 0xFFFF = invalid
    float* weight = nullptr;         ///< [out_h*out_w]
    uchar4* image = nullptr;         ///< BGRx source geometry, cudaMallocPitch
    std::size_t image_pitch = 0;     ///< bytes per row of `image`
    cudaTextureObject_t texture = 0; ///< linear-filter texture over `image`
};

/// LUT maps are stored in device memory as 1/16-pixel fixed point (a 0.06 px
/// quantisation, far below the bilinear filter's own resolution) which halves
/// the map traffic of the fused pass; 0xFFFF in x marks an invalid pixel.
constexpr int kMapFixedShift = 4;
constexpr float kMapFixedScale = 1.0F / 16.0F;
constexpr unsigned short kMapInvalid = 0xFFFFU;

inline unsigned short encodeMapCoord(float v) {
    if (!(v >= 0.0F)) {
        return kMapInvalid;
    }
    const float scaled = v * 16.0F + 0.5F;
    if (scaled >= 65534.0F) {
        return 65534U;
    }
    return static_cast<unsigned short>(scaled);
}

/// Latency breakdown of the most recent stitched frame. Stage times are sums of
/// per-camera event deltas, so they are wall-clock device time per stage and do
/// not double count overlapping streams. total_ms is CPU wall time of stitch().
struct GpuStageTimers {
    bool valid = false;
    float h2d_ms = 0.0F;
    float demosaic_ms = 0.0F;
    float fused_ms = 0.0F;
    float d2h_ms = 0.0F;
    float total_ms = 0.0F;
    float upload_cpu_ms = 0.0F;  ///< CPU copies into the pinned ring (pageable input)
    // Dynamic seam (only valid when the engine runs with stitch.dynamic_seam).
    bool seam_active = false;
    float seam_downsample_ms = 0.0F;
    float seam_energy_ms = 0.0F;
    float seam_dp_ms = 0.0F;
    float seam_smooth_ms = 0.0F;
    float seam_weight_ms = 0.0F;
    float seam_upload_ms = 0.0F;
    float seam_wait_ms = 0.0F;
};

/// Bench/debug hooks: enable before configure()/stitch(); no effect on results.
void gpuInternalSetTimingEnabled(bool enabled) noexcept;
bool gpuInternalLastTimers(GpuStageTimers* out) noexcept;

/// Texture object with normalized coordinates + linear filtering over a pitched
/// BGRx device buffer. Returns 0 on failure (query cudaGetLastError()).
cudaTextureObject_t createImageTexture(uchar4* image, std::size_t pitch, int width, int height);
void destroyTexture(cudaTextureObject_t texture) noexcept;

/// RGGB-style bilinear demosaic of the absolute source ROI [x0,x0+roi_w) x
/// [y0,y0+roi_h) into a BGRx buffer of the same (absolute) source geometry.
/// `gain_lut` (optional) points at this camera's 768-byte BGR gain table
/// (256 entries per channel, built from gain.json); nullptr keeps the samples
/// untouched and costs one branch per pixel.
cudaError_t launchDemosaic(const std::uint8_t* src, int src_w, int src_h, std::size_t src_pitch,
                           uchar4* dst, std::size_t dst_pitch, int x0, int y0, int roi_w,
                           int roi_h, int bayer_pattern, const std::uint8_t* gain_lut,
                           cudaStream_t stream) noexcept;

/// Expand a tightly packed (3 bytes/texel) BGR ROI into a BGRx image at the
/// absolute source offset (x0,y0). Only used for BGR8/RGB8 inputs, whose rows
/// cannot be uploaded into a 4-byte-texel texture with a single cudaMemcpy2D.
cudaError_t launchBgrToBgrx(const std::uint8_t* src, std::size_t src_pitch, uchar4* dst,
                            std::size_t dst_pitch, int x0, int y0, int roi_w, int roi_h,
                            int src_x0, const std::uint8_t* gain_lut,
                            cudaStream_t stream) noexcept;

/// One thread per output pixel: gather each camera's sample (texture or __ldg
/// bilinear), multiply by its weight, accumulate; write BGR8. `inv_weight_sum`
/// is nullptr when the LUT weights are normalized per output pixel (the common
/// case, no division in the kernel).
cudaError_t launchFusedRemapBlend(const CameraBuffers* cams, int count, int out_w, int out_h,
                                  int src_w, int src_h, bool use_texture,
                                  const float* inv_weight_sum, uchar3* out,
                                  cudaStream_t stream) noexcept;

// ---- dynamic seam (per-frame DP) -----------------------------------------

/// Downsample every camera's remapped luminance onto the 1/grid_div seam grid
/// (one value per grid cell, -1 where the camera does not contribute there).
cudaError_t launchSeamGray(const CameraBuffers* cams, int count, int out_w, int out_h,
                           int src_w, int src_h, int grid_div, int gw, int gh, float* gray,
                           bool use_texture, cudaStream_t stream) noexcept;

/// Colour + gradient energy for one seam pair at grid resolution. Pixels where
/// either camera is invalid get 1e6. `inv_scale` renormalises the active energy
/// weights so the enabled set behaves like the offline 0.4/0.4/0.2 mix.
cudaError_t launchSeamEnergy(const float* gray_a, const float* gray_b, int gw, int gh,
                             float w_color, float w_grad, float inv_scale, float* energy,
                             cudaStream_t stream) noexcept;

/// DP + backtrack for one seam (single thread per block: the serial scan is
/// bit-identical to the CPU reference). `path` must be prefilled with NaN; rows
/// without a usable band stay NaN. `back` is rows*cols int8, `parent`/`row_lo`/
/// `row_hi` are rows ints.
cudaError_t launchSeamDp(const float* energy, const std::uint8_t* band, const float* x_eq,
                         const int* row_lo, const int* row_hi, int rows, int cols, float lambda,
                         float kappa, int corridor, float* path, std::int8_t* back,
                         int* parent, cudaStream_t stream) noexcept;

/// Per-row search window for the DP: band extent shrunk by feather/2, clamped to
/// x_eq +/- corridor, with the same fallback as the offline solver. A row with
/// no usable band gets (-1, -1).
void computeSeamRowBounds(const std::uint8_t* band, const float* x_eq, int rows, int cols,
                          int feather, int corridor, std::vector<int>* low,
                          std::vector<int>* high);

}  // namespace hikquad::live::gpu
