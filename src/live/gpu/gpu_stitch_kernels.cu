// CUDA kernels for the realtime 4-camera stitch: Bayer demosaic + fused
// remap/weighted-blend. dir03 owns this file.
//
// Kernel design (see docs/DESIGN_03_GPU.md for the measurements):
//  * demosaic: one thread per source pixel of the ROI the LUT can actually
//    sample (the maps only touch ~40% of the sensor), bilinear RGGB-style;
//  * fused remap+blend: one thread per *output* pixel, block 256, loop over the
//    4 cameras, texture fetch (normalized coords, linear filter) or __ldg
//    bilinear, weights already normalized so the kernel never divides.
#include "gpu_stitch_internal.hpp"

#include <cmath>

namespace hikquad::live::gpu {
namespace {

__device__ __forceinline__ int bayerColorAt(int x, int y, int pattern) {
    // p = 2*(y&1) + (x&1); returns 0=R, 1=G, 2=B.
    const int p = ((y & 1) << 1) | (x & 1);
    if (pattern == kRggb) {
        return (p == 0) ? 0 : ((p == 3) ? 2 : 1);
    }
    if (pattern == kGrbg) {
        return (p == 1) ? 0 : ((p == 2) ? 2 : 1);
    }
    if (pattern == kGbrg) {
        return (p == 2) ? 0 : ((p == 1) ? 2 : 1);
    }
    return (p == 3) ? 0 : ((p == 0) ? 2 : 1);  // kBggr
}

__device__ __forceinline__ float bayerRaw(const std::uint8_t* src, int src_w, int src_h,
                                          std::size_t src_pitch, int x, int y) {
    // Border pixels are irrelevant (maps only sample the sensor interior) but we
    // clamp so a LUT built for another geometry can never read out of bounds.
    x = min(max(x, 0), src_w - 1);
    y = min(max(y, 0), src_h - 1);
    return static_cast<float>(__ldg(src + static_cast<std::size_t>(y) * src_pitch + x));
}

__device__ __forceinline__ unsigned char roundClamp(float v) {
    const int i = __float2int_rn(v);
    return static_cast<unsigned char>(min(max(i, 0), 255));
}

// Linear-light per-channel gain (gain.json) as a 768-byte BGR table:
// table[0..255] = B, [256..511] = G, [512..767] = R. `table == nullptr` means
// identity and costs one branch per pixel; the 768 bytes stay resident in L1,
// so the three lookups are cheap and heavily shared inside a warp.
__device__ __forceinline__ uchar4 applyGain(uchar4 p, const std::uint8_t* __restrict__ table) {
    if (table == nullptr) {
        return p;
    }
    return make_uchar4(__ldg(table + p.x), __ldg(table + 256 + p.y), __ldg(table + 512 + p.z),
                       p.w);
}

// Site colour of the pixel (lx,ly) of a 2x2 quad. The engine aligns every ROI
// origin to an even source coordinate, so the site of a quad pixel only depends
// on (lx&1, ly&1) and the pattern: all branches below fold at compile time.
template <int PATTERN>
__device__ __forceinline__ constexpr int siteOf(int lx, int ly) {
    const int p = ((ly & 1) << 1) | (lx & 1);
    if (PATTERN == kRggb) {
        return (p == 0) ? 0 : ((p == 3) ? 2 : 1);
    }
    if (PATTERN == kGrbg) {
        return (p == 1) ? 0 : ((p == 2) ? 2 : 1);
    }
    if (PATTERN == kGbrg) {
        return (p == 2) ? 0 : ((p == 1) ? 2 : 1);
    }
    return (p == 3) ? 0 : ((p == 0) ? 2 : 1);  // kBggr
}

// Straight-line bilinear demosaic of one quad pixel. `col_c` is the index of
// the pixel centre in the 4x4 neighbourhood v[].
template <int PATTERN, int LX, int LY>
__device__ __forceinline__ uchar4 demosaicQuadPixel(const int* v) {
    constexpr int SITE = siteOf<PATTERN>(LX, LY);
    constexpr int LEFT = siteOf<PATTERN>(LX - 1, LY);
    constexpr int col_c = (1 + LY) * 4 + 1 + LX;
    const int c = v[col_c];
    int r = 0;
    int g = 0;
    int b = 0;
    if (SITE == 1) {
        // Green site: horizontal neighbours carry one missing chroma, the
        // vertical ones the other (order fixed by the pattern).
        const int horiz = (v[col_c - 1] + v[col_c + 1] + 1) >> 1;
        const int vert = (v[col_c - 4] + v[col_c + 4] + 1) >> 1;
        g = c;
        if (LEFT == 0) {
            r = horiz;
            b = vert;
        } else {
            b = horiz;
            r = vert;
        }
    } else {
        // Red/blue site: green from the orthogonal neighbours, the missing
        // chroma from the four diagonals. Every value is an average of at most
        // four bytes, so no clamp is needed.
        g = (v[col_c - 4] + v[col_c + 4] + v[col_c - 1] + v[col_c + 1] + 2) >> 2;
        const int diag = (v[col_c - 5] + v[col_c - 3] + v[col_c + 3] + v[col_c + 5] + 2) >> 2;
        if (SITE == 0) {
            r = c;
            b = diag;
        } else {
            b = c;
            r = diag;
        }
    }
    return make_uchar4(static_cast<unsigned char>(b), static_cast<unsigned char>(g),
                       static_cast<unsigned char>(r), 255);
}

template <int PATTERN>
__global__ void __launch_bounds__(256) demosaicKernel(
    const std::uint8_t* __restrict__ src, int src_w, int src_h, std::size_t src_pitch,
    uchar4* __restrict__ dst, std::size_t dst_pitch, int x0, int y0, int roi_w, int roi_h,
    const std::uint8_t* __restrict__ gain) {
    // One thread per 2x2 output quad. The four sites of a quad are always R, G,
    // G and B, so the demosaic is straight line integer code and each 4x4
    // neighbourhood is loaded once.
    //
    // The 2x2 write footprint matters: on this platform a thread writing more
    // than two rows, or more than 8 bytes per row, drops the store bandwidth
    // from ~38 GB/s to ~14 GB/s, and this pass is store bound.
    const int qx = blockIdx.x * blockDim.x + threadIdx.x;
    const int qy = blockIdx.y * blockDim.y + threadIdx.y;
    const int qw = (roi_w + 1) >> 1;
    const int qh = (roi_h + 1) >> 1;
    if (qx >= qw || qy >= qh) {
        return;
    }
    const int x = x0 + 2 * qx;
    const int y = y0 + 2 * qy;

    int v[16];
#pragma unroll
    for (int dy = 0; dy < 4; ++dy) {
#pragma unroll
        for (int dx = 0; dx < 4; ++dx) {
            v[dy * 4 + dx] =
                static_cast<int>(bayerRaw(src, src_w, src_h, src_pitch, x + dx - 1, y + dy - 1));
        }
    }

    const int x_end = x0 + roi_w;
    const int y_end = y0 + roi_h;
    std::uint8_t* row0 =
        reinterpret_cast<std::uint8_t*>(dst) + static_cast<std::size_t>(y) * dst_pitch;

    if (y < y_end) {
        uchar4* row = reinterpret_cast<uchar4*>(row0);
        if (x < x_end) {
            row[x] = applyGain(demosaicQuadPixel<PATTERN, 0, 0>(v), gain);
        }
        if (x + 1 < x_end) {
            row[x + 1] = applyGain(demosaicQuadPixel<PATTERN, 1, 0>(v), gain);
        }
    }
    if (y + 1 < y_end) {
        uchar4* row = reinterpret_cast<uchar4*>(row0 + dst_pitch);
        if (x < x_end) {
            row[x] = applyGain(demosaicQuadPixel<PATTERN, 0, 1>(v), gain);
        }
        if (x + 1 < x_end) {
            row[x + 1] = applyGain(demosaicQuadPixel<PATTERN, 1, 1>(v), gain);
        }
    }
}

// Expand a tightly packed (3 bytes/texel) BGR band into the BGRx image the fused
// pass samples. `src` is the band start (row 0 of the ROI) and `src_x0` the
// source column the band starts at, so a full-width band is a plain copy.
__global__ void __launch_bounds__(256) bgrToBgrxKernel(
    const std::uint8_t* __restrict__ src, std::size_t src_pitch, uchar4* __restrict__ dst,
    std::size_t dst_pitch, int x0, int y0, int roi_w, int roi_h, int src_x0,
    const std::uint8_t* __restrict__ gain) {
    const int lx = blockIdx.x * blockDim.x + threadIdx.x;
    const int ly = blockIdx.y * blockDim.y + threadIdx.y;
    if (lx >= roi_w || ly >= roi_h) {
        return;
    }
    const std::uint8_t* sp = src + static_cast<std::size_t>(ly) * src_pitch +
                             static_cast<std::size_t>(src_x0 + lx) * 3;
    const std::uint8_t b = __ldg(sp + 0);
    const std::uint8_t g = __ldg(sp + 1);
    const std::uint8_t r = __ldg(sp + 2);
    uchar4* row = reinterpret_cast<uchar4*>(reinterpret_cast<std::uint8_t*>(dst) +
                                            static_cast<std::size_t>(y0 + ly) * dst_pitch);
    row[x0 + lx] = applyGain(make_uchar4(b, g, r, 255), gain);
}

// Bilinear BGRx sample at an absolute pixel-centre coordinate, for the __ldg
// variant of the fused pass. The maps only name sensor pixels, so clamping at
// the border is a guard rather than a visible border mode.
__device__ __forceinline__ float4 sampleLdg(const uchar4* __restrict__ image, std::size_t pitch,
                                            int width, int height, float x, float y) {
    const float cx = fminf(fmaxf(x, 0.0F), static_cast<float>(width - 1));
    const float cy = fminf(fmaxf(y, 0.0F), static_cast<float>(height - 1));
    const int x0 = static_cast<int>(cx);
    const int y0 = static_cast<int>(cy);
    const int x1 = min(x0 + 1, width - 1);
    const int y1 = min(y0 + 1, height - 1);
    const float fx = cx - static_cast<float>(x0);
    const float fy = cy - static_cast<float>(y0);
    const std::uint8_t* base = reinterpret_cast<const std::uint8_t*>(image);
    const uchar4 a = __ldg(reinterpret_cast<const uchar4*>(base +
                                                            static_cast<std::size_t>(y0) * pitch) + x0);
    const uchar4 b = __ldg(reinterpret_cast<const uchar4*>(base +
                                                            static_cast<std::size_t>(y0) * pitch) + x1);
    const uchar4 c = __ldg(reinterpret_cast<const uchar4*>(base +
                                                            static_cast<std::size_t>(y1) * pitch) + x0);
    const uchar4 d = __ldg(reinterpret_cast<const uchar4*>(base +
                                                            static_cast<std::size_t>(y1) * pitch) + x1);
    const float w00 = (1.0F - fx) * (1.0F - fy);
    const float w10 = fx * (1.0F - fy);
    const float w01 = (1.0F - fx) * fy;
    const float w11 = fx * fy;
    return make_float4(
        static_cast<float>(a.x) * w00 + static_cast<float>(b.x) * w10 +
            static_cast<float>(c.x) * w01 + static_cast<float>(d.x) * w11,
        static_cast<float>(a.y) * w00 + static_cast<float>(b.y) * w10 +
            static_cast<float>(c.y) * w01 + static_cast<float>(d.y) * w11,
        static_cast<float>(a.z) * w00 + static_cast<float>(b.z) * w10 +
            static_cast<float>(c.z) * w01 + static_cast<float>(d.z) * w11,
        0.0F);
}

// Fused remap + weighted blend: one thread per output pixel, looping over the
// cameras. LUT pixels with weight 0 or mapx < 0 contribute nothing (and cost
// nothing, since the map is only read after the weight check). Weights are
// normalised, so the common case does no division at all.
template <bool USE_TEXTURE, bool DIVIDE>
__global__ void __launch_bounds__(256) fusedRemapBlendKernel(
    const CameraBuffers* __restrict__ cams, int count, int out_w, int out_h, int src_w, int src_h,
    const float* __restrict__ inv_weight_sum, uchar3* __restrict__ out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= out_w * out_h) {
        return;
    }
    float4 acc = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    for (int i = 0; i < count; ++i) {
        const CameraBuffers& cam = cams[i];
        const float w = cam.weight[idx];
        if (!(w > 0.0F)) {
            continue;
        }
        const ushort2 m = cam.map[idx];
        if (m.x == kMapInvalid) {
            continue;
        }
        const float mx = static_cast<float>(m.x) * kMapFixedScale;
        const float my = static_cast<float>(m.y) * kMapFixedScale;
        float4 s;
        if (USE_TEXTURE) {
            s = tex2D<float4>(cam.texture, (mx + 0.5F) / static_cast<float>(src_w),
                              (my + 0.5F) / static_cast<float>(src_h));
            s.x *= 255.0F;
            s.y *= 255.0F;
            s.z *= 255.0F;
        } else {
            s = sampleLdg(cam.image, cam.image_pitch, src_w, src_h, mx, my);
        }
        acc.x = fmaf(s.x, w, acc.x);
        acc.y = fmaf(s.y, w, acc.y);
        acc.z = fmaf(s.z, w, acc.z);
    }
    if (DIVIDE) {
        const float k = inv_weight_sum[idx];
        acc.x *= k;
        acc.y *= k;
        acc.z *= k;
    }
    out[idx] = make_uchar3(roundClamp(acc.x), roundClamp(acc.y), roundClamp(acc.z));
}


// ---- dynamic seam kernels -------------------------------------------------

__device__ __forceinline__ float grayAt(const float* __restrict__ gray, int gw, int gh, int x,
                                        int y) {
    x = min(max(x, 0), gw - 1);
    y = min(max(y, 0), gh - 1);
    return gray[y * gw + x];
}

template <bool USE_TEXTURE>
__global__ void seamGrayKernel(const CameraBuffers* __restrict__ cams, int count, int out_w,
                               int out_h, int src_w, int src_h, int grid_div, int gw, int gh,
                               float* __restrict__ gray) {
    const int cells = gw * gh;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= cells) {
        return;
    }
    const int gy = idx / gw;
    const int gx = idx - gy * gw;
    const int oy = min(gy * grid_div + grid_div / 2, out_h - 1);
    const int ox = min(gx * grid_div + grid_div / 2, out_w - 1);
    const int oidx = oy * out_w + ox;
    for (int i = 0; i < count; ++i) {
        const CameraBuffers& cam = cams[i];
        float value = -1.0F;
        // Sample wherever the camera's map is geometrically valid, NOT only
        // where its blend weight is >0. The baked hard cut zeroes the losing
        // camera's weight across the seam, so gating on the weight would leave
        // the DP blind everywhere except the ~feather-wide baked band and the
        // corridor could never be used.
        {
            const ushort2 m = cam.map[oidx];
            if (m.x != kMapInvalid) {
                const float mx = static_cast<float>(m.x) * kMapFixedScale;
                const float my = static_cast<float>(m.y) * kMapFixedScale;
                float4 s;
                if (USE_TEXTURE) {
                    s = tex2D<float4>(cam.texture, (mx + 0.5F) / static_cast<float>(src_w),
                                      (my + 0.5F) / static_cast<float>(src_h));
                    s.x *= 255.0F;
                    s.y *= 255.0F;
                    s.z *= 255.0F;
                } else {
                    s = sampleLdg(cam.image, cam.image_pitch, src_w, src_h, mx, my);
                }
                // BGRx in memory: x=B, y=G, z=R.
                value = 0.114F * s.x + 0.587F * s.y + 0.299F * s.z;
            }
        }
        gray[static_cast<std::size_t>(i) * cells + idx] = value;
    }
}

// Horizontal 5-tap sum (radius 2 grid cells = 17 px at grid_div 4) of one
// camera's seam gray plane. The step-matched colour term needs a 5x5 box mean
// at two shifted columns; doing it separably costs two coalesced passes per
// camera instead of a 25-tap gather per energy cell. Border cells clamp, which
// matches the offline cv2.boxFilter(BORDER_REPLICATE) reference.
__global__ void seamBoxRowKernel(const float* __restrict__ gray, int gw, int gh,
                                 float* __restrict__ rows) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gw * gh) {
        return;
    }
    const int gy = idx / gw;
    const int gx = idx - gy * gw;
    float sum = 0.0F;
#pragma unroll
    for (int dx = -2; dx <= 2; ++dx) {
        sum += grayAt(gray, gw, gh, gx + dx, gy);
    }
    rows[idx] = sum * (1.0F / 5.0F);
}

__global__ void seamBoxColKernel(const float* __restrict__ rows, int gw, int gh,
                                 float* __restrict__ box) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gw * gh) {
        return;
    }
    const int gy = idx / gw;
    const int gx = idx - gy * gw;
    float sum = 0.0F;
#pragma unroll
    for (int dy = -2; dy <= 2; ++dy) {
        sum += grayAt(rows, gw, gh, gx, gy + dy);
    }
    box[idx] = sum * (1.0F / 5.0F);
}

// Colour + gradient + static-disparity energy for one seam pair at grid
// resolution (idx = 1e6 where a camera has no support). Mirrors the offline
// avm_pipeline/src/seam.py cost as validated by the dynablate ablation:
//   * colour: step-matched boxes -- camera `a` (the left one) is sampled
//     `step_shift` cells to the LEFT of the candidate column and camera `b`
//     `step_shift` cells to the RIGHT, so the comparison cancels the ~4 px
//     surface offset instead of charging the DP for it (largest single win:
//     path deviation 18.8 -> 4.0 px in the ablation);
//   * gradient: central difference of the ORIGINAL gray planes, unchanged;
//   * disparity: the offline baked static field (`disp`, already in [0,1) after
//     the host-side sigma rescale). Never a per-frame match: the ablation
//     showed a live disparity term adds jitter (175 -> 211 px p95);
//   * normalisation: `norm_on` uses fixed per-pair p5/p95 constants from
//     seam_energy_norm.json instead of a per-frame percentile, so the cost
//     landscape does not shift between frames (tearing 12 -> 7 DN offline).
__global__ void seamEnergyKernel(const float* __restrict__ box_a,
                                 const float* __restrict__ box_b,
                                 const float* __restrict__ gray_a,
                                 const float* __restrict__ gray_b,
                                 const float* __restrict__ disp, int gw, int gh, float w_color,
                                 float w_grad, float w_disp, float inv_scale, float color_lo,
                                 float color_hi, float grad_lo, float grad_hi, int norm_on,
                                 int step_shift, float* __restrict__ energy) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gw * gh) {
        return;
    }
    const int gy = idx / gw;
    const int gx = idx - gy * gw;
    const float a = gray_a[idx];
    const float b = gray_b[idx];
    if (!(a >= 0.0F) || !(b >= 0.0F)) {
        energy[idx] = 1.0e6F;
        return;
    }
    const float color = fabsf(grayAt(box_a, gw, gh, gx - step_shift, gy) -
                              grayAt(box_b, gw, gh, gx + step_shift, gy));
    const float ax = (grayAt(gray_a, gw, gh, gx + 1, gy) - grayAt(gray_a, gw, gh, gx - 1, gy)) * 0.5F;
    const float ay = (grayAt(gray_a, gw, gh, gx, gy + 1) - grayAt(gray_a, gw, gh, gx, gy - 1)) * 0.5F;
    const float bx = (grayAt(gray_b, gw, gh, gx + 1, gy) - grayAt(gray_b, gw, gh, gx - 1, gy)) * 0.5F;
    const float by = (grayAt(gray_b, gw, gh, gx, gy + 1) - grayAt(gray_b, gw, gh, gx, gy - 1)) * 0.5F;
    const float ex = ax - bx;
    const float ey = ay - by;
    const float grad = sqrtf(ex * ex + ey * ey);
    float value = 0.0F;
    if (norm_on != 0) {
        const float color_span = fmaxf(color_hi - color_lo, 1.0e-3F);
        const float grad_span = fmaxf(grad_hi - grad_lo, 1.0e-3F);
        const float color_unit = fminf(fmaxf((color - color_lo) / color_span, 0.0F), 1.0F);
        const float grad_unit = fminf(fmaxf((grad - grad_lo) / grad_span, 0.0F), 1.0F);
        value = w_color * color_unit + w_grad * grad_unit;
        if (disp != nullptr) {
            value += w_disp * disp[idx];
        }
    } else {
        value = (w_color * color * (1.0F / 255.0F) + w_grad * grad * (1.0F / 128.0F)) * inv_scale;
    }
    energy[idx] = value;
}

// One thread per block: the DP scan is inherently serial per row, and a single
// column-parallel block would need a barrier per row. With four seams on four
// SMs this still overlaps, and the numbers stay identical to the CPU reference.
// Column-parallel DP: one block per seam, rows serial, columns strided by the
// block. row_lo/row_hi hold the per-row search window computed once on the host
// (band scan + feather/corridor clamp), so each row only touches ~corridor
// cells; a single-threaded port costs >10 ms on Orin because the band scan walks
// the full 768-column grid with one dependent global load at a time.
__global__ void seamDpKernel(const float* __restrict__ energy,
                             const std::uint8_t* __restrict__ band,
                             const float* __restrict__ x_eq,
                             const int* __restrict__ row_lo,
                             const int* __restrict__ row_hi, int rows, int cols, float lambda,
                             float kappa, int corridor, const float* __restrict__ prev_path,
                             float lambda_t, const float* __restrict__ anchor_path,
                             float lambda_a, float* __restrict__ path,
                             std::int8_t* __restrict__ back, int* __restrict__ parent) {
    extern __shared__ float sh[];
    float* previous = sh;         // costs of the previous row with a band
    float* current = sh + cols;   // costs of the current row
    const float big = 1.0e6F;
    int prev_lo = 0;
    int prev_hi = -1;
    int prev_count = 0;
    int prev_valid_row = -1;

    for (int row = 0; row < rows; ++row) {
        const int low = row_lo[row];
        const int high = row_hi[row];
        if (low < 0 || high < low) {
            continue;
        }
        const int base = row * cols;
        const int count = high - low + 1;
        const float center = x_eq[row];
        const bool finite_center = isfinite(center);
        // Temporal prior: staying on last frame's filtered path is free, moving
        // one column costs lambda_t. Without it the DP re-picks the global
        // optimum from the noise every frame and the path jitters (offline
        // p95 174 px); clamping instead of penalising just saturated that
        // jitter into a constant-speed crawl, which is why this is a cost term.
        const float previous_path = (prev_path != nullptr) ? prev_path[row] : NAN;
        const bool has_previous = isfinite(previous_path);
        // Anchor prior (stability layer 1): a slow EMA of the applied path,
        // added as a soft cost, not a clamp. NaN rows skip the term.
        const float anchor_col = (anchor_path != nullptr) ? anchor_path[row] : NAN;
        const bool has_anchor = isfinite(anchor_col);
        __syncthreads();
        for (int i = threadIdx.x; i < count; i += blockDim.x) {
            const int col = low + i;
            float value = energy[base + col];
            if (band[base + col] == 0 || !isfinite(value)) {
                value = big;
            }
            if (lambda_t > 0.0F && has_previous) {
                value += lambda_t * fabsf(static_cast<float>(col) - previous_path);
            }
            if (lambda_a > 0.0F && has_anchor) {
                value += lambda_a * fabsf(static_cast<float>(col) - anchor_col);
            }
            if (prev_count == 0) {
                back[base + col] = 0;
                if (finite_center) {
                    const float scale = kappa / fmaxf(static_cast<float>(corridor), 1.0F);
                    value += scale * fabsf(static_cast<float>(col) - center);
                }
            } else {
                float best = INFINITY;
                int choice = 0;
                for (int shift = -1; shift <= 1; ++shift) {
                    const int parent_col = col + shift;
                    if (parent_col < prev_lo || parent_col > prev_hi) {
                        continue;
                    }
                    const float candidate =
                        previous[parent_col - prev_lo] + (shift == 0 ? 0.0F : lambda);
                    if (candidate < best) {
                        best = candidate;
                        choice = shift;
                    }
                }
                value += best;
                back[base + col] = static_cast<std::int8_t>(choice);
            }
            current[i] = value;
        }
        __syncthreads();
        for (int i = threadIdx.x; i < count; i += blockDim.x) {
            previous[i] = current[i];
        }
        prev_count = count;
        prev_lo = low;
        prev_hi = high;
        parent[row] = prev_valid_row;
        prev_valid_row = row;
        __syncthreads();
    }

    if (prev_count <= 0 || threadIdx.x != 0) {
        return;
    }
    int best_index = 0;
    for (int i = 1; i < prev_count; ++i) {
        if (previous[i] < previous[best_index]) {
            best_index = i;
        }
    }
    int column = prev_lo + best_index;
    int row = prev_valid_row;
    int guard = 0;
    while (row >= 0 && guard < rows + 1) {
        ++guard;
        path[row] = static_cast<float>(column);
        if (row == 0) {
            break;
        }
        const int back_parent = parent[row];
        if (back_parent < 0) {
            break;
        }
        const int offset = column - row_lo[row];
        if (offset < 0 || offset >= cols) {
            break;
        }
        column += static_cast<int>(back[row * cols + row_lo[row] + offset]);
        row = back_parent;
    }
}

// Per-row data energy sampled at a path (stability layers: dead-band test and
// anchor-cost comparison). Missing band cells / non-finite columns are NaN so
// the host can skip them. One thread per grid row.
__global__ void seamPathCostKernel(const float* __restrict__ energy,
                                   const std::uint8_t* __restrict__ band, int rows, int cols,
                                   const float* __restrict__ path,
                                   const float* __restrict__ anchor,
                                   float* __restrict__ cost_solved,
                                   float* __restrict__ cost_anchor) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }
    cost_solved[row] = NAN;
    cost_anchor[row] = NAN;
    const int base = row * cols;
    if (path != nullptr) {
        const float value = path[row];
        if (isfinite(value)) {
            const int col = min(max(static_cast<int>(lrintf(value)), 0), cols - 1);
            if (band[base + col] != 0 && isfinite(energy[base + col])) {
                cost_solved[row] = energy[base + col];
            }
        }
    }
    if (anchor != nullptr) {
        const float value = anchor[row];
        if (isfinite(value)) {
            const int col = min(max(static_cast<int>(lrintf(value)), 0), cols - 1);
            if (band[base + col] != 0 && isfinite(energy[base + col])) {
                cost_anchor[row] = energy[base + col];
            }
        }
    }
}

}  // namespace

cudaTextureObject_t createImageTexture(uchar4* image, std::size_t pitch, int width, int height) {
    cudaResourceDesc res = {};
    res.resType = cudaResourceTypePitch2D;
    res.res.pitch2D.devPtr = image;
    res.res.pitch2D.desc = cudaCreateChannelDesc<uchar4>();
    res.res.pitch2D.width = width;
    res.res.pitch2D.height = height;
    res.res.pitch2D.pitchInBytes = pitch;

    cudaTextureDesc tex = {};
    tex.addressMode[0] = cudaAddressModeClamp;
    tex.addressMode[1] = cudaAddressModeClamp;
    tex.filterMode = cudaFilterModeLinear;
    tex.readMode = cudaReadModeNormalizedFloat;
    tex.normalizedCoords = 1;

    cudaTextureObject_t obj = 0;
    if (cudaCreateTextureObject(&obj, &res, &tex, nullptr) != cudaSuccess) {
        return 0;
    }
    return obj;
}

void destroyTexture(cudaTextureObject_t texture) noexcept {
    if (texture != 0) {
        cudaDestroyTextureObject(texture);
    }
}

cudaError_t launchDemosaic(const std::uint8_t* src, int src_w, int src_h, std::size_t src_pitch,
                           uchar4* dst, std::size_t dst_pitch, int x0, int y0, int roi_w,
                           int roi_h, int bayer_pattern, const std::uint8_t* gain_lut,
                           cudaStream_t stream) noexcept {
    if (roi_w <= 0 || roi_h <= 0) {
        return cudaSuccess;
    }
    // Each thread owns one 2x2 output quad; the pattern is a template parameter
    // so the per-site formulas are straight line code.
    const dim3 block(32, 8);
    const int qw = (roi_w + 1) >> 1;
    const int qh = (roi_h + 1) >> 1;
    const dim3 grid((qw + block.x - 1) / block.x, (qh + block.y - 1) / block.y);
    switch (bayer_pattern) {
        case kRggb:
            demosaicKernel<kRggb><<<grid, block, 0, stream>>>(src, src_w, src_h, src_pitch, dst,
                                                              dst_pitch, x0, y0, roi_w, roi_h,
                                                              gain_lut);
            break;
        case kGrbg:
            demosaicKernel<kGrbg><<<grid, block, 0, stream>>>(src, src_w, src_h, src_pitch, dst,
                                                              dst_pitch, x0, y0, roi_w, roi_h,
                                                              gain_lut);
            break;
        case kGbrg:
            demosaicKernel<kGbrg><<<grid, block, 0, stream>>>(src, src_w, src_h, src_pitch, dst,
                                                              dst_pitch, x0, y0, roi_w, roi_h,
                                                              gain_lut);
            break;
        default:
            demosaicKernel<kBggr><<<grid, block, 0, stream>>>(src, src_w, src_h, src_pitch, dst,
                                                              dst_pitch, x0, y0, roi_w, roi_h,
                                                              gain_lut);
            break;
    }
    return cudaGetLastError();
}

cudaError_t launchBgrToBgrx(const std::uint8_t* src, std::size_t src_pitch, uchar4* dst,
                            std::size_t dst_pitch, int x0, int y0, int roi_w, int roi_h,
                            int src_x0, const std::uint8_t* gain_lut,
                            cudaStream_t stream) noexcept {
    if (roi_w <= 0 || roi_h <= 0) {
        return cudaSuccess;
    }
    const dim3 block(32, 8);
    const dim3 grid((roi_w + block.x - 1) / block.x, (roi_h + block.y - 1) / block.y);
    bgrToBgrxKernel<<<grid, block, 0, stream>>>(src, src_pitch, dst, dst_pitch, x0, y0, roi_w,
                                                roi_h, src_x0, gain_lut);
    return cudaGetLastError();
}

cudaError_t launchFusedRemapBlend(const CameraBuffers* cams, int count, int out_w, int out_h,
                                  int src_w, int src_h, bool use_texture,
                                  const float* inv_weight_sum, uchar3* out,
                                  cudaStream_t stream) noexcept {
    const int pixels = out_w * out_h;
    const int block = 256;
    const int grid = (pixels + block - 1) / block;
    if (use_texture) {
        if (inv_weight_sum != nullptr) {
            fusedRemapBlendKernel<true, true><<<grid, block, 0, stream>>>(
                cams, count, out_w, out_h, src_w, src_h, inv_weight_sum, out);
        } else {
            fusedRemapBlendKernel<true, false><<<grid, block, 0, stream>>>(
                cams, count, out_w, out_h, src_w, src_h, nullptr, out);
        }
    } else {
        if (inv_weight_sum != nullptr) {
            fusedRemapBlendKernel<false, true><<<grid, block, 0, stream>>>(
                cams, count, out_w, out_h, src_w, src_h, inv_weight_sum, out);
        } else {
            fusedRemapBlendKernel<false, false><<<grid, block, 0, stream>>>(
                cams, count, out_w, out_h, src_w, src_h, nullptr, out);
        }
    }
    return cudaGetLastError();
}




cudaError_t launchSeamGray(const CameraBuffers* cams, int count, int out_w, int out_h, int src_w,
                           int src_h, int grid_div, int gw, int gh, float* gray,
                           bool use_texture, cudaStream_t stream) noexcept {
    if (gw <= 0 || gh <= 0 || count <= 0) {
        return cudaSuccess;
    }
    const int cells = gw * gh;
    const int block = 256;
    const int grid = (cells + block - 1) / block;
    if (use_texture) {
        seamGrayKernel<true><<<grid, block, 0, stream>>>(cams, count, out_w, out_h, src_w, src_h,
                                                         grid_div, gw, gh, gray);
    } else {
        seamGrayKernel<false><<<grid, block, 0, stream>>>(cams, count, out_w, out_h, src_w, src_h,
                                                          grid_div, gw, gh, gray);
    }
    return cudaGetLastError();
}

cudaError_t launchSeamBox(const float* gray, int gw, int gh, float* scratch, float* box,
                          cudaStream_t stream) noexcept {
    const int cells = gw * gh;
    if (cells <= 0) {
        return cudaSuccess;
    }
    const int block = 256;
    const int grid = (cells + block - 1) / block;
    seamBoxRowKernel<<<grid, block, 0, stream>>>(gray, gw, gh, scratch);
    if (const cudaError_t status = cudaGetLastError(); status != cudaSuccess) {
        return status;
    }
    seamBoxColKernel<<<grid, block, 0, stream>>>(scratch, gw, gh, box);
    return cudaGetLastError();
}

cudaError_t launchSeamEnergy(const float* box_a, const float* box_b, const float* gray_a,
                             const float* gray_b, const float* disp, int gw, int gh,
                             const SeamEnergyArgs& args, float* energy,
                             cudaStream_t stream) noexcept {
    const int cells = gw * gh;
    const int block = 256;
    const int grid = (cells + block - 1) / block;
    seamEnergyKernel<<<grid, block, 0, stream>>>(
        box_a, box_b, gray_a, gray_b, disp, gw, gh, args.w_color, args.w_grad, args.w_disp,
        args.inv_scale, args.color_lo, args.color_hi, args.grad_lo, args.grad_hi,
        args.norm_on != 0 ? 1 : 0, args.step_shift, energy);
    return cudaGetLastError();
}

cudaError_t launchSeamDp(const float* energy, const std::uint8_t* band, const float* x_eq,
                         const int* row_lo, const int* row_hi, int rows, int cols, float lambda,
                         float kappa, int corridor, const float* prev_path, float lambda_t,
                         const float* anchor_path, float lambda_a, float* path,
                         std::int8_t* back, int* parent, cudaStream_t stream) noexcept {
    if (rows <= 0 || cols <= 0) {
        return cudaSuccess;
    }
    const std::size_t shared = static_cast<std::size_t>(2) * static_cast<std::size_t>(cols) *
                               sizeof(float);
    const int block = cols < 128 ? 32 : 128;
    seamDpKernel<<<1, block, shared, stream>>>(energy, band, x_eq, row_lo, row_hi, rows, cols,
                                               lambda, kappa, corridor, prev_path, lambda_t,
                                               anchor_path, lambda_a, path, back, parent);
    return cudaGetLastError();
}

cudaError_t launchSeamPathCost(const float* energy, const std::uint8_t* band, int rows, int cols,
                               const float* path, const float* anchor, float* cost_solved,
                               float* cost_anchor, cudaStream_t stream) noexcept {
    if (rows <= 0 || cols <= 0) {
        return cudaSuccess;
    }
    const int block = 128;
    const int grid = (rows + block - 1) / block;
    seamPathCostKernel<<<grid, block, 0, stream>>>(energy, band, rows, cols, path, anchor,
                                                   cost_solved, cost_anchor);
    return cudaGetLastError();
}

}  // namespace hikquad::live::gpu
