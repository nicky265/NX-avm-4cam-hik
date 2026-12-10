// Test-only bridge to the CUDA DP: runs the kernels used by the live runtime on
// a synthetic cost map so tests can compare the GPU path with the CPU reference
// without configuring a whole engine. Not part of the live pipeline.
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "hikquad/live/dynamic_seam.hpp"

#include "gpu_stitch_internal.hpp"

namespace hikquad::live {
namespace {

void setError(std::string* error, const std::string& message) {
    if (error != nullptr) {
        *error = message;
    }
}

}  // namespace

bool solveSeamPathGpuForTest(const std::vector<float>& energy,
                             const std::vector<std::uint8_t>& band,
                             const std::vector<float>& x_eq, int rows, int cols, int feather,
                             double lambda, double kappa, int corridor, SeamPath* out,
                             std::string* error) {
    if (out == nullptr) {
        setError(error, "output path is null");
        return false;
    }
    out->path.assign(static_cast<std::size_t>(rows > 0 ? rows : 0),
                     std::numeric_limits<float>::quiet_NaN());
    out->missing_rows = rows > 0 ? rows : 0;
    if (rows <= 0 || cols <= 0) {
        setError(error, "rows/cols must be positive");
        return false;
    }
    const std::size_t cells = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    if (energy.size() < cells || band.size() < cells ||
        x_eq.size() < static_cast<std::size_t>(rows)) {
        setError(error, "energy/band/x_eq size mismatch");
        return false;
    }

    float* d_energy = nullptr;
    std::uint8_t* d_band = nullptr;
    float* d_x_eq = nullptr;
    float* d_path = nullptr;
    std::int8_t* d_back = nullptr;
    int* d_parent = nullptr;
    int* d_row_lo = nullptr;
    int* d_row_hi = nullptr;
    const auto free_all = [&]() {
        (void)cudaFree(d_energy);
        (void)cudaFree(d_band);
        (void)cudaFree(d_x_eq);
        (void)cudaFree(d_path);
        (void)cudaFree(d_back);
        (void)cudaFree(d_parent);
        (void)cudaFree(d_row_lo);
        (void)cudaFree(d_row_hi);
    };
    const auto alloc = [](void** pointer, std::size_t bytes) {
        return cudaMalloc(pointer, bytes) == cudaSuccess;
    };
    if (!alloc(reinterpret_cast<void**>(&d_energy), sizeof(float) * cells) ||
        !alloc(reinterpret_cast<void**>(&d_band), sizeof(std::uint8_t) * cells) ||
        !alloc(reinterpret_cast<void**>(&d_x_eq), sizeof(float) * static_cast<std::size_t>(rows)) ||
        !alloc(reinterpret_cast<void**>(&d_path), sizeof(float) * static_cast<std::size_t>(rows)) ||
        !alloc(reinterpret_cast<void**>(&d_back), sizeof(std::int8_t) * cells) ||
        !alloc(reinterpret_cast<void**>(&d_parent),
               sizeof(int) * static_cast<std::size_t>(rows)) ||
        !alloc(reinterpret_cast<void**>(&d_row_lo),
               sizeof(int) * static_cast<std::size_t>(rows)) ||
        !alloc(reinterpret_cast<void**>(&d_row_hi),
               sizeof(int) * static_cast<std::size_t>(rows))) {
        setError(error, "cudaMalloc failed in the seam test hook");
        free_all();
        (void)cudaGetLastError();
        return false;
    }
    std::vector<int> row_low;
    std::vector<int> row_high;
    // The hook's feather/corridor are grid cells: grid_div=1 keeps the
    // conversion identity while still routing through the one shared helper.
    int pinned_rows = 0;
    computeSeamRowBounds(band.data(), x_eq.data(), rows, cols, feather, corridor, 1, &row_low,
                         &row_high, &pinned_rows);
    // solveSeamPathCpu (the test reference) keeps rows without a band as NaN;
    // the live runtime pins them to x_eq as a hard-cut stability choice. Keep
    // the solver contract here so CPU and GPU stay comparable.
    for (int row = 0; row < rows; ++row) {
        bool empty_row = true;
        for (int col = 0; col < cols; ++col) {
            if (band[static_cast<std::size_t>(row) * cols + col] != 0) {
                empty_row = false;
                break;
            }
        }
        if (empty_row) {
            row_low[static_cast<std::size_t>(row)] = -1;
            row_high[static_cast<std::size_t>(row)] = -1;
        }
    }
    bool ok = cudaMemcpy(d_energy, energy.data(), sizeof(float) * cells,
                         cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(d_band, band.data(), sizeof(std::uint8_t) * cells,
                         cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(d_x_eq, x_eq.data(), sizeof(float) * static_cast<std::size_t>(rows),
                         cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(d_row_lo, row_low.data(), sizeof(int) * static_cast<std::size_t>(rows),
                         cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(d_row_hi, row_high.data(), sizeof(int) * static_cast<std::size_t>(rows),
                         cudaMemcpyHostToDevice) == cudaSuccess;
    if (ok) {
        ok = cudaMemset(d_path, 0xFF, sizeof(float) * static_cast<std::size_t>(rows)) ==
             cudaSuccess;
    }
    if (ok) {
        ok = gpu::launchSeamDp(d_energy, d_band, d_x_eq, d_row_lo, d_row_hi, rows, cols,
                               static_cast<float>(lambda), static_cast<float>(kappa), corridor,
                               d_path, d_back, d_parent, nullptr) == cudaSuccess &&
             cudaDeviceSynchronize() == cudaSuccess;
    }
    std::vector<float> raw(static_cast<std::size_t>(rows));
    if (ok) {
        ok = cudaMemcpy(raw.data(), d_path, sizeof(float) * static_cast<std::size_t>(rows),
                        cudaMemcpyDeviceToHost) == cudaSuccess;
    }
    free_all();
    if (!ok) {
        const cudaError_t status = cudaGetLastError();
        setError(error, std::string("seam test hook failed (") + cudaGetErrorName(status) + ": " +
                            cudaGetErrorString(status) + ")");
        (void)cudaGetLastError();
        return false;
    }
    filterSeamPath(raw.data(), rows, cols, x_eq.data(), corridor, &out->path);
    out->missing_rows = 0;
    for (float value : out->path) {
        if (!std::isfinite(value)) {
            ++out->missing_rows;
        }
    }
    return true;
}

}  // namespace hikquad::live
