// Frozen interface: live frame containers and frame pool.
//
// This header MUST stay free of MVS (MvCameraControl) and CUDA types so the new
// pipeline can be built and tested without a camera or a GPU.
//
// P2 extension owners:
//   - capture / replay frame production and pool tuning: dir01 (capture*.cpp, sync*.cpp)
//   - optional device-side views/upload: dir03 (gpu/*.cu) via GpuStitchEngine
//   - display may keep its own latest frame: dir04 (display*.cpp)
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace hikquad::live {

/// Native sensor pixel layout. `raw` always holds this layout unchanged; no
/// conversion to BGR happens on the capture path.
enum class PixelFormat {
    Unknown = 0,
    BayerRG8,  // RGGB
    BayerGR8,  // GRBG
    BayerGB8,  // GBRG
    BayerBG8,  // BGGR
    Mono8,
    BGR8,
    RGB8,
};

const char* pixelFormatName(PixelFormat format) noexcept;
bool isBayer(PixelFormat format) noexcept;
int channels(PixelFormat format) noexcept;
/// OpenCV demosaic code for a Bayer layout, or -1 when not Bayer.
int openCvBayerCode(PixelFormat format) noexcept;

/// Owns one preallocated image buffer. `image` is acquired from a FramePool and
/// referenced by Frame::raw; consumers keep the shared_ptr alive (zero copy).
struct FrameBuffer {
    cv::Mat image;
    int width = 0;
    int height = 0;

    std::size_t bytes() const noexcept;
};

/// Fixed-size pool of FrameBuffers at a fixed geometry/type.
///
/// acquire() never allocates and never clones: it returns a free slot whose
/// only owner is the pool (use_count()==1). When every slot is referenced it
/// returns nullptr so the caller can drop a frame instead of racing a reader.
class FramePool {
public:
    FramePool(int width, int height, int cv_type, std::size_t slot_count);
    ~FramePool();
    FramePool(FramePool&&) noexcept;
    FramePool& operator=(FramePool&&) noexcept;
    FramePool(const FramePool&) = delete;
    FramePool& operator=(const FramePool&) = delete;

    /// Null when all slots are in use.
    std::shared_ptr<FrameBuffer> acquire();

    std::size_t slotCount() const noexcept;
    std::size_t freeCount() const;
    int width() const noexcept;
    int height() const noexcept;
    int cvType() const noexcept;

private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

/// One camera frame. The payload is a non-owning cv::Mat view into `buffer`
/// (or into storage owned by the camera source); consumers must not modify it.
struct Frame {
    int camera_index = -1;
    std::string serial;
    std::uint64_t sequence = 0;  ///< per-camera frame sequence from the source
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    PixelFormat format = PixelFormat::Unknown;
    cv::Mat raw;  ///< CV_8UC1 Bayer/Mono, CV_8UC3 BGR/RGB; no forced clone
    std::shared_ptr<FrameBuffer> buffer;

    /// Camera/replay exposure start mapped to the host CLOCK_MONOTONIC_RAW
    /// timebase, in ns; -1 when the source has no usable timestamp.
    ///
    /// The live camera path fills this with "estimated exposure start" =
    /// host-mapped device stamp - exposure_us (see
    /// docs/DESIGN_01_CAPTURE_SYNC.md). Consumers that need the exposure
    /// midpoint must use exposureMidNs() (start + exposure/2), not this field.
    /// Sync uses differences of exposureMidNs(), so the exact anchor cancels.
    std::int64_t device_ts_ns = -1;
    std::uint64_t device_ts_ticks = 0;  ///< raw 64-bit MVS device stamp
    double device_tick_hz = 0.0;        ///< SDK value, or regression estimate; 0 when unknown

    std::int64_t host_rx_ns = 0;    ///< CLOCK_MONOTONIC_RAW at receive/complete
    std::int64_t host_time_ns = 0;  ///< system clock (epoch) at receive/complete

    double exposure_us = 0.0;
    double gain_db = 0.0;
    std::uint64_t frame_number = 0;
    bool complete = false;  ///< all transport packets present
    std::uint32_t lost_packets = 0;
    std::uint64_t transport_size = 0;
    std::uint64_t expected_size = 0;

    bool empty() const noexcept;
    /// Exposure midpoint used for sync; falls back to host receive time.
    std::int64_t exposureMidNs() const noexcept;
};

/// A group of frames that the synchronizer paired into one output instant.
struct SyncedSet {
    std::uint64_t index = 0;
    std::vector<Frame> frames;
    std::int64_t target_ns = 0;  ///< estimated common exposure midpoint
    double skew_ms = 0.0;        ///< max-min exposure midpoint, milliseconds
    bool pair_ok = false;
    bool stale = false;
    std::string drop_reason;
};

using FrameSet = SyncedSet;

std::int64_t monotonicNowNs() noexcept;
std::int64_t systemNowNs() noexcept;

}  // namespace hikquad::live
