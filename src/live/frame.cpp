#include "hikquad/live/frame.hpp"

#include <ctime>
#include <mutex>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

namespace hikquad::live {

const char* pixelFormatName(PixelFormat format) noexcept {
    switch (format) {
        case PixelFormat::BayerRG8: return "BayerRG8";
        case PixelFormat::BayerGR8: return "BayerGR8";
        case PixelFormat::BayerGB8: return "BayerGB8";
        case PixelFormat::BayerBG8: return "BayerBG8";
        case PixelFormat::Mono8: return "Mono8";
        case PixelFormat::BGR8: return "BGR8";
        case PixelFormat::RGB8: return "RGB8";
        case PixelFormat::Unknown: break;
    }
    return "Unknown";
}

bool isBayer(PixelFormat format) noexcept {
    return format == PixelFormat::BayerRG8 || format == PixelFormat::BayerGR8 ||
           format == PixelFormat::BayerGB8 || format == PixelFormat::BayerBG8;
}

int channels(PixelFormat format) noexcept {
    switch (format) {
        case PixelFormat::BGR8:
        case PixelFormat::RGB8:
            return 3;
        case PixelFormat::Unknown:
            return 0;
        default:
            return 1;
    }
}

int openCvBayerCode(PixelFormat format) noexcept {
    // OpenCV's Bayer naming is inverted for RGGB relative to the sensor name.
    // This matches hikquad::openCvBayerCode() in src/pixel_format.cpp.
    switch (format) {
        case PixelFormat::BayerRG8: return cv::COLOR_BayerBG2BGR;  // RGGB
        case PixelFormat::BayerBG8: return cv::COLOR_BayerRG2BGR;  // BGGR
        case PixelFormat::BayerGB8: return cv::COLOR_BayerGR2BGR;  // GBRG
        case PixelFormat::BayerGR8: return cv::COLOR_BayerGB2BGR;  // GRBG
        default: return -1;
    }
}

std::size_t FrameBuffer::bytes() const noexcept {
    if (image.empty()) {
        return 0;
    }
    return image.total() * image.elemSize();
}

struct FramePool::Impl {
    int width = 0;
    int height = 0;
    int cv_type = 0;
    std::vector<std::shared_ptr<FrameBuffer>> slots;
    std::size_t cursor = 0;
    mutable std::mutex mutex;
};

FramePool::FramePool(int width, int height, int cv_type, std::size_t slot_count)
    : impl_(std::make_shared<Impl>()) {
    if (width <= 0 || height <= 0 || slot_count == 0) {
        throw std::invalid_argument("FramePool: width/height/slot_count must be positive");
    }
    impl_->width = width;
    impl_->height = height;
    impl_->cv_type = cv_type;
    impl_->slots.reserve(slot_count);
    for (std::size_t i = 0; i < slot_count; ++i) {
        auto buffer = std::make_shared<FrameBuffer>();
        buffer->width = width;
        buffer->height = height;
        buffer->image.create(height, width, cv_type);
        impl_->slots.push_back(std::move(buffer));
    }
}

FramePool::~FramePool() = default;
FramePool::FramePool(FramePool&&) noexcept = default;
FramePool& FramePool::operator=(FramePool&&) noexcept = default;

std::shared_ptr<FrameBuffer> FramePool::acquire() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    const std::size_t count = impl_->slots.size();
    for (std::size_t k = 0; k < count; ++k) {
        const std::size_t index = (impl_->cursor + k) % count;
        // The pool holds exactly one reference to a free slot.
        if (impl_->slots[index].use_count() == 1) {
            impl_->cursor = (index + 1) % count;
            return impl_->slots[index];
        }
    }
    return nullptr;
}

std::size_t FramePool::slotCount() const noexcept { return impl_->slots.size(); }

std::size_t FramePool::freeCount() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    std::size_t free_slots = 0;
    for (const auto& slot : impl_->slots) {
        if (slot.use_count() == 1) {
            ++free_slots;
        }
    }
    return free_slots;
}

int FramePool::width() const noexcept { return impl_->width; }
int FramePool::height() const noexcept { return impl_->height; }
int FramePool::cvType() const noexcept { return impl_->cv_type; }

bool Frame::empty() const noexcept { return raw.empty() || width == 0 || height == 0; }

std::int64_t Frame::exposureMidNs() const noexcept {
    std::int64_t base = device_ts_ns;
    if (base < 0) {
        base = host_rx_ns > 0 ? host_rx_ns : host_time_ns;
    }
    if (exposure_us > 0.0) {
        base += static_cast<std::int64_t>(exposure_us * 1000.0 * 0.5);
    }
    return base;
}

std::int64_t monotonicNowNs() noexcept {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return static_cast<std::int64_t>(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
}

std::int64_t systemNowNs() noexcept {
    timespec ts{};
    clock_gettime(CLOCK_REALTIME, &ts);
    return static_cast<std::int64_t>(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
}

}  // namespace hikquad::live
