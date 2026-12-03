#include "hikquad/live/frame_source.hpp"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <string>
#include <vector>

#include "hikquad/camera_array.hpp"
#include "hikquad/live/config.hpp"

namespace hikquad::live {
namespace {

PixelFormat toLiveFormat(MvGvspPixelType type) {
    switch (type) {
        case PixelType_Gvsp_BayerRG8: return PixelFormat::BayerRG8;
        case PixelType_Gvsp_BayerGR8: return PixelFormat::BayerGR8;
        case PixelType_Gvsp_BayerGB8: return PixelFormat::BayerGB8;
        case PixelType_Gvsp_BayerBG8: return PixelFormat::BayerBG8;
        case PixelType_Gvsp_Mono8: return PixelFormat::Mono8;
        case PixelType_Gvsp_RGB8_Packed: return PixelFormat::RGB8;
        case PixelType_Gvsp_BGR8_Packed: return PixelFormat::BGR8;
        default: return PixelFormat::Unknown;
    }
}

hikquad::CameraConfig makeLegacyCamera(const CameraLiveConfig& source, int index) {
    hikquad::CameraConfig camera;
    if (index < static_cast<int>(source.serials.size())) {
        camera.serial = source.serials[static_cast<std::size_t>(index)];
    }
    camera.role = "cam" + std::to_string(index + 1);
    camera.width = source.width;
    camera.height = source.height;
    camera.pixel_format = source.pixel_format;
    camera.adc_bit_depth = source.adc_bits;
    camera.frame_rate_enable = true;
    camera.frame_rate = source.fps;
    camera.exposure_us = source.exposure_us;
    camera.gain_db = source.gain_db;
    camera.exposure_auto = "Off";
    camera.gain_auto = "Off";
    camera.trigger_mode = source.software_trigger ? "On" : "Off";
    camera.trigger_source = "Software";
    camera.image_node_num = source.image_node_num;
    camera.usb_transfer_ways = source.usb_transfer_ways;
    camera.usb_transfer_size = source.usb_transfer_size;
    camera.grab_timeout_ms = source.grab_timeout_ms;
    camera.grab_strategy = source.grab_strategy;
    // The live pipeline keeps raw sensor data (Bayer) in the hot path; the
    // legacy array also produces bgr, which we ignore. dir01 replaces this.
    camera.keep_raw = true;
    return camera;
}

}  // namespace

struct CameraFrameSource::Impl {
    CameraLiveConfig config;
    std::unique_ptr<hikquad::CameraArray> array;
    bool running = false;
    cv::Size size{0, 0};
    std::int64_t wall_to_mono_offset_ns = 0;
    std::string label;
};

CameraFrameSource::CameraFrameSource(const CameraLiveConfig& camera_config)
    : impl_(std::make_unique<Impl>()) {
    impl_->config = camera_config;
}

CameraFrameSource::~CameraFrameSource() { stop(); }

void CameraFrameSource::start(const FrameSourceConfig& config) {
    if (impl_->running) {
        throw std::logic_error("CameraFrameSource: already started");
    }
    const int count = config.camera_count > 0 ? config.camera_count : impl_->config.count;
    if (count <= 0) {
        throw std::invalid_argument("CameraFrameSource: camera_count must be positive");
    }
    hikquad::ArrayConfig array_config;
    array_config.camera_count = count;
    array_config.device_order = impl_->config.device_order;
    array_config.software_trigger = impl_->config.software_trigger;
    array_config.grab_timeout_ms = impl_->config.grab_timeout_ms;
    array_config.cameras.reserve(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
        array_config.cameras.push_back(makeLegacyCamera(impl_->config, i));
    }

    impl_->array = std::make_unique<hikquad::CameraArray>();
    impl_->array->open(array_config);
    impl_->size = cv::Size(impl_->config.width, impl_->config.height);
    impl_->wall_to_mono_offset_ns = systemNowNs() - monotonicNowNs();
    impl_->label = "camera(" + std::to_string(count) + "x " +
                   std::to_string(impl_->config.width) + "x" +
                   std::to_string(impl_->config.height) + "@" +
                   std::to_string(impl_->config.fps) + ")";
    impl_->running = true;
}

void CameraFrameSource::stop() {
    if (!impl_) {
        return;
    }
    impl_->running = false;
    if (impl_->array) {
        impl_->array->stop();
        impl_->array->close();
        impl_->array.reset();
    }
}

bool CameraFrameSource::waitFrameSet(SyncedSet& out, std::chrono::milliseconds timeout) {
    out.frames.clear();
    out.pair_ok = false;
    out.stale = false;
    out.skew_ms = 0.0;
    out.drop_reason.clear();
    if (!impl_->running) {
        return false;
    }
    if (timeout.count() <= 0) {
        return false;
    }

    // P1: the legacy captureOnce() blocks internally (grab timeout). dir01
    // replaces this with a timed, latest-wins per-camera queue.
    hikquad::FrameSet legacy = impl_->array->captureOnce();
    out.index = legacy.index;
    out.frames.reserve(legacy.frames.size());
    for (hikquad::Frame& source : legacy.frames) {
        Frame frame;
        frame.camera_index = source.camera_index;
        frame.serial = source.serial;
        frame.sequence = source.sequence;
        frame.width = source.width;
        frame.height = source.height;
        if (!source.raw.empty()) {
            frame.raw = source.raw;
            frame.format = toLiveFormat(source.source_pixel_type);
            if (frame.format == PixelFormat::Unknown) {
                frame.format = source.raw.channels() == 3 ? PixelFormat::BGR8
                                                          : PixelFormat::Mono8;
            }
        } else {
            frame.raw = source.bgr;
            frame.format = PixelFormat::BGR8;
        }
        frame.device_ts_ticks = source.device_timestamp_ticks;
        frame.device_tick_hz = impl_->config.device_tick_hz;
        frame.device_ts_ns =
            source.device_timestamp_ticks > 0 && impl_->config.device_tick_hz > 0.0
                ? static_cast<std::int64_t>(static_cast<double>(source.device_timestamp_ticks) *
                                            1.0e9 / impl_->config.device_tick_hz)
                : -1;
        const auto host_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                 source.host_time.time_since_epoch())
                                 .count();
        frame.host_time_ns = host_ns;
        frame.host_rx_ns = host_ns > 0 ? host_ns - impl_->wall_to_mono_offset_ns
                                       : monotonicNowNs();
        frame.exposure_us = source.exposure_us;
        frame.gain_db = source.gain_db;
        frame.frame_number = source.sequence;
        frame.complete = source.complete;
        frame.lost_packets = source.lost_packets;
        frame.transport_size = source.transport_size;
        frame.expected_size = source.expected_size;
        out.frames.push_back(std::move(frame));
    }
    std::sort(out.frames.begin(), out.frames.end(), [](const Frame& a, const Frame& b) {
        return a.camera_index < b.camera_index;
    });
    out.skew_ms = legacy.skew_ms;
    return true;
}

bool CameraFrameSource::running() const { return impl_->running; }
bool CameraFrameSource::exhausted() const { return false; }
std::string CameraFrameSource::name() const {
    return impl_->running ? impl_->label : "camera(stopped)";
}
int CameraFrameSource::cameraCount() const { return impl_->config.count; }
cv::Size CameraFrameSource::frameSize() const { return impl_->size; }

}  // namespace hikquad::live
