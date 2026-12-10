#pragma once

#include <chrono>
#include <cstdint>
#include <memory>
#include <opencv2/core.hpp>
#include <string>

#include "device_info.hpp"
#include "pixel_format.hpp"

namespace hikquad {

struct CameraConfig {
    std::string serial;
    std::string role;  // e.g. cam1..cam4, clockwise physical order
    int index = -1;

    int width = 1440;
    int height = 1080;
    int offset_x = 0;
    int offset_y = 0;
    std::string pixel_format = "BayerRG8";
    std::string adc_bit_depth = "Bits_12";
    int binning = 1;
    int decimation = 1;
    bool reverse_x = false;
    bool reverse_y = false;
    int bayer_conversion_quality = 1;
    bool keep_raw = false;

    bool frame_rate_enable = true;
    double frame_rate = 30.0;
    double exposure_us = 5000.0;
    std::string exposure_auto = "Off";
    double gain_db = 0.0;
    std::string gain_auto = "Off";
    std::string white_balance_auto = "Off";
    double balance_ratio_red = 0.0;
    double balance_ratio_green = 0.0;
    double balance_ratio_blue = 0.0;
    bool gamma_enable = false;

    std::string trigger_mode = "Off";
    std::string trigger_source = "Software";
    std::string trigger_activation = "RisingEdge";
    /// Extra delay applied after each software trigger (GenICam TriggerDelay, us).
    /// Used by the optional software-trigger mode to stagger exposures; ignored
    /// in free-run.
    double trigger_delay_us = 0.0;

    int image_node_num = 8;
    int usb_transfer_ways = 8;        // MV_USB_SetTransferWays, max 8 on this model
    int usb_transfer_size = 1048576;  // MV_USB_SetTransferSize, bytes
    bool throughput_limit_mode = false;
    double throughput_limit_mbps = 0.0;
    int transfer_size = 0;
    int grab_timeout_ms = 3000;
    int incomplete_frame_retries = 3;
    std::string grab_strategy = "OldestFirst";
};

/// State reported by the camera after the configuration was applied.
struct CameraSettings {
    std::string serial;
    std::string role;
    std::string model;
    int width = 0;
    int height = 0;
    std::string pixel_format;
    double frame_rate = 0.0;
    double resulting_frame_rate = 0.0;
    double exposure_us = 0.0;
    double gain_db = 0.0;
    unsigned int usb_transfer_ways = 0;
    unsigned int usb_transfer_size = 0;
};

struct Frame {
    int camera_index = -1;
    std::string serial;
    uint64_t sequence = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    MvGvspPixelType source_pixel_type = PixelType_Gvsp_Undefined;
    std::string source_pixel_format;
    cv::Mat bgr;
    cv::Mat raw;
    std::chrono::system_clock::time_point host_time;
    int64_t host_timestamp_ms = 0;
    uint64_t device_timestamp_ticks = 0;
    double exposure_us = 0.0;
    double gain_db = 0.0;
    uint64_t transport_size = 0;
    uint64_t expected_size = 0;
    uint32_t lost_packets = 0;
    bool complete = false;
};

/// Outcome of a raw (no-conversion) grab. `NoData` means the SDK had no frame
/// within the timeout; `Incomplete` means a truncated USB3 Vision frame was
/// dropped by the capture thread (the caller decides whether to retry).
enum class RawGrabStatus { Ok, NoData, Incomplete };

class Camera {
public:
    Camera();
    ~Camera();

    Camera(const Camera&) = delete;
    Camera& operator=(const Camera&) = delete;

    void open(const CameraConfig& config);
    void close() noexcept;

    void start();
    void stop() noexcept;
    bool grab(Frame& frame, int timeout_ms);
    bool grab(Frame& frame) {
        return grab(frame, config_.grab_timeout_ms);
    }

    /// Zero-copy raw capture path used by the live pipeline.
    ///
    /// Copies exactly the device frame (stride-aware) into `raw_dst` as an
    /// 8-bit/16-bit single-channel cv::Mat, reusing its buffer when the shape
    /// and type already match (no per-frame allocation after the first call).
    /// `frame.raw` aliases `raw_dst`; no BGR conversion and no clone are
    /// performed. On `Ok` the information buffer has already been released, so
    /// the caller owns the pixels. `Incomplete` is returned (not thrown) for a
    /// truncated frame; the capture thread counts and drops it.
    RawGrabStatus grabRaw(Frame& frame, cv::Mat& raw_dst, int timeout_ms);

    /// Device timestamp tick frequency in Hz, read from the SDK. Returns 0 when
    /// the node is unavailable (the live source then estimates drift itself).
    double deviceTickFrequency() const;

    bool triggerSoftware();

    CameraSettings settings() const;

    /// Runtime parameter updates, allowed while grabbing (software AE).
    ///
    /// GenICam normally permits ExposureTime/Gain writes during acquisition;
    /// on this model a rejected write (e.g. MV_E_GC_ACCESS 0x80000106) returns
    /// false and is logged with its status code instead of throwing, so the
    /// caller can decide to stop adjusting rather than abort the stream.
    bool setExposureTime(double exposure_us);
    bool setGain(double gain_db);

    /// Read back the value the device actually holds (not the requested one).
    /// Return false when the node is unavailable or the camera is closed.
    bool readExposureTime(double* exposure_us) const;
    bool readGain(double* gain_db) const;

    const DeviceInfo& deviceInfo() const noexcept {
        return device_;
    }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    CameraConfig config_;
    DeviceInfo device_;
};

}  // namespace hikquad
