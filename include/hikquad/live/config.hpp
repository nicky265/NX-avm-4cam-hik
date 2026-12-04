// Frozen interface: live pipeline configuration (config/live.json).
//
// Paths follow the existing project convention: relative paths are resolved
// against the process working directory. Run the app from the repository root
// (or use absolute paths) so "../Calibration/2026-12-3_1" resolves.
//
// P2 extension owners:
//   - dir01 may add camera capture keys (consumed by CameraLiveConfig)
//   - dir03 may add gpu keys (GpuStitchConfig)
//   - dir04 may add display keys (DisplaySinkConfig)
//   - dir07 may add stats keys (Stats::Config)
// Coordinate field additions with the architect/Lead; this file is frozen for P1.
#pragma once

#include <string>
#include <vector>

#include "hikquad/live/display.hpp"
#include "hikquad/live/frame_source.hpp"
#include "hikquad/live/stats.hpp"

namespace hikquad::live {

struct CameraLiveConfig {
    int count = 4;
    std::vector<std::string> serials;  // empty -> USB port order
    int width = 1840;
    int height = 1840;
    int offset_x = 616;
    int offset_y = 104;
    double fps = 20.0;
    /// Device timestamp tick rate used to convert nDevTimeStamp to ns.
    double device_tick_hz = 1.0e9;
    std::string pixel_format = "BayerRG8";
    std::string adc_bits = "Bits_12";
    double exposure_us = 15000.0;
    double gain_db = 10.0;
    bool software_trigger = false;
    std::string device_order = "usb_port";
    int image_node_num = 8;
    int usb_transfer_ways = 8;
    int usb_transfer_size = 1048576;
    int grab_timeout_ms = 3000;
    std::string grab_strategy = "OldestFirst";
};

struct GpuLiveConfig {
    bool enabled = true;
    int device_id = 0;
    bool use_pinned_host = true;
    int streams = 1;
};

struct LiveConfig {
    std::string source = "camera";  // camera|replay
    int camera_count = 4;
    std::string calibration_dir = "../Calibration/2026-12-3_1";
    std::string lut_dir;  // empty -> calibration_dir
    int out_width = 2048;
    int out_height = 512;
    std::string stitch_backend = "cpu";  // cpu|gpu

    CameraLiveConfig camera;
    ReplaySourceOptions replay;
    GpuLiveConfig gpu;
    DisplaySinkConfig display;
    Stats::Config stats;
};

/// Load and schema-check config/live.json. Throws std::runtime_error.
LiveConfig loadLiveConfig(const std::string& path);

/// Same search order as findDefaultConfig(): ./config/live.json, then
/// <exe_dir>/../config/live.json. Throws when not found.
LiveConfig loadDefaultLiveConfig();

/// Empty when not found.
std::string findDefaultLiveConfigPath();

/// Validate config against the calibration/LUT on disk:
///   camera.width/height == every intrinsics.yml width/height
///   LUT/weight output geometry == out_width/out_height
///   LUT map coordinates stay inside the configured source geometry
/// Throws std::runtime_error with a precise, actionable message.
void validateLiveConfig(const LiveConfig& config);

}  // namespace hikquad::live
