#include "hikquad/live/config.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <unistd.h>

#include "hikquad/calib_io.hpp"
#include "hikquad/lut.hpp"

namespace hikquad::live {
namespace {

namespace fs = std::filesystem;

std::string lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

double numberOr(const cv::FileNode& node, const char* key, double fallback) {
    const cv::FileNode& value = node[key];
    if (value.isNone()) {
        return fallback;
    }
    if (value.isInt()) {
        return static_cast<int>(value);
    }
    if (value.isReal()) {
        return static_cast<double>(value);
    }
    if (value.isString()) {
        try {
            return std::stod(static_cast<std::string>(value));
        } catch (const std::exception&) {
            return fallback;
        }
    }
    return fallback;
}

int intOr(const cv::FileNode& node, const char* key, int fallback) {
    return static_cast<int>(numberOr(node, key, fallback));
}

bool boolOr(const cv::FileNode& node, const char* key, bool fallback) {
    return numberOr(node, key, fallback ? 1.0 : 0.0) != 0.0;
}

std::string stringOr(const cv::FileNode& node, const char* key, const std::string& fallback) {
    const cv::FileNode& value = node[key];
    if (value.isNone() || !value.isString()) {
        return fallback;
    }
    return static_cast<std::string>(value);
}

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error("live config: " + message);
    }
}

void readSerials(const cv::FileNode& node, std::vector<std::string>* serials) {
    serials->clear();
    if (!node.isSeq()) {
        return;
    }
    for (const cv::FileNode& item : node) {
        if (item.isString()) {
            serials->push_back(static_cast<std::string>(item));
        }
    }
}

std::string lutRoot(const LiveConfig& config) {
    return config.lut_dir.empty() ? config.calibration_dir : config.lut_dir;
}

}  // namespace

LiveConfig loadLiveConfig(const std::string& path) {
    cv::FileStorage storage;
    try {
        storage.open(path, cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
    } catch (const cv::Exception& e) {
        throw std::runtime_error("cannot open live config " + path + ": " + e.what());
    }
    if (!storage.isOpened()) {
        throw std::runtime_error("cannot open live config " + path);
    }
    const cv::FileNode root = storage.root();
    require(root.isMap(), path + " must contain a JSON object");

    LiveConfig config;
    config.source = lower(stringOr(root, "source", config.source));
    config.camera_count = intOr(root, "camera_count", config.camera_count);
    config.calibration_dir =
        stringOr(root, "calibration_dir", config.calibration_dir);
    config.lut_dir = stringOr(root, "lut_dir", config.lut_dir);
    config.out_width = intOr(root, "out_width", config.out_width);
    config.out_height = intOr(root, "out_height", config.out_height);
    config.stitch_backend = lower(stringOr(root, "stitch_backend", config.stitch_backend));

    cv::FileNode capture = root["capture"];
    cv::FileNode camera = root["camera"];
    if (camera.isNone()) {
        camera = capture;
    }
    if (!camera.isNone()) {
        config.camera.width = intOr(camera, "width", config.camera.width);
        config.camera.height = intOr(camera, "height", config.camera.height);
        config.camera.offset_x = intOr(camera, "offset_x", config.camera.offset_x);
        config.camera.offset_y = intOr(camera, "offset_y", config.camera.offset_y);
        config.camera.fps = numberOr(camera, "fps", config.camera.fps);
        config.camera.device_tick_hz =
            numberOr(camera, "device_tick_hz", config.camera.device_tick_hz);
        config.camera.pixel_format =
            stringOr(camera, "pixel_format", config.camera.pixel_format);
        config.camera.adc_bits = stringOr(camera, "adc_bits", config.camera.adc_bits);
        config.camera.exposure_us = numberOr(camera, "exposure_us", config.camera.exposure_us);
        config.camera.gain_db = numberOr(camera, "gain_db", config.camera.gain_db);
        config.camera.software_trigger =
            boolOr(camera, "software_trigger", config.camera.software_trigger);
        config.camera.device_order =
            stringOr(camera, "device_order", config.camera.device_order);
        config.camera.image_node_num =
            intOr(camera, "image_node_num", config.camera.image_node_num);
        config.camera.usb_transfer_ways =
            intOr(camera, "usb_transfer_ways", config.camera.usb_transfer_ways);
        config.camera.usb_transfer_size =
            intOr(camera, "usb_transfer_size", config.camera.usb_transfer_size);
        config.camera.grab_timeout_ms =
            intOr(camera, "grab_timeout_ms", config.camera.grab_timeout_ms);
        config.camera.grab_strategy =
            stringOr(camera, "grab_strategy", config.camera.grab_strategy);
        readSerials(camera["serials"], &config.camera.serials);
    }
    // `count` inside the camera block wins over a camera_count at the root.
    config.camera.count = intOr(camera, "count", config.camera_count);
    if (config.camera.count <= 0) {
        config.camera.count = config.camera_count;
    }

    const cv::FileNode stitch = root["stitch"];
    if (!stitch.isNone()) {
        config.out_width = intOr(stitch, "out_width", config.out_width);
        config.out_height = intOr(stitch, "out_height", config.out_height);
        config.stitch_backend =
            lower(stringOr(stitch, "backend", config.stitch_backend));
    }

    const cv::FileNode replay = root["replay"];
    if (!replay.isNone()) {
        config.replay.dir = stringOr(replay, "dir", config.replay.dir);
        config.replay.mode = parseReplayMode(lower(stringOr(replay, "mode", "auto")));
        config.replay.loop = boolOr(replay, "loop", config.replay.loop);
        config.replay.realtime = boolOr(replay, "realtime", config.replay.realtime);
        config.replay.fps = numberOr(replay, "fps", config.replay.fps);
        config.replay.device_tick_hz =
            numberOr(replay, "device_tick_hz", config.replay.device_tick_hz);
    }

    const cv::FileNode gpu = root["gpu"];
    if (!gpu.isNone()) {
        config.gpu.enabled = boolOr(gpu, "enabled", config.gpu.enabled);
        config.gpu.device_id = intOr(gpu, "device_id", config.gpu.device_id);
        config.gpu.use_pinned_host = boolOr(gpu, "use_pinned_host", config.gpu.use_pinned_host);
        config.gpu.streams = intOr(gpu, "streams", config.gpu.streams);
    }

    const cv::FileNode display = root["display"];
    if (!display.isNone()) {
        config.display.backend = lower(stringOr(display, "backend", config.display.backend));
        config.display.out_path = stringOr(display, "out_path", config.display.out_path);
        config.display.jpeg_quality =
            intOr(display, "jpeg_quality", config.display.jpeg_quality);
        config.display.port = intOr(display, "port", config.display.port);
        config.display.bitrate_bps = intOr(display, "bitrate_bps", config.display.bitrate_bps);
        config.display.verbose = boolOr(display, "verbose", config.display.verbose);
    }

    const cv::FileNode stats = root["stats"];
    if (!stats.isNone()) {
        config.stats.enabled = boolOr(stats, "enabled", config.stats.enabled);
        config.stats.window =
            static_cast<std::size_t>(std::max(1, intOr(stats, "window", 300)));
        config.stats.csv_path = stringOr(stats, "csv_path", config.stats.csv_path);
        config.stats.status_port = intOr(stats, "status_port", config.stats.status_port);
    }

    // Geometry is shared between the camera and the stitched output.
    config.display.width = config.out_width;
    config.display.height = config.out_height;
    if (config.display.fps <= 0.0) {
        config.display.fps = config.camera.fps > 0.0 ? config.camera.fps : 20.0;
    }
    if (config.replay.fps <= 0.0) {
        config.replay.fps = config.camera.fps > 0.0 ? config.camera.fps : 20.0;
    }

    require(config.camera_count > 0 && config.camera_count <= 8,
            "camera_count must be 1..8");
    require(config.camera.width > 0 && config.camera.height > 0,
            "camera width/height must be positive");
    require(config.out_width > 0 && config.out_height > 0,
            "output width/height must be positive");
    require(config.source == "camera" || config.source == "replay",
            "source must be camera|replay, got '" + config.source + "'");
    // "none" is the diagnostic/source-only mode: the calibration/LUT does not
    // match the camera geometry, so stitching must be skipped explicitly
    // (e.g. the 1840 production capture config against the 3072 calibration).
    require(config.stitch_backend == "cpu" || config.stitch_backend == "gpu" ||
                config.stitch_backend == "none",
            "stitch backend must be cpu|gpu|none, got '" + config.stitch_backend + "'");
    require(config.stitch_backend != "none" || config.display.backend == "none",
            "stitch backend none only supports display backend none, got '" +
                config.display.backend + "'");
    require(config.display.backend == "none" || config.display.backend == "file" ||
                config.display.backend == "mjpeg" || config.display.backend == "rtsp" ||
                config.display.backend == "webrtc",
            "display backend must be none|file|mjpeg|rtsp|webrtc, got '" +
                config.display.backend + "'");
    if (config.source == "replay") {
        require(!config.replay.dir.empty(), "replay.dir must not be empty");
    }
    return config;
}

std::string findDefaultLiveConfigPath() {
    std::error_code ec;
    if (fs::exists("config/live.json", ec)) {
        return "config/live.json";
    }
    char buffer[4096];
    const ssize_t length = ::readlink("/proc/self/exe", buffer, sizeof(buffer) - 1);
    if (length > 0) {
        buffer[length] = '\0';
        const fs::path candidate =
            fs::path(buffer).parent_path().parent_path() / "config" / "live.json";
        if (fs::exists(candidate, ec)) {
            return candidate.string();
        }
    }
    return {};
}

LiveConfig loadDefaultLiveConfig() {
    const std::string path = findDefaultLiveConfigPath();
    if (path.empty()) {
        throw std::runtime_error(
            "config/live.json not found (looked in ./config and <exe>/../config)");
    }
    return loadLiveConfig(path);
}

void validateLiveConfig(const LiveConfig& config) {
    require(!config.calibration_dir.empty(), "calibration_dir is empty");
    std::error_code ec;
    require(fs::is_directory(config.calibration_dir, ec),
            "calibration_dir does not exist: " + config.calibration_dir);

    const int camera_count = config.camera.count > 0 ? config.camera.count : config.camera_count;
    require(camera_count > 0 && camera_count <= 8, "camera count must be 1..8");

    for (int camera = 0; camera < camera_count; ++camera) {
        const std::string dir =
            (fs::path(config.calibration_dir) / ("camera_" + std::to_string(camera))).string();
        const std::string intrinsics_path = (fs::path(dir) / "intrinsics.yml").string();
        require(fs::exists(intrinsics_path, ec), "missing " + intrinsics_path);
        hikquad::Intrinsics intrinsics;
        try {
            intrinsics = hikquad::readIntrinsicsYml(intrinsics_path);
        } catch (const std::exception& e) {
            throw std::runtime_error("cannot read " + intrinsics_path + ": " + e.what());
        }
        if (intrinsics.width != config.camera.width ||
            intrinsics.height != config.camera.height) {
            std::ostringstream message;
            message << "size mismatch: camera " << camera << " intrinsics are "
                    << intrinsics.width << "x" << intrinsics.height << " but config camera is "
                    << config.camera.width << "x" << config.camera.height
                    << " (fix camera.width/height or point calibration_dir at the right set)";
            throw std::runtime_error("live config: " + message.str());
        }

        const std::string lut_path =
            (fs::path(lutRoot(config)) / ("camera_" + std::to_string(camera)) / "lut.bin")
                .string();
        require(fs::exists(lut_path, ec), "missing " + lut_path);
        hikquad::Lut lut;
        try {
            lut = hikquad::readLutBin(lut_path, camera);
        } catch (const std::exception& e) {
            throw std::runtime_error("cannot read " + lut_path + ": " + e.what());
        }
        if (lut.width != config.out_width || lut.height != config.out_height) {
            std::ostringstream message;
            message << "LUT " << lut_path << " is " << lut.width << "x" << lut.height
                    << " but output is " << config.out_width << "x" << config.out_height;
            throw std::runtime_error("live config: " + message.str());
        }
        double min_x = 0.0;
        double max_x = 0.0;
        double min_y = 0.0;
        double max_y = 0.0;
        cv::minMaxLoc(lut.mapx, &min_x, &max_x);
        cv::minMaxLoc(lut.mapy, &min_y, &max_y);
        (void)min_x;
        (void)min_y;
        if (max_x < 0.0 || max_y < 0.0 || max_x > static_cast<double>(config.camera.width) ||
            max_y > static_cast<double>(config.camera.height)) {
            std::ostringstream message;
            message << "LUT " << lut_path << " maps up to (" << max_x << ", " << max_y
                    << ") but camera source is " << config.camera.width << "x"
                    << config.camera.height;
            throw std::runtime_error("live config: " + message.str());
        }

        const std::string weight_path = (fs::path(dir) / "weight.bin").string();
        if (fs::exists(weight_path, ec)) {
            const cv::Mat weight = hikquad::readWeightBin(weight_path, camera);
            if (weight.cols != config.out_width || weight.rows != config.out_height) {
                throw std::runtime_error("live config: weight geometry mismatch in " +
                                         weight_path);
            }
        }
    }
}

}  // namespace hikquad::live
