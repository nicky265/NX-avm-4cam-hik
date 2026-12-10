#include "hikquad/live/config.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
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

    // auto_exposure{} (root-level, or nested inside camera{}). Disabled by
    // default; see docs/AUTO-EXPOSURE.md for every key.
    bool ae_motion_threshold_given = false;
    cv::FileNode auto_exposure = root["auto_exposure"];
    if (auto_exposure.isNone()) {
        auto_exposure = camera["auto_exposure"];
    }
    if (!auto_exposure.isNone()) {
        AutoExposureConfig& ae = config.auto_exposure;
        ae.enabled = boolOr(auto_exposure, "enabled", ae.enabled);
        ae.mode = lower(stringOr(auto_exposure, "mode", ae.mode));
        ae.master_index = intOr(auto_exposure, "master_index", ae.master_index);
        ae.target_luma = numberOr(auto_exposure, "target_luma", ae.target_luma);
        ae.exposure_min_us = numberOr(auto_exposure, "exposure_min_us", ae.exposure_min_us);
        ae.exposure_max_us = numberOr(auto_exposure, "exposure_max_us", ae.exposure_max_us);
        ae.gain_min_db = numberOr(auto_exposure, "gain_min_db", ae.gain_min_db);
        ae.gain_max_db = numberOr(auto_exposure, "gain_max_db", ae.gain_max_db);
        ae.update_interval_ms =
            intOr(auto_exposure, "update_interval_ms", ae.update_interval_ms);
        ae.kp = numberOr(auto_exposure, "kp", ae.kp);
        ae.ki = numberOr(auto_exposure, "ki", ae.ki);
        ae.saturation_limit =
            numberOr(auto_exposure, "saturation_limit", ae.saturation_limit);
        ae.max_step_ev = numberOr(auto_exposure, "max_step_ev", ae.max_step_ev);
        ae.sleep_band = numberOr(auto_exposure, "sleep_band", ae.sleep_band);
        ae.wake_band = numberOr(auto_exposure, "wake_band", ae.wake_band);
        ae.sleep_updates = intOr(auto_exposure, "sleep_updates", ae.sleep_updates);
        ae.downsample = intOr(auto_exposure, "downsample", ae.downsample);
        ae.csv_path = stringOr(auto_exposure, "csv_path", ae.csv_path);

        // auto_exposure.motion_aware{}: same motion scalar/threshold as
        // stitch.adaptive_feather, used to cut exposure while the rack moves.
        const cv::FileNode motion = auto_exposure["motion_aware"];
        bool& motion_threshold_given = ae_motion_threshold_given;
        if (!motion.isNone()) {
            ae.motion_aware = boolOr(motion, "enabled", ae.motion_aware);
            ae.motion_exposure_max_us =
                numberOr(motion, "exposure_max_us_motion", ae.motion_exposure_max_us);
            ae.motion_recover_frames =
                intOr(motion, "recover_frames", ae.motion_recover_frames);
            const cv::FileNode threshold = motion["motion_threshold"];
            if (threshold.isReal() || threshold.isInt()) {
                ae.motion_threshold = static_cast<double>(threshold);
                motion_threshold_given = true;
            }
        }
        // auto_exposure.rerun_on_sustained_saturation{}: opt-in re-lock for a
        // sustained over-exposure (e.g. all lights switched on). Default off =
        // lock for the whole run.
        cv::FileNode rerun = auto_exposure["rerun_on_sustained_saturation"];
        if (rerun.isNone()) {
            rerun = auto_exposure["rerun_on_saturation"];
        }
        if (!rerun.isNone()) {
            ae.rerun_enabled = boolOr(rerun, "enabled", ae.rerun_enabled);
            ae.rerun_frac = numberOr(rerun, "frac", ae.rerun_frac);
            ae.rerun_seconds = numberOr(rerun, "seconds", ae.rerun_seconds);
            ae.rerun_max = intOr(rerun, "max_reruns", ae.rerun_max);
        }
        ae.per_camera_offset_db.clear();
        const cv::FileNode offsets = auto_exposure["per_camera_offset_db"];
        if (offsets.isSeq()) {
            for (const cv::FileNode& item : offsets) {
                ae.per_camera_offset_db.push_back(item.isReal() || item.isInt()
                                                      ? static_cast<double>(item)
                                                      : 0.0);
            }
        }
    }

    const cv::FileNode stitch = root["stitch"];
    if (!stitch.isNone()) {
        config.out_width = intOr(stitch, "out_width", config.out_width);
        config.out_height = intOr(stitch, "out_height", config.out_height);
        config.stitch_backend =
            lower(stringOr(stitch, "backend", config.stitch_backend));
        config.allow_invalid_weight_map =
            boolOr(stitch, "allow_invalid_weight_map", config.allow_invalid_weight_map);

        // stitch.adaptive_feather{}: rest (weight.bin) vs motion
        // (weight_motion.bin) seam-feather switching driven by frame motion.
        const cv::FileNode adaptive = stitch["adaptive_feather"];
        if (!adaptive.isNone()) {
            AdaptiveFeatherConfig& af = config.adaptive_feather;
            af.enabled = boolOr(adaptive, "enabled", af.enabled);
            af.motion_threshold_rel = numberOr(
                adaptive, "motion_threshold_rel", af.motion_threshold_rel);
            af.noise_floor_k = numberOr(adaptive, "noise_floor_k", af.noise_floor_k);
            af.hysteresis_frames =
                intOr(adaptive, "hysteresis_frames", af.hysteresis_frames);
            af.alt_weight_file =
                stringOr(adaptive, "alt_weight_file", af.alt_weight_file);
            // Compatibility: a positive legacy absolute threshold selects the
            // old path; absent/0 keeps the brightness-normalized path.
            af.motion_threshold =
                numberOr(adaptive, "motion_threshold", af.motion_threshold);
        }
        // stitch.dynamic_seam{}: per-frame DP seam + hard-cut feather rewrite.
        // Every key is optional and the defaults reproduce the config block in
        // config/live-avm-v3-3072x768.json.
        const cv::FileNode dynamic = stitch["dynamic_seam"];
        if (!dynamic.isNone()) {
            DynamicSeamConfig& ds = config.dynamic_seam;
            ds.enabled = boolOr(dynamic, "enabled", ds.enabled);
            ds.grid_div = intOr(dynamic, "grid_div", ds.grid_div);
            ds.corridor_px = intOr(dynamic, "corridor_px", ds.corridor_px);
            ds.feather_px = intOr(dynamic, "feather_px", ds.feather_px);
            ds.interval_frames = intOr(dynamic, "interval_frames", ds.interval_frames);
            ds.delay_frames = intOr(dynamic, "delay_frames", ds.delay_frames);
            ds.lambda = numberOr(dynamic, "lambda", ds.lambda);
            ds.kappa = numberOr(dynamic, "kappa", ds.kappa);
            ds.max_step_px = numberOr(dynamic, "max_step_px", ds.max_step_px);
            ds.lambda_t = numberOr(dynamic, "lambda_t", ds.lambda_t);
            ds.row_smooth_cells = intOr(dynamic, "row_smooth_cells", ds.row_smooth_cells);
            ds.sum_check = boolOr(dynamic, "sum_check", ds.sum_check);
            ds.normalize_guard = boolOr(dynamic, "normalize_guard", ds.normalize_guard);
            // stitch.dynamic_seam.stability{}: the three stickiness layers
            // (anchor EMA / dead band / K-frame median vote) plus the hard
            // clamp. Absent block -> all off, historical behaviour.
            const cv::FileNode stability = dynamic["stability"];
            if (!stability.isNone()) {
                ds.stability.enabled =
                    boolOr(stability, "enabled", ds.stability.enabled);
                ds.stability.anchor_alpha =
                    numberOr(stability, "anchor_alpha", ds.stability.anchor_alpha);
                ds.stability.anchor_lambda =
                    numberOr(stability, "anchor_lambda", ds.stability.anchor_lambda);
                ds.stability.dead_band_tau =
                    numberOr(stability, "dead_band_tau", ds.stability.dead_band_tau);
                ds.stability.vote_k =
                    intOr(stability, "vote_k", ds.stability.vote_k);
                ds.stability.anchor_px_max =
                    intOr(stability, "anchor_px_max", ds.stability.anchor_px_max);
            }
            const cv::FileNode energy = dynamic["energy"];
            if (!energy.isNone()) {
                ds.energy.w_color = numberOr(energy, "w_color", ds.energy.w_color);
                ds.energy.w_grad = numberOr(energy, "w_grad", ds.energy.w_grad);
                ds.energy.w_disparity =
                    numberOr(energy, "w_disparity", ds.energy.w_disparity);
                ds.energy.sigma_d_px = numberOr(energy, "sigma_d_px", ds.energy.sigma_d_px);
                ds.energy.norm_json = stringOr(energy, "norm_json", ds.energy.norm_json);
                ds.energy.disp_bin = stringOr(energy, "disp_bin", ds.energy.disp_bin);
                ds.energy.use_fixed_norm =
                    boolOr(energy, "use_fixed_norm", ds.energy.use_fixed_norm);
                ds.energy.step_shift_cells =
                    intOr(energy, "step_shift_cells", ds.energy.step_shift_cells);
            }
        }
        // AE's absolute motion gate and the legacy feather threshold mean the
        // same thing, so mirror only the legacy value; the normalized path has
        // no absolute counterpart and must not silently rewrite AE's default.
        if (config.auto_exposure.motion_aware && !ae_motion_threshold_given &&
            config.adaptive_feather.motion_threshold > 0.0) {
            config.auto_exposure.motion_threshold = config.adaptive_feather.motion_threshold;
        }
    }

    const cv::FileNode sync = root["sync"];
    if (sync.isNone()) {
        config.sync_max_skew_configured = false;
    } else {
        config.sync_max_skew_configured = !sync["max_skew_ms"].isNone();
        config.sync_max_skew_ms = numberOr(sync, "max_skew_ms", config.sync_max_skew_ms);
        config.sync_max_age_ms = numberOr(sync, "max_age_ms", config.sync_max_age_ms);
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
        config.display.jpeg_backend =
            lower(stringOr(display, "jpeg_backend", config.display.jpeg_backend));
        config.display.jpeg_subsampling = lower(
            stringOr(display, "jpeg_subsampling", config.display.jpeg_subsampling));
        config.display.port = intOr(display, "port", config.display.port);
        config.display.bitrate_bps = intOr(display, "bitrate_bps", config.display.bitrate_bps);
        config.display.camera_stream_fps =
            intOr(display, "camera_stream_fps", config.display.camera_stream_fps);
        config.display.camera_stream_max_width = intOr(
            display, "camera_stream_max_width", config.display.camera_stream_max_width);
        config.display.camera_stream_quality = intOr(
            display, "camera_stream_quality", config.display.camera_stream_quality);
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

    {
        const AutoExposureConfig& ae = config.auto_exposure;
        require(ae.mode == "oneshot" || ae.mode == "continuous" ||
                    ae.mode == "master_slave",
                "auto_exposure.mode must be oneshot|continuous|master_slave, got '" +
                    ae.mode + "'");
        require(ae.rerun_frac >= 0.0 && ae.rerun_frac <= 1.0,
                "auto_exposure.rerun_on_sustained_saturation.frac must be in [0,1]");
        require(ae.rerun_seconds > 0.0 && ae.rerun_max >= 0,
                "auto_exposure.rerun_on_sustained_saturation.seconds must be > 0 "
                "and max_reruns >= 0");
        require(ae.target_luma >= 1.0 && ae.target_luma <= 254.0,
                "auto_exposure.target_luma must be in [1,254]");
        require(ae.exposure_min_us > 0.0 && ae.exposure_max_us > ae.exposure_min_us,
                "auto_exposure.exposure_min_us/max_us must be positive and increasing");
        require(ae.gain_max_db >= ae.gain_min_db,
                "auto_exposure.gain_min_db/max_db must be increasing");
        require(ae.update_interval_ms >= 100,
                "auto_exposure.update_interval_ms must be >= 100");
        require(ae.kp >= 0.0 && ae.ki >= 0.0, "auto_exposure.kp/ki must be >= 0");
        require(ae.downsample >= 1, "auto_exposure.downsample must be >= 1");
        require(ae.master_index >= 0, "auto_exposure.master_index must be >= 0");
        require(ae.motion_recover_frames >= 1,
                "auto_exposure.motion_aware.recover_frames must be >= 1");
        require(ae.motion_threshold >= 0.0,
                "auto_exposure.motion_aware.motion_threshold must be >= 0");
        require(ae.motion_exposure_max_us <= ae.exposure_max_us,
                "auto_exposure.motion_aware.exposure_max_us_motion must be <= exposure_max_us");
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
    if (config.adaptive_feather.enabled) {
        const AdaptiveFeatherConfig& af = config.adaptive_feather;
        require(config.stitch_backend != "none",
                "stitch.adaptive_feather requires a stitching backend (cpu|gpu)");
        require(std::isfinite(af.motion_threshold) && af.motion_threshold >= 0.0,
                "stitch.adaptive_feather.motion_threshold must be >= 0");
        require(std::isfinite(af.motion_threshold_rel) && af.motion_threshold_rel >= 0.0,
                "stitch.adaptive_feather.motion_threshold_rel must be >= 0");
        require(std::isfinite(af.noise_floor_k) && af.noise_floor_k >= 0.0,
                "stitch.adaptive_feather.noise_floor_k must be >= 0");
        require(af.motion_threshold > 0.0 || af.motion_threshold_rel > 0.0,
                "stitch.adaptive_feather needs motion_threshold (legacy) or "
                "motion_threshold_rel > 0");
        require(af.hysteresis_frames >= 1,
                "stitch.adaptive_feather.hysteresis_frames must be >= 1");
        require(!af.alt_weight_file.empty(),
                "stitch.adaptive_feather.alt_weight_file must not be empty");
    }
    if (config.dynamic_seam.enabled) {
        const DynamicSeamConfig& ds = config.dynamic_seam;
        require(config.stitch_backend == "gpu",
                "stitch.dynamic_seam requires stitch.backend gpu");
        require(ds.grid_div >= 1 && ds.grid_div <= 16,
                "stitch.dynamic_seam.grid_div must be 1..16");
        require(ds.corridor_px >= 1, "stitch.dynamic_seam.corridor_px must be >= 1");
        require(ds.feather_px >= 2, "stitch.dynamic_seam.feather_px must be >= 2");
        require(ds.interval_frames >= 1,
                "stitch.dynamic_seam.interval_frames must be >= 1");
        require(ds.delay_frames == 0 || ds.delay_frames == 1,
                "stitch.dynamic_seam.delay_frames must be 0 or 1");
        require(std::isfinite(ds.lambda) && ds.lambda >= 0.0,
                "stitch.dynamic_seam.lambda must be >= 0");
        require(std::isfinite(ds.kappa) && ds.kappa >= 0.0,
                "stitch.dynamic_seam.kappa must be >= 0");
        require(std::isfinite(ds.max_step_px),
                "stitch.dynamic_seam.max_step_px must be finite");
        require(std::isfinite(ds.lambda_t) && ds.lambda_t >= 0.0,
                "stitch.dynamic_seam.lambda_t must be >= 0");
        require(ds.energy.step_shift_cells >= 0 && ds.energy.step_shift_cells <= 4,
                "stitch.dynamic_seam.energy.step_shift_cells must be 0..4");
        require(ds.row_smooth_cells >= 0 && ds.row_smooth_cells <= 64,
                "stitch.dynamic_seam.row_smooth_cells must be 0..64");
        const DynamicSeamStabilityConfig& st = ds.stability;
        if (st.enabled) {
            require(std::isfinite(st.anchor_alpha) && st.anchor_alpha > 0.0 &&
                        st.anchor_alpha <= 1.0,
                    "stitch.dynamic_seam.stability.anchor_alpha must be in (0,1]");
            require(std::isfinite(st.anchor_lambda) && st.anchor_lambda >= 0.0,
                    "stitch.dynamic_seam.stability.anchor_lambda must be >= 0");
            require(std::isfinite(st.dead_band_tau) && st.dead_band_tau >= 0.0,
                    "stitch.dynamic_seam.stability.dead_band_tau must be >= 0");
            require(st.vote_k >= 1 && st.vote_k <= 31,
                    "stitch.dynamic_seam.stability.vote_k must be 1..31");
            require(st.anchor_px_max >= 0,
                    "stitch.dynamic_seam.stability.anchor_px_max must be >= 0");
        }
        if (ds.normalize_guard) {
            (void)hikquad::live::dynamicSeamWarnOnce(
                "stitch.dynamic_seam.normalize_guard is parsed but the kernel-side "
                "normalisation is not implemented yet; sum_check normalises on the "
                "host planes instead");
        }
        const double weight_sum =
            ds.energy.w_color + ds.energy.w_grad + ds.energy.w_disparity;
        require(std::isfinite(weight_sum) && weight_sum > 0.0,
                "stitch.dynamic_seam.energy weights must sum to > 0");
        require(ds.energy.w_color >= 0.0 && ds.energy.w_grad >= 0.0 &&
                    ds.energy.w_disparity >= 0.0,
                "stitch.dynamic_seam.energy weights must be >= 0");
        require(std::isfinite(ds.energy.sigma_d_px) && ds.energy.sigma_d_px > 0.0,
                "stitch.dynamic_seam.energy.sigma_d_px must be > 0");
    }
    require(config.stitch_backend != "none" || config.display.backend == "none",
            "stitch backend none only supports display backend none, got '" +
                config.display.backend + "'");
    require(config.display.backend == "none" || config.display.backend == "file" ||
                config.display.backend == "mjpeg" || config.display.backend == "rtsp" ||
                config.display.backend == "webrtc",
            "display backend must be none|file|mjpeg|rtsp|webrtc, got '" +
                config.display.backend + "'");
    require(config.display.jpeg_backend == "nvjpeg" ||
                config.display.jpeg_backend == "opencv",
            "display.jpeg_backend must be nvjpeg|opencv, got '" +
                config.display.jpeg_backend + "'");
    require(config.display.jpeg_subsampling == "420" ||
                config.display.jpeg_subsampling == "422" ||
                config.display.jpeg_subsampling == "444",
            "display.jpeg_subsampling must be 420|422|444, got '" +
                config.display.jpeg_subsampling + "'");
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
