#include "avm/config.hpp"

#include <cstdio>
#include <filesystem>

#include "avm/json.hpp"

namespace avm {
namespace {

void applyAdaptiveFeather(const json::Value& object, AdaptiveFeatherConfig* out) {
    out->enabled = json::getBool(object, "enabled", out->enabled);
    out->motion_threshold_rel =
        json::getNumber(object, "motion_threshold_rel", out->motion_threshold_rel);
    out->noise_floor_k = json::getNumber(object, "noise_floor_k", out->noise_floor_k);
    out->hysteresis_frames = json::getInt(object, "hysteresis_frames", out->hysteresis_frames);
    out->alt_weight_file = json::getString(object, "alt_weight_file", out->alt_weight_file);
    out->motion_threshold = json::getNumber(object, "motion_threshold", out->motion_threshold);
}

void applyEnergy(const json::Value& object, DynamicSeamEnergyConfig* out) {
    out->w_color = json::getNumber(object, "w_color", out->w_color);
    out->w_grad = json::getNumber(object, "w_grad", out->w_grad);
    out->w_disparity = json::getNumber(object, "w_disparity", out->w_disparity);
    out->sigma_d_px = json::getNumber(object, "sigma_d_px", out->sigma_d_px);
    out->norm_json = json::getString(object, "norm_json", out->norm_json);
    out->disp_bin = json::getString(object, "disp_bin", out->disp_bin);
    out->use_fixed_norm = json::getBool(object, "use_fixed_norm", out->use_fixed_norm);
    out->step_shift_cells = json::getInt(object, "step_shift_cells", out->step_shift_cells);
}

void applyStability(const json::Value& object, DynamicSeamStabilityConfig* out) {
    out->enabled = json::getBool(object, "enabled", out->enabled);
    out->anchor_alpha = json::getNumber(object, "anchor_alpha", out->anchor_alpha);
    out->anchor_lambda = json::getNumber(object, "anchor_lambda", out->anchor_lambda);
    out->dead_band_tau = json::getNumber(object, "dead_band_tau", out->dead_band_tau);
    out->vote_k = json::getInt(object, "vote_k", out->vote_k);
    out->anchor_px_max = json::getInt(object, "anchor_px_max", out->anchor_px_max);
}

void applyDynamicSeam(const json::Value& object, DynamicSeamConfig* out) {
    out->enabled = json::getBool(object, "enabled", out->enabled);
    out->grid_div = json::getInt(object, "grid_div", out->grid_div);
    out->corridor_px = json::getInt(object, "corridor_px", out->corridor_px);
    out->feather_px = json::getInt(object, "feather_px", out->feather_px);
    out->interval_frames = json::getInt(object, "interval_frames", out->interval_frames);
    out->delay_frames = json::getInt(object, "delay_frames", out->delay_frames);
    out->lambda = json::getNumber(object, "lambda", out->lambda);
    out->kappa = json::getNumber(object, "kappa", out->kappa);
    out->lambda_t = json::getNumber(object, "lambda_t", out->lambda_t);
    out->max_step_px = json::getNumber(object, "max_step_px", out->max_step_px);
    out->row_smooth_cells = json::getInt(object, "row_smooth_cells", out->row_smooth_cells);
    out->sum_check = json::getBool(object, "sum_check", out->sum_check);
    out->normalize_guard = json::getBool(object, "normalize_guard", out->normalize_guard);
    if (const json::Value* stability = object.find("stability")) {
        applyStability(*stability, &out->stability);
    }
    if (const json::Value* energy = object.find("energy")) {
        applyEnergy(*energy, &out->energy);
    }
}

}  // namespace

SeamConfig defaultStaticConfig() {
    SeamConfig config;
    config.backend = "cpu";
    config.stitch.camera_count = 4;
    config.stitch.out_width = 3072;
    config.stitch.out_height = 768;
    // Production scheme A ships two weight sets (16 px rest / 32 px motion).
    config.stitch.adaptive_feather.enabled = true;
    config.stitch.adaptive_feather.alt_weight_file = "weight_motion.bin";
    config.stitch.dynamic_seam.enabled = false;
    return config;
}

SeamConfig defaultDynamicConfig() {
    SeamConfig config = defaultStaticConfig();
    config.backend = "gpu";
    DynamicSeamConfig& seam = config.stitch.dynamic_seam;
    seam.enabled = true;
    seam.grid_div = 4;
    seam.corridor_px = 192;
    seam.feather_px = 16;
    seam.interval_frames = 1;
    seam.delay_frames = 1;
    seam.lambda = 0.2;
    seam.kappa = 0.05;
    seam.lambda_t = 0.10;
    seam.max_step_px = 10.0;
    seam.row_smooth_cells = 2;
    seam.sum_check = true;
    seam.normalize_guard = false;
    // Temporal stabiliser (commit 5612b74, run 20261211-0323_sticky_v1).
    seam.stability.enabled = true;
    seam.stability.anchor_alpha = 0.03;
    seam.stability.anchor_lambda = 0.10;
    seam.stability.dead_band_tau = 0.03;
    seam.stability.vote_k = 5;
    seam.stability.anchor_px_max = 24;
    // Step-matched 17 px box energy with the offline fixed normalisation.
    seam.energy.w_color = 0.8;
    seam.energy.w_grad = 0.15;
    seam.energy.w_disparity = 0.2;
    seam.energy.sigma_d_px = 24.0;
    seam.energy.use_fixed_norm = true;
    seam.energy.step_shift_cells = 1;
    return config;
}

bool loadSeamConfig(const std::string& path, SeamConfig* config, std::string* error,
                    bool allow_missing) {
    if (config == nullptr) {
        if (error != nullptr) {
            *error = "null config";
        }
        return false;
    }
    std::string parse_error;
    const json::Value root = json::parseFile(path, &parse_error);
    if (root.isNull()) {
        if (allow_missing && parse_error.rfind("cannot open config", 0) == 0) {
            return true;
        }
        if (error != nullptr) {
            *error = parse_error;
        }
        return false;
    }
    if (!root.isObject()) {
        if (error != nullptr) {
            *error = "config root must be a JSON object: " + path;
        }
        return false;
    }

    StitchConfig& stitch = config->stitch;
    stitch.camera_count = json::getInt(root, "camera_count", stitch.camera_count);
    stitch.source_width = json::getInt(root, "source_width", stitch.source_width);
    stitch.source_height = json::getInt(root, "source_height", stitch.source_height);
    stitch.out_width = json::getInt(root, "out_width", stitch.out_width);
    stitch.out_height = json::getInt(root, "out_height", stitch.out_height);
    stitch.calibration_dir = json::getString(root, "calibration_dir", stitch.calibration_dir);
    stitch.lut_dir = json::getString(root, "lut_dir", stitch.lut_dir);
    stitch.require_normalized_weights =
        json::getBool(root, "require_normalized_weights", stitch.require_normalized_weights);
    stitch.allow_invalid_weight_map =
        json::getBool(root, "allow_invalid_weight_map", stitch.allow_invalid_weight_map);
    config->backend = json::getString(root, "backend", config->backend);
    config->gain = json::getBool(root, "gain", config->gain);
    config->frames = json::getInt(root, "frames", config->frames);
    if (const json::Value* feather = root.find("adaptive_feather")) {
        applyAdaptiveFeather(*feather, &stitch.adaptive_feather);
    }
    if (const json::Value* seam = root.find("dynamic_seam")) {
        applyDynamicSeam(*seam, &stitch.dynamic_seam);
    }
    stitch.apply_gain = config->gain;
    return true;
}

void resolveRunRelativePaths(SeamConfig* config) {
    if (config == nullptr) {
        return;
    }
    namespace fs = std::filesystem;
    auto resolve = [&](std::string* path) {
        if (path->empty() || fs::path(*path).is_absolute()) {
            return;
        }
        const fs::path candidate =
            fs::path(config->stitch.calibration_dir) / *path;
        std::error_code error;
        if (fs::exists(candidate, error)) {
            *path = candidate.string();
        }
    };
    resolve(&config->stitch.dynamic_seam.energy.norm_json);
    resolve(&config->stitch.dynamic_seam.energy.disp_bin);
}

}  // namespace avm
