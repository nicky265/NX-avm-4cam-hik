// Config + JSON reader tests (no camera, no GPU, no calibration data).
//
// The standalone tools are only as trustworthy as their config loading: the
// live pipeline used to fall back silently when a key was misspelled, so this
// case pins down (a) the parser rejects trailing garbage, (b) scheme defaults
// match the documented production numbers, (c) a JSON file only overrides the
// keys it names, and (d) a wrong type warns but keeps the default.
#include <cstdio>
#include <fstream>
#include <string>

#include "avm/config.hpp"
#include "avm/json.hpp"
#include "test_common.hpp"

namespace {

using avm::SeamConfig;

std::string writeTemp(const std::string& name, const std::string& text) {
    const std::string path = std::string(AVM_TEST_TMP_DIR) + "/" + name;
    std::ofstream stream(path);
    stream << text;
    return path;
}

void testParser() {
    std::string error;
    const avm::json::Value root = avm::json::parse(
        "{\"a\": 1.5, \"b\": [true, null, \"x\\n\"], \"c\": {\"d\": -2e3}}", &error);
    CHECK(error.empty());
    CHECK(root.isObject());
    CHECK(avm::json::getNumber(root, "a", 0.0) == 1.5);
    const avm::json::Value* array = root.find("b");
    CHECK(array != nullptr && array->isArray() && array->array.size() == 3);
    if (array != nullptr && array->array.size() == 3) {
        CHECK(array->array[0].isBool() && array->array[0].boolean);
        CHECK(array->array[1].isNull());
        CHECK(array->array[2].isString() && array->array[2].string == "x\n");
    }
    const avm::json::Value* nested = root.find("c");
    CHECK(nested != nullptr && avm::json::getNumber(*nested, "d", 0.0) == -2000.0);

    // Trailing garbage must fail instead of being ignored.
    (void)avm::json::parse("{\"a\": 1} x", &error);
    CHECK(!error.empty());
    error.clear();
    (void)avm::json::parse("{\"a\": }", &error);
    CHECK(!error.empty());
}

void testDefaults() {
    const SeamConfig static_config = avm::defaultStaticConfig();
    CHECK(static_config.backend == "cpu");
    CHECK(!static_config.stitch.dynamic_seam.enabled);
    CHECK(static_config.stitch.adaptive_feather.enabled);
    CHECK(static_config.stitch.adaptive_feather.alt_weight_file == "weight_motion.bin");
    CHECK(static_config.stitch.out_width == 3072);
    CHECK(static_config.stitch.out_height == 768);

    const SeamConfig dynamic_config = avm::defaultDynamicConfig();
    CHECK(dynamic_config.backend == "gpu");
    CHECK(dynamic_config.stitch.dynamic_seam.enabled);
    CHECK(dynamic_config.stitch.dynamic_seam.grid_div == 4);
    CHECK(dynamic_config.stitch.dynamic_seam.corridor_px == 192);
    CHECK(dynamic_config.stitch.dynamic_seam.feather_px == 16);
    CHECK(dynamic_config.stitch.dynamic_seam.delay_frames == 1);
    CHECK(dynamic_config.stitch.dynamic_seam.stability.enabled);
    CHECK(dynamic_config.stitch.dynamic_seam.stability.anchor_alpha == 0.03);
    CHECK(dynamic_config.stitch.dynamic_seam.stability.anchor_lambda == 0.10);
    CHECK(dynamic_config.stitch.dynamic_seam.stability.dead_band_tau == 0.03);
    CHECK(dynamic_config.stitch.dynamic_seam.stability.vote_k == 5);
    CHECK(dynamic_config.stitch.dynamic_seam.stability.anchor_px_max == 24);
    CHECK(dynamic_config.stitch.dynamic_seam.energy.w_color == 0.8);
    CHECK(dynamic_config.stitch.dynamic_seam.energy.step_shift_cells == 1);
}

void testOverrides() {
    const std::string path = writeTemp(
        "config-override.json",
        "{\n"
        "  \"camera_count\": 4,\n"
        "  \"source_width\": 1840, \"source_height\": 1840,\n"
        "  \"out_width\": 3072, \"out_height\": 768,\n"
        "  \"calibration_dir\": \"runs/example\",\n"
        "  \"backend\": \"gpu\",\n"
        "  \"gain\": false,\n"
        "  \"frames\": 5,\n"
        "  \"adaptive_feather\": {\"enabled\": false},\n"
        "  \"dynamic_seam\": {\"enabled\": true, \"corridor_px\": 96,\n"
        "     \"stability\": {\"enabled\": true, \"anchor_px_max\": 12},\n"
        "     \"energy\": {\"norm_json\": \"runs/example/seam_energy_norm.json\"}}\n"
        "}\n");
    SeamConfig config = avm::defaultStaticConfig();
    std::string error;
    CHECK(avm::loadSeamConfig(path, &config, &error));
    CHECK(error.empty());
    CHECK(config.backend == "gpu");
    CHECK(!config.gain);
    CHECK(!config.stitch.apply_gain);
    CHECK(config.frames == 5);
    CHECK(config.stitch.calibration_dir == "runs/example");
    CHECK(!config.stitch.adaptive_feather.enabled);
    CHECK(config.stitch.dynamic_seam.enabled);
    CHECK(config.stitch.dynamic_seam.corridor_px == 96);
    // Untouched keys keep their scheme defaults.
    CHECK(config.stitch.dynamic_seam.feather_px == 16);
    CHECK(config.stitch.dynamic_seam.stability.anchor_px_max == 12);
    CHECK(config.stitch.dynamic_seam.stability.vote_k == 5);
    CHECK(config.stitch.dynamic_seam.energy.norm_json == "runs/example/seam_energy_norm.json");

    // Missing file: error, unless allow_missing.
    SeamConfig missing = avm::defaultStaticConfig();
    CHECK(!avm::loadSeamConfig(std::string(AVM_TEST_TMP_DIR) + "/does-not-exist.json", &missing,
                               &error));
    CHECK(!error.empty());
    error.clear();
    CHECK(avm::loadSeamConfig(std::string(AVM_TEST_TMP_DIR) + "/does-not-exist.json", &missing,
                              &error, true));

    // Wrong type: warn (stderr) and keep the default.
    const std::string bad = writeTemp("config-wrong-type.json", "{\"frames\": \"many\"}");
    SeamConfig tolerant = avm::defaultStaticConfig();
    CHECK(avm::loadSeamConfig(bad, &tolerant, &error));
    CHECK(tolerant.frames == 0);
}

void run() {
    testParser();
    testDefaults();
    testOverrides();
}

}  // namespace

AVM_TEST_MAIN(config)
