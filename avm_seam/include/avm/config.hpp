// Configuration schema of the standalone AVM seam tools.
//
// One `SeamConfig` is a `StitchConfig` (the engine contract extracted from the
// live pipeline) plus the three knobs only the offline tools care about:
// backend selection, the legacy-parity gain switch and the default frame count.
//
// The JSON files under `config/` are plain objects; every field is optional and
// falls back to the built-in defaults below, so a minimal config is `{}`.
// Unknown keys are ignored (forward compatibility), wrong types warn.
#pragma once

#include <string>

#include "avm/stitch.hpp"

namespace avm {

struct SeamConfig {
    StitchConfig stitch;
    /// "cpu" or "gpu". Scheme A (static) runs on both; scheme B (dynamic seam)
    /// only on "gpu".
    std::string backend = "cpu";
    /// Applied as `stitch.apply_gain`; false reproduces the legacy tool exactly.
    bool gain = true;
    /// Default number of frames to feed when the CLI does not pass --frames.
    /// 0 means "one frame for an image set" (see tools/avm_stitch.cpp).
    int frames = 0;
};

/// Scheme A defaults: baked LUT + baked DP seam + per-camera gain table,
/// adaptive feather (rest 16 px / motion 32 px) enabled, dynamic seam off.
SeamConfig defaultStaticConfig();

/// Scheme B defaults: scheme A plus per-frame seam solving with the temporal
/// stabiliser. Matches config/live-avm-dynsticky-3072x768.json of the live
/// pipeline (the twin of the file the 8080 production line runs).
SeamConfig defaultDynamicConfig();

/// Load `path` on top of `*config` (missing file is an error unless
/// `allow_missing`). Returns false and fills `error` on a parse error.
bool loadSeamConfig(const std::string& path, SeamConfig* config, std::string* error,
                    bool allow_missing = false);

/// Resolve the dynamic-seam data files (`energy.norm_json`, `energy.disp_bin`)
/// against `stitch.calibration_dir` when they are relative and the file exists
/// there. avm_pipeline always writes both into the run directory, so a config
/// can name them without hard-coding an absolute run path. Absolute paths and
/// files that only exist next to the working directory are left untouched.
void resolveRunRelativePaths(SeamConfig* config);

}  // namespace avm
