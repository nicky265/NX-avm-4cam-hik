#include "test_common.hpp"

#include <string>

#include "hikquad/config.hpp"
#include "hikquad/live/config.hpp"

namespace {
const char* kRoot = HIK_QUAD_SOURCE_DIR;
}

void run() {
    // Default live.json targets the validated 4x1840x1840 capture geometry.
    // Stitching is disabled there: the frozen 3072 calibration/LUT does not
    // match a 1840 source, so a silent mismatch must be impossible.
    const std::string path = std::string(kRoot) + "/config/live.json";
    hikquad::live::LiveConfig config = hikquad::live::loadLiveConfig(path);
    CHECK(config.camera.width == 1840);
    CHECK(config.camera.height == 1840);
    CHECK(config.camera.offset_x == 616);
    CHECK(config.camera.offset_y == 104);
    CHECK(config.camera.fps == 20.0);
    CHECK(config.camera.count == 4);
    CHECK(config.stitch_backend == "none");
    CHECK(config.display.backend == "none");

    // Code defaults must follow the validated production geometry.
    const hikquad::live::CameraLiveConfig defaults;
    CHECK(defaults.width == 1840);
    CHECK(defaults.height == 1840);
    CHECK(defaults.offset_x == 616);
    CHECK(defaults.offset_y == 104);

    // The 3072 stitch config keeps the frozen calibration/LUT and must validate.
    const std::string stitch_path = std::string(kRoot) + "/config/live-3072-stitch.json";
    hikquad::live::LiveConfig stitch = hikquad::live::loadLiveConfig(stitch_path);
    CHECK(stitch.camera.width == 3072);
    CHECK(stitch.camera.height == 2048);
    CHECK(stitch.camera.offset_x == 0);
    CHECK(stitch.camera.offset_y == 0);
    CHECK(stitch.camera.fps == 20.0);
    CHECK(stitch.stitch_backend == "cpu");
    CHECK(stitch.out_width == 2048);
    CHECK(stitch.out_height == 512);
    CHECK(stitch.display.width == stitch.out_width);
    CHECK(stitch.display.height == stitch.out_height);

    // The real calibration/LUT must validate against the frozen stitch config.
    hikquad::live::validateLiveConfig(stitch);

    // P0 regression: config/default.json must request the calibrated geometry.
    const hikquad::AppConfig app =
        hikquad::loadConfig(std::string(kRoot) + "/config/default.json");
    CHECK(app.array.camera_count == 4);
    CHECK(app.array.cameras.size() == 4);
    CHECK(app.array.cameras[0].width == 3072);
    CHECK(app.array.cameras[0].height == 2048);
    CHECK(app.array.cameras[0].frame_rate == 20.0);

    // A 1440 config must fail loudly against the 3072 calibration set.
    hikquad::live::LiveConfig wrong = stitch;
    wrong.camera.width = 1440;
    wrong.camera.height = 1080;
    CHECK_THROWS_WITH(hikquad::live::validateLiveConfig(wrong), "mismatch");

    // A 1840 source with stitching enabled must fail the same way: no silent
    // use of the 3072 LUT with a 1840 camera geometry.
    hikquad::live::LiveConfig wrong_1840 = stitch;
    wrong_1840.camera.width = config.camera.width;
    wrong_1840.camera.height = config.camera.height;
    CHECK_THROWS_WITH(hikquad::live::validateLiveConfig(wrong_1840), "mismatch");

    // A LUT built for another output size must fail loudly too.
    hikquad::live::LiveConfig wrong_out = stitch;
    wrong_out.out_width = 1024;
    wrong_out.out_height = 256;
    CHECK_THROWS_WITH(hikquad::live::validateLiveConfig(wrong_out), "but output is");

    // auto_exposure{} is opt-in: every existing config keeps AE disabled, and
    // only the dedicated AE config enables the master/slave controller.
    CHECK(!config.auto_exposure.enabled);
    const std::string ae_path = std::string(kRoot) + "/config/live-avm-ae-3072x768.json";
    hikquad::live::LiveConfig ae = hikquad::live::loadLiveConfig(ae_path);
    CHECK(ae.auto_exposure.enabled);
    CHECK(ae.auto_exposure.mode == "oneshot");
    CHECK(ae.auto_exposure.master_index == 0);
    CHECK(ae.auto_exposure.target_luma == 90.0);
    CHECK(ae.auto_exposure.exposure_min_us == 2000.0);
    CHECK(ae.auto_exposure.exposure_max_us == 25000.0);
    CHECK(ae.auto_exposure.gain_min_db == 0.0);
    CHECK(ae.auto_exposure.gain_max_db == 23.5);
    CHECK(ae.auto_exposure.update_interval_ms == 1500);
    CHECK(ae.auto_exposure.kp == 0.35);
    CHECK(ae.auto_exposure.ki == 0.05);
    // Ship value is the measured 9% frontier (0.5% is physically unreachable
    // with target_luma 90 in this room; see docs/AUTO-EXPOSURE.md).
    CHECK(ae.auto_exposure.saturation_limit == 0.09);
    // 2026-12-10: oneshot locks after startup, so motion-aware exposure is
    // off by default and must stay off in the shipped config.
    CHECK(!ae.auto_exposure.motion_aware);
    CHECK(!ae.auto_exposure.rerun_enabled);
    CHECK(ae.auto_exposure.rerun_frac == 0.05);
    CHECK(ae.auto_exposure.rerun_seconds == 5.0);
    CHECK(ae.auto_exposure.rerun_max == 3);
    CHECK(ae.auto_exposure.motion_exposure_max_us == 15000.0);
    CHECK(ae.auto_exposure.motion_recover_frames == 20);
    CHECK(ae.auto_exposure.motion_threshold == 3.0);
    CHECK(ae.auto_exposure.per_camera_offset_db.size() == 4);
    CHECK(ae.camera.fps == 10.0);
    CHECK(ae.camera.exposure_us == 15000.0);
    CHECK(ae.display.port == 8092);
    hikquad::live::validateLiveConfig(ae);

    // findDefaultLiveConfigPath() resolves from the repository working dir.
    CHECK(!hikquad::live::findDefaultLiveConfigPath().empty());
}

TEST_MAIN("test_live_config")
