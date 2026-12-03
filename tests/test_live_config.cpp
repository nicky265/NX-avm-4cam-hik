#include "test_common.hpp"

#include <string>

#include "hikquad/config.hpp"
#include "hikquad/live/config.hpp"

namespace {
const char* kRoot = HIK_QUAD_SOURCE_DIR;
}

void run() {
    const std::string path = std::string(kRoot) + "/config/live.json";
    hikquad::live::LiveConfig config = hikquad::live::loadLiveConfig(path);
    CHECK(config.camera.width == 3072);
    CHECK(config.camera.height == 2048);
    CHECK(config.camera.fps == 20.0);
    CHECK(config.camera.count == 4);
    CHECK(config.out_width == 2048);
    CHECK(config.out_height == 512);
    CHECK(config.stitch_backend == "cpu");
    CHECK(config.replay.dir == "data/replay/live1440");
    CHECK(config.display.width == config.out_width);
    CHECK(config.display.height == config.out_height);

    // The real calibration/LUT must validate against the frozen config.
    hikquad::live::validateLiveConfig(config);

    // P0 regression: config/default.json must request the calibrated geometry.
    const hikquad::AppConfig app =
        hikquad::loadConfig(std::string(kRoot) + "/config/default.json");
    CHECK(app.array.camera_count == 4);
    CHECK(app.array.cameras.size() == 4);
    CHECK(app.array.cameras[0].width == 3072);
    CHECK(app.array.cameras[0].height == 2048);
    CHECK(app.array.cameras[0].frame_rate == 20.0);

    // A 1440 config must fail loudly against the 3072 calibration set.
    hikquad::live::LiveConfig wrong = config;
    wrong.camera.width = 1440;
    wrong.camera.height = 1080;
    CHECK_THROWS_WITH(hikquad::live::validateLiveConfig(wrong), "mismatch");

    // A LUT built for another output size must fail loudly too.
    hikquad::live::LiveConfig wrong_out = config;
    wrong_out.out_width = 1024;
    wrong_out.out_height = 256;
    CHECK_THROWS_WITH(hikquad::live::validateLiveConfig(wrong_out), "but output is");

    // findDefaultLiveConfigPath() resolves from the repository working dir.
    CHECK(!hikquad::live::findDefaultLiveConfigPath().empty());
}

TEST_MAIN("test_live_config")
