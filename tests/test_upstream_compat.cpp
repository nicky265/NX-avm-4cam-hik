// Guard the frozen P1 layering: hikquad_core headers stay MVS-free and the
// live headers must not pull CUDA. This compiles only if the split holds.
#include "hikquad/live/config.hpp"
#include "hikquad/live/display.hpp"
#include "hikquad/live/frame.hpp"
#include "hikquad/live/frame_source.hpp"
#include "hikquad/live/stats.hpp"
#include "hikquad/live/stitch.hpp"
#include "hikquad/live/sync.hpp"

#include "test_common.hpp"

#include <type_traits>

void run() {
    // Frame must stay copyable (zero-copy refs) and SyncedSet movable.
    CHECK(std::is_copy_constructible<hikquad::live::Frame>::value);
    CHECK(std::is_move_constructible<hikquad::live::SyncedSet>::value);
    CHECK(sizeof(hikquad::live::Frame) < 512);
    // Live config defaults must match the frozen 3072x2048 / 2048x512 contract.
    hikquad::live::LiveConfig config;
    CHECK(config.camera.width == 3072);
    CHECK(config.camera.height == 2048);
    CHECK(config.out_width == 2048);
    CHECK(config.out_height == 512);
    CHECK(hikquad::live::pixelFormatName(hikquad::live::PixelFormat::BayerRG8) != nullptr);
}

TEST_MAIN("test_upstream_compat")
