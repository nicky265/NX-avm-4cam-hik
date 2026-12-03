#include "test_common.hpp"

#include <chrono>
#include <string>

#include "hikquad/live/frame_source.hpp"
#include "hikquad/live/sync.hpp"

namespace {
const char* kRoot = HIK_QUAD_SOURCE_DIR;
}

void run() {
    hikquad::live::ReplaySourceOptions options;
    options.dir = std::string(kRoot) + "/data/replay/sync1440";
    options.loop = false;
    options.realtime = false;
    hikquad::live::ReplayFrameSource source(options);
    hikquad::live::FrameSourceConfig source_config;
    source_config.camera_count = 4;
    source.start(source_config);

    hikquad::live::SyncedSet set;
    CHECK(source.waitFrameSet(set, std::chrono::milliseconds(500)));
    CHECK(set.frames.size() == 4);

    hikquad::live::SyncConfig config;
    config.camera_count = 4;
    config.max_skew_ms = 50.0;
    hikquad::live::SyncSelector selector(config);
    CHECK(selector.select(set));
    CHECK(set.pair_ok);
    CHECK(set.drop_reason.empty());
    CHECK_MSG(set.skew_ms >= 0.0 && set.skew_ms <= 50.0,
              "skew " + std::to_string(set.skew_ms));
    // Device timestamps span a few ms on the real recording (host arrival
    // spread is ~37 ms, so this also proves device ticks win).
    CHECK_MSG(set.skew_ms < 20.0, "device skew " + std::to_string(set.skew_ms));
    CHECK(selector.stats().selected == 1);

    // 100 ms of artificial skew must be rejected with a reason.
    hikquad::live::SyncedSet skewed = set;
    skewed.frames[2].device_ts_ns += 100'000'000;
    hikquad::live::SyncSelector strict(config);
    CHECK(!strict.select(skewed));
    CHECK(!skewed.pair_ok);
    CHECK_MSG(skewed.drop_reason.find("skew") != std::string::npos, skewed.drop_reason);
    CHECK(strict.stats().rejected_skew == 1);

    // Missing camera must be rejected as geometry/count, not crash.
    hikquad::live::SyncedSet incomplete = set;
    incomplete.frames.pop_back();
    hikquad::live::SyncSelector strict2(config);
    CHECK(!strict2.select(incomplete));
    CHECK(!incomplete.drop_reason.empty());

    source.stop();
}

TEST_MAIN("test_sync_selector")
