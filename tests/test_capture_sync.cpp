// Deterministic capture/sync tests: replay-driven pairing on data/replay/sync1440.
//
// These tests never touch a camera. They lock the device-timestamp mapping of
// ReplayFrameSource and the pairing decisions of SyncSelector.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "hikquad/live/frame_source.hpp"
#include "hikquad/live/sync.hpp"
#include "test_common.hpp"

using namespace hikquad::live;

#define CHECK_EQ(a, b) CHECK_MSG((a) == (b), "expected " #a " == " #b)

namespace {

std::string replayDir() {
    return std::string(HIK_QUAD_SOURCE_DIR) + "/data/replay/sync1440";
}

std::int64_t midpointSpreadNs(const SyncedSet& set) {
    std::int64_t low = 0;
    std::int64_t high = 0;
    bool first = true;
    for (const Frame& frame : set.frames) {
        const std::int64_t mid = frame.exposureMidNs();
        if (mid <= 0) {
            continue;
        }
        if (first) {
            low = high = mid;
            first = false;
        } else {
            low = std::min(low, mid);
            high = std::max(high, mid);
        }
    }
    return first ? 0 : high - low;
}

}  // namespace

void run() {
    ReplaySourceOptions options;
    options.dir = replayDir();
    options.mode = ReplayMode::SyncedFrames;
    options.loop = false;
    options.realtime = false;

    FrameSourceConfig frame_config;
    frame_config.camera_count = 4;
    frame_config.width = 1440;
    frame_config.height = 1080;
    frame_config.replay = options;

    ReplayFrameSource source(options);
    source.start(frame_config);
    CHECK(source.running());
    CHECK_EQ(source.cameraCount(), 4);
    CHECK_EQ(source.setCount(), static_cast<std::size_t>(40));

    SyncConfig sync_config;
    sync_config.camera_count = 4;
    sync_config.max_skew_ms = 50.0;
    SyncSelector selector(sync_config);

    // Collect 40 sets and pair each one immediately, exactly like the live app
    // (the stale gate is 500 ms, so holding sets for later would look stale).
    std::vector<SyncedSet> sets;
    int paired = 0;
    double min_skew = 1e9;
    double max_skew = 0.0;
    for (int i = 0; i < 40; ++i) {
        SyncedSet set;
        const bool got = source.waitFrameSet(set, std::chrono::milliseconds(2000));
        CHECK_MSG(got, "replay source produced fewer sets than expected");
        if (!got) {
            break;
        }
        const bool ok = selector.select(set);
        CHECK_MSG(ok, "sync1440 frames must pair: " + set.drop_reason);
        CHECK(set.pair_ok);
        CHECK(!set.stale);
        CHECK_EQ(set.frames.size(), static_cast<std::size_t>(4));
        for (const Frame& frame : set.frames) {
            CHECK_EQ(frame.width, 1440u);
            CHECK_EQ(frame.height, 1080u);
            CHECK_EQ(frame.format, PixelFormat::BGR8);
            CHECK(frame.complete);
            CHECK(frame.device_ts_ns > 0);
            CHECK(frame.device_ts_ticks > 0);
            CHECK_MSG(frame.device_tick_hz > 0.0, "sync1440 replay must report tick hz");
        }
        // Device ticks are the shared timebase: the pairing skew must equal the
        // spread of the mapped device midpoints, not the host arrival spread.
        const double expected_skew_ms =
            static_cast<double>(midpointSpreadNs(set)) / 1.0e6;
        CHECK_MSG(std::fabs(set.skew_ms - expected_skew_ms) < 1.0e-6,
                  "skew must be computed from device midpoints");
        CHECK_MSG(set.skew_ms >= 0.0 && set.skew_ms < 50.0,
                  "sync1440 skew must stay within the 50 ms pairing gate");
        if (set.pair_ok) {
            ++paired;
            min_skew = std::min(min_skew, set.skew_ms);
            max_skew = std::max(max_skew, set.skew_ms);
        }
        // Release the replay pool slots; keep the scalar fields for the
        // rejection cases below.
        for (Frame& frame : set.frames) {
            frame.buffer.reset();
            frame.raw = cv::Mat(8, 8, CV_8UC1);
        }
        sets.push_back(std::move(set));
    }
    source.stop();
    CHECK_EQ(paired, 40);
    CHECK_MSG(min_skew >= 0.0, "skew lower bound");
    CHECK_MSG(max_skew > 0.0, "skew upper bound");
    CHECK_EQ(selector.stats().selected, 40u);
    CHECK_EQ(selector.stats().rejected_skew, 0u);
    CHECK_EQ(selector.stats().rejected_stale, 0u);

    // A 100 ms device-time error on one camera must be rejected, not paired.
    SyncedSet skewed = sets.front();
    const std::int64_t fresh_ns = monotonicNowNs();
    for (Frame& frame : skewed.frames) {
        frame.host_rx_ns = fresh_ns;
    }
    skewed.frames[2].device_ts_ns += 100'000'000;
    const bool skewed_ok = selector.select(skewed);
    CHECK(!skewed_ok);
    CHECK_MSG(skewed.drop_reason.find("skew") != std::string::npos,
              "skew rejection must explain itself: " + skewed.drop_reason);
    CHECK_EQ(selector.stats().rejected_skew, 1u);

    // A missing camera must be rejected as incomplete.
    SyncedSet incomplete = sets.front();
    if (!incomplete.frames.empty()) {
        incomplete.frames.pop_back();
    }
    const bool incomplete_ok = selector.select(incomplete);
    CHECK(!incomplete_ok);
    CHECK_MSG(!incomplete.drop_reason.empty(),
              "missing camera must explain the rejection");
    CHECK_EQ(selector.stats().rejected_incomplete, 1u);

    // A stale set (old host arrival) must be rejected even if geometry is fine.
    SyncedSet stale = sets.front();
    const std::int64_t now_ns = monotonicNowNs();
    for (Frame& frame : stale.frames) {
        frame.host_rx_ns = now_ns;
    }
    for (Frame& frame : stale.frames) {
        frame.host_rx_ns = now_ns - 2'000'000'000;  // 2 s old > max_age_ms 500
    }
    const bool stale_ok = selector.select(stale);
    CHECK(!stale_ok);
    CHECK(stale.stale);
    CHECK_MSG(stale.drop_reason.find("stale") != std::string::npos,
              "stale rejection must explain itself: " + stale.drop_reason);
    CHECK_EQ(selector.stats().rejected_stale, 1u);
    std::printf("capture_sync: 40/40 paired, skew %.3f..%.3f ms\n", min_skew, max_skew);
}

TEST_MAIN("test_capture_sync")
