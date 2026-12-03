// dir07: watchdog loop — stall + fps alerts, throttling, callbacks.
#include "test_common.hpp"

#include <chrono>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#include "hikquad/live/stats.hpp"

namespace {

void setEnv(const char* key, const char* value) { ::setenv(key, value, 1); }

}  // namespace

void run() {
    using hikquad::live::FrameRecord;
    using hikquad::live::Stats;

    setEnv("HIKQ_STATS_WATCHDOG", "1");
    setEnv("HIKQ_STATS_TICK_MS", "100");
    setEnv("HIKQ_STATS_STARTUP_GRACE_S", "0");
    setEnv("HIKQ_STATS_STALL_S", "0.4");
    setEnv("HIKQ_STATS_FPS_MIN", "18");
    setEnv("HIKQ_STATS_FPS_HOLD_S", "1.0");
    setEnv("HIKQ_STATS_CAM_FPS_MIN", "0");
    setEnv("HIKQ_STATS_PAIR_FAIL_PCT", "101");
    setEnv("HIKQ_STATS_SKEW_P95_MS", "1000");
    setEnv("HIKQ_STATS_E2E_P95_MS", "1000");
    setEnv("HIKQ_STATS_QUEUE_MAX", "1000");
    setEnv("HIKQ_STATS_TEMP_MAX_C", "200");
    setEnv("HIKQ_STATS_ALERT_INTERVAL_S", "5");

    Stats::Config config;
    config.window = 64;
    Stats stats(config);

    std::vector<std::pair<std::string, std::chrono::steady_clock::time_point>> messages;
    stats.setWatchdogCallback([&messages](const std::string& reason) {
        messages.emplace_back(reason, std::chrono::steady_clock::now());
    });
    bool restart_requested = false;
    stats.setRestartCallback([&restart_requested]() { restart_requested = true; });

    FrameRecord record;
    record.capture_ns = 1'000'000;
    record.sync_ns = 2'000'000;
    record.stitch_begin_ns = 2'000'000;
    record.stitch_end_ns = 12'000'000;
    record.display_begin_ns = 12'000'000;
    record.display_end_ns = 12'500'000;
    record.pair_ok = true;
    stats.recordFrame(record);

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    std::string json;
    while (std::chrono::steady_clock::now() < deadline) {
        json = stats.snapshotJson();
        if (json.find("\"no_frames\"") != std::string::npos &&
            json.find("\"fps_low\"") != std::string::npos) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    CHECK_MSG(json.find("\"no_frames\"") != std::string::npos, "stall alert in " + json);
    CHECK_MSG(json.find("\"fps_low\"") != std::string::npos, "fps alert in " + json);
    CHECK(json.find("\"healthy\":false") != std::string::npos);

    // Callback must have fired for both alerts.
    int stall_messages = 0;
    int fps_messages = 0;
    for (const auto& message : messages) {
        stall_messages += message.first.rfind("no_frames:", 0) == 0 ? 1 : 0;
        fps_messages += message.first.rfind("fps_low:", 0) == 0 ? 1 : 0;
    }
    CHECK_MSG(stall_messages >= 1, "no_frames callback fired");
    CHECK_MSG(fps_messages >= 1, "fps_low callback fired");
    CHECK(!restart_requested);

    // Throttle: a persistently active alert must not repeat within 5 s.
    std::this_thread::sleep_for(std::chrono::milliseconds(1200));
    int stall_after = 0;
    for (const auto& message : messages) {
        stall_after += message.first.rfind("no_frames:", 0) == 0 ? 1 : 0;
    }
    CHECK_MSG(stall_after <= 1, "no_frames repeated " + std::to_string(stall_after) + " times");

    // Manual reportWatchdog must invoke the callback even with no active alert.
    const std::size_t before = messages.size();
    stats.reportWatchdog("manual-test");
    CHECK(messages.size() == before + 1);
    CHECK(messages.back().first == "manual-test");
    CHECK(restart_requested == false);
}

TEST_MAIN("test_stats_watchdog")
