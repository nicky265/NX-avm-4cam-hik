// Deterministic tests for the per-camera incomplete-frame watchdog (dir01).
#include <cstdint>
#include <string>

#include "../src/live/capture_watchdog.hpp"
#include "test_common.hpp"

using namespace hikquad::live::capture;

#define CHECK_EQ(a, b) CHECK_MSG((a) == (b), "expected " #a " == " #b)

namespace {

constexpr std::int64_t kBase = 5'000'000'000;  // arbitrary monotonic ns

void testRunOfIncompletesTriggersReconnect() {
    IncompleteWatchdog watchdog;
    watchdog.reset(kBase);

    for (int i = 1; i < kIncompleteReconnectRun; ++i) {
        const WatchdogDecision decision =
            watchdog.onIncomplete(kBase + i * 1'000'000, 531220, 6'291'456, 0);
        CHECK(!decision.reconnect);
        CHECK_EQ(decision.incomplete_run, static_cast<std::uint64_t>(i));
    }
    const WatchdogDecision decision =
        watchdog.onIncomplete(kBase + kIncompleteReconnectRun * 1'000'000,
                              531220, 6'291'456, 0);
    CHECK(decision.reconnect);
    CHECK_EQ(std::string(decision.reason), std::string("run of incomplete frames"));
    CHECK_EQ(decision.incomplete_run, static_cast<std::uint64_t>(kIncompleteReconnectRun));
    CHECK_EQ(decision.last_transport, 531220u);
    CHECK_EQ(decision.last_expected, 6'291'456u);
    CHECK_EQ(decision.last_lost_packets, 0u);
}

void testNoCompleteFrameTriggersReconnect() {
    IncompleteWatchdog watchdog;
    watchdog.reset(kBase);
    // A truncated frame every 100 ms, below the run limit, followed by a grab
    // timeout: the 2 s "no complete frame" rule must fire even though the run
    // limit was never reached.
    for (int i = 1; i <= 10; ++i) {
        const WatchdogDecision decision =
            watchdog.onIncomplete(kBase + i * 100'000'000, 334612, 6'291'456, 0);
        CHECK(!decision.reconnect);
    }
    const WatchdogDecision decision = watchdog.onIdle(kBase + 2'000'000'000);
    CHECK(decision.reconnect);
    CHECK_EQ(std::string(decision.reason), std::string("no complete frame"));
    CHECK(decision.ms_without_complete >= 2000);
    CHECK_EQ(decision.incomplete_run, 10u);
}

void testIdleTimeoutUsesNoCompleteLimit() {
    IncompleteWatchdog watchdog;
    watchdog.reset(kBase);
    CHECK(!watchdog.onIdle(kBase + 1'999'999'999).reconnect);
    const WatchdogDecision idle = watchdog.onIdle(kBase + 2'000'000'000);
    CHECK(idle.reconnect);
    CHECK_EQ(std::string(idle.reason), std::string("no complete frame"));
    CHECK_EQ(idle.incomplete_run, 0u);
}

void testCompleteFrameClearsRun() {
    IncompleteWatchdog watchdog;
    watchdog.reset(kBase);
    for (int i = 0; i < kIncompleteReconnectRun - 1; ++i) {
        CHECK(!watchdog.onIncomplete(kBase + i * 1'000'000, 1, 2, 0).reconnect);
    }
    watchdog.onComplete(kBase + 500'000'000);
    CHECK_EQ(watchdog.incompleteRun(), 0u);
    CHECK(!watchdog.onIncomplete(kBase + 501'000'000, 1, 2, 0).reconnect);
    // Backoff attempt was cleared by the complete frame.
    CHECK_EQ(watchdog.backoffAttempt(), 0);
    CHECK_EQ(watchdog.backoffMs(), 1000);
}

void testResetStartsFromCleanState() {
    IncompleteWatchdog watchdog;
    watchdog.reset(kBase);
    for (int i = 0; i < 5; ++i) {
        watchdog.onIncomplete(kBase + i * 1'000'000, 1, 2, 0);
    }
    watchdog.reset(kBase + 10'000'000);
    CHECK_EQ(watchdog.incompleteRun(), 0u);
    CHECK(!watchdog.onIncomplete(kBase + 11'000'000, 1, 2, 0).reconnect);
}

}  // namespace

void run() {
    testRunOfIncompletesTriggersReconnect();
    testNoCompleteFrameTriggersReconnect();
    testIdleTimeoutUsesNoCompleteLimit();
    testCompleteFrameClearsRun();
    testResetStartsFromCleanState();
}

TEST_MAIN("test_capture_watchdog")
