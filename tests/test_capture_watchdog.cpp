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

void testBackoffLadderReachesThirtySeconds() {
    IncompleteWatchdog watchdog;
    watchdog.reset(kBase);
    const int expected[] = {1000, 2000, 5000, 10000, 30000, 30000};
    for (int i = 0; i < 6; ++i) {
        CHECK_EQ(watchdog.backoffMs(), expected[i]);
        watchdog.noteReconnect();
    }
    CHECK_EQ(watchdog.backoffAttempt(), 6);
}

void testReconnectFuseStopsReconnecting() {
    IncompleteWatchdog watchdog;
    watchdog.reset(kBase);
    // Five reconnect cycles, each without a single complete frame.
    for (int i = 0; i < kReconnectFuseFailures; ++i) {
        WatchdogDecision decision;
        for (int run = 1; run <= kIncompleteReconnectRun; ++run) {
            decision = watchdog.onIncomplete(kBase + (i * 100 + run) * 1'000'000, 531220,
                                             6'291'456, 0);
        }
        CHECK(decision.reconnect);
        watchdog.noteReconnect();
    }
    CHECK(watchdog.fused());
    CHECK_EQ(watchdog.consecutiveFailures(), kReconnectFuseFailures);
    // Fuse open: the run keeps growing but no further reconnect is requested.
    const WatchdogDecision after =
        watchdog.onIncomplete(kBase + 9'000'000'000, 531220, 6'291'456, 0);
    CHECK(!after.reconnect);
    CHECK_EQ(std::string(after.reason), std::string("reconnect fuse open"));
    // Idle (grab timeout) path is suppressed as well.
    const WatchdogDecision idle = watchdog.onIdle(kBase + 12'000'000'000);
    CHECK(!idle.reconnect);
}

void testCompleteFrameClearsFuse() {
    IncompleteWatchdog watchdog;
    watchdog.reset(kBase);
    for (int i = 0; i < kReconnectFuseFailures; ++i) {
        for (int run = 1; run <= kIncompleteReconnectRun; ++run) {
            watchdog.onIncomplete(kBase + (i * 100 + run) * 1'000'000, 1, 2, 0);
        }
        watchdog.noteReconnect();
    }
    CHECK(watchdog.fused());
    watchdog.onComplete(kBase + 5'000'000'000);
    CHECK(!watchdog.fused());
    CHECK_EQ(watchdog.consecutiveFailures(), 0);
    CHECK_EQ(watchdog.backoffMs(), 1000);
    WatchdogDecision decision;
    for (int run = 1; run <= kIncompleteReconnectRun; ++run) {
        decision = watchdog.onIncomplete(kBase + 5'000'000'000 + run * 1'000'000, 1, 2, 0);
    }
    CHECK(decision.reconnect);
}

void testReconnectCapsConsecutiveFailures() {
    IncompleteWatchdog watchdog;
    watchdog.reset(kBase);
    for (int i = 0; i < 12; ++i) {
        watchdog.noteReconnect();
    }
    CHECK_EQ(watchdog.consecutiveFailures(), kReconnectFuseFailures);
    CHECK_EQ(watchdog.backoffAttempt(), 12);
    CHECK_EQ(watchdog.backoffMs(), 30000);
}

}  // namespace

void run() {
    testRunOfIncompletesTriggersReconnect();
    testNoCompleteFrameTriggersReconnect();
    testIdleTimeoutUsesNoCompleteLimit();
    testCompleteFrameClearsRun();
    testResetStartsFromCleanState();
    testBackoffLadderReachesThirtySeconds();
    testReconnectFuseStopsReconnecting();
    testCompleteFrameClearsFuse();
    testReconnectCapsConsecutiveFailures();
}

TEST_MAIN("test_capture_watchdog")
