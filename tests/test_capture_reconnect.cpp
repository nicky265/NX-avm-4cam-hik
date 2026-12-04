// Deterministic tests for the soft-reconnect backoff ladder (dir01).
#include <cstdint>
#include <string>

#include "../src/live/capture_watchdog.hpp"
#include "test_common.hpp"

using namespace hikquad::live::capture;

#define CHECK_EQ(a, b) CHECK_MSG((a) == (b), "expected " #a " == " #b)

namespace {

void testBackoffSchedule() {
    CHECK_EQ(reconnectBackoffMs(0), 1000);
    CHECK_EQ(reconnectBackoffMs(1), 1000);
    CHECK_EQ(reconnectBackoffMs(2), 2000);
    CHECK_EQ(reconnectBackoffMs(3), 5000);
    CHECK_EQ(reconnectBackoffMs(4), 10000);
    CHECK_EQ(reconnectBackoffMs(5), 30000);
    CHECK_EQ(reconnectBackoffMs(99), 30000);
}

void testLadderAdvancesPerReconnectAndResetsOnSuccess() {
    IncompleteWatchdog watchdog;
    watchdog.reset(1'000'000'000);
    CHECK_EQ(watchdog.backoffMs(), 1000);

    watchdog.noteReconnect();  // first soft reconnect -> next one waits 2 s
    CHECK_EQ(watchdog.backoffMs(), 2000);
    watchdog.noteReconnect();
    CHECK_EQ(watchdog.backoffMs(), 5000);
    watchdog.noteReconnect();
    CHECK_EQ(watchdog.backoffMs(), 10000);
    watchdog.noteReconnect();
    CHECK_EQ(watchdog.backoffMs(), 30000);  // capped

    // A single complete frame clears the ladder, as required after success.
    watchdog.onComplete(2'000'000'000);
    CHECK_EQ(watchdog.backoffAttempt(), 0);
    CHECK_EQ(watchdog.backoffMs(), 1000);
}

void testNoteOpenRestartsNoCompleteClockButKeepsLadder() {
    IncompleteWatchdog watchdog;
    watchdog.reset(1'000'000'000);
    watchdog.noteReconnect();
    watchdog.noteOpen(9'000'000'000);
    CHECK_EQ(watchdog.backoffMs(), 2000);  // still escalated
    // Fresh open: the 2 s clock restarts from noteOpen, not from reset.
    CHECK(!watchdog.onIdle(10'900'000'000).reconnect);
    CHECK(watchdog.onIdle(11'100'000'000).reconnect);
}

void testResetClearsLadder() {
    IncompleteWatchdog watchdog;
    watchdog.reset(1'000'000'000);
    watchdog.noteReconnect();
    watchdog.noteReconnect();
    watchdog.reset(2'000'000'000);
    CHECK_EQ(watchdog.backoffAttempt(), 0);
    CHECK_EQ(watchdog.backoffMs(), 1000);
}

}  // namespace

void run() {
    testBackoffSchedule();
    testLadderAdvancesPerReconnectAndResetsOnSuccess();
    testNoteOpenRestartsNoCompleteClockButKeepsLadder();
    testResetClearsLadder();
}

TEST_MAIN("test_capture_reconnect")
