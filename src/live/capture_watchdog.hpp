// Per-camera "incomplete frame" watchdog for the live capture path (dir01).
//
// 4x3072 on this hub can enter a sticky state where one camera is starved and
// only truncated frames arrive (constant `transport`, lost_packets=0) until the
// device is reopened. This header holds the pure decision logic so the policy
// can be unit-tested without cameras; the capture thread owns one instance per
// camera and performs the actual close -> open -> apply -> start cycle.
#pragma once

#include <algorithm>
#include <cstdint>

namespace hikquad::live::capture {

/// Consecutive truncated frames that trigger a soft reconnect. At ~8-20 fps
/// this is well under the 2 s "no complete frame" limit for the failure mode we
/// observed (truncated frames arrive as fast as we can grab).
inline constexpr int kIncompleteReconnectRun = 20;
/// Time without a single complete frame before a soft reconnect is attempted.
inline constexpr std::int64_t kNoCompleteReconnectNs = 2'000'000'000;  // 2 s
/// Reconnect backoff ladder in milliseconds: 1 s, 2 s, 5 s, 10 s, then 30 s
/// capped (09 section P0-B). A link that cannot be recovered by reopening the
/// device must not be hammered once per second: each reopen also issues a
/// kernel-level USB reset, which makes a wedged link worse, not better.
inline constexpr int kReconnectBackoffMs[] = {1000, 2000, 5000, 10000, 30000};
/// Hard fuse: after this many consecutive reconnects without a single complete
/// frame the watchdog stops reconnecting and reports the condition instead.
inline constexpr int kReconnectFuseFailures = 5;
inline constexpr int kReconnectBackoffSteps =
    static_cast<int>(sizeof(kReconnectBackoffMs) / sizeof(kReconnectBackoffMs[0]));

/// 1-based attempt -> backoff. Attempts beyond the ladder stay at the cap.
inline int reconnectBackoffMs(int attempt) {
    if (attempt < 1) {
        return kReconnectBackoffMs[0];
    }
    return kReconnectBackoffMs[std::min(attempt, kReconnectBackoffSteps) - 1];
}

struct WatchdogDecision {
    bool reconnect = false;
    /// Static description for the Warn log; nullptr when no action is due.
    const char* reason = nullptr;
    std::uint64_t incomplete_run = 0;
    std::uint64_t last_transport = 0;
    std::uint64_t last_expected = 0;
    std::uint64_t last_lost_packets = 0;
    std::int64_t ms_without_complete = 0;
};

class IncompleteWatchdog {
public:
    explicit IncompleteWatchdog(int run_limit = kIncompleteReconnectRun,
                                std::int64_t no_complete_ns = kNoCompleteReconnectNs)
        : run_limit_(run_limit > 0 ? run_limit : kIncompleteReconnectRun),
          no_complete_ns_(no_complete_ns > 0 ? no_complete_ns : kNoCompleteReconnectNs) {}

    /// Full reset, including the backoff ladder (source start / reconnect of the
    /// whole source). `now_ns` is CLOCK_MONOTONIC_RAW ns.
    void reset(std::int64_t now_ns) {
        last_complete_ns_ = now_ns;
        incomplete_run_ = 0;
        backoff_attempt_ = 0;
        consecutive_failures_ = 0;
        fused_ = false;
        last_transport_ = 0;
        last_expected_ = 0;
        last_lost_packets_ = 0;
    }

    /// A complete frame was published: clear the run, the backoff ladder and a
    /// possibly open fuse.
    void onComplete(std::int64_t now_ns) {
        last_complete_ns_ = now_ns;
        incomplete_run_ = 0;
        backoff_attempt_ = 0;
        consecutive_failures_ = 0;
        fused_ = false;
        last_transport_ = 0;
        last_expected_ = 0;
        last_lost_packets_ = 0;
    }

    /// Called after the channel was reopened, before the first frame arrives:
    /// restart the "no complete frame" clock but keep the backoff ladder.
    void noteOpen(std::int64_t now_ns) {
        last_complete_ns_ = now_ns;
        incomplete_run_ = 0;
    }

    WatchdogDecision onIncomplete(std::int64_t now_ns, std::uint64_t transport,
                                  std::uint64_t expected, std::uint64_t lost_packets) {
        ++incomplete_run_;
        last_transport_ = transport;
        last_expected_ = expected;
        last_lost_packets_ = lost_packets;

        WatchdogDecision decision;
        decision.incomplete_run = incomplete_run_;
        decision.last_transport = transport;
        decision.last_expected = expected;
        decision.last_lost_packets = lost_packets;
        decision.ms_without_complete = msSince(now_ns);
        if (incomplete_run_ >= static_cast<std::uint64_t>(run_limit_)) {
            decision.reconnect = true;
            decision.reason = "run of incomplete frames";
        } else if (noCompleteReached(now_ns)) {
            decision.reconnect = true;
            decision.reason = "no complete frame";
        }
        if (decision.reconnect && fused_) {
            decision.reconnect = false;
            decision.reason = "reconnect fuse open";
        }
        return decision;
    }

    /// Called on a grab timeout / no-data result, where no frame (complete or
    /// truncated) arrived. Does not increment the incomplete run.
    WatchdogDecision onIdle(std::int64_t now_ns) {
        WatchdogDecision decision;
        decision.incomplete_run = incomplete_run_;
        decision.last_transport = last_transport_;
        decision.last_expected = last_expected_;
        decision.last_lost_packets = last_lost_packets_;
        decision.ms_without_complete = msSince(now_ns);
        if (noCompleteReached(now_ns)) {
            decision.reconnect = true;
            decision.reason = "no complete frame";
        }
        if (decision.reconnect && fused_) {
            decision.reconnect = false;
            decision.reason = "reconnect fuse open";
        }
        return decision;
    }

    /// Backoff for the reconnect that is about to start (before noteReconnect).
    int backoffMs() const { return reconnectBackoffMs(backoff_attempt_ + 1); }
    int backoffAttempt() const { return backoff_attempt_; }
    void noteReconnect() {
        ++backoff_attempt_;
        if (consecutive_failures_ < kReconnectFuseFailures) {
            ++consecutive_failures_;
        }
        if (consecutive_failures_ >= kReconnectFuseFailures) {
            fused_ = true;
        }
    }

    /// True once kReconnectFuseFailures reconnects in a row produced no complete
    /// frame: the caller must stop reconnecting and surface the condition.
    bool fused() const { return fused_; }
    int consecutiveFailures() const { return consecutive_failures_; }

    std::uint64_t incompleteRun() const { return incomplete_run_; }
    std::int64_t lastTransport() const { return static_cast<std::int64_t>(last_transport_); }
    std::int64_t lastExpected() const { return static_cast<std::int64_t>(last_expected_); }
    std::int64_t lastCompleteNs() const { return last_complete_ns_; }

private:
    std::int64_t msSince(std::int64_t now_ns) const {
        return now_ns > last_complete_ns_ ? (now_ns - last_complete_ns_) / 1'000'000 : 0;
    }
    bool noCompleteReached(std::int64_t now_ns) const {
        return last_complete_ns_ > 0 && now_ns - last_complete_ns_ >= no_complete_ns_;
    }

    int run_limit_ = kIncompleteReconnectRun;
    std::int64_t no_complete_ns_ = kNoCompleteReconnectNs;
    std::int64_t last_complete_ns_ = 0;
    std::uint64_t incomplete_run_ = 0;
    std::uint64_t last_transport_ = 0;
    std::uint64_t last_expected_ = 0;
    std::uint64_t last_lost_packets_ = 0;
    int backoff_attempt_ = 0;
    int consecutive_failures_ = 0;
    bool fused_ = false;
};

}  // namespace hikquad::live::capture
