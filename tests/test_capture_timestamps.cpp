// Deterministic tests for the capture timestamp mapper and nearest pairing.
//
// These tests use synthetic ticks/host times only; no camera or replay data.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "../src/live/capture_time.hpp"
#include "test_common.hpp"

using namespace hikquad::live::capture;

#define CHECK_EQ(a, b) CHECK_MSG((a) == (b), "expected " #a " == " #b)

namespace {

std::uint64_t ticksFor(std::int64_t ns, double ns_per_tick) {
    return static_cast<std::uint64_t>(std::llround(double(ns) / ns_per_tick));
}

}  // namespace

void run() {
    // 1) SDK reports the tick frequency: only the offset is estimated, so the
    //    mapped exposure start must track the true one within the small
    //    synthetic jitter (sub-100 us).
    {
        TimestampMapper mapper(1.0e9);
        const std::int64_t latency_ns = 3'000'000;  // 3 ms USB latency, constant
        std::int64_t worst_error = 0;
        for (int i = 0; i < 60; ++i) {
            const std::int64_t host_rx = 50'000'000'000LL + i * 50'000'000LL;
            const std::int64_t device_ns = host_rx - latency_ns + (i % 5) * 20'000;
            const std::uint64_t ticks = static_cast<std::uint64_t>(device_ns);
            const TimestampEstimate estimate =
                mapper.addSample(ticks, 1.0e9, host_rx, 15000.0);
            if (i >= 5) {
                CHECK(estimate.warm);
            }
            CHECK(!estimate.estimated_hz);
            CHECK(std::fabs(estimate.device_tick_hz - 1.0e9) < 1.0);
            if (i >= 5) {
                // The constant USB latency is folded into the anchor; the
                // mapped receive time must equal the host receive time and the
                // exposure start is receive - exposure.
                const std::int64_t error = std::llabs(
                    estimate.device_ts_ns - (host_rx - 15'000'000LL));
                worst_error = std::max(worst_error, error);
            }
        }
        CHECK_MSG(worst_error < 100'000,
                  "known-hz mapping error must stay sub-100us, got " +
                      std::to_string(worst_error) + " ns");
        CHECK(std::llabs(mapper.knownTickHz() - 1.0e9) < 1.0);
    }

    // 2) SDK tick frequency unavailable: a least-squares line over the window
    //    estimates both offset and drift; 200 ppm drift must be recovered.
    {
        const double ns_per_tick = 1.0 + 200.0e-6;  // camera clock runs slow
        TimestampMapper mapper(0.0);
        const std::int64_t latency_ns = 4'000'000;
        std::int64_t worst_error = 0;
        for (int i = 0; i < 260; ++i) {
            const std::int64_t host_rx = 100'000'000'000LL + i * 50'000'000LL;
            const std::int64_t device_ns = host_rx - latency_ns;
            const std::uint64_t ticks = ticksFor(device_ns, ns_per_tick);
            const TimestampEstimate estimate =
                mapper.addSample(ticks, 0.0, host_rx, 15000.0);
            if (i >= 100) {
                const std::int64_t true_exposure_start = host_rx - 15'000'000LL;
                const std::int64_t error = std::llabs(estimate.device_ts_ns - true_exposure_start);
                worst_error = std::max(worst_error, error);
                CHECK(estimate.warm);
                CHECK(estimate.estimated_hz);
            }
        }
        const double hz = mapper.estimatedTickHz();
        CHECK_MSG(hz > 0.0, "regression must estimate a tick frequency");
        CHECK_MSG(std::fabs(hz - 1.0e9 / ns_per_tick) / (1.0e9 / ns_per_tick) < 1.0e-4,
                  "estimated tick hz must be within 100 ppm");
        CHECK_MSG(worst_error < 500'000,
                  "regression mapping error must stay sub-500us, got " +
                      std::to_string(worst_error) + " ns");
    }

    // 3) No device timestamp: the mapper must say "unusable" so the caller
    //    falls back to host receive time instead of inventing a time.
    {
        TimestampMapper mapper(1.0e9);
        const TimestampEstimate estimate = mapper.addSample(0, 0.0, 123'456'789, 15000.0);
        CHECK_EQ(estimate.device_ts_ns, static_cast<std::int64_t>(-1));
        CHECK_EQ(estimate.mapped_rx_ns, static_cast<std::int64_t>(0));
        CHECK(!estimate.warm);
    }

    // 4) Reconnect re-anchors: samples from before reset() must not be used.
    {
        TimestampMapper mapper(1.0e9);
        for (int i = 0; i < 10; ++i) {
            mapper.addSample(static_cast<std::uint64_t>(1'000'000'000LL + i * 50'000'000LL),
                             1.0e9, 1'000'000'000LL + i * 50'000'000LL + 5'000'000, 15000.0);
        }
        mapper.reset(1.0e9);
        CHECK(!mapper.warm());
        const std::int64_t host_rx = 900'000'000'000LL;
        const TimestampEstimate estimate =
            mapper.addSample(static_cast<std::uint64_t>(host_rx - 2'000'000), 1.0e9, host_rx,
                             15000.0);
        CHECK_EQ(estimate.device_ts_ns, static_cast<std::int64_t>(host_rx - 15'000'000));
    }

    // 5) Nearest pairing: skips consumed sequences and picks the closest
    //    midpoint; ties prefer the newer frame.
    {
        std::vector<PairCandidate> ring;
        ring.push_back(PairCandidate{1'000'000'000, 1, 0});
        ring.push_back(PairCandidate{1'050'000'000, 2, 1});
        ring.push_back(PairCandidate{1'100'000'000, 3, 2});
        CHECK_EQ(selectNearest(ring, 1'049'000'000, 0), static_cast<std::size_t>(1));
        CHECK_EQ(selectNearest(ring, 1'049'000'000, 2), static_cast<std::size_t>(3 - 1));
        CHECK_EQ(selectNearest(ring, 1'200'000'000, 0), static_cast<std::size_t>(2));
        CHECK_EQ(selectNearest(ring, 1'200'000'000, 3), ring.size());

        std::vector<PairCandidate> tie;
        tie.push_back(PairCandidate{1'000'000'000, 7, 0});
        tie.push_back(PairCandidate{1'100'000'000, 8, 1});
        CHECK_EQ(selectNearest(tie, 1'050'000'000, 0), static_cast<std::size_t>(1));
    }

    // 6) Median midpoint is robust to a single outlier.
    {
        std::vector<std::int64_t> values{10, 20, 30, 1'000};
        CHECK_EQ(medianMidpoint(values), static_cast<std::int64_t>(25));
    }

    std::printf("capture_timestamps: mapping + pairing helpers ok\n");
}

TEST_MAIN("test_capture_timestamps")
