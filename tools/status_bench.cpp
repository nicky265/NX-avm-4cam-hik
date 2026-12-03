// dir07: in-process microbenchmark for the stats hot path.
//
// The acceptance number (<2% CPU) is measured with the replay A/B run; this
// tool isolates where that cost comes from (per-frame record vs snapshot/JSON).
//
// Build: cmake --build build-dir07 -j2 --target status_bench
// Run:   ./build-dir07/status_bench [--frames N] [--snapshots N]
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "hikquad/live/stats.hpp"

namespace {

double nowNs() {
    return static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   std::chrono::steady_clock::now().time_since_epoch())
                                   .count());
}

void fillFrame(hikquad::live::FrameRecord& record, std::uint64_t sequence) {
    const std::int64_t base = 1'000'000'000ll + static_cast<std::int64_t>(sequence) * 5'000'000ll;
    record.sequence = sequence;
    record.capture_ns = base;
    record.sync_ns = base + 3'000'000ll;
    record.stitch_begin_ns = base + 4'000'000ll;
    record.stitch_end_ns = base + 60'000'000ll;
    record.display_begin_ns = base + 61'000'000ll;
    record.display_end_ns = base + 62'000'000ll;
    record.skew_ms = 8.5;
    record.pair_ok = (sequence % 100) != 0;
    record.display_dropped = (sequence % 500) == 0;
    record.source_dropped = static_cast<std::uint32_t>(sequence % 1000 == 0 ? 1 : 0);
}

}  // namespace

int main(int argc, char** argv) {
    std::uint64_t frames = 200'000;
    std::uint64_t snapshots = 2'000;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (std::strcmp(argv[i], "--frames") == 0) {
            frames = std::strtoull(argv[i + 1], nullptr, 10);
        } else if (std::strcmp(argv[i], "--snapshots") == 0) {
            snapshots = std::strtoull(argv[i + 1], nullptr, 10);
        }
    }
    ::setenv("HIKQ_STATS_WATCHDOG", "0", 1);

    hikquad::live::Stats::Config config;
    config.window = 300;
    hikquad::live::Stats stats(config);

    // Warm up.
    hikquad::live::FrameRecord record{};
    for (int i = 0; i < 1000; ++i) {
        fillFrame(record, static_cast<std::uint64_t>(i));
        stats.recordFrame(record);
        stats.recordCameraFrame(i % 4);
    }

    const double t0 = nowNs();
    for (std::uint64_t i = 0; i < frames; ++i) {
        fillFrame(record, i);
        stats.recordFrame(record);
        stats.recordCameraFrame(static_cast<int>(i % 4));
    }
    const double t1 = nowNs();
    const double perFrameNs = (t1 - t0) / static_cast<double>(frames);

    const double s0 = nowNs();
    for (std::uint64_t i = 0; i < snapshots; ++i) {
        (void)stats.snapshot();
    }
    const double s1 = nowNs();
    const double perSnapshotUs = (s1 - s0) / static_cast<double>(snapshots) / 1.0e3;

    const double j0 = nowNs();
    for (std::uint64_t i = 0; i < snapshots; ++i) {
        (void)stats.snapshotJson();
    }
    const double j1 = nowNs();
    const double perJsonUs = (j1 - j0) / static_cast<double>(snapshots) / 1.0e3;

    // Per-frame pipeline budget at 20 fps is 50 ms.
    constexpr double kFrameBudgetUs = 50'000.0;
    const double recordCpuPct = perFrameNs / 1.0e3 / kFrameBudgetUs * 100.0;
    // One JSON snapshot per second is the /status polling worst case.
    const double jsonCpuPct = perJsonUs * 1.0e-6 * 100.0;

    std::printf("{\n");
    std::printf("  \"frames\": %llu,\n", static_cast<unsigned long long>(frames));
    std::printf("  \"record_frame_us\": %.4f,\n", perFrameNs / 1.0e3);
    std::printf("  \"snapshot_us\": %.2f,\n", perSnapshotUs);
    std::printf("  \"snapshot_json_us\": %.2f,\n", perJsonUs);
    std::printf("  \"frame_budget_us_20fps\": %.0f,\n", kFrameBudgetUs);
    std::printf("  \"record_cpu_pct_20fps\": %.4f,\n", recordCpuPct);
    std::printf("  \"json_poll_cpu_pct_1hz\": %.6f\n", jsonCpuPct);
    std::printf("}\n");
    return 0;
}
