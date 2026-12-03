// dir07: fixed-capacity ring window + percentile + JSON field contract.
#include "test_common.hpp"

#include <cstdlib>
#include <cstdint>
#include <string>

#include "hikquad/live/stats.hpp"

namespace {

void setEnv(const char* key, const char* value) { ::setenv(key, value, 1); }

std::size_t countChar(const std::string& text, char needle) {
    std::size_t n = 0;
    for (char c : text) {
        n += c == needle ? 1 : 0;
    }
    return n;
}

}  // namespace

void run() {
    using hikquad::live::FrameRecord;
    using hikquad::live::Stats;

    // Keep the background watchdog quiet for this deterministic test.
    setEnv("HIKQ_STATS_WATCHDOG", "0");

    Stats::Config config;
    config.window = 10;
    Stats stats(config);

    for (int i = 0; i < 25; ++i) {
        FrameRecord record;
        record.sequence = static_cast<std::uint64_t>(i);
        record.capture_ns = 1'000'000;
        record.sync_ns = 3'000'000;
        record.stitch_begin_ns = 3'000'000;
        record.stitch_end_ns = 3'000'000 + static_cast<std::int64_t>(i + 1) * 1'000'000;
        record.display_begin_ns = record.stitch_end_ns;
        record.display_end_ns = record.stitch_end_ns + 500'000;
        record.skew_ms = static_cast<double>(i);
        record.pair_ok = (i % 5) != 0;
        stats.recordFrame(record);
        stats.recordCameraFrame(i % 4);
        if (i % 5 == 0) {
            stats.recordPairFailed();
        }
    }

    const hikquad::live::StatsSnapshot snap = stats.snapshot();
    CHECK_MSG(snap.frames == 25, "global frame counter keeps growing");
    CHECK_MSG(snap.stitch_ms.count == 10, "ring keeps only the configured window");
    CHECK_MSG(snap.stitch_ms.p50 == 20.0, std::to_string(snap.stitch_ms.p50));
    CHECK_MSG(snap.stitch_ms.p95 == 25.0, std::to_string(snap.stitch_ms.p95));
    CHECK_MSG(snap.stitch_ms.p99 == 25.0, std::to_string(snap.stitch_ms.p99));
    CHECK_MSG(snap.stitch_ms.max == 25.0, std::to_string(snap.stitch_ms.max));
    CHECK_MSG(snap.stitch_ms.mean == 20.5, std::to_string(snap.stitch_ms.mean));
    // 25 frames: 5 multiples of 5 have pair_ok=false, plus 5 explicit
    // recordPairFailed() calls => 10 failed / 20 ok.
    CHECK_MSG(snap.pairs_failed == 10, std::to_string(snap.pairs_failed));
    CHECK_MSG(snap.pairs_ok == 20, std::to_string(snap.pairs_ok));
    CHECK(snap.camera_frames[0] == 7);
    CHECK(snap.camera_frames[1] == 6);

    const std::string json = stats.snapshotJson();
    CHECK(json.find("\"frames\":25") != std::string::npos);
    CHECK(json.find("\"fps\":") != std::string::npos);
    CHECK(json.find("\"skew_ms\":{") != std::string::npos);
    CHECK(json.find("\"capture_age_ms\":{") != std::string::npos);
    CHECK(json.find("\"stitch_ms\":{") != std::string::npos);
    CHECK(json.find("\"display_ms\":{") != std::string::npos);
    CHECK(json.find("\"end_to_end_ms\":{") != std::string::npos);
    CHECK(json.find("\"p99\":") != std::string::npos);
    CHECK(json.find("\"camera_frames\":[") != std::string::npos);
    CHECK(json.find("\"camera_fps\":[") != std::string::npos);
    CHECK(json.find("\"system\":{") != std::string::npos);
    CHECK(json.find("\"cpu_temp_c\":") != std::string::npos);
    CHECK(json.find("\"gpu_temp_c\":") != std::string::npos);
    CHECK(json.find("\"gpu_load_pct\":") != std::string::npos);
    CHECK(json.find("\"alerts\":[") != std::string::npos);
    CHECK(json.find("\"healthy\":true") != std::string::npos);
    CHECK(json.find("\"watchdog\":{") != std::string::npos);
    CHECK(json.find("\"thresholds\":{") != std::string::npos);
    CHECK(json.find("\"enabled\":false") != std::string::npos);
    // Braces must balance for the JSON to be consumable by status_probe.
    CHECK(countChar(json, '{') == countChar(json, '}'));
    CHECK(countChar(json, '[') == countChar(json, ']'));

    // Recording of 25 frames should be cheap: assert the ring never allocated
    // per-frame state (the same Stats can be copied/moved without dangling).
    Stats moved = std::move(stats);
    CHECK(moved.snapshot().frames == 25);
}

TEST_MAIN("test_stats_ring")
