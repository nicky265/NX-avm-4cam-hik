#include "test_common.hpp"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <string>
#include <thread>

#include "hikquad/live/stats.hpp"

void run() {
    hikquad::live::Stats::Config config;
    config.window = 100;
    hikquad::live::Stats stats(config);
    CHECK(stats.snapshot().frames == 0);

    for (int i = 0; i < 10; ++i) {
        hikquad::live::FrameRecord record;
        record.sequence = static_cast<std::uint64_t>(i);
        record.capture_ns = 1'000'000;
        record.sync_ns = 3'000'000;
        record.stitch_begin_ns = 3'000'000;
        record.stitch_end_ns = 3'000'000 + (i + 1) * 1'000'000;
        record.display_begin_ns = record.stitch_end_ns;
        record.display_end_ns = record.stitch_end_ns + 500'000;
        record.skew_ms = 4.0 + i * 0.1;
        record.pair_ok = true;
        stats.recordFrame(record);
        stats.recordCameraFrame(i % 4);
    }
    stats.recordTimeout();
    stats.recordTimeout();

    const hikquad::live::StatsSnapshot snap = stats.snapshot();
    CHECK(snap.frames == 10);
    CHECK(snap.pairs_ok == 10);
    CHECK(snap.timeouts == 2);
    CHECK(snap.camera_frames[0] == 3);
    CHECK(snap.camera_frames[1] == 3);
    CHECK(snap.camera_frames[2] == 2);
    CHECK(snap.camera_frames[3] == 2);
    CHECK_MSG(snap.stitch_ms.count == 10, "stitch percentile count");
    CHECK_MSG(snap.stitch_ms.p50 == 5.0, std::to_string(snap.stitch_ms.p50));
    CHECK_MSG(snap.stitch_ms.max == 10.0, std::to_string(snap.stitch_ms.max));
    CHECK_MSG(snap.display_ms.p50 == 0.5, std::to_string(snap.display_ms.p50));
    CHECK_MSG(snap.capture_age_ms.p50 == 2.0, std::to_string(snap.capture_age_ms.p50));

    const std::string json = stats.snapshotJson();
    CHECK(json.find("\"frames\":10") != std::string::npos);
    CHECK(json.find("\"stitch_ms\":{") != std::string::npos);
    CHECK(json.find("\"p95\":") != std::string::npos);

    const std::string csv = "/tmp/hikquad_stats_test.csv";
    std::string error;
    CHECK_MSG(stats.openCsv(csv, &error), error);
    CHECK(stats.csvOpen());
    hikquad::live::FrameRecord one;
    one.sequence = 99;
    one.capture_ns = 1;
    one.sync_ns = 2;
    stats.recordFrame(one);
    // dir07: CSV rows are emitted once per second by the stats ticker; wait for
    // at least one complete row before closing.
    std::this_thread::sleep_for(std::chrono::milliseconds(2200));
    stats.closeCsv();
    CHECK(!stats.csvOpen());
    std::ifstream input(csv);
    CHECK(input.good());
    std::string line;
    int lines = 0;
    int columns = 0;
    while (std::getline(input, line)) {
        ++lines;
        if (lines == 2) {
            columns = 1;
            for (char c : line) {
                columns += c == ',' ? 1 : 0;
            }
        }
    }
    CHECK_MSG(lines >= 2, "header + at least one per-second row");  // header + row(s)
    CHECK_MSG(columns == 25, "csv column count " + std::to_string(columns));
    std::remove(csv.c_str());

    bool watchdog = false;
    stats.setWatchdogCallback([&watchdog](const std::string&) { watchdog = true; });
    stats.reportWatchdog("test");
    CHECK(watchdog);
    CHECK_MSG(stats.startStatusServer(19107, &error), error);
    stats.stopStatusServer();
    CHECK_MSG(!stats.startStatusServer(0, &error), "port 0 must be rejected");
    CHECK(!error.empty());
}

TEST_MAIN("test_stats")
