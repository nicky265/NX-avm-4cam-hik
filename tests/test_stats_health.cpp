// dir09 P2-C: per-camera + global capture health.
//
// Deterministic tests feed cumulative ChannelDiagnostics-shaped counters with an
// injected monotonic clock, so 600 s / 60 s windows do not need real sleeps. The
// final section uses the real watchdog thread and checks the health alert.
#include "test_common.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

#include "hikquad/live/stats.hpp"

namespace {

namespace fs = std::filesystem;
using hikquad::live::CameraHealth;
using hikquad::live::HealthState;
using hikquad::live::Stats;

void setEnv(const char* key, const char* value, int overwrite = 1) {
    ::setenv(key, value, overwrite);
}

struct CamSim {
    std::uint64_t frames = 0;
    std::uint64_t incomplete = 0;
    std::uint64_t reconnects = 0;
    std::uint64_t watchdog_reconnects = 0;
    std::uint64_t incomplete_run = 0;
    std::uint64_t last_transport = 0;
    std::uint64_t last_expected = 0;
    bool open = true;
};

std::vector<CameraHealth> toHealth(const std::array<CamSim, 4>& cams) {
    std::vector<CameraHealth> out;
    for (int i = 0; i < 4; ++i) {
        CameraHealth camera;
        camera.index = i;
        camera.serial = "SN" + std::to_string(i);
        camera.frames = cams[static_cast<std::size_t>(i)].frames;
        camera.incomplete = cams[static_cast<std::size_t>(i)].incomplete;
        camera.reconnects = cams[static_cast<std::size_t>(i)].reconnects;
        camera.watchdog_reconnects = cams[static_cast<std::size_t>(i)].watchdog_reconnects;
        camera.incomplete_run = cams[static_cast<std::size_t>(i)].incomplete_run;
        camera.last_transport = cams[static_cast<std::size_t>(i)].last_transport;
        camera.last_expected = cams[static_cast<std::size_t>(i)].last_expected;
        camera.open = cams[static_cast<std::size_t>(i)].open;
        out.push_back(camera);
    }
    return out;
}

// Freeze a synthetic 4-camera setup at "20 fps" on every channel.
std::array<CamSim, 4> healthyAt(std::int64_t t_s) {
    std::array<CamSim, 4> cams;
    for (CamSim& cam : cams) {
        cam.frames = static_cast<std::uint64_t>(20 * t_s);
    }
    return cams;
}

void feed(Stats& stats, std::int64_t t_s, const std::array<CamSim, 4>& cams) {
    stats.recordCameraHealth(toHealth(cams), t_s * 1'000'000'000LL);
}

std::vector<std::string> split(const std::string& line) {
    std::vector<std::string> cells;
    std::string current;
    for (char c : line) {
        if (c == ',') {
            cells.push_back(current);
            current.clear();
        } else {
            current += c;
        }
    }
    cells.push_back(current);
    return cells;
}

bool containsReason(const Stats& stats, const std::string& needle) {
    for (const std::string& reason : stats.snapshot().health_reasons) {
        if (reason.find(needle) != std::string::npos) {
            return true;
        }
    }
    return false;
}

void testProgression() {
    Stats::Config config;
    config.window = 64;
    Stats stats(config);

    // 10 s of healthy 20 fps on all four channels.
    for (std::int64_t t = 1; t <= 10; ++t) {
        feed(stats, t, healthyAt(t));
    }
    hikquad::live::StatsSnapshot snap = stats.snapshot();
    CHECK(snap.health == HealthState::Healthy);
    CHECK(snap.health_reasons.empty());
    CHECK(snap.cameras.size() == 4);
    CHECK(snap.cameras[0].index == 0);
    CHECK_MSG(snap.cameras[0].fps > 19.0 && snap.cameras[0].fps < 21.0,
              "healthy cam0 fps " + std::to_string(snap.cameras[0].fps));
    CHECK_MSG(snap.cameras[3].frames == 200, "cam3 frames");

    // One channel collapses to 10 fps -> degraded.
    for (std::int64_t t = 11; t <= 18; ++t) {
        auto cams = healthyAt(t);
        cams[0].frames = static_cast<std::uint64_t>(10 * t);
        feed(stats, t, cams);
    }
    snap = stats.snapshot();
    CHECK(snap.health == HealthState::Degraded);
    CHECK_MSG(containsReason(stats, "cam0 fps"), "cam0 fps reason");
    CHECK_MSG(!snap.health_reasons.empty(), "degraded reasons");

    // A second channel collapses -> storm.
    for (std::int64_t t = 19; t <= 26; ++t) {
        auto cams = healthyAt(t);
        cams[0].frames = static_cast<std::uint64_t>(10 * t);
        cams[1].frames = static_cast<std::uint64_t>(10 * t);
        feed(stats, t, cams);
    }
    snap = stats.snapshot();
    CHECK(snap.health == HealthState::Storm);
    CHECK_MSG(containsReason(stats, "2 cameras"), "storm camera count reason");
}

void testIncomplete600s() {
    // 4x1840@20 in the failed 09 run: 600 s, 6200 frames, 8185 incomplete.
    Stats::Config config;
    config.window = 64;
    Stats stats(config);
    for (std::int64_t t = 1; t <= 600; ++t) {
        auto cams = healthyAt(t);
        cams[0].frames = static_cast<std::uint64_t>(103 * t / 10);
        cams[0].incomplete = static_cast<std::uint64_t>(1364 * t / 100);
        feed(stats, t, cams);
    }
    const auto snap = stats.snapshot();
    CHECK(snap.health == HealthState::Degraded);
    CHECK_MSG(containsReason(stats, "incomplete"), "incomplete reason");
    CHECK_MSG(snap.cameras[0].incomplete == 8184, "8185-ish incomplete counter");
}

void testReconnectStorm() {
    Stats::Config config;
    config.window = 64;
    Stats stats(config);
    for (std::int64_t t = 1; t <= 62; ++t) {
        auto cams = healthyAt(t);
        cams[0].reconnects = static_cast<std::uint64_t>(177 * t / 60);
        feed(stats, t, cams);
    }
    const auto snap = stats.snapshot();
    CHECK(snap.health == HealthState::Storm);
    CHECK_MSG(containsReason(stats, "reconnect storm"), "reconnect storm reason");
}

void testPerCameraEdges() {
    Stats::Config config;
    config.window = 64;

    // Frozen cam0 frames: last_complete_age tracks the last frames increase.
    {
        Stats stats(config);
        for (std::int64_t t = 1; t <= 8; ++t) {
            auto cams = healthyAt(t);
            cams[0].frames = 100;
            feed(stats, t, cams);
        }
        const auto snap = stats.snapshot();
        CHECK(snap.health == HealthState::Degraded);
        CHECK_MSG(snap.cameras[0].last_complete_age_ms > 6900.0 &&
                      snap.cameras[0].last_complete_age_ms < 7100.0,
                  "last_complete_age " +
                      std::to_string(snap.cameras[0].last_complete_age_ms));
    }

    // open=false for more than 2 s.
    {
        Stats stats(config);
        for (std::int64_t t = 1; t <= 6; ++t) {
            auto cams = healthyAt(t);
            cams[0].open = t < 3;
            feed(stats, t, cams);
        }
        const auto snap = stats.snapshot();
        CHECK(snap.health == HealthState::Degraded);
        CHECK(snap.cameras[0].open == false);
        CHECK_MSG(containsReason(stats, "open=false"), "open=false reason");
    }

    // Fixed truncation: same transport/expected byte pair for >=3 s.
    {
        Stats stats(config);
        for (std::int64_t t = 1; t <= 5; ++t) {
            auto cams = healthyAt(t);
            cams[0].incomplete_run = 1;
            cams[0].last_transport = 826132;
            cams[0].last_expected = 3385600;
            feed(stats, t, cams);
        }
        const auto snap = stats.snapshot();
        CHECK(snap.health == HealthState::Degraded);
        CHECK_MSG(containsReason(stats, "fixed truncation"), "truncation reason");
        CHECK_MSG(containsReason(stats, "transport=826132"),
                  "truncation transport detail");
    }

    // A changed transport signature must restart the truncation hold.
    {
        Stats stats(config);
        for (std::int64_t t = 1; t <= 4; ++t) {
            auto cams = healthyAt(t);
            cams[0].incomplete_run = 1;
            cams[0].last_transport = 1000 + static_cast<std::uint64_t>(t);
            cams[0].last_expected = 3385600;
            feed(stats, t, cams);
        }
        CHECK(stats.snapshot().health == HealthState::Healthy);
    }
}

void testJsonAndCsvCompatibility() {
    setEnv("HIKQ_STATS_WATCHDOG", "0", 1);
    const fs::path dir =
        fs::temp_directory_path() / ("hikquad_stats_health_" + std::to_string(::getpid()));
    fs::remove_all(dir);
    fs::create_directories(dir);
    const fs::path path = dir / "health.csv";

    Stats::Config config;
    config.window = 64;
    Stats stats(config);
    std::string error;
    CHECK_MSG(stats.openCsv(path.string(), &error), error);
    for (std::int64_t t = 1; t <= 10; ++t) {
        feed(stats, t, healthyAt(t));
    }
    // Wait for at least one 1 s CSV row.
    std::this_thread::sleep_for(std::chrono::milliseconds(2500));
    stats.closeCsv();
    CHECK(!stats.csvOpen());

    const std::string json = stats.snapshotJson();
    CHECK_MSG(json.find("\"cameras\":[{\"index\":0") != std::string::npos,
              "cameras json");
    CHECK_MSG(json.find("\"health\":{\"state\":\"healthy\",\"reasons\":[]") !=
                  std::string::npos,
              "health json");
    CHECK_MSG(json.find("\"last_complete_age_ms\":") != std::string::npos,
              "last_complete_age json");
    // Old keys stay intact.
    CHECK_MSG(json.find("\"fps\":") != std::string::npos, "old fps key");
    CHECK_MSG(json.find("\"camera_fps\":[") != std::string::npos, "old camera_fps key");
    CHECK_MSG(json.find("\"skew_ms\":{") != std::string::npos, "old skew key");
    CHECK_MSG(json.find("\"alerts\":[") != std::string::npos, "old alerts key");
    CHECK_MSG(json.find("\"cam_reconnect_max\":") != std::string::npos,
              "new watchdog threshold key");

    std::ifstream input(path);
    std::vector<std::vector<std::string>> rows;
    std::string line;
    while (std::getline(input, line)) {
        if (!line.empty()) {
            rows.push_back(split(line));
        }
    }
    CHECK_MSG(rows.size() >= 2, "csv header + row");
    CHECK_MSG(rows[0].size() == 50, "csv header columns " +
                                        std::to_string(rows[0].size()));
    const std::string oldPrefix =
        "timestamp,elapsed_s,fps,frames,pairs_ok,pairs_failed,timeouts,dropped,"
        "source_dropped,skew_p50_ms,skew_p95_ms,stitch_p50_ms,stitch_p95_ms,"
        "display_p50_ms,display_p95_ms,e2e_p50_ms,e2e_p95_ms,cam_frames_0,cam_frames_1,"
        "cam_frames_2,cam_frames_3,queue,cpu_temp_c,gpu_temp_c,gpu_load_pct";
    std::string header;
    for (std::size_t i = 0; i < 25; ++i) {
        if (i != 0) {
            header += ',';
        }
        header += rows[0][i];
    }
    CHECK_MSG(header == oldPrefix, header);
    CHECK_MSG(rows[0][25] == "cam0_fps", "first appended column");
    CHECK_MSG(rows[0][49] == "health_state", "last appended column");
    for (std::size_t i = 1; i < rows.size(); ++i) {
        CHECK_MSG(rows[i].size() == 50, "csv row columns at " + std::to_string(i));
        CHECK_MSG(rows[i][49] == "healthy", "csv health_state cell");
    }
    fs::remove_all(dir);
}

void testWatchdogHealthAlert() {
    setEnv("HIKQ_STATS_WATCHDOG", "1", 1);
    setEnv("HIKQ_STATS_TICK_MS", "100", 1);
    setEnv("HIKQ_STATS_STARTUP_GRACE_S", "0", 1);
    setEnv("HIKQ_STATS_CAM_FPS_MIN", "18", 1);
    setEnv("HIKQ_STATS_CAM_FPS_WINDOW_S", "5", 1);
    setEnv("HIKQ_STATS_ALERT_INTERVAL_S", "1", 1);
    Stats::Config config;
    config.window = 64;
    Stats stats(config);

    // Real clock: ~10 fps on cam0 for 3 s, others 20 fps.
    for (int i = 0; i < 30; ++i) {
        std::array<CamSim, 4> cams;
        cams[0].frames = static_cast<std::uint64_t>(i);
        for (int c = 1; c < 4; ++c) {
            cams[static_cast<std::size_t>(c)].frames = static_cast<std::uint64_t>(2 * i);
        }
        stats.recordCameraHealth(toHealth(cams));
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    std::string json;
    while (std::chrono::steady_clock::now() < deadline) {
        json = stats.snapshotJson();
        if (json.find("\"health_degraded\"") != std::string::npos) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    CHECK_MSG(json.find("\"health_degraded\"") != std::string::npos,
              "health_degraded in alerts: " + json);
    CHECK_MSG(stats.snapshot().health == HealthState::Degraded, "snapshot degraded");
}

}  // namespace

void run() {
    setEnv("HIKQ_STATS_WATCHDOG", "0", 1);
    setEnv("HIKQ_STATS_CAM_FPS_MIN", "18", 1);
    setEnv("HIKQ_STATS_INCOMPLETE_PCT", "1", 1);
    setEnv("HIKQ_STATS_CAM_RECONNECT_MAX", "3", 1);
    setEnv("HIKQ_STATS_CAM_RECONNECT_STORM", "9", 1);
    setEnv("HIKQ_STATS_OPEN_FALSE_S", "2", 1);
    setEnv("HIKQ_STATS_TRUNC_HOLD_S", "3", 1);

    testProgression();
    testIncomplete600s();
    testReconnectStorm();
    testPerCameraEdges();
    testJsonAndCsvCompatibility();
    testWatchdogHealthAlert();
}

TEST_MAIN("test_stats_health")
