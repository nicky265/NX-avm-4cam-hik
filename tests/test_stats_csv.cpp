// dir07: per-second CSV — header/columns, continuity, append, rotation.
#include "test_common.hpp"

#include <algorithm>
#include <chrono>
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

std::vector<std::string> split(const std::string& line, char sep) {
    std::vector<std::string> cells;
    std::string current;
    for (char c : line) {
        if (c == sep) {
            cells.push_back(current);
            current.clear();
        } else {
            current += c;
        }
    }
    cells.push_back(current);
    return cells;
}

std::vector<std::vector<std::string>> readCsv(const fs::path& path) {
    std::ifstream input(path);
    std::vector<std::vector<std::string>> rows;
    std::string line;
    while (std::getline(input, line)) {
        if (!line.empty()) {
            rows.push_back(split(line, ','));
        }
    }
    return rows;
}

void pushFrame(hikquad::live::Stats& stats, int sequence) {
    hikquad::live::FrameRecord record;
    record.sequence = static_cast<std::uint64_t>(sequence);
    record.capture_ns = 1'000'000;
    record.sync_ns = 3'000'000;
    record.stitch_begin_ns = 3'000'000;
    record.stitch_end_ns = 13'000'000;
    record.display_begin_ns = 13'000'000;
    record.display_end_ns = 13'500'000;
    record.skew_ms = 6.5;
    record.pair_ok = true;
    stats.recordFrame(record);
    stats.recordCameraFrame(sequence % 4);
}

}  // namespace

void run() {
    using hikquad::live::Stats;

    ::setenv("HIKQ_STATS_WATCHDOG", "0", 1);

    const fs::path dir =
        fs::temp_directory_path() / ("hikquad_stats_csv_" + std::to_string(::getpid()));
    fs::remove_all(dir);
    fs::create_directories(dir);

    // --- plain per-second CSV -------------------------------------------------
    {
        Stats::Config config;
        config.window = 200;
        Stats stats(config);
        const fs::path path = dir / "plain.csv";
        std::string error;
        CHECK_MSG(stats.openCsv(path.string(), &error), error);
        CHECK(stats.csvOpen());

        const auto start = std::chrono::steady_clock::now();
        int sequence = 0;
        while (std::chrono::steady_clock::now() - start < std::chrono::milliseconds(3500)) {
            pushFrame(stats, sequence++);
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
        }
        stats.closeCsv();
        CHECK(!stats.csvOpen());

        const auto rows = readCsv(path);
        CHECK_MSG(rows.size() >= 4, "header + >=3 rows, got " + std::to_string(rows.size()));
        const std::string expectedHeader =
            "timestamp,elapsed_s,fps,frames,pairs_ok,pairs_failed,timeouts,dropped,"
            "source_dropped,skew_p50_ms,skew_p95_ms,stitch_p50_ms,stitch_p95_ms,"
            "display_p50_ms,display_p95_ms,e2e_p50_ms,e2e_p95_ms,cam_frames_0,cam_frames_1,"
            "cam_frames_2,cam_frames_3,queue,cpu_temp_c,gpu_temp_c,gpu_load_pct,"
            "cam0_fps,cam0_incomplete,cam0_timeouts,cam0_reconnects,cam0_open,"
            "cam0_last_complete_age_ms,cam1_fps,cam1_incomplete,cam1_timeouts,"
            "cam1_reconnects,cam1_open,cam1_last_complete_age_ms,cam2_fps,"
            "cam2_incomplete,cam2_timeouts,cam2_reconnects,cam2_open,"
            "cam2_last_complete_age_ms,cam3_fps,cam3_incomplete,cam3_timeouts,"
            "cam3_reconnects,cam3_open,cam3_last_complete_age_ms,health_state";
        CHECK_MSG(rows[0].size() == 50, "header columns");
        std::string header;
        for (std::size_t i = 0; i < rows[0].size(); ++i) {
            if (i != 0) {
                header += ',';
            }
            header += rows[0][i];
        }
        CHECK_MSG(header == expectedHeader, header);
        for (std::size_t i = 1; i < rows.size(); ++i) {
            CHECK_MSG(rows[i].size() == 50, "row columns at " + std::to_string(i));
        }
        // Consecutive elapsed_s values must be ~1 s apart (continuity, no gaps).
        for (std::size_t i = 2; i < rows.size(); ++i) {
            const double previous = std::stod(rows[i - 1][1]);
            const double current = std::stod(rows[i][1]);
            const double delta = current - previous;
            CHECK_MSG(delta > 0.7 && delta < 1.3,
                      "elapsed delta " + std::to_string(delta) + " at row " +
                          std::to_string(i));
        }
        // Append semantics: reopening must not duplicate the header.
        {
            std::string reopen_error;
            CHECK_MSG(stats.openCsv(path.string(), &reopen_error), reopen_error);
            std::this_thread::sleep_for(std::chrono::milliseconds(1200));
            stats.closeCsv();
            const auto appended = readCsv(path);
            CHECK_MSG(appended.size() > rows.size(), "append adds rows");
            int headers = 0;
            for (const auto& row : appended) {
                headers += (!row.empty() && row[0] == "timestamp") ? 1 : 0;
            }
            CHECK_MSG(headers == 1, "single header after append");
        }
    }

    // --- size-based rotation --------------------------------------------------
    {
        ::setenv("HIKQ_STATS_CSV_ROTATE", "size", 1);
        ::setenv("HIKQ_STATS_CSV_MAX_BYTES", "1024", 1);
        const fs::path rotDir = dir / "rotate";
        fs::create_directories(rotDir);
        Stats::Config config;
        config.window = 50;
        Stats stats(config);
        const fs::path path = rotDir / "rot.csv";
        std::string error;
        CHECK_MSG(stats.openCsv(path.string(), &error), error);
        const auto start = std::chrono::steady_clock::now();
        int sequence = 0;
        while (std::chrono::steady_clock::now() - start < std::chrono::milliseconds(8200)) {
            pushFrame(stats, sequence++);
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
        }
        stats.closeCsv();
        int csvFiles = 0;
        for (const auto& entry : fs::directory_iterator(rotDir)) {
            if (entry.path().extension() == ".csv") {
                ++csvFiles;
            }
        }
        CHECK_MSG(csvFiles >= 2, "rotation produced " + std::to_string(csvFiles) + " files");
        CHECK(fs::exists(path));
        ::unsetenv("HIKQ_STATS_CSV_ROTATE");
        ::unsetenv("HIKQ_STATS_CSV_MAX_BYTES");
    }

    fs::remove_all(dir);
}

TEST_MAIN("test_stats_csv")
