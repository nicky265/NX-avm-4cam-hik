#include "test_common.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <string>

#include "hikquad/live/frame_source.hpp"

namespace {
const char* kRoot = HIK_QUAD_SOURCE_DIR;

hikquad::live::FrameSourceConfig sourceConfig() {
    hikquad::live::FrameSourceConfig config;
    config.camera_count = 4;
    return config;
}
}

void run() {
    // Synced PNG + meta.json replay (device timestamps for sync tests).
    {
        hikquad::live::ReplaySourceOptions options;
        options.dir = std::string(kRoot) + "/data/replay/sync1440";
        options.mode = hikquad::live::ReplayMode::Auto;
        options.loop = false;
        options.realtime = false;
        hikquad::live::ReplayFrameSource source(options);
        source.start(sourceConfig());
        CHECK_MSG(source.setCount() == 40, "expected 40 frame_NNN dirs");
        CHECK(source.frameSize() == cv::Size(1440, 1080));
        CHECK(source.cameraCount() == 4);

        hikquad::live::SyncedSet set;
        int sets = 0;
        while (source.waitFrameSet(set, std::chrono::milliseconds(10))) {
            CHECK(set.frames.size() == 4);
            std::int64_t min_ts = INT64_MAX;
            std::int64_t max_ts = INT64_MIN;
            for (const hikquad::live::Frame& frame : set.frames) {
                CHECK(frame.raw.size() == cv::Size(1440, 1080));
                CHECK(frame.raw.type() == CV_8UC3);
                CHECK(frame.complete);
                CHECK(frame.device_ts_ns > 0);
                CHECK(frame.host_time_ns > 0);
                min_ts = std::min(min_ts, frame.device_ts_ns);
                max_ts = std::max(max_ts, frame.device_ts_ns);
            }
            CHECK(max_ts >= min_ts);
            ++sets;
        }
        CHECK_MSG(sets == 40, "read " + std::to_string(sets) + " sets");
        CHECK(source.exhausted());
        CHECK(!source.waitFrameSet(set, std::chrono::milliseconds(1)));
        source.stop();
    }

    // Four full-resolution MP4 files (looks at camN/cam0.mp4).
    {
        hikquad::live::ReplaySourceOptions options;
        options.dir = std::string(kRoot) + "/data/replay/fullres";
        options.mode = hikquad::live::ReplayMode::Videos;
        options.loop = false;
        options.realtime = false;
        hikquad::live::ReplayFrameSource source(options);
        source.start(sourceConfig());
        CHECK(source.frameSize() == cv::Size(3072, 2048));
        hikquad::live::SyncedSet set;
        CHECK(source.waitFrameSet(set, std::chrono::milliseconds(500)));
        CHECK(set.frames.size() == 4);
        for (const hikquad::live::Frame& frame : set.frames) {
            CHECK(frame.raw.size() == cv::Size(3072, 2048));
            CHECK(frame.format == hikquad::live::PixelFormat::BGR8);
            CHECK(frame.device_ts_ns < 0);
        }
        // The group must look synchronized: one shared host arrival time.
        const std::int64_t first = set.frames[0].host_rx_ns;
        for (const hikquad::live::Frame& frame : set.frames) {
            CHECK(frame.host_rx_ns == first);
        }
        source.stop();
    }
}

TEST_MAIN("test_replay_source")
