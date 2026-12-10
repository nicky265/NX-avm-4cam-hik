// CameraFrameSource: persistent per-camera capture threads (dir01).
//
// Replaces the P1 "one blocking captureOnce() per set" driver. Each camera owns
// one persistent thread and one MVS handle; frames are copied once (stride
// aware) into a per-camera FramePool slot, the SDK information buffer is
// released immediately, and the frame is published to a depth-4 latest-wins
// ring. waitFrameSet() never touches the SDK: it waits on a condition variable
// and returns the newest complete set, pairing each camera's ring entry by
// nearest exposure midpoint.
//
// Design notes: docs/DESIGN_01_CAPTURE_SYNC.md.
#include "hikquad/live/frame_source.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <iomanip>
#include <memory>
#include <mutex>
#include <opencv2/imgproc.hpp>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "hikquad/camera.hpp"
#include "camera_source_diagnostics.hpp"
#include "capture_time.hpp"
#include "capture_watchdog.hpp"
#include "hikquad/live/auto_exposure.hpp"
#include "hikquad/live/config.hpp"
#include "hikquad/live/frame.hpp"
#include "hikquad/log.hpp"

namespace hikquad::live {
namespace {

using Clock = std::chrono::steady_clock;
using hikquad::RawGrabStatus;

/// Per-camera latest-wins ring. Depth 4 is enough to absorb one late camera
/// without building latency; the pool has 2 spare slots for the consumer.
constexpr std::size_t kRingDepth = 4;
constexpr std::size_t kPoolSlots = kRingDepth + 2;
/// Live capture grab timeout: short enough that a stalled camera does not block
/// its thread for seconds, long enough for 3072x2048@20 (50 ms period + jitter).
/// Consecutive grab timeouts before the channel is considered disconnected.
constexpr int kTimeoutReconnectThreshold = 100;

std::chrono::milliseconds growBackoff(std::chrono::milliseconds current) {
    const auto doubled = current * 2;
    return std::min(doubled, std::chrono::milliseconds(5000));
}

PixelFormat toLivePixelFormat(const std::string& name) {
    if (name == "BayerRG8") return PixelFormat::BayerRG8;
    if (name == "BayerGR8") return PixelFormat::BayerGR8;
    if (name == "BayerGB8") return PixelFormat::BayerGB8;
    if (name == "BayerBG8") return PixelFormat::BayerBG8;
    if (name == "Mono8") return PixelFormat::Mono8;
    if (name == "BGR8") return PixelFormat::BGR8;
    if (name == "RGB8") return PixelFormat::RGB8;
    return PixelFormat::Unknown;
}

/// Optional per-camera software-trigger delays, e.g.
/// HIKQ_SOFT_TRIGGER_DELAY_US="0,0,0,0". Ignored in free-run mode.
double triggerDelayForCamera(int index) {
    const char* text = std::getenv("HIKQ_SOFT_TRIGGER_DELAY_US");
    if (text == nullptr || *text == '\0') {
        return 0.0;
    }
    std::stringstream stream(text);
    std::string item;
    double value = 0.0;
    int current = 0;
    while (std::getline(stream, item, ',')) {
        try {
            const double parsed = std::stod(item);
            if (current == index) {
                value = std::max(0.0, parsed);
                break;
            }
        } catch (const std::exception&) {
            return 0.0;
        }
        ++current;
    }
    return value;
}

/// Diagnostic A/B switch for the 09 investigation: HIKQ_LIVE_GRAB_MODE=bgr makes
/// the capture thread use Camera::grab() (Bayer->BGR, like hik_quad_capture)
/// instead of the production zero-copy grabRaw() path. The ring slot then holds
/// a BGR->gray copy; it is a diagnostic-only extra copy, never the default.
bool bgrGrabMode() {
    static const bool enabled = [] {
        const char* text = std::getenv("HIKQ_LIVE_GRAB_MODE");
        return text != nullptr && std::string(text) == "bgr";
    }();
    return enabled;
}

/// HIKQ_LIVE_WATCHDOG=0 keeps counting incomplete frames but never soft
/// reconnects, so an A/B can show whether the reconnect itself amplifies the
/// truncation (09 P0-B).
bool watchdogSoftReconnectEnabled() {
    static const bool enabled = [] {
        const char* text = std::getenv("HIKQ_LIVE_WATCHDOG");
        return text == nullptr || std::string(text) != "0";
    }();
    return enabled;
}

hikquad::CameraConfig makeCameraConfig(const CameraLiveConfig& live, int index,
                                       const std::string& serial) {
    hikquad::CameraConfig config;
    config.index = index;
    config.role = "cam" + std::to_string(index);
    config.serial = serial;
    config.width = live.width;
    config.height = live.height;
    config.offset_x = live.offset_x;
    config.offset_y = live.offset_y;
    config.pixel_format = live.pixel_format.empty() ? "BayerRG8" : live.pixel_format;
    config.adc_bit_depth = live.adc_bits;
    config.keep_raw = false;  // the live path uses grabRaw(), no BGR conversion
    config.frame_rate_enable = true;
    config.frame_rate = live.fps > 0.0 ? live.fps : 20.0;
    config.exposure_auto = "Off";
    config.exposure_us = live.exposure_us;
    config.gain_auto = "Off";
    config.gain_db = live.gain_db;
    config.white_balance_auto = "Off";  // AWB locked; ratios from the config remain
    config.trigger_mode = live.software_trigger ? "On" : "Off";
    config.trigger_source = "Software";
    config.trigger_activation = "RisingEdge";
    config.trigger_delay_us = live.software_trigger ? triggerDelayForCamera(index) : 0.0;
    config.image_node_num = live.image_node_num;
    config.grab_strategy = live.grab_strategy;
    config.grab_timeout_ms = live.grab_timeout_ms;
    // The raw path never retries (the capture thread must not block). The BGR
    // diagnostic mode mirrors hik_quad_capture (3 retries) so the A/B isolates
    // the grab path rather than the retry policy.
    config.incomplete_frame_retries = bgrGrabMode() ? 3 : 0;
    config.usb_transfer_ways = live.usb_transfer_ways;
    config.usb_transfer_size = live.usb_transfer_size;
    HIKQUAD_LOG(Info) << "live camera cfg cam" << index << ": node=" << config.image_node_num
                      << " strategy=" << config.grab_strategy
                      << " timeout_ms=" << config.grab_timeout_ms
                      << " ways=" << config.usb_transfer_ways
                      << " transfer=" << config.usb_transfer_size;
    return config;
}

}  // namespace

namespace {
/// Type-erased access to capture diagnostics without naming the private nested
/// Impl from free functions (the public header is frozen).
struct DiagnosticsSink {
    virtual ~DiagnosticsSink() = default;
    virtual bool snapshot(std::vector<capture::ChannelDiagnostics>* out) = 0;
};
}  // namespace

struct CameraFrameSource::Impl : DiagnosticsSink {
    struct Channel {
        int index = 0;
        std::string serial;
        hikquad::CameraConfig camera_config;
        hikquad::Camera camera;
        std::unique_ptr<FramePool> pool;
        std::deque<Frame> history;  ///< depth kRingDepth, newest at the back
        capture::TimestampMapper mapper;
        capture::IncompleteWatchdog watchdog;
        double tick_hz = 0.0;

        std::uint64_t published = 0;
        std::uint64_t last_returned_sequence = 0;
        std::uint64_t frames = 0;
        std::uint64_t incomplete = 0;
        std::uint64_t timeouts = 0;
        std::uint64_t grab_errors = 0;
        std::uint64_t reconnects = 0;
        std::uint64_t watchdog_reconnects = 0;
        std::uint64_t incomplete_run = 0;
        std::uint64_t last_transport = 0;
        std::uint64_t last_expected = 0;
        std::string last_error;
        bool open = false;
        bool failed = false;
        bool opened_once = false;
        bool fuse_reported = false;
        std::thread thread;

        [[nodiscard]] bool hasNewFrameLocked() const {
            return !history.empty() && history.back().sequence > last_returned_sequence;
        }
    };

    CameraLiveConfig config;
    FrameSourceConfig source_config;
    int count = 0;
    cv::Size size{0, 0};
    std::vector<std::unique_ptr<Channel>> channels;

    mutable std::mutex mutex;
    std::condition_variable frame_ready;
    std::atomic<bool> stop{false};
    bool running = false;
    std::uint64_t set_index = 0;
    std::string label;

    // ---------------------------------------------------------------------
    // Global master/slave software AE (auto_exposure{}). The control thread
    // measures the master camera once per update_interval_ms and writes the
    // same exposure/gain to every camera; see src/live/auto_exposure.cpp.
    // ---------------------------------------------------------------------
    AutoExposureConfig ae_config;
    AutoExposureController ae;
    bool ae_enabled = false;     ///< enabled in config AND probe succeeded
    std::thread ae_thread;
    std::mutex ae_mutex;
    std::condition_variable ae_cv;
    std::atomic<bool> ae_stop{false};
    std::uint64_t ae_ticks = 0;
    std::uint64_t ae_writes = 0;
    std::uint64_t ae_skips = 0;
    std::uint64_t ae_consecutive_failures = 0;
    std::uint64_t ae_last_sequence = 0;
    std::uint64_t ae_published_last = 0;
    double ae_last_write_ms = 0.0;
    bool ae_logged_asleep = false;
    bool ae_logged_locked = false;
    // Previous frames for the motion scalar (same 1/8 gray MAD as
    // stitch.adaptive_feather via MotionFeatherGate::frameDifference).
    std::vector<cv::Mat> ae_prev_motion_raw;
    double ae_last_motion = 0.0;
    // AE's own exposure step changes frame brightness, which looks like motion
    // to the frame-difference metric. Ignore the scalar for the first few ticks
    // after an apply so the controller never mistakes its own actuation for a
    // moving rack (the inverse -- a real rack moving during those 3 ticks -- is
    // harmless: the cap is already at its lowest, and PI keeps it there).
    static constexpr int kMotionEpisodeTicks = 3;
    int ae_motion_skip_ticks = 0;
    double ae_last_fps = 0.0;
    std::chrono::steady_clock::time_point ae_started{};
    std::chrono::steady_clock::time_point ae_frames_time{};
    std::unique_ptr<std::ofstream> ae_csv;

    // Optional software-trigger barrier (default off): all capture threads meet,
    // the last one triggers every camera, then all grab. TriggerDelay values are
    // applied per camera by the SDK after TriggerSoftware.
    std::mutex trigger_mutex;
    std::condition_variable trigger_ready;
    std::uint64_t trigger_round = 0;
    int trigger_waiting = 0;
    // Optional software-trigger metronome: only used when software_trigger is
    // enabled and fps > 0. Empty on first round so the first trigger is
    // immediate; the last thread to arrive paces subsequent rounds.
    std::chrono::steady_clock::time_point next_trigger_deadline{};

    bool softwareTriggerEnabled() const { return config.software_trigger; }

    /// One trigger round per 1/fps when fps > 0; 0 disables pacing (free-run of
    /// the trigger rounds, the pre-metronome behaviour).
    std::chrono::nanoseconds triggerPeriod() const {
        if (config.fps > 0.0) {
            const double period_ms = 1000.0 / config.fps;
            return std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::duration<double, std::milli>(period_ms));
        }
        return std::chrono::nanoseconds(0);
    }

    void waitForTriggerRound() {
        std::unique_lock<std::mutex> lock(trigger_mutex);
        const std::uint64_t round = trigger_round;
        ++trigger_waiting;
        if (trigger_waiting >= count) {
            trigger_waiting = 0;
            // Metronome lives on the "last stick" path: the other threads wait
            // on the condition variable while this thread paces the next round.
            const auto period = triggerPeriod();
            if (period.count() > 0) {
                const auto now = std::chrono::steady_clock::now();
                if (next_trigger_deadline == std::chrono::steady_clock::time_point{}) {
                    next_trigger_deadline = now;  // first round fires immediately
                }
                auto scheduled = next_trigger_deadline;
                if (scheduled < now) {
                    scheduled = now;  // a stalled round must not cause a burst
                }
                if (trigger_ready.wait_until(lock, scheduled, [&] { return stop.load(); })) {
                    return;  // stop() requested while waiting for the beat
                }
                next_trigger_deadline = scheduled + period;
            }
            for (auto& channel : channels) {
                if (channel->open) {
                    channel->camera.triggerSoftware();
                }
            }
            ++trigger_round;
            trigger_ready.notify_all();
            return;
        }
        // Best effort: a reconnecting camera must not stall the others forever.
        trigger_ready.wait_for(lock, std::chrono::milliseconds(200),
                               [&] { return trigger_round != round || stop.load(); });
        trigger_waiting = std::max(0, trigger_waiting - (trigger_round == round ? 1 : 0));
    }

    /// Sticky starvation (4x3072) clears on stop()/start(): close first, back
    /// off in an interruptible wait, then let the loop reopen the channel. The
    /// backoff ladder is reset by the next complete frame.
    void watchdogReconnect(Channel& channel, const capture::WatchdogDecision& decision) {
        const int backoff_ms = channel.watchdog.backoffMs();
        {
            std::lock_guard<std::mutex> lock(mutex);
            ++channel.watchdog_reconnects;
            channel.failed = true;
            channel.history.clear();  // never replay pre-reconnect frames
        }
        HIKQUAD_LOG(Warn) << "cam" << channel.index << " (" << channel.serial
                          << ") incomplete watchdog: " << (decision.reason ? decision.reason : "")
                          << "; incomplete=" << channel.incomplete
                          << " run=" << decision.incomplete_run
                          << " transport=" << decision.last_transport << "/"
                          << decision.last_expected
                          << " lost_packets=" << decision.last_lost_packets
                          << " without_complete=" << decision.ms_without_complete << " ms"
                          << " reconnects=" << channel.reconnects
                          << " watchdog_reconnects=" << channel.watchdog_reconnects
                          << "; soft reconnect in " << backoff_ms << " ms";
        channel.watchdog.noteReconnect();
        closeChannel(channel);  // clears the sticky device state immediately
        {
            std::unique_lock<std::mutex> lock(mutex);
            frame_ready.wait_for(lock, std::chrono::milliseconds(backoff_ms),
                                 [&] { return stop.load(); });
        }
    }

    void startChannel(Channel& channel) {
        channel.camera.start();
        channel.tick_hz = channel.camera.deviceTickFrequency();
        channel.mapper.reset(channel.tick_hz);
        channel.open = true;
        channel.failed = false;
        channel.watchdog.noteOpen(monotonicNowNs());
        if (channel.opened_once) {
            ++channel.reconnects;
            channel.last_error.clear();
        }
        channel.opened_once = true;
        HIKQUAD_LOG(Info) << "capture thread cam" << channel.index << " (" << channel.serial
                          << ") opened; device tick hz=" << channel.tick_hz
                          << (channel.tick_hz > 0.0 ? " (SDK)" : " (regression fallback)");
    }

    void openChannel(Channel& channel, bool start_now = true) {
        channel.camera.open(channel.camera_config);
        channel.open = true;
        if (!start_now) {
            return;
        }
        startChannel(channel);
    }

    void closeChannel(Channel& channel) {
        if (channel.open) {
            channel.camera.stop();
            channel.camera.close();
            channel.open = false;
        }
    }

    bool popOldestLocked(Channel& channel) {
        if (channel.history.empty()) {
            return false;
        }
        channel.history.pop_front();
        return true;
    }

    void publish(Channel& channel, Frame frame) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            channel.history.push_back(std::move(frame));
            ++channel.published;
            ++channel.frames;
            while (channel.history.size() > kRingDepth) {
                channel.history.pop_front();
            }
        }
        frame_ready.notify_all();
    }

    void runChannel(Channel& channel) {
        auto backoff = std::chrono::milliseconds(200);
        int consecutive_timeouts = 0;
        while (!stop.load()) {
            try {
                if (!channel.open) {
                    openChannel(channel);
                    backoff = std::chrono::milliseconds(200);
                    consecutive_timeouts = 0;
                }

                if (softwareTriggerEnabled()) {
                    waitForTriggerRound();
                    if (stop.load()) {
                        break;
                    }
                }

                // Never hold a pool slot the consumer needs: if all slots are
                // busy, drop the oldest ring entry (latest wins) and retry.
                std::shared_ptr<FrameBuffer> slot;
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    if (channel.pool->freeCount() == 0) {
                        popOldestLocked(channel);
                    }
                }
                slot = channel.pool->acquire();
                if (!slot) {
                    // The consumer is briefly holding every slot (large replay
                    // sets); wait without touching the main loop.
                    std::unique_lock<std::mutex> lock(mutex);
                    frame_ready.wait_for(lock, std::chrono::milliseconds(5),
                                         [&] { return stop.load(); });
                    continue;
                }

                hikquad::Frame legacy;
                // HIKQ_LIVE_GRAB_MODE=bgr: capture-side A/B. Camera::grab() converts
                // Bayer->BGR inside the SDK and retries incomplete frames exactly like
                // hik_quad_capture; the ring slot then gets one BGR->gray copy.
                std::int64_t host_rx_ns = 0;
                RawGrabStatus status = RawGrabStatus::NoData;
                if (bgrGrabMode()) {
                    const bool grabbed =
                        channel.camera.grab(legacy, channel.camera_config.grab_timeout_ms);
                    host_rx_ns = monotonicNowNs();
                    status = grabbed ? RawGrabStatus::Ok : RawGrabStatus::NoData;
                    if (grabbed) {
                        if (legacy.bgr.channels() == 3) {
                            cv::cvtColor(legacy.bgr, slot->image, cv::COLOR_BGR2GRAY);
                        } else if (legacy.bgr.channels() == 1) {
                            legacy.bgr.copyTo(slot->image);
                        } else {
                            throw std::runtime_error("BGR grab returned an unexpected channel count");
                        }
                    }
                } else {
                    status = channel.camera.grabRaw(legacy, slot->image,
                                                    channel.camera_config.grab_timeout_ms);
                    host_rx_ns = monotonicNowNs();
                }

                if (status == RawGrabStatus::Incomplete) {
                    const capture::WatchdogDecision decision = channel.watchdog.onIncomplete(
                        host_rx_ns, legacy.transport_size, legacy.expected_size,
                        legacy.lost_packets);
                    {
                        std::lock_guard<std::mutex> lock(mutex);
                        ++channel.incomplete;
                        channel.incomplete_run = decision.incomplete_run;
                        channel.last_transport = decision.last_transport;
                        channel.last_expected = decision.last_expected;
                    }
                    HIKQUAD_LOG(Warn) << "cam" << channel.index << " dropped an incomplete frame"
                                      << " (total=" << channel.incomplete
                                      << " run=" << decision.incomplete_run
                                      << " transport=" << decision.last_transport
                                      << "/" << decision.last_expected << ")";
                    if (decision.reconnect) {
                        watchdogReconnect(channel, decision);
                        consecutive_timeouts = 0;
                    } else if (channel.watchdog.fused() && !channel.fuse_reported) {
                        // 5 reconnects in a row produced no complete frame: stop
                        // hammering the link (each reopen also resets the USB
                        // device) and surface the condition (09 section P0-B).
                        channel.fuse_reported = true;
                        HIKQUAD_LOG(Error)
                            << "cam" << channel.index << " (" << channel.serial
                            << ") reconnect fuse open after "
                            << channel.watchdog.consecutiveFailures()
                            << " reconnects without a complete frame; staying open and counting"
                            << " (a USB re-enumeration is likely required)";
                    }
                    continue;  // truncated frames are never published
                }
                if (status == RawGrabStatus::NoData) {
                    ++consecutive_timeouts;
                    {
                        std::lock_guard<std::mutex> lock(mutex);
                        ++channel.timeouts;
                    }
                    if (consecutive_timeouts % 20 == 1) {
                        HIKQUAD_LOG(Warn) << "cam" << channel.index << " grab timeout ("
                                          << consecutive_timeouts << " consecutive, "
                                          << channel.camera_config.grab_timeout_ms << " ms each)";
                    }
                    const capture::WatchdogDecision idle =
                        channel.watchdog.onIdle(host_rx_ns);
                    if (idle.reconnect) {
                        watchdogReconnect(channel, idle);
                        consecutive_timeouts = 0;
                        continue;
                    }
                    if (consecutive_timeouts >= kTimeoutReconnectThreshold) {
                        throw std::runtime_error("device stopped delivering frames (no data for " +
                                                 std::to_string(consecutive_timeouts * channel.camera_config.grab_timeout_ms /
                                                                1000) +
                                                 " s)");
                    }
                    continue;
                }
                consecutive_timeouts = 0;

                const auto estimate = channel.mapper.addSample(
                    legacy.device_timestamp_ticks, channel.tick_hz, host_rx_ns,
                    legacy.exposure_us);

                Frame frame;
                frame.camera_index = channel.index;
                frame.serial = channel.serial;
                frame.sequence = legacy.sequence;
                frame.width = legacy.width;
                frame.height = legacy.height;
                frame.format = toLivePixelFormat(legacy.source_pixel_format);
                frame.raw = slot->image;  // aliases the pool slot, no clone
                frame.buffer = std::move(slot);
                frame.device_ts_ticks = legacy.device_timestamp_ticks;
                frame.device_tick_hz =
                    estimate.device_tick_hz > 0.0 ? estimate.device_tick_hz : channel.tick_hz;
                frame.device_ts_ns = estimate.device_ts_ns;
                frame.host_rx_ns = host_rx_ns;
                frame.host_time_ns = systemNowNs();
                frame.exposure_us = legacy.exposure_us;
                frame.gain_db = legacy.gain_db;
                frame.frame_number = legacy.sequence;
                frame.complete = true;
                frame.lost_packets = legacy.lost_packets;
                frame.transport_size = legacy.transport_size;
                frame.expected_size = legacy.expected_size;

                if (frame.device_ts_ns <= 0 &&
                    frame.device_ts_ticks == 0) {
                    // No device stamp at all: sync falls back to host_rx_ns.
                    frame.device_ts_ns = -1;
                }
                channel.watchdog.onComplete(host_rx_ns);
                channel.fuse_reported = false;
                publish(channel, std::move(frame));
            } catch (const std::exception& error) {
                const std::string message = error.what();
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    channel.last_error = message;
                    channel.failed = true;
                    channel.history.clear();  // reconnect must not replay old frames
                    ++channel.grab_errors;
                }
                closeChannel(channel);
                HIKQUAD_LOG(Error) << "cam" << channel.index << " (" << channel.serial
                                   << ") capture error: " << message << "; reconnecting in "
                                   << backoff.count() << " ms";
                {
                    std::unique_lock<std::mutex> lock(mutex);
                    frame_ready.wait_for(lock, backoff, [&] { return stop.load(); });
                }
                backoff = growBackoff(backoff);
            }
        }
        closeChannel(channel);
        channel.open = false;
    }

    void configure(const CameraLiveConfig& live, const FrameSourceConfig& source) {
        config = live;
        ae = AutoExposureController(ae_config);
        source_config = source;
        count = source.camera_count;
        if (count <= 0) {
            count = live.count > 0 ? live.count : 4;
        }
        count = std::clamp(count, 1, 8);
        channels.clear();
        for (int i = 0; i < count; ++i) {
            auto channel = std::make_unique<Channel>();
            channel->index = i;
            channel->serial = i < static_cast<int>(config.serials.size()) ? config.serials[i]
                                                                          : std::string();
            channel->camera_config = makeCameraConfig(config, i, channel->serial);
            channels.push_back(std::move(channel));
        }
    }

    std::int64_t medianTargetLocked() {
        std::vector<std::int64_t> mids;
        mids.reserve(channels.size());
        for (const auto& channel : channels) {
            mids.push_back(channel->history.back().exposureMidNs());
        }
        return capture::medianMidpoint(std::move(mids));
    }

    bool ringsReadyLocked() const {
        for (const auto& channel : channels) {
            if (!channel->hasNewFrameLocked()) {
                return false;
            }
        }
        return true;
    }

    void buildSetLocked(SyncedSet& out) {
        out = SyncedSet{};
        out.index = ++set_index;
        out.target_ns = medianTargetLocked();
        out.frames.clear();
        out.frames.reserve(channels.size());

        std::vector<capture::PairCandidate> ring;
        std::int64_t min_mid = 0;
        std::int64_t max_mid = 0;
        for (auto& channel : channels) {
            ring.clear();
            ring.reserve(channel->history.size());
            for (std::size_t i = 0; i < channel->history.size(); ++i) {
                const Frame& candidate = channel->history[i];
                ring.push_back(capture::PairCandidate{candidate.exposureMidNs(), candidate.sequence,
                                                      i});
            }
            std::size_t selected =
                capture::selectNearest(ring, out.target_ns, channel->last_returned_sequence);
            if (selected == ring.size()) {
                // Defensive: readiness guaranteed a fresh frame. Use the newest.
                selected = ring.size() - 1;
            }
            Frame frame = channel->history[selected];
            channel->last_returned_sequence = frame.sequence;
            if (out.frames.empty()) {
                min_mid = max_mid = frame.exposureMidNs();
            } else {
                min_mid = std::min(min_mid, frame.exposureMidNs());
                max_mid = std::max(max_mid, frame.exposureMidNs());
            }
            out.frames.push_back(std::move(frame));
        }
        out.skew_ms = static_cast<double>(max_mid - min_mid) / 1.0e6;
        out.pair_ok = false;
        out.stale = false;
        out.drop_reason.clear();
    }

    int aeMasterIndex() const {
        if (channels.empty()) {
            return -1;
        }
        return std::clamp(ae_config.master_index, 0, static_cast<int>(channels.size()) - 1);
    }

    static bool aeFrameStale(const Frame& frame, double stale_ms) {
        if (!frame.complete || frame.raw.empty() || frame.host_time_ns <= 0) {
            return true;
        }
        const std::int64_t age_ns = systemNowNs() - frame.host_time_ns;
        return age_ns < 0 || age_ns > static_cast<std::int64_t>(stale_ms * 1.0e6);
    }

    /// Verify once, with the streams already running, that this camera accepts
    /// an ExposureTime/Gain write while streaming. Without this the first AE
    /// update would be the experiment; a MV_E_GC_ACCESS rejection here is the
    /// signal that runtime AE is impossible and the run must stop cleanly.
    bool probeAeWritable() {
        const int index = aeMasterIndex();
        if (index < 0) {
            return false;
        }
        hikquad::Camera& camera = channels[static_cast<std::size_t>(index)]->camera;
        double exposure = 0.0;
        double gain = 0.0;
        if (!camera.readExposureTime(&exposure) || !camera.readGain(&gain)) {
            HIKQUAD_LOG(Error) << "AE: cannot read master ExposureTime/Gain; AE disabled";
            return false;
        }
        const double probe_exposure =
            std::clamp(exposure, ae_config.exposure_min_us, ae_config.exposure_max_us);
        if (!camera.setExposureTime(probe_exposure)) {
            HIKQUAD_LOG(Error)
                << "AE: camera rejected a runtime ExposureTime write while streaming."
                << " MV_E_GC_ACCESS means the GenICam node is not writable in this state.";
            return false;
        }
        double readback = 0.0;
        if (!camera.readExposureTime(&readback) || std::fabs(readback - probe_exposure) > 1.0) {
            HIKQUAD_LOG(Error) << "AE: ExposureTime readback mismatch after write (asked "
                               << probe_exposure << " us, read " << readback
                               << " us); AE disabled";
            return false;
        }
        if (!camera.setGain(gain)) {
            HIKQUAD_LOG(Error)
                << "AE: camera rejected a runtime Gain write while streaming; AE disabled";
            return false;
        }
        HIKQUAD_LOG(Info) << "AE: runtime exposure/gain writes accepted while streaming ("
                          << probe_exposure << " us / " << gain << " dB); master=cam" << index;
        return true;
    }

    void startAeThread() {
        ae_enabled = true;
        if (ae_config.mode == "oneshot" && ae_config.motion_aware) {
            HIKQUAD_LOG(Warn)
                << "AE: auto_exposure.motion_aware is ignored in oneshot mode"
                << " (the exposure/gain pair is frozen after the first lock)";
            ae_config.motion_aware = false;
        }
        ae_stop.store(false);
        ae_ticks = 0;
        ae_writes = 0;
        ae_skips = 0;
        ae_consecutive_failures = 0;
        ae_last_sequence = 0;
        ae_last_write_ms = 0.0;
        ae_last_fps = 0.0;
        ae_started = Clock::now();
        ae_frames_time = ae_started;
        {
            std::lock_guard<std::mutex> lock(mutex);
            ae_published_last = 0;
        }

        // Seed the controller from what the device actually holds, so the first
        // decision is a correction from reality (the config exposure), not from
        // an arbitrary state.
        double exposure = config.exposure_us;
        double gain = config.gain_db;
        const int index = aeMasterIndex();
        if (index >= 0) {
            channels[static_cast<std::size_t>(index)]->camera.readExposureTime(&exposure);
            channels[static_cast<std::size_t>(index)]->camera.readGain(&gain);
        }
        const double offset = aeOffsetDb(static_cast<std::size_t>(std::max(0, index)));
        ae = AutoExposureController(ae_config);
        ae.reset(exposure, gain - offset);

        openAeCsv();
        ae_thread = std::thread([impl = this] { impl->aeLoop(); });
        HIKQUAD_LOG(Info) << "AE: master/slave enabled; master=cam" << index
                          << " target_luma=" << ae_config.target_luma
                          << " interval=" << ae_config.update_interval_ms << " ms kp="
                          << ae_config.kp << " ki=" << ae_config.ki << " exposure=["
                          << ae_config.exposure_min_us << "," << ae_config.exposure_max_us
                          << "] us gain=[" << ae_config.gain_min_db << ","
                          << ae_config.gain_max_db << "] dB";
    }

    void openAeCsv() {
        ae_csv.reset();
        if (ae_config.csv_path.empty()) {
            return;
        }
        auto stream = std::make_unique<std::ofstream>(ae_config.csv_path,
                                                      std::ios::out | std::ios::trunc);
        if (!stream->is_open()) {
            HIKQUAD_LOG(Warn) << "AE: cannot open csv " << ae_config.csv_path
                              << "; continuing without it";
            return;
        }
        *stream << "t_s,set,p50,mean,sat_fraction,expo_us,gain_db,ev,applied,write_ms,"
                << "fps,cam0_mean,cam1_mean,cam2_mean,cam3_mean\n";
        stream->flush();
        ae_csv = std::move(stream);
        HIKQUAD_LOG(Info) << "AE: writing " << ae_config.csv_path;
    }

    void stopAeThread() {
        if (!ae_thread.joinable()) {
            if (ae_csv) {
                ae_csv.reset();
            }
            return;
        }
        ae_stop.store(true);
        ae_cv.notify_all();
        ae_thread.join();
        if (ae_csv) {
            ae_csv->flush();
            ae_csv.reset();
        }
    }

    void aeLoop() {
        const auto period =
            std::chrono::milliseconds(std::max(100, ae_config.update_interval_ms));
        auto next = Clock::now() + period;
        while (!ae_stop.load()) {
            {
                std::unique_lock<std::mutex> lock(ae_mutex);
                if (ae_cv.wait_until(lock, next, [&] { return ae_stop.load(); })) {
                    break;
                }
            }
            if (ae_stop.load()) {
                break;
            }
            aeTick();
            next += period;
            const auto now = Clock::now();
            if (next < now) {
                next = now + period;  // a slow tick must not trigger a burst
            }
        }
    }

    double aeOffsetDb(std::size_t index) const {
        return index < ae_config.per_camera_offset_db.size()
                   ? ae_config.per_camera_offset_db[index]
                   : 0.0;
    }

    /// Write one exposure/gain pair to every camera, read it back, and report
    /// the write duration. Returns false when the device rejected a write.
    bool applyAeToAll(double exposure_us, double gain_db, double* write_ms,
                      double* master_exposure, double* master_gain) {
        const auto begin = Clock::now();
        bool ok = true;
        std::vector<double> requested_exposure(channels.size(), exposure_us);
        std::vector<double> requested_gain(channels.size(), gain_db);
        for (std::size_t i = 0; i < channels.size(); ++i) {
            requested_gain[i] = gain_db + aeOffsetDb(i);
            hikquad::Camera& camera = channels[i]->camera;
            if (!camera.setExposureTime(exposure_us) || !camera.setGain(requested_gain[i])) {
                ok = false;
            }
        }
        // Read back: the camera may clamp to its own min/max, and that is the
        // real four-way state the next update starts from.
        for (std::size_t i = 0; i < channels.size(); ++i) {
            double exposure = 0.0;
            double gain = 0.0;
            const bool read_ok = channels[i]->camera.readExposureTime(&exposure) &&
                                 channels[i]->camera.readGain(&gain);
            if (!read_ok) {
                ok = false;
                continue;
            }
            const double expo_tolerance = std::max(100.0, 0.02 * requested_exposure[i]);
            if (std::fabs(exposure - requested_exposure[i]) > expo_tolerance ||
                std::fabs(gain - requested_gain[i]) > 0.15) {
                HIKQUAD_LOG(Warn) << "AE: cam" << i << " readback differs (asked "
                                  << requested_exposure[i] << "us/" << requested_gain[i]
                                  << "dB, read " << exposure << "us/" << gain << "dB)";
            }
            if (static_cast<int>(i) == aeMasterIndex()) {
                *master_exposure = exposure;
                *master_gain = gain;
            }
            // Keep reconnect opens on the current global level instead of the
            // startup config value.
            std::lock_guard<std::mutex> lock(mutex);
            channels[i]->camera_config.exposure_us = exposure;
            channels[i]->camera_config.gain_db = gain;
        }
        *write_ms = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
        return ok;
    }

    void logAeCsv(double t_s, std::uint64_t set_index_value, const LumaStats& stats,
                  double exposure_us, double gain_db, double ev, bool applied, double write_ms,
                  double fps, const std::vector<double>& means) {
        if (!ae_csv) {
            return;
        }
        (*ae_csv) << std::fixed << std::setprecision(4) << t_s << ',' << set_index_value << ','
                  << stats.p50 << ',' << stats.mean << ',' << stats.p99_sat << ',' << exposure_us
                  << ',' << gain_db << ',' << ev << ',' << (applied ? 1 : 0) << ',' << write_ms
                  << ',' << fps;
        for (std::size_t i = 0; i < means.size(); ++i) {
            (*ae_csv) << ',' << means[i];
        }
        (*ae_csv) << '\n';
        ae_csv->flush();
    }

    void aeTick() {
        const double stale_ms = std::max(500.0, 3.0 * ae_config.update_interval_ms);
        std::vector<Frame> newest;
        std::uint64_t master_published = 0;
        bool master_found = false;
        {
            std::lock_guard<std::mutex> lock(mutex);
            newest.resize(channels.size());
            for (std::size_t i = 0; i < channels.size(); ++i) {
                if (!channels[i]->history.empty()) {
                    newest[i] = channels[i]->history.back();
                }
            }
            if (const int mi = aeMasterIndex(); mi >= 0) {
                master_published =
                    channels[static_cast<std::size_t>(mi)]->published;
            }
            const int index = aeMasterIndex();
            if (index >= 0) {
                const Frame& master = newest[static_cast<std::size_t>(index)];
                master_found = !aeFrameStale(master, stale_ms) &&
                               master.sequence > ae_last_sequence;
                if (master_found) {
                    ae_last_sequence = master.sequence;
                }
            }
        }
        ++ae_ticks;
        const double t_s = std::chrono::duration<double>(Clock::now() - ae_started).count();

        // Frame rate over this window (the AE-change-does-not-drop-fps check).
        double fps = 0.0;
        {
            const auto now = Clock::now();
            const double dt =
                std::chrono::duration<double>(now - ae_frames_time).count();
            if (dt > 0.2) {
                fps = static_cast<double>(master_published - ae_published_last) / dt;
                ae_last_fps = fps;
                ae_published_last = master_published;
                ae_frames_time = now;
            } else {
                fps = ae_last_fps;
            }
        }

        std::vector<double> means;
        LumaStats stats;
        if (master_found) {
            const int index = aeMasterIndex();
            const Frame& master = newest[static_cast<std::size_t>(index)];
            stats = measureLuma(master.raw, master.format, ae_config.downsample);
            means.reserve(newest.size());
            for (const Frame& frame : newest) {
                means.push_back(frame.raw.empty() ? -1.0
                                                  : measureMean(frame.raw, frame.format,
                                                                ae_config.downsample));
            }
        }

        if (!master_found) {
            ++ae_skips;
            if (ae_skips <= 3 || ae_skips % 10 == 0) {
                HIKQUAD_LOG(Warn)
                    << "AE: master frame missing/stale (no new complete frame within "
                    << stale_ms << " ms); skipping this update without touching parameters"
                    << " (skips=" << ae_skips << ")";
            }
            logAeCsv(t_s, ae_ticks, stats, ae.exposureUs(), ae.gainDb(), 0.0, false, 0.0, fps,
                     means);
            return;
        }

        // Motion scalar over the last update interval: mean per-camera 1/8 gray
        // MAD, the adaptive-feather metric. Using the same threshold (3.0) and
        // implementation keeps "rack moving" consistent between the seam
        // weights and the exposure cap. The interval is the AE tick (1.5 s),
        // which is more sensitive than the 100 ms gate interval: a moving rack
        // is never missed, while a static scene stays under 1.
        double motion = 0.0;
        int motion_cameras = 0;
        if (ae_prev_motion_raw.size() != newest.size()) {
            ae_prev_motion_raw.assign(newest.size(), cv::Mat());
        }
        for (std::size_t i = 0; i < newest.size(); ++i) {
            const Frame& frame = newest[i];
            if (frame.raw.empty()) {
                continue;
            }
            if (!ae_prev_motion_raw[i].empty()) {
                // Compensate the global brightness change first: the room's
                // lights drift (measured +15% in 7 s in this room), and a plain
                // frame difference reads a light ramp as rack motion. Scaling
                // the new frame to the previous mean keeps the metric sensitive
                // to *structural* change (motion) only.
                const double prev_mean = cv::mean(ae_prev_motion_raw[i])[0];
                const double cur_mean = cv::mean(frame.raw)[0];
                double prev = prev_mean;
                double cur = cur_mean;
                const double alpha = (cur_mean > 1.0 && prev_mean > 1.0)
                                         ? prev_mean / cur_mean
                                         : 1.0;
                cv::Mat scaled;
                if (std::isfinite(alpha) && alpha > 0.5 && alpha < 2.0) {
                    frame.raw.convertTo(scaled, frame.raw.type(), alpha);
                }
                const cv::Mat& probe = scaled.empty() ? frame.raw : scaled;
                const double diff = MotionFeatherGate::frameDifference(ae_prev_motion_raw[i], probe);
                if (diff >= 0.0) {
                    motion += diff;
                    ++motion_cameras;
                }
                prev = prev;
                cur = cur;
            }
            ae_prev_motion_raw[i] = frame.raw.clone();
        }
        if (motion_cameras > 0) {
            motion /= static_cast<double>(motion_cameras);
        } else {
            motion = ae_last_motion;
        }
        if (ae_motion_skip_ticks > 0) {
            // Own-actuation dead zone: don't let the brightness step we just
            // commanded be read as rack motion.
            --ae_motion_skip_ticks;
            motion = 0.0;
        }
        ae_last_motion = motion;

        const AeDecision decision = ae.update(stats, motion);
        if (decision.unlocked) {
            ae_logged_locked = false;
            ae_logged_asleep = false;
            HIKQUAD_LOG(Info) << "AE: rerun_on_sustained_saturation re-armed the controller"
                              << " (sat=" << stats.p99_sat * 100.0 << "% over >="
                              << ae_config.rerun_seconds << " s); tuning again";
        }
        if (!decision.apply) {
            if (decision.locked) {
                if (!ae_logged_locked) {
                    ae_logged_locked = true;
                    HIKQUAD_LOG(Info)
                        << "AE: locked expo=" << decision.exposure_us << "us"
                        << " gain=" << decision.gain_db << "dB"
                        << " p50=" << stats.p50 << " sat=" << std::fixed
                        << std::setprecision(2) << stats.p99_sat * 100.0 << "%"
                        << " (oneshot: no further exposure/gain writes)";
                }
            } else if (decision.asleep && !ae_logged_asleep) {
                ae_logged_asleep = true;
                HIKQUAD_LOG(Info)
                    << "AE: asleep" << (decision.clip_limited ? " (limited: target"
                                                              " unreachable at the current"
                                                              " clipping / gain ceiling)" : "")
                    << " at p50=" << stats.p50 << " sat=" << stats.p99_sat * 100.0
                    << "% expo=" << decision.exposure_us << " us gain=" << decision.gain_db
                    << " dB (wakes on clip >" << ae_config.saturation_limit * 200.0
                    << "%, on scene change >" << ae_config.wake_band * 100.0 << "%)";
            }
            logAeCsv(t_s, ae_ticks, stats, decision.exposure_us, decision.gain_db, decision.ev,
                     false, 0.0, fps, means);
            return;
        }

        double write_ms = 0.0;
        double master_exposure = decision.exposure_us;
        double master_gain = decision.gain_db + aeOffsetDb(
                                                    static_cast<std::size_t>(
                                                        std::max(0, aeMasterIndex())));
        ae_logged_asleep = false;
        const bool ok = applyAeToAll(decision.exposure_us, decision.gain_db, &write_ms,
                                     &master_exposure, &master_gain);
        if (!ok) {
            ++ae_consecutive_failures;
            HIKQUAD_LOG(Warn) << "AE: write rejected on at least one camera ("
                              << ae_consecutive_failures
                              << " consecutive); keeping the previous value";
            if (ae_consecutive_failures >= 3) {
                HIKQUAD_LOG(Error)
                    << "AE: 3 consecutive write failures; disabling AE for this run"
                    << " (runtime exposure control unavailable)";
                ae_enabled = false;
                ae_stop.store(true);
            }
        } else {
            ae_consecutive_failures = 0;
            ae_motion_skip_ticks = kMotionEpisodeTicks;
            ++ae_writes;
        }
        // Start the next tick from what the device actually applied.
        const double master_offset =
            aeOffsetDb(static_cast<std::size_t>(std::max(0, aeMasterIndex())));
        ae.setState(master_exposure, master_gain - master_offset);
        ae_last_write_ms = write_ms;

        auto format_means = [&means] {
            std::ostringstream out;
            out << '[';
            for (std::size_t i = 0; i < means.size(); ++i) {
                if (i > 0) {
                    out << ' ';
                }
                out << (means[i] < 0.0 ? -1.0 : std::round(means[i] * 10.0) / 10.0);
            }
            out << ']';
            return out.str();
        };
        HIKQUAD_LOG(Info) << "AE: p50=" << stats.p50 << " sat=" << std::fixed
                          << std::setprecision(3) << stats.p99_sat * 100.0
                          << "% expo=" << master_exposure << "us gain=" << master_gain
                          << "dB ev=" << std::showpos << std::setprecision(3) << decision.ev
                          << std::noshowpos << " motion=" << std::setprecision(2) << motion
                          << (decision.motion_limited ? " motion_cap=15ms" : "")
                          << (decision.motion_blocked ? " motion_blocked=no_gain_headroom" : "")
                          << " write=" << std::setprecision(1) << write_ms
                          << "ms fps=" << fps << " means=" << format_means();
        logAeCsv(t_s, ae_ticks, stats, master_exposure, master_gain, decision.ev, ok, write_ms,
                 fps, means);
    }

    void stopLocked(bool wake) {
        stop.store(true);
        {
            std::lock_guard<std::mutex> lock(mutex);
            running = false;
        }
        if (wake) {
            frame_ready.notify_all();
            trigger_ready.notify_all();
        }
    }

    bool snapshot(std::vector<capture::ChannelDiagnostics>* out) override {
        out->clear();
        std::lock_guard<std::mutex> lock(mutex);
        out->reserve(channels.size());
        for (const auto& channel : channels) {
            capture::ChannelDiagnostics item;
            item.camera_index = channel->index;
            item.serial = channel->serial;
            item.frames = channel->frames;
            item.incomplete = channel->incomplete;
            item.timeouts = channel->timeouts;
            item.grab_errors = channel->grab_errors;
            item.reconnects = channel->reconnects;
            item.watchdog_reconnects = channel->watchdog_reconnects;
            item.incomplete_run = channel->incomplete_run;
            item.last_transport = channel->last_transport;
            item.last_expected = channel->last_expected;
            item.tick_hz = channel->tick_hz;
            item.open = channel->open;
            item.failed = channel->failed;
            item.last_error = channel->last_error;
            out->push_back(std::move(item));
        }
        return true;
    }
};

namespace capture {
namespace {
std::mutex g_registry_mutex;
std::unordered_map<const FrameSource*, DiagnosticsSink*> g_registry;

DiagnosticsSink* lookupRegistry(const FrameSource& source) {
    std::lock_guard<std::mutex> lock(g_registry_mutex);
    const auto it = g_registry.find(&source);
    return it == g_registry.end() ? nullptr : it->second;
}
}  // namespace

bool snapshotCameraChannels(const FrameSource& source, std::vector<ChannelDiagnostics>* out) {
    if (out == nullptr) {
        return false;
    }
    DiagnosticsSink* sink = lookupRegistry(source);
    if (sink == nullptr) {
        return false;
    }
    return sink->snapshot(out);
}

void registerCameraSource(const FrameSource* source, DiagnosticsSink* sink) {
    std::lock_guard<std::mutex> lock(g_registry_mutex);
    g_registry[source] = sink;
}

void unregisterCameraSource(const FrameSource* source) {
    std::lock_guard<std::mutex> lock(g_registry_mutex);
    g_registry.erase(source);
}
}  // namespace capture

CameraFrameSource::CameraFrameSource(const CameraLiveConfig& config,
                                       const AutoExposureConfig& auto_exposure)
    : impl_(std::make_unique<Impl>()) {
    impl_->config = config;
    impl_->ae_config = auto_exposure;
    capture::registerCameraSource(this, impl_.get());
}

CameraFrameSource::~CameraFrameSource() {
    stop();
    capture::unregisterCameraSource(this);
}

void CameraFrameSource::start(const FrameSourceConfig& config) {
    if (impl_->running) {
        throw std::runtime_error("CameraFrameSource::start() called while already running");
    }
    impl_->configure(impl_->config, config);
    impl_->stop.store(false);

    try {
        // Open every camera up front so configuration errors surface from
        // start() (the app expects a clear failure, not a silent dead stream).
        for (auto& channel : impl_->channels) {
            impl_->openChannel(*channel, /*start_now=*/false);
        }

        const CameraSettings settings = impl_->channels.front()->camera.settings();
        impl_->size = cv::Size(settings.width > 0 ? settings.width : impl_->config.width,
                               settings.height > 0 ? settings.height : impl_->config.height);
        if (impl_->size.width <= 0 || impl_->size.height <= 0) {
            throw std::runtime_error("camera reported an empty frame geometry");
        }
        for (auto& channel : impl_->channels) {
            channel->pool = std::make_unique<FramePool>(impl_->size.width, impl_->size.height,
                                                        CV_8UC1, kPoolSlots);
        }
        {
            std::lock_guard<std::mutex> lock(impl_->mutex);
            impl_->running = true;
            impl_->set_index = 0;
        }
        impl_->label = "camera(" + std::to_string(impl_->count) + "x " +
                       impl_->config.pixel_format + " " + std::to_string(impl_->size.width) + "x" +
                       std::to_string(impl_->size.height) + " @ " +
                       std::to_string(impl_->config.fps) + " fps" +
                       (impl_->config.software_trigger ? ", software-trigger" : ", free-run") + ")";
        HIKQUAD_LOG(Info) << "live grab mode="
                          << (bgrGrabMode() ? "bgr (Camera::grab, diagnostic A/B)"
                                            : "raw (Camera::grabRaw, zero-copy)")
                          << " watchdog_soft_reconnect="
                          << (watchdogSoftReconnectEnabled() ? "on" : "off (diagnostic)");
        for (auto& channel : impl_->channels) {
            impl_->startChannel(*channel);
        }
        for (auto& channel : impl_->channels) {
            channel->thread = std::thread([impl = impl_.get(), channel = channel.get()] {
                impl->runChannel(*channel);
            });
        }
        if (impl_->ae_config.enabled) {
            if (impl_->probeAeWritable()) {
                impl_->startAeThread();
            } else {
                HIKQUAD_LOG(Error)
                    << "AE: runtime exposure control is not usable on this camera state;"
                    << " continuing with the fixed config exposure (AE disabled for this run)";
            }
        }
    } catch (...) {
        for (auto& channel : impl_->channels) {
            impl_->closeChannel(*channel);
        }
        throw;
    }
}

void CameraFrameSource::stop() {
    if (!impl_) {
        return;
    }
    impl_->stopAeThread();
    impl_->stopLocked(true);
    for (auto& channel : impl_->channels) {
        if (channel->thread.joinable()) {
            channel->thread.join();
        }
    }
    for (auto& channel : impl_->channels) {
        impl_->closeChannel(*channel);
    }
    {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        for (auto& channel : impl_->channels) {
            channel->history.clear();
        }
    }
}

bool CameraFrameSource::waitFrameSet(SyncedSet& out, std::chrono::milliseconds timeout) {
    out = SyncedSet{};
    std::unique_lock<std::mutex> lock(impl_->mutex);
    const auto deadline = Clock::now() + timeout;
    while (impl_->running && !impl_->stop.load()) {
        if (impl_->ringsReadyLocked()) {
            impl_->buildSetLocked(out);
            return true;
        }
        if (impl_->frame_ready.wait_until(lock, deadline) == std::cv_status::timeout) {
            return false;
        }
    }
    return false;
}

bool CameraFrameSource::running() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->running;
}

bool CameraFrameSource::exhausted() const { return false; }

std::string CameraFrameSource::name() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->running ? impl_->label : "camera(stopped)";
}

int CameraFrameSource::cameraCount() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->count;
}

cv::Size CameraFrameSource::frameSize() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->size;
}

}  // namespace hikquad::live
