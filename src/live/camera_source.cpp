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
#include <condition_variable>
#include <cstdlib>
#include <deque>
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

CameraFrameSource::CameraFrameSource(const CameraLiveConfig& config)
    : impl_(std::make_unique<Impl>()) {
    impl_->config = config;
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
