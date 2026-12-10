#include "hikquad/live/auto_exposure.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>

#include <opencv2/imgproc.hpp>

namespace hikquad::live {
namespace {

cv::Mat toGray(const cv::Mat& raw, PixelFormat format) {
    cv::Mat gray;
    if (raw.empty()) {
        return gray;
    }
    if (raw.channels() == 1) {
        const int bayer_code = isBayer(format) ? openCvBayerCode(format) : -1;
        if (bayer_code >= 0) {
            cv::Mat bgr;
            cv::cvtColor(raw, bgr, bayer_code);
            cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
        } else {
            gray = raw;
        }
    } else if (raw.channels() == 3) {
        cv::cvtColor(raw, gray,
                     format == PixelFormat::RGB8 ? cv::COLOR_RGB2GRAY : cv::COLOR_BGR2GRAY);
    } else if (raw.channels() == 4) {
        cv::cvtColor(raw, gray, cv::COLOR_BGRA2GRAY);
    }
    return gray;
}

cv::Mat downsampleGray(const cv::Mat& gray, int downsample) {
    if (gray.empty() || downsample <= 1) {
        return gray;
    }
    const int target_w = std::max(1, gray.cols / downsample);
    const int target_h = std::max(1, gray.rows / downsample);
    cv::Mat small;
    cv::resize(gray, small, cv::Size(target_w, target_h), 0.0, 0.0, cv::INTER_AREA);
    return small;
}

double clampd(double value, double low, double high) {
    return std::max(low, std::min(high, value));
}

}  // namespace

LumaStats measureLuma(const cv::Mat& raw, PixelFormat format, int downsample,
                      int saturation_level) {
    LumaStats stats;
    const cv::Mat gray = downsampleGray(toGray(raw, format), downsample);
    if (gray.empty()) {
        return stats;
    }
    cv::Mat flat = gray.isContinuous() ? gray : gray.clone();
    const auto* data = flat.ptr<std::uint8_t>();
    const std::size_t count = flat.total();
    std::size_t hist[256] = {0};
    std::size_t saturated = 0;
    std::uint64_t sum = 0;
    const int level = std::clamp(saturation_level, 0, 255);
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint8_t value = data[i];
        ++hist[value];
        sum += value;
        if (value >= level) {
            ++saturated;
        }
    }
    stats.pixels = static_cast<int>(count);
    stats.mean = static_cast<double>(sum) / static_cast<double>(count);
    stats.p99_sat = static_cast<double>(saturated) / static_cast<double>(count);
    // Median: first bin whose cumulative count reaches half the samples.
    const std::size_t half = (count + 1) / 2;
    std::size_t cumulative = 0;
    for (int value = 0; value < 256; ++value) {
        cumulative += hist[value];
        if (cumulative >= half) {
            stats.p50 = static_cast<double>(value);
            break;
        }
    }
    return stats;
}

double measureMean(const cv::Mat& raw, PixelFormat format, int downsample) {
    (void)format;
    if (raw.empty()) {
        return 0.0;
    }
    cv::Mat small;
    if (downsample > 1) {
        const int target_w = std::max(1, raw.cols / downsample);
        const int target_h = std::max(1, raw.rows / downsample);
        cv::resize(raw, small, cv::Size(target_w, target_h), 0.0, 0.0, cv::INTER_AREA);
    } else {
        small = raw;
    }
    const cv::Scalar mean = cv::mean(small);
    if (small.channels() == 1) {
        return mean[0];
    }
    const int channels = small.channels();
    double sum = 0.0;
    for (int c = 0; c < channels; ++c) {
        sum += mean[c];
    }
    return sum / channels;
}

AutoExposureController::AutoExposureController(AutoExposureConfig config)
    : config_(std::move(config)) {}

void AutoExposureController::reset(double exposure_us, double gain_db) {
    exposure_us_ = clampd(exposure_us, config_.exposure_min_us, config_.exposure_max_us);
    gain_db_ = clampd(gain_db, config_.gain_min_db, config_.gain_max_db);
    applied_exposure_us_ = exposure_us_;
    applied_gain_db_ = gain_db_;
    integral_ = 0.0;
    stable_ticks_ = 0;
    asleep_ = false;
    clip_limited_ = false;
    sleep_p50_ = 0.0;
    locked_ = false;
    reruns_ = 0;
    sat_above_ticks_ = 0;
    initialized_ = true;
}

void AutoExposureController::setState(double exposure_us, double gain_db) {
    // Device read-back only; the "did we move?" reference stays at the last
    // *requested* value (see applied_*).
    exposure_us_ = clampd(exposure_us, config_.exposure_min_us, config_.exposure_max_us);
    gain_db_ = clampd(gain_db, config_.gain_min_db, config_.gain_max_db);
}

AeDecision AutoExposureController::update(const LumaStats& stats, double motion) {
    AeDecision decision;
    decision.stats = stats;

    // Disabled is a hard "do nothing" path: no state change, no integral, no
    // sleep bookkeeping. The unit test asserts this is bit-for-bit inert.
    if (!config_.enabled) {
        decision.exposure_us = exposure_us_;
        decision.gain_db = gain_db_;
        decision.locked = locked_;
        decision.reason = AeReason::Disabled;
        return decision;
    }
    if (!initialized_) {
        reset(config_.exposure_min_us, config_.gain_min_db);
    }
    if (stats.pixels <= 0) {
        decision.exposure_us = exposure_us_;
        decision.gain_db = gain_db_;
        decision.locked = locked_;
        decision.reason = AeReason::MasterUnavailable;
        return decision;
    }

    // Oneshot mode freezes the pair after the first convergence. From here on
    // this is a monitor, not a controller: no write may ever follow. The only
    // exit is the opt-in rerun trigger (default off) for a sustained
    // over-exposure, e.g. someone turns all the lights on.
    if (locked_) {
        bool rerun = false;
        if (config_.rerun_enabled && stats.p99_sat > config_.rerun_frac) {
            const double interval_s = std::max(0.001, config_.update_interval_ms / 1000.0);
            const int need = std::max(1, static_cast<int>(
                std::ceil(config_.rerun_seconds / interval_s)));
            if (++sat_above_ticks_ >= need && reruns_ < config_.rerun_max) {
                locked_ = false;
                ++reruns_;
                sat_above_ticks_ = 0;
                asleep_ = false;
                stable_ticks_ = 0;
                integral_ = 0.0;
                sleep_p50_ = 0.0;
                clip_limited_ = false;
                rerun = true;
                decision.unlocked = true;
            }
        } else {
            sat_above_ticks_ = 0;
        }
        if (!rerun) {
            decision.exposure_us = exposure_us_;
            decision.gain_db = gain_db_;
            decision.locked = true;
            decision.reason = AeReason::Converged;
            return decision;
        }
    }

    const double target = std::max(1.0, config_.target_luma);
    const double measured = std::max(1.0, stats.p50);  // p50==0 (black frame) is finite
    const double err = std::log(target / measured);    // > 0 -> need more light
    const double relative = (stats.p50 - target) / target;  // > 0 -> too bright

    // ------------------------------------------------------------------
    // Motion-aware exposure: the rack moving at omega px/s smears the scene by
    // omega * exposure. The motion scalar is the adaptive-feather metric (1/8
    // gray mean absolute frame difference, same threshold 3.0); above it the
    // exposure cap drops to motion_exposure_max_us and the EV the shorter
    // exposure loses is paid by gain in the *same* tick (the residual path
    // below), so the frame does not dim while the cap switches.
    // ------------------------------------------------------------------
    const double motion_before = motion_mode_ ? 1.0 : 0.0;
    // A oneshot pair is frozen, so motion cannot change exposure; ignore the
    // feature entirely (camera_source warns once if it was configured on).
    const bool motion_mode_enabled = config_.motion_aware && config_.mode != "oneshot";
    if (motion_mode_enabled) {
        if (motion > config_.motion_threshold) {
            motion_below_ticks_ = 0;
            // One above-threshold sample is usually an illumination change (or
            // the AE step we just made), not the rack moving; require two
            // consecutive samples. Real rack motion lasts many frames, so this
            // delays engagement by at most one tick.
            if (!motion_mode_ && ++motion_above_ticks_ >= 2) {
                // Only trade exposure for gain if the gain headroom can pay
                // for the lost EV; otherwise the frame would dim far more than
                // the band allows (in this room gain is already at the 23.5 dB
                // hardware ceiling at the 25 ms operating point).
                const double cut_db = 20.0 * std::log10(
                    std::max(1e-6, exposure_us_) /
                    std::max(1.0, config_.motion_exposure_max_us));
                if (gain_db_ + cut_db <= config_.gain_max_db + 0.05) {
                    motion_mode_ = true;
                    integral_ = 0.0;
                    asleep_ = false;
                } else {
                    decision.motion_blocked = true;
                    motion_above_ticks_ = 0;
                }
            }
        } else if (motion_mode_) {
            motion_above_ticks_ = 0;
            // recover_frames is in frames at 10 fps; the controller only sees
            // one sample per update_interval_ms, so convert to ticks (>=1).
            const double interval_s = std::max(0.001, config_.update_interval_ms / 1000.0);
            const int need = std::max(1, static_cast<int>(
                std::ceil(config_.motion_recover_frames / (10.0 * interval_s))));
            if (++motion_below_ticks_ >= need) {
                motion_mode_ = false;
                motion_below_ticks_ = 0;
            }
        }
    } else {
        motion_mode_ = false;
        motion_above_ticks_ = 0;
        motion_below_ticks_ = 0;
    }
    const double effective_max_us =
        motion_mode_ ? std::min(config_.exposure_max_us, config_.motion_exposure_max_us)
                     : config_.exposure_max_us;
    const bool motion_cap_changed =
        motion_mode_enabled && ((motion_mode_ ? 1.0 : 0.0) != motion_before);

    // Converged sleep. Normal sleep uses the 5%/15% brightness hysteresis and
    // never sleeps while clipping. Clip-limited sleep (p50 below target but the
    // saturated fraction already at the limit) is a stable operating point of
    // its own: hold it and only wake when the scene changes a lot.
    if (asleep_) {
        bool wake = false;
        if (clip_limited_) {
            wake = stats.p99_sat > config_.saturation_limit * 2.0 ||
                   stats.p50 < sleep_p50_ * 0.5 || stats.p50 > sleep_p50_ * 1.5;
        } else {
            wake = std::fabs(relative) > config_.wake_band ||
                   stats.p99_sat > config_.saturation_limit * 2.0 ||
                   (config_.motion_aware && motion > config_.motion_threshold);
        }
        if (!wake) {
            decision.exposure_us = exposure_us_;
            decision.gain_db = gain_db_;
            decision.asleep = true;
            decision.motion = motion;
            decision.motion_limited = motion_mode_;
            decision.clip_limited = clip_limited_;
            decision.reason = clip_limited_ ? AeReason::Saturated : AeReason::Converged;
            return decision;
        }
        asleep_ = false;
        clip_limited_ = false;
        stable_ticks_ = 0;
        integral_ = 0.0;
    }

    integral_ += err;
    integral_ = clampd(integral_, -2.0, 2.0);
    double ev = config_.kp * err + config_.ki * integral_;
    decision.reason = AeReason::Adjusted;

    // Clipping is a hard guard, but it must not fight the PI in a limit cycle:
    // above the limit -> damped proportional step down (never up); inside the
    // 0.85..1.0 band -> hold and let the sleep counter settle; approaching it
    // (above half the limit) -> creep up at most +0.1 EV. Measured 2026-12-09:
    // the naive "reduce by 0.15+0.2*excess, else +0.5" toggled exposure
    // 19/31 ms and p50 19/31 forever on a scene whose static bright window sits
    // exactly on the 0.5% limit.
    const double limit = std::max(1e-9, config_.saturation_limit);
    const double sat = stats.p99_sat;
    bool clip_hold = false;
    if (sat > limit) {
        ev = std::min(ev, -0.35 * std::log(sat / limit));
        decision.reason = AeReason::Saturated;
    } else if (sat >= limit * 0.85) {
        ev = std::min(ev, 0.0);
        clip_hold = true;
        decision.reason = AeReason::Saturated;
    } else if (sat > limit * 0.5) {
        ev = std::min(ev, 0.10);
        decision.reason = AeReason::Saturated;
    }
    ev = clampd(ev, -config_.max_step_ev, config_.max_step_ev);

    // Deadband: once p50 is inside the sleep band and clipping is under the
    // limit there is nothing worth moving -- hold still so the sleep counter
    // can actually reach sleep_updates instead of chasing a 0.5% step forever.
    if (std::fabs(relative) < config_.sleep_band && sat <= limit) {
        ev = 0.0;
    }

    if (motion_cap_changed) {
        // Bumpless hand-over: the residual EV below moves the difference into
        // gain in this same tick, so the frame keeps its brightness while the
        // exposure jumps to the new cap. Drop the integral so the PI does not
        // re-apply the whole EV the old cap had already absorbed.
        integral_ = 0.0;
        asleep_ = false;
    }

    // Exposure first, in 100 us steps; once it hits a bound the residual EV
    // moves the gain (0.1 dB steps, 20*log10 amplifier convention).
    double next_exposure = exposure_us_ * std::exp(ev);
    next_exposure = clampd(next_exposure, config_.exposure_min_us, effective_max_us);
    next_exposure = std::round(next_exposure / 100.0) * 100.0;
    next_exposure = clampd(next_exposure, config_.exposure_min_us, effective_max_us);
    const double achieved = exposure_us_ > 0.0 ? std::log(next_exposure / exposure_us_) : 0.0;
    const double residual = ev - achieved;
    double next_gain = gain_db_ + residual * (20.0 / std::log(10.0));
    next_gain = clampd(next_gain, config_.gain_min_db, config_.gain_max_db);
    next_gain = std::round(next_gain * 10.0) / 10.0;
    next_gain = clampd(next_gain, config_.gain_min_db, config_.gain_max_db);

    decision.exposure_us = next_exposure;
    decision.gain_db = next_gain;
    decision.ev = ev;
    decision.motion = motion;
    decision.motion_limited = motion_mode_;

    const bool changed = std::fabs(next_exposure - applied_exposure_us_) > 0.5 ||
                         std::fabs(next_gain - applied_gain_db_) > 0.005;
    if (!changed) {
        // "consecutive N ticks without moving" is the sleep trigger: either the
        // normal in-band convergence, or a clip-limited hold (p50 still below
        // target, saturated fraction pinned at the limit, no further increase
        // possible without more clipping).
        const bool in_band = std::fabs(relative) < config_.sleep_band && sat <= limit;
        // Both knobs maxed out and still too dark: this is the gain/exposure
        // ceiling, not a PI failure. Hold here like a clip-limited point
        // instead of returning "no change, not asleep" forever (measured
        // 2026-12-09 at 25 ms / 23.5 dB: p50 stuck at 71 with ev 0.18).
        const bool at_caps = exposure_us_ >= effective_max_us - 1.0 &&
                             gain_db_ >= config_.gain_max_db - 0.05;
        const bool capped_dim = at_caps && relative < 0.0;
        if (clip_hold || in_band || capped_dim) {
            ++stable_ticks_;
            if (stable_ticks_ >= std::max(1, config_.sleep_updates)) {
                asleep_ = true;
                integral_ = 0.0;
                clip_limited_ = capped_dim || (!in_band && sat > limit * 0.85);
                sleep_p50_ = stats.p50;
                decision.asleep = true;
                decision.clip_limited = clip_limited_;
                decision.reason = clip_limited_ ? AeReason::Saturated : AeReason::Converged;
                if (config_.mode == "oneshot") {
                    locked_ = true;
                    decision.locked = true;
                }
            }
        } else {
            stable_ticks_ = 0;
        }
        return decision;  // apply == false
    }

    stable_ticks_ = 0;
    exposure_us_ = next_exposure;
    gain_db_ = next_gain;
    applied_exposure_us_ = next_exposure;
    applied_gain_db_ = next_gain;
    decision.apply = true;
    return decision;
}

}  // namespace hikquad::live
