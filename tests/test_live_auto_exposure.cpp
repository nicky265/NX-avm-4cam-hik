// Synthetic closed-loop test for the global master/slave AE controller.
//
// No camera is touched: a simple linear-light plant turns the controller's
// current exposure/gain into a p50/p99_sat measurement, and the scene
// brightness changes dark -> bright -> dark so the test proves convergence in
// both directions, range clamping, the gain fallback at max exposure, and the
// sleep/wake hysteresis. The disabled path is asserted to be inert.
#include "test_common.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include "hikquad/live/auto_exposure.hpp"

namespace {

using hikquad::live::AeDecision;
using hikquad::live::AeReason;
using hikquad::live::AutoExposureConfig;
using hikquad::live::AutoExposureController;
using hikquad::live::LumaStats;

constexpr double kTarget = 90.0;

AutoExposureConfig makeConfig() {
    AutoExposureConfig config;
    config.enabled = true;
    config.mode = "master_slave";
    config.target_luma = kTarget;
    config.exposure_min_us = 2000.0;
    config.exposure_max_us = 90000.0;
    config.gain_min_db = 0.0;
    config.gain_max_db = 24.0;
    config.update_interval_ms = 1500;
    config.kp = 0.35;
    config.ki = 0.05;
    config.saturation_limit = 0.005;
    config.max_step_ev = 0.5;
    config.sleep_band = 0.05;
    config.wake_band = 0.15;
    config.sleep_updates = 3;
    config.downsample = 8;
    return config;
}

/// p50 = scene * exposure_us * 10^(gain/20) / 166.667, so 15000 us / 0 dB
/// under scene=1 measures p50 = 90. Saturation grows only well above target.
struct Plant {
    double scene = 1.0;

    LumaStats measure(double exposure_us, double gain_db) const {
        LumaStats stats;
        const double linear =
            scene * exposure_us * std::pow(10.0, gain_db / 20.0) / 166.667;
        stats.p50 = std::clamp(linear, 1.0, 255.0);
        stats.mean = stats.p50 * 0.95;
        const double above = std::clamp((stats.p50 - 170.0) / 85.0, 0.0, 1.0);
        stats.p99_sat = 0.03 * above * above;
        stats.pixels = 230 * 230;
        return stats;
    }
};

struct Record {
    LumaStats stats;
    AeDecision decision;
    double exposure_us = 0.0;
    double gain_db = 0.0;
};
}  // namespace

namespace {

std::vector<Record> runPhase(AutoExposureController& controller, const Plant& plant,
                             int steps) {
    std::vector<Record> records;
    records.reserve(static_cast<std::size_t>(steps));
    for (int i = 0; i < steps; ++i) {
        Record record;
        record.stats = plant.measure(controller.exposureUs(), controller.gainDb());
        record.decision = controller.update(record.stats);
        record.exposure_us = controller.exposureUs();
        record.gain_db = controller.gainDb();
        records.push_back(record);
    }
    return records;
}

void checkRange(const std::vector<Record>& records, const AutoExposureConfig& config) {
    for (const Record& record : records) {
        CHECK_MSG(record.exposure_us >= config.exposure_min_us - 1e-9 &&
                      record.exposure_us <= config.exposure_max_us + 1e-9,
                  "exposure out of range");
        CHECK_MSG(record.gain_db >= config.gain_min_db - 1e-9 &&
                      record.gain_db <= config.gain_max_db + 1e-9,
                  "gain out of range");
        CHECK_MSG(std::fabs(record.decision.ev) <= config.max_step_ev + 1e-9,
                  "single-step EV clamp violated");
    }
}

void checkStableTail(const std::vector<Record>& records, const char* phase) {
    const std::size_t count = records.size();
    CHECK_MSG(count >= 10, phase);
    double min_exposure = records[count - 10].exposure_us;
    double max_exposure = min_exposure;
    double min_gain = records[count - 10].gain_db;
    double max_gain = min_gain;
    for (std::size_t i = count - 10; i < count; ++i) {
        min_exposure = std::min(min_exposure, records[i].exposure_us);
        max_exposure = std::max(max_exposure, records[i].exposure_us);
        min_gain = std::min(min_gain, records[i].gain_db);
        max_gain = std::max(max_gain, records[i].gain_db);
    }
    const double exposure_spread = (max_exposure - min_exposure) / std::max(1.0, min_exposure);
    CHECK_MSG(exposure_spread < 0.05,
              std::string(phase) + ": exposure oscillates in the last 10 ticks");
    CHECK_MSG(max_gain - min_gain <= 0.2,
              std::string(phase) + ": gain oscillates in the last 10 ticks");
    const double p50 = records.back().stats.p50;
    CHECK_MSG(std::fabs(p50 - kTarget) / kTarget < 0.10,
              std::string(phase) + ": p50 did not converge");
}

}  // namespace

void run() {
    const AutoExposureConfig config = makeConfig();

    // ---------------------------------------------------------------------
    // Disabled AE: zero side effects. This is the "bit-for-bit identical to
    // today" contract for configs without auto_exposure{}.
    // ---------------------------------------------------------------------
    {
        AutoExposureConfig disabled = config;
        disabled.enabled = false;
        AutoExposureController controller(disabled);
        controller.reset(15000.0, 5.0);
        bool any_apply = false;
        for (int i = 0; i < 20; ++i) {
            LumaStats stats;
            stats.p50 = 5.0;
            stats.p99_sat = 0.5;  // extreme: would force action when enabled
            stats.pixels = 1000;
            const AeDecision decision = controller.update(stats);
            any_apply = any_apply || decision.apply;
            CHECK(decision.reason == AeReason::Disabled);
            CHECK(!decision.asleep);
        }
        CHECK(!any_apply);
        CHECK(controller.exposureUs() == 15000.0);
        CHECK(controller.gainDb() == 5.0);
        CHECK(!controller.asleep());
    }

    // ---------------------------------------------------------------------
    // Saturation wins over "brighten": clipping at p50 below target still
    // reduces exposure.
    // ---------------------------------------------------------------------
    {
        AutoExposureController controller(config);
        controller.reset(15000.0, 5.0);
        LumaStats clipped;
        clipped.p50 = 70.0;
        clipped.p99_sat = 0.02;
        clipped.pixels = 1000;
        const AeDecision decision = controller.update(clipped);
        CHECK(decision.apply);
        CHECK(decision.ev < 0.0);
        CHECK(decision.exposure_us < 15000.0);
        CHECK(controller.gainDb() <= 5.0);
    }

    // ---------------------------------------------------------------------
    // Single-step clamp: from p50 = 5 the exposure may not jump more than
    // 0.5 EV (~1.65x) per update.
    // ---------------------------------------------------------------------
    {
        AutoExposureController controller(config);
        controller.reset(2000.0, 0.0);
        LumaStats dark;
        dark.p50 = 5.0;
        dark.pixels = 1000;
        const AeDecision decision = controller.update(dark);
        CHECK(decision.apply);
        CHECK(decision.exposure_us <= 2000.0 * std::exp(0.5) + 100.0);
        CHECK(decision.exposure_us > 2000.0);
    }

    // ---------------------------------------------------------------------
    // Dark -> bright -> dark closed loop.
    // ---------------------------------------------------------------------
    {
        AutoExposureController controller(config);
        Plant plant;
        plant.scene = 1.0;
        controller.reset(2000.0, 0.0);

        const std::vector<Record> dark_boot = runPhase(controller, plant, 60);
        checkRange(dark_boot, config);
        checkStableTail(dark_boot, "boot(2000us)");
        CHECK(dark_boot.back().decision.asleep);
        const double stable_exposure = controller.exposureUs();
        const double stable_gain = controller.gainDb();
        // 15000 us / 0 dB extrapolates to p50=90; the controller should land
        // within one 100 us step plus the sleep band.
        CHECK(std::fabs(stable_exposure - 15000.0) < 1500.0);
        CHECK(std::fabs(stable_gain) < 0.6);

        // Brighter room (3x): exposure must come down, not up.
        plant.scene = 3.0;
        const std::vector<Record> bright = runPhase(controller, plant, 60);
        checkRange(bright, config);
        checkStableTail(bright, "bright");
        CHECK(bright.back().decision.asleep);
        CHECK(controller.exposureUs() < stable_exposure);
        CHECK(std::fabs(controller.exposureUs() - stable_exposure / 3.0) < 900.0);

        // Darker room (0.2x): exposure must go back up.
        plant.scene = 0.2;
        const std::vector<Record> dark = runPhase(controller, plant, 90);
        checkRange(dark, config);
        checkStableTail(dark, "dark");
        CHECK(dark.back().decision.asleep);
        CHECK(controller.exposureUs() > bright.back().exposure_us);
        CHECK(controller.exposureUs() <= config.exposure_max_us + 1e-9);
    }

    // ---------------------------------------------------------------------
    // Gain fallback: exposure already at max, scene still too dark. Exposure
    // stays pinned, gain takes over and converges, never leaving its range.
    // ---------------------------------------------------------------------
    {
        AutoExposureController controller(config);
        Plant plant;
        // p50 at 90000 us / 0 dB is 90000*scene/166.667; scene 0.037 -> ~20.
        plant.scene = 0.037;
        controller.reset(90000.0, 0.0);
        const std::vector<Record> records = runPhase(controller, plant, 60);
        checkRange(records, config);
        // Exposure is at the ceiling from the first tick, then the residual EV
        // moves the gain. (Once the gain brings p50 to target the controller
        // may trade gain back for exposure, so only the first ticks are pinned.)
        CHECK(records[0].exposure_us >= config.exposure_max_us - 0.5);
        CHECK(records[1].exposure_us >= config.exposure_max_us - 0.5);
        CHECK(records[2].gain_db > 0.0);
        CHECK(controller.gainDb() > 0.0);
        checkStableTail(records, "gain-fallback");
        // 20 -> 90 is +13.1 dB.
        CHECK(controller.gainDb() > 11.0);
        CHECK(controller.gainDb() < 16.0);
        CHECK(records.back().decision.asleep);
    }

    // ---------------------------------------------------------------------
    // Clipping guard: p99_sat above the limit always drives exposure down.
    // ---------------------------------------------------------------------
    {
        AutoExposureController controller(config);
        controller.reset(3000.0, 0.0);
        LumaStats stats;
        stats.p50 = 60.0;
        stats.p99_sat = 0.006;  // 1.2x the 0.5% limit
        stats.pixels = 52900;
        const AeDecision decision = controller.update(stats);
        CHECK(decision.apply);
        CHECK(decision.ev < 0.0);
        CHECK(decision.exposure_us < 3000.0);
    }

    // ---------------------------------------------------------------------
    // Static bright window: target_luma is unreachable under the saturation
    // limit (p99_sat hits 0.5% long before p50 reaches 90). The controller
    // must settle clip-limited and hold -- the pre-fix version toggled
    // exposure 19/31 ms and p50 19/31 on exactly this kind of scene.
    // ---------------------------------------------------------------------
    {
        AutoExposureConfig clip_config = config;
        clip_config.saturation_limit = 0.005;
        AutoExposureController controller(clip_config);
        controller.reset(2000.0, 0.0);
        // p50 = 0.02 * exposure; a static bright patch clips as
        // sat = 2e-6 * exposure: sat=0.5% at 2500 us (p50=50), so p50=90 would
        // need 4500 us and 0.9% saturation.
        auto measure = [](double exposure_us) {
            LumaStats stats;
            stats.p50 = std::clamp(0.02 * exposure_us, 1.0, 255.0);
            stats.mean = stats.p50 * 0.95;
            stats.p99_sat = std::min(0.5, 2.0e-6 * exposure_us);
            stats.pixels = 230 * 230;
            return stats;
        };
        std::vector<Record> records;
        for (int i = 0; i < 40; ++i) {
            Record record;
            record.stats = measure(controller.exposureUs());
            record.decision = controller.update(record.stats);
            record.exposure_us = controller.exposureUs();
            record.gain_db = controller.gainDb();
            records.push_back(record);
        }
        checkRange(records, clip_config);
        // Approaching the limit only creeps up (+0.10 EV cap), never +0.5.
        CHECK_MSG(records.front().decision.ev <= 0.10 + 1e-9,
                  "near-clip tick jumped more than the +0.10 EV creep cap");
        CHECK_MSG(records.back().decision.asleep, "clip-limited scene did not sleep");
        CHECK_MSG(records.back().decision.clip_limited,
                  "sleep was not flagged clip-limited");
        CHECK_MSG(records.back().stats.p50 < 0.9 * kTarget,
                  "synthetic scene should stay below target when clip-limited");
        CHECK_MSG(records.back().stats.p99_sat <= clip_config.saturation_limit * 1.05,
                  "clip-limited point violated the saturation limit");
        const std::size_t tail = records.size() - 10;
        double min_exposure = records[tail].exposure_us;
        double max_exposure = min_exposure;
        double min_p50 = records[tail].stats.p50;
        double max_p50 = min_p50;
        for (std::size_t i = tail; i < records.size(); ++i) {
            min_exposure = std::min(min_exposure, records[i].exposure_us);
            max_exposure = std::max(max_exposure, records[i].exposure_us);
            min_p50 = std::min(min_p50, records[i].stats.p50);
            max_p50 = std::max(max_p50, records[i].stats.p50);
        }
        CHECK_MSG((max_exposure - min_exposure) / min_exposure < 0.05,
                  "clip-limited exposure oscillates");
        CHECK_MSG((max_p50 - min_p50) / min_p50 < 0.10, "clip-limited p50 oscillates");

        // A much brighter static window (3x the clip area) must wake it.
        bool woke = false;
        for (int i = 0; i < 4; ++i) {
            LumaStats stats;
            stats.p50 = 0.02 * controller.exposureUs();
            stats.mean = stats.p50 * 0.95;
            stats.p99_sat = 6.0e-6 * controller.exposureUs();
            stats.pixels = 230 * 230;
            const AeDecision decision = controller.update(stats);
            woke = woke || !decision.asleep;
            if (decision.apply) {
                CHECK(decision.ev < 0.0);
            }
        }
        CHECK_MSG(woke, "bright static window did not wake the controller");
    }

    // ---------------------------------------------------------------------
    // Sleep/wake hysteresis: a small perturbation (<15%) keeps the sleep, a
    // large one wakes it.
    // ---------------------------------------------------------------------
    {
        AutoExposureController controller(config);
        Plant plant;
        plant.scene = 1.0;
        controller.reset(15000.0, 0.0);
        const std::vector<Record> boot = runPhase(controller, plant, 40);
        CHECK(boot.back().decision.asleep);

        plant.scene = 1.04;  // +4%: inside the 5% sleep band
        const std::vector<Record> small = runPhase(controller, plant, 5);
        CHECK(small.back().decision.asleep);
        CHECK(!small.back().decision.apply);

        plant.scene = 1.3;  // +30%: beyond the 15% wake band
        const std::vector<Record> big = runPhase(controller, plant, 6);
        CHECK(big.front().decision.apply);  // first tick after wake must act
        CHECK(!big.front().decision.asleep);
        bool any_applied = false;
        for (const Record& record : big) {
            any_applied = any_applied || record.decision.apply;
        }
        CHECK(any_applied);
    }

    // ---------------------------------------------------------------------
    // Motion-aware exposure cap: 25 ms -> 15 ms must move the missing EV into
    // gain in the same tick (exposure*gain product preserved), then restore
    // the cap after recover_frames without motion.
    // ---------------------------------------------------------------------
    {
        AutoExposureConfig motion_config;
        motion_config.enabled = true;
        motion_config.target_luma = 90.0;
        motion_config.exposure_max_us = 25000.0;
        motion_config.gain_max_db = 23.5;  // hardware ceiling
        motion_config.mode = "continuous";  // motion is ignored in oneshot
        motion_config.motion_aware = true;
        motion_config.motion_exposure_max_us = 15000.0;
        motion_config.motion_recover_frames = 20;  // 2.0 s at 10 fps
        motion_config.motion_threshold = 3.0;
        AutoExposureController controller(motion_config);
        controller.reset(25000.0, 15.0);

        auto product = [](double exposure_us, double gain_db) {
            return exposure_us * std::pow(10.0, gain_db / 20.0);
        };
        const double product_before = product(25000.0, 15.0);

        LumaStats stats;
        stats.p50 = 80.0;   // near target at 25 ms / 15 dB
        stats.p99_sat = 0.01;
        stats.pixels = 52900;
        // One moving sample is not enough (illumination change guard); two in a
        // row engage the reduced cap.
        const AeDecision warmup = controller.update(stats, 5.0);
        CHECK(!warmup.motion_limited);
        const double product_now = product(controller.exposureUs(), controller.gainDb());
        const AeDecision cut = controller.update(stats, 5.0);
        CHECK(cut.apply);
        CHECK(cut.motion_limited);
        CHECK(cut.exposure_us <= 15000.0 + 1e-6);
        CHECK(cut.gain_db > 15.0);  // gain paid for the shorter exposure
        // Bumpless invariant: the achieved exposure*gain product equals the
        // product the PI asked for (current frame * exp(ev)); only the split
        // moved from exposure to gain.
        const double intended = product_now * std::exp(cut.ev);
        CHECK_MSG(std::fabs(product(cut.exposure_us, cut.gain_db) - intended) <
                      0.03 * intended,
                  "motion cap lost the intended exposure*gain product");

        // recover_frames=20 at 10 fps -> 2 ticks of update_interval_ms=1500.
        const AeDecision still = controller.update(stats, 0.0);
        CHECK(still.motion_limited);
        const AeDecision restored = controller.update(stats, 0.0);
        CHECK(!restored.motion_limited);
        // Restoring the cap must not jump the exposure: the frame keeps the
        // 15 ms setting and the PI climbs back instead.
        CHECK_MSG(restored.exposure_us <= 25000.0 + 1e-6,
                  "restored exposure above the 25 ms cap");

        // With motion_aware disabled the cap never moves.
        motion_config.motion_aware = false;
        AutoExposureController fixed(motion_config);
        fixed.reset(25000.0, 15.0);
        const AeDecision no_motion = fixed.update(stats, 9.9);
        CHECK(!no_motion.motion_limited);
        CHECK(no_motion.exposure_us > 15000.0);
    }
    // --- 2026-12-10: oneshot mode converges once, then locks the pair. -----
    {
        AutoExposureConfig oneshot;
        oneshot.enabled = true;
        oneshot.mode = "oneshot";
        oneshot.target_luma = 90.0;
        oneshot.exposure_min_us = 2000.0;
        oneshot.exposure_max_us = 25000.0;
        oneshot.gain_max_db = 23.5;
        oneshot.update_interval_ms = 1500;
        oneshot.saturation_limit = 0.09;

        AutoExposureController controller(oneshot);
        Plant plant;
        controller.reset(2000.0, 0.0);
        int lock_tick = -1;
        for (int i = 0; i < 60; ++i) {
            const LumaStats stats =
                plant.measure(controller.exposureUs(), controller.gainDb());
            const AeDecision decision = controller.update(stats, 0.0);
            if (decision.locked) {
                lock_tick = i;
                break;
            }
        }
        CHECK_MSG(lock_tick >= 0, "oneshot AE did not lock within 60 ticks");
        const double locked_exposure = controller.exposureUs();
        const double locked_gain = controller.gainDb();
        CHECK(locked_exposure > 2500.0);
        CHECK(controller.locked());

        // A doubled scene must not move a locked oneshot controller: that is
        // the entire point of freezing the pair for the run.
        plant.scene = 2.0;
        for (int i = 0; i < 10; ++i) {
            const LumaStats stats = plant.measure(locked_exposure, locked_gain);
            const AeDecision decision = controller.update(stats, 0.0);
            CHECK(!decision.apply);
            CHECK(decision.locked);
            CHECK(decision.exposure_us == locked_exposure);
            CHECK(decision.gain_db == locked_gain);
        }
        plant.scene = 1.0;

        // continuous keeps re-tuning (the old behaviour must survive).
        AutoExposureConfig continuous = oneshot;
        continuous.mode = "continuous";
        AutoExposureController tuner(continuous);
        tuner.reset(2000.0, 0.0);
        for (int i = 0; i < 20; ++i) {
            const LumaStats stats = plant.measure(tuner.exposureUs(), tuner.gainDb());
            tuner.update(stats, 0.0);
        }
        CHECK(!tuner.locked());
        plant.scene = 2.0;
        int continuous_applies = 0;
        for (int i = 0; i < 10; ++i) {
            const LumaStats stats = plant.measure(tuner.exposureUs(), tuner.gainDb());
            const AeDecision decision = tuner.update(stats, 0.0);
            if (decision.apply) {
                ++continuous_applies;
            }
        }
        CHECK_MSG(continuous_applies > 0,
                  "continuous mode stopped tuning; oneshot lock leaked into it");
        plant.scene = 1.0;
    }

    // --- rerun_on_sustained_saturation: opt-in, bounded re-locks. -----------
    {
        AutoExposureConfig cfg;
        cfg.enabled = true;
        cfg.mode = "oneshot";
        cfg.target_luma = 90.0;
        cfg.exposure_min_us = 2000.0;
        cfg.exposure_max_us = 25000.0;
        cfg.gain_max_db = 23.5;
        cfg.update_interval_ms = 1500;
        cfg.saturation_limit = 0.09;
        cfg.rerun_enabled = true;
        cfg.rerun_frac = 0.05;
        cfg.rerun_seconds = 5.0;  // 4 ticks at 1500 ms
        cfg.rerun_max = 2;

        AutoExposureController controller(cfg);
        Plant plant;
        controller.reset(2000.0, 0.0);
        auto lock_now = [&]() {
            for (int i = 0; i < 60 && !controller.locked(); ++i) {
                const LumaStats stats =
                    plant.measure(controller.exposureUs(), controller.gainDb());
                controller.update(stats, 0.0);
            }
            return controller.locked();
        };
        CHECK(lock_now());

        LumaStats bright;
        bright.p50 = 120.0;
        bright.mean = 118.0;
        bright.p99_sat = 0.08;  // sustained 8% clipping, > frac 5%
        bright.pixels = 52900;

        int reruns = 0;
        for (int attempt = 0; attempt < 4; ++attempt) {
            bool unlocked = false;
            for (int i = 0; i < 4; ++i) {
                const AeDecision decision = controller.update(bright, 0.0);
                if (decision.unlocked) {
                    unlocked = true;
                }
            }
            if (!unlocked) {
                continue;
            }
            ++reruns;
            CHECK(lock_now());
        }
        CHECK_MSG(reruns == 2, "rerun_of_sustained_saturation exceeded max_reruns");

        // With the trigger disabled, the same saturation never unlocks.
        AutoExposureConfig no_rerun = cfg;
        no_rerun.rerun_enabled = false;
        AutoExposureController fixed(no_rerun);
        fixed.reset(2000.0, 0.0);
        for (int i = 0; i < 60 && !fixed.locked(); ++i) {
            fixed.update(plant.measure(fixed.exposureUs(), fixed.gainDb()), 0.0);
        }
        CHECK(fixed.locked());
        for (int i = 0; i < 10; ++i) {
            CHECK(!fixed.update(bright, 0.0).unlocked);
        }
        CHECK(fixed.locked());
    }

}

TEST_MAIN("test_live_auto_exposure")
