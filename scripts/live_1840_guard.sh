#!/usr/bin/env bash
# live_1840_guard.sh -- start-up guard for 4x1840x1840@20 live capture.
#
# Why: on this host the USB3 link between the VL822 hub and the four cameras can
# train into a bad equalizer state (see docs/DIAG_09_LIVE_VS_CAPTURE.md and
# docs/DIAG_09_REBOOT_RESULTS.md). In that state every 1840 frame is truncated
# to ~23-25% of its payload while 1760/1440 are unaffected, and only a USB
# re-enumeration (retraining the link) recovers.
#
# Design note: an early version ran a *separate* 5 s probe session before the
# long capture. That probe's camera close/open cycle perturbs the link and was
# itself the cause of a ~6 s truncation burst at the start of the long run
# (guard-cold1: probe clean, run 69 incomplete all within the first 6 s). The
# guard therefore keeps ONE capture session: it starts the long run, watches the
# first --warm seconds through the 1 Hz CSV + log, aborts and re-enumerates if
# that warm window is bad, and otherwise waits for the full run.
#
# MUST be invoked inside the camera lock (this script does NOT take the lock
# itself -- nesting scripts/with_cameras.sh would dead-lock):
#
#   timeout 900 scripts/with_cameras.sh scripts/live_1840_guard.sh --duration 600
#
# Exit codes: 0 = accepted pass (incomplete=0, or <=0.1% unless --strict)
#             2 = fail (no accepted run within the budget)
#             3 = usage / environment error
#
# 2026-12-04 decision (user chose option 1): the default acceptance is
# fps >= 19.5 AND incomplete <= 0.1% of frames (<=12/12000). Pass --strict to
# require incomplete == 0 and --full-retries N to re-run whole 600 s sessions.
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

DURATION=600
WARM_SECONDS=60
ATTEMPTS=4
FULL_RETRIES=0
STRICT=0
CONFIG="config/live.json"
BUILD_DIR="build-09-a"
OUT_DIR=""
PORTS="2-1.1 2-1.2 2-1.3 2-1.4"
FPS_MIN="19.5"          # 09 §6 acceptance threshold (whole run)
FPS_WARM_MIN="18.0"     # warm window threshold (abort + retry below this)
SLEEP_AFTER_ENUM=10

usage() {
    cat <<'EOF'
usage: scripts/live_1840_guard.sh [options]

  --duration SECONDS   capture length (default: 600)
  --warm SECONDS       warm-start window inspected inside the run (default: 60)
  --attempts N         hard cap on capture starts, warm-bad + full runs (default: 4)
  --full-retries N     full re-runs after a warm-good but non-strict run (default: 0)
  --strict             require incomplete == 0 (default accepts <=0.1% of frames)
  --fps-min FPS        whole-run acceptance fps (default: 19.5)
  --config PATH        live config (default: config/live.json)
  --build-dir PATH     build directory (default: build-09-a)
  --out DIR            artifact directory (default: data/diag09/guard-<timestamp>)

Each attempt re-enumerates the four camera ports, starts the capture, checks the
first --warm seconds (1 Hz CSV + log) and aborts early if that window is bad.
Run inside the camera lock:
  timeout 900 scripts/with_cameras.sh scripts/live_1840_guard.sh --duration 600
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --duration) DURATION="${2:?}"; shift 2 ;;
        --warm|--probe) WARM_SECONDS="${2:?}"; shift 2 ;;
        --attempts) ATTEMPTS="${2:?}"; shift 2 ;;
        --full-retries) FULL_RETRIES="${2:?}"; shift 2 ;;
        --strict) STRICT=1; shift ;;
        --fps-min) FPS_MIN="${2:?}"; shift 2 ;;
        --config) CONFIG="${2:?}"; shift 2 ;;
        --build-dir) BUILD_DIR="${2:?}"; shift 2 ;;
        --out) OUT_DIR="${2:?}"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "error: unknown argument: $1" >&2; usage >&2; exit 3 ;;
    esac
done

LIVE="$BUILD_DIR/hik_quad_live"
if [ ! -x "$LIVE" ]; then
    echo "error: $LIVE not found (build it first)" >&2
    exit 3
fi
if [ ! -f "$CONFIG" ]; then
    echo "error: config not found: $CONFIG" >&2
    exit 3
fi
if [ "$WARM_SECONDS" -ge "$DURATION" ]; then
    WARM_SECONDS=$(( DURATION / 4 ))
    echo "warning: warm window clamped to ${WARM_SECONDS}s" >&2
fi

STAMP="$(date +%Y%m%dT%H%M%S)"
if [ -z "$OUT_DIR" ]; then
    OUT_DIR="data/diag09/guard-$STAMP"
fi
mkdir -p "$OUT_DIR"

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$OUT_DIR/guard.log"; }

# --- helpers ---------------------------------------------------------------

count_cameras() { lsusb 2>/dev/null | grep -c '2bdf:0001' || true; }

count_incomplete() { grep -c 'dropped an incomplete' "$1" 2>/dev/null || true; }

# Count only mid-capture truncations. Incomplete frames inside the final ~1.5 s
# are a shutdown artifact (the app releases two in-flight buffers on stop), not
# a link-quality signal.
count_midrun_incomplete() {
    awk -v margin=1.5 '
        function secs(ts,  a) { split(ts, a, "[:.]"); return a[1]*3600 + a[2]*60 + a[3] + a[4]/1000 }
        /^\[[0-9][0-9]:[0-9][0-9]:/ { ts = substr($1, 2, 12); if (!t0) t0 = secs(ts); tlast = secs(ts) }
        /dropped an incomplete/ && ts { inc[++n] = secs(ts) }
        /\[summary\]/ {
            for (i = 1; i <= NF; ++i) {
                if ($i ~ /^elapsed=/) { e = substr($i, 9); sub(/s$/, "", e) }
            }
        }
        END {
            if (!t0) { print 0; exit }
            if (!e) e = tlast - t0
            c = 0
            for (i = 1; i <= n; ++i) if (inc[i] - t0 < e - margin) c++
            print c
        }' "$1" 2>/dev/null | tail -1
}

parse_run_log() {
    awk '/\[summary\] frames=/ {
        for (i = 1; i <= NF; ++i) {
            if ($i ~ /^fps=/) { fps = substr($i, 5) }
            if ($i ~ /^frames=/) { frames = substr($i, 8) }
        }
        print fps, frames
        exit
    }' "$1" | tail -1
}

re_enumerate() {
    log "re-enumerating ports [$PORTS] (USB3 link retraining)"
    if ! sudo -n sh -c 'for p in '"$PORTS"'; do echo 0 > "/sys/bus/usb/devices/$p/authorized" 2>/dev/null; done; sleep 1; for p in '"$PORTS"'; do echo 1 > "/sys/bus/usb/devices/$p/authorized" 2>/dev/null; done'; then
        log "error: re-enumeration command failed (needs passwordless sudo)"
        return 1
    fi
    local waited=0
    while [ $waited -lt 10 ]; do
        if [ "$(count_cameras)" -eq 4 ]; then
            log "four cameras present after ${waited}s; settling ${SLEEP_AFTER_ENUM}s"
            sleep "$SLEEP_AFTER_ENUM"
            return 0
        fi
        sleep 1
        waited=$((waited + 1))
    done
    log "warning: only $(count_cameras)/4 cameras present after re-enumeration"
    sleep "$SLEEP_AFTER_ENUM"
    return 1
}

# warm_window_bad <log> <csv> <pid>
# A bad warm window means: no CSV yet, CSV fps < FPS_WARM_MIN, or any
# mid-run incomplete frame already logged (excluding shutdown artifacts, which
# cannot occur mid-run).
warm_window_bad() {
    local log_file="$1" csv_file="$2"
    if [ ! -s "$csv_file" ]; then
        return 0
    fi
    local fps
    fps="$(tail -1 "$csv_file" | awk -F, '{print $3}')"
    if [ -z "$fps" ]; then
        return 0
    fi
    if awk -v f="$fps" -v m="$FPS_WARM_MIN" 'BEGIN { exit !(f < m) }'; then
        log "warm window fps=$fps < $FPS_WARM_MIN"
        return 0
    fi
    local inc
    inc="$(count_incomplete "$log_file")"
    if [ "${inc:-0}" -gt 0 ]; then
        log "warm window already has $inc incomplete frame(s)"
        return 0
    fi
    return 1
}

stop_child() {
    local pid="$1"
    if kill -0 "$pid" 2>/dev/null; then
        kill -TERM "$pid" 2>/dev/null || true
        local waited=0
        while kill -0 "$pid" 2>/dev/null && [ $waited -lt 10 ]; do
            sleep 1
            waited=$((waited + 1))
        done
        if kill -0 "$pid" 2>/dev/null; then
            kill -KILL "$pid" 2>/dev/null || true
        fi
    fi
    wait "$pid" 2>/dev/null || true
}

# --- main ------------------------------------------------------------------

log "guard start: duration=${DURATION}s warm=${WARM_SECONDS}s attempts=${ATTEMPTS} config=$CONFIG out=$OUT_DIR"
cat /sys/module/usbcore/parameters/usbfs_memory_mb > "$OUT_DIR/usbfs_memory_mb.txt" 2>/dev/null || true
cat /proc/loadavg > "$OUT_DIR/loadavg.txt" 2>/dev/null || true
lsusb -t > "$OUT_DIR/lsusb-t.txt" 2>/dev/null || true
sudo -n dmesg 2>/dev/null | wc -l > "$OUT_DIR/dmesg-mark.txt" || true

ENGINEERING_ONLY=0
full_retries=0
attempt=1
while [ "$attempt" -le "$ATTEMPTS" ]; do
    log "attempt $attempt/$ATTEMPTS: re-enumerate, then ${DURATION}s capture (warm check first ${WARM_SECONDS}s; full_retries=${full_retries}/${FULL_RETRIES})"
    re_enumerate || log "warning: re-enumeration reported a problem; trying anyway"

    log_file="$OUT_DIR/run-$attempt.log"
    csv_file="$OUT_DIR/run-$attempt.csv"
    date -Is > "$OUT_DIR/run-$attempt.start.txt"
    "$LIVE" --config "$CONFIG" --stitch none --display none \
        --duration "$DURATION" --stats-csv "$csv_file" > "$log_file" 2>&1 &
    child=$!

    sleep "$WARM_SECONDS"
    if kill -0 "$child" 2>/dev/null; then
        if warm_window_bad "$log_file" "$csv_file"; then
            log "attempt $attempt: warm start BAD; aborting and retrying"
            stop_child "$child"
            date -Is > "$OUT_DIR/run-$attempt.end.txt"
            echo -e "attempt-$attempt\twarm-bad\t$WARM_SECONDS" >> "$OUT_DIR/attempts.tsv"
            attempt=$((attempt + 1))
            continue
        fi
        log "attempt $attempt: warm start OK (fps=$(tail -1 "$csv_file" | awk -F, '{print $3}'), incomplete=0); waiting for the full run"
    fi

    wait "$child"
    rc=$?
    date -Is > "$OUT_DIR/run-$attempt.end.txt"

    read -r fps frames < <(parse_run_log "$log_file")
    fps="${fps:-0}"; frames="${frames:-0}"
    incomplete="$(count_midrun_incomplete "$log_file")"
    raw="$(count_incomplete "$log_file")"
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "attempt-$attempt" "$fps" "$frames" "$incomplete" "$raw" "$rc" >> "$OUT_DIR/attempts.tsv"
    log "attempt $attempt result: fps=$fps frames=$frames incomplete=$incomplete raw_incomplete=$raw rc=$rc"

    strict=0
    if [ "$rc" -eq 0 ] && awk -v f="$fps" -v m="$FPS_MIN" 'BEGIN { exit !(f >= m) }' && [ "${incomplete:-0}" -eq 0 ]; then
        strict=1
    fi
    engineering=0
    if [ "$rc" -eq 0 ] && awk -v f="$fps" -v m="$FPS_MIN" 'BEGIN { exit !(f >= m) }' && [ "${incomplete:-0}" -gt 0 ]; then
        # 0.1% of the frames of this run (600 s -> 12 of 12000).
        if awk -v i="$incomplete" -v f="$frames" 'BEGIN { exit !(f > 0 && i <= f / 1000.0) }'; then
            engineering=1
        fi
    fi

    if [ "$strict" -eq 1 ]; then
        log "PASS (strict): ${DURATION}s capture fps=$fps >= $FPS_MIN, incomplete=0"
        exit 0
    fi

    if [ "$engineering" -eq 1 ] && [ "$STRICT" -eq 0 ]; then
        log "PASS (engineering <=0.1%): ${DURATION}s capture fps=$fps >= $FPS_MIN, incomplete=$incomplete/$frames"
        exit 0
    fi

    log "attempt $attempt: not accepted (fps=$fps incomplete=$incomplete rc=$rc engineering=$engineering strict=$STRICT); evidence kept: $log_file $csv_file"
    if [ "$full_retries" -lt "$FULL_RETRIES" ] && [ "$attempt" -lt "$ATTEMPTS" ]; then
        full_retries=$((full_retries + 1))
        [ "$engineering" -eq 1 ] && ENGINEERING_ONLY=1
        log "attempt $attempt: re-enumerating and re-running the full ${DURATION}s capture (full retry $full_retries/$FULL_RETRIES)"
        attempt=$((attempt + 1))
        continue
    fi
    [ "$engineering" -eq 1 ] && ENGINEERING_ONLY=1
    break
done

if [ "$ENGINEERING_ONLY" -eq 1 ]; then
    log "FAIL (--strict): best run had fps >= $FPS_MIN but incomplete > 0; no 0-incomplete run in the budget"
    exit 2
fi
log "FAIL: no accepted run within $ATTEMPTS attempts ($FULL_RETRIES full retries); logs kept in $OUT_DIR"
exit 2
