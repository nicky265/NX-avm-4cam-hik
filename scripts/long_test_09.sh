#!/usr/bin/env bash
# long_test_09.sh -- 09 长测驱动（capture / live，冷启动 N 次，日志可复查）
#
# 设计约束（docs/DIAG_09_TESTPLAN.md）：
#   * 5 s 只冒烟，10 min 才算稳定；关键配置 3 次冷启动取最差。
#   * 相机由 scripts/with_cameras.sh 的 flock 独占；每轮都加 timeout 兜底。
#   * 失败不提前退出：某轮 FAIL 仍然继续跑完剩余冷启动，最终汇总里标 FAIL。
#   * --dry-run 只打印命令与生成的配置；--replay 用 data/replay/live1440，
#     不占相机，只验证参数拼装与日志/CSV 解析链路。
#
# 用法：
#   scripts/long_test_09.sh --mode capture --width 1840 --height 1840 \
#     --offset-x 616 --offset-y 104 --fps 20 --duration 600 --cold-starts 3 \
#     --out data/diag09/run-capture
#
#   scripts/long_test_09.sh --mode live ... --out data/diag09/run-live
#   scripts/long_test_09.sh --mode live --replay --duration 10 --cold-starts 2
#
# 退出码：0 = 全部轮次 PASS（replay 为 SELFTEST_PASS）；1 = 至少一轮 FAIL；
#         2 = 参数/环境错误。

set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
cd "$ROOT"

MODE=""
WIDTH=1840
HEIGHT=1840
OFFSET_X=616
OFFSET_Y=104
FPS=20
DURATION=600
COLD_STARTS=3
COLD_GAP=10
OUT=""
BUILD_DIR="$ROOT/build-dir07"
REPLAY=0
DRY_RUN=0
SERIALS=""
EXPOSURE_US=15000
GAIN_DB=10
MIN_LIVE_FPS=19.5
MIN_CAPTURE_RATIO=0.99
MAX_INCOMPLETE=0
MAX_RECONNECTS=0
REPLAY_DIR="$ROOT/data/replay/live1440"
TIMEOUT_S=0

die() { echo "long_test_09: $*" >&2; exit 2; }

usage() {
  sed -n '2,30p' "$0" | sed 's/^# \{0,1\}//'
}

need_value() { [[ $# -ge 2 ]] || die "missing value for $1"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) need_value "$@"; MODE="$2"; shift 2 ;;
    --mode=*) MODE="${1#*=}"; shift ;;
    --width) need_value "$@"; WIDTH="$2"; shift 2 ;;
    --width=*) WIDTH="${1#*=}"; shift ;;
    --height) need_value "$@"; HEIGHT="$2"; shift 2 ;;
    --height=*) HEIGHT="${1#*=}"; shift ;;
    --offset-x) need_value "$@"; OFFSET_X="$2"; shift 2 ;;
    --offset-x=*) OFFSET_X="${1#*=}"; shift ;;
    --offset-y) need_value "$@"; OFFSET_Y="$2"; shift 2 ;;
    --offset-y=*) OFFSET_Y="${1#*=}"; shift ;;
    --fps) need_value "$@"; FPS="$2"; shift 2 ;;
    --fps=*) FPS="${1#*=}"; shift ;;
    --duration) need_value "$@"; DURATION="$2"; shift 2 ;;
    --duration=*) DURATION="${1#*=}"; shift ;;
    --cold-starts) need_value "$@"; COLD_STARTS="$2"; shift 2 ;;
    --cold-starts=*) COLD_STARTS="${1#*=}"; shift ;;
    --cold-gap) need_value "$@"; COLD_GAP="$2"; shift 2 ;;
    --cold-gap=*) COLD_GAP="${1#*=}"; shift ;;
    --out) need_value "$@"; OUT="$2"; shift 2 ;;
    --out=*) OUT="${1#*=}"; shift ;;
    --build-dir) need_value "$@"; BUILD_DIR="$2"; shift 2 ;;
    --build-dir=*) BUILD_DIR="${1#*=}"; shift ;;
    --serials) need_value "$@"; SERIALS="$2"; shift 2 ;;
    --serials=*) SERIALS="${1#*=}"; shift ;;
    --exposure-us) need_value "$@"; EXPOSURE_US="$2"; shift 2 ;;
    --exposure-us=*) EXPOSURE_US="${1#*=}"; shift ;;
    --gain-db) need_value "$@"; GAIN_DB="$2"; shift 2 ;;
    --gain-db=*) GAIN_DB="${1#*=}"; shift ;;
    --min-live-fps) need_value "$@"; MIN_LIVE_FPS="$2"; shift 2 ;;
    --min-live-fps=*) MIN_LIVE_FPS="${1#*=}"; shift ;;
    --min-capture-ratio) need_value "$@"; MIN_CAPTURE_RATIO="$2"; shift 2 ;;
    --min-capture-ratio=*) MIN_CAPTURE_RATIO="${1#*=}"; shift ;;
    --max-incomplete) need_value "$@"; MAX_INCOMPLETE="$2"; shift 2 ;;
    --max-incomplete=*) MAX_INCOMPLETE="${1#*=}"; shift ;;
    --max-reconnects) need_value "$@"; MAX_RECONNECTS="$2"; shift 2 ;;
    --max-reconnects=*) MAX_RECONNECTS="${1#*=}"; shift ;;
    --timeout-s) need_value "$@"; TIMEOUT_S="$2"; shift 2 ;;
    --timeout-s=*) TIMEOUT_S="${1#*=}"; shift ;;
    --replay) REPLAY=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --replay-dir) need_value "$@"; REPLAY_DIR="$2"; shift 2 ;;
    --replay-dir=*) REPLAY_DIR="${1#*=}"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown option: $1 (try --help)" ;;
  esac
done

[[ -n "$MODE" ]] || die "--mode capture|live is required"
[[ "$MODE" == capture || "$MODE" == live ]] || die "--mode must be capture or live"
if [[ "$REPLAY" -eq 1 && "$MODE" != live ]]; then
  die "--replay only supports --mode live (replay videos drive hik_quad_live)"
fi
for pair in "width:$WIDTH" "height:$HEIGHT" "offset-x:$OFFSET_X" \
            "offset-y:$OFFSET_Y" "duration:$DURATION" "cold-starts:$COLD_STARTS" \
            "cold-gap:$COLD_GAP" "max-incomplete:$MAX_INCOMPLETE" \
            "max-reconnects:$MAX_RECONNECTS"; do
  name=${pair%%:*}; value=${pair#*:}
  [[ "$value" =~ ^[0-9]+$ ]] || die "--$name must be an integer, got '$value'"
done
[[ "$FPS" =~ ^[0-9]+([.][0-9]+)?$ ]] || die "--fps must be numeric, got '$FPS'"
[[ "$EXPOSURE_US" =~ ^[0-9]+([.][0-9]+)?$ ]] || die "--exposure-us must be numeric"
[[ "$GAIN_DB" =~ ^[0-9]+([.][0-9]+)?$ ]] || die "--gain-db must be numeric"
[[ "$COLD_STARTS" -ge 1 ]] || die "--cold-starts must be >= 1"
[[ "$DURATION" -ge 1 ]] || die "--duration must be >= 1"
if [[ "$REPLAY" -eq 0 && "$COLD_GAP" -lt 10 ]]; then
  die "--cold-gap must be >= 10 s for camera runs (09 §P1-B cold-start rule)"
fi
if [[ "$DURATION" -lt 60 ]]; then
  echo "long_test_09: warning: --duration ${DURATION}s 只是冒烟；09 稳定结论要求 >= 600s" >&2
fi
if [[ "$REPLAY" -eq 0 && "$COLD_STARTS" -lt 3 ]]; then
  echo "long_test_09: warning: 09 关键配置要求 3 次冷启动，当前 ${COLD_STARTS}" >&2
fi

# ---------------------------------------------------------------------------
# binaries / output dir
# ---------------------------------------------------------------------------

CAP_BIN="$BUILD_DIR/hik_quad_capture"
LIVE_BIN="$BUILD_DIR/hik_quad_live"
if [[ "$DRY_RUN" -eq 0 || "$REPLAY" -eq 1 ]]; then
  if [[ "$MODE" == capture ]]; then
    [[ -x "$CAP_BIN" ]] || die "missing executable: $CAP_BIN (build first or --build-dir)"
  else
    [[ -x "$LIVE_BIN" ]] || die "missing executable: $LIVE_BIN (build first or --build-dir)"
  fi
fi
if [[ "$REPLAY" -eq 1 ]]; then
  [[ -d "$REPLAY_DIR" ]] || die "replay dir not found: $REPLAY_DIR"
fi

STAMP=$(date +%Y%m%dT%H%M%S)
if [[ -z "$OUT" ]]; then
  OUT="$ROOT/data/diag09/run-${MODE}-${WIDTH}x${HEIGHT}-${FPS}fps-${DURATION}s-$STAMP"
  [[ "$REPLAY" -eq 1 ]] && OUT="$ROOT/data/diag09/run-replay-${DURATION}s-$STAMP"
elif [[ "$OUT" != /* ]]; then
  OUT="$ROOT/$OUT"
fi

FRAMES=$(python3 -c "print(int(round(float('${FPS}') * ${DURATION})))")
if [[ "$TIMEOUT_S" -eq 0 ]]; then
  TIMEOUT_S=$((DURATION + 120))
fi

if [[ "$SERIALS" == "" ]]; then
  SERIALS=$(python3 - "$ROOT/config/live.json" <<'PY' 2>/dev/null || true
import json, sys
try:
    cfg = json.load(open(sys.argv[1]))
    cam = cfg.get("camera") or cfg.get("capture") or {}
    serials = cam.get("serials") or []
    print(",".join(serials))
except Exception:
    pass
PY
)
fi
[[ -n "$SERIALS" ]] || SERIALS="DB3391027,DB3391030,DB3391045,DB3391073"
IFS=',' read -r -a SERIAL_LIST <<< "$SERIALS"
[[ "${#SERIAL_LIST[@]}" -ge 1 ]] || die "empty --serials"
CAMERA_COUNT=${#SERIAL_LIST[@]}

# ---------------------------------------------------------------------------
# config generators (python3 stdlib only)
# ---------------------------------------------------------------------------

write_capture_config() {
  local path=$1
  WIDTH="$WIDTH" HEIGHT="$HEIGHT" OFFSET_X="$OFFSET_X" OFFSET_Y="$OFFSET_Y" \
  FPS="$FPS" EXPOSURE_US="$EXPOSURE_US" GAIN_DB="$GAIN_DB" \
  SERIALS="$SERIALS" FRAMES="$FRAMES" CAPTURE_COUNT="$CAMERA_COUNT" \
  python3 - "$path" <<'PY'
import json, os, sys

path = sys.argv[1]
serials = [item for item in os.environ["SERIALS"].split(",") if item]
cameras = []
for index, serial in enumerate(serials):
    cameras.append({
        "role": f"cam{index}",
        "serial": serial,
        "offset_x": int(os.environ["OFFSET_X"]),
        "offset_y": int(os.environ["OFFSET_Y"]),
        "exposure_us": float(os.environ["EXPOSURE_US"]),
        "gain_db": float(os.environ["GAIN_DB"]),
    })
config = {
    "capture": {"frames": int(os.environ["FRAMES"]), "software_trigger": False},
    "usb": {
        "image_node_num": 8,
        "usb_transfer_ways": 8,
        "usb_transfer_size": 1048576,
        "grab_timeout_ms": 3000,
        "grab_strategy": "OldestFirst",
    },
    "defaults": {
        "width": int(os.environ["WIDTH"]),
        "height": int(os.environ["HEIGHT"]),
        "frame_rate": float(os.environ["FPS"]),
        "frame_rate_enable": True,
        "pixel_format": "BayerRG8",
        "exposure_us": float(os.environ["EXPOSURE_US"]),
        "gain_db": float(os.environ["GAIN_DB"]),
        "software_trigger": False,
    },
    "cameras": cameras,
}
text = json.dumps(config, ensure_ascii=False, indent=2) + "\n"
if path == "-":
    sys.stdout.write(text)
else:
    open(path, "w", encoding="utf-8").write(text)
PY
}

write_live_config() {
  local path=$1
  WIDTH="$WIDTH" HEIGHT="$HEIGHT" OFFSET_X="$OFFSET_X" OFFSET_Y="$OFFSET_Y" \
  FPS="$FPS" EXPOSURE_US="$EXPOSURE_US" GAIN_DB="$GAIN_DB" \
  SERIALS="$SERIALS" REPLAY_DIR="$REPLAY_DIR" CAMERA_COUNT="$CAMERA_COUNT" \
  REPLAY="$REPLAY" \
  python3 - "$path" <<'PY'
import json, os, sys

path = sys.argv[1]
serials = [item for item in os.environ["SERIALS"].split(",") if item]
config = {
    "source": "replay" if os.environ.get("REPLAY", "0") == "1" else "camera",
    "camera_count": int(os.environ["CAMERA_COUNT"]),
    "out_width": 2048,
    "out_height": 512,
    "stitch_backend": "cpu",
    "camera": {
        "width": int(os.environ["WIDTH"]),
        "height": int(os.environ["HEIGHT"]),
        "offset_x": int(os.environ["OFFSET_X"]),
        "offset_y": int(os.environ["OFFSET_Y"]),
        "fps": float(os.environ["FPS"]),
        "device_tick_hz": 1000000000.0,
        "pixel_format": "BayerRG8",
        "adc_bits": "Bits_12",
        "exposure_us": float(os.environ["EXPOSURE_US"]),
        "gain_db": float(os.environ["GAIN_DB"]),
        "software_trigger": False,
        "device_order": "usb_port",
        "image_node_num": 8,
        "usb_transfer_ways": 8,
        "usb_transfer_size": 1048576,
        "grab_timeout_ms": 3000,
        "grab_strategy": "OldestFirst",
        "serials": serials,
        "count": int(os.environ["CAMERA_COUNT"]),
    },
    "stitch": {"backend": "cpu", "out_width": 2048, "out_height": 512},
    "display": {"backend": "none", "out_path": "output/live.mp4",
                "port": 8080, "jpeg_quality": 80, "bitrate_bps": 6000000},
    "stats": {"enabled": True, "window": 300, "csv_path": "", "status_port": 0},
    "replay": {
        "dir": os.environ["REPLAY_DIR"],
        "mode": "auto",
        "realtime": True,
        "loop": False,
    },
    "calibration_dir": "../Calibration/2026-12-3_1",
    "status_port": 0,
}
text = json.dumps(config, ensure_ascii=False, indent=2) + "\n"
if path == "-":
    sys.stdout.write(text)
else:
    open(path, "w", encoding="utf-8").write(text)
PY
}

# ---------------------------------------------------------------------------
# environment capture
# ---------------------------------------------------------------------------

read_temps() {
  local zones=() zone type value
  for zone in /sys/devices/virtual/thermal/thermal_zone*; do
    [[ -r "$zone/type" && -r "$zone/temp" ]] || continue
    type=$(cat "$zone/type")
    value=$(cat "$zone/temp")
    zones+=("${type}=$((value / 1000))C")
  done
  printf '%s\n' "${zones[*]:-unknown}"
}

write_env_snapshot() {
  local phase=$1 dir="$OUT/env"
  {
    echo "phase=$phase"
    echo "date=$(date '+%Y-%m-%d %H:%M:%S %z')"
    echo "hostname=$(hostname)"
    echo "kernel=$(uname -srm)"
    echo "loadavg=$(cat /proc/loadavg)"
    echo "temps=$(read_temps)"
  } > "$dir/system-$phase.txt"
  git -C "$ROOT" rev-parse HEAD > "$dir/git.txt" 2>/dev/null || echo unknown > "$dir/git.txt"
  git -C "$ROOT" status --porcelain >> "$dir/git.txt" 2>/dev/null || true
  lsusb -t > "$dir/lsusb-t.txt" 2>&1 || true
  cat /sys/module/usbcore/parameters/usbfs_memory_mb > "$dir/usbfs-memory-mb.txt" 2>/dev/null || echo unknown > "$dir/usbfs-memory-mb.txt"
  {
    echo "loadavg=$(cat /proc/loadavg)"
    echo "meminfo:"; grep -E 'MemTotal|MemAvailable|SwapTotal' /proc/meminfo || true
    echo "nproc=$(nproc)"
  } > "$dir/loadavg-$phase.txt"
  if command -v tegrastats >/dev/null 2>&1; then
    timeout 6 tegrastats --interval 500 2>&1 | head -6 > "$dir/tegrastats-$phase.txt" || true
  else
    echo "tegrastats not found" > "$dir/tegrastats-$phase.txt"
  fi
  echo "$(read_temps)" > "$dir/thermal-zones-$phase.txt"
}

cleanup_binary_for_config() {
  local cfg=$1
  pkill -TERM -f -- "$cfg" 2>/dev/null || true
  sleep 1
  pkill -KILL -f -- "$cfg" 2>/dev/null || true
  sleep 0.2
}

# ---------------------------------------------------------------------------
# dry-run
# ---------------------------------------------------------------------------

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[dry-run] mode=$MODE replay=$REPLAY"
  echo "[dry-run] width=${WIDTH} height=${HEIGHT} offset=(${OFFSET_X},${OFFSET_Y}) fps=${FPS} duration=${DURATION}s"
  echo "[dry-run] cold_starts=${COLD_STARTS} cold_gap=${COLD_GAP}s frames=${FRAMES} timeout=${TIMEOUT_S}s"
  echo "[dry-run] serials=${SERIALS} count=${CAMERA_COUNT}"
  echo "[dry-run] out=$OUT (not created)"
  echo "[dry-run] build_dir=$BUILD_DIR"
  for ((n = 1; n <= COLD_STARTS; n++)); do
    index=$(printf '%02d' "$n")
    cfg="$OUT/configs/round-${index}-${MODE}.json"
    echo
    echo "[dry-run] ===== round ${n}/${COLD_STARTS} config ====="
    if [[ "$MODE" == live ]]; then
      write_live_config -
      cmd=(timeout --signal=TERM --kill-after=10s "${TIMEOUT_S}s" "$LIVE_BIN"
           --config "$cfg" --duration "$DURATION" --stitch none --display none
           --status-port 0 --stats-csv "$OUT/round-${index}.csv")
      [[ "$REPLAY" -eq 1 ]] && cmd+=(--source replay --replay-dir "$REPLAY_DIR"
                                    --replay-mode auto --realtime 1 --loop 0)
    else
      write_capture_config -
      cmd=(timeout --signal=TERM --kill-after=10s "${TIMEOUT_S}s" "$CAP_BIN"
           --config "$cfg" --frames "$FRAMES" --no-save)
    fi
    if [[ "$REPLAY" -eq 0 ]]; then
      cmd=(scripts/with_cameras.sh "${cmd[@]}")
    fi
    echo "[dry-run] ===== round ${n}/${COLD_STARTS} command ====="
    printf '[dry-run] '
    printf '%q ' "${cmd[@]}"
    printf '\n'
  done
  exit 0
fi

# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------

if [[ -e "$OUT" ]]; then
  if [[ -n "$(ls -A "$OUT" 2>/dev/null)" ]]; then
    die "output dir is not empty: $OUT (choose a new --out or remove it first)"
  fi
fi
mkdir -p "$OUT"/{env,configs,rounds}
write_env_snapshot start
USBFS_MB=$(cat /sys/module/usbcore/parameters/usbfs_memory_mb 2>/dev/null || echo 0)
if [[ "$REPLAY" -eq 0 && "${USBFS_MB:-0}" -lt 4000 ]]; then
  echo "long_test_09: warning: usbfs_memory_mb=${USBFS_MB} (<4000); 09 建议先跑 scripts/tune_usb.sh --apply" >&2
fi

STARTED_AT=$(date '+%Y-%m-%d %H:%M:%S')
GIT_REV=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)
GIT_DIRTY=0
[[ -n "$(git -C "$ROOT" status --porcelain 2>/dev/null || true)" ]] && GIT_DIRTY=1

ROUND_RCS=()
ROUND_VERDICTS=()
ANY_FAIL=0
FINALIZED=0

write_run_meta() {
  FINISHED_AT=$(date '+%Y-%m-%d %H:%M:%S') \
  python3 - "$OUT/run-meta.json" <<'PY'
import json, os, sys
meta = {
    "schema": 1,
    "tool": "long_test_09.sh",
    "started_at": os.environ.get("START_AT"),
    "finished_at": os.environ.get("FINISHED_AT"),
    "repo": os.environ.get("REPO"),
    "git_rev": os.environ.get("GIT_REV"),
    "git_dirty": os.environ.get("GIT_DIRTY") == "1",
    "mode": os.environ.get("MODE"),
    "replay": os.environ.get("REPLAY") == "1",
    "params": json.loads(os.environ.get("PARAMS", "{}")),
    "criteria": json.loads(os.environ.get("CRITERIA", "{}")),
    "command_template": os.environ.get("CMD_TEMPLATE"),
    "env_dir": "env",
}
open(sys.argv[1], "w", encoding="utf-8").write(
    json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
PY
}

finalize() {
  [[ "$FINALIZED" -eq 0 ]] || return 0
  FINALIZED=1
  # 兜底：正常/中断退出都按本轮配置清理自己的进程（不碰其他会话）
  for cfg in "$OUT"/configs/*.json; do
    [[ -e "$cfg" ]] || continue
    cleanup_binary_for_config "$cfg" || true
  done
  write_env_snapshot end
  {
    echo "# final residual check $(date '+%Y-%m-%d %H:%M:%S')"
    pgrep -af 'hik_quad_(live|capture)' || true
    echo "# our run configs:"
    for cfg in "$OUT"/configs/*.json; do
      [[ -e "$cfg" ]] || continue
      pgrep -af -- "$cfg" || true
    done
  } > "$OUT/env/residual-final.txt" 2>&1
  START_AT="$STARTED_AT" MODE="$MODE" REPLAY="$REPLAY" REPO="$ROOT" \
  GIT_REV="$GIT_REV" GIT_DIRTY="$GIT_DIRTY" \
  PARAMS=$(python3 - <<PY
import json
print(json.dumps({
    "width": int("$WIDTH"), "height": int("$HEIGHT"),
    "offset_x": int("$OFFSET_X"), "offset_y": int("$OFFSET_Y"),
    "fps": float("$FPS"), "duration_s": int("$DURATION"),
    "cold_starts": int("$COLD_STARTS"), "cold_gap_s": int("$COLD_GAP"),
    "frames": int("$FRAMES"), "timeout_s": int("$TIMEOUT_S"),
    "serials": "$SERIALS", "exposure_us": float("$EXPOSURE_US"),
    "gain_db": float("$GAIN_DB"), "replay_dir": "$REPLAY_DIR",
}, ensure_ascii=False))
PY
) \
  CRITERIA=$(python3 - <<PY
import json
print(json.dumps({
    "min_live_fps": float("$MIN_LIVE_FPS"),
    "min_capture_ratio": float("$MIN_CAPTURE_RATIO"),
    "max_incomplete": int("$MAX_INCOMPLETE"),
    "max_reconnects": int("$MAX_RECONNECTS"),
}))
PY
) \
  CMD_TEMPLATE="scripts/with_cameras.sh timeout ${TIMEOUT_S}s <binary> --config <round-config> ..." \
  write_run_meta
  python3 "$SCRIPT_DIR/summarize_long_test.py" --assemble-run "$OUT" || true
}

on_exit() {
  local rc=$?
  if [[ "$FINALIZED" -eq 0 ]]; then
    finalize || true
  fi
  exit "$rc"
}
trap on_exit EXIT

for ((n = 1; n <= COLD_STARTS; n++)); do
  index=$(printf '%02d' "$n")
  log="$OUT/round-${index}.log"
  cfg="$OUT/configs/round-${index}-${MODE}.json"
  csv=""
  if [[ "$MODE" == live ]]; then
    write_live_config "$cfg"
    csv="$OUT/round-${index}.csv"
  else
    write_capture_config "$cfg"
  fi

  load_start=$(cat /proc/loadavg)
  temp_start=$(read_temps)

  if [[ "$MODE" == live ]]; then
    cmd=(timeout --signal=TERM --kill-after=10s "${TIMEOUT_S}s" "$LIVE_BIN"
         --config "$cfg" --duration "$DURATION" --stitch none --display none
         --status-port 0 --stats-csv "$csv")
    if [[ "$REPLAY" -eq 1 ]]; then
      cmd+=(--source replay --replay-dir "$REPLAY_DIR" --replay-mode auto
            --realtime 1 --loop 0)
    fi
  else
    cmd=(timeout --signal=TERM --kill-after=10s "${TIMEOUT_S}s" "$CAP_BIN"
         --config "$cfg" --frames "$FRAMES" --no-save)
  fi
  if [[ "$REPLAY" -eq 0 ]]; then
    cmd=(scripts/with_cameras.sh "${cmd[@]}")
  fi
  cmd_text=$(printf '%q ' "${cmd[@]}")

  {
    echo "START $(date '+%Y-%m-%d %H:%M:%S')"
    echo "# round=${n}/${COLD_STARTS} mode=${MODE} replay=${REPLAY}"
    echo "# cmd: ${cmd_text}"
  } > "$log"

  round_start_human=$(date '+%Y-%m-%d %H:%M:%S')
  round_start_epoch=$(date +%s)
  set +e
  "${cmd[@]}" >> "$log" 2>&1
  rc=$?
  set -e
  round_end_epoch=$(date +%s)
  round_duration=$((round_end_epoch - round_start_epoch))
  printf 'EXIT=%s\nEND %s\n' "$rc" "$(date '+%Y-%m-%d %H:%M:%S')" >> "$log"

  cleanup_binary_for_config "$cfg"
  residual=$(pgrep -f -- "$cfg" 2>/dev/null | tr '\n' ',' || true)
  residual=${residual%,}
  timed_out=0
  [[ "$rc" -eq 124 || "$rc" -eq 137 ]] && timed_out=1

  verdict="PASS"
  [[ "$rc" -ne 0 ]] && verdict="FAIL"
  [[ "$timed_out" -eq 1 ]] && verdict="FAIL"
  if [[ "$MODE" == capture ]]; then
    # quick mechanical check; full check is redone by the Python assembler
    frames=$(grep -c '^frameset' "$log" || true)
    [[ "$frames" -lt "$FRAMES" ]] && verdict="FAIL"
    [[ "$(grep -c '^error:' "$log" || true)" -gt 0 ]] && verdict="FAIL"
  elif [[ "$REPLAY" -eq 1 ]]; then
    # Replay 只证明脚本链路可用，不套 09 稳定性门槛（与 assembler 一致）。
    fps=$(sed -n 's/^\[summary\] frames=[0-9]* elapsed=[0-9.]*s fps=\([0-9.]*\).*/\1/p' "$log" | tail -1)
    [[ -z "$fps" ]] && verdict="FAIL"
  else
    fps=$(sed -n 's/^\[summary\] frames=[0-9]* elapsed=[0-9.]*s fps=\([0-9.]*\).*/\1/p' "$log" | tail -1)
    if [[ -z "$fps" ]]; then
      verdict="FAIL"
    else
      awk -v f="$fps" -v m="$MIN_LIVE_FPS" 'BEGIN{exit !(f+0 >= m+0)}' || verdict="FAIL"
    fi
    inc=$(grep -c '^\[WARN\] incomplete frame from' "$log" || true)
    [[ "$inc" -gt "$MAX_INCOMPLETE" ]] && verdict="FAIL"
    rec=$(grep -c 'soft reconnect in' "$log" || true)
    [[ "$rec" -gt "$MAX_RECONNECTS" ]] && verdict="FAIL"
  fi
  [[ "$verdict" == FAIL ]] && ANY_FAIL=1
  ROUND_RCS+=("$rc")
  ROUND_VERDICTS+=("$verdict")

  ROUND_N="$n" ROUND_VERDICT="$verdict" ROUND_RC="$rc" \
  ROUND_TIMED_OUT="$timed_out" ROUND_DURATION="$round_duration" \
  ROUND_CMD="$cmd_text" ROUND_LOG="round-${index}.log" \
  ROUND_CSV="${csv#"$OUT"/}" ROUND_CONFIG="${cfg#"$OUT"/}" \
  ROUND_EXPECTED="$FRAMES" ROUND_LOAD_START="$load_start" \
  ROUND_LOAD_END="$(cat /proc/loadavg)" ROUND_TEMP_START="$temp_start" \
  ROUND_TEMP_END="$(read_temps)" ROUND_RESIDUAL="$residual" \
  ROUND_START_AT="$round_start_human" ROUND_END_AT="$(date '+%Y-%m-%d %H:%M:%S')" \
  python3 - "$OUT/rounds/round-${index}.json" <<'PY'
import json, os, sys
payload = {
    "round": int(os.environ["ROUND_N"]),
    "started_at": os.environ["ROUND_START_AT"],
    "ended_at": os.environ["ROUND_END_AT"],
    "verdict": os.environ["ROUND_VERDICT"],
    "exit_code": int(os.environ["ROUND_RC"]),
    "timed_out": os.environ["ROUND_TIMED_OUT"] == "1",
    "duration_s": int(os.environ["ROUND_DURATION"]),
    "command": os.environ["ROUND_CMD"],
    "log": os.environ["ROUND_LOG"],
    "stats_csv": os.environ["ROUND_CSV"] or None,
    "config": os.environ["ROUND_CONFIG"],
    "expected_frames": int(os.environ["ROUND_EXPECTED"]),
    "loadavg_start": os.environ["ROUND_LOAD_START"],
    "loadavg_end": os.environ["ROUND_LOAD_END"],
    "temp_start": os.environ["ROUND_TEMP_START"],
    "temp_end": os.environ["ROUND_TEMP_END"],
    "residual_pids": [p for p in os.environ["ROUND_RESIDUAL"].split(",") if p],
}
open(sys.argv[1], "w", encoding="utf-8").write(
    json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
PY

  echo "round ${n}/${COLD_STARTS}: ${verdict} (exit=${rc}, ${round_duration}s) log=${log}"

  if [[ "$n" -lt "$COLD_STARTS" ]]; then
    echo "round ${n}: cold-start gap ${COLD_GAP}s (camera reopened next round)" | tee -a "$log"
    sleep "$COLD_GAP"
  fi
done

finalize

if [[ "$ANY_FAIL" -ne 0 ]]; then
  echo "long_test_09: FAIL (see $OUT/summary.md)" >&2
  exit 1
fi
if [[ "$REPLAY" -eq 1 ]]; then
  echo "long_test_09: SELFTEST PASS (see $OUT/summary.md)"
else
  echo "long_test_09: PASS (see $OUT/summary.md)"
fi
exit 0
