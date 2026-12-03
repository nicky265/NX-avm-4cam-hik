#!/usr/bin/env bash
# P3 回放验收一键复跑（无需相机、无需显示器、无人值守）。
#
#   scripts/run_p3_acceptance.sh [BUILD_DIR] [OUT_DIR]
#     BUILD_DIR 默认 build-p3，OUT_DIR 默认 data/bench/p3/acceptance_<UTC时间戳>
#
# 覆盖：
#   1. bench_gpu（Bayer/BGR 稳态延迟、PSNR、显存增量）
#   2. data/replay/fullres + GPU 60s（fps / stitch / e2e / 丢帧）
#   3. data/replay/fullres + CPU 30s（对照）
#   4. data/replay/live1440 + stitch none 60s（采集+同步，20fps）
#   5. data/replay/sync1440 synced 20s（配对率 / skew / CSV / /status）
#   6. fullres + GPU + MJPEG 40s + display_probe 20s（浏览器链路 fps/延迟）
#
# 不做：真机（相机需 flock 串行，见 scripts/with_cameras.sh）、截图（headless Chrome）。
# 退出码：0 = 全部硬指标达标；1 = 有未达标项（明细见摘要）。
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
BUILD=${1:-$ROOT/build-p3}
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT=${2:-$ROOT/data/bench/p3/acceptance_$STAMP}
LIVE=$BUILD/hik_quad_live
mkdir -p "$OUT"
FAIL=0

say() { printf '\n\033[1m== %s ==\033[0m\n' "$*"; }
warn() { printf '\033[33m[FAIL] %s\033[0m\n' "$*"; FAIL=1; }
ok() { printf '\033[32m[ok] %s\033[0m\n' "$*"; }
need() { [[ -x "$1" ]] || { echo "missing binary: $1 (先构建 $BUILD)"; exit 2; }; }

for b in "$LIVE" "$BUILD/tools/bench_gpu"; do need "$b"; done
[[ -f "$ROOT/tools/display_probe.py" ]] || { echo "missing $ROOT/tools/display_probe.py"; exit 2; }
[[ -f "$ROOT/data/replay/fullres/cam0/cam0.mp4" ]] || { echo "missing replay: data/replay/fullres";  exit 2; }
[[ -f "$ROOT/data/replay/live1440/cam0.mp4" ]]     || { echo "missing replay: data/replay/live1440"; exit 2; }
[[ -d "$ROOT/data/replay/sync1440/frame_000" ]]    || { echo "missing replay: data/replay/sync1440"; exit 2; }

cd "$ROOT"
grab_fps()  { grep -o 'fps=[0-9.]*'        "$1" | head -1 | cut -d= -f2; }
grab_p()    { awk -v k="$1" '$1==k {for(i=1;i<=NF;i++) if($i=="p50=") {print $(i+1); exit}}' "$2"; }

say "1/6 bench_gpu 200 iters"
"$BUILD/tools/bench_gpu" --mode both --pinned 1 --iters 200 --warmup 20 > "$OUT/bench_gpu.txt" 2>&1 || warn "bench_gpu 运行失败"
BAYER=$(grep '^latency:' "$OUT/bench_gpu.txt" | sed -n '1p')
BAYER_P50=$(echo "$BAYER" | sed -n 's/.*P50=\([0-9.]*\).*/\1/p')
BAYER_P95=$(echo "$BAYER" | sed -n 's/.*P95=\([0-9.]*\) .*/\1/p')
BGR=$(grep '^latency:' "$OUT/bench_gpu.txt" | sed -n '2p')
BGR_P50=$(echo "$BGR" | sed -n 's/.*P50=\([0-9.]*\).*/\1/p')
BGR_P95=$(echo "$BGR" | sed -n 's/.*P95=\([0-9.]*\) .*/\1/p')
echo "Bayer P50=${BAYER_P50:-?} ms P95=${BAYER_P95:-?} ms | BGR P50=${BGR_P50:-?} ms P95=${BGR_P95:-?} ms"
python3 - "$BAYER_P50" "$BAYER_P95" "$BGR_P50" "$BGR_P95" <<'PY' && ok "bench_gpu(<=8ms)" || warn "bench_gpu 未达标"
import sys
p50, p95, bp50, bp95 = map(float, sys.argv[1:5])
print("Bayer %.2f/%.2f ms, BGR %.2f/%.2f ms (P50/P95); 20fps 预算 50 ms" % (p50, p95, bp50, bp95))
sys.exit(0 if (p95 <= 8.0 and bp95 <= 8.0) else 1)
PY

say "2/6 fullres + GPU 60s"
"$LIVE" --source replay --replay-dir data/replay/fullres --stitch gpu --display none \
        --duration 60 --status-port 18081 --stats-csv "$OUT/fullres_gpu.csv" > "$OUT/fullres_gpu.log" 2>&1 || warn "fullres+gpu 失败"
GPU_FPS=$(grab_fps "$OUT/fullres_gpu.log")
GPU_STITCH=$(grab_p stitch_ms "$OUT/fullres_gpu.log")
GPU_E2E=$(grab_p end_to_end_ms "$OUT/fullres_gpu.log")
GPU_DROP=$(grep -o 'dropped=[0-9]*' "$OUT/fullres_gpu.log" | head -1 | cut -d= -f2)
echo "fps=$GPU_FPS stitch_p50=$GPU_STITCH e2e_p50=$GPU_E2E dropped=$GPU_DROP"
# 注意：回放 4x3072 mp4 解码上限约 11 fps，且 10 Hz 节奏下 GPU 被 DVFS 降到 306 MHz，
# 管线内 stitch 约 16 ms（bench 稳态 5.3 ms）。因此此处只查 fps>=9 / dropped==0，
# 延迟硬门槛由 bench_gpu（P95<=8 ms）承担。
python3 - "$GPU_FPS" "${GPU_DROP:-0}" <<'PY' && ok "fullres+gpu" || warn "fullres+gpu 未达标"
import sys
fps, drop = float(sys.argv[1]), int(sys.argv[2])
ok = fps >= 9.0 and drop == 0
print("check: fps %.2f>=9 (decode-bound) and dropped %d==0" % (fps, drop))
sys.exit(0 if ok else 1)
PY

say "3/6 fullres + CPU 30s（对照）"
"$LIVE" --source replay --replay-dir data/replay/fullres --stitch cpu --display none \
        --duration 30 --stats-csv "$OUT/fullres_cpu.csv" > "$OUT/fullres_cpu.log" 2>&1 || warn "fullres+cpu 失败"
CPU_FPS=$(grab_fps "$OUT/fullres_cpu.log")
CPU_STITCH=$(grab_p stitch_ms "$OUT/fullres_cpu.log")
CPU_P95=$(awk '$1=="stitch_ms"{for(i=1;i<=NF;i++) if($i=="p95=") {print $(i+1); exit}}' "$OUT/fullres_cpu.log")
echo "fps=$CPU_FPS stitch_p50=$CPU_STITCH p95=$CPU_P95"
python3 - "$CPU_FPS" "$CPU_P95" <<'PY' && ok "fullres+cpu" || warn "fullres+cpu 未达标"
import sys
fps, p95 = float(sys.argv[1]), float(sys.argv[2])
ok = fps >= 5.0 and p95 <= 50.0
print("check: fps %.2f>=5 and stitch_p95 %.2f<=50" % (fps, p95))
sys.exit(0 if ok else 1)
PY

say "4/6 live1440 + none 60s"
"$LIVE" --source replay --replay-dir data/replay/live1440 --stitch none --display none \
        --duration 60 --status-port 18081 --stats-csv "$OUT/live1440.csv" > "$OUT/live1440.log" 2>&1 || warn "live1440 失败"
L1440_FPS=$(grab_fps "$OUT/live1440.log")
L1440_PAIRS=$(grep -o 'pairs_ok=[0-9]*' "$OUT/live1440.log" | head -1 | cut -d= -f2)
L1440_FAIL=$(grep -o 'pairs_failed=[0-9]*' "$OUT/live1440.log" | head -1 | cut -d= -f2)
echo "fps=$L1440_FPS pairs_ok=$L1440_PAIRS pairs_failed=$L1440_FAIL"
python3 - "$L1440_FPS" "${L1440_FAIL:-0}" <<'PY' && ok "live1440" || warn "live1440 未达标"
import sys
ok = float(sys.argv[1]) >= 19.0 and int(sys.argv[2]) == 0
sys.exit(0 if ok else 1)
PY

say "5/6 sync1440 synced 20s"
"$LIVE" --source replay --replay-dir data/replay/sync1440 --replay-mode synced --stitch none --display none \
        --duration 20 --status-port 18081 --stats-csv "$OUT/sync1440.csv" > "$OUT/sync1440.log" 2>&1 || warn "sync1440 失败"
S_PAIRS=$(grep -o 'pairs_ok=[0-9]*' "$OUT/sync1440.log" | head -1 | cut -d= -f2)
S_FAIL=$(grep -o 'pairs_failed=[0-9]*' "$OUT/sync1440.log" | head -1 | cut -d= -f2)
S_SKEW=$(grab_p skew_ms "$OUT/sync1440.log")
S_ROWS=$(( $(wc -l < "$OUT/sync1440.csv") - 1 ))
echo "pairs_ok=$S_PAIRS failed=$S_FAIL skew_p50=$S_SKEW csv_rows=$S_ROWS"
python3 - "$S_FAIL" "$S_SKEW" "$S_ROWS" <<'PY' && ok "sync1440" || warn "sync1440 未达标"
import sys
fail, skew, rows = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
ok = fail == 0 and 3.0 <= skew <= 20.0 and rows >= 18
print("check: failed==0, 3<=skew_p50<=20, csv_rows>=18")
sys.exit(0 if ok else 1)
PY

say "6/6 fullres + GPU + MJPEG + display_probe"
"$LIVE" --source replay --replay-dir data/replay/fullres --stitch gpu --display mjpeg \
        --duration 45 --status-port 18081 --stats-csv "$OUT/mjpeg.csv" > "$OUT/mjpeg.log" 2>&1 &
MJ_PID=$!
for _ in $(seq 1 30); do sleep 1; curl -sf http://127.0.0.1:8080/status >/dev/null 2>&1 && break; done
python3 "$ROOT/tools/display_probe.py" --url http://127.0.0.1:8080/stream --duration 20 \
        --json "$OUT/probe.json" > "$OUT/probe.txt" 2>&1 || warn "display_probe 失败"
curl -sf http://127.0.0.1:18081/status > "$OUT/status.json" 2>/dev/null || warn "/status 不可读"
curl -sf -o "$OUT/snapshot.jpg" http://127.0.0.1:8080/snapshot.jpg || true
wait $MJ_PID 2>/dev/null || true
P_FPS=$(grep -oE 'fps *: *[0-9.]+' "$OUT/probe.txt" | awk '{print $NF}' | head -1)
P_P95=$(grep -oE 'p95 [0-9.]+' "$OUT/probe.txt" | awk '{print $2}' | head -1)
echo "client_fps=$P_FPS latency_p95=$P_P95 ms"
python3 - "$P_FPS" "$P_P95" <<'PY' && ok "mjpeg" || warn "mjpeg 未达标"
import sys
ok = float(sys.argv[1]) >= 8.0 and float(sys.argv[2]) <= 200.0
print("check: fps>=8 (decode-bound) and latency_p95<=200")
sys.exit(0 if ok else 1)
PY

say "结果目录：$OUT"
{
  echo "fullres_gpu: fps=$GPU_FPS stitch_p50=$GPU_STITCH e2e_p50=$GPU_E2E dropped=$GPU_DROP"
  echo "fullres_cpu: fps=$CPU_FPS stitch_p50=$CPU_STITCH p95=$CPU_P95"
  echo "live1440:    fps=$L1440_FPS pairs_failed=$L1440_FAIL"
  echo "sync1440:    pairs_ok=$S_PAIRS failed=$S_FAIL skew_p50=$S_SKEW rows=$S_ROWS"
  echo "mjpeg:       client_fps=$P_FPS p95=$P_P95"
  echo "bench_gpu:   bayer_p50=$BAYER_P50 bayer_p95=$BAYER_P95 bgr_p50=$BGR_P50 bgr_p95=$BGR_P95"
} | tee "$OUT/SUMMARY.txt"
[[ $FAIL -eq 0 ]] && { echo; echo "P3 回放验收：全部达标"; exit 0; }
echo; echo "P3 回放验收：存在未达标项（见上）"; exit 1
