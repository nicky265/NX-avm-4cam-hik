# DESIGN 07 — 可观测性与可靠性（P2 告警，P3 重启未做）

状态：P2 已完成并验证（/status、每秒 CSV、看门狗告警、温度/GPU、tools/status_probe.py）；
P3 的“真正重启流水线”未做，只保留 `setRestartCallback` 请求钩子，应用层当前仅记录。
接口冻结：`include/hikquad/live/stats.hpp` 未改（字段/签名保持 P1 冻结版），所有实现都在
`src/live/stats.cpp`；`apps/hik_quad_live.cpp` 只改了两行 `--help` 文案（stats/status/watchdog
接线沿用 P1 已有调用）。

## 1. 文件

| 文件 | 作用 |
| --- | --- |
| `src/live/stats.cpp` | 环形窗口、百分位、CSV、/status HTTP、看门狗、温度/GPU 全部实现（P1 存根替换） |
| `tests/test_stats.cpp` | 更新为 25 列 CSV + 真实 status server（原断言 "not implemented" 已删） |
| `tests/test_stats_ring.cpp` | 环形窗口/百分位/JSON/移动语义 |
| `tests/test_stats_csv.cpp` | 每秒一行、25 列、重启 append 单表头、按大小轮转 |
| `tests/test_stats_status.cpp` | 200/CORS/并发/stop/port 校验/bind 冲突 |
| `tests/test_stats_watchdog.cpp` | 4.6s 无帧 → `no_frames` + `fps_low`，5s 限频，`reportWatchdog` |
| `tools/status_probe.py` | 轮询 /status，校验字段，打印 fps/延迟/skew/告警，可写 probe CSV |
| `tools/status_bench.cpp` | recordFrame/snapshot/snapshotJson 微基准（输出 CPU%） |
| `config/live-dir07.json` | fullres + CPU 拼接 + display none + stats（csv `data/bench/stats.csv`, port 8081） |
| `config/live-dir07-nostats.json` | 同管线但 `stats.enabled=false`，开销 A/B 基线 |
| `config/live-dir07-display.json` | fullres + CPU 拼接 + display mjpeg 18082 + stats 18081，延迟口径交叉用 |
| `docs/DESIGN_07_OBSERVABILITY.md` | 本文 |

## 2. 时间戳口径（最重要，避免“假字段”）

`FrameRecord` 字段由应用在关键路径打点，全部是 `CLOCK_MONOTONIC_RAW` 域（epoch 纳秒只在
CSV 的 `timestamp` 列和 MJPEG 的 `X-Frame-Ts` 出现）。**没有**独立的 h2d/encode 字段：

| 指标 | 定义 | 起点 | 终点 | 含 / 不含 |
| --- | --- | --- | --- | --- |
| `capture_age_ms` | 采集延迟 | `FrameRecord.capture_ns`（最新一路帧的 host 收包时间） | 记录时刻（应用把 FrameRecord 交给 stats 前） | 不含同步/拼接；用于判断“采集→应用取走” |
| `stitch_ms` | 拼接延迟 | `stitch_begin_ns` | `stitch_end_ns` | **GPU 模式下包含 H2D / kernel / D2H**；CPU 模式是纯 CPU 拼接 |
| `display_ms` | 展示入队耗时 | `display_begin_ns`（进入 `DisplaySink::push`） | `display_end_ns`（push 返回） | 对 depth-1 latest-wins sink 只是**入队**耗时（本机实测 p50≈0.5ms），**不含** JPEG 编码、socket 发送、浏览器解码/显示 |
| `end_to_end_ms` | 内部端到端 | `capture_ns` | `display_end_ns`（push 返回） | = 采集 + 同步等待 + 拼接 + 入队；**不含** MJPEG 编码/网络/浏览器；近似关系 `e2e ≈ stitch + display + 应用开销`（实测偏差见 §6） |
| `skew_ms` | 四路配对 skew | `SyncedSet::skew_ms` 原样 | | replay videos 模式无真实设备时间戳，全为 0；真实相机才有意义 |
| `pairs_ok/pairs_failed` | 配对成功/失败帧数 | `recordFrame(pair_ok)` / `recordPairFailed()` | | 每次 `recordFrame(pair_ok=false)` 同时计失败一次 |
| `timeouts` | `waitFrameSet` 超时次数 | `recordTimeout()` | | 源 2s 无新帧时看门狗用 `no_frames` 判据，不依赖此计数 |
| `dropped_display` | sink 丢帧 | `recordFrame(display_dropped)` | | depth-1 latest-wins 的丢帧数 |
| `source_dropped` | 源丢帧 | `recordFrame(source_dropped)` | | 源侧统计（P2 只透传） |
| `queue`（CSV/JSON `display_drops_1s`） | 展示背压代理 | 最近 1s 的 `display_dropped` 增量 | | **冻结的 sink 契约不暴露真实队列深度**，depth-1 sink 下用“每秒丢帧数”近似 `queue>2` 判据；文档与告警文案均注明 proxy，不是伪造队列字段 |
| `camera_fps[i]` | 单路到达帧率 | `recordCameraFrame(i)` 的到达时刻环形窗口 | | 窗口默认 5s；不是相机链路内部 fps |
| `fps` | 管线帧率 | 本次运行 `frames / elapsed` | | 全局平均；看门狗 `fps_low` 用 tick 瞬时 fps（Δframes/Δt），二者口径不同已在告警文案里写“fps”值 |

**真正 glass-to-glass（相机曝光→浏览器看到）不在 stats 内部定义**，需要外部测量：
MJPEG sink 在 push 入口给每帧盖 `X-Frame-Ts`（epoch ns），`tools/display_probe.py`
算 `client_recv_wall - X-Frame-Ts`。两段拼起来：
`capture→client ≈ e2e_p50 + probe_p50 - display_p50`（换算示例见 §6）。
若要做“示波器/LED 级”真值，需要外部触发硬件，本环境未做（列为风险）。

## 3. 窗口与百分位

- 全局窗口固定容量 300 帧（`Stats::Config::window`，P1 冻结默认 300；传 0 也用 300）。
  环形覆盖最近 ≤300 个 `recordFrame`，CSV/JSON 的 `count` = 窗口内样本数（启动初期 <300）。
- 百分位为 **nearest-rank**（与 P1 定义一致，测试锁定）：
  `index = ceil(p*n) - 1`，夹到 `[0, n-1]`；空窗口返回全 0（count=0）。
- `max/mean` 同窗口同样本。全局计数器（frames/pairs/timeouts/drops）不受 300 限制。

## 4. `/status` HTTP 服务

- 纯 POSIX socket，无第三方库。绑定 `0.0.0.0:<status_port>`，`SO_REUSEADDR`，
  `accept` 用 200ms poll 便于停止；每个连接一个 detached worker，最多 16 个并发，
  连接 `SO_RCVTIMEO/SO_SNDTIMEO = 1s`，超时即关；stop 时 join accept 线程并等待 worker。
- 路由（GET/HEAD）：`/status`（JSON）、`/healthz`（纯文本 `ok`，健康判定请看 `/status`
  的 `healthy`/`alerts`）、`/`（简单 HTML 文本页，内嵌一次 /status fetch）；其他 404；
  非 GET/HEAD 405；OPTIONS 204（预检）。
  JSON 响应头固定带 `Access-Control-Allow-Origin: *`、`Cache-Control: no-store`、
  `Content-Type: application/json`。
- `port=0`/负数 = 关闭；`startStatusServer` 失败（端口非法、bind 失败、已在运行）返回
  `false` + 明确 `error` 文本，不崩、不影响主循环（应用只打印 warning）。
- JSON 字段名冻结（新增字段只增不改）：

```
elapsed_s, frames, pairs_ok, pairs_failed, dropped_display, timeouts, source_dropped,
fps,
capture_age_ms{ p50,p95,p99,max,mean,count },
stitch_ms{...}, display_ms{...}, end_to_end_ms{...}, skew_ms{...},
camera_frames[4], camera_fps[4], display_drops_1s, window,
system{ cpu_temp_c, gpu_temp_c, tj_temp_c, gpu_load_pct },
alerts[], alert_count, healthy,
watchdog{ enabled, tick_s, thresholds{ fps_min, fps_hold_s, camera_fps_min,
          pair_fail_pct, skew_p95_ms, queue_max, e2e_p95_ms, temp_max_c, stall_s } },
csv_path, csv_rows
```

示例（`curl -s localhost:8085/status`，fullres replay 60s 运行中）：

```json
{"elapsed_s":60.001,"frames":307,"pairs_ok":307,"pairs_failed":0,"dropped_display":0,
 "timeouts":0,"source_dropped":0,"fps":5.117,
 "stitch_ms":{"p50":70.021,"p95":113.969,...},"display_ms":{"p50":0.005,"p95":0.005,...},
 "end_to_end_ms":{"p50":70.045,"p95":113.995,...},"skew_ms":{"p50":0.0,...},
 "camera_frames":[308,308,308,308],"camera_fps":[5.80,5.80,5.80,5.80],
 "display_drops_1s":0,"window":300,
 "system":{"cpu_temp_c":54.06,"gpu_temp_c":51.69,"tj_temp_c":54.59,"gpu_load_pct":0.0},
 "alerts":["fps_low","camera_fps_low"],"alert_count":20,"healthy":false,
 "watchdog":{"enabled":true,"tick_s":1.0,"thresholds":{...}},
 "csv_path":"data/bench/stats60.csv","csv_rows":60}
```

（数字取自本次 60s 运行的 /status 末行：`window` 上限 300，`frames` 是全局计数）

## 5. 每秒 CSV

- 独立 ticker 线程，`wait_until(next += 1s)`，每秒写一行并 `flush`；open 时若文件非空
  **不写表头**，重启后继续 append（实测重启后仍只有一行表头）。目录自动创建。
- 25 列（顺序固定）：`timestamp,elapsed_s,fps,frames,pairs_ok,pairs_failed,timeouts,
  dropped,source_dropped,skew_p50_ms,skew_p95_ms,stitch_p50_ms,stitch_p95_ms,
  display_p50_ms,display_p95_ms,e2e_p50_ms,e2e_p95_ms,cam_frames_0..3,queue,
  cpu_temp_c,gpu_temp_c,gpu_load_pct`。
- 轮转可选：`HIKQ_STATS_CSV_ROTATE=off|hour|size`；`hour` 按 UTC 小时后缀
  `-YYYYMMDDHH`，`size` 超过 `HIKQ_STATS_CSV_MAX_BYTES`（默认 64MiB）后
  `-1,-2...`，轮转后新文件写表头。默认 off。

## 6. 看门狗、阈值、开销实测

### 6.1 阈值（默认值全部可通过环境变量覆盖）

| 告警 key | 判据 | 持续 | 默认阈值 | 环境变量 |
| --- | --- | --- | --- | --- |
| `no_frames` | 距最近一帧 > stall；启动后从未出帧时 `elapsed>stall`（受 grace） | 即时 | 2s | `HIKQ_STATS_STALL_S` |
| `fps_low` | tick 瞬时 fps < fps_min（启动 grace 内不报） | 5s | 18 | `HIKQ_STATS_FPS_MIN` / `HIKQ_STATS_FPS_HOLD_S` |
| `camera_fps_low` | 单路窗口 fps < cam_fps_min（至少出过一帧的相机） | 5s | 18（窗口 5s） | `HIKQ_STATS_CAM_FPS_MIN` / `HIKQ_STATS_CAM_FPS_WINDOW_S` |
| `pair_fail_rate` | 一个 tick 内配对失败率 > pct 且样本 ≥10 | 2s | 1% | `HIKQ_STATS_PAIR_FAIL_PCT` / `HIKQ_STATS_PAIR_HOLD_S` |
| `skew_p95` | 窗口 p95 > 阈值（样本 ≥20） | 即时 | 20ms | `HIKQ_STATS_SKEW_P95_MS` |
| `e2e_p95` | 窗口 p95 > 阈值（样本 ≥20） | 即时 | 250ms | `HIKQ_STATS_E2E_P95_MS` |
| `display_backpressure` | 最近 1s 丢帧 > queue_max（depth-1 代理，见 §2） | 即时 | 2/s | `HIKQ_STATS_QUEUE_MAX` |
| `temp_high` | CPU/GPU 最高温 > 阈值 | 即时 | 85°C | `HIKQ_STATS_TEMP_MAX_C` |
| 其他 | tick 周期（默认 1000ms）、启动 grace（5s）、同 key 日志限频（5s）、总开关 | | | `HIKQ_STATS_TICK_MS` / `HIKQ_STATS_STARTUP_GRACE_S` / `HIKQ_STATS_ALERT_INTERVAL_S` / `HIKQ_STATS_WATCHDOG` |

- 告警进入 `alerts[]` 后持续存在，条件消失后下一 tick 清空；`alert_count` 是累计触发次数
  （每次实际调用回调/打印 +1），限频只影响日志/回调频率，不影响 active 集合。
- `setWatchdogCallback` 被调用时**不持锁**；P2 的看门狗**不会**自动触发
  `setRestartCallback`（避免与 source/stitch/display 线程竞态）。app 注册的 restart
  回调目前只打印 `restart requested`；真正 stop/start 属 P3，见 §8。
- 温度：`/sys/class/thermal/thermal_zone*/temp` 按 `type` 取 cpu-thermal/gpu-thermal/tj-thermal；
  GPU load 依次尝试 `/sys/devices/gpu.0/load`、`/sys/devices/platform/gpu.0/load`、
  `/sys/class/devfreq/17000000.gpu/load`（per-mille /10），1s 缓存。本机 kernel 只有第三种
  且读数为 0，`gpu_load_pct` 因此恒 0.0（不伪造）。

### 6.2 开销

A/B（`--replay-dir data/replay/live1440 --stitch none --display none --duration 40`，
同一二进制、交替 2 轮，机器同时有其他 agent 构建，数值含噪声）：

| 运行 | user (s) | sys (s) | wall (s) | CPU% of 1 core |
| --- | --- | --- | --- | --- |
| stats on（csv+8083+watchdog）1 | 23.913 | 0.665 | 40.298 | 60.9 |
| stats on 2 | 23.274 | 0.721 | 40.202 | 59.7 |
| stats off 1 | 23.259 | 0.638 | 40.365 | 59.2 |
| stats off 2 | 23.590 | 0.706 | 40.315 | 60.3 |

- 合计 CPU：on (23.913+0.665+23.274+0.721)=48.573s / 80.5s wall；off 48.193s / 80.68s。
- 平均每 40s 运行：on 24.29 CPU-s，off 24.10 CPU-s → **+0.19 CPU-s / 40s ≈ 单核 0.48%，
  4 核整机 0.12%**；`%P` 口径 59.7%→60.3%（±0.6pp，在噪声内），**< 2%**。
- 微基准（`build-dir07/tools/status_bench --frames 200000 --snapshots 5000`）：
  `recordFrame+recordCameraFrame ≈ 0.18 µs/帧`（20fps 时 CPU 0.0004%），
  `snapshot() ≈ 61 µs`，`snapshotJson() ≈ 126 µs`（1Hz 轮询 ≈ 0.013% CPU；
  机器繁忙时同工具实测 0.39 µs / 184 µs / 380 µs / 0.038%，以较慢者作为保守上界）。
  CSV 1 行/s、watchdog 1 次/s 的成本可忽略。

### 6.3 延迟口径交叉验证（display_probe）

`config/live-dir07-display.json`（fullres + CPU 拼接 + MJPEG 18082 + /status 18081，
`--duration 45`）：

| 量 | p50 | p95 | p99 |
| --- | --- | --- | --- |
| stats `stitch_ms` | 77.08 | 114.96 | 127.40 |
| stats `display_ms`（push 入队） | 0.55 | 3.01 | 4.06 |
| stats `end_to_end_ms`（capture→push 返回） | 77.61 | 115.53 | 127.95 |
| `display_probe.py`（X-Frame-Ts→client recv，不含拼接） | 28.75 | 55.47 | 71.74 |

- probe 118 帧、`seq_gaps=0`、`corrupt=0`、350 KiB/帧、4.71 fps。
- 合成 `capture→client ≈ 77.61 + 28.75 - 0.55 = 105.8ms`；三段口径互不重叠、可加。
- 自洽性：45 行 CSV 中 `|e2e_p50-(stitch_p50+display_p50)|` 最大 **1.94ms**，
  fullres+display none 的 60 行中最大 **0.43ms** → 内部时间戳口径一致。
- **未做**：LED/手机慢动作等外部真值（环境无触发硬件），`<20ms` 硬件级误差未验证，
  见 §8 风险。

## 7. 验证记录（可复现命令与真实输出）

```bash
# 构建（dir01 的 camera_source.hpp include 中途坏过一次，修复后全绿；不要用旧 build 下结论）
cmake -S . -B build-dir07 -DCMAKE_BUILD_TYPE=Release -DHIK_QUAD_ENABLE_CUDA=ON
cmake --build build-dir07 -j2
ctest --test-dir build-dir07 --output-on-failure
# -> 100% tests passed, 0 tests failed out of 14; 总 34.58s
#    其中 test_stats 2.21s, test_stats_csv 12.93s, test_stats_ring 0.01s,
#         test_stats_status 0.03s, test_stats_watchdog 2.32s

# 60s replay + 每秒 CSV + /status + 独立 probe
./build-dir07/hik_quad_live --config config/live-dir07.json --duration 60 \
    --stats-csv data/bench/stats60.csv --status-port 8085 &
python3 tools/status_probe.py --port 8085 --interval 1 --duration 45 \
    --csv data/bench/probe60.csv
curl -s http://127.0.0.1:8085/status | python3 -m json.tool
```

- `data/bench/stats60.csv`：60 行数据 + 1 行表头，25 列；`elapsed_s` 差值
  0.990–1.009s（均值 0.9998），无 >50ms 缺口；`csv_rows=60` 与 JSON 一致。
- `tools/status_probe.py`：46 次轮询 0 失败，字段校验全过，样例
  `t=48.1s fps=4.89 frames=235 ok=235 bad=0 to=0 drop=0 skew=0.00/0.00ms
   stitch=75.95/119.01ms disp=0.01/0.01ms e2e=75.97/119.03ms cam=6.40x4
   temp=53.6/51.3C gpu=0.0% alerts=[fps_low;camera_fps_low]`。
- 告警实测（应用内，非仅单测）：
  - 机器被其他 agent 构建拖慢时 fullres CPU 拼接 60s 运行触发
    `[watchdog] fps_low: fps 3.98 < 18.00 for >= 5.00s` 与
    `camera_fps_low`，每 5s 一条限频日志；`alerts[]` 实时可见，流量恢复后清空。
  - 停源注入：`LD_PRELOAD` 一次性把 replay pacer 的 `nanosleep` 拉长 3s（模拟源 2s 无帧），
    运行中 /status 轮询到 `alerts=["no_frames"]`，日志
    `[watchdog] no_frames: no new frames for 2.81s (stall threshold 2.00s)`，
    源恢复后下一 tick alerts 清空。**说明**：对 replay 后端直接 `SIGSTOP` 进程不能当停源用，
    恢复后 replay 会立刻补帧，看门狗 tick 看不到缺口；停源验证用上面的慢源注入/单测。
- 单测覆盖：环形窗口与百分位、JSON 字段与括号平衡、CSV 行数/列数/追加/轮转、
  /status 200+/404/405/并发/stop/bind 冲突、watchdog `no_frames`/`fps_low`/限频。

## 8. 未完成 / 风险 / 需要 lead 协调

1. **P3 真正重启未做**：`Stats` 提供 `setRestartCallback` 钩子，app 当前只打印
   `restart requested`。真正 stop/start 流水线会与 source 线程、stitch、display 竞态，
   建议 P3 用“请求-在循环安全点执行”的方式（主循环检查 atomic 标志后重建 source），
   或由 lead 决定是否在 app 层做。**未做**，不要在报告里当成已完成。
2. **显示队列 >2 判据是代理**：冻结 sink 契约只有 depth-1 latest-wins，没有队列深度；
   `display_backpressure` 用“每秒丢帧数/queue 列”代理并在文案里写明。若未来 sink 暴露
   真实深度，应新增字段而不是改语义。
3. **GPU load 不可读**：本机 `gpu_load_pct=0.0`（只有 devfreq load 且为 0）；
   `nvidia-smi`/tegrastats 可选方案未接（无外部依赖要求，未做）。
4. **外部延迟真值未测**：无 LED/示波器等触发，`<20ms` 外部误差未完成硬件级验证；
   已用 display_probe 做 push→client 与内部 e2e 的加法交叉（§6.3），并证明内部字段自洽。
5. **replay 的 skew=0**：replay videos 模式没有真实设备时间戳，skew 全 0 属预期；
   真实 1440@20 相机 skew P50≈38ms（dir01 实测）会触发 `skew_p95>20ms`，需真机验证一次
   告警是否过敏感（阈值来自 P2 派单，未改）。
6. **应用接线需求（lead 协调）**：`apps/hik_quad_live.cpp` 的 stats/status/watchdog 调用
   已存在（P1 预留），我只改了两行 help 文案；若 lead 要把 `reportWatchdog("shutdown")`
   之类接进退出路径、或把 watchdog 摘要写进最终 summary，需要 app 负责人改同一文件，
   请协调写入顺序以免与 dir04/dir05 的 app 改动冲突。
7. **status server 是单进程 best-effort**：最大 16 并发（超出排队），1s 读写超时，
   没有 TLS/鉴权；按 P2 需求（内网只读）设计，公网暴露需另加。
