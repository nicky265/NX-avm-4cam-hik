# DESIGN-09: 每相机健康与全局健康（P2-C）

对应 `docs/TASKS_09.md` B 项与《09-四路USB采集测试问题与改进》§P2-C。目标是把
"总 fps 看起来还行" 和 "某一路实际在掉帧 / 持续截断 / 反复重连" 区分开，让失败
模式直接出现在 `/status` JSON、每秒 CSV 和 watchdog alerts 里。

旧的 `/status` 键、旧 CSV 前 25 列保持完全不变；新字段只做追加。

## 1. 数据流

```
camera_source.cpp (每路 cumulative 计数器)
   │  ChannelDiagnostics (frames/incomplete/timeouts/reconnects/incomplete_run/
   │                       last_transport/last_expected/open/failed/serial)
   ▼  capture::snapshotCameraChannels(source, &out)     ← 1 Hz，仅 CameraFrameSource
apps/hik_quad_live.cpp  (~1 s 节流)
   │  CameraHealth{index,serial,frames,...,open,failed,last_transport,last_expected}
   ▼  Stats::recordCameraHealth(std::vector<CameraHealth>, monotonic_ns = 0)
src/live/stats.cpp  health_mutex 保护的健康模型
   │  · 每路 1 s 采样历史（最多 130 s / 160 条）
   │  · 5 s fps 窗口、5 s incomplete 比例、60 s reconnect 窗口
   │  · last_complete_age、open=false 持续时长、transport 固定的截断持续时长
   ▼
Stats::snapshot() → /status JSON ; 1 s CSV row ; watchdog alerts
```

`ReplayFrameSource` 没有采集通道，`snapshotCameraChannels` 返回 `false`，应用侧
不喂样本，因此 replay 下 `"cameras":[]`、`"health":{"state":"healthy",...}`，旧
行为不受影响。

## 2. 每相机结构 `CameraHealth`

`include/hikquad/live/stats.hpp`：

| 字段 | 含义 |
| --- | --- |
| `index` / `serial` | 相机序号、序列号 |
| `frames` | 累计成帧数（跨重连不清零） |
| `fps` | 最近 `CAM_FPS_WINDOW_S`（默认 5 s）窗口内的 fps |
| `incomplete` / `incomplete_run` | 累计 incomplete 帧数 / 当前连续截断长度 |
| `timeouts` / `grab_errors` | 累计取流超时 / 抓取错误 |
| `reconnects` / `watchdog_reconnects` | 累计软重连 / watchdog 触发重连 |
| `open` / `failed` | 当前是否 open / 是否处于 failed 状态 |
| `last_transport` / `last_expected` | 最近一次截断的 transport / expected 字节数 |
| `last_complete_age_ms` | 距最近一次 `frames` 增长的时间（ms）；`-1` 表示尚无样本 |

`last_complete_age_ms` 由 Stats 在每次 1 Hz 采样时根据 `frames` 是否增长推断，
分辨率 1 s，不修改 `camera_source.cpp`（capture 侧目前没有暴露 "最近完整帧时间戳"）。

## 3. 全局健康判定

状态：`healthy` / `degraded` / `storm`。

逐路采集以下 reasons（每条都带 `camN` 前缀）：

| reason | 条件（默认） | 证据 |
| --- | --- | --- |
| fps 低 | 5 s 窗口 fps < `CAM_FPS_MIN`=18，且窗口 ≥2.5 s | 09 §3.4 单路掉到 10 fps |
| incomplete 高 | 5 s 窗口 incomplete / (frames+incomplete) > `INCOMPLETE_PCT`=1% 且 ≥20 次尝试 | 09 cam0 600 s 8185 incomplete |
| reconnect 多 | 60 s 窗口内 `max(reconnects, watchdog_reconnects)` 增量 > `CAM_RECONNECT_MAX`=3 | 09 60 s 177 次软重连 |
| open=false | 连续 `open=false` > `OPEN_FALSE_S`=2 s | 相机掉线 |
| 固定截断 | `incomplete_run>0`、transport/expected 均 >0 且连续 `TRUNC_HOLD_S`=3 s 不变 | cam0 transport=826132 expected=3385600 |

全局：

1. 任一路有 reason → `degraded`；
2. ≥2 路同时有 reason，或任一路 60 s 重连增量 > `CAM_RECONNECT_STORM`=9 → `storm`；
3. 否则 `healthy`。

`health.reasons` 同时保留触发的逐路明细和 storm 汇总原因。健康状态变化由
watchdog 线程镜像为 `health_degraded` / `health_storm` 两个 alert key，沿用
`ALERT_INTERVAL_S`（默认 5 s）同 key 限频，并在应用 stderr 打印
`[watchdog] degraded camera health: ...`。

## 4. `/status` 新增 JSON

```json
"cameras": [
  {
    "index": 0, "serial": "DA1234567",
    "frames": 6200, "fps": 10.28,
    "incomplete": 8185, "timeouts": 243,
    "reconnects": 177, "watchdog_reconnects": 177,
    "grab_errors": 0, "incomplete_run": 0,
    "open": true, "failed": false,
    "last_transport": 826132, "last_expected": 3385600,
    "last_complete_age_ms": 12.0
  }
],
"health": {"state": "degraded", "reasons": ["cam0 fps 10.28 < 18 (5.0s window)"]},
```

- 旧键（`fps`、`capture_age_ms`/`stitch_ms`/`display_ms`/`end_to_end_ms`/`skew_ms`、
  `camera_frames`、`camera_fps`、`alerts`、`watchdog` 等）全部保留；
- `watchdog.thresholds` 追加 `incomplete_pct`、`cam_reconnect_max`、
  `cam_reconnect_storm`、`open_false_s`、`trunc_hold_s`；
- 没有健康样本（replay/启动初期）时 `cameras` 为 `[]`。

## 5. CSV 追加列

前 25 列顺序、含义、1 s 行频不变；之后每路追加 6 列，最后追加 `health_state`：

```
...,gpu_load_pct,
cam0_fps,cam0_incomplete,cam0_timeouts,cam0_reconnects,cam0_open,cam0_last_complete_age_ms,
cam1_fps,cam1_incomplete,cam1_timeouts,cam1_reconnects,cam1_open,cam1_last_complete_age_ms,
cam2_fps,cam2_incomplete,cam2_timeouts,cam2_reconnects,cam2_open,cam2_last_complete_age_ms,
cam3_fps,cam3_incomplete,cam3_timeouts,cam3_reconnects,cam3_open,cam3_last_complete_age_ms,
health_state
```

- 总计 25 + 24 + 1 = 50 列；无该路样本时 6 列留空（列数稳定）；
- `open` 写 `1`/`0`；`last_complete_age_ms` 无样本时留空；
- 旧脚本/旧测试按前 25 列读取仍可用；`tests/test_stats*.cpp` 已同步到 50 列。

## 6. 配置（环境变量）

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `HIKQ_STATS_CAM_FPS_MIN` | 18 | 每路 fps 下限 |
| `HIKQ_STATS_CAM_FPS_WINDOW_S` | 5 | 每路 fps 窗口 |
| `HIKQ_STATS_INCOMPLETE_PCT` | 1.0 | incomplete 占尝试次数比例上限（%）；`0` 关闭 |
| `HIKQ_STATS_CAM_RECONNECT_MAX` | 3 | 单路 60 s 重连增量上限 |
| `HIKQ_STATS_CAM_RECONNECT_STORM` | 9 | 任一窗口内重连增量达到即 storm |
| `HIKQ_STATS_RECONNECT_WINDOW_S` | 60 | 重连统计窗口 |
| `HIKQ_STATS_OPEN_FALSE_S` | 2 | open=false 持续多久算 degraded |
| `HIKQ_STATS_TRUNC_HOLD_S` | 3 | 固定截断持续多久算 degraded |

旧 `HIKQ_STATS_CAM_FPS_MIN` 同时影响旧的每路 fps watchdog 告警，语义不变。

## 7. 兼容性与测试

- `stats.hpp` 只追加类型/字段/方法，既有 `StatsSnapshot` 字段名与语义不变；
- JSON/CSV 只追加，`healthy == (alerts.empty())` 约定不变；
- `tests/test_stats_health.cpp` 用注入的 monotonic ns 覆盖：
  healthy→degraded→storm 演进、20/10 fps、600 s 8185 incomplete、60 s 177 reconnect、
  last_complete_age、open=false、固定截断与 transport 变化复位、JSON/CSV 兼容；
- 旧 `test_stats` / `test_stats_csv` / `test_stats_status` / `test_stats_watchdog` 同步
  断言 50 列与新可选键后保持通过。

## 8. Replay 验证

```bash
./build-09-b/apps/hik_quad_live --source replay --replay-dir data/replay/live1440 \
  --stitch none --display none --duration 10 \
  --stats-csv /tmp/stats09.csv --status-port 18091
curl -s http://127.0.0.1:18091/status | python3 -m json.tool | head -40
```

预期：`cameras` 为 `[]`（replay 无通道诊断），`health.state=healthy`，旧键完整；
CSV 每秒一行、50 列。

## 9. 已知限制

- 相机路数固定 4（与现有 `camera_frames[4]`、CSV 列一致）；
- 采样 1 Hz，`last_complete_age_ms` 分辨率为 1 s，单帧抖动看不到；
- 计数器由 capture 进程生命周期累计，进程重启后归零；
- `reconnects` 与 `watchdog_reconnects` 取 60 s 窗口内的较大增量，避免双计；
- 健康判定只在收到样本时重算；watchdog tick 只镜像最新状态。
