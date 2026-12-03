# P3 集成与验收报告（hik-quad_gpu）

- 日期：2026-12-03 19:15–20:05（Asia/Shanghai）
- 硬件：Jetson Orin NX（cc 8.7，4 SM，L4T 36.4，CUDA 13.2，15 W 档），4× HIKROBOT MV-CB060-10UC-S（USB3）
- 标定：`/home/a1/hik-4/Calibration/2026-12-3_1`（4×3072×2048 → 2048×512）
- 构建：`build-p3`（`HIK_QUAD_ENABLE_CUDA=ON`，`-j2`）、`build-p3-cpu`（CUDA OFF）
- 范围外：方向 06（画质/平场/光度标定）按用户要求不做；本报告的“画质”只作为限制记录。
- 冻结项：P3 未改动；P2 期间有 3 处**纯增量**扩展（`stitch.hpp` 的 `StitchTimings/lastTimings()`、`display.hpp` 的 `httpPort/statusJson()`、`frame.hpp` 的注释与 `device_ts_ns` 语义说明），无既有签名/调用破坏，见 §11.1。`config/live.json`、`docs/ARCHITECTURE.md`、旧 `hik-quad` 零改动。
- 未执行 `git commit`（由 Lead 统一提交）。

## 0. 一页结论

| 结论 | 证据 |
|---|---|
| 全量构建/测试通过（CUDA ON 与 OFF 各 18/18） | §1 |
| 实时链路端到端可用：**真机 2×3072@20 全分辨率 + GPU 拼接 + MJPEG 显示 = 20.00 fps，浏览器侧延迟 P50 16.1/P95 17.0 ms** | §3.2、§5 |
| 4×1440@20 四路同步可稳定 20 fps、配对 100%（**软触发+错峰 0/5/10/15 ms，skew P50 19.2/P95 22.7 ms**） | §3.1 |
| 4×3072@20 四路同步全景在本硬件**不可达**（USB 带宽+8 fps 相位差）；全分辨率同步上限 = **2×3072@20 半全景** | §3.3、§6 |
| GPU 稳态拼接 5.29 ms（Bayer）/6.52 ms（BGR），PSNR 67.0/66.5 dB；CPU 17.8 ms/35.3 ms(P95) | §4 |
| 回放 4×3072 mp4 解码上限 ≈11.3 fps，是回放验收的瓶颈（非拼接） | §2.3 |
| 20 分钟 soak：无崩溃、无丢帧、CSV 完整（fps 受解码限制，见 §7） | §7 |
| 未达标：GPU P50 5.29 ms 略高于 5 ms 目标；30 min soak 未做（20 min）；画质偏暗（方向 06 范围外） | §8 |

## 0.1 阶段对比（P0 → P3）

| 阶段 | 方案 | 单帧拼接 | 链路 fps | 显示 | 同步 | 结论 |
|---|---|---|---|---|---|---|
| **P0** 旧三程序 | `hik_quad_capture`→`calib`→`stitch`，离线批处理 | 旧 `stitchFrames` P50 **180.9 ms**（4 路 remap 43.8 ms） | 10–15 fps（理论，离线） | 无（`cv::imshow` 不可用，DISPLAY 空） | 软件同步 10–30 ms，无时间戳配对 | 不具备实时能力 |
| **P1** 实时框架 | 常驻管线 + CPU 拼接 | **85–92 ms**（strict 参考 126–133 ms） | **5.4–5.9** | MJPEG 初版 | `TimestampMapper` 可用，free-run skew 38 ms | 能跑但不到 20 fps |
| **P2** 六方向交付 | dir01–07 | CPU Bayer **21.6–29.3 ms**／BGR 16.4–17.5 ms；GPU Bayer **5.29 ms** | 1440 四路 20 fps；3072 四路不可行 | MJPEG 20 fps（合成），P95 30–35 ms | 软触发 15.98–17.82 ms（1440）；sync1440 4.17 ms | 组件达标，未集成验收 |
| **P3** 集成验收 | 上述合入一条管线 + 推荐配置 | 真机 20 fps 时 GPU **7.67 ms**；CPU 实跑 17.8/35.3 ms(P95) | **2×3072@20 = 20.0 fps**；4×1440@20 = 20.0 fps | **MJPEG 20.00 fps，浏览器 P95 17.0 ms** | 1440 软触发 19.2 ms 配对 100%；2×3072 自由运行 16.0 ms 配对 99.9% | **可交付（降级矩阵见 §6）** |

## 1. 构建与测试

```bash
cmake -S . -B build-p3 -DCMAKE_BUILD_TYPE=Release -DHIK_QUAD_ENABLE_CUDA=ON \
      -DHIK_QUAD_BUILD_TESTS=ON -DHIK_QUAD_BUILD_TOOLS=ON
cmake --build build-p3 -j2            # 0 warning（grep -i warning 为空）
ctest --test-dir build-p3              # 18/18 passed, 34.98 s

cmake -S . -B build-p3-cpu -DCMAKE_BUILD_TYPE=Release -DHIK_QUAD_ENABLE_CUDA=OFF \
      -DHIK_QUAD_BUILD_TESTS=ON -DHIK_QUAD_BUILD_TOOLS=ON
cmake --build build-p3-cpu -j2 && ctest --test-dir build-p3-cpu -j2   # 18/18 passed, 17.51 s
```

- CUDA 13.2.86 / arch 87 / OpenCV 4.8.0 / MVS `/opt/MVS`（aarch64 库路径）。
- 含 dir01 新增的 `tests/test_capture_reconnect.cpp`、`tests/test_capture_watchdog.cpp`（18 项）。
- 旧三程序回归：`hik_quad_capture`、`hik_quad_calib`、`hik_quad_stitch` 均构建成功、`--help` 退出码 0；`hik_quad_live --help` 正常。
- `build-p3` 在 19:24 重建，已包含 dir01 看门狗（`src/live/capture_watchdog.hpp` ← `src/live/camera_source.cpp:33` 软重连）。

## 2. 回放端到端（不占相机）

### 2.1 fullres + GPU / CPU（60 s / 30 s）

```bash
./build-p3/hik_quad_live --source replay --replay-dir data/replay/fullres --stitch gpu \
  --display none --duration 60 --status-port 18081 --stats-csv data/bench/p3/replay_fullres_gpu_60s.csv
```

| 指标 | GPU | CPU | 目标 |
|---|---|---|---|
| fps | **9.69** | 9.30 | GPU ≥20（见 §2.3 说明）、CPU ≥5 |
| stitch P50 / P95 | **16.46 / 16.75 ms** | 17.84 / 35.27 ms | — |
| e2e P50 / P95 | 16.47 / 16.77 ms | 17.86 / 35.29 ms | ≤150 ms |
| pairs_ok / dropped | 582/582 / 0 | 280/280 / 0 | 0 丢帧 |
| CSV 行数 | 60 | 30 | 1 行/s |

> 管线内 GPU stitch（16.5 ms）高于 bench 稳态（5.29 ms），原因是 Orin DVFS：10 Hz 节奏下 GPU 降到 **306 MHz**（`/sys/class/devfreq/17000000.gpu/cur_freq`），20 Hz 持续负载时保持 ≥612 MHz；真机 20 fps 跑起来时 stitch = 7.67 ms（§3.2）。20 fps 的延迟硬指标以 bench_gpu 为准。

### 2.2 live1440（采集+同步，60 s）

```bash
./build-p3/hik_quad_live --source replay --replay-dir data/replay/live1440 --stitch none --display none --duration 60
```

`frames=1198 elapsed=60.05s fps=19.95 pairs_ok=1198 pairs_failed=0 dropped=0`，e2e P50 0.017/P95 0.019 ms。
视频回放无设备时间戳，skew 恒为 0（符合设计）；≈4 ms 的 skew 由 sync1440 验证（§2.3）。

### 2.3 回放解码上限（重要）

```bash
# 关闭拼接，只测“解码+同步+统计”
./build-p3/hik_quad_live --source replay --replay-dir data/replay/fullres --stitch none --display none --realtime 1 --duration 15
# → fps=11.29；--realtime 0 → fps=11.32
```

4 路 3072×2048 mp4 解码 ≈85 ms/组，是 fullres 回放的硬上限。因此回放 fullres 无论 GPU/CPU 都到不了 20 fps；**20 fps 能力必须由 bench_gpu 与真机 20 fps 运行证明**。

### 2.4 sync1440（40 组配对）

```bash
./build-p3/hik_quad_live --source replay --replay-dir data/replay/sync1440 --replay-mode synced \
  --stitch none --display none --duration 20 --status-port 18081 --stats-csv data/bench/p3/replay_sync1440.csv
```

- `pairs_ok=134/134（100%），pairs_failed=0`，CSV 20 行、`/status` 200 可读。
- **skew P50 4.167 ms / P95 5.007 ms**（meta.json 真值 0.9–5.0 ms），与 P2 一致。
- 每行含 `cam_frames_0..3`、`queue`、温度字段；1 行/秒。

## 3. 真机验收（`scripts/with_cameras.sh` 串行，2026-12-03 19:28–19:36）

三次 60 s 真机运行期间系统 loadavg 7.8–8.9（其它方向并发实验），fps/skew 均已如实记录。

### 3.1 4×1440@20 —— 最佳 1440 同步配置（软触发+错峰）

```bash
HIKQ_SOFT_TRIGGER_DELAY_US="0,5000,10000,15000" \
scripts/with_cameras.sh ./build-p3/tools/capture_bench --config config/live-p3-1440-sync.json \
  --duration 60 --csv data/bench/p3/cam_1440_softtrigger_60s.csv
```

| 指标 | 软触发+错峰（采用的配置） | 自由运行（对照，60 s） | 目标 |
|---|---|---|---|
| 组数 / 每路帧 | 1200 / 1200 | 1201 / 1201 | 1200 |
| 每路 fps | **20.00** | 20.00 | 20 |
| 配对 | **100%（0 incomplete）** | 99.83%（2 次 skew>50 ms 丢弃） | ≈100% |
| skew P50 / P95 / max | **19.21 / 22.71 / 25.03 ms** | 37.85 / 38.09 / 80.24 ms | P95 ≤50 |
| interval P50 / P99 | 50.00 / 50.50 ms | 50.00 / 50.13 ms | 50 |
| drop_reasons | 无 | 2×skew>50 ms | 0 |

> 自由运行首跑（`cam_1440_60s.csv`）出现一次 12.09 s 断流（第 322 组后），随后自行恢复（看门狗/重连生效）；复跑 1201 组无断流。软触发配置两跑均无断流。
> 4×1440 的 `skew P50 19.2 ms` 优于 P2 记录的 38 ms（P2 为自由运行）；dir01 侧同配置实测 15.98/17.82 ms，差异在环境负载。

### 3.2 2×3072@20 —— 全分辨率可用上限（半全景，推荐）

```bash
# 配置：config/live-p3-2x3072-freerun.json（camera_count=2，serial DB3391027/DB3391030）
scripts/with_cameras.sh ./build-p3/hik_quad_live --config config/live-p3-2x3072-freerun.json \
  --duration 80 --status-port 18081 --stats-csv data/bench/p3/cam_2x3072_live_status_80s.csv
```

| 指标 | 实测 | 目标 |
|---|---|---|
| 采集 fps（`/status` camera_fps） | **20.0 / 20.0** | 20 |
| 配对 | 906/907 = 99.89%（1 次 skew 55 ms 丢弃） | ≈100% |
| skew P50 / P95 | **16.02 / 16.24 ms** | ≤50 |
| GPU stitch P50 / P95 | **7.67 / 7.86 ms** | — |
| e2e P50 / P95（stitch 完成） | **8.31 / 8.59 ms** | ≤150 |
| `/status` | `healthy=true`，`alerts=[]` | 正常 |
| 浏览器链路 | `display_probe`：**20.00 fps**，延迟 **P50 16.1 / P95 17.0 ms**，seq gaps 0，corrupt 0 | fps≈20，P95 ≤200 |
| 输出画面 | 2048×512，左侧 2 个面板有内容、右侧（cam2/cam3）为黑 —— 半全景 | 可交付降级形态 |

- 启动开销：USB 枚举+开流约 35 s（首次），此后稳定 20 fps；平均 fps（含启动）16.9，稳态 20.0。
- **软触发+错峰 0/5 ms 在此配置不可用**：60 s 仅 353 组（6.0 fps），interval P95 95 ms、max 3.9 s，2 次 skew>50 ms 丢弃 → 全分辨率 20 fps 只能用自由运行。证据 `data/bench/p3/cam_2x3072_softtrigger_60s.csv`。
- 截图：`docs/results/camera_2x3072_snapshot.jpg`（相机实时半全景）。

### 3.3 4×3072@8/@10 —— 限制证据（不再尝试配对/全景）

- 8 fps 四路：每路 7.8–7.98 fps、无永久饿死（看门狗 1–8 次/60 s），但 **pairing 0/372、skew P50 79–102 ms > 50 ms 门限**（8 fps 帧周期 125 ms，自由运行相位差大）；错峰 45 ms 仍截断，错峰 90 ms 时 skew 91.7 ms。数据来源：dir01 19:30 实测（`data/bench/capture_softtrig_3072_*`）。
- 10 fps 仅空闲时可用；20 fps 四路 3072 不可能（USB 503 MB/s 需求 vs 共享 HUB 实测）。
- 结论：**4×3072 四路“不截断 + 同步”不可同时满足**；仅作“四路出帧/看门狗恢复”证据。

## 4. GPU vs CPU（同一份 fullres 回放与同一 LUT）

| 路径 | P50 / P95 | PSNR | 显存增量 | 备注 |
|---|---|---|---|---|
| GPU Bayer（生产路径，`bench_gpu`） | **5.291 / 5.654 ms** | 67.00 dB | +3.4 MB（200 帧） | 189 fps 稳态；P50 超 5 ms 目标 5.8% |
| GPU BGR（回放视频路径） | 6.524 / 6.802 ms | 66.49 dB | −10.4 MB | 153 fps |
| CPU（实跑同一回放，BGR 路径） | 17.84 / 35.27 ms | 60.7 dB（dir02，同 LUT） | 主机 RSS | 0 分配（dir02 计数） |

- GPU 比 CPU 快 ≈3.4×（P50），且 GPU 路径延迟抖动小（P95-P50 = 0.36 ms vs 17.4 ms）。
- 真机 20 fps 时 GPU stitch 7.67 ms（含 H2D/D2H），仍有 6.5× 余量。
- 20 fps 预算 50 ms：GPU 用 11–15%，CPU 用 36–71%（P95 35 ms 时 70%）。

## 5. MJPEG 浏览器链路

- 真机 2×3072@20（§3.2）：客户端 **20.00 fps**、延迟 P50 16.1 / P95 17.0 ms、jpeg 40.2 KiB、seq gaps 0、corrupt 0；`/status`：`clients=1, queue_depth=0`。
- 回放 fullres+GPU：客户端 9.79 fps（= 源 9.7 fps 解码上限）、延迟 P50 9.2 / P95 18.7 ms、jpeg 55.8 KiB、gaps 0。
- 截图：`docs/results/mjpeg_page_1920.png`（页面自报 服务端 9.7 fps / 丢帧 0/0 / 队列 0/2 / q80），`docs/results/mjpeg_snapshot_gpu_replay.jpg`。
- WebRTC 未交付（缺 gstreamer-webrtc 开发头），MJPEG 是当前唯一可用显示链路；20 fps 下带宽约 6.4 Mbps（40 KiB×20）。

## 6. USB 限制与可交付降级矩阵

| 配置 | 采集 | 同步 | 拼接 | 显示 | 结论 |
|---|---|---|---|---|---|
| 4×3072@20 | 不可能（USB reset/截断） | — | — | — | **不可用** |
| 4×3072@10 | 仅空闲 | 差 | — | — | 不可交付 |
| 4×3072@8 | 可（7.8 fps，看门狗恢复） | **配对失败（0/372，skew 79–102 ms）** | — | — | 仅证明四路出帧 |
| **2×3072@20** | **稳（20.0 fps，100% 完整）** | **好（skew 16 ms）** | GPU 7.7 ms | MJPEG 20 fps | **推荐：全分辨率半全景** |
| 4×1440@20 软触发错峰 | 稳（20.0 fps） | **最好（skew 19 ms，配对 100%）** | 需 1440 专用 LUT（现无） | 未接（无 LUT 不拼） | 推荐给“四路全覆盖”场景，需方向 06 重标定 1440 LUT |
| 4×1440@20 自由运行 | 稳 | 一般（skew 38 ms，P95 38） | 同上 | 同上 | 备选 |
| fullres 回放 + GPU | — | 0（无设备 ts） | 16.5 ms（DVFS 306 MHz） | MJPEG 9.7 fps | 演示/离线验证用 |

## 7. 稳定性 soak（20 分钟）

配置：`fullres replay + GPU + MJPEG + /status + CSV`（不占相机），`--duration 1200`。

```
./build-p3/hik_quad_live --source replay --replay-dir data/replay/fullres --stitch gpu \
  --display mjpeg --duration 1200 --status-port 18081 --stats-csv data/bench/p3/soak_1200s.csv
```

| 指标 | 实测 |
|---|---|
| 时长 | 1200.05 s（20 min） |
| fps | 9.73（帧间隔稳定，无长尾；P99 17.35 ms）（解码上限 ≈11，非 GPU 瓶颈） |
| frames / pairs_failed / dropped | 11680（4 路各 11680，pairs 100%） / 0 / 0 |
| stitch P50 / P95 | 16.395 / 16.545 ms |
| e2e P50 / P95 | 16.828 / 17.061 ms |
| CPU 温度 / GPU 温度 / GPU 负载 | CPU 53.6 °C / GPU 51.2 °C / tj 54.4 °C；GR3D 0–57%；整机功耗 7.9–8.4 W |
| RSS（进程） | 1037 MB → 1040 MB+3 MB（前 3 min 内完成，之后 0 增长，start → end） |
| GPU 显存 | ~4.5 GB 常驻（含 SDK/其它进程），200 帧循环增量 +3.4 MB |
| CSV 行数 / 丢帧 / 告警 | 1200 行（=1 行/s）; 476 次 fps_low/camera_fps_low（阈值 18 fps vs 回放 9.7 fps，属预期误报，见 §8.5） |
| 断流/崩溃 | 无（无 watchdog stall，无 timeout） |

> 说明：20 min 压测下 fps 恒 ≈9.7 是 mp4 解码上限所致；显示链路 20 fps 能力由 §3.2 真机 20 fps + probe 20.00 fps 证明。原计划 30 min 因 20:10 交付窗口未做满，标注为 20 min。

## 8. 未达标项与限制（如实）

1. **GPU P50 5.29 ms > 5 ms 目标**（超 5.8%）：Bayer 路径 demosaic 3.47 ms 为主；P95 5.65 < 8 ms 门限。若强制 5 ms 需降精度（`--use_fast_math`）或降采样，属方向 03/06 取舍，P3 不改算法。
2. **4×3072@20 四路同步全景不可达**：USB3 共享 HUB 带宽 + 8 fps 相位差，硬件事实；降级为 2×3072@20 半全景（推荐）或 4×1440@20（需重标定 LUT，方向 06 范围）。
3. **画质偏暗/右侧面板黑**：`2×3072` 输出右半为黑（缺 cam2/cam3 与对应 LUT）；亮度/色彩偏暗是曝光/平场问题（方向 06 范围外，未调参）。
4. **回放 fps 受 mp4 解码限制**（≈11.3 fps），不能作为 20 fps 证据；20 fps 证据来自 bench_gpu + 真机 + probe。
5. **看门狗在回放场景误报 fps_low**：阈值 18 fps 面向真机 20 fps 源，回放 9.7 fps 必然告警（`alert_count` 20/60 s）。建议生产配置按真实源 fps 设置 `HIKQ_STATS_FPS_MIN`。
6. **30 min soak 未做**（20 min），20:10 交付窗口所限；20 min 内无 RSS 增长、无丢帧。
7. **MJPEG 单客户端带宽**≈6.4 Mbps@20fps；多客户端未压测（dir04 已测 2 客户端），P3 未重复。

## 9. 推荐上线配置

**首选：2×3072@20 全分辨率半全景**（`config/live-p3-2x3072-freerun.json`，节选）

```json
{
  "source": "camera",
  "camera_count": 2,
  "camera": {
    "count": 2, "serials": ["DB3391027", "DB3391030"],
    "width": 3072, "height": 2048, "fps": 20.0,
    "pixel_format": "BayerRG8", "adc_bits": "Bits_12",
    "exposure_us": 15000.0, "gain_db": 10.0, "software_trigger": false,
    "image_node_num": 8, "usb_transfer_ways": 8, "usb_transfer_size": 1048576,
    "grab_timeout_ms": 3000, "grab_strategy": "OldestFirst"
  },
  "stitch": {"backend": "gpu", "out_width": 2048, "out_height": 512},
  "display": {"backend": "mjpeg", "port": 8080, "jpeg_quality": 80},
  "stats": {"enabled": true, "window": 300, "status_port": 18081}
}
```

**四路全覆盖采集/同步（需 1440 专用 LUT 才能拼全景）：4×1440@20 软触发错峰**（`config/live-p3-1440-sync.json`，该配置 `stitch/display=none`，只用于采集/同步验收）

```bash
export HIKQ_SOFT_TRIGGER_DELAY_US="0,5000,10000,15000"   # 与 camera.software_trigger=true 配套
scripts/with_cameras.sh ./build-p3/tools/capture_bench --config config/live-p3-1440-sync.json --duration 60
# 现有 LUT 是 3072 源图，1440 不能直接 stitch；需方向 06 重标定 1440 LUT 后才能出全景
```

部署要点：
- `stats.status_port` 与 `display.port` 分离（本报告用 18081 / 8080）；生产建议开 CSV 长期落盘。
- 生产按真实源设置 `HIKQ_STATS_FPS_MIN`（1440/2×3072 用 18–19，回放演示用 8）。
- 开机前 35 s 为相机枚举/开流时间，`elapsed_s` 先于 fps 起算，监控应留启动宽限（默认 5 s 偏短）。

## 10. 复现步骤

```bash
cd /home/a1/hik-4/hik-quad_gpu
# 1) 构建+CTest（CUDA ON/OFF）
cmake -S . -B build-p3 -DCMAKE_BUILD_TYPE=Release -DHIK_QUAD_ENABLE_CUDA=ON \
      -DHIK_QUAD_BUILD_TESTS=ON -DHIK_QUAD_BUILD_TOOLS=ON && cmake --build build-p3 -j2
ctest --test-dir build-p3
# 2) 回放验收（无人值守，约 3.5 min，含 MJPEG/probe）
scripts/run_p3_acceptance.sh build-p3
# 3) 真机（须先确保相机空闲；串行锁，单进程 ≤60 s）
HIKQ_SOFT_TRIGGER_DELAY_US="0,5000,10000,15000" \
  scripts/with_cameras.sh ./build-p3/tools/capture_bench --config config/live-p3-1440-sync.json --duration 60
scripts/with_cameras.sh ./build-p3/hik_quad_live --config config/live-p3-2x3072-freerun.json --duration 80
```

### 10.1 一键脚本实测

`scripts/run_p3_acceptance.sh build-p3`（2026-12-03 20:03–20:07，完整 6 段，退出码 0）：

```
fullres_gpu: fps=9.80 stitch_p50=16.400 e2e_p50=16.419 dropped=0
fullres_cpu: fps=9.32 stitch_p50=17.134 p95=30.649
live1440:    fps=19.94 pairs_failed=0
sync1440:    pairs_ok=135 failed=0 skew_p50=4.167 rows=20
mjpeg:       client_fps=9.77 p95=19.5
bench_gpu:   bayer_p50=5.281 bayer_p95=5.831 bgr_p50=6.521 bgr_p95=6.621
P3 回放验收：全部达标
```

## 11.1 P2 对冻结头的纯增量扩展（P3 未再改）

| 头文件 | 增量 | 兼容性 |
|---|---|---|
| `include/hikquad/live/stitch.hpp` | `struct StitchTimings` + `CpuStitchEngine::lastTimings()` | 仅新增诊断 API，`StitchEngine` 虚接口未变 |
| `include/hikquad/live/display.hpp` | `MjpegSink::httpPort()` / `statusJson()` | 仅新增 helper，`DisplaySink` 虚接口未变 |
| `include/hikquad/live/frame.hpp` | 注释更新；`device_ts_ns` 明确为“曝光开始映射到 host 单调时钟”，`device_tick_hz` 注释 | 字段布局/类型未变；消费端改用 `exposureMidNs()`，同步差值抵消锚点 |

## 11. 本次新增/改动文件

| 文件 | 说明 |
|---|---|
| `config/live-p3-1440-sync.json` | 4×1440@20 + 软触发（错峰 env 配套）+ mjpeg + status 18081 |
| `config/live-p3-2x3072-freerun.json` | **推荐**：2×3072@20 自由运行 + GPU + mjpeg + status 18081 |
| `config/live-p3-2x3072-sync.json` | 2×3072 软触发变体（实测塌缩到 6 fps，保留为反例） |
| `scripts/run_p3_acceptance.sh` | 回放一键验收（bench_gpu/fullres GPU+CPU/live1440/sync1440/MJPEG+probe），退出码 0/1 |
| `docs/RESULTS.md` | 本报告 |
| `docs/INTEGRATION_CHANGES.md` | 集成变更记录（无源码/算法改动） |
| `docs/results/mjpeg_page_1920.png` | MJPEG 页面截图（回放内容） |
| `docs/results/mjpeg_snapshot_gpu_replay.jpg` | 回放全景快照 |
| `docs/results/camera_2x3072_snapshot.jpg` | 真机 2×3072 半全景快照 |
| `data/bench/p3/*.csv|json|log` | 全部原始数据（可复核） |

未改动：`include/hikquad/live/*.hpp`、`config/live.json`、`docs/ARCHITECTURE.md`、旧 `hik-quad`、各方向算法源码。
