# LIVE-V2：动态优化 v2（自适应羽化 + 主从 oneshot AE + 可配同步窗）

一份配置同时开三项能力：`config/live-avm-v2-3072x768.json`
（标定 run `avm_pipeline/20261209-1230_feather_v1`，mjpeg 8093，10 fps，
`camera.offset_x/offset_y=616/104`，`--lut-dir` 缺省用标定目录）。
真机 60 s 冒烟与反向验证见
`avm_pipeline/output/20261210-1230_livev2_v1/20261210-1230_livev2_v1_report.md`。

## 1. 自适应羽化（`stitch.adaptive_feather`）

静止时用窄羽化（N=16，`camera_k/weight.bin`，缝最锐）；转动/抖动时切到宽羽化
（N=32，`camera_k/weight_motion.bin`，吸收 ~19 px 帧间错位）。判据是亮度归一化的
相对帧差，直接用已有的 1/8 下采样灰度通路（不额外降采样、不增加开销）：

```
d_norm = mean|I_t − I_{t-1}| / max(mean(I_t), mean(I_{t-1}), 1)
```

除以帧亮度后，同一次运动在 15 ms 和 25 ms 曝光下数值可比，暗场噪声不会因为
"绝对值小但相对亮度高"而漏判、也不会因为绝对噪声大而自激。

门控同时维护慢速噪声底 `baseline`：只采集 rest 帧的 d_norm，每 30 帧取一次 10%
分位并做 EMA 0.9。触发阈值 `= max(motion_threshold_rel, baseline × noise_floor_k)`，
回切阈值 `= 触发阈值 × 0.6`。连续 `hysteresis_frames` 帧 > 触发阈值 → 切 motion；
连续同样帧数 < 回切阈值 → 回 rest。基线就绪前（约前 3 s / 30 个 rest 帧）门控保持
rest，AE/曝光的启动瞬态不会再把门控推进 motion 档。

| 字段 | 默认 | v2 | 含义 |
|---|---|---|---|
| `enabled` | `false` | `true` | 关掉 = 只用 `weight.bin`（旧行为） |
| `motion_threshold_rel` | `0.035` | `0.035` | 归一化相对帧差触发阈值 |
| `noise_floor_k` | `3.0` | `3.0` | 噪声底倍数，阈值下限 = `baseline × k` |
| `hysteresis_frames` | `3` | `3` | 切入/切回各需连续帧数，防闪 |
| `alt_weight_file` | `weight_motion.bin` | 同默认 | 每相机目录下的备选权重文件 |
| `motion_threshold` | `0`（不启用） | — | 旧绝对阈值（8-bit 灰阶）；>0 时走旧绝对路径、回切 ×0.5，仅兼容旧配置 |

**怎么调**：
- 暗场偶尔误切：先看切换日志里的 `threshold=` 与 `baseline=`。如果 `baseline×k`
  才是当前阈值且贴近噪声，调大 `noise_floor_k`（3.0→4.0）；否则调大
  `motion_threshold_rel`。回切阈值会随触发阈值自动缩放，不用单独调。
- 转动切不过来：把 `motion_threshold_rel` 降到 0.025–0.03，并确认阈值没有被
  `baseline×k` 主导（日志里 `baseline` 高时先处理噪声底）。
- 来回闪切：加大 `hysteresis_frames`（4–5），不要用 1。
- 回旧行为：只写 `motion_threshold > 0`（如 `3.0`）即走 8-bit 绝对帧差 + 0.5 回切，
  与 2026-12-10 之前的版本完全一致。

**暗场行为**：25 ms/23.5 dB、10 fps、静止时 d_norm 噪声底约 0.1（对应 8-bit 绝对
帧差 ~5、亮度 ~50），阈值被抬到 ~0.3，启动 3 s 只预热基线，不会自激；实测 60 s
0 次切换。转动时 d_norm 远高于阈值（1840 replay 实测转动段 p50 ~0.3–0.4），
3 帧内切入、静止后 3 帧回 rest。数字见
`avm_pipeline/output/20261210-1300_polish_v1/20261210-1300_polish_v1_report.md`。

切换代价：只改 64 B/camera 的 host 权重指针表并 `cudaMemcpy` 该表，map/image/
texture 不动，亚毫秒、不丢帧；不重新加载 LUT。

**单独关**：`stitch.adaptive_feather.enabled=false`（配置里 `weight_motion.bin`
可以留着，不会被读）。

## 2. 主从 oneshot AE（`auto_exposure`）

一个 PI 控制器测 cam0（1/8 下采样 p50 + 饱和占比），把**同一组** exposure/gain
写到四路，避免四路亮度比漂移、缝亮度台阶随时间跑。`oneshot` 启动收敛一次后
**锁死**，全程不再写参数；四路相对亮度仍由 `camera_k/gain.json` 负责。
曝光优先（防运动模糊），顶到 `exposure_max_us` 后残余 EV 转增益。

| 字段 | 默认 | v2 | 含义 |
|---|---|---|---|
| `enabled` | `false` | `true` | 关掉 = 用 `camera.exposure_us/gain_db` 初值，永不写 |
| `mode` | `oneshot` | `oneshot` | `continuous`/`master_slave` 为旧连续调光 |
| `target_luma` | `90` | `90` | 目标 p50（0–255） |
| `exposure_min_us` / `exposure_max_us` | `2000` / `25000` | 同默认 | 25 ms ≈ 25°/s 下 5.5 px 拖影；90 ms 是 19 px |
| `gain_min_db` / `gain_max_db` | `0` / `23.5` | 同默认 | 硬件实测 >23.694 dB 会被读回钳位 |
| `update_interval_ms` / `kp` / `ki` | `1500` / `0.35` / `0.05` | 同默认 | PI 节奏与增益 |
| `saturation_limit` | `0.005` | `0.09` | p99 饱和占比上限；0.09 是本房间实测削顶前沿 |
| `max_step_ev` / `sleep_band` / `wake_band` / `sleep_updates` | 0.5 / 0.05 / 0.15 / 3 | 同默认 | 单步/死区/休眠 |
| `per_camera_offset_db` | 0 | 全 0 | 四路额外增益偏置（一般不用） |
| `motion_aware` | `false` | `false` | oneshot 下无意义（被冻结），置 true 会打一条 WARN 并忽略 |
| `rerun_on_sustained_saturation.enabled` | `false` | `false` | 锁后持续过曝（如全开灯）是否重新收敛 |

`motion_aware` 在 oneshot 下自动忽略；`rerun_on_sustained_saturation` 默认关闭 =
整个 run 只锁一次。锁定日志：`AE: locked expo=…us gain=…dB …`，锁后不应再出现
`AE: p50=…` 的写参数行。

**单独关**：`auto_exposure.enabled=false`。

## 3. 可配同步窗（`sync`）

`SyncSelector` 接受四路"曝光中点"差 ≤ `max_skew_ms`、且帧龄 ≤ `max_age_ms`
的最新一组；超窗的组丢弃并计入 `pairs_failed`。

| 字段 | 默认 | v2 | 含义 |
|---|---|---|---|
| `max_skew_ms` | `50` | `150` | 四路曝光中点最大差 |
| `max_age_ms` | `500` | `900` | 帧相对"现在"的最大年龄 |

这一项没有开关：想"关掉"就放宽到实际不会拒绝的值（如 1000/2000），但会允许
更旧的帧配对，不建议；正常回退用默认 50/500 或 v2 的 150/900。

## 4. 已知代价（实测）

- **AE 启动 ~12–13.5 s 才锁**：期间画面由暗到亮（p50 13→62），帧率不掉；启动段
  画面不可当验收帧。暗场 target 90 不可达时按设计锁在 25 ms / 23.5 dB 天花板。
- **启动可能丢 1 个同步集**：首组四路未对齐时 `[sync] dropped set N: skew …`，
  `pairs_failed=1`；稳态不再丢。
- **10 fps 工作点**：4×1840@20 fps=271 MB/s 在本机 USB 链路不稳，10 fps
  （135 MB/s）稳定。看门狗阈值不再写死：`fps_min = 0.9 × camera.fps`、
  `camera_fps_min = 0.85 × camera.fps`、`skew_p95_max = sync.max_skew_ms`（无
  `sync.max_skew_ms` 时仍回退 18/18/20），所以 10 fps 稳态不再误报 storm。
  `stats.status_port > 0` 时 `/status` JSON 顶部新增
  `thresholds{fps_min,camera_fps_min,skew_p95_max}`；8093 的 mjpeg `/status` 仍只
  报告 display 指标（fps/encode/drop/queue），不含 health。显式
  `HIKQ_STATS_FPS_MIN` / `HIKQ_STATS_CAM_FPS_MIN` / `HIKQ_STATS_SKEW_P95_MS`
  仍可覆盖推导值（用于反向验证）。
- **暗场羽化不再锁死**：门控改为亮度归一化 + 噪声底自适应，25 ms/23.5 dB 静止
  60 s 实测 0 次切换（旧版启动即切、55 s 不回）；代价是启动前 ~3 s 不响应运动
  （基线预热），期间保持 rest 权重。

## 5. 回滚到备选 1（20261204-2200_alt1n16_v1）

这份配置派生自 `config/live-avm-ae-3072x768.json`。回退只改两处：

1. `calibration_dir` → `/home/a1/hik-4/avm_pipeline/20261204-2200_alt1n16_v1`
   （该 run 只有 `weight.bin`，没有 `weight_motion.bin`）；
2. `auto_exposure.enabled=false` 且 `stitch.adaptive_feather.enabled=false`
   （两个 `enabled` 同时关；`adaptive_feather` 其余字段可留，不会被读）。

这样就是"四路 1840 + 单套 N16 权重 + 固定曝光/增益 + 同步窗"的备选 1 行为，
mjpeg 端口仍为 8093、fps 仍 10。若要连同步窗也回默认，把 `sync` 改回 50/500。

## 逐帧求缝（dynamic_seam，默认关闭）

v3 起新增 `stitch.dynamic_seam`：每 `interval_frames` 帧在 1/`grid_div` 网格上求 4 条缝，
按 `feather_px` 硬切语义重写受影响列带，双缓冲后供融合 kernel 使用；`delay_frames=1` 可把
表更新摊到 0 ms。关闭时与 v2 逐字节一致；失败一律 WARN + 回退静态权重。
完整配置项、性能数据、回退与已知限制见 [DYNAMIC-SEAM.md](DYNAMIC-SEAM.md)。
