# 全局主从自动曝光（Global master/slave AE）

四路环视的亮度必须**同进同退**：如果每路各自 AE，四路亮度差会随时间漂移，
接缝上的亮度台阶就会跟着变（实测运动时缝亮度抖动是静止的 2–2.6×）。
所以这里只有**一个** AE 控制器，以 cam0 为主相机测量，算出一组
(曝光, 增益)，**同一数值**下发给四路；四路之间的相对差异仍然只由
`gain.json`（相机间相对增益）承担。

代码：

- `include/hikquad/live/auto_exposure.hpp` / `src/live/auto_exposure.cpp`
  — 纯控制器 + 亮度统计（无相机依赖，可单测）。
- `src/live/camera_source.cpp` — AE 线程、主帧选取、四路下发与读回校验、CSV。
- `src/camera.cpp` — `Camera::setExposureTime/readExposureTime/setGain/readGain`
  （运行中经 `MV_CC_SetFloatValue` 修改，已实测相机接受，无 `MV_E_GC_ACCESS`）。

## 控制流程

每 `update_interval_ms`（默认 1500 ms）一次：

1. 取 cam0 最新完整帧（`raw`，原生 BayerRG8），1/8 下采样后转灰度。
2. 统计 `p50`（中位亮度）与 `p99_sat`（≥250 像素占比）。
3. 误差 `err = ln(target/p50)`（自然对数，1 = 1 EV）；`relative = (p50-target)/target`。
4. PI：`ev = kp*err + ki*∫err`，`∫err` 限幅 ±2，单步 `|ev| ≤ max_step_ev`（0.5 EV）。
5. 削顶守卫（三档，**永不与 PI 打架**）：
   - `sat > saturation_limit` → `ev = min(ev, -0.35·ln(sat/limit))`（只降不升）；
   - `sat ∈ [0.85·limit, limit]` → `ev = min(ev, 0)`（守住，等休眠计数）；
   - `sat > 0.5·limit` → `ev = min(ev, +0.10)`（靠近上限时最多 +0.1 EV 慢爬）。
6. **死区**：`|relative| < sleep_band` 且 `sat ≤ limit` 时强制 `ev = 0`
   ——没有必要的 0.5% 微步会让休眠永远等不到“连续 3 次不动”。
7. 曝光优先：`exposure *= exp(ev)`，夹到 `[exposure_min_us, exposure_max_us]`，
   按 100 µs 取整；曝光顶到边界后的残余 EV 转增益：`gain += residual·8.6859 dB`
   （20/ln10），按 0.1 dB 取整并夹到 `[gain_min_db, gain_max_db]`。
8. 下发四路：每路写 exposure/gain（`master` 可带 `per_camera_offset_db[i]`），
   然后**逐路读回校验**（曝光容差 `max(100 µs, 2%)`，增益 0.15 dB）。
9. 休眠：连续 `sleep_updates`（3）次“没有下发变化”且 `|relative| < sleep_band`
   （或削顶保持）→ 休眠。普通休眠在 `|relative| > wake_band`（15%）或
   `sat > 2·limit` 时唤醒；削顶休眠（p50 达不到目标、已被削顶限死）在
   `sat > 2·limit` 或 p50 偏离休眠点 ±50% 时唤醒。
10. 每次调整打一行日志，并可选写 CSV：

```
AE: p50=91 sat=5.39% expo=83200.000us gain=15.114dB ev=+0.000 write=6.4ms fps=10.0 means=[97.5 125.5 107.6 62.0]
```

`means` 是四路同帧灰度均值，用来盯“四路亮度差有没有被 AE 带跑”。

## 配置

`config/*.json` 根节点 `auto_exposure{}`（也接受写在 `camera{}` 里）：

| 键 | 默认值 | 含义 |
|---|---|---|
| `enabled` | `false` | 总开关；关闭时**不建 AE 线程、不写任何相机参数**，行为与未加 AE 的版本逐位一致（没有 `auto_exposure` 段的旧配置即为关闭） |
| `mode` | `master_slave` | 目前只有主从；`master_index`（默认 0）选主相机 |
| `target_luma` | `90` | 目标 p50（0–255） |
| `exposure_min_us` / `exposure_max_us` | `2000` / `25000` | 曝光范围；90 ms 虽在 10 fps 周期内，但拖影不可接受（见 §2 v2） |
| `gain_min_db` / `gain_max_db` | `0` / `24` | 增益范围 |
| `update_interval_ms` | `1500` | 调整周期 |
| `kp` / `ki` | `0.35` / `0.05` | PI 参数（自然对数误差） |
| `max_step_ev` | `0.5` | 单步上限 |
| `saturation_limit` | `0.005` | p99_sat 上限；**live 配置里实测改成 0.09，见下** |
| `sleep_band` / `wake_band` / `sleep_updates` | `0.05` / `0.15` / `3` | 休眠/唤醒滞回 |
| `downsample` | `8` | 统计下采样倍数 |
| `per_camera_offset_db` | `[0,0,0,0]` | 每路相对主相机的 dB 偏置（默认全 0；差值仍应由 `gain.json` 承担） |
| `csv_path` | 空 | 可选，每次 tick 写一行 |

启用示例：`config/live-avm-ae-3072x768.json`（AE 开、mjpeg 8092、10 fps，
相机起始 `exposure_us=15000`——正常启动时 AE 从当前工作点 3–4 个 tick 收敛；
本文的冷启动实验另用临时配置把起点覆盖为 2000 µs 来验证全范围收敛）。

## 为什么 live 配置里 `saturation_limit=0.09` 而不是 0.5%

任务书给的“p50→90 且 p99_sat≤0.5%”在本场景**物理上不可同时达到**。
2026-12-09 用 `hik_quad_capture --raw` 抓 cam0 原始帧、离线缩放测出
（gain 15 dB，p50 与饱和占比都是曝光时间的函数）：

| 曝光 | p50 | sat≥250 |
|---|---|---|
| 2 ms | 2 | 0.00% |
| 15 ms | 15 | 0.33% |
| 30 ms | 30 | 1.18% |
| 50 ms | 50 | 2.62% |
| 70 ms | 70 | 4.76% |
| 80 ms | 80 | 6.57% |
| **90 ms** | **90** | **8.43%** |

要把 p50 抬到 90 就需要 ~90 ms，而这时房间里那扇亮窗必然削顶 ~8.4%。
反过来，把 sat 压到 0.5% 只能停在 p50≈18（画面很暗）。
控制器遇到这种矛盾时会**正确地**收敛到“削顶受限”稳态并休眠（p50≈18，
sat≈0.5%），但用户要的是亮度，所以 live 配置取 `0.09`：既保证目标 90 可达，
又把大面积过曝限制在 9% 以内。若现场换成没有固定亮窗的场景，把
`saturation_limit` 调回 0.005 即可，控制器不需要改。

## 实测（2026-12-09，`avm_pipeline/output/20261209-1300_ae_v1/`）

冷启动 `exposure_us=2000`、50 s / 58 s 两次，1080p 拼接 + mjpeg 8092、10 fps：

- 收敛：2 ms(p50 2) → 0.5 EV 步进 → 15.0 s 进入 5% 死区并休眠，
  最终 `expo=83200 µs`、`gain=15.1 dB`、`p50=91→92`。全程只下发 9 次。
- 稳定：最后 30 s `p50 ≡ 92`（对目标 +2.2%，波动 0%），曝光恒定 83200 µs，
  sat 5.6–5.8%。
- 帧率：fps 中位 10.00，最低 9.97（582 帧 / 58.2 s，0 dropped / 0 timeout）；
  **83 ms 曝光在 100 ms 周期里没有掉帧**。
- 改参数耗时：写 4 路 + 读回 `write_ms` 中位 8.7 ms，最大 70.9 ms；
  没有丢帧、没有超时（流水线有队列吸收）。
- 四路亮度差（AE 前 15 ms/15 dB vs AE 后 83.2 ms/15.1 dB，`hik_quad_capture --no-save` 各 5 帧）：
  前 spread 7.50 dB（cam 均值 19.32/24.11/20.57/10.17），后 6.19 dB
  （97.89/125.13/106.06/61.32），**没有扩大，反而略收窄**；`gain.json` 未动。
- 一次外部干扰（有人/灯变动，p50 91→77，-14%）落在 15% 唤醒带内，
  AE **保持休眠没有乱追**，干扰过后 p50 自己回到 92——滞回是有效的。
- 反例留档：`run_45s_naive_limitcycle.log` 是“无死区 + 削顶硬降”版本的
  极限环（p50 18↔31、曝光 19↔31 ms 永远抖），证明削顶守卫必须阻尼、
  不能和 PI 对打。

## 调参建议

- 收敛太慢：`kp` 0.35→0.5，或 `update_interval_ms` 降到 1000（lamp 频闪
  场景不建议低于 1000 ms，测量噪声大）。
- 过冲：`max_step_ev` 0.5→0.3；或 `kp` 降。过冲主要来自“测一帧→写参数”
  的 1 tick 延迟，想再快只能改成预测模型，不值得。
- 嗡嗡抖：先确认 `sleep_band` 没被调没（≥5%）；`ki` 太大（>0.1）会在
  死区边缘来回积分。
- 亮窗太早削顶：`saturation_limit` 降到 0.03–0.05，p50 会停在 60–70；
  要亮度就放宽到 0.09–0.12。
- 想锁某一段曝光（例如避免运动模糊）：把 `exposure_max_us` 设成 30000，
  剩余 EV 自动转增益（增益 24 dB 内）。

## 风险 / 已知限制

- **LED / 市电频闪**：15 ms 帧和 83 ms 帧的 p50 不是线性外推关系
  （实测长曝光比“按 15 ms 线性放大”高约 20%），因为短曝光只积到灯纹波的一部分。
  这会让收敛点随灯的状态轻微漂移（本例目标 90 实际落在 92）；
  长期运行看，p50 跟随的是“整周期平均亮度”，反而更符合人眼观感。
- **削顶**：p50=90 的代价是 ~8% 像素过曝（亮窗），见上表；无窗场景可收紧。
- **收敛时间**：冷启动 15 s（从 2 ms 爬 5.4 档）；场景突变（开灯/关灯）通常
  2–4 个 tick（3–6 s）重新收敛；±15% 以内的缓变会被滞回忽略（这是设计）。
- **运动模糊**：83 ms 曝光等于 83% 帧周期，白天/亮场景 AE 会自动降到 15–25 ms，
  但夜间/暗场景会停在长曝光，运动物体会拖影。若不可接受，用
  `exposure_max_us=30000` 把它换成增益（噪点换清晰度）。
- **单步参数写入耗时尖峰**：读回校验在少数 tick 上到 70 ms；目前流水线 10 fps
  下无感，但如果以后把 fps 提到 15/20，需要把读回校验改成异步或每 N 次抽查。
- 只支持 `master_slave`；`mode` 里写别的会被配置校验拒绝。

## 验证命令

```bash
cmake -S hik-quad_gpu -B hik-quad_gpu/build-09-a
cmake --build hik-quad_gpu/build-09-a -j4
ctest --test-dir hik-quad_gpu/build-09-a -R "test_live_auto_exposure|test_live_config"

# 真机：AE 开、从 2 ms 起步、58 s
./hik-quad_gpu/build-09-a/hik_quad_live --config hik-quad_gpu/config/live-avm-ae-3072x768.json --duration 58

# 四路亮度差（AE 关、15 ms/15 dB）
./hik-quad_gpu/build-09-a/hik_quad_capture --config /tmp/cap-1840.json --frames 5 --no-save
```


---

## v2（2026-12-09）：增益优先 + 运动感知曝光

### 为什么不再优先顶曝光

机架会转动。曝光期间传感器积分，转动把场景在像素上抹开：`拖影 px ≈ t_ms × ω(°/s) × 8.57 / 1000`
（8.57 px/° 由 1840 px 全景实测反推，与"25°/s 转 83 ms ≈ 18 px"一致）。

| 曝光 | 静止 | 25°/s | 60°/s | 120°/s |
| --- | --- | --- | --- | --- |
| 15 ms | 0 | 3.2 px | 7.7 px | 15.4 px |
| 25 ms | 0 | 5.4 px | 12.9 px | 25.7 px |
| 40 ms | 0 | 8.6 px | 20.6 px | 41.1 px |
| 83 ms | 0 | 17.8 px | 42.8 px | 85.6 px |

道缝处的亮度台阶正是靠像素对齐才藏得住；18 px 的拖影会把接缝两侧的门框/墙角
"糊"开，比道缝本身更显眼。因此默认 `exposure_max_us=25000`：25 ms 是"暗房间够亮"
与"转动不糊"的折中，剩余 EV 全走增益。

### 增益上限（重要）

MV-CB060-10UC-S 对 >23.694 dB 的增益请求会**读回夹到 23.694**（实测 `asked 26 dB,
read 23.694 dB`），所以 `gain_max_db` 默认 **23.5**、配置里写 26 也不会生效。启动
自检 `probeAeWritable()` 会把上限压到实际值并打日志。噪声代价：23.5 dB 满增益时
平场 std ≈ 4.8/255（局部亮度 52），折算相对噪声 ≈9%；亮度 90 的平坦区约 1.9%
绝对。可接受（H.264/MJPEG 在道缝处的台阶是 20–40 灰阶，噪声 ~5 阶不改变缝的可见性），
但不要为了"更亮"再把 gain 顶满后又去压曝光。

### 新配置项（`auto_exposure{}`）

| 键 | 默认 | 说明 |
| --- | --- | --- |
| `exposure_max_us` | `25000` | 曝光天花板（拖影约束） |
| `gain_max_db` | `23.5` | 硬件实际上限 |
| `motion_aware.enabled` | `true` | 运动感知开关 |
| `motion_aware.exposure_max_us_motion` | `15000` | 运动时曝光上限 |
| `motion_aware.recover_frames` | `20` | 运动停止后恢复 25 ms 的帧数（10 fps ⇒ 2 个 1.5 s tick） |
| `motion_aware.motion_threshold` | `3.0` | 与 `stitch.adaptive_feather.motion_threshold` 同一标量、同一阈值 |

运动标量 = `MotionFeatherGate::frameDifference`（1/8 灰度平均绝对帧差），与
`stitch.adaptive_feather` 共用实现，不再单独造一份。AE 侧做了三件事让它可用：

1. **两帧均值归一化**：本房间灯光会漂移（实测 7 s 内亮 15%），单纯帧差会把
   "变亮"当成"运动"。先按两帧均值把新帧缩放到旧帧亮度再算帧差，只对结构性变化敏感。
2. **自激保护**：AE 自己一步调亮会让帧差瞬间 >3，误触发运动模式。每次下发成功后
   3 个 tick 内运动标量强制为 0（`kMotionEpisodeTicks`）。
3. **增益余量门控**：压低曝光需要 +`20log10(25/15)=4.44 dB` 增益补偿。若当前增益
   + 4.44 dB 超过 `gain_max_db`，就**不压曝光**（日志 `motion_blocked=no_gain_headroom`）。
   否则每次有人路过都会把画面亮度打掉一半。代价：本房间工作点（25 ms 已顶满
   23.5 dB）运动模式不会激活，直到房间更亮、增益有余量为止。

### 实测（2026-12-09 13:00，房间比上午暗）

| 项目 | 25 ms 静止工作点 | 15 ms 运动工作点 |
| --- | --- | --- |
| p50（cam0） | 72（25 ms + 23.5 dB 能到的最高值；目标 90 需 ≈31 ms） | 43–55（达不到 90，差量由亮度门控挡住） |
| 高光 sat | 3.4% | 1.4% |
| 平场噪声 std（/255） | 4.8（patch 均值 52） | 4.4（同一增益，但信号低 36%） |
| 10–90% 边缘宽度（静止/转动，25°/s） | 2.3 px / 5.1 px | 2.4 px / 3.5 px |
| 四路亮度差 max/min | 6.40 dB | 6.76 dB |
| 30 s 掉帧/超时 | 0 / 0（fps 9.99–10.01） | —（本房间门控不激活） |

结论：**拖影按 15 ms 可减少 31%（5.1→3.5 px）**，但本房间的亮度上限是 25 ms /
23.5 dB（p50 72），到不了 90；要到 90 需要把 `target_luma` 降到 ≈72，或接受更长曝光。
`target_luma=90` + `saturation_limit=0.005` 的组合在本房间物理上不可达（p50=90 时
静态高光已 8.4%），这就是 `saturation_limit` 默认 0.09、并且文档写明
"sat≤0.5% ⇒ target_luma≈18"的原因。

### 调参建议

- 房间更亮（增益 <20 dB 时可在 25 ms 内到 90）：`motion_aware` 会正常生效，压到 15 ms
  后 p50 只掉 ≤0.15 EV，符合"收敛后 p50 波动 <±10%"。
- 房间更暗：先把 `target_luma` 降到 70–75，或把 `exposure_max_us` 提到 30000（拖影
  6.4 px @25°/s）。不要同时要求 p50=90、sat≤0.5%、曝光≤25 ms——三者不可能同时成立。
- 运动触发太敏感：把 `motion_threshold` 提到 4–5（注意同时影响 `adaptive_feather` 的
  默认值；显式写在 `motion_aware.motion_threshold` 里就互不影响）。
- 想让运动模式在暗房间也生效：`motion_aware` 门控会拒绝；可以改为"运动时降
  `target_luma`"（本版本未实现）。

---

## v3（2026-12-10）：默认改为 oneshot —— 启动定一次，之后锁死

### 为什么选 oneshot，而不是"运动时压曝光"

运动时改曝光（v2 的 motion_aware）虽然能把拖影从 ≈5.4 px 压到 ≈3.2 px，但它会在
**时间维度**上改变四路画面的整体亮度：曝光一动，道缝两侧的亮度台阶也跟着跳，
人眼在连续视频里看到的是接缝处"闪一下"。用户最终拍板：**运动时不改曝光**，
只在启动时跑一次 AE 确定工作点，然后整段跑车过程保持不变。one- shot 的代价是
环境光变化（有人关灯/开窗/LED 调光）不再被补偿——这是刻意接受的：接缝亮度
在时间上稳定比"每个时刻都接近 90"更重要。

### 行为

1. 启动后 AE 线程按与 continuous 完全相同的 PI + 三道防护（clip 带、增益余量、
   自激保护）收敛；进入 ±5% 死区（连续 `sleep_updates` 个 tick 不动）**或**
   顶到 `exposure_max_us`+`gain_max_db` 的硬件上限时**立即锁定**。
2. 锁定后打印一次
   `AE: locked expo=25000us gain=23.5dB p50=67 sat=4.38% (oneshot: no further exposure/gain writes)`，
   之后**不再调用 `MV_CC_SetFloatValue`**；AE 线程保留，只做测量、CSV 监控行与
   （每 30 tick 的）状态日志。CSV 的 `applied` 列在锁定后恒为 0、`write_ms` 恒为 0。
3. `motion_aware` 在 oneshot 下完全忽略：即使配置打开也 Warn 一次并跳过——
   锁定的参数不会随运动变化。
4. `target_luma=90` 保持不变。偏暗房间 25 ms + 23.5 dB 的亮度积只到 p50≈67–72，
   所以会**自然锁定在"上顶稳态"**（p50 到不了 90）。这是期望行为，不是没收敛：
   灯亮到能到 90 时它会正常锁在 90。

### 可选重锁（默认关）

```json
"rerun_on_sustained_saturation": {
  "enabled": false, "frac": 0.05, "seconds": 5.0, "max_reruns": 3
}
```

锁定后若高光占比 `sat > frac` **持续** `seconds` 秒（按 `update_interval_ms`
折算 tick 数），才允许重新跑一次 AE，最多 `max_reruns` 次。计数在饱和回落后清零，
防止灯光抖动导致反复重调。默认关闭 = 锁死到底。

### 2026-12-10 实测（60 s 冷启动，10 fps，8092 端口）

两次 60 s 运行，config 从 `exposure_us=2000` 起步：

| 指标 | 运行 A（12:24） | 运行 B（12:26，最终产物） |
| --- | --- | --- |
| 锁定时刻 | t=13.5 s | t=13.5 s |
| 锁定值 | 25000 µs / 23.5 dB / p50 71 | 25000 µs / 23.5 dB / p50 66 |
| 锁后 expo/gain 唯一值 | 25000/23.5（逐字节不变） | 25000/23.5（逐字节不变） |
| 锁后 p50 波动 | 4.27%（环境光变暗 3%，非 AE 动作） | **1.50%**（<±3%） |
| 锁后 write_ms | 全 0 | 全 0 |
| 四路 max/min（锁后） | 5.74–6.02 dB（±2%，比值冻结） | 9.70–10.32 dB（±3%，比值冻结） |
| fps / 帧数 | 10.00 / 601 | 9.99–10.00 / 601 |
| dropped / timeouts | 0 / 0 | 0 / 0 |

注：
- 运行 B 的四路绝对差 9.9 dB 比运行 A 的 5.8 dB 大，是因为两次运行之间 cam2 视野里
  的窗/门亮度变了（cam2 均值 116→79），**同样的 25000/23.5 dB 参数**下场景本身变了；
  锁后比值波动只有 ±0.3 dB，说明 AE 没有引入漂移。四路绝对差由场景 + `gain.json`
  决定，AE 只负责整体亮度。
- 运行 B 在启动阶段丢了 1 个同步集（`[sync] dropped set 3: skew 179.3 ms`），
  发生在第一次大幅曝光跳变（2000→3300 µs 等 8 次写）期间；之后 58 s 无丢帧、
  无超时。这是 oneshot 的唯一时序风险：启动写参数时有一次短暂 skew 抖动，可把
  `sync.max_skew_ms` 临时放宽或接受启动丢 1 集。
- 写参数只发生在锁定前：8 次 apply，`write_ms` 6.6–9.8 ms（个别环境到 ~25 ms），
  均在 100 ms 帧周期内，fps 不掉。

产物（`avm_pipeline/output/20261209-1300_ae_v1/`）：
`run_oneshot_cold.log`、`ae_log_oneshot_cold.csv`、`live_stats_oneshot_cold.csv`、
`ae_oneshot_curve.png`、`ae_oneshot_summary.json`。

### 验证命令

```bash
./build-09-a/tests/test_live_auto_exposure   # oneshot 锁定后亮度翻倍零下发；continuous 仍调；重锁上限
./build-09-a/tests/test_live_config          # 出厂 config: mode=oneshot, motion_aware=false, rerun off
./build-09-a/hik_quad_live --config config/live-avm-ae-3072x768.json --duration 60 \
  --stats-csv /tmp/live_stats.csv 2>&1 | grep -E "AE: locked|\[summary\]"
```

### 风险与边界

- **不补偿漂移**：锁定后环境光变亮/变暗，p50 会跟着变（实测 30 s 内 ±3–4%）；
  要补偿就打开 `rerun_on_sustained_saturation` 或改回 `continuous`。
- **启动丢同步集**：启动阶段 8 次曝光跳变可能造成一次 skew 超限（实测 179 ms，
  `max_skew_ms=150` 时丢 1 集）；不影响后续。
- **上顶稳态**：p50 到不了 `target_luma` 时 AE 会锁在 25 ms/23.5 dB 并打
  `clip_limited` 日志；这是物理上限，不是 bug。
- **LED 频闪**：25 ms 曝光在 100 Hz 灯下仍有 2.5 个周期，条带可被空域平均；但
  oneshot 无法跟随灯的光强波动，锁后亮度漂移由环境光决定。
