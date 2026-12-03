# 01 实时采集与同步（dir01）设计

状态：P2 已实现并完成 1440×1080 四路、3072×2048 单路与 sync1440 回放验证。
范围：`src/live/camera_source.cpp`、`src/live/sync_selector.cpp`、`src/live/replay_source.cpp`、
`src/camera.cpp`、`src/camera_array.cpp`、`include/hikquad/camera.hpp`、`tools/capture_bench.cpp`、
`tests/test_capture_*.cpp`。`include/hikquad/live/*.hpp` 公共签名未改。

## 1. 结构

```
CameraFrameSource
  Channel[0..N-1]                     每相机一个持久线程，独占一个 MVS handle
    hikquad::Camera                   复用 P1 相机封装，新增 grabRaw()
    FramePool (CV_8UC1, 6 slots)      每相机独立池；线程只 acquire 空闲 slot
    deque<Frame> history (4)          latest-wins 环形历史
    TimestampMapper                   设备 tick -> host CLOCK_MONOTONIC_RAW
  mutex + condition_variable          历史发布 / waitFrameSet 唤醒
```

* `start()` 先依次 `open()` 所有相机，打开失败直接从 `start()` 抛出；成功后才起线程，
  因此“打开失败”错误语义与旧 P1 一致且明确。
* 采集线程循环：`grabRaw(150 ms)` → 采样 host 接收时间 → 映射时间戳 → 发布 ring →
  `notify_all()`。主线程只在 `waitFrameSet()` 里拷贝 Frame 头（`cv::Mat` 引用计数，
  不拷贝像素、不做 BGR 转换、不分配新缓冲）。
* `stop()`：置停止标志 → `notify_all()` → join 所有线程 → 关闭相机。`waitFrameSet`
  立即返回 false，不会卡在 150 ms 的 grab 上。
* 打开/断线错误：线程内 catch 后记录 `last_error`、清空该相机历史、关闭相机，
  以 200 ms 起、×2 退避至 5 s 重连；重连成功后重新 open/start 并重置时间戳映射
  （不补旧帧）。重连等待在 condition_variable 上完成，不阻塞主循环。

### 零拷贝 raw 路径

`Camera::grabRaw(Frame&, cv::Mat& raw_dst, timeout)`：`MV_CC_GetImageBuffer` 后按
`nFrameLen`/`stride` 把像素 `memcpy` 进调用方 slot（`CV_8UC1`，深度 4 的池），
立刻 `MV_CC_FreeImageBuffer`，**不 clone、不做 Bayer→BGR**。旧 `Camera::grab()`
行为与语义完全不变（保留 raw/bgr 转换、incomplete 重试与异常信息）。

### 池与 ring 尺寸

* ring 深度 4（`kRingDepth=4`），每相机池 6 slot（`kPoolSlots=6`），给消费端留 2 个
  在途 slot，配合“池空时丢最旧历史”的 latest-wins 策略，热路径不分配内存。
* `capture_bench` 以 `frame.buffer.get()` 统计 distinct/reused：1440 四路 60 s 只有
  24 个不同 buffer（4 相机 × 6 slot），复用 4776 次，证明没有每帧 clone。

## 2. 时间戳

* `Frame.device_ts_ticks` 原样保留 SDK 设备 tick；`Frame.device_tick_hz` 优先使用
  SDK `DeviceTimestampTickFrequency`（本机 MV-CB060 读不到，返回 0），否则用
  N=200 滑窗最小二乘估计 tick 频率（实测约 1.0e8 Hz，即 10 ns/tick），并标记为估计值。
* `Frame.device_ts_ns` = “估计的曝光起点，换算到 host `CLOCK_MONOTONIC_RAW` ns”
  （与 `frame.hpp` 注释一致）：窗口内 `median(host_rx - ticks*ns_per_tick)` 作为 offset，
  再减去 `exposure_us`。跨相机比较时，同一常量 offset 自动抵消；残余 USB 传输延迟
  是每个相机的常量，同样在 relative skew 中抵消。
* `exposureMidNs() = device_ts_ns + exposure_us*1000/2`。
* 已知限制：本机 4 台相机 tick 计数存在固定 epoch 差（实测约 27 ms 常数差，
  cam1 +20.9 ms、cam2 −5.1 ms、cam3 +22.4 ms），所以自由运行（free-run）下不能
  只用 tick 差分当绝对时间；必须经上述 host 接收回归。该 epoch 差是物理 skew 之外的
  常量，已被回归 offset 吸收。

## 3. 配对（SyncSelector）

`select()` 顺序：数量/相机序号/空帧/`complete`/几何一致性校验 → 选择时间基准
（默认 device 时间戳，缺失时回退 host 接收时间）→ 加曝光中点 → 
`target = 4 个 mid 的中位数` → 每个相机取“不早于上次已返回、离 target 最近”的一帧
（`selectNearest`，同距取新）→ `skew = max(mid)-min(mid)`。
拒绝条件与 `drop_reason`：
* `max_skew_ms=50`：`skew ... ms exceeds 50.000000 ms`
* `max_age_ms=500`：以 set 中**最旧**的 `host_rx_ns` 判断（防单个相机卡死却通过）
* 缺帧/重复序号/几何不一致：`rejected_incomplete` / `rejected_geometry`
* `stats()` 输出 selected / rejected_incomplete / rejected_skew / rejected_stale /
  rejected_geometry。

自由运行 4×1440@20 的物理相位 skew 实测 P50 29–44 ms（逐次上电不同），
会偶发超过 50 ms 的 set（本次 60 s 中 2/1200），属于相机自由运行相位而非实现误差；
需要低 skew 时应使用软触发（见 §4）。

## 4. 相机参数与软触发

`config/live.json`（及 dir01 变体）映射：3072×2048/1440×1080 BayerRG8、free-run、
`image_node_num=2`、`LatestImagesOnly`、grab timeout 150 ms、曝光/增益/AWB 全部锁定、
USB ways/transfer size 按配置。
软触发（`camera.software_trigger=true`，默认关）：每相机线程到达 barrier 后，
由最后到达的线程对所有相机依次 `TriggerSoftware`，再一起 grab；`TriggerDelay`
可由环境变量 `HIKQ_SOFT_TRIGGER_DELAY_US=0,10,20,30`（按相机序号、微秒）逐相机设置。
本机验证：单相机软触发 20 fps、61/61 set；**四路同时软触发在 1440 下出现
`transport` 只有 1555200 的 10%–38%（lost_packets=0）的截断帧**，与已知 4×3072
USB 带宽/集线器问题同类，因此默认保持 free-run，软触发路径代码保留但未做四路量产验证。

## 4.1 incomplete 看门狗（软重连）

4×3072 在共享 hub 上会出现“粘滞饥饿”：某路只收到 transport 固定的截断帧
（lost_packets=0），同一 session 不恢复；单独 `stop()/start()` 能立即清除。
为此每相机线程内运行一个看门狗（纯逻辑在 `src/live/capture_watchdog.hpp`）：

* 触发（先到者）：连续 **20 个** incomplete 帧；或 **2 s** 没有发布过完整帧
  （incomplete 与 grab timeout 共用同一“最后完整帧”时钟）。
* 动作：Warn 记录 camera/serial、累计 incomplete、连续 run、transport/expected、
  lost_packets、距上次完整帧毫秒数、累计 reconnects/watchdog_reconnects、退避时长；
  然后 `close → open(apply) → start` 软重连，退避阶梯 **1 s → 2 s → 5 s 封顶**
  （每次重连升一级，收到任一完整帧后清零）。重连期间清空该路旧 ring 帧，
  下一帧完整帧到达后看门狗计数与退避阶梯复位。
* 不抛异常、不忙等：退避在 `condition_variable` 上 `wait_for`，`stop()` 会立即
  唤醒并 join；重连本身在采集线程内完成，不阻塞主循环。
* 诊断字段（`camera_source_diagnostics.hpp`）：`watchdog_reconnects`、
  `incomplete_run`、`last_transport`、`last_expected`。

实测 4×3072@8 free-run 60 s（临时配置，`hik_quad_live --stitch none --display none`）：

| 运行 | 看门狗重连 | 每路 fps | 每路帧数 | 配对 |
| --- | --- | --- | --- | --- |
| 第一次 | 8 次（均为“2 s 无完整帧”，transport 2644756/301844/4086548 等） | 7.80 | 372 | 0/372（free-run skew 102 ms > 50 ms 门限） |
| 第二次 | 1 次（transport 383764/6291456，2.04 s 无完整帧） | 7.80 | 464 | 0/464（skew 79 ms） |

结论：看门狗能把这些相机的“永久 0 帧”拉回接近 8 fps，没有一路饿死；但 @8 的
自由运行相位差（约 79–102 ms，接近 125 ms 帧周期）必然超过 50 ms 配对门限，
所以 **@8/@10 仍不推荐用于配对输出**，需要先解决 USB 传输并上软触发/硬件同步。
4×1440@20 free-run 60 s 未触发看门狗（incomplete=0）。

## 4.2 软触发节拍器与分相机错峰

`config.software_trigger=true`（默认 false，free-run 行为完全不变）时，4 个采集线程
每轮通过 `waitForTriggerRound()` 汇合；最后一个到达的线程（“最后一棒”）负责
触发全部相机。在此之前它按 `config.fps` 的周期（1/fps）节拍等待：

* `next_trigger_deadline` 用 `steady_clock`；首轮立即触发（deadline 为空时取 now）；
  每轮 `scheduled = max(deadline, now)`（落后不补发，避免停顿后突发），触发后
  `deadline = scheduled + 1/fps`。
* 等待用 `trigger_ready.wait_until(lock, scheduled, stop)`；`stop()` 立即唤醒并
  join。其他 3 个线程继续在 `trigger_ready` 上等本轮通知，不忙等。
* 逐相机错峰用环境变量 `HIKQ_SOFT_TRIGGER_DELAY_US=0,5000,10000,15000`（逗号分隔，
  单位 µs，对应 cam0..cam3，缺省 0），写入各自 `TriggerDelay`。
* 目的：既限制触发轮次不超过传感器帧率（此前无节拍时 4 线程一抱团就以最大速率
  猛打，是 1440 软触发截断 10–38% 的主因），又把 4 路 USB 突发在时间上摊开。

实测矩阵（`capture_bench --source camera`，曝光 15 ms，`--stitch none --display none`）：

| 配置 | 错峰 (µs) | 时长 | 每路 fps | 配对率 | skew P50/P95 | incomplete | watchdog |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4×1440@20 软触发 | 0/5000/10000/15000 | 60 s | 20.0 | **1201/1201 = 100%** | **15.98 / 17.82 ms** | 0 | 0 |
| 4×3072@8 软触发 | 0/10000/20000/30000 | 60 s | 0（全截断） | 0 | — | 128/60 s | 36 |
| 4×3072@8 软触发 | 0/15000/30000/45000 | 30 s | 0（全截断） | 0 | — | 20/30 s | 20 |
| 4×3072@8 软触发 | 0/30000/60000/90000 | 20 s | **7.98** | 0（skew 91.7 ms） | 91.75 / 92.0 ms | **0** | 0 |
| 4×3072@8 自由运行（对照） | — | 60 s | 7.80 | 0（skew 79–102 ms） | 79–102 ms | 1–8 次粘滞 | 1–8 |
| 单 3072@8 软触发（隔离） | 0 | 15 s | 8.0 | 121/121 = 100% | 0（单路） | 0 | 0 |

结论：

1. **1440@20 软触发 + 15 ms 内错峰可行且优秀**：配对 100%，skew P95 17.8 ms
   （自由运行 29–44 ms），零截断、零看门狗。即 1440 的推荐同步模式。
2. **3072 的瓶颈是主机侧 USB 突发带宽，不是触发方式**：四路同时触发时，
   某些相机稳定截断在固定长度（如 301844/334612/6291456，lost_packets=0）；
   把错峰拉到 90 ms（0/30/60/90 ms）后 **0 截断、四路均 7.98 fps**，证明只要
   传输窗口摊开就完整。
3. 但 3072 需要约 90 ms 的错峰才能避免截断（4×6.29 MB 在 45 ms 内仍会塌缩），
   而 90 ms 错峰带来 91.7 ms skew，必然超过 50 ms 配对门限——**在 8–10 fps
   帧周期内“既同步又不截断”不可兼得**。3072 四路同步需要 USB 拓扑/带宽改造
   （独立控制器或更低分辨率），或提高帧率不可行时放弃四路 3072 配对。
4. 单相机 3072 软触发 100% 完整，进一步排除“触发模式本身”的问题。

## 5. 回放

`ReplayFrameSource` 的 sync1440 模式用 `meta.json` 的 `device_timestamp_ticks`
走与实时相同的配对路径：每帧 `device_ts_ns = 全局锚点(host mono) + (ticks/hz - 锚点 ticks/hz)
- exposure`，锚点取第一个可用帧的 `host_timestamp_ms` 与当前 monotonic/system 偏移。
这样回放 skew 等于录制时的设备 tick 差（0.9–5.0 ms），而不是 host 到达时间差（约 37 ms），
与 meta 中记录一致；视频模式（fullres/live1440）保持 `device_ts_ns=-1`、四路共享
host 接收时间，行为不变。回放受 PNG 解码限制约 180–200 ms/set；`setCount()` 给出
sync 目录组数，循环由 `loop` 控制。

## 6. bench 与测试

`tools/capture_bench`：`--config/--source camera|replay/--replay-dir/--replay-mode
auto|synced|videos/--duration/--width/--height/--fps/--count/--serials/--csv`。
输出每相机 fps、帧间隔 P50/P95/P99、set skew（全部与已配对）P50/P95/P99、
stale/timeout/empty、capture→set 延迟、不同 buffer 数/复用次数、RSS、drop_reason 计数；
CSV 默认到 `data/bench/capture_*.csv`，列为 set/index/latency/pair_ok/skew/drop_reason/
每相机 mid/rx/device_ns/ticks/tick_hz/exposure/complete/interval。

确定性测试（不依赖相机）：
* `tests/test_capture_sync.cpp`：sync1440 40 组逐组配对 40/40，skew 0.899–5.007 ms，
  且与 `exposureMidNs()` 的极差一致；skew 拒绝、缺帧 incomplete、stale 三个合成用例。
* `tests/test_capture_timestamps.cpp`：已知 tick 频率亚 100 µs 映射误差、未知频率
  200 ppm 漂移回归、ticks=0 回退、reset 重锚、`selectNearest` 与中位数语义。

## 7. 实测（2026-12-03，Jetson Orin，`build-dir01`，`scripts/with_cameras.sh`）

| 场景 | 结果 |
| --- | --- |
| 4×1440@20 free-run 60.0 s | 1200 sets，0 incomplete，0 timeout，0 stale，pair_ok 99.83%；skew P50 38.4 / P95 39.8 / P99 40.1 ms；每相机 19.98–20.00 fps，帧间隔 P50 49.99 ms、P99 ≤50.25 ms；capture→set P50 0.07 ms；buffer distinct=24 全程恒定 |
| 4×1440 free-run 5 s | 100 sets，pair_ok 97–99%，skew P50 29–44 ms（上电相位不同），2–3 次 >50 ms 拒绝 |
| 1×3072@20 free-run 10 s | 201 sets，100% pair，20.015 fps，0 丢帧，RSS +101 MB（6×6.29 MB 池 + SDK） |
| sync1440 回放 12 s（循环） | 66 sets 100% pair，skew P50 4.17 / P95–P99 5.01 ms，与 meta 0.9–5.0 ms 一致 |
| 单相机软触发 3 s | 61 sets，20.0 fps，skew 0（单路） |
| 4×3072@8 free-run 60 s（`hik_quad_live --stitch none --display none`） | 每路 7.8 fps、372–464 帧，无永久饿死；看门狗软重连 1–8 次；free-run skew 79–102 ms → 配对 0（>50 ms 门限） |
| 4×1440@20 软触发 60 s（错峰 0/5/10/15 ms） | 1201 sets，20.0 fps，配对 100%，skew P50 15.98 / P95 17.82 ms，incomplete=0 |
| 4×3072@8 软触发 20 s（错峰 0/30/60/90 ms） | 每路 7.98 fps、0 截断，skew 91.7 ms → 配对 0（错峰本身超门限） |
| CTest | 14/14 通过（含新增 2 个确定性测试） |

命令示例：

```bash
cmake -S . -B build-dir01 && cmake --build build-dir01 -j2
scripts/with_cameras.sh ./build-dir01/tools/capture_bench \
  --config config/live-dir01.json --source camera --duration 60 \
  --csv data/bench/capture_camera_1440_60s.csv
./build-dir01/tools/capture_bench --config config/live-dir01.json \
  --source replay --replay-mode synced --duration 12 \
  --csv data/bench/capture_replay_sync1440.csv
ctest --test-dir build-dir01 -j1
```

## 8. 未完成 / 风险

* 4 路上电后 tick 计数有固定 epoch 差；若换相机/固件导致 epoch 漂移，回归 offset 会
  跟随变化（滑窗 200 帧 ≈10 s 收敛）。未实现显式“tick 是否同源”的检测。
* 断线重连路径（指数退避、重开、不补旧帧）代码完整，但未做物理拔插验证。
* 四路软触发因 USB 传输截断未验证通过（见 §4）；低 skew 需求需先解决 4×3072 类
  USB 带宽/供电问题。
* free-run 下偶发 >50 ms 相位差会被 `max_skew_ms` 拒绝（本次 2/1200），属预期行为；
  若上层希望更多配对，可调大 `max_skew_ms`，但 pair 得到的帧仍可能相差近一帧。
* `ReplayFrameSource` 未加 preload 选项（bench 里 40 组解码约 7–8 s，内存在 77 MB
  峰值内），如需更快压测可后续在 `ReplaySourceOptions` 之外用内部缓存实现；
  当前不改冻结头文件。
* `src/camera_array.cpp` 的 `--serial` 缺省值修复：`open()` 对“配置文件中相机条目
  少于 camera_count”的追加项用 `configs.front()` 的配置填充（旧 app 行为仅在
  追加场景变化）；未加自动化测试（旧 app 无现有测试覆盖）。
