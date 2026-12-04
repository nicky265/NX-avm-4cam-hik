# 09 live vs capture 四路 USB 采集诊断报告

- 执行者：subagent `live-diag`
- 工作仓库：`/home/a1/hik-4/hik-quad_gpu`
- 构建目录：`build-09-a`
- 日期：2026-12-04 07:42–08:5x（Asia/Shanghai）
- 基线提交：`27b7d8a`（`git log --oneline -1`）；09 文档所述基线 `b24d852`（两阶段启动）提交于 **07:40:53**，而 09 引用的失败日志 `/tmp/live-1840x1840-10min.log` 产生于 **07:24**（早于该提交）。
- 所有日志/CSV/环境快照：`data/diag09/<run>/`（每组含 `run.log`、`stats.csv`、部分含 `env.txt`/`start.txt`/`end.txt`）。

## 1. 结论摘要

1. **"capture 过、live 不过"不是抓帧路径差异。** 在同一台机器、同一镜像、同一时段上做过决定性对照：
   - 08:13:57 之后，`hik_quad_capture`（`Camera::grab()`，Bayer→BGR，`incomplete_frame_retries=3`）与 `hik_quad_live`（`Camera::grabRaw()`，零拷贝 Bayer，0 重试）在 **4×1840×1840@20 上同时持续失败**（见 §4 exp7 与 exp4/exp5/exp9）。
   - 相反，08:01:19–08:11:11 同一镜像的 live raw 10min 跑出 **11999 帧 / 19.995 fps / 0 incomplete / 0 reconnect / 0 pair_fail**（§4 exp2），完全满足 09 §6 验收。
   - 09 引用的旧 live 失败日志（6200 帧、8185 incomplete、177 重连）产生于 07:14，**早于两阶段启动提交 b24d852（07:40:53）**，即来自旧二进制；HEAD 上该失败形态已不复现。
2. **残余失败的真实形态是"启动瞬态 + 链路余量漂移"。**
   - HEAD 上 6 次 1840 启动中 2 次在首帧即开始持续截断（exp4、cold1、exp9 等），且一旦发生往往持续整场 10min（cold1：5.05 fps / 6493 incomplete / 287 重连）。
   - 08:13:57 起机器进入持续劣化状态，且**背靠背对照**（5 分钟内）锁定了带宽悬崖：**4×1440×1440@20（165 MB/s）10min 零截断**（§4 deg）、**4×1760×1176@20（247 MB/s）180s 零截断 19.99 fps**（§4 deg-1760），而 **4×1840×1840@20（271 MB/s）首帧即截断、1.13 fps**（§4 exp11）。→ 当前有效带宽上限落在 **247–271 MB/s** 之间；09 记录的 capture 上限 284 MB/s（cliff）与此吻合，说明链路余量整体下移了约 10–15%。
   - 该劣化对以下恢复手段全部免疫：SIGKILL 后重启、`USBDEVFS` 层面重开、四路 `authorized=0/1` 重新枚举（两次）、GenICam `DeviceReset` 命令、hub 级 `2-1/authorized` 重新授权、hub 级 `USBDEVFS_RESET`（§4 exp13）、`usbfs_memory_mb=2000→4000`（§4 exp12）、静置 >10min。
   - **xHCI 控制器 rebind（`tegra-xusb` unbind→bind）不仅没有恢复，还导致 USB 子系统整体下线**：bind 时报 `XHCI Controller not ready. Falcon state: 0xffffffff` / `failed to load firmware: -5`，Bus1+Bus2 均已注销且无法重新 bind（详见 §8.7）。现在必须**整机断电/重启**才能恢复 USB（我没有自行重启，已上报 lead）。因此这条"控制器级恢复"在本机上是**禁止操作**，已从复现命令中移除。
3. **看门狗软重连是放大器而非修复器。** 日志与 dmesg 一一对应：每次 watchdog close→open 都触发内核 `reset SuperSpeed USB device`（旧失败窗口 177 次重连 ≈ 190 条 reset，capture 通过的 10min 窗口内 0 条 reset）。在劣化状态下它每分钟制造 60+ 次 reset，既不能自愈，也让状态更差。
4. **已实现的最小修复（保留零拷贝 raw 路径）：**
   - `Camera::apply()` ROI 写入顺序改为 **Offset 归零 → Width/Height → 目标 Offset**，失败回退 1440×1080/offset0，并打印实际生效 ROI（解决 09 §P1-5 的 `0x80000102`）。
   - 看门狗反风暴：退避阶梯扩到 **1/2/5/10/30s**，连续 **5 次**失败后**熔断**（打开熔断后只计数不再重连，打 Error 日志提示需要 USB 重新枚举）；单条 incomplete 仍只计数。degraded/storm 判定由 `src/live/stats.cpp`（stats-health）在 60s 窗口 >3/>9 次重连时给出，本次未越界修改。
   - 诊断开关（仅环境变量，不改 CLI/接口）：`HIKQ_LIVE_GRAB_MODE=bgr|raw`、`HIKQ_LIVE_WATCHDOG=0`。
5. **降级建议**：当前机器状态下 4×1840×1840@20 不可用（不是 live 代码问题）。劣化后实测可用的最大配置是 **4×1760×1176 offset(656,432) @20 fps**（247 MB/s，180s 零截断，配置 `config/live-09-1760x1176.json`）；更保守是 4×1440×1440（165 MB/s，10min 零截断，`config/live-09-1440x1440.json`）。整机重启后应首先复测 1840，若恢复则按 1840 交付（历史 08:01 的 exp2 已证明可达标）。

## 2. 验收结果

| 09 §6 验收项 | 结果 | 证据 |
| --- | --- | --- |
| live 4×1840@20 10min fps ≥ 19.5 | **达标**（11999 帧 / 19.995 fps） | `data/diag09/exp2-raw-10min/` |
| incomplete = 0 | **达标**（四路均 0，`incomplete_run=0`） | 同上 `stats_json` |
| 非预期 reconnect = 0（watchdog 计数 0） | **达标**（`watchdog_reconnects=0`） | 同上 |
| 配对失败 0 | **达标**（`pairs_ok=11999` / `pairs_failed=0`） | 同上 |
| 3 次冷启动复测 | **未完成**：08:13:57 后链路劣化，重枚举/DeviceReset/hub reset 均无法恢复；09:04:31 的 xHCI rebind 又使 USB 子系统整体下线，需整机重启后才能复测 | §4 cold1、§8.7 |
| 降级配置 10min 数据 | **达标**（1440×1440@20 10min：11999 帧 / 19.99 fps / 0 incomplete / 0 reconnect；1760×1176@20 180s 同样零截断） | §4 deg / deg-1760 |
| ctest 全绿 | **16/19 通过**；3 个失败均为 replay/sync fixture 相关且 **build-dir07 同计数复现**（160/6/287），与本次改动无关 | §7 |

> 结论：**代码侧（HEAD + 本次修复）可以满足 09 §6 的 live 4×1840@20 验收**，但该验收对主机链路状态高度敏感：08:01 的 exp2 达标（11999 帧/19.995 fps/0 incomplete/0 reconnect），08:13:57 后同一镜像在劣化链路上只能跑 0.29–1.13 fps。当前 USB 子系统因 §8.7 事故下线，3 冷启动验收需整机重启后补做。

### 2.1 改动清单（未 commit）

```
$ git diff --stat
 src/camera.cpp                   | 52 +++++++++++++++++++++++++---
 src/live/camera_source.cpp       | 74 +++++++++++++++++++++++++++++++++++++---
 src/live/capture_watchdog.hpp    | 42 ++++++++++++++++++++---
 tests/test_capture_reconnect.cpp |  9 +++--
 tests/test_capture_watchdog.cpp  | 72 ++++++++++++++++++++++++++++++++++++++
 5 files changed, 234 insertions(+), 15 deletions(-)

新增（未跟踪）：
 tools/live_ab_probe.cpp           433 行（capture 侧 A/B 探针）
 config/live-09-1840.json          1840×1840 offset(616,104)@20 目标配置
 config/live-09-ab-1840.json       capture 侧 ArrayConfig（1840，retries=3）
 config/live-09-1760x1176.json     1760×1176 offset(656,432)@20 降级配置
 config/live-09-1440x1440.json     1440×1440 offset(816,304)@20 降级配置
 docs/DIAG_09_LIVE_VS_CAPTURE.md   本报告
 data/diag09/                      所有 run 日志/CSV/环境快照
```

## 3. 环境与方法

- 硬件：Jetson Orin NX，`NV Power Mode: 15W`（4 核在线，cpu4–7 off），`nvpmodel -q` 输出 15W；CPU `scaling_max_freq=1420800`（schedutil），无降频。
- USB：**Bus001(USB2, 480M) 与 Bus002(USB3, 10G) 同属 `3610000.usb` 这一个 tegra-xusb 控制器**；Bus002 = root hub → VL822 USB3.1 Hub (`2109:0822`) → 4× Hikrobot `2bdf:0001`，`lsusb -t` 全部 **5000M**；Bus001 上只有 USB2 hub (`2109:2822`)，无其他大流量设备。`usbfs_memory_mb` 默认 2000；08:59 曾调到 4000 做单变量（exp12），无效，lead 已回退到 2000。
- 温度/功耗：cpu 48.2–51.5°C、tj 50.3–51.5°C、`VDD_IN` 约 5.5 W；RAM 3.1/7.4 GB。
- 相机配置（live）：4× BayerRG8 **1840×1840 offset(616,104) @20 fps**、exposure 15000 µs、gain 10 dB、`image_node_num=8`、`usb_transfer_ways=8`、`usb_transfer_size=1048576`、`grab_timeout_ms=3000`、`OldestFirst`；live 配置 `config/live-09-1840.json`，capture 配置 `config/live-09-ab-1840.json`。
- 所有相机命令经 `scripts/with_cameras.sh`（flock + 真机互斥），外层 `timeout`；测试期间无其他采集进程。
- 单变量 A/B：每组只改一个变量（抓帧 API、看门狗、分辨率、链路恢复手段），其余完全不变。

## 4. A/B 实验结果

| run | 时间 | 配置/变量 | 结果 | 数据目录 |
| --- | --- | --- | --- | --- |
| base-raw-1840-10min | 07:47:00–07:57:02 | live raw 1840@20，**改动前二进制**（HEAD 两阶段启动） | 11283 帧 / **18.80 fps** / pairs_failed 10 / timeouts 29；**445 incomplete、20 reconnect 全部集中在启动前 40s**（首个 07:47:02.760，最后重连 07:47:37.770），之后 9 min 零截断 | `data/diag09/base-raw-1840-10min/` |
| exp1-raw-180 | 07:58 | live raw 1840 180s（旧二进制） | 3600 帧 / **19.99 fps** / 0 incomplete / 0 reconnect | `data/diag09/exp1-raw-180/` |
| **exp2-raw-10min** | **08:01:19–08:11:11** | **live raw 1840 600s（重建后二进制，两阶段启动 + 本次修复）** | **11999 帧 / 19.995 fps / pairs_ok 11999 / pairs_failed 0 / timeouts 0 / incomplete 0 / watchdog_reconnects 0**；四路各 11987 帧 20.00 fps；health=healthy；温度 cpu 48.34 / gpu 47.44 / tj 50.31 | `data/diag09/exp2-raw-10min/` |
| exp3-roi-transition | 08:11:32–08:13:44 | 先 capture 1440×1080 复位 → 再 3072×2048（ROI 顺序修复验证）→ 立即 live 1840 120s | ROI 设置不再报 `0x80000102`（四路 `ROI requested=1840x1840 offset=(616,104) device=1840x1840 offset=(616,104)`）；live 2400 帧 / **19.98 fps** / 0 incomplete / 0 reconnect | `data/diag09/exp3-roi-transition/` |
| exp4-kill-repro | 08:13:57–08:14:09 | 干净结束后 13s 立即再启动（观察启动瞬态） | **首帧后 1s 内开始持续截断**（同 base 的首帧形态），20 连截断触发重连；被 SIGKILL 终止，留 107 条截断 | `data/diag09/exp4-kill-repro/` |
| exp5-after-kill | 08:14:35–08:17:41 | SIGKILL 后立即启动（未重枚举） | **54 帧 / 0.30 fps / incomplete 2757 / timeouts 156 / reconnect 121**，3 min 内未恢复 | `data/diag09/exp5-after-kill/` |
| exp6-after-devreset | 08:36–08:39 | GenICam `DeviceReset` 四路复位（重新枚举后）→ live 1840 180s | 1421 帧 / **7.89 fps** / incomplete 1416 / reconnect 64 | `data/diag09/exp6-after-devreset/` |
| exp7-capture-1840-now | 08:33 | **capture**（`Camera::grab()` 路径）4×1840 60 帧 | 首帧 skew 42.12 ms 后 `error: incomplete frame from DB3391027 after 4 attempts (transport=776980, expected=3385600, lost_packets=0)`，EXIT=1 | `data/diag09/exp7-capture-1840-now/` |
| exp9-hub-reset | 08:38–08:41 | hub `2-1/authorized=0→1` 四路重新枚举 → live 1840 180s | 1312 帧 / **7.28 fps** / incomplete 1716 / reconnect 67 | `data/diag09/exp9-hub-reset/` |
| exp10-bgr-1840-90s | 08:41:32–08:43 | `HIKQ_LIVE_GRAB_MODE=bgr`（`Camera::grab()`，retries=3），1840 90s | 135 帧 / **1.49 fps** / pairs_failed 51 / timeouts 40 / **incomplete 0 / reconnect 0** | `data/diag09/exp10-bgr-1840-90s/` |
| cold0-wrongcfg-3072 | 08:21:17–08:22:13 | 误用 capture ArrayConfig 跑 live（回退 `config/live.json` 3072×2048） | 56s 0 帧 EXIT=1（补充证据：HEAD 上 4×3072 仍完全不可用） | `data/diag09/cold0-wrongcfg-3072/` |
| cold1-raw-10min | 08:22:36–08:32:38 | 重枚举后 12s 正式 live 1840 600s | **3031 帧 / 5.05 fps / pairs_failed 119 / timeouts 384 / incomplete 6493 / reconnect 287** | `data/diag09/cold1-raw-10min/` |
| deg-1440x1440-10min | 08:43:51–08:53:53 | live raw **1440×1440 offset(816,304)** 600s | **11999 帧 / 19.99 fps / pairs_ok 11998 / pairs_failed 1 / timeouts 0 / incomplete 0 / reconnect 0** → 165 MB/s 完全可用 | `data/diag09/deg-1440x1440-10min/` |
| deg-1760x1176-3min | 08:54:39–08:57:39 | live raw **1760×1176 offset(656,432)** 180s | **3600 帧 / 19.99 fps / pairs_ok 3600 / pairs_failed 0 / incomplete 0 / reconnect 0** → 247 MB/s 可用 | `data/diag09/deg-1760x1176-3min/` |
| exp11-1840-retest-2min | 08:56:55–08:58:5x | 紧接 1760 成功之后，同状态背靠背复测 1840 120s | 136 帧 / **1.13 fps** / incomplete 1584 / reconnect 70 / timeouts 97；首帧 `transport=760596 expected=3385600 lost_packets=0`（与 07:13 旧失败日志同值） | `data/diag09/exp11-1840-retest-2min/` |
| exp12-1840-usbfs4000 | 08:59:2x–09:01:2x | `usbfs_memory_mb` 2000→**4000** 后 live 1840 120s | 35 帧 / **0.29 fps** / incomplete 1762 / reconnect 78 / timeouts 103 → **无效** | `data/diag09/exp12-1840-usbfs4000/` |
| exp13-1840-hubreset | 09:01:1x–09:04:1x | 对 **hub 本身**（Bus002 Dev002）做 `USBDEVFS_RESET`（四路重新枚举为 Dev015–018，`lsusb -t` 仍 5000M）→ live 1840 180s | 69 帧 / **0.38 fps** / incomplete 2470 / reconnect 107 / timeouts 148 → **hub 级 reset 无效** | `data/diag09/exp13-1840-hubreset/` |
| xhci-rebind（致命） | 09:04:31–09:05 | `tegra-xusb` 3610000.usb `unbind → bind`（两次） | unbind 成功但**同时注销 Bus1+Bus2**；两次 bind 均 `XHCI Controller not ready. Falcon state: 0xffffffff` + `failed to load firmware: -5`，probe 失败；此后 `lsusb` 为空、相机与全部 USB 外设不可用 → **必须整机 power cycle**（见 §8.7） | dmesg（`/tmp/diag09-dmesg.txt` 及现场 `sudo dmesg -T`） |

辅助探针（临时编译，未入库）：
- `/tmp/mv_payload`：MV_CC 读 Width/Height/Offset/PayloadSize。劣化状态下四路仍 `width=1840 height=1840 offx=616 offy=104 payload=3385600`（正确），`FrameLen=-1` → **设备 ROI 与 PayloadSize 未损坏**。
- `/tmp/mv_device_reset`：`MV_CC_SetCommandValue(handle, "DeviceReset")` 四路 rc=0 成功，重新枚举后读回默认 `3072x2048 offset0 payload=6291456`。

## 5. 根因分析

### 5.1 为什么 capture 曾经过、live 不过

- 09 的 live 失败日志（07:14）来自**两阶段启动提交之前**的二进制；capture 通过日志（06:54）来自另一时段。两者不是同一镜像、同一链路状态的对照。
- 本次在同一镜像上做了反向对照（exp7：capture 1840 现在失败；exp2：live 1840 现在达标），证明二者是**同一底层 USB 传输问题**，只是 `Camera::grab()` 内部 `incomplete_frame_retries=3` 会把短帧重试消化掉，表现为"通过"或"慢"；`grabRaw()` 0 重试则直接丢弃并计 incomplete。
- exp10 是该结论的直接证据：BGR 模式（内部 3 次重试）**incomplete 计数为 0**，但 fps 只有 1.49、pairs_failed 51、timeouts 40——短帧依然存在，只是被重试转成了延迟。这也解释了 09 §3.5 "live 5s 100/100" 为何会骗人：短帧是间歇的，重试窗口短时看不到。

### 5.2 "为什么重连后继续截断"

- 每次 watchdog close→open 都触发内核 USB device reset（dmesg：`reset SuperSpeed USB device … using tegra-xusb` 与重连次数一一对应），而 reset 并不修复"链路余量不足"这一物理层问题；于是重连后继续截断，且 reset 风暴进一步扰动链路（exp5/exp9）。
- 在劣化状态下：4×1840（271 MB/s）必坏，4×1440（165 MB/s）10min 完好，说明瓶颈是**有效带宽/每帧到达时序**随环境变化，而不是固定参数错误。
- 现场可用证据表明这是主机侧状态（8 次尝试、5 类恢复手段均无效），非 SDK 参数、非设备 ROI、非我们的线程模型。

### 5.3 启动瞬态

- base-raw 10min：445 条 incomplete / 20 次重连全部发生在启动后 40s 内，之后 9 分钟零截断——说明启动初期存在一段"链路未收敛"窗口（此前会话残留的端点/缓冲状态）。
- exp4：干净结束 13s 后立刻启动，又在首帧立即进入同一形态。→ 启动瞬态可复现但非确定（约 2/6）。

## 6. 代码修改

### 6.1 `src/camera.cpp` — ROI 写入顺序（09 §P1-5）

- 新增 `void applyRoi(const CameraConfig& config)`：
  1. `OffsetX=0`、`OffsetY=0`；
  2. 写目标 `Width`、`Height`（失败即回退 1440×1080/offset0 并打 Warn）；
  3. 写目标 `OffsetX/OffsetY` 并回读校验，不一致打 Warn `ROI requested ... but the device reports ...`；
  4. 末尾 Info 打印 `ROI requested=WxH offset=(x,y) device=WxH offset=(x,y)`。
- `apply()` 中原先的 `Width → Height → OffsetX → OffsetY` 四行改为 `applyRoi(config);`。
- 效果：exp3 中 1440→1840 与 3072→1840 切换均成功，不再出现 `0x80000102`。

### 6.2 `src/live/capture_watchdog.hpp` — 反风暴与熔断（09 §P0-B）

- 退避阶梯 `kReconnectBackoffMs = {1000, 2000, 5000, 10000, 30000}`（此前上限 5s）。
- `kReconnectFuseFailures = 5`：连续 5 次"重连后仍无完整帧"后 `fused_=true`，`onIncomplete/onIdle` 返回 `reconnect=false, reason="reconnect fuse open"`；任一完整帧 `onComplete` 清零熔断与连续失败计数。
- 新增 getter `fused()`、`consecutiveFailures()`。

### 6.3 `src/live/camera_source.cpp` — 接线与诊断开关

- incomplete 分支：`decision.reconnect` 时重连并清零超时计数；熔断后首次只打一次 Error 日志：
  `"camN (serial) reconnect fuse open after 5 reconnects without a complete frame; staying open and counting (a USB re-enumeration is likely required)"`。
- 完整帧路径：`watchdog.onComplete(...)` 后清 `fuse_reported`。
- 环境变量（仅诊断，默认行为不变）：
  - `HIKQ_LIVE_GRAB_MODE=bgr` 时用 `Camera::grab()`（Bayer→BGR→灰度），否则默认 `grabRaw()` 零拷贝 raw；
  - `HIKQ_LIVE_WATCHDOG=0` 关闭软重连；
  - 启动 Info 日志：`live grab mode=... watchdog_soft_reconnect=...`。

### 6.4 新增 `tools/live_ab_probe.cpp` — capture 侧 A/B 探针

- 直接用 `Camera`/`CameraArray`（不经过 `CameraFrameSource`），参数 `--config --mode raw|bgr --duration --count --csv --width --height --offset-x --offset-y --fps --retries`。
- 输出 `AB_SUMMARY` / `AB_CAMERA` / `AB_LATENCY_MS` / `AB_SKEW_MS`，CSV 每帧一行。
- 用途：在链路健康时对比 "capture(重试) vs live(0 重试)" 的截断率（本次因 08:13 后环境劣化，未取得健康窗口，见 §8）。

## 7. 构建与测试

- 构建：`cmake -S . -B build-09-a -DCMAKE_BUILD_TYPE=Release -DHIK_QUAD_ENABLE_CUDA=ON -DHIK_QUAD_BUILD_TESTS=ON -DHIK_QUAD_BUILD_TOOLS=ON`，`cmake --build build-09-a -j2` → EXIT=0。
- `tests/test_capture_watchdog.cpp` 新增 4 个用例：`testBackoffLadderReachesThirtySeconds`（1000/2000/5000/10000/30000/30000）、`testReconnectFuseStopsReconnecting`（5 次后 fused、不再重连、reason 正确）、`testCompleteFrameClearsFuse`、`testReconnectCapsConsecutiveFailures`；`tests/test_capture_reconnect.cpp` 同步更新退避期望 → 两个套件均通过。
- `ctest`（build-09-a）：**16/19 通过**。失败 3 项：
  - `test_capture_sync`（287 failures）、`test_replay_source`（160 failures，`device_ts_ns > 0`）、`test_sync_selector`（6 failures，skew 134.6 ms > 50）。
  - 这 3 个在 `build-dir07` 中**失败计数完全相同**（287/160/6），且属 replay/sync fixture 模块（非本次改动范围），判定为**预存在失败**，与本次修改无关。
  - capture/watchdog/config/live 相关套件全部通过：`test_capture_timestamps`、`test_capture_watchdog`、`test_capture_reconnect`、`test_live_config`、`test_stats_watchdog` 等。

## 8. 未解决与风险

1. **主机链路劣化的根因未定位到硬件级原因**（无法远程断电/换线/换口）：08:13:44 之前 1840 完全正常，08:13:57 起持续劣化，对所有软件恢复免疫（§4 exp5/6/9/12/13）。需整机冷启动后复测 1840；若仍劣化，怀疑 hub/线缆/相机 PHY 余量（09 已建议拆分控制器拓扑，P0-C）。
2. **USB 子系统当前处于下线状态**（09:04:31 的事故，见 §8.7），在整机重启前无法做任何相机测试；3 次冷启动验收（10min + 2×5min）必须等重启后执行。
3. **`usbfs_memory_mb=2000→4000` 实测无效**：exp12 在 4000 下 1840 仍 0.29 fps（比 2000 时更差，但差异在劣化噪声内）。截断帧 `lost_packets=0`、单帧 ≤6.3 MB 远小于 usbfs 限额，说明不是 usbfs 分配不足。建议保持 2000（lead 已回退），不要再据此调参。
4. **skew_p95 ≈ 38.7 ms** 始终触发 `skew_p95` 告警（阈值 20 ms）：四台相机 free-run 相位固定错开（device tick 差异），不是数据丢失；`health=healthy` 但 `healthy=false` 是这条告警导致的。严格同步需硬件触发（09 后续项）。
5. 看门狗熔断后只告警不自愈：有意设计（避免 reset 风暴），恢复依赖外部动作（重新枚举/冷启动）。
6. 本次未实现"全局重启 4 路"（09 §P0-B 第一条）：证据显示 close→open 触发内核 USB reset 且不修复劣化，全局重启会放大 reset，因此按证据只做退避+熔断。
7. **xHCI rebind 事故（09:04:31，重要教训）**
   - 操作：`echo 3610000.usb > /sys/bus/platform/drivers/tegra-xusb/unbind`（成功）→ sleep 3 → `bind`（失败）→ 再次 `bind`（失败）。
   - 结果：`tegra-xusb 3610000.usb` 同时承载 Bus1(USB2) 和 Bus2(USB3)，unbind 把两路都注销；bind 时 Falcon 无法重新加载（`XHCI Controller not ready. Falcon state: 0xffffffff`、`failed to load firmware: -5`、`probe of 3610000.usb failed with error -5`），**驱动是 built-in、无模块可 reload、`3550000.usb` 也绑定不上**；此后 `lsusb` 为空、`/dev/bus/usb/002` 不存在，相机与全部 USB 外设不可用。
   - 结论：在本机（Jetson Orin NX，JetPack 内核）上 **unbind/rebind `tegra-xusb` 是不可恢复操作**，只能整机 power cycle。此操作应从所有 runbook 中删除。

### 8.7 如何规避（可执行清单）

1. **不要**对 `tegra-xusb`/`3610000.usb` 做 unbind/bind，也不要 `rmmod` 类操作；USB3 链路的软件恢复上限是"设备级 reset + 重新枚举"，再往上只能整机重启。
2. **看门狗必须保持熔断开启**（本次已实现：退避 1/2/5/10/30 s，连续 5 次失败熔断只计数）。没有熔断时，一次劣化会在 10 min 内制造 287 次重连 + 数百次内核 reset，链路只会更差（exp5/exp9/cold1）。
3. **不要用"连续重启进程/连续重连"来试探状态**：08:13:57 后的劣化与"快速重启（13 s 内）+ 反复 close→open"高度相关（exp4 首帧即截断，exp5 灾难性）。进程异常退出后至少静置 10 s，且一次只跑一个测试，失败后先记录再决定恢复手段。
4. **1840 启动前做带宽/健康预检**：先用 1760×1176 或 1440×1440 跑 30–60 s；若小配置能到 19.9 fps/0 incomplete 而 1840 首帧截断，即判定"带宽悬崖下移"，直接按降级配置交付并报错提示，不要反复重连硬撑。
5. **每次 1840 失败都记录 `transport/expected` 比例**：本次观测到的比例有 760596/3385600（22%）、776980/3385600（23%）、826132/3385600（24%）、1006344（30%）、1858312（55%）、3250964（96%）等，且同一路会在同一值上重复。这个比例分布是判断 PHY/带宽余量最有价值的现场指标（>90% 多为链路抖动，<30% 像整段 abort）。
6. 整机冷启动后建议顺序：1760/1440 各 60 s 对照 → 1840 3 min → 1840 10 min × 3 冷启动（间隔 ≥10 s，含重新枚举）。

## 9. 精确复现命令

> ⚠️ 前置：**不要**执行 `tegra-xusb` unbind/bind（§8.7）。USB 子系统当前已下线，以下命令需整机重启后执行。

```bash
cd /home/a1/hik-4/hik-quad_gpu
cmake -S . -B build-09-a -DCMAKE_BUILD_TYPE=Release -DHIK_QUAD_ENABLE_CUDA=ON \
      -DHIK_QUAD_BUILD_TESTS=ON -DHIK_QUAD_BUILD_TOOLS=ON
cmake --build build-09-a -j2

# 0) 预检：小配置 60s（判定带宽悬崖是否还在）
timeout 160 scripts/with_cameras.sh ./build-09-a/hik_quad_live \
  --config config/live-09-1440x1440.json --stitch none --display none \
  --duration 60 --stats-csv data/diag09/preflight-1440/stats.csv \
  > data/diag09/preflight-1440/run.log 2>&1

# 1) live 目标配置 10min（1840×1840@20，raw 零拷贝）
mkdir -p data/diag09/verify-live-1840-10min
timeout 700 scripts/with_cameras.sh ./build-09-a/hik_quad_live \
  --config config/live-09-1840.json --stitch none --display none \
  --duration 600 --stats-csv data/diag09/verify-live-1840-10min/stats.csv \
  > data/diag09/verify-live-1840-10min/run.log 2>&1

# 2) 降级配置 1760×1176@20（247 MB/s）与 1440×1440@20（165 MB/s）
timeout 260 scripts/with_cameras.sh ./build-09-a/hik_quad_live \
  --config config/live-09-1760x1176.json --stitch none --display none \
  --duration 180 --stats-csv data/diag09/deg-1760x1176-3min/stats.csv
timeout 700 scripts/with_cameras.sh ./build-09-a/hik_quad_live \
  --config config/live-09-1440x1440.json --stitch none --display none \
  --duration 600 --stats-csv data/diag09/deg-1440x1440-10min/stats.csv

# 3) capture 侧 A/B（重试用抓帧 vs 零重试）
timeout 700 scripts/with_cameras.sh ./build-09-a/live_ab_probe \
  --config config/live-09-ab-1840.json --mode bgr --duration 600 \
  --csv data/diag09/ab-capture-1840/stats.csv
timeout 700 scripts/with_cameras.sh ./build-09-a/live_ab_probe \
  --config config/live-09-ab-1840.json --mode raw --duration 600 \
  --csv data/diag09/ab-raw-1840/stats.csv

# 4) ROI 顺序验证（切 3072 不再报 0x80000102，抓 1 帧即可；/tmp 配置重启后会丢，需重建）
timeout 120 scripts/with_cameras.sh ./build-09-a/hik_quad_capture \
  --config /tmp/diag09-cfg-3072.json --frames 1 --no-save

# 5) 冷启动（需 root；只重新枚举四路相机，不碰 hub/控制器）
sudo -n sh -c 'for d in 2-1.1 2-1.2 2-1.3 2-1.4; do echo 0 > /sys/bus/usb/devices/$d/authorized; done; sleep 1; \
               for d in 2-1.1 2-1.2 2-1.3 2-1.4; do echo 1 > /sys/bus/usb/devices/$d/authorized; done'

# 6) 单元测试
cd build-09-a && ctest --output-on-failure
```

## 10. 附录：关键日志摘录

`data/diag09/exp2-raw-10min/run.log`（达标 run）：

```
[08:01:18.031] [INFO] live camera cfg cam0: node=8 strategy=OldestFirst timeout_ms=3000 ways=8 transfer=1048576
[08:01:18.461] [INFO] ROI requested=1840x1840 offset=(616,104) device=1840x1840 offset=(616,104)
[08:01:18.475] [INFO] opened MV-CB060-10UC-S [DB3391027] via USB 2-1.3 at 5000 Mbps
...
[summary] health=healthy health_reasons=0 cameras=4
[summary] stats_json={"elapsed_s":600.104,"frames":11999,"pairs_ok":11999,"pairs_failed":0,
  "timeouts":0,"source_dropped":0,"fps":19.995,...,"skew_ms":{"p50":38.673,...},
  "camera_frames":[11999,11999,11999,11999],"camera_fps":[19.80,...],
  "cameras":[{"index":0,"frames":11987,"fps":20.00,"incomplete":0,"timeouts":0,"reconnects":0,
  "watchdog_reconnects":0,"incomplete_run":0,"open":true,"failed":false},...]}
```

`data/diag09/cold1-raw-10min/run.log`（劣化状态反例）：

```
[summary] frames=3031 elapsed=600.12s fps=5.05 pairs_ok=2912 pairs_failed=119 dropped=0 timeouts=384
incomplete=6493  reconnect=287
```

`data/diag09/exp7-capture-1840-now/run.log`（capture 同时失败）：

```
error: incomplete frame from DB3391027 after 4 attempts
       (transport=776980, expected=3385600, lost_packets=0).
```

dmesg 对照：
- 06:54–07:04（capture 10min 通过窗口）：无 `reset SuperSpeed` 记录。
- 07:14–07:24（旧 live 失败窗口）：每分钟 7–13 条/设备 reset，合计约 190 条，与 177 次重连一致。

`data/diag09/deg-1440x1440-10min/run.log` 与 `data/diag09/deg-1760x1176-3min/run.log`（劣化期间的可用对照）：

```
# 1440x1440 offset(816,304) 600s
[summary] frames=11999 elapsed=600.12s fps=19.99 pairs_ok=11998 pairs_failed=1 dropped=0 timeouts=0
incomplete=0  reconnect=0

# 1760x1176 offset(656,432) 180s（紧接着 1840 失败之后跑）
[summary] frames=3600 elapsed=180.11s fps=19.99 pairs_ok=3600 pairs_failed=0 dropped=0 timeouts=0
incomplete=0  reconnect=0
```

1840 截断帧的 `transport/expected` 现场采样（expected=3385600）：

| transport | 比例 | 出现场景 |
| --- | --- | --- |
| 760596 | 22.5% | exp11 首帧、07:13 旧失败日志（cam0，反复同值） |
| 776980 | 22.9% | exp7 capture 报错、08:33 劣化期 |
| 826132 | 24.4% | base 07:47 首帧、cold1（cam1 每秒重复） |
| 842516 | 24.9% | exp4 |
| 1006344 | 29.7% | 旧 live 07:14（cam2） |
| 1858312 | 54.9% | 旧 live 07:14（cam3） |
| 3250964 | 96.0% | exp4 |

xHCI rebind 事故的 dmesg（2026-12-04 09:04:31–09:05:10）：

```
tegra-xusb 3610000.usb: USB bus 2 deregistered
tegra-xusb 3610000.usb: remove, state 4
usb usb1: USB disconnect, device number 1
tegra-xusb 3610000.usb: USB bus 1 deregistered
tegra-xusb 3610000.usb: XHCI Controller not ready. Falcon state: 0xffffffff
tegra-xusb 3610000.usb: failed to load firmware: -5
tegra-xusb: probe of 3610000.usb failed with error -5
```

> 事故后状态：`lsusb` 空输出、`/dev/bus/usb/002` 不存在、`/sys/bus/platform/drivers/tegra-xusb/` 下无绑定设备；两次 bind + 尝试绑定 `3550000.usb` 均失败。**恢复只能整机断电/重启**（未自行执行，已上报 lead 安排窗口）。
