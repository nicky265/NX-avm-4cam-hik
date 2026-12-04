# 09 重启后冷启动验收结果（2026-12-04 09:11 重启）

本文档是 `docs/DIAG_09_LIVE_VS_CAPTURE.md` §8.7 事故后的**重启恢复验收**记录：整机于 2026-12-04 09:11 重启（xHCI unbind/rebind 事故救援），09:12 起在同一台机器上重新做 09 §6 的冷启动验收。所有相机命令均经 `scripts/with_cameras.sh`（flock 独占 + `timeout`），未做任何驱动/unbind 操作。

## 1. 结论（先给答案）

1. **4×1840×1840@20 可以稳定跑到 20 fps 且零截断，但"每次冷启动都达标"不成立（本次 3 次 10min 中 2 次达标）**：
   - `cold1` 10min：11999 帧 / **20.00 fps** / incomplete=0 / reconnect=0 / pairs_failed=0 ✅
   - `cold4` 10min：11999 帧 / **19.99 fps** / incomplete=0 / reconnect=0 / pairs_failed=0 ✅
   - `cold5` 10min：8358 帧 / **13.93 fps** / **incomplete=2370** / reconnect=106 / pairs_failed=43 ❌（开局即处于坏链路状态，约第 4 分钟自行恢复后满速，均值被拖低）
   - 回答 lead 的问题：**3×10min 并没有全部 ≥19.5 fps 且 0 incomplete**；2 次完美、1 次失败，失败原因是"开机/枚举时 USB3 链路训练落在差状态"的**彩票**，不是采集代码。
2. **同一二进制、同一配置，重新枚举（`authorized 0→1`，即 USB3 重训练）后可以立刻从 7 fps 恢复到 19.97 fps**：run A（未重枚举、紧接 1440/1760 之后启动 1840 180s）7.02 fps → 重新枚举后 run B 60s 19.97 fps / 0 截断。
3. **判定：主机侧 USB3 链路训练/PHY 均衡器状态问题，271 MB/s（4×1840@20）压在这套 VL822 hub + 单控制器的余量边缘。** 证据：坏状态下截断帧 `transport` 固定为 `expected` 的 ~23–24%（如 793364/3385600=23.4%、842516/3385600=24.9%），`lost_packets=0`、同路同值反复出现、四路均衡；1760×1176（247 MB/s）与 1440×1440（165 MB/s）完全不受影响；DeviceReset / usbfs 4000 / hub 重授权 / hub USBDEVFS_RESET 均无效而重新枚举有效；dmesg 无 xHCI 错误。
4. **规避方式**：启动时直接以 1840 启动；**不要**"先跑 1440/1760 再切 1840"（run A 正是该顺序）；若运行中必须切换，切换后需重新枚举/重启。生产启动脚本建议：先 `authorized 0→1` 重新枚举，再 5 s 探测（fps<18 或出现 incomplete 就再枚举一次，最多 2 次）——本次未实现自动化，属建议。
6. **启动护栏 `scripts/live_1840_guard.sh` 已实现并实测**（§10）：重新枚举 + 单会话 60 s 热身检查 + 最多 3 次重试。3 次 10 min 得 **2/3 达标**（1 次被护栏从 warm-bad 重试修复，1 次一次通过，1 次长跑后段 6 条截断未达标）；结论："开局坏链路"可被护栏修复，"长跑后段零星截断"不能，1840 的 0 incomplete 属概率事件（详见 §10.3 建议）。
5. **默认配置已切换为 1840**：`config/live.json` = 1840×1840 offset(616,104) + `stitch.backend=none`；3072 拼接保留 `config/live-3072-stitch.json`（3072×2048 offset(0,0) + `stitch.backend=cpu`）。**1840 拼接未标定（06 范围）**，默认配置显式关闭拼接，不会静默用错 LUT。

## 2. 测试环境（09:12–10:05）

| 项 | 值 |
|---|---|
| 机型 | Jetson Orin NX（4 核，`nvpmodel` = **15W**） |
| USB 拓扑 | Bus 002（10000M root, tegra-xusb）→ Port 001 hub `2109:0822`（10000M）→ 4 个 `2bdf:0001` 相机，全部 5000M |
| 相机 | DB3391027 / DB3391030 / DB3391045 / DB3391073（`lsusb` 4 × `2bdf:0001`） |
| usbfs | `usbfs_memory_mb=2000`（09 建议 4000；劣化期 exp12 证明对 1840 截断无影响） |
| loadavg | 6.8（内核 `[GEVThread0]` D 状态造成的假负载，CPU 实际空闲） |
| 温度 | cpu 49.4–50.6 °C / gpu 48.0–48.8 °C / tj 51.1–52.1 °C |
| 构建 | `build-09-a`（`cmake --build build-09-a -j2`，EXIT=0）；`git log` = `1756a0a` docs + `b54111c` fix（ROI fallback + watchdog fuse + A/B） |
| 相机占用 | 每段 `with_cameras.sh` 独占；每段 ≤ 10.5 min |

## 3. 验收矩阵（全部实测，`data/diag09/`）

| 运行 | 配置 | 时长 | 帧数 | fps | incomplete | reconnect | pairs_failed | 备注 |
|---|---|---|---|---|---|---|---|---|
| `reboot-check/capture-1frame.log` | 4×1840 capture | 1 帧 | 1 | — | — | — | — | 四路在线，`frameset 1 skew=40.4692ms` |
| `reboot-1760x1176-60s/` | live 1760×1176 | 60 s | 1200 | **19.97** | 0 | 0 | 0 | 低带宽对照 |
| `reboot-1440x1440-60s/` | live 1440×1440 | 60 s | 1200 | **19.97** | 0 | 0 | 0 | 低带宽对照 |
| `reboot-1840-180s/` | live 1840 | 180 s | **1269** | **7.02** | **1686** | **69** | 25 | ⚠️ run A：未重新枚举、紧接 1440/1760 之后启动 |
| `reboot-1840-60s-cold2/` | live 1840 | 60 s | 1200 | **19.97** | 0 | 0 | 0 | run B：重新枚举 + 10 s 后启动 |
| `reboot-1840-cold1/` | live 1840 | 600 s | **11999** | **20.00** | **0** | **0** | **0** | ✅ 10min 冷启动 #1 |
| `reboot-1840-cold2/` | live 1840 | 300 s | 6000 | **19.99** | 0 | 0 | 0 | ✅ 冷启动 #2 |
| `reboot-1840-cold3/` | live 1840 | 300 s | 6000 | **19.99** | 0 | 0 | 0 | ✅ 冷启动 #3 |
| `reboot-1840-cold4/` | live 1840 | 600 s | **11999** | **19.99** | **0** | **0** | **0** | ✅ 10min 冷启动 #4 |
| `reboot-1840-cold5/` | live 1840 | 600 s | **8358** | **13.93** | **2370** | **106** | 43 | ❌ 10min 冷启动 #5：开局坏链路，约 4 min 后自愈 |
| `reboot-default-1840-10s/` | **默认 live.json** | 10 s | 200 | **19.72** | 1 | 0 | 0 | ✅ 默认配置 1840 启动成功（见 §6） |

冷启动定义：上一进程完全退出 → 对四路 `2-1.1..2-1.4` 写 `authorized 0→1` 重新枚举 → `sleep 10` → **直接以 1840 启动**（中间不跑 1440/1760）。

每 10min 运行细节：

| 运行 | 每路帧数 | 每路 fps | skew p50 / p95 (ms) | 温度 cpu/gpu/tj (°C) | dmesg 新增 reset | CSV/日志 |
|---|---|---|---|---|---|---|
| cold1 | 11999×4 | 20.00×4 | 36.81 / 36.90 | 49.97 / 48.38 / 51.41 | 0 | `reboot-1840-cold1/{stats.csv,run.log}` |
| cold4 | 11999×4 | ≈20.00×4 | 37.13 / 37.62 | 50.56 / 48.84 / 52.12 | 4（开流时每路 1 条） | `reboot-1840-cold4/{stats.csv,run.log}` |
| cold5 | 8358 总 | 前 4 min 0.3–0.4，恢复后 19.8 | 后段 38.2 / 38.3 | 49.59 / 48.50 / 51.81 | **44**（重连风暴） | `reboot-1840-cold5/{stats.csv,run.log}` |
| cold2 | 6000×4 | 19.99×4 | 38.39 / 38.47 | 49.75 / 48.03 / 51.12 | 8（含重新枚举） | `reboot-1840-cold2/` |
| cold3 | 6000×4 | 19.99×4 | 38.06 / 38.23 | 49.97 / 48.47 / 51.53 | 8（含重新枚举） | `reboot-1840-cold3/` |

## 4. 失败样本证据

### 4.1 run A（重启后首次枚举、未重枚举，接 1440/1760 之后，180 s）

`data/diag09/reboot-1840-180s/`：`frames=1269 elapsed=180.65s fps=7.02 pairs_ok=1244 pairs_failed=25 timeouts=95`、`incomplete=1686`、`reconnect=69`，四路 546/384/363/393 条截断（均衡），skew p95 57.61 ms（正常 36–39 ms）。首条 incomplete 在开跑后 ~10 s：`cam0 transport=793364 expected=3385600 lost_packets=0`，同路反复出现同一固定值。一次 `authorized 0→1` 重新枚举后 run B（60 s）恢复 19.97 fps / 0 截断。

### 4.2 cold5（重新枚举后仍落入坏状态，10 min）

`data/diag09/reboot-1840-cold5/`（09:54:54 start → 10:05:08 end）：`frames=8358 elapsed=600.10s fps=13.93 pairs_ok=8315 pairs_failed=43 timeouts=160`、`incomplete=2370`、`reconnect=106`、fuse=0、dmesg 新增 **44** 条 `reset SuperSpeed`。时间线（1 Hz CSV）：

| 时刻 | fps | 累计帧 | timeouts | skew p95 |
|---|---|---|---|---|
| 09:55:07 首帧截断 `transport=842516 expected=3385600`（24.9%） | — | — | — | — |
| 09:56:06 | 0.356 | 21 | 49 | 56.27 |
| 09:57:06 | 0.303 | 36 | 102 | 58.10 |
| 09:58:06 | 0.291 | 52 | 155 | 56.27 |
| 09:58:57 后恢复（约第 4 分钟） | 4.76 | 1138 | 160 | 38.81 |
| 10:00:06 | 7.82 | 2338 | 160 | 38.67 |
| 10:04:06 | 13.24 | 7137 | 160 | 38.29 |
| 10:05:06 | 13.92 | 8337 | 160 | 38.20 |

→ **坏状态在重新枚举之后依然可能发生（4/5 次好、1/5 次坏），且坏时约 4 min 才靠重连风暴里的某次 reset 重训练成功自愈**；自愈后每路 19.8 fps 满速，但 10 min 均值只有 13.93 fps 且累计 2370 incomplete，不满足 09 §6。

### 4.3 特征（全部指向链路层，而非采集代码）

- `transport / expected = 793364 / 3385600 = 23.4%`、`842516 / 3385600 = 24.9%`，同路反复同值；`lost_packets` 恒 0。
- 4 路同时/轮转出现，与相机个体无关；温度 49.6 °C、CPU 空闲、15 W 不变。
- 低带宽配置完全不受影响：1760×1176（247 MB/s）与 1440×1440（165 MB/s）在坏窗口前后均 19.97 fps / 0 截断。
- 恢复手段排序：**重新枚举（`authorized 0→1`）有效**；DeviceReset（exp6 7.89 fps）、usbfs 4000（exp12 0.29 fps）、hub 重授权（exp9 7.28 fps）、hub `USBDEVFS_RESET`（exp13 0.38 fps）、SIGKILL 后重启（exp5 0.30 fps）**全部无效**。
- 每次相机 open/close 会触发 `reset SuperSpeed`（每台 1 条）；坏状态下 watchdog 重连（close→open→reset）反复重训练，运气好时 4 min 后回到好状态，运气不好会持续整段（前期 10min 劣化 run 即如此）。

## 5. 3×1840 10min 冷启动（09 §6 验收）——2/3 通过

| 冷启动 | 帧数/期望 | fps | incomplete | reconnect | fuse | pairs_failed | 结论 |
|---|---|---|---|---|---|---|---|
| #1 `reboot-1840-cold1` | 11999/12000 | 20.00 | 0 | 0 | 0 | 0 | ✅ |
| #2 `reboot-1840-cold4` | 11999/12000 | 19.99 | 0 | 0 | 0 | 0 | ✅ |
| #3 `reboot-1840-cold5` | 8358/12000 | 13.93 | 2370 | 106 | 0 | 43 | ❌ 坏链路开局 |

> 期望帧数：600 s × 20 fps = 12000；达标运行实际 11999 为统计窗口边界（elapsed 600.09–600.14 s），非丢帧——`pairs_ok + pairs_failed = frames`，四路 `camera_frames` 均 11999/11998。

**结论**：4×1840@20 **可达**（cold1/cold4/run B/cold2/cold3 全绿），但**冷启动成功率不是 100%**：本次重启后 6 次"冷启动 1840"中 5 次好、1 次坏（run A 因未重枚举，算另一类）；坏状态与"是否重新枚举"不严格绑定，属 USB3 链路训练概率事件。生产上建议按 §1.4 的"重新枚举 + 5 s 探测 + 最多 2 次"启动策略，或对稳定性要求高的场景默认 1760×1176（247 MB/s，本次 60 s 与 10min 劣化期均全绿）。

## 6. 默认配置切换（1840 为生产默认）

| 文件 | 改动 |
|---|---|
| `config/live.json` | camera **1840×1840**、`offset_x=616`、`offset_y=104`；`stitch.backend="none"`；`display.backend="none"`（源=4×1840 BayerRG8@20，直抓+同步，不拼接） |
| `config/live-3072-stitch.json`（新增） | 3072×2048、`offset_x/y=0`、`stitch.backend="cpu"`（原 live.json 内容 + 显式 offset 0），供 3072 拼接/标定场景 |
| `include/hikquad/live/config.hpp` | `CameraLiveConfig` 默认值 `width=1840 height=1840 offset_x=616 offset_y=104`（原 3072/2048/0/0） |
| `src/live/config.cpp` | 允许 `stitch.backend="none"`（原 loader 只允许 cpu\|gpu），并要求 `none` 必须配 `display.backend="none"`，否则清晰报错，避免静默错配 |
| `tests/test_live_config.cpp` | 断言默认 live.json 为 1840/616/104 + stitch none；`live-3072-stitch.json` 为 3072/offset0/cpu 且 `validateLiveConfig` 通过；新增"1840 源 + 3072 标定"必须抛 mismatch 的回归；默认 `CameraLiveConfig` 断言 1840 |

验证：
- `cmake --build build-09-a -j2` → EXIT=0。
- `ctest --test-dir build-09-a -R "test_live_config|test_capture_watchdog|test_capture_reconnect"` → **3/3 passed**。
- 默认配置 10 s 冒烟（`data/diag09/reboot-default-1840-10s/run.log`）：`[summary] frames=200 elapsed=10.14s fps=19.72`、`camera_fps 19.60×4`、incomplete=1（开局单条）、ROI 日志 `ROI requested=1840x1840 offset=(616,104) device=1840x1840 offset=(616,104)`。

## 7. 复现命令（canonical）

```bash
cd /home/a1/hik-4/hik-quad_gpu
# 0) 冷启动基线：确认无其他采集进程
pgrep -af 'hik_quad|capture_bench|live_ab'
# 1) 重新枚举四路相机（USB3 重训练；root）
sudo -n sh -c 'for p in 2-1.1 2-1.2 2-1.3 2-1.4; do echo 0 > /sys/bus/usb/devices/$p/authorized; done; sleep 1; \
               for p in 2-1.1 2-1.2 2-1.3 2-1.4; do echo 1 > /sys/bus/usb/devices/$p/authorized; done'
sleep 10
# 2) 确认四路在线（1840 ROI）
timeout 120 scripts/with_cameras.sh ./build-09-a/hik_quad_capture \
  --config config/live-09-ab-1840.json --frames 1 --no-save
# 3) 10min live 验收（直接 1840，不先跑 1440/1760）
timeout 780 scripts/with_cameras.sh ./build-09-a/hik_quad_live \
  --config config/live-09-1840.json --stitch none --display none \
  --duration 600 --stats-csv data/diag09/<run>/stats.csv
# 4) 默认配置（1840 + stitch none，10s 冒烟）
timeout 120 scripts/with_cameras.sh ./build-09-a/hik_quad_live \
  --config config/live.json --duration 10 --stitch none --display none
# 5) 恢复相机到 3072×2048 offset 0（准备拼接场景；4×3072 抓帧仍不可用，09 §P0-C）
timeout 120 scripts/with_cameras.sh ./build-09-a/hik_quad_capture \
  --config /tmp/diag09-cfg-3072.json --frames 1 --no-save   # 见附录 A
```

预期：步骤 3 达标时 `[summary] fps≈20`、incomplete/reconnect 均 0、`"health":{"state":"healthy"}`；步骤 2/5 日志含 `ROI requested=... device=...`。

## 8. 未解决 / 风险

1. **USB3 链路训练的随机性仍在**：本次 5 次"重新枚举后 1840"中 4 次好、1 次坏（cold5），坏状态可在 4 min 后自愈，也可持续整段（前期劣化 run）。这是当前最大的不确定性，建议做启动探测 + 自动重枚举（最多 2 次），或默认 1760×1176。
2. **运行中分辨率切换不推荐**：1440→1840 原地切换会保留坏训练（run A）。若必须切换，需切换后重新枚举/重启。
3. **1840 拼接未标定**：默认配置显式 `stitch.backend=none`；拼接请用 `config/live-3072-stitch.json`，1840 拼接需 06 范围补标定。
4. **余量仍薄**：271 MB/s 接近 09 测得的 284 MB/s 硬上限；高温/长期场景建议 1760×1176（247 MB/s）。
5. **watchdog 熔断未在真机触发**：cold5 的 106 次重连没有触发 5 次熔断，因为坏状态里偶发完整帧会清零 `consecutive_failures_`（设计如此：熔断只针对"连续 5 次重连都拿不到任何完整帧"）。若希望"坏训练 4 min 自愈"更快，可评估更激进的启动探测策略，但不在本次范围。

## 9. 附录

### A. 恢复 3072 用的临时配置（`/tmp/diag09-cfg-3072.json`，重启后重建）

```bash
python3 - <<'EOF'
import json
c=json.load(open('config/live-09-ab-1840.json'))
c['defaults'].update(width=3072, height=2048, offset_x=0, offset_y=0)
json.dump(c, open('/tmp/diag09-cfg-3072.json','w'), indent=2)
EOF
```

### B. 每次运行的 dmesg 统计

`data/diag09/reboot-*/dmesg-mark.txt` 记录运行前 `dmesg | wc -l`，运行后按增量统计 `reset SuperSpeed` 条数（见 §3 表）。cold4 的 4 条为开流时每台 1 条，cold2/cold3 的 8 条含重新枚举 reset，cold5 的 44 条为重连风暴产生；**无 `XHCI Controller not ready` / `failed to load firmware` 等 xHCI 错误**。

### C. 原始产物

| 路径 | 内容 |
|---|---|
| `data/diag09/reboot-check/` | 四路在线检查日志 |
| `data/diag09/reboot-{1760x1176,1440x1440}-60s/` | 低带宽对照 CSV/日志 |
| `data/diag09/reboot-1840-180s/` | run A 失败证据（CSV/日志） |
| `data/diag09/reboot-1840-60s-cold2/` | 重枚举后 60 s 恢复证据 |
| `data/diag09/reboot-1840-cold1..cold5/` | 冷启动 10min/5min CSV、日志、start/end/env、dmesg mark |
| `data/diag09/reboot-default-1840-10s/` | 默认配置 10 s 冒烟日志 |

### D. 与主报告的关系

- 主报告 `docs/DIAG_09_LIVE_VS_CAPTURE.md`：劣化机理、A/B 全表、watchdog 熔断修复、rebind 事故。
- 本文档：重启后验收、默认 1840 配置切换、链路训练彩票的规避方式。

## 10. 启动护栏 `scripts/live_1840_guard.sh`（2026-12-04 10:20–10:55 实测）

cold5 的 13.93 fps 说明"冷启动落在坏链路"不是偶发到可以忽略。新增的启动护栏把"重新枚举 + 用真实长跑做热身检查 + 有界重试"固化成脚本（不改任何冻结接口，也不改 `apps/`）：

### 10.1 设计（以及为什么不是"独立 5 s 探测"）

最初版本按"先跑 5 s 独立探测、fps≥19 且 incomplete=0 再跑 600 s"实现。实测发现**这个探测本身会破坏链路**：探测进程 close 之后长跑进程重新 open，会触发一次重新训练，导致长跑开头 ~6 s 的截断爆发。证据 `data/diag09/guard-cold1/`：探测 fps=19.62、incomplete=0（干净通过），随后 600 s 长跑在 10:10:20–10:10:26 六秒内出现 68 条截断（`transport=842516/3385600` 等），全跑 11853 帧 / 19.75 fps / **69 incomplete** → 被判失败。而此前**没有探测**的 cold1/cold4 两次 10 min 都是 0 截断。

因此最终版改为**单会话**设计：

1. 每次尝试先对 `2-1.1..2-1.4` 写 `authorized 0→1` 重新枚举，等 4 路 `lsusb` 就绪后再 settle 10 s；
2. 启动唯一的 600 s 采集会话（`hik_quad_live --config config/live.json --stitch none --display none --stats-csv ...`）；
3. 在前 60 s 内每 5 s 检查 1 Hz CSV 与日志：若 CSV 还没有帧、fps<18、或日志里已出现任何 mid-run incomplete → 判定"热身坏"，`SIGTERM` 掉本次、重新枚举、重试（`--attempts`，默认 4 次）；
4. 热身通过后一直等到进程自然退出，用 `[summary]` 判收：默认 fps≥19.5 且 mid-run incomplete≤0.1%（工程口径，exit 0）；`--strict` 时要求 incomplete=0，可配 `--full-retries N` 整轮重跑；都不满足则保留证据并退出码 2（不无限重试）。

细节：`incomplete` 统计排除最后 1.5 s —— 时长到点后 app 释放两个在途 buffer，SDK 会把它们记成截断（5 s 探测里恒为 2 条，600 s 运行里通常为 0 条，属关闭伪影，不是链路质量信号）。脚本由调用方包在 `with_cameras.sh` 的 flock 内运行，自身不嵌套取锁。

用法：

```bash
timeout 900 scripts/with_cameras.sh scripts/live_1840_guard.sh --duration 600
# 可选：--warm 60 --attempts 4 --fps-min 19.5 --config config/live.json --out DIR
# 严格 0 incomplete：加 --strict（可再配 --full-retries 2）
```

退出码：0 = 接受口径达标（严格 0，或默认工程 ≤0.1%）；2 = 尝试预算内未达接受口径；3 = 用法/环境错误。

### 10.2 三次护栏 10min 结果（`data/diag09/guard2-cold{1,2,3}/`）

| 次数 | 尝试过程 | 最终结果 | 结论 |
|---|---|---|---|
| #1 | attempt1 warm-bad（60 s 内 7 条 incomplete，`transport=776980/3385600`）；attempt2 warm-bad（1 条，`760596/3385600`）；attempt3 热身干净 | **11999 帧 / 19.99 fps / incomplete=0 / pairs_failed=0** | ✅ PASS |
| #2 | attempt1 热身干净，一次通过 | **11999 帧 / 20.00 fps / incomplete=0 / pairs_failed=0** | ✅ PASS |
| #3 | attempt1 热身干净，但长跑后段（10:52–10:54，第 7–10 分钟）出现 6 条 mid-run 截断（`744212/3385600`、`760596/3385600`×5、`776980/3385600`） | 11993 帧 / **19.98 fps** / **incomplete=6** / pairs_failed=0 | ✅ 工程档 PASS（6/11993=0.05% ≤0.1%）；严格档 FAIL（仅 incomplete 非 0） |

**失败率统计（本次 09 §6 验收口径）**：护栏 3 次 × 10 min → **严格 0 incomplete 为 2/3；工程档 ≤0.1% 为 3/3**；首次尝试热身通过率 2/3（#1 的两次热身坏被护栏拦下并成功重试）；出现"开局坏链路"的比例在全部尝试中约 3/8（cold5 + guard2-cold1 的两次 + v1 探测长跑），"长跑后段零星截断"占 1/3（guard2-cold3，6/12000 = 0.05%）。

结论：**"探测失败后重枚举最多 N 次"能修掉开局坏链路，但修不掉长跑后段的零星截断**——护栏的 60 s 热身窗口看不到第 7 分钟才出现的 6 条截断。271 MB/s 工况下 0 incomplete 的 10 min 是"大概率"而不是"保证"。

### 10.3 最终建议

1. **决定（2026-12-04 10:57，用户选 1）**：接受工程口径 `fps≥19.5 且 incomplete≤0.1%（≤12/12000）`，**`config/live.json` 默认 1840×1840@20**，启动由护栏把关。护栏默认即按该口径判收（工程档 exit 0）；需要严格 0 时显式 `--strict`（可配 `--full-retries N` 整轮重跑）。本次 3 次 10 min 在工程口径下 3/3 满足。
2. **降级方案（已实测）**：对稳定性/无人值守优先场景，可切 1760×1176（247 MB/s；本次所有 1760/1440 对照与 60 s/10 min 运行均 0 截断）或 1440×1440（165 MB/s）；1840 作为"已验证可达的上限配置"。切换只需改 `config/live.json` 的 camera 段，不需要改代码。
3. 不建议为了过测而放宽 incomplete 统计（关闭看门狗/忽略截断）；本文档所有降级与口径都显式写明。
