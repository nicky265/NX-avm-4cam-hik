# TASKS 09 — 四路 USB / live 稳定性改进（2026-12-04）

依据：`../优化方向/09-四路USB采集测试问题与改进.md`（下称 09 文档）。
Lead 只调度/评审/汇总/提交；所有实现与真机测试由子代理完成。

## 基线

- 仓库：`/home/a1/hik-4/hik-quad_gpu`，基线提交 `b24d852`（含 live offset/node 参数化 WIP）。
- 09 关键事实：capture 4×1840×1840@20 10min 12000/12000 通过；live 同配置 10min 仅 6200 帧（10.3fps）、8185 incomplete、177 次软重连；4×3072 不可用；21fps 是硬 cliff。
- 当前 `config/live.json` 仍 3072×2048；09 的 live 测试配置不在仓库，需按需新建。
- 相机访问必须 `scripts/with_cameras.sh`，单次占用 ≤15min；测试期间禁止其他 agent 跑相机。

## 工作分解

| ID | 子代理 | 职责 | 允许写 |
|---|---|---|---|
| A | live-diag | live vs capture 根因定位；修复 live 抓帧/缓冲/看门狗；ROI 复位；10min 验收 | `src/live/camera_source.cpp`、`src/live/capture_watchdog.hpp`、`src/camera.cpp`、`include/hikquad/camera.hpp`、`src/live/config.cpp`、`include/hikquad/live/config.hpp`、`tools/live_ab_probe.cpp`、`tools/capture_bench.cpp`、`config/live-09*.json`、`tests/test_capture_*`、`docs/DIAG_09_LIVE_VS_CAPTURE.md`、`data/diag09/` |
| B | stats-health | 每相机健康 + 全局健康状态进 `/status`/CSV；不碰相机 | `include/hikquad/live/stats.hpp`、`src/live/stats.cpp`、`apps/hik_quad_live.cpp`、`tests/test_stats*`、`docs/DESIGN_09_OBSERVABILITY.md` |
| C | longtest-harness | 10min/3 冷启动长测脚本、日志/CSV 汇总、基线与验收报告模板 | `scripts/long_test_09.sh`、`scripts/summarize_long_test.py`、`docs/DIAG_09_TESTPLAN.md`、`data/diag09/` |

互斥规则：A 不碰 `apps/`、`src/live/stats*`、`scripts/`；B 不碰 `src/live/camera_source.cpp`/`src/camera.cpp`/configs；C 不碰 C++ 源码。冲突时先给 lead 发消息。

## A 的验收

1. 复现 09 的 live 10min 失败，保留原始日志/CSV。
2. 严格单变量 A/B（每次 10min，至少 3 组）：
   - live `grabRaw`（基线）/ live `grab()`（BGR）；
   - capture `grab()`（基线）/ capture `grabRaw`；
   - live 关看门狗；必要时再测 offset、启动顺序、线程模型。
   根因证据要能解释“capture 过、live 不过”和“重连后继续截断”。
3. 修复后 live 4×1840×1840@20 10min：≥19.5fps、incomplete=0、非预期重连=0；达不到则给不可用结论 + 最小降级（1760×1176/1440×1440）10min 数据。
4. 看门狗：持续截断时全局重启（4 路一起）优先；1/2/5/10/30s 退避；连续 5 次失败熔断告警；60s 内同相机重连 >3 次进 degraded；注入序列单测。
5. ROI：`apply()` 先 Offset 0 → Width/Height → 目标 Offset；切回 3072 不再 `0x80000102`；失败自动回退 1440/offset0；当前 ROI 写日志/诊断。
6. `ctest` 全绿；报告含命令、commit、温度/loadavg、USB 速率。

## B 的验收

- `snapshotCameraChannels()` 的 frames/incomplete/timeouts/reconnects/last_transport/expected/open/failed 进入 `StatsSnapshot` 与 `/status` JSON；每相机 fps、last_complete_age 可算则算。
- 全局健康：`healthy/degraded/storm`，条件明确（如持续截断、fps<18、reconnect 风暴）。
- CSV 增列不破坏旧列；单测覆盖；`/status` 兼容旧字段。
- 不改相机/采集代码，不跑相机；用 replay + 注入 diagnostics 测试。

## C 的验收

- 一条命令跑：分辨率/offset/fps/时长/冷启动次数/capture-vs-live；自动加 `flock`、超时、清理；输出 JSON+CSV+摘要。
- 汇总脚本从 09 日志与 `/tmp` 解析：fps、frameset、incomplete、timeouts、reconnects、pair_fail、skew p50/p95、温度、loadavg。
- 先做 replay 自测（不占相机），再给 A 用；不要替 A 下结论。

## 阶段

1. A/B/C 并行（A 相机、B/C 无相机）。
2. Lead 评审 A 根因与 B/C 交付；合并/提交。
3. A 修后长测 + C 跑 3 次冷启动；Lead 验收。
4. 更新 `docs/RESULTS_09.md` / `TASKS_09.md`，提交。

## 汇报格式（子代理）

- 状态：done / blocked / partial
- 改了什么（文件+行）
- 证据（命令、日志路径、关键数字）
- 未解决/风险
- 不要 git commit；不要改 `hik-quad` 旧仓库。

## 进度（2026-12-04 07:59）

- **C longtest-harness：完成**，提交 `224081d`。`scripts/long_test_09.sh` / `scripts/summarize_long_test.py` / `docs/DIAG_09_TESTPLAN.md` / `docs/DIAG_09_BASELINE.md`；replay 自测 PASS；使用 `--build-dir build-09-a`（默认 build-dir07 为旧目录）。
- **B stats-health：完成**，提交 `8092e07`。每相机 `cameras[]` + 全局 `health{state,reasons}` 进 `/status` 与 CSV（25→50 列，旧列不变）；`test_stats` 6/6；真机诊断路径待 A 修好后验证。
- **A live-diag：进行中**。已实现 ROI 复位（`Camera::applyRoi`，先 offset 0 → 尺寸 → 目标 offset，失败回退 1440×1080）；`config/live-09-1840.json`；正在跑 180s/10min 单变量 A/B。首轮 10min raw 1840 结果 11283/12000 帧、18.8fps、29 超时、83 incomplete（较 09 的 6200 帧明显改善，但仍未达 ≥19.5fps/0 incomplete），根因与修复未定稿。
- 下一步：A 交根因/修复报告后，Lead 用 C 的 harness 复跑 10min + 3 冷启动；再决定 1840 是否可用或降级 1760×1176/1440×1440；最后写 `docs/RESULTS_09.md`。

## 进度（2026-12-04 10:57，收尾）

- **A live-diag：完成**。修复 ROI 顺序（`Camera::applyRoi`：offset 0 → 尺寸 → 目标 offset，失败回退 1440/0）、看门狗指数退避 + 5 次熔断、live 抓帧零拷贝/两阶段启动、1840 配置；提交 `b54111c`、`750ad66`、`73feb7d`。
- **重启后验收**：4×1840×1840@20 无护栏 3 次 10min → 严格 2/3（cold5 开局坏链路 13.93fps）；加护栏 3 次 10min → 严格 0 incomplete 2/3，工程 ≤0.1% **3/3**（#1 两次热身坏被自动重枚举修复；#3 后段 6/11993=0.05%）。
- **根因**：主机侧 USB3 链路训练/PHY 均衡在 271MB/s 边缘抽到坏状态；截断固定为 payload 的 22–25%、`lost_packets=0`；1760/1440 不受影响。重新枚举可恢复；xHCI unbind 会因 Falcon 固件不可重载导致 USB 全掉（已列为红线）。
- **决定（用户选 1）**：接受工程口径 `fps≥19.5 且 incomplete≤0.1%`，**默认 1840**（`config/live.json` 1840×1840 offset(616,104)，stitch none；3072 拼接保留 `config/live-3072-stitch.json`）；护栏默认按工程口径判收，`--strict` 要求 0；降级方案 1760×1176 / 1440×1440 已实测 0 截断。
- **B/C**：stats-health 提交 `8092e07`；长测 harness 提交 `224081d`。
- 报告：`docs/DIAG_09_LIVE_VS_CAPTURE.md`（根因/事故）、`docs/DIAG_09_REBOOT_RESULTS.md`（重启后验收/护栏/决定）。**09 收尾完成**。
