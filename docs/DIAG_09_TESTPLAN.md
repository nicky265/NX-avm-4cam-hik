# 09 四路 USB 采集长测计划（§P1-B）

> 关联：`优化方向/09-四路USB采集测试问题与改进.md` §3/§5/§6；
> 任务拆分见 [docs/TASKS_09.md](TASKS_09.md)；已有日志的基线见
> [docs/DIAG_09_BASELINE.md](DIAG_09_BASELINE.md)。
>
> 本文只定义“怎么测、记什么、什么算过”。根因分析不在本文范围。

## 0. 结论口径（先看这一节）

1. **5 s 只冒烟，10 min 才算稳定。** 5 s 只能证明“能开流、不崩”，不能证明
   fps/incomplete/reconnect 达标；任何“稳定/可用”的结论必须来自 ≥600 s 的
   连续日志。
2. **关键配置 3 次冷启动取最差。** 每次之间至少停 10 s，让相机重新枚举/开流；
   三轮中只要有一轮 FAIL，该配置结论就是 FAIL，不允许“取最好一轮”。
3. **失败继续跑完。** 某轮失败不提前退出，剩余冷启动照跑，最终汇总统一标记；
   中途停止会丢失“偶发/稳定复现”的区分。
4. **不保存图像。** 4×1840×1840@20 跑 10 min 约 162 GB，长测一律
   `hik_quad_capture --no-save`；需要看图时单独跑短视频，不混入长测。
5. **原始数据不覆盖。** 每次运行独占 `data/diag09/<run-id>/`，失败也保留。

## 1. 测试矩阵

| ID | 模式 | 几何（宽×高） | offset x/y | fps | 时长 | 冷启动 | 相机 | 目的 | 通过门槛 |
|---|---|---|---:|---:|---:|---:|---|---|---|
| T0 | live replay | 1440×1080 | — | 20 | 5 s | 1 | 无（`data/replay/live1440`） | 改脚本后自检：参数拼装/日志/CSV 解析 | 退出 0、frames>0、summary 生成 |
| T1 | capture | 1840×1840 | 616 / 104 | 20 | 600 s | 3 | 4 | 09 基线：帧集完整性 | capture 门槛（§3.1） |
| T2 | live | 1840×1840 | 616 / 104 | 20 | 600 s | 3 | 4 | 09 主问题：live 稳定性 | live 门槛（§3.2） |
| T3 | live | 1760×1176 | 656 / 432 | 20 | 600 s | 3 | 4 | 带宽/几何对照（165.6 MB/s） | live 门槛（§3.2） |
| T4 | live | 1440×1440 | 816 / 304 | 20 | 600 s | 3 | 4 | 带宽/几何对照（165.9 MB/s） | live 门槛（§3.2） |
| T5 | live | 3072×2048 | 0 / 0 | 20 | 600 s | 3 | 2（`DB3391027,DB3391030`） | 2×3072 对照；**不纳入 4 路验收** | live 门槛（§3.2） |
| T6 | capture | 3072×2048 | 0 / 0 | 20 | 600 s | 1 | 2（同上） | 2×3072 的 capture 对照 | capture 门槛（§3.1） |
| T7 | capture | 1760×1176 | 656 / 432 | 20 | 600 s | 1 | 4 | T3 的 capture 对照 | capture 门槛（§3.1） |
| T8 | capture | 1440×1440 | 816 / 304 | 20 | 600 s | 1 | 4 | T4 的 capture 对照 | capture 门槛（§3.1） |

备注：

- 1760×1176 的高度居中值是 436，按 MVS offset 8 对齐取 **432**；若现场必须
  436，先确认 `Width/Height/Offset` 写入顺序，再改矩阵。
- T0 是**链路自检**，不是稳定性测试；replay 的 PASS 不能写成相机 PASS。
- 4 路相机当前都在同一个 USB 控制器（`lsusb -t` 的 `2-1.1..2-1.4`）；因此
  “双控制器 4×3072”在本机不可用，T5/T6 只能 2 路。
- 相机序号与口位固定：cam0 `DB3391027` / cam1 `DB3391030` / cam2 `DB3391045` /
  cam3 `DB3391073`，对应 `2-1.3 / 2-1.1 / 2-1.4 / 2-1.2`，见
  [config/camera-map.md](../config/camera-map.md)。改线序后需要重新标定。

预计总时长：T1–T4 各约 32 min（3×10 min + 冷启动间隔），T5 约 32 min，
T6–T8 各约 12 min，合计约 3–3.5 h；建议无人值守时段跑。

## 2. 每组命令

先做环境准备（**需要 root 的步骤由有权限的会话执行**）：

```bash
cd /home/a1/hik-4/hik-quad_gpu
# 只读检查
scripts/tune_usb.sh --check
cat /sys/module/usbcore/parameters/usbfs_memory_mb   # 09 目标 4000
# 写入 4000（需要 root；本脚本不替用户提权）
sudo scripts/tune_usb.sh --apply
```

矩阵命令（`--out` 建议带 T<ID> 前缀，便于汇总）：

```bash
# T1
scripts/long_test_09.sh --mode capture --width 1840 --height 1840 \
  --offset-x 616 --offset-y 104 --fps 20 --duration 600 --cold-starts 3 \
  --out data/diag09/T1-capture-1840x1840

# T2
scripts/long_test_09.sh --mode live --width 1840 --height 1840 \
  --offset-x 616 --offset-y 104 --fps 20 --duration 600 --cold-starts 3 \
  --out data/diag09/T2-live-1840x1840

# T3
scripts/long_test_09.sh --mode live --width 1760 --height 1176 \
  --offset-x 656 --offset-y 432 --fps 20 --duration 600 --cold-starts 3 \
  --out data/diag09/T3-live-1760x1176

# T4
scripts/long_test_09.sh --mode live --width 1440 --height 1440 \
  --offset-x 816 --offset-y 304 --fps 20 --duration 600 --cold-starts 3 \
  --out data/diag09/T4-live-1440x1440

# T5（2 路）
scripts/long_test_09.sh --mode live --width 3072 --height 2048 \
  --offset-x 0 --offset-y 0 --fps 20 --duration 600 --cold-starts 3 \
  --serials DB3391027,DB3391030 \
  --out data/diag09/T5-live-2x3072

# T6/T7/T8：把 --mode 改成 capture，几何/相机与对应 T3/T4/T5 相同
scripts/long_test_09.sh --mode capture --width 1760 --height 1176 \
  --offset-x 656 --offset-y 432 --fps 20 --duration 600 --cold-starts 1 \
  --out data/diag09/T7-capture-1760x1176
```

默认二进制是 `build-dir07/`；其他构建用 `--build-dir build-xxx`。默认 4 路序列号
从 `config/live.json` 读取，可用 `--serials` 覆盖。

### 2.1 冒烟（改代码/配置后）

```bash
scripts/long_test_09.sh --mode live --replay --duration 5 --cold-starts 1 \
  --out data/diag09/T0-replay
```

只验证脚本链路；真正的 5 s 相机冒烟把 `--replay` 去掉、`--duration 5`、
`--cold-starts 1`，并明确标注“仅冒烟”。

### 2.2 ROI 复位（切 3072 前必做）

已知：从 1840/1760/1440 ROI 直接切回 3072×2048 会报
`Width 0x80000102`。先跑一次小 ROI 复位，再上 3072：

```bash
scripts/long_test_09.sh --mode live --width 1440 --height 1080 \
  --offset-x 0 --offset-y 0 --fps 20 --duration 5 --cold-starts 1 \
  --out data/diag09/reset-1440x1080
# 确认退出 0 后，再跑 T5/T6
```

## 3. 通过标准

### 3.1 capture（每轮）

| 门槛 | 值 | 证据 |
|---|---|---|
| 退出码 | 0（非 0/超时即 FAIL） | `round-*.log` 的 `EXIT=` |
| 帧集 | ≥ 0.99 × fps × duration（600 s×20 → ≥11880） | 每行 `frameset N` |
| `error:` 行 | 0 | `grep -c '^error:'` |
| incomplete | 0 | `incomplete frame from` |
| 相机结果 fps | 每路 `resulting=` ≥ 请求值×0.99 | `camera camN ... resulting=` |
| 残留进程 | 0（本 run 的 config 路径） | `env/residual-final.txt` |
| 诊断（不单独否决） | skew p50/p95/max、温度、loadavg | 汇总 JSON |

### 3.2 live（每轮）

09 §6 的硬门槛（任一不满足即 FAIL）：

| 门槛 | 值 | 证据 |
|---|---|---|
| 退出码 | 0（非 0/124/137 即 FAIL） | `EXIT=` |
| 平均 fps | ≥ 19.5 | `[summary] ... fps=` |
| incomplete 帧事件 | 0 | `incomplete frame from` 行数 |
| soft reconnect | 0 | `soft reconnect in ... ms` 行数 |
| no_frames watchdog | 0 | `[watchdog] no_frames` |

辅助门槛（用于解释“为什么 FAIL”，也建议纳入判定）：

| 门槛 | 值 | 证据 |
|---|---|---|
| pair 失败率 | ≤ 1.0%（watchdog 默认 `pair_fail_pct=1.0`） | `pairs_failed / (pairs_ok+pairs_failed)` |
| timeouts | 0 | `[summary] timeouts=` |
| 每路帧数 | 4 路相差 ≤ 1%，且 ≥ 0.99×fps×duration | `camera_frames=` |
| 温度 | < 85 °C（watchdog `temp_max_c`） | stats_json `system` |
| CSV 完整性 | 行数 ≥ duration−2，末行 frames 接近总帧数 | `round-*.csv` |
| 残留进程 | 0 | `env/residual-final.txt` |

`[summary] stats_json=` 里的 `alerts` 非空或 `healthy=false` 时，即使 fps 门槛
通过也要在报告里列出告警项，不能当作 PASS 的“无关噪声”。

### 3.3 总体判定

- 单轮 PASS/FAIL 见上；**配置级结论 = 3 轮中最差的一轮**。
- 总体 PASS 需要：所有轮次 PASS、无残留、日志/CSV 完整、环境字段齐全。
- 只跑 1 轮或时长 < 600 s 的结论标记为 **SMOKE**，不得写成“稳定”。

## 4. 必须记录的字段

每次运行产出（脚本自动完成）：

```text
<out>/
  run-meta.json           # 参数/环境指针（assemble 前）
  run.json                # 参数 + 环境 + 每轮解析结果 + 总体判定
  summary.md              # 人读汇总（每轮表、最差轮、环境）
  rounds/round-01.json    # 每轮 exit/timeout/命令/loadavg/温度/残留
  round-01.log            # 原始 stdout+stderr，含 START/EXIT/END
  round-01.csv            # live 逐秒 stats（capture 无）
  configs/round-01-*.json # 本轮实际配置
  env/                    # git、lsusb -t、usbfs、loadavg、thermal、tegrastats
```

`run.json` 关键字段：

- 运行级：`started_at`、`finished_at`、`repo`、`git_rev`、`git_dirty`、`mode`、
  `replay`、`params`、`criteria`、`environment`、`summary.overall`。
- 每轮：`round`、`exit_code`、`timed_out`、`duration_s`、`command`、`log`、
  `stats_csv`、`config`、`expected_frames`、`loadavg_start/end`、
  `temp_start/end`、`residual_pids`、`verdict`、`failure_reasons`、`parsed.result`。
- live 解析：`frames`、`fps`、`pairs_ok/failed`、`pair_fail`、`timeouts`、
  `incomplete`、`incomplete_log_lines`、`reconnects`、`watchdog_reconnects`
  （末次每路 `reconnects=` 之和，09 = 177）、`no_frames`、`skew_ms`、
  `capture_age_ms`、`end_to_end_ms`、`temp_c`、`alerts`、`healthy`、
  `camera_frames`、`incomplete_per_camera`、`watchdog_events`。
- capture 解析：`frames`、`last_frameset`、`expected_frames`、`frames_ratio`、
  `fps`、`fps_wall`、`skew_ms`、`incomplete`、`errors`、`cameras[]`、`usb[]`。
- 环境：`date`、`git rev` + dirty、`lsusb -t`、`usbfs_memory_mb`、`loadavg`、
  thermal zones、`tegrastats`、`nproc/meminfo`、命令、exit code。

汇总时还要在报告里写：测试时间（绝对时间）、相机序列号/口位、`git rev`、
`usbfs_memory_mb`、环境温度/负载、是否与其它任务并发。
`env/residual-final.txt` 会列出系统上所有仍存活的相关进程；若包含其它任务的
进程（例如并发的 `build-09-a/hik_quad_live`），只说明“本 run 未清理它们”，
不能据此把本 run 判成残留，也不能去 kill 它们。

## 5. 相机锁、USB 与清理

### 5.1 串行锁

所有真相机命令必须经：

```bash
scripts/with_cameras.sh <command> [args...]
```

它执行 `flock -w 300 /tmp/hikq-cam.lock "$@"`。规则：

- 不要直接跑 `hik_quad_capture` / `hik_quad_live`；绕过锁会与其他会话抢相机。
- 等锁最多 300 s；超时说明别的会话在跑。**不要** `pkill hik_quad_*` 去抢，
  先 `pgrep -af hik_quad` 找到占用者或等它结束。
- 脚本每轮结束只按**本轮 config 路径**清理自己的进程：
  `pgrep -f <out>/configs/round-XX-*.json`；不会碰别人的进程。

### 5.2 USB 带宽与内存

- `usbfs_memory_mb` 目标 4000；当前机器若为 2000，长测前先 `--apply` 并复核。
- `lsusb -t` 确认 4 路都是 5000M、且在同一控制器（当前 `2-1.1..2-1.4`）。
- 4×1840×1840@20 BayerRG8 ≈ 270.8 MB/s；4×1760×1176 ≈ 165.6 MB/s；
  4×1440×1440 ≈ 165.9 MB/s；2×3072×2048 ≈ 251.7 MB/s。这些是理论下限，
  实测以 `pairs_failed/timeouts` 为准。

### 5.3 清理顺序

每轮：

1. `timeout` 到点发 TERM（`--kill-after=10s` 兜底 KILL）。
2. 按本轮 config 路径 `pkill -TERM`，1 s 后 `pkill -KILL`。
3. 复查 `pgrep -f <本轮 config>` 为空；非空记 `residual_pids` 并 FAIL。
4. 冷启动间隔 ≥10 s，下一轮重新打开相机（不是复用上一轮句柄）。

整个 run 结束：`env/residual-final.txt` 记录全局 `hik_quad_(live|capture)` 快照；
若仍有进程，区分“本 run 残留”（FAIL）与“其他会话正在跑”（不杀、记录、等锁）。

## 6. 失败判定与处理

| 现象 | 判定 | 处理 |
|---|---|---|
| 退出码 124/137 | FAIL（timeout） | 保留日志；看最后一条 `[watchdog]`/`error:` |
| 无 `[summary]` / 无 `frameset` | FAIL | 检查配置解析、相机是否被占用 |
| `frameset` 少于 0.99×期望 | FAIL | 看 `incomplete frame from`、USB 口/带宽 |
| 任意 `error:` | FAIL | 原文进报告，不改写 |
| live fps < 19.5 | FAIL | 同时记录 incomplete/reconnect/skew/温度 |
| incomplete > 0 | FAIL（09 §6） | 记录每路 transport/expected、lost_packets |
| soft reconnect > 0 | FAIL（09 §6） | 记录 watchdog 行与间隔 |
| pair 失败率 >1% 或 timeouts>0 | FAIL（辅助） | 与 incomplete/reconnect 一起报告 |
| 残留进程 | FAIL | 先按 config 路径清理，再继续下一轮 |
| 锁等待超时 | FAIL | 不抢锁；记录占用者，等下一次窗口 |
| 相机全轮失败 | 全部 FAIL | 仍跑完剩余轮次；报告“硬件/锁/配置”待查 |

脚本行为：单轮失败只标记，不 `exit`；全部轮次跑完后退出码 1。想看失败现场就
保留 `round-*.log`，不要重跑覆盖同一个 `--out`（脚本会拒绝非空目录）。

## 7. 对比规则

- 只有 `git rev`、构建、配置、几何、`usbfs_memory_mb`、环境温度/负载可比时，
  两组数字才能并排；否则报告里必须标注差异。
- capture 与 live 是两条不同路径，**不能用 capture 的 20 fps 证明 live 可用**；
  只能并排陈述。
- 配置级比较取 3 次冷启动的**最差轮**；不要用均值掩盖某一轮崩溃。
- `--compare` 只输出并排表和事实（fps、帧数、incomplete、reconnect、pair、
  skew、温度、exit），不替用户下根因结论。

## 8. 工具用法

### 8.1 `scripts/long_test_09.sh`

| 选项 | 默认 | 说明 |
|---|---|---|
| `--mode capture\|live` | 必填 | 采集路径 |
| `--width/--height` | 1840 / 1840 | ROI |
| `--offset-x/--offset-y` | 616 / 104 | ROI 偏移（只进配置，CLI 无此参数） |
| `--fps` | 20 | 请求帧率 |
| `--duration` | 600 | 每轮秒数；<60 会警告“仅冒烟” |
| `--cold-starts` | 3 | 冷启动轮数 |
| `--cold-gap` | 10 | 轮间隔秒；相机模式强制 ≥10 |
| `--out` | `data/diag09/run-...` | 输出目录，必须不存在或为空 |
| `--build-dir` | `build-dir07` | 二进制目录 |
| `--serials` | 从 `config/live.json` 读 4 路 | 逗号分隔；2×3072 用两个 |
| `--exposure-us/--gain-db` | 15000 / 10 | 曝光/增益 |
| `--replay` | 关 | 只支持 live；用 `data/replay/live1440`，不占相机 |
| `--replay-dir` | `data/replay/live1440` | 回放视频目录 |
| `--dry-run` | 关 | 只打印每轮配置和命令，不建目录、不跑 |
| `--min-live-fps` | 19.5 | 判定门槛 |
| `--min-capture-ratio` | 0.99 | 帧集比例门槛 |
| `--max-incomplete` | 0 | live incomplete 门槛 |
| `--max-reconnects` | 0 | live reconnect 门槛 |
| `--timeout-s` | duration+120 | 每轮 `timeout` 秒数 |

`--dry-run` 示例（实际输出，1840×1840@20、10 s、2 轮）：

```text
[dry-run] mode=live replay=0
[dry-run] width=1840 height=1840 offset=(616,104) fps=20 duration=10s
[dry-run] cold_starts=2 cold_gap=10s frames=200 timeout=130s
[dry-run] serials=DB3391027,DB3391030,DB3391045,DB3391073 count=4
[dry-run] out=/tmp/dryrun-live (not created)
...
[dry-run] ===== round 1/2 command =====
[dry-run] scripts/with_cameras.sh timeout --signal=TERM --kill-after=10s 130s \
  /home/a1/hik-4/hik-quad_gpu/build-dir07/hik_quad_live \
  --config /tmp/dryrun-live/configs/round-01-live.json --duration 10 \
  --stitch none --display none --status-port 0 \
  --stats-csv /tmp/dryrun-live/round-01.csv
```

### 8.2 `scripts/summarize_long_test.py`

```bash
# 单日志
scripts/summarize_long_test.py /tmp/test-1840x1840-10min.log
scripts/summarize_long_test.py --kind live \
  --stats-csv /tmp/live-1840x1840-10min.csv /tmp/live-1840x1840-10min.log \
  --json data/diag09/live.json

# run 目录（读 run-meta.json + rounds/*.json，重算判定并写 run.json/summary.md）
scripts/summarize_long_test.py --assemble-run data/diag09/T2-live-1840x1840

# 两组并排（接受单次 summary JSON，也接受 run.json：取最差轮）
scripts/summarize_long_test.py --compare \
  data/diag09/T1-capture-1840x1840/run.json \
  data/diag09/T2-live-1840x1840/run.json

# 20→21 cliff 表
scripts/summarize_long_test.py --maxfps-glob '/tmp/maxfps-4x-*.log' \
  --maxfps-seconds 20

# 从 09 的 /tmp 日志重建基线
scripts/summarize_long_test.py --baseline data/diag09/baseline \
  --capture-log /tmp/test-1840x1840-10min.log \
  --live-log /tmp/live-1840x1840-10min.log \
  --live-csv /tmp/live-1840x1840-10min.csv \
  --maxfps-glob '/tmp/maxfps-4x-*.log' --expected-frames 12000
```

`--assemble-run` 退出码：0 = 全部 PASS / SELFTEST_PASS；1 = 有 FAIL；2 = 输入缺失。
replay 的判定是 `SELFTEST_PASS`（只证明脚本链路），不会冒充相机 PASS。

## 9. 日志解析口径（与 09 数字对齐）

- **capture frameset**：每行 `frameset N skew=Xms`；`frames` = 行数，
  `last_frameset` 应等于期望帧数；fps 用 cam0 `host=` 毫秒跨度算，
  另给 `fps_wall`（START/END 墙钟）。
- **live incomplete**：09 文档的 **8185** 是 `grep -c incomplete` 的**日志行数**，
  由 4004 条 `incomplete frame from` + 4004 条 `dropped an incomplete frame`
  + 177 条 `incomplete watchdog` 组成；**帧事件语义值是 4004**。汇总里两个都报，
  不要拿 8185 当“丢帧数”。
- **soft reconnect**：`soft reconnect in ... ms` 行数 = **177**；watchdog 行里的
  `reconnects=` 是每路累计值，不等于事件数。
- **timeouts**：日志 `[summary] timeouts=243`，CSV 末行 242（统计时点差 1）；
  以日志 summary 为准，CSV 用于趋势。
- **cliff**：20 fps 400/400、0 incomplete；21 fps 起 1 帧/4 条 incomplete 左右；
  09 文档写 21 fps 5 条，解析器按日志实际值报 4，差异在基线文档标注。
- **no_frames=53**、**pair 失败 79/6200≈1.27%** 是 live 未达标的直接证据。

## 10. 交付自检

- `bash -n scripts/long_test_09.sh`、`python3 -m py_compile scripts/summarize_long_test.py`
  必须通过。
- `--dry-run` 不创建目录、不碰相机；`--replay` 使用 `data/replay/live1440`，
  不经过 `with_cameras.sh`。
- 自测记录：2026-12-04 07:47 用 `--replay --duration 5 --cold-starts 2` 跑通
  2 轮（101 帧/轮、20.04 fps、0 incomplete、0 reconnect），总体 `SELFTEST_PASS`；
  capture 解析用 `/tmp/test-1840x1840-10min.log` 验证 12000/12000。
