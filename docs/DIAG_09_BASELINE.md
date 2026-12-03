# 09 基线数字复核（2026-12-04 现场日志）

> 本文把 `优化方向/09-四路USB采集测试问题与改进.md` §6 的关键数字，落成可复查的
> 表格。**所有数字由 [scripts/summarize_long_test.py](../scripts/summarize_long_test.py)
> 从原始日志解析**，不是手抄；原始 JSON/Markdown 在
> [`data/diag09/baseline/`](../data/diag09/baseline/)（`data/` 已被 gitignore）。
>
> 本文只复核事实，不分析根因，也不把一次 10 min 的结果外推成“稳定”。

## 1. 日志来源

| 组 | 文件 | 现场时间 | 规模 |
|---|---|---|---|
| capture | `/tmp/test-1840x1840-10min.log` | 2026-12-04 06:54:14 → 07:04:16 | 60 025 行，12000 frameset |
| live | `/tmp/live-1840x1840-10min.log` | 2026-12-04 07:14 前后 → 07:24:05 | 9 216 行，600.89 s |
| live CSV | `/tmp/live-1840x1840-10min.csv` | 2026-12-04T07:14:06 → 07:24:05 | 601 行（含表头），600 数据行 |
| cliff | `/tmp/maxfps-4x-{20,21,22,24,25,26,28,30}.log` | 同批 | 每次约 20 s |

对应构建/commit 未写进日志；本次复核只能确认“这组日志的数字”，不能确认与当前
工作树（`git rev-parse HEAD`）逐字节一致。原始 `/tmp` 被清理后只能重跑长测，
不能重新生成。

## 2. 4×1840×1840@20，10 min：capture vs live

| 指标 | capture（保存关闭） | live（stitch/display off） | 09 文档值 | 解析证据 |
|---|---:|---:|---:|---|
| 帧数 | **12000** frameset | **6200** 帧 | 12000 / 6200 | capture `frameset N` 行；live `[summary] frames=` |
| 期望帧数 | 12000（20×600） | —（以实测时长为准） | 12000 | `--frames`/时长 |
| 平均 fps | **20.00**（host 跨度）；19.93（墙钟） | **10.32** | 20 / 10.3 | cam0 `host=` 跨度；`[summary] fps=` |
| 时长 | 602 s | 600.89 s | 10 min | START/END；`elapsed=` |
| incomplete | **0** | **4004 帧事件**（日志 8185 行） | 0 / 8185（行） | `incomplete frame from` 行；见 §2.1 |
| `error:` | **0** | 0（另有 GammaEnable 警告不算 error） | 0 | `^error:` 行数 |
| pairs_ok / failed | — | 6121 / **79**（1.27%） | — / 79 | `[summary] pairs_*` |
| timeouts | — | **243**（CSV 末行 242） | 243 | `[summary] timeouts=` |
| soft reconnect | — | **177** | 177 | `soft reconnect in ... ms` 行数 |
| no_frames watchdog | 0 | **53** | 53 | `[watchdog] no_frames` 行数 |
| skew p50 / p95 / max (ms) | **27.54 / 34.02 / 42.48** | **33.96 / 59.21 / 972.20** | 平均 28.06 / p95 59.21 | capture `skew=`；live stats_json `skew_ms` |
| 温度 | 日志无 tegrastats；现场 48–52 °C | cpu 48.97 / gpu 47.44 / tj 50.75 °C | 48–52 / ~49–51 | stats_json `system`；CSV 峰值 50.03 |
| exit | **0** | **0** | 0 | `EXIT=` |
| 结果（机械门槛） | **PASS** | **FAIL** | — | fps≥19.5、incomplete=0、reconnect=0 |

数据结论（只列事实）：

- capture 满帧 12000/12000，0 incomplete、0 error，20 fps 稳定跑满 10 min。
- live 只到 10.32 fps（约为 capture 的 51.6%），4004 个 incomplete 帧事件、
  177 次 soft reconnect、53 次 no_frames、79 次 pair 失败、243 次 timeout；
  按 09 §6（fps≥19.5、incomplete=0、reconnect=0）**不达标**。
- 两条是不同采集路径，capture 的 20 fps 不能证明 live 可用；只能并排陈述。

### 2.1 为什么“8185”和“4004”都对

09 文档的 8185 是 `grep -c incomplete` 的**日志行数**，拆开是：

| 日志行类型 | 行数 |
|---|---:|
| `[WARN] incomplete frame from <serial>: ...` | 4004 |
| `[WARN] camN dropped an incomplete frame (...)` | 4004 |
| `[WARN] camN (...) incomplete watchdog: ...` | 177 |
| **合计（含 incomplete 子串的行）** | **8185** |

**语义上的 incomplete 帧事件是 4004**（每路 970/968/997/1069，和=4004）。
汇总工具同时输出 `incomplete`（事件）和 `incomplete_log_lines`（行数），
避免把 8185 当“丢了 8185 帧”。

177 次 soft reconnect 与每路 watchdog 的末次 `reconnects=` 一致
（41+44+46+46=177）；`reconnects=` 是每路累计值，不是“每行加一次”。

### 2.2 每路 live 明细

| 路 | 序列号 | frames | incomplete | transport / expected（末次） | soft reconnect |
|---|---|---:|---:|---|---:|
| cam0 | DB3391027 | 6200 | 970 | 203540 / 3385600 | 41 |
| cam1 | DB3391030 | 6200 | 968 | 827156 / 3385600 | 44 |
| cam2 | DB3391045 | 6200 | 997 | 858924 / 3385600 | 46 |
| cam3 | DB3391073 | 6200 | 1069 | 2448148 / 3385600 | 46 |

`transport` 远小于 `expected`（3385600 = 1840×1840×1 B）是 incomplete 的直接
证据；`lost_packets=0` 不能解释成“没丢”，要看 transport/expected。

## 3. 1840×1840 四路帧率 cliff（每次约 20 s）

| 请求 fps | frameset / 期望 | incomplete | 09 文档 | 结果 |
|---:|---:|---:|---|---|
| 20 | **400 / 400** | 0 | 400/400、0 | PASS |
| 21 | **1 / 420** | 4 | 1 帧、5 incomplete | FAIL（硬 cliff） |
| 22 | 1 / 440 | 4 | 失败 | FAIL |
| 24 | 1 / 480 | 4 | 失败 | FAIL |
| 25 | 1 / 500 | 4 | 失败 | FAIL |
| 26 | 0 / 520 | 4 | 失败 | FAIL |
| 28 | 0 / 560 | 4 | 失败 | FAIL |
| 30 | 1 / 600 | 8 | 失败 | FAIL |

- 20 fps 是最后能满帧的点；21 fps 起全部失败，21–30 为硬 cliff。
- 21 fps 的 incomplete：09 文档写 5，本解析器读到 4 条 `incomplete frame from`
  （4 路各 1 条）；按日志实际值报告，差异不掩盖。
- 这些日志没有 `EXIT=` 行（当时直接以 error 退出），表里 exit 记为“—”。

## 4. 复核命令

```bash
cd /home/a1/hik-4/hik-quad_gpu

# 重新生成 data/diag09/baseline/{capture,live,maxfps}.{json,md} + summary.md
scripts/summarize_long_test.py --baseline data/diag09/baseline \
  --capture-log /tmp/test-1840x1840-10min.log \
  --live-log /tmp/live-1840x1840-10min.log \
  --live-csv /tmp/live-1840x1840-10min.csv \
  --maxfps-glob '/tmp/maxfps-4x-*.log' \
  --maxfps-seconds 20 \
  --expected-frames 12000

# 单看一组
scripts/summarize_long_test.py --kind capture --expected-frames 12000 \
  /tmp/test-1840x1840-10min.log
scripts/summarize_long_test.py --kind live \
  --stats-csv /tmp/live-1840x1840-10min.csv \
  /tmp/live-1840x1840-10min.log

# 并排
scripts/summarize_long_test.py --compare \
  data/diag09/baseline/capture.json data/diag09/baseline/live.json
```

生成物：

```
data/diag09/baseline/
  capture.json  capture.md
  live.json     live.md
  maxfps.json   maxfps.md
  compare.md
  summary.md    # 上面四节的机器生成版，含复现命令
```

## 5. 这批日志的局限

1. **单次样本**：capture/live 各只有 1 次 10 min，不是 3 次冷启动；不能据此
   写“稳定”，只能写“这次 10 min 的表现”。正式结论按
   [docs/DIAG_09_TESTPLAN.md](DIAG_09_TESTPLAN.md) 的 3 次冷启动取最差。
2. **环境字段不全**：日志里没有 `usbfs_memory_mb`、`lsusb -t`、`git rev`、
   loadavg/tegrastats；这些只能从同批现场记录补，本文不臆造。
3. **cliff 日志无 EXIT**：20–30 fps 的表只反映帧数和 incomplete，退出码缺失。
4. **温度是片上读数**：cpu/gpu/tj 来自 stats_json，不等于环境温度；跨天比较
   必须同负载、同室温。
5. **`/tmp` 非持久**：日志被清理后，本节数字只剩 `data/diag09/baseline/`
   里的副本；副本再丢就只能重跑。
