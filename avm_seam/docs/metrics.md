# 指标与验收

所有数字都只认**一套口径**：`avm_pipeline/src/metrics.py`（冻结 v1.0，文档
`avm_pipeline/docs/01-metrics.md`）。本工程不重新实现指标，只在 README / 本文件里引用结果，
并用 `avm_eval.py` 复算。改口径 = 改参考文档 + 重算全部 run，不允许在报告里换算法。

## 1. 指标定义（与 01-metrics 对齐）

| 指标 | 定义 | 方向 |
| --- | --- | --- |
| **M1.mean** | 重叠带内两侧相机**逐像素亮度差**的均值（`|Y_a−Y_b|`，float32，不取整） | 越低越好 |
| **M1*.band** | M1 在**缝带**（ramp 参考 8°、`w_min=0.05`）上的加权版本 | 越低越好 |
| **M2** | 重叠带内被「坏块」覆盖的像素占比（坏块 = 局部残差超阈值） | 越低越好 |
| **M3a.step_p50** | 逐行缝台阶：`|mean I_a(c−8..c−1) − mean I_b(c+1..c+8)|`，行中位数 | 越低越好 |
| **M7.residual** | 缝带内低频残差（鬼影能量），mean/p95 | 越低越好 |
| **撕裂 cut9** | 缝两侧 9 px 邻域的亮度差 p50（DN） | 越低越好 |
| **台阶 step8** | 同上 M3a 的 8 px 台阶 p50（DN） | 越低越好 |
| **jitter p95** | 相邻帧解出的缝路径逐行位移的 p95（px） | 越低越好，静帧目标 0 |
| **路径偏差 p95** | 动态缝相对烘焙缝的逐行偏移 p95（px） | 越低越好，限制响应速度 |
| **bench p50** | 稳态逐帧 stitch 时间中位数（ms） | 越低越好 |
| **质量倍率** | 动态 vs 静态的 M1/M1*/M2/M7 比值 | 应 ≤1.05× |

实测参考（方案 A，`20261211-0015_seamrebake_v1/metrics.json`）：

```
M1.mean 12.4101   M1*.band 0.155890   M2.frac 0.002218
M3a.step_p50 16.01%   M7.residual mean 0.13343 / p95 0.0
撕裂 cut9 p50 7.71 DN   台阶 step8 p50 3.89 DN
```

方案 B（`20261211-0323_sticky_v1/report.md`）：静帧抖动 p95 0.000 px、运动路径偏差 p95 6.11 px、
撕裂 7.0 DN、台阶 4.125 DN、质量倍率 1.000×、bench 动态 p50 20.33 ms（+0.55 ms 对静态）。

## 2. 验收命令（本工程侧）

```bash
# 静态：必须与旧实现逐位一致
avm_stitch --calib <run> --input data/audit-1840 --out /tmp/ref.png --static --no-gain
python3 - <<'PY'
import numpy as np
from PIL import Image
a = np.array(Image.open('/tmp/ref.png').convert('RGB')).astype(np.int16)
b = np.array(Image.open('/tmp/reference.png').convert('RGB')).astype(np.int16)
d = np.abs(a - b); print('max|d|', d.max(), 'pixels>1', int((d > 1).sum()))
PY

# 动态：CUDA + 显式帧数
ctest --test-dir build --output-on-failure
avm_bench --calib <run> --input data/audit-1840 --dynamic --frames 32 --warmup 4
```

判据：

| # | 判据 | 阈值 |
| --- | --- | --- |
| 1 | 静态输出尺寸 | 3072×768 |
| 2 | 静态 vs 旧 `hik_quad_stitch`（`--no-gain`） | max\|Δ\| ≤ 1 DN（实测 **0**） |
| 3 | 动态静帧抖动 p95 | ≤ 2 px（实测 **0.000**） |
| 4 | 动态质量倍率 M1/M1*/M2/M7 | ≤ 1.05×（实测 **1.000×**） |
| 5 | 权重和 / 黑洞 | 权重和 1.000000，holes 0 |
| 6 | CTest | 全绿 |

## 3. 「必须显式 `--frames`」这条为什么是硬约束

2026-12 出过一次事故：评测脚本/bench 在不给帧数时**静默回退**到单帧或别的帧集，于是

* 时间稳定器根本没机会跑（只有 1 帧，投票/死区/EMA 全是空转）；
* 静帧抖动、路径偏差这些「跨帧」指标全部退化成 0，报告显示「全绿」，实际什么都没验证。

所以现在的规则是：

1. `avm_stitch --dynamic` **拒绝** `--frames < 2`，直接报错退出（退出码 2），
   错误信息里写明「needs an explicit --frames N with N >= 2」和 `delay_frames`；
2. `avm_bench` 默认 30 帧但会在输出里打印 `frames: N (+M warmup)`，**不回退到 1**；
3. `avm_eval.py` 没有 `--frames` 且 run 目录没有 `frames/` 时报错退出，
   `--frames net` 是显式 opt-in（见它的 `--help`）；
4. 报告里所有跨帧数字必须带帧数（如「150 帧」「91 帧」），没有帧数的跨帧结论一律不采信。

同理，动态缝「1/N 网格求解」时列坐标也必须除以 N（只压缩行维会让走廊裁剪越界，
`solve_seam` 对 3/4 的缝静默返回 NaN，调用方回退到 xeq，导致所有变体看起来完全一样）。
这条已写进 `avm_pipeline` 的历史记录，本工程沿用同一实现。

## 4. 指标怎么读（避免误判）

* **M1 小 ≠ 缝好**：M1 是整条重叠带的平均，缝只占带内一小部分；要看 M1*.band 和 M7。
* **静帧抖动 0 是地板**：同一帧循环时 DP 解是确定性的，抖动本来就会是 0；真正的抖动证据来自
  噪声静帧（σ=3 DN）和运动序列（p95 0.89→0，max 10.0→9.3）。
* **台阶 4.125 DN 仍高于 4.0 阈值**，但静态基线本身就是 4.25——这是既有口径超标，动态只保证不回退。
* **bench 受并发影响**：8080 生产线与本机共用 GPU，数字会漂移；报告取最空闲一次并给全区间。
