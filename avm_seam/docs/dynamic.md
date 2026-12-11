# 方案 B：动态逐帧解缝 + 时间稳定器

一句话：**每帧在烘焙缝附近的走廊里重新解一条一维 DP 缝（能量 = 颜色/梯度/静态视差），再用
「锚点 EMA + 死区 + K 帧投票 + 烘焙路径硬限幅」把缝钉住，兼顾「贴合内容」与「不抖」。**

对应源码：

| 文件 | 作用 |
| --- | --- |
| `src/dynamic_seam.cpp` | 权重改写、union 带、单调剖面、行钳制、稳定器状态机 |
| `include/avm/dynamic_seam.hpp` | 配置结构、`solveSeamPathCpu`、`DynamicSeamChain` |
| `src/gpu/gpu_dynamic_seam.cpp/.hpp` | GPU 侧配置、状态上传、逐帧 dispatch、`seamPathCostKernel` |
| `src/gpu/kernels.cu` | `seamEnergyKernel` / `seamDpKernel` / `seamPathCostKernel` |
| `src/gpu/gpu_stitch_engine.cpp` | 融合路径里接动态缝（`rewriteWeights` → 重传权重） |

**没有 CUDA 就没有方案 B**：`avm_stitch --dynamic` 在 CPU-only 构建里直接报错退出（退出码 2），
不会退回静态路径假装成功。

## 1. 逐帧流程

```
当前帧 4 路 BGR8
   │ ① 增益（同静态）
   │ ② 在 1/4 网格上算 4 条缝的能量（颜色 + 梯度 + 静态视差 tear 项）
   │ ③ 沿烘焙缝 ±corridor 的走廊解一维 DP（含时间先验项）
   │ ④ 稳定器：vote(K) → dead-band 判定 → anchor EMA → 相对烘焙路径限幅
   │ ⑤ 用解出的路径重写两侧相机权重（union 带 + 单调剖面 + 行钳制）
   │ ⑥ 重传这两台相机的权重，fused remap+blend 出图
   ▼
3072×768 BGR8
```

延迟一拍（`delay_frames = 1`）：第 N 帧用第 N−1 帧解出的缝，保证解缝与出图同帧完成、不阻塞采集。
解缝在独立 stream 上跑，出图不等它（等的是上一帧的解）。

## 2. 能量（`seamEnergyKernel`）

* **step-matched 17 px 盒**：颜色项用「两侧相机各自 17 px 盒均值之差」，不是单像素差。相机安装位置
  决定了两侧对同一场景的亮度/曝光有台阶，单像素差会把曝光差当成缝能量。
* **颜色项** `w_color·|mean_a − mean_b|`，**梯度项** `w_grad·|∇a − ∇b|`，**视差/撕裂项**
  `w_disparity·|d_ab − d_baked|`（`d_baked` 来自 run 目录的 `seam_disparity.bin`，是烘焙时按此场景
  统计的静态视差场）。
* **固定归一化**：`seam_energy_norm.json` 存每对相机的固定分母（离线在这套场景上标定），
  避免逐帧 min-max 归一化造成的能量尺度漂移。文件缺失时 打印一个 WARN 并退回逐帧归一化——
  可跑，但指标不可比，**验收必须用带 norm 文件的 run**。
* **静态近场掩膜**：烘焙时把「近场冲突」（颜色残差 > 20 DN 的厚块）标出来，掩膜内的单元加惩罚，
  让 DP 尽量绕开近场物体体内，而不是从中间切过去。

## 3. DP 与权重改写（`seamDpKernel` → `DynamicSeamChain`）

* 状态：每行一个列坐标，代价 = 数据能量 + `λ·|Δcol|`（斜率）+ `κ·|Δ²col|`（曲率）+ `λ_t·时间先验`。
* 走廊：以烘焙路径为中心 ±`corridor_px`（默认 192 px，1/4 网格上 48 格）。
  **走廊实测不是绑定约束**：运动序列上路径相对烘焙路径最大偏移 47.1 px（stabiliser off）/ 12.3 px（on），
  96/192/288 三档解出的路径 md5 完全相同 → 保持 192，放宽只扩大误动空间。
* 解出的路径写回全分辨率后，在「两侧相机 strict 支撑的并集带（union）」内重写权重：
  带内为单调过渡剖面（沿缝法向），带宽 `feather_px`（16 px）；带外保持原权重不变。
  每行按行钳制，保证每行权重和仍为 1（`sum_check`）。
* 只重传被改写的两台相机权重，其余相机权重指针不动（这是动态路径只比静态多 ~0.5–3 ms 的原因）。

## 4. 时间稳定器（本工程的重点）

配置（`config/dynamic-3072x768.json` → `stitch.dynamic_seam.stability`，对应提交 `5612b74`）：

| 键 | 值 | 语义 |
| --- | --- | --- |
| `enabled` | true | 总开关；false 时输出与旧路径逐字节一致 |
| `anchor_alpha` | 0.03 | 慢变锚点：`anchor = (1−α)·anchor + α·sticky` |
| `anchor_lambda` | 0.10 | DP 每格加 `λ_a·|col − anchor(row)|`，是**软先验**不是硬夹 |
| `dead_band_tau` | 0.03 | 只有相对锚点的纯数据能量改善 >3% 才接受移动，否则 `sticky` 原地保持 |
| `vote_k` | 5 | 最近 K 帧解逐行取中位数后再更新（K=1 关闭） |
| `anchor_px_max` | 24 | 最终路径相对烘焙路径的硬限幅（px） |

三层各自解决的问题：

1. **vote（K 帧中位数）**：吃掉单帧能量噪声导致的孤立跳点；
2. **dead band**：内容没实质变化时不动——注意「拒绝移动时停在 `sticky`，不是回跳到滞后的 anchor」，
   回跳本身就是一次跳变（首轮实测 jitter max 4.53 px 的根因，已修）；
3. **anchor EMA + 限幅**：让缝长期缓慢跟随场景，同时永不离烘焙路径超过 24 px，
   保证动态路径最坏情况也不会跑到没有 LUT 支撑/没有羽化的地方。

响应性：一次真实变化（12 px 阶跃）后 **3 帧**到位；实拍换景 1–2 帧内收敛（死区按设计保持不动）。

## 5. 实测（`avm_pipeline/output/20261211-0323_sticky_v1/report.md`）

| 指标 | stabiliser off | **on** |
| --- | --- | --- |
| 静帧相邻帧位移 p95 / max | 0.000 / 1.78 px | **0.000 / 0.00 px**（150 帧） |
| 噪声静帧（σ=3 DN）max | 1.78 px | **1.11 px** |
| 运动序列路径偏差 p50 / p95 | 2.78 / 18.22 px | **2.00 / 6.11 px** |
| 运动序列撕裂 cut9 p50 | 8.0 DN | **7.0 DN** |
| 运动序列台阶 step8 p50 | 4.75 DN | **4.5625 DN**（静帧 4.25 → 4.125） |
| 质量指标 M1/M1*/M2/M7 | — | **1.000×**（相对 0120 静态） |
| bench 动态 p50 | 19.78 ms | **20.33 ms**（+0.55 ms） |

本机复测（与在跑的 8080 共用 GPU）：

```text
$ avm_bench --calib <run> --input data/audit-1840 --dynamic --frames 32 --warmup 4
engine: gpu | scheme: dynamic | 1840x1840 -> 3072x768 | frames: 32 (+4 warmup)
stitch: p50 23.56 ms, p95 37.71 ms, mean 27.34 ms, min 22.18 ms, max 39.05 ms ~ 42.4 fps
```

静帧收敛实测（`data/audit-1840` 循环 12 帧，`--dynamic --frames 12`）：

```text
static vs dynamic(last): max 26 DN, mean 0.11 DN, p99 2.0 DN
frame 1→2: max 27 DN   （第一帧从烘焙缝过渡到动态解）
frame 2→3 … 11→12: max 0 DN   （逐帧完全一致，即抖动 0）
```

即：**静帧上动态解在 1 帧内收敛到与静态烘焙缝几乎一致，之后逐帧逐位稳定**——稳定器没有引入肉眼可见的
漂移，也没有让缝在静帧上「游泳」。

## 6. 使用

```bash
avm_stitch --calib <run_dir> --input data/audit-1840 --out frames_%04d.png \
           --dynamic --config config/dynamic-3072x768.json --frames 60
avm_bench  --calib <run_dir> --input data/audit-1840 --dynamic --frames 32 --warmup 4
```

注意：

* `--dynamic` 必须显式给 `--frames`，且 ≥2（延迟 1 拍 + 投票需要历史）。给 1 帧会**报错**，
  不会静默退化成静态（见 [metrics.md](metrics.md) 的「静默回退」一节）。
* 配置文件里的 `energy.norm_json` / `energy.disp_bin` 写相对路径时，按 `--calib` 的 run 目录解析。
* `sum_check` 打开时每帧校验权重和，异常会拒绝该帧的权重改写并回退到烘焙权重（带 WARN）。

## 7. 适用与风险

* **适用**：城市场景、近场目标多、需要缝贴合内容的量产/演示平台；有 GPU 且能接受 ~1 帧延迟。
* **风险**：延迟 1 帧（快速横穿物体在缝附近仍有 1 帧错位）；DP 能量在「大面积平坦带」上会左右漂
  （实测平坦带上的路径移动只 0.7–1.3 px，属于可接受）；GPU-only，CPU 后端不提供。
