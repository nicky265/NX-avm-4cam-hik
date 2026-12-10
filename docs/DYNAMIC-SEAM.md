# DYNAMIC-SEAM：逐帧求缝（GPU，默认关闭）

把离线 `avm_pipeline` 的“逐帧求缝”接进实时管线，作为一个**默认关闭**的配置段。关闭时
不构造任何额外对象、不启动 stream、不改权重表，因此输出与接入前逐字节一致（见 §5）。

实现在 GPU 引擎（`src/live/gpu/`）。CPU 引擎在 configure 阶段直接拒绝
`dynamic_seam.enabled=true`（错误信息带 `requires stitch.backend=gpu`），不会静默降级。

## 1. 配置

```json
"stitch": { "dynamic_seam": {
   "enabled": false, "grid_div": 4, "corridor_px": 96, "feather_px": 16,
   "interval_frames": 1, "delay_frames": 1, "lambda": 0.05, "kappa": 0.05, "max_step_px": 4,
   "row_smooth_cells": 2,
   "energy": { "w_color": 0.4, "w_grad": 0.4, "w_disparity": 0.2, "sigma_d_px": 24 }
} }
```

| 键 | 默认 | 语义 |
| --- | --- | --- |
| `enabled` | false | 关闭时零开销、零行为变化 |
| `grid_div` | 4 | 在 1/`grid_div` 网格上求缝（1..16）；4 = 离线实测 1.512 ms/4 缝的那档 |
| `corridor_px` | 96 | 全分辨率缝的搜索走廊半宽（网格上为 `corridor_px/grid_div`） |
| `feather_px` | 16 | 硬切羽化带宽；与离线 `weights_from_seam` 的 N 一致 |
| `interval_frames` | 1 | 每 N 帧求一次；中间帧沿用上一组动态权重 |
| `delay_frames` | 1 | 1＝上一帧求、本帧用（0 ms 表更新路径）；0＝本帧求本帧用（多一次同步） |
| `lambda` | 0.05 | 列步长罚（与离线相同） |
| `kappa` | 0.05 | 首行先验强度（与离线相同） |
| `max_step_px` | 4 | 与上一帧全分辨率路径的最大位移（时间钳制，秒级“缝搬家”） |
| `row_smooth_cells` | 2 | 行方向钳制：median9+MA9 之后 `\|path[r]-path[r-1]\|` 不得超过这么多网格格（默认 2 格 = 8 全分辨率 px）。0 关闭。用于消除“一个区间里有多道缝”的阶梯形路径 |
| `energy.w_*` | .4/.4/.2 | 能量权重；`.w_disparity` 仅为配置兼容保留，在线 Ed=0 |
| `energy.sigma_d_px` | 24 | 同上（离线视差图用；在线不可得） |

`config/live-avm-v3-3072x768.json` 是 v2 + `dynamic_seam.enabled=true`，其余原样。

## 2. 语义

每 `interval_frames` 帧、在 1/`grid_div` 网格上：

1. **downsample**：由融合 kernel 用的同一张 `map`+`weight` 纹理按网格中心采样出各路灰度
   （`weight<=0` 或 map 无效的格子记为 -1）。
2. **energy**：每条缝取两路灰度的 `|ΔI|` 与梯度和，归一后按 `w_color/w_grad` 加权；无效格子
   置 1e6。在线没有视差图，`w_disparity` 不参与（已知限制）。
3. **DP**：一条缝一个 block（列并行、行串行），完全复刻离线 `_solve_single`：每行带范围裁剪、
   首行 `kappa*|x-x_eq|/corridor` 先验、`|Δx|<=1` 罚 `lambda`、严格 `<` 保留先到步长、回溯。
4. **smooth**：与离线相同的 `interp`+median9+MA9，再裁回 `x_eq±corridor`；之后按
   `row_smooth_cells` 做一次前后向 Lipschitz 钳制（默认 2 格），把带宽突变造成的阶梯路径压平。
   网格层的钳制在 1/grid_div 格上生效，上采样回全分辨率后相邻输出行仍可能出现 1 整格
   （grid_div=4 时 4 px）的台阶；因此上采样之后再用同一个 `row_smooth_cells` 以**输出 px**
   为单位做一次前后向钳制，保证相邻输出行的路径变化不超过 `row_smooth_cells` px（实测 8199
   回放 317 帧全程 max 2.0 px）。
5. **weight-write**：取**新路径带与烘焙缝带的并集**，整段写单调剖面：
   `lo = min(path, baked_cut) - feather/2 - 4`、`hi = max(...) + feather/2 + 4`，
   `t=clip((x-(path-feather/2))/feather,0,1)`，`w[b]=t`、`w[a]=1-t`。并集内远离新缝的一侧
   因此是纯 0/1，旧烘焙羽化斜坡被压平；否则缝移动后同一行会同时存在“新缝 + 旧烘焙缝”两道
   边（2026-12-10 实拍根因）。并集外保留静态归一化权重，`Σw=1` 仍成立（离线同一标准）。
   任一路在该像素 map 无效、或有第三路相机占位则跳过该像素并单独计数。
   烘焙缝列由 `static_weights` 逐行推出（cam_a 权重由 `>=0.5` 落到 `<0.5` 的列，可能多处取
   最小/最大），启动时缓存。
6. **upload**：双缓冲设备权重面（每相机 2 份，3072×768 float），只对**本帧并集 ∪ 上帧并集**
   的列范围做 `cudaMemcpy2DAsync`（上帧并集是被 restore 改回静态权重的区域），然后翻转
   `cam_table` 里的权重指针并重传 64 B/相机的相机表。上一帧的并集逐行记录在 `applied_lo/hi`，
   所以缝缩回时不会留下上帧压平的平台。
7. 下一帧融合 kernel 直接用新表——kernel、LUT、静态权重格式都不用改。

失败回退：显存/CUDA/求解/权重校验（`Σw!=1` 或 `w>1e-6 而 map 无效`）任一步出错 → WARN 一次
（`WARN dynamic_seam: ... falling back to static weights`）→ 恢复静态表 → 管线继续跑，不崩。

## 3. 线程模型与延迟

- 采集/编码线程**不等待**求解：求缝在独立的 non-blocking `cudaStream_t` 上，用 event 与
  demosaic 完成点串联；`delay_frames=1` 时本帧只做“取上一帧结果 + 切换表”，求解与本帧融合
  重叠，表更新耗时摊到 0。
- `apply()` 在采集/融合线程上只做（a）把已算好的路径做 median9+MA9（网格 192×768，0.1 ms 级）
  （b）重写羽化带（（c）staging 上传入队。这两步是必须与融合 kernel 同 stream 排序的部分。
- 选独立 stream 而不是另起 CPU 线程：求解的输入（灰度、能量）本身就是 GPU 产物，放在同一
  上下文里只需要 event 依赖；另开线程反而要再做一次上下文/流同步，且与 NVJPEG/MJPEG 编码
  线程抢 CPU（Orin 4 核）。若后续要彻底解耦，可把 host 段的权重重写挪到编码线程之后。

实测（3072×768 输出，4 路 1840²，5 次迭代）：

| 项 | 关闭 | 开启 delay=1 | 开启 delay=0 |
| --- | --- | --- | --- |
| stitch p50 / p95 (ms) | 11.18 / 15.23 | 22.37 / 31.01 | 26.02 / 28.98 |
| blend p50 (ms) | 3.63 | 3.67 | 3.66 |
| seam downsample p50 | — | 7.17 | 3.88 |
| seam energy p50 | — | 0.25 | 0.23 |
| seam DP p50 | — | 2.60 | 2.57 |
| seam smooth p50 | — | 0.09 | 0.09 |
| seam weight-write p50 | — | 3.56 | 3.77 |
| seam upload p50 | — | 6.28 | 5.66 |
| seam wait p50 | — | 1.59 | 6.48 |

`delay=1` 比 `delay=0` 快约 3.6 ms，因为等待被摊到上一帧（wait 1.6 vs 6.5 ms）。代价是权重
滞后一帧；10 fps 下 100 ms 一帧，两者都远低于预算。

## 4. 精度 / 一致性

- 与离线 `avm_pipeline.src.seam.solve_seam` 用同一能量图/带/x_eq：CPU 端口最大 0.000526 px，
  **0 行差 >1 px**，整数路径在无洞用例完全一致（有洞用例仅在 0.5 舍入处差一列）。
- GPU（1/4 网格、float32 DP）与同一离线实现：最大 0.000526 px，0 行 >1 px，三个用例整数路径
  全部一致。
- 权重：改写后 `|Σw-1|` 实测 0.000e+00（合成用例），生产权重上校验失败即回退。

## 5. 等价性与回退验证

- `enabled:false`：`bench_stitch` 在同一 replay 帧上的输出与接入前二进制逐字节相同
  （PNG `maxAbsDiff=0`、sha256 相同、JSON checksum 213178551 不变）。
- 回退：显存不足/初始化失败/求解失败/权重校验失败 → WARN + 静态权重；测试里用“零覆盖场景”
  （某相机权重全 0）验证开启动态后输出仍与静态逐字节一致（求解在该缝上无带，权重保持静态）。
- 编码/采集不中断：求解全部异步，`beginFrame` 最多等一次上一帧的 solve event。

## 6. 残留检测（/status）

每帧在已应用权重面上统计两个数字，写进 `/status` 的 `dynamic_seam{}` 和每 10 帧的 INFO 日志：

| 字段 | 语义 |
| --- | --- |
| `residual_baked_cut_px` | 距新路径 > `feather/2+4`、且仍能在羽化窗内看到 >0.5 权重摆幅（或仍是 0/1 之间的混合）的像素数。并集重写正确时为 0 |
| `residual_unsupported_px` | 上述像素中 map 无效或第三路相机占位、按契约不能改写的部分，单独计数豁免 |
| `path_min` / `path_max` | 本帧四条缝的路径列范围（诊断缝是否真的在动） |

检测器读的是**应用后的权重面**（`scratch_`），不是静态权重；静态权重只用来预计算烘焙缝列与
烘焙混合带的范围。`/status` 输出示例：`"dynamic_seam":{"active":true,
"residual_baked_cut_px":0,"residual_unsupported_px":0,"path_min":...,"path_max":...}`。

## 7. 已知限制

1. **缝仍会“搬家”**：几何（`x_eq`）与搜索走廊是静态的，但能量项随场景纹理变化，最佳路径会在
   走廊内移动；`max_step_px` 只限制单帧位移，不阻止缓慢漂移。1000 帧内路径稳定（需实测确认，
   见报告 §已知限制），但强纹理/强视差场景可能出现 1–2 px 级游走。
2. **1/4 网格精度**：网格上的 median/MA 再上采样，拐弯处最多 1 px 偏差；如需更准可
   `grid_div=2`（离线 1/2 网格 4.035 ms）。
3. **在线能量没有视差项**：没有离线 `D(x)` 视差图，`w_disparity` 不参与；近场强视差处不如离线。
   在线用固定归一化（无 p5/p95 直方图），能量尺度与离线有常数差。
4. `x_eq` 取自在线静态权重（离线用标定 `seam.json`），两者可能有 1–3 px 差。
5. 双缓冲权重视频占 ~75 MB（4 相机×2×3072×768 float）；Orin 7 GB 上可接受，但与 NVJPEG/
   大帧缓存共存时需留意。
6. `adaptive_feather` 与 `dynamic_seam` 同时开启时动态缝优先（WARN 一次），基础权重为
   `weight.bin`（静止 N16），运动羽化不再生效。
