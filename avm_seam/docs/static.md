# 方案 A：静态烘焙（生产可用）

一句话：**标定阶段把几何映射、缝权重和增益全部烘焙成文件，运行时只做一次 `remap + 加权融合`。**

对应源码（本工程内）：

| 文件 | 作用 |
| --- | --- |
| `src/lut.cpp` | `loadLut`（读 `lut.bin`；缺文件时 `buildCylindricalLut` 现算） |
| `src/stitch_cpu.cpp` | CPU 静态融合：`CpuStitchEngine` + `stitchFrames` |
| `src/gpu/gpu_stitch_engine.cpp` | GPU 静态融合：`GpuStitchEngine`（fused remap+blend kernel） |
| `src/gpu/kernels.cu` | `remapBlendKernel` 等设备核 |
| `src/gain.cpp` | 逐相机 3×256 线性光增益 LUT |
| `src/stitch_validate.cpp` | 权重硬化 / 归一键校验 / 无效权重图扫描 |
| `src/adaptive_feather.cpp` | rest/motion 双权重集切换（见下） |

## 1. 运行时数据流

```
4 × 1840×1840 BGR8
        │  ① 逐相机增益（3×256 LUT，线性光域，uint8→uint8）
        ▼
   1840×1840 BGR8（增益后）
        │  ② 几何映射：mapx/mapy（`lut.bin`，CV_32F，3072×768）
        ▼
   3072×768 每相机一张 remap 结果
        │  ③ 权重混合：weight.bin（CV_32F，0..1）
        ▼
   3072×768 BGR8 全景
```

* 几何映射和权重都是**离线烘焙**的固定数组，运行时不做任何求解。
* GPU 路径把 ②③ 合成一个 kernel：每个输出像素读 4 路（`kMaxCameras`）源纹理，乘权重累加，一次写出 BGR8。
* CPU 路径按相机逐张 `cv::remap` 到 `CV_32F` 缓冲，再加权累加。两者数学等价（同一份 LUT/权重），差异只在
  采样实现（GPU 用硬件线性采样 + 可选纹理寻址，CPU 用 OpenCV 双线性）。

## 2. run 目录必须包含

```
<camera_k>/intrinsics.yml      # 内参 + 鱼眼模型，必须带 width/height
<camera_k>/extrinsics.yml      # 相机→车体（R_cw / T_cw），烘焙时已折进 LUT，运行时只用来确定尺寸
<camera_k>/lut.bin             # 3072×768 的 mapx/mapy（float32，带 24 字节头：magic+宽高+通道数）
<camera_k>/weight.bin          # 3072×768 权重图（float32，带 24 字节头）
<camera_k>/weight_motion.bin   # 可选：运动权重集（更宽羽化）；缺失时自动退回单权重集并 WARN
<camera_k>/gain.json           # 每相机 gain_bgr[3]（3×256 LUT 由它生成）
```

`gain.json` 里读的是 `gain_bgr` / `gain_luma`；本工程按**线性光**应用：`out = 255·(in/255)^(1/g)` 的等价
3×256 查表，不是简单乘系数。`--no-gain` 或 `"gain": false` 可关闭（复现旧 `hik_quad_stitch` 数值时用）。

## 3. 自适应羽化（rest / motion 双权重集）

`adaptive_feather` 打开时，引擎同时加载 `weight.bin`（rest，16 px 羽化）和 `weight_motion.bin`
（motion，32 px 羽化）。逐帧根据两侧相机的**运动强度**（帧差 / 噪声底）选择用哪一套：

* `motion_threshold_rel = 0.035`：运动掩膜面积占比超过 3.5% 判为运动；
* `noise_floor_k = 3.0`：噪声底 = 3× 静区帧差中位数，低于它的差分不算运动；
* `hysteresis_frames = 3`：切到 motion 后至少保持 3 帧，避免来回抖；
* 两套权重都缺失/损坏时退回 LUT 自带权重（`weightFromLut`，mask/255），不致命。

静态权重是**每像素 4 相机权重之和 = 1**（烘焙时归一）。注意 `weight.bin` 的**每相机总量不是 1**
（一台相机只覆盖全景的一部分，其权重和 ≈ 覆盖面积占比），所以：

* `require_normalized_weights` 默认 **false**，不要打开；
* 打开后 GPU 引擎会在 configure 阶段报 `weight sum is 661974 (expected ~1.0 per camera)` 并拒绝启动。

## 4. 权重硬化校验（`stitch_validate.cpp`）

`scanInvalidWeightMap` 在 configure 阶段扫描「正权重但 LUT 坐标落到源图外」的像素——这类像素会被
`cv::remap` 钳到传感器边界，把边缘色带进缝里。默认（`allow_invalid_weight_map=false`）直接报错，
并给出每相机/每类的计数与最大权重，便于回到烘焙侧修权重，而不是运行时静默糊掉。

## 5. 使用

```bash
# 单帧
avm_stitch --calib <run_dir> --input data/audit-1840 --out pano.png --static

# 生产配置（含 gain、双权重集）
avm_stitch --calib <run_dir> --input data/audit-1840 --out pano.png \
           --static --config config/static-3072x768.json

# 与旧 hik_quad_stitch 逐位对齐（旧实现不应用 gain）
avm_stitch --calib <run_dir> --input data/audit-1840 --out pano.png --static --no-gain
```

实测：`--static --no-gain` 与 `hik_quad_stitch --calib ... --lut-dir ...` 输出 **max|Δ| = 0 DN**（完全相同，
见 README「验收」）。带 gain 的差异仅来自增益表本身。

## 6. 性能与指标

| 项 | 值 | 条件 |
| --- | --- | --- |
| GPU 静态 stitch p50 | **13.5 ms**（p95 24.8） | Orin NX，3072×768，本机与在跑的 8080 共用负载 |
| GPU 静态 stitch p50（隔离） | **≈10.0 ms** | 20261211 报告口径，最空闲 |
| CPU 静态 stitch p50 | 62.5 ms（p95 90.2） | 同机 4 核，`--backend cpu` |
| M1.mean | 12.41 | 0120 权重，audit 帧集 |
| M1*.band | 0.156 | |
| M2 | 0.0022 | |
| M3a.step | 16.01% | 跳变像素占比 |
| M7.residual | 0.133 | |
| 缝上撕裂 p50 | 7.71 DN | cut9 |
| 缝两侧台阶 | 3.89 DN | step8 |

指标口径见 [metrics.md](metrics.md)。

## 7. 适用与风险

* **适用**：场景/曝光稳定、标定质量可控的量产车；需要最低延迟与最低功耗；缝位置一旦定下不需要逐帧调整。
* **风险**：缝是死的——近场物体（行人、锥桶、邻车）压到缝上时会出现静态视差错位，运行时不修正；
  重新标定/换镜头必须重新烘焙 run 目录（`lut.bin`/`weight.bin` 与分辨率绑定）。
