# DESIGN_03 — CUDA 拼接引擎（dir03）

状态：实现完成、可构建、可复跑；`test_gpu_stitch` 与 16/16 CTest 通过（CUDA 构建），CPU-only 构建通过且 GPU 用例自动跳过。
最后一次实测 2026-12-03 19:14（Asia/Shanghai）：Bayer P50 5.270ms / P95 5.603ms，BGR P50 6.477ms / P95 6.510ms，PSNR 59.76/60.35dB。全部数字来自本机真机运行，未估算。

## 1. 目标与结果

| 指标 | 目标 | 实测（真实 LUT，2048×512，4 路 3072×2048） | 结论 |
| --- | --- | --- | --- |
| Bayer→pano 单帧总耗时 | ≤5ms（20fps） | P50 **5.27ms** / P95 5.60ms | 差 ~0.3ms，未达标 |
| BGR→pano 单帧总耗时 | ≤8ms（30fps） | P50 **6.48ms** / P95 6.51ms | 达标 |
| Bayer→pano 单帧总耗时 | ≤8ms（30fps） | P50 5.27ms | 达标 |
| PSNR vs CPU（P1 参考） | ≥35dB | Bayer **59.8dB** / BGR **60.4dB** | 达标 |
| PSNR vs legacy `stitchFrames` | ≥35dB（测试断言） | 真实 LUT 66.5dB，合成小尺寸 57.0/57.2dB | 达标 |
| 显存稳定性 | 30min 不增长 | Bayer 9000 帧 / BGR 3000 帧循环 device 内存无增长 | 缩放验证（非 30min） |
| CPU-only 构建 | 仍可用 | `-DHIK_QUAD_ENABLE_CUDA=OFF` 配置+构建通过 | 达标 |

“总耗时”包含：pinned/pageable H2D、demosaic、fused remap+blend、D2H、以及把结果拷回调用方 `cv::Mat` 的 host 拷贝。

## 2. 代码结构

| 文件 | 作用 |
| --- | --- |
| `include/hikquad/live/stitch_gpu.hpp` | 冻结接口（未改签名）：`GpuStitchConfig`、`gpuStitchAvailable()`、`gpuStitchUnavailableReason()`、`createGpuStitchEngine()` |
| `src/live/gpu/gpu_stitch_internal.hpp` | 引擎与 kernel 之间的私有约定：`CameraBuffers`、阶段计时、LUT 定点编码 |
| `src/live/gpu/gpu_stitch_engine.cpp` | `GpuStitchEngine`（pimpl）、configure/stitch、上传与同步策略 |
| `src/live/gpu/gpu_stitch_kernels.cu` | demosaic、bgr→bgrx、fused remap+blend、texture 对象 |
| `tools/bench_gpu.cpp` | 延迟/PSNR/阶段分解/逐 kernel 吞吐/长跑 |
| `tests/test_gpu_stitch.cpp` | 有设备时正确性；无设备时跳过（exit 0） |

P1 的 `stitch_gpu_stub.cpp` 已删除，factory 由真引擎提供；`available()` 通过 `cudaGetDeviceCount` + 设备属性真正探测。

## 3. 管线

```
BayerRG8 ──整行带 H2D──> d_bayer ──demosaic kernel(2×2/线程)──> d_image(BGRx) ─┐
BGR8    ──整行带 H2D──> d_bgr(3B) ──bgr→bgrx kernel──────────> d_image(BGRx) ─┤
                                                                              ├─ fused remap+blend ─> d_out(BGR8) ─D2H pinned─> out_bgr
                                                                              ┘
```

- 2 条 upload/demosaic stream，按各相机 ROI 面积从大到小贪心均衡；compute stream 逐相机 `cudaStreamWaitEvent` 后做一次 fused，输出 double-buffered event，只同步“输出就绪”，每帧无 `cudaDeviceSynchronize`。
- `configure` 一次性：读 intrinsics/LUT/weight → 校验（尺寸、类型、有限值、map 上界 ≤ 源尺寸、weight 非负）→ 上传 map/weight/相机表 → 分配 d_image(BGRx，cudaMallocPitch)/d_bayer/d_bgr/d_out/2 个 pinned 输出槽 → 建 texture。map/weight 常驻显存，每帧只传图像。
- `stitch` 每帧：校验帧数/格式/源尺寸 → 逐相机上传 + demosaic（或 bgr→bgrx）→ fused → D2H → 拷回 `out_bgr`。
- 失败路径全部返回 false + 明确 `error`（含 CUDA 错误串），不抛异常。

### 输入与格式

- Bayer：`CV_8UC1`，`PixelFormat::BayerRG8`（RGGB）→ GPU 双线性 demosaic；`BayerGR8/GB8/BG8` 通过 pattern 模板支持。
- BGR8：`CV_8UC3`，跳过 demosaic，走 bgr→bgrx 展开（3 字节行无法直接写 4 字节 texel 缓冲）。RGB8 先 `cvtColor`。
- `stride` 用 `cv::Mat::step`；Bayer 支持 `step != width`（非连续 ROI 用 2D 拷贝）。
- 输出：`CV_8UC3` BGR，调用方预分配，尺寸必须等于 LUT 的 out_width×out_height。

### LUT 语义

- 每相机 `mapx/mapy float32[2048][512]`（宽优先，与 `readLutBin` 一致），无效像素 `mapx<0`。
- weight 已归一化（四路逐像素和精确 1.0，|Σ−1|>1e-4 的像素为 0 个）→ 常态**不做除法**；仅当配置要求且和为 1 时才上传 `inv_weight_sum` 走 `DIVIDE` 模板分支。
- 无效像素写 0；`weight==0` 的像素直接跳过（不读 map），这也是有效的带宽优化。
- 采样坐标按像素中心 `(m.x+0.5)/W, (m.y+0.5)/H`，与 `cv::remap(INTER_LINEAR)` 一致。

### ROI 与对齐

LUT 每相机只采样源图的一部分（实测 sampcoords：cam0 输出 x∈[479,1587]，cam1-3 覆盖整个输出带，源空间 ROI ≈1901×1230）。引擎按 map 采样坐标的源空间 bbox 扩 2px 取 ROI，只上传/只 demosaic ROI；`HIKQUAD_GPU_ROI=0` 可关闭该优化（实测关掉后 Bayer 9.76ms，说明 ROI 是必要优化）。

ROI 的 `x0,y0` 下取整到偶数、`x1,y1` 上取整到偶数：demosaic kernel 的 2×2 site 颜色在编译期由 `(x0,y0)` 奇偶决定，因此该前提必须成立。

### LUT 定点存储

fused 每帧每像素读 4 路 map+weight（float2+float = 12B×4×1M ≈ 48MB，超出 2MB L2）。map 以 1/16 像素定点（`ushort2`，0xFFFF 表示无效）常驻：0.0625px 量化误差远小于双线性滤波本身，实测 PSNR 59.76/60.35dB（float 版 60.00/60.71dB），map 流量减半。

## 4. kernel 设计

### demosaic（Bayer → BGRx）

- 每线程 1 个 2×2 quad（4 输出像素），block 32×8，grid = ceil(ROI/2/32)×ceil(ROI/2/8)。
- 每线程一次载入 4×4 邻域（16 次 `__ldg` 单字节），RGGB 双线性：G 点按水平邻颜色决定 R/B 方向；R/B 点 G=4 正交均值、缺色=4 对角均值；全部整数运算 `(a+b+1)>>1`、`(a+b+c+d+2)>>2`，均值 ≤255 无需 clamp。
- 按 `PATTERN` 模板化 + 按 `(lx,ly)` 模板化 site 颜色 → 无运行时 site 分支（这一项单独带来 demosaic 3.34ms→2.53ms）。
- 写布局是性能关键：真机探针显示每线程写 >2 行或每行 >8B 时 store 带宽从 ~38GB/s 掉到 ~14GB/s；2×2（8B×2 行）是最优布局。

### bgr→bgrx

每线程 1 像素，读 3 字节、写 uchar4；`src_x0` 使能“全宽 staging 带 + ROI 列偏移”，避免窄行拷贝。

### fused remap+blend

- 每线程 1 输出像素，block 256，循环 4 路相机；权重优先判断（0 直接跳过），再判 `map.x==kMapInvalid`（写 0）。
- 采样双路径：`HIKQUAD_GPU_SAMPLE_TEXTURE=1`（默认）用 `tex2D<float4>` 归一化坐标 + 线性滤波；`=0` 用 `__ldg` 手写双线性。实测两者接近（1.89 vs 1.85ms，micro），默认用 texture。
- 权重累加用 `fmaf`，无除法；`DIVIDE` 模板仅在权重未归一化时实例化。

## 5. 实测分解（真实 LUT，pinned=1，texture，ROI 开）

`bench_gpu --mode both --pinned 1 --iters 100 --warmup 20 --ref-png '/tmp/p1ref_{mode}.png'`

| 阶段 | Bayer | BGR |
| --- | --- | --- |
| H2D | 1.43ms | 4.26ms |
| demosaic / bgr→bgrx | 3.47ms（2 stream 并发虚高，单流 micro 2.53ms） | 2.91ms（单流 micro 2.88ms） |
| fused remap+blend | 1.96ms | 1.89ms |
| D2H | 0.19ms | 0.19ms |
| **总（含 host 拷回）** | **5.27ms** | **6.48ms** |

阶段值之和大于总时间，因为 2 stream 重叠且 per-stream event 会把并发争用计入各自区间；以 total 为准。

逐 kernel 吞吐（`--micro`，单流、40 次）：

| 段 | 时间 | 吞吐 |
| --- | --- | --- |
| h2d bayer（整行带 ROI 1B/px） | 1.06ms | 14.1GB/s |
| h2d 1D 连续（9.35MB 参照） | 0.536ms | 17.2GB/s |
| h2d bgr（3B/px） | 2.60ms | 17.2GB/s |
| demosaic | 2.53ms | 18.2GB/s |
| bgr→bgrx | 2.88ms | 22.3GB/s |
| fused（texture / ldg） | 1.99 / 1.85ms | 26.8 / 29.0GB/s |
| d2h | 0.19ms | 16.9GB/s |
| chain bayer（单流） | 5.44ms | — |
| chain bgr（单流） | 7.33ms | — |

## 6. 取舍实验记录

| 实验 | 结果 |
| --- | --- |
| 纹理对象 vs `__ldg`（fused） | 1.99 vs 1.85ms（micro），engine 内 5.49 vs 5.35ms（Bayer P50）。差别在噪声内，默认 texture（免手写边界与权重） |
| pinned vs pageable | pinned 输入走 `cudaMemcpyAsync` 直传；pageable 走 2 槽 pinned ring + host memcpy（实测 upload_cpu≈0.9–1.2ms/帧，已计入 total）。pinned 明显更快，`GpuStitchConfig::use_pinned_host` 控制 |
| 融合 vs 分步 | 分步（remap→统计 weight→除法 blend）要多读写一遍 3MB 输出与 4MB 权重；融合版每帧只有一次 fused pass，最终采用融合 |
| GPU demosaic vs CPU demosaic | 3072×2048×4 路的 CPU demosaic（`cv::cvtColor`）≈ 4×8–12ms，GPU 2.53ms；且 GPU 版让数据不出显存，故 Bayer 全链路留在 GPU |
| 窄行 2D 拷贝 vs 整行带 | 窄行（roi_w 字节/行）实测 4.1GB/s（2.22ms），整行带 14.1GB/s（1.06ms）；BGR 5.7→17.2GB/s（4.82→2.60ms） |
| ROI 开关 | ROI 9.76ms → 5.49ms |
| 流数 | 1 stream 6.29ms、2 streams 5.63ms、3 streams 5.57ms（上限 2，寄存器/事件按 2 设计） |
| 写布局 | 4×1 13.6GB/s、4×2 14.3、2×2 38.3、1×1 28.1、16×1 5.6（GB/s）→ 2×2 最优 |
| `__stcs` 流式写 | 无收益（3.15 vs 3.20ms） |
| map 定点化 | fused 1.99→1.89ms，PSNR 60.00/60.71→59.76/60.35dB |

## 7. 与 5ms 目标的差距

Bayer 5.27ms = demosaic 2.53 + fused 1.89 + d2h 0.19 + host 拷回 ~0.4 + H2D 未完全隐藏。要进 5ms 的可选路径（未实施）：

1. 去掉 host 端 3MB 拷回：需要调用方提供 pinned 输出或允许引擎返回内部缓冲（改冻结接口，需 lead 决策）。
2. demosaic 再降 0.5ms：per-thread 2 quad（6×6 载入供 16px）或改 3 字节输出（但 fused 的 texture 需要 4 字节）。
3. fused 降 0.3ms：把 texture 改成 `__ldg` 并用 2 路并行累加（micro 已显示 ldg 略快）。

BGR 6.48ms 的主要项是 H2D 4.26ms（3072×2048×3×4 = 75MB，实测 17GB/s 已接近该平台 pinned 拷贝上限）。要进 5ms 必须去掉 bgr→bgrx（3.0ms）：fused 直接按 3 字节采样，但会牺牲对齐与 texture 硬件滤波，需要单独实验。

## 8. 如何复跑

```bash
cd /home/a1/hik-4/hik-quad_gpu
cmake -S . -B build-dir03 -DCMAKE_BUILD_TYPE=Release -DHIK_QUAD_ENABLE_CUDA=ON \
      -DHIK_QUAD_BUILD_TESTS=ON -DHIK_QUAD_BUILD_TOOLS=ON
cmake --build build-dir03 -j2

# 延迟 + PSNR（参考图由 P1 worktree /tmp/p1ref 的 tools/ref_p1 生成）
./build-dir03/tools/bench_gpu --mode both --pinned 1 --iters 200 --warmup 20 \
      --ref-png '/tmp/p1ref_{mode}.png'

# 逐 kernel 吞吐
./build-dir03/tools/bench_gpu --micro --iters 40

# 正确性（无设备时自动跳过）
CTEST_OUTPUT_ON_FAILURE=1 ctest --test-dir build-dir03 -R test_gpu_stitch --output-on-failure
```

环境变量：`HIKQUAD_GPU_VERBOSE=1`（打印配置与 dump 信息）、`HIKQUAD_GPU_SAMPLE_TEXTURE=0`（fused 用 `__ldg`）、`HIKQUAD_GPU_ROI=0`（关闭 ROI）、`HIKQUAD_GPU_DUMP_IMAGE=<path>`（首帧相机 0 的 BGRx 缓冲）。

PNG 参考（`/tmp`，非仓库内）：`p1ref_bgr.png`、`p1ref_bayer.png`，由 P1 提交 `3ca7827` 的 CPU 引擎生成；Bayer 参考需 `IMREAD_GRAYSCALE` 读入 RGGB 马赛克。

## 9. 已知限制 / 风险

- **5ms 目标未达**（Bayer 5.49ms，BGR 6.51ms）；30fps 的 8ms 两条路径均满足。
- 30min 显存稳定性未真跑：以 Bayer 9000 帧（P50 5.27ms）与 BGR 3000 帧循环做缩放验证，`cudaMemGetInfo` 读数在循环后未增长（Bayer −98MB、BGR −134MB；单次 BGR 读到 +524MB 是同机其它进程占用造成，复测即消失）。注意本机 device 内存被多个并行 agent 共享，读数会波动，以“循环前后自身 delta”为准。
- 本机无 `compute-sanitizer`（CUDA 13.2 aarch64 未安装），越界检查用 `test_gpu_stitch` 的合成小尺寸/边界 LUT/无效像素用例 + gdb 替代。
- 边界像素语义：引擎对 LUT 采样落点做 clamp；`cv::remap` 用 BORDER_CONSTANT 0。真实 LUT 不采样边缘 2px（实测有效范围远离边界），因此无差异；若将来 LUT 采样到源图最外圈，边缘像素与 CPU 会有半强度差异。
- `/tmp/p1ref` 是挂在父仓库 `hik-quad` 上的 git worktree（P1 参考生成器），不是本仓库改动；可用 `git -C /home/a1/hik-4/hik-quad worktree remove /tmp/p1ref` 清除。
