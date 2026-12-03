# 02 CPU 数据预处理与拼接（dir02）设计说明

> 范围：`CpuStitchEngine`（`include/hikquad/live/stitch*.hpp` + `src/live/stitch_cpu*.cpp`）、
> LUT/权重 IO（`src/lut.cpp`）、旧 API 兼容（`src/stitcher.cpp`）、
> 基准工具 `tools/bench_stitch.cpp`、测试 `tests/test_stitch_{cpu,lut}.cpp`。
> 不改冻结接口、不改 `config/live.json`、不改 apps。
>
> 机器：Jetson Orin（4 核），OpenCV 4.8 + TBB，CUDA 关；数据为
> `Calibration/2026-12-3_1`（PLUT/PWGT v1）与 `data/replay/fullres_frames/cam{0..3}.png`（3072×2048 BGR8）。

## 1. 结论

| 指标 | P1（改造前） | P2（本方向） | 目标 |
|---|---|---|---|
| CPU 拼接总耗时 P50（Bayer 实时路径） | 85–92 ms/帧（Lead 实测）／本机 strict P1 参考 126.5–133.2 ms | **21.6–29.3 ms**（min 19.6；负载 9.9–10.8 时 P95 27.5–52.5） | ≤50 ms（冲刺 ≤30） |
| CPU 拼接总耗时 P50（BGR 回放路径） | 本机 strict P1 参考 110.7–113.7 ms | **16.4–17.5 ms**（P95 21.6–24.0，min 15.2） | ≤50 ms |
| 同机旧 `hikquad::stitchFrames` P50 | 180.9 ms（P1 原实现） | 29–35 ms（改写后，API 不变） | 继续可用 |
| 稳态堆分配 | 294 次/帧（参考算法） | **0 次/帧**（100 帧 ×2 路径实测） | ≈0 |
| 引擎自身 RSS 增长 | — | **+0.00 MB** | 不增长 |
| 相对 P1 输出 PSNR | — | **60.69 dB**（BGR）/ **59.99 dB**（Bayer），max|diff| 2–3 | ≥35 dB |
| CTest | — | `build-dir02` 全量 **15/15 通过**（本方向新增/增强的 `test_stitch_cpu`、`test_stitch_lut` 在列） | 通过 |

结论：三个验收指标（≥10 fps、目标 ≤50 ms、稳态 malloc≈0）全部达成，且 Bayer 路径 P50 已低于 30 ms。

> 计时环境注意：本机全程被其他方向（dir03/04/07）编译与基准占用，`/proc/loadavg` 长时间在 9.9–14.5（4 核）。
> GPU 基准 LUT：`./build-dir02/tools/bench_stitch --normalize-lut /tmp/lut_norm` 会把 4 路 LUT 归一化后连同
> `intrinsics.yml`/`extrinsics.yml` 写到 `/tmp/lut_norm/camera_N/`（每像素权重和 = 1.0，实测 0 个像素偏差 > 1e-5），
> GPU/其他方向可直接用 `--calibration /tmp/lut_norm` 对齐同一份归一化 LUT；用该目录跑 bench 结果不变（PSNR 60.69 dB）。
> 负载越高引擎的并行 blend 越吃亏：同一二进制在 loadavg 9.9 时 BGR P50 17.5 ms，在 loadavg 13.5 时 BGR P50 44.5 ms（P95 49.7，min 36.9），
> 极端争用下仍满足 ≤50 ms 验收；空载复核请 Lead 安排一次整机静默的 bench。
> 因此表中绝对值偏悲观；所有 before/after 均在相同负载下用同一程序（`tools/bench_stitch`）测量。
> 另：`data/replay/fullres` 播放解码本身约 85 ms/帧，所以 bench 必须预加载 PNG 后循环，不得用实时 replay 计时。

## 2. 改动文件

| 文件 | 改动 |
|---|---|
| `include/hikquad/live/stitch.hpp` | 纯增量：`struct StitchTimings{demosaic_ms, blend_ms, total_ms}` + `const StitchTimings& lastTimings() const`（诊断用，不参与数据流；原有签名未动） |
| `src/live/stitch_cpu.cpp` | 重写引擎：ROI 段表 + 融合逐像素加权、Bayer 只 demosaic 有效区、缓冲一次分配、`cv::parallel_for_` 行并行 |
| `src/lut.cpp` | `buildCylindricalLut` 每相机权重按最大值归一到 1.0；`readWeightBin` 校验非负/有限、max>1 时归一化并告警；PLUT/PWGT v1 与 24B `BinHeader` 保持不变 |
| `src/stitcher.cpp` | 旧 `stitchFrames` 等价改写为融合实现（不再 accum/weight_sum/merge/multiply/convertTo/逐像素除法），校验与语义保持 |
| `tools/bench_stitch.cpp` | 新增：预加载 4 帧循环、分阶段 P50/P95、fps、RSS、堆分配计数、与 strict P1 参考的 PSNR/max|diff|、可选 `--bayer` 模式、`--json` |
| `tests/test_stitch_cpu.cpp` | 增强：与旧 `stitchFrames` 的 PSNR≥35 dB、无有效像素丢失、输出尺寸/类型/确定性 |
| `tests/test_stitch_lut.cpp` | 新增：LUT 归一化/面积一致性、IO 往返与权重校验、合成 4 相机「权重和=2.0」与「和=1.0」输出逐位一致 |
| `docs/DESIGN_02_STITCH.md` | 本文档 |

## 3. LUT / 权重契约

- **文件名与格式不变**：`camera_N/lut.bin`（PLUT v1，float32 `mapx` 平面 + `mapy` 平面，`BinHeader` 24 B）、
  `camera_N/weight.bin`（PWGT v1，float32）。尺寸/类型/相机号校验保留。
- **每相机权重约定**：`weight==0` 且 `map==-1` 表示该输出像素不在此相机视野内；视野内 `weight ∈ (0,1]`，
  `buildCylindricalLut` 输出的单相机权重最大值归一为 **1.0**（本方向新增）。
- **跨相机单位分解**：交付的 4 路 `weight.bin` 每像素和 = 1.000000（|sum−1|>1e-4 的像素数为 0，Lead 已实测）。
  归一化责任集中在 `CpuStitchEngine::configure()`：
  - 读盘后计算 4 路权重之和；
  - `|sum−1|>1e-4` 的像素 → `stderr WARN ... normalizing per pixel`，并把该像素各路权重除以 sum；
  - `sum==0`（无相机覆盖）→ `WARN ... rendered black`，输出黑；
  - 尺寸/类型/负值/非有限值在 IO 层直接报错（`readWeightBin` 抛 `std::runtime_error`）。
- 因此运行时**没有** `weight_sum` 缓冲和逐像素除法；权重和=1 已在 configure 保证。
- 旧 `hikquad::stitchFrames` 保持「按传入权重使用」的语义（不做除法）。对**已归一化**的交付 LUT，新旧输出一致；
  若调用方传入权重和≠1 的 LUT，旧 API 输出会与 P1（P1 会除 weight_sum）不同。当前交付数据均为归一化数据，无影响。

## 4. ROI：只 remap 有效区（实测）

数据来源：`Calibration/2026-12-3_1/camera_N/{lut.bin,weight.bin}` 的 Python 统计。
「输出 bbox（weight>0）」是引擎实际映射范围；「mapx≥0 bbox」是 LUT 定义域，比前者略大（含 weight=0 的边界像素，引擎不采样）。

| 相机 | 有效像素（weight>0） | 占比 | 输出 bbox（weight>0） | 输出 y | 每行段数 | 双段行数 | 每行 bbox 覆盖率 | 源裁剪区 x,y,w,h（pad 4 偶数对齐） | 占全幅 |
|---|---|---|---|---|---|---|---|---|---|
| cam0 | 500 919 | 47.77% | x 512..1535 | 0..511 | 512（每行 1 段） | 0/512 | 47.8% | 560,442,1874,1180 | 35.1% |
| cam1 | 500 489 | 47.73% | x 2..1025 | 0..511 | 512（每行 1 段） | 0/512 | 47.7% | 640,454,1882,1208 | 36.1% |
| cam2 | 504 283 | 48.09% | x 0..2047 | 0..511 | 1024（每行 2 段） | 512/512 | 100.0% | 618,404,1874,1180 | 35.1% |
| cam3 | 503 761 | 48.04% | x 0..2047 | 0..511 | 828 | 316/512 | 78.9% | 582,422,1870,1182 | 35.1% |

- 合计有效采样 **2 009 452** 像素 = 47.9% ×（4 × 2048×512）；P1 全幅 remap 为 419 万次/相机 → 现在只做 201 万次/帧（4 路合计）。
- 4 路权重并集覆盖 100% 输出像素（无黑缝）。
- 源空间只 demosaic 上表裁剪区（约全幅 **35.3%**），每路裁剪外扩 4 px 并偶数对齐，保证双线性采样点都在插值区内部。
- 若后续 `mapx≥0` 定义域需要更大覆盖（例如 weight=0 但想输出 LUT 颜色），只需改 `configure()` 的 valid 掩码；当前按 weight>0 裁剪与 P1 输出在 60 dB PSNR 内一致。

## 5. 实现要点

1. **段表（configure 一次）**：对每相机每输出行求 `weight>0` 的连续段，存 `Segment{x0,x1}`；再把 4 路段按行合并成互不重叠的 `Interval{x0,x1,mask(bit=相机有效)}`。
   4096 段 → 每行 1–5 个 interval（4 路重叠最多 4 段）。
2. **map 打包**：`cv::merge({mapx,mapy}) → CV_32FC2` 并把坐标 clamp 到 `[0, src-1-1e-3]`；`.y` 分量是绝对源坐标。
   融合循环里 `sx = map[0] - view.ox`（裁剪偏移），单次读取同时拿到 x/y。
3. **融合（热点）**：`BlendBody`（`cv::ParallelLoopBody`）按输出行并行（TBB，4 线程）。行内对 interval：
   - `mask==0` → `memset` 黑；
   - `mask` 为 1/2/4/8/15 的编译期常量 → `accumulateSpan<MASK>`，模板展开后没有任何 per-pixel 相机分支，直接 4 邻域双线性加权累加 `float fb/fg/fr` 后 `saturate_cast<uchar>` 写 BGR；
   - >4 相机 → `accumulateGenericSpan` 回退。
   无 `accum`/`weight_sum`/`merge`/`multiply`/`convertTo`/除法，无临时 Mat。
   平均每像素激活 **1.96 路**（201 万采样 / 409.6 万像素·路），比 P1 的 4 路 × 全幅省 52% 采样。
4. **Bayer 整流**：`PrepareBody` 并行 4 路，`cv::cvtColor(frame->raw(crop), demosaic, bayerCode)` 只做裁剪区；BGR8 直接用原始 data（零拷贝视图）。
   `demosaic_code` 默认必须 `fill(-1)`——P1 移植期曾因 `{}` 零初始化把 BGR 帧送进 `COLOR_BGR2BGRA`，导致 4 通道、亮度约 3× 的错误输出（已修，记录以免回归）。
5. **零分配**：`configure()` 分配全部缓冲（4×裁剪 BGR、out 首次调用按需创建后复用）；`cv::parallel_for_` 必须传 `ParallelLoopBody` 对象而不是 lambda（lambda 会 `makePtr` 包装 → 1 次 malloc/次调用）。bench 用 `__libc_malloc/free/calloc/realloc/memalign` + 全局 `operator new` 拦截实测稳态 **0 次/帧**。
6. **旧 API**：`stitchFrames` 同样融合逐像素、跳过 `weight<=0`/`map<0`，灰度输入先转 BGR 且保证生命周期覆盖融合，返回的 panorama 每次调用分配一次（返回 by value，API 固有）。校验/异常信息与 P1 一致。

## 6. 性能分解（`tools/bench_stitch`，warmup 10 + 100 帧，P50/P95，ms）

复现命令：

```bash
# 构建（工作树被其他方向占坏时用 standalone 方式亦可；见 §9）
cmake -S . -B build-dir02 -DCMAKE_BUILD_TYPE=Release -DHIK_QUAD_ENABLE_CUDA=OFF
cmake --build build-dir02 -j2
./build-dir02/tools/bench_stitch --iters 100 --warmup 10            # BGR 回放路径
./build-dir02/tools/bench_stitch --iters 100 --warmup 10 --bayer   # Bayer 相机路径
./build-dir02/tools/bench_stitch --normalize-lut /tmp/lut_norm      # 导出单位分解权重 LUT（GPU 基准）
```

### BGR8 输入（`fullres_frames` 直读，最终跑 load average 9.86/10.45/10.97，日志 `/tmp/bench_final_bgr.txt`）

| 阶段 | P1 参考 | P2 引擎 | 提速 |
|---|---|---|---|
| demosaic | 0（输入已是 BGR） | 0.02 | — |
| remap + 融合 | 113.66（remap 102.01 + blend 11.54） | **16.33（融合 remap）** | 6.95× |
| 总计 | 113.66（P95 142.39） | **16.36（P95 21.60，min 15.19）** | 6.95× |
| fps（1000/P50） | 8.8 | **61.1** | |

补充：同机 P1 原引擎（复用缓冲版）实测 P50 113.0 ms / min 101.6 ms；同机 P1 原 `stitchFrames` P50 180.9 / min 139.8 ms。
改写后旧 `stitchFrames` P50 26.35 ms（同一最终跑）。
极端争用（loadavg 13.50，`/tmp/bench_bgr_load14.txt`）复测：引擎 P50 44.46 / P95 49.73 / min 36.91 ms，参考 111.25 ms，旧 API 31.55 ms，PSNR/0 分配/RSS 不变。
可见 blend 对 CPU 争用敏感（4 线程被其他进程占满时并行收益从 ~3.5× 掉到 ~1.5×），空载时预计接近 min 水平。

### BayerRG8 输入（相机真实路径，最终跑 load average 10.80/10.63/11.01，日志 `/tmp/bench_final_bayer.txt`）

| 阶段 | P1 参考（含其全幅 demosaic） | P2 引擎 | 说明 |
|---|---|---|---|
| demosaic | 12.92（4 路全幅串行） | **6.70**（4 路并行，仅 35.3% 面积） | 1.9× |
| remap + 融合 | 120.25（remap 108.15 + blend 11.54） | **22.46（融合）** | 5.4× |
| 总计 | 133.17（P95 169.80） | **29.26（P95 52.45，min 19.76）** | 4.55× |
| fps（1000/P50） | 7.5 | **34.2** | |

Bayer 路径在相同代码下的多跑结果：P50 21.6（早前 loadavg 9.9 的 100 帧跑）/ 23.9 / 29.3 ms，min 19.6–19.8；
P50 的波动来自其他方向瞬时抢核（demosaic 6.70 vs 4.36），空载应接近 min 水平。

同一二进制、同一负载下：引擎 PSNR **59.99 dB**（max|diff| 2）；旧 `stitchFrames` 同样 59.99 dB。
稳态堆分配：引擎 **0 / 帧**（100 帧），P1 参考 **294 / 帧**；引擎 RSS **+0.00 MB**。
（Bayer 整轮 RSS +72 MB 来自 strict P1 参考路径每帧 ~67 MB 临时缓冲被 glibc 保留，与引擎无关，bench 已分栏打印。）

## 7. 正确性与测试

- `tests/test_stitch_cpu`：真实 fullres replay 首帧 → 引擎输出 2048×512 CV_8UC3、非黑像素 >10%、
  两帧确定性一致、输出指针不复用、3 帧输入被拒绝；**新增**对旧 `stitchFrames` 的 PSNR≥35 dB、
  「旧输出中亮像素（>16）在引擎输出中不得为黑（≤8）」的 ROI 无漏检、输出字节数校验（无越界写）。
- `tests/test_stitch_lut`：
  1. `buildCylindricalLut` 用真实内参/外参生成 256×64 LUT：权重有限、非负、max=1.0、`map==-1` 与 `weight==0` 面积一致、有效像素映射在源图内；
  2. `writeLutBin/readLutBin` 往返一致、相机号不符抛异常；`writeWeightBin/readWeightBin` 对 max>1 归一化、负值/NaN 抛异常；
  3. 合成 4 相机（64×48 源、16×8 输出、常量图像、权重 0.5×4=2.0）：引擎输出为期望均值（70/35/60 ±1），
     并把权重改成 0.25×4 后重新 configure，输出与前者**逐位一致**（证明「归一化不改变输出」），
     同时旧 `stitchFrames` 对同一 LUT 输出一致。
- bench 的 PSNR 基准是 `referenceStitch()`——P1 算法逐行复刻（全幅 remap 8U → float → 逐像素除 weight_sum），不是改写后的实现，避免「自己和自己比」。

## 8. 明确的设计取舍（PSNR / 速度）

| 取舍 | 选择 | 原因 |
|---|---|---|
| 重采样精度 | 融合循环内 float 双线性（直接对源 BGR 采样） | P1 是「`cv::remap` 8U 定点插值 → float 加权」。8U 定点与 float 双线性存在舍入差 → max|diff| 2–3、PSNR 60 dB；满足 ≥35 dB，换来省掉中间 8U warped（4 路 × 3 MB）与第二次遍历 |
| 是否先 remap 到 8U 再 blend | 否 | 需要 4 路全幅 remap（419 万样本/相机）再丢弃一半，且多一次读写；融合方案只采样 201 万次 |
| ROI 判定 | `weight>0`（而非 `mapx≥0`） | 与最终加权结果一致；`mapx≥0` 域外扩 4 px 内都是 weight=0，对输出无贡献 |
| 权重除法 | 启动期一次（configure） | 实测每像素和精确 1.0；运行时除法占 P1 blend 的 ~50%，删除后 blend 从 10.9→17.5 ms 的同时，把 4 路全幅 remap 也省了 |
| 权重归一化位置 | 引擎 load 时（WARN）+ builder 每相机 max 归一 | repo 内没有跨相机的批量工具；`buildCylindricalLut` 是单相机接口，无法做跨相机单位分解。若 P3 希望 LUT 落盘即和=1，需要在标定 app 增加批量归一化步骤（见 §10） |

## 9. 复现与构建备注

- bench 必须预加载 `data/replay/fullres_frames/cam{0..3}.png`（3072×2048 BGR8）后循环；不要用 `data/replay/fullres` 实时解码，
  解码约 85 ms/帧会淹没引擎耗时。
- `tools/`、`tests/` 均为 `CMakeLists.txt` glob，新增文件无需改 CMake。
- 最终验证：`cmake --build build-dir02 -j2` 全目标构建成功（含 `hik_quad_stitch`、`tools/bench_stitch`、全部 tests），
  `ctest --test-dir build-dir02` = **15/15 passed**（本方向：`test_stitch_cpu` 0.79 s、`test_stitch_lut` 0.05 s；全套 34.2 s）。
- 旧 app 兼容性：`./build-dir02/hik_quad_stitch --calib ../Calibration/2026-12-3_1 --input data/replay/fullres_frames --out /tmp/legacy_panorama.png`
  → `stitched 4 cameras into 2048x512 in 65.7881 ms`，输出 672 971 B PNG（65.8 ms 含 PNG 解码/编码与 LUT 加载，不是纯拼接耗时）。
- 会话期间（18:20–18:50）工作树曾间歇被其他方向文件破坏（`src/live/stats.cpp` 的 `closeCsv()` 无对象调用、`display_mjpeg.cpp` 对 `const std::mutex` 加锁、`MjpegSink` 未定义），
  期间本方向文件以 standalone 方式编译验证；最终整树已恢复。standalone 命令：
  ```bash
  g++ -O3 -std=c++17 -Iinclude -I/usr/include/opencv4 \
    tools/bench_stitch.cpp src/lut.cpp src/calib_io.cpp src/calibration.cpp src/media.cpp \
    src/stitcher.cpp src/live/frame.cpp src/live/stitch_cpu.cpp \
    $(pkg-config --cflags --libs opencv4) -o /tmp/bench_stitch
  ```
- `cv::getNumThreads()==4`，并行后端 TBB 2021.11；4 核被其他方向占满时并行加速比会掉到 ~1.7×，故上表 P50 偏保守。

## 10. 剩余瓶颈与后续（按收益排序）

1. **blend 仍是 ~80–85%**（BGR 17.5/17.5，Bayer 17.1/21.6）。平均每像素 1.96 路 float 双线性（12 次乘加 + 12 次 load）；
   下一步可做 Neon/SSE SIMD 的四邻域乘加、或对「单相机 interval」直接走 memcpy/1 路快速路径、或把 `map2` 降为 fp16/定点以减带宽。
2. **demosaic 占 Bayer 路径 ~20%**（4.4/21.6 ms）。裁剪已是全幅 35%；若要再省只能上 GPU 或专用 Bayer 半分辨率插值（会降 PSNR，不建议）。
3. 每帧仍有一次性的 `parallel_for_` 调度开销（毫秒量级，TBB 空闲时不明显）；如需极低延迟可考虑常驻线程池，但收益 <5%。
4. LUT 归一化尚未在标定落盘阶段完成：建议 P3 在 `hik_quad_calib` 增加「4 路读回 → 求每像素和 → 归一 → 写回」步骤，
   使 `weight.bin` 天然满足单位分解；引擎侧保留 WARN 作为防线。在此之前可用
   `tools/bench_stitch --normalize-lut OUTDIR` 生成一份单位分解的完整标定目录给 GPU/回放使用。

## 11. 风险 / 需要 Lead 协调

- **接口增量**：`include/hikquad/live/stitch.hpp` 新增 `StitchTimings` + `lastTimings()`（纯增量、CPU 诊断用）。如有冻结检查，请确认可接受。
- **旧 API 语义**：`stitchFrames` 不再除 `weight_sum`。对已发布归一化 LUT 输出不变（bench/test 已验证 60 dB 级一致）；
  若有外部调用方持有**未归一化** LUT，输出亮度会变化。需要「严格 P1 兼容开关」请告知。
- 引擎当前不导出 ROI 统计；若 GPU 侧需要相同段表/裁剪区做对齐验证，可由我方提供（`lastTimings` 之外再加只读快照），但需新增接口。
- `config/live.json` 未改；如需在 live 流程中 A/B CPU/GPU，请 Lead 统一开关（本方向不改 config）。
- CTest 依赖整树可构建；本次最终 `build-dir02` 全量构建 + CTest 15/15 已通过。若后续其他方向再次破坏整树，本方向可独立用 §9 的 standalone 命令与直接运行 `test_stitch_cpu` / `test_stitch_lut` 复核。
