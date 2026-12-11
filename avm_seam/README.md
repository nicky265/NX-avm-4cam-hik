# avm_seam — 4 路环视拼接独立工程（静态烘焙 / 动态逐帧解缝）

把已验证的两套环视全景拼接方案从 `hik-quad_gpu` 里**抽出来、打成能独立构建的 CMake 工程**：
不依赖相机 SDK、MJPEG、viewer、采集/同步循环，只吃「4 张同步图 + 一个标定 run 目录」，
输出一张 3072×768 全景。方案 A 是生产在用的静态烘焙路径；方案 B 是带时间稳定器的逐帧解缝路径。

```text
Standalone packaging of the two verified 4-camera surround-view stitching schemes.

Scheme A (static, production): a calibration run directory bakes the geometry
(camera_k/lut.bin), the seam weights (camera_k/weight.bin, weight_motion.bin) and
a per-camera 3x256 linear-light gain table (camera_k/gain.json). At runtime the
pipeline is one remap + weighted blend per output pixel, on CPU or a fused CUDA
kernel. Measured on the current run: M1.mean 12.41, M1*.band 0.156, M2 0.0022,
M3a.step 16.01%, M7.residual 0.133, seam tear p50 7.71 DN, seam step 3.89 DN;
static stitch p50 about 10 ms for 3072x768 on a Jetson Orin NX.

Scheme B (dynamic, per-frame seam + temporal stabiliser): every frame solves a 1-D
DP seam inside a corridor around the baked seam, using step-matched colour,
gradient and baked-disparity energies on a quarter-resolution grid. A temporal
stabiliser (anchor EMA 0.03, prior 0.10, dead band 0.03, 5-frame vote, 24 px
clamp) keeps the seam from swimming. Measured: static-scene jitter p95 0.000 px,
moving-scene path deviation p95 6.11 px, tear 7.0 DN, step 4.125 DN, quality
1.000x of static, dynamic bench p50 20.33 ms (+0.55 ms over static).

The package is decoupled from the camera capture / display / sync stack: no Hik
SDK, no MJPEG, no viewer. OpenCV is optional (cv::Mat plus imgcodecs); without it
the tools use a built-in PPM backend. CUDA is optional: without it the static
scheme runs on CPU and --dynamic reports that CUDA is required instead of
silently falling back to a baked seam.
```

## 1. 两套方案对比

| | **方案 A：静态烘焙** | **方案 B：动态逐帧解缝** |
| --- | --- | --- |
| 输入 | 4 张同步图 + run 目录（`lut.bin`/`weight.bin`/`weight_motion.bin`/`gain.json`） | 同上 + `seam_energy_norm.json`（+ 可选 `seam_disparity.bin`）+ CUDA GPU |
| 运行时做什么 | 增益 → remap → 加权融合（无求解） | 增益 → 1/4 网格能量 → 走廊 DP → 稳定器 → 重写两侧权重 → 融合 |
| 运行时开销（3072×768，Orin NX） | GPU p50 **≈10.0 ms**（本机共存负载 13.5 ms）；CPU 62.5 ms | GPU p50 **20.33 ms**（本机共存 23.6 ms）；相对静态 **+0.55 ms** |
| 质量（当前 run） | M1.mean 12.41 / M1*.band 0.156 / M2 0.0022 / M3a.step 16.01% / M7 0.133 / 撕裂 7.71 DN / 台阶 3.89 DN | 静帧抖动 p95 **0.000 px**、运动路径偏差 p95 6.11 px、撕裂 7.0 DN、台阶 4.125 DN、质量倍率 **1.000×** |
| 适用场景 | 场景/曝光稳定、量产、要最低延迟与功耗 | 城市场景、近场目标多、缝要贴合内容、有 GPU 且能接受 1 帧延迟 |
| 风险 | 缝是死的：近场物体压缝时静态视差错位，运行时不修 | 1 帧延迟；GPU-only；平坦带上解会左右漂（实测 0.7–1.3 px） |
| 后端 | CPU + CUDA | CUDA only |

两套方案共享同一份 run 目录与同一套 CPU/GPU 融合内核；方案 B 只是在融合前多了「解缝 + 重写权重」一步。

## 2. 构建

依赖：

* CMake ≥ 3.16、C++17 编译器；
* OpenCV 4（`core`、`imgproc` 必需——引擎用 `cv::Mat`；`imgcodecs` 可选）；
* CUDA（可选，`nvcc`；Jetson Orin NX 上在 `/usr/local/cuda/bin/nvcc`，不在 PATH 也能找到）。

```bash
cd hik-quad_gpu
cmake -S avm_seam -B /tmp/avm_seam_build
cmake --build /tmp/avm_seam_build -j4
ctest --test-dir /tmp/avm_seam_build --output-on-failure
```

选项：

| CMake 选项 | 默认 | 说明 |
| --- | --- | --- |
| `AVM_ENABLE_GPU` | ON | 找不到 `nvcc`/`libcudart` 时**自动降级为 OFF** 并只编 CPU，不报错 |
| `AVM_CUDA_ARCH` | 87 | Jetson Orin NX = 87（sm_87） |
| `AVM_WITH_OPENCV` | ON | OFF 时用内置 PPM（P6）读写，输入输出必须是 `.ppm` |
| `AVM_BUILD_TOOLS` | ON | 构建 `avm_stitch`、`avm_bench` |
| `AVM_BUILD_TESTS` | ON | 构建 CTest 套件 |
| `AVM_WARNINGS_AS_ERRORS` | OFF | `-Werror`（只作用于 C++ 编译单元） |

本机实际配置输出：

```text
-- CUDA: 13.2.86 (/usr/local/cuda/bin/nvcc), arch=87
-- Image IO: OpenCV imgcodecs (png/jpg/bmp)
-- avm_seam_core: CPU + CUDA (dynamic seam available)
-- avm_seam 1.0.0: CUDA=ON, imgcodecs=ON, tools=ON, tests=ON
```

## 3. 快速开始

静态（3 条命令）：

```bash
# 1) 构建
cmake -S avm_seam -B /tmp/avm_seam_build && cmake --build /tmp/avm_seam_build -j4

# 2) 单帧全景（生产配置：gain + rest/motion 双权重集）
/tmp/avm_seam_build/tools/avm_stitch \
  --calib /home/a1/hik-4/avm_pipeline/20261211-0120_dynenergy_v1 \
  --input data/audit-1840 --out /tmp/pano.png \
  --static --config avm_seam/config/static-3072x768.json

# 3) 稳态延迟
/tmp/avm_seam_build/tools/avm_bench \
  --calib /home/a1/hik-4/avm_pipeline/20261211-0120_dynenergy_v1 \
  --input data/audit-1840 --static --backend gpu --frames 40 --warmup 5
```

动态（3 条命令）：

```bash
# 1) 构建（必须带 CUDA；configure 输出里应有 "CPU + CUDA (dynamic seam available)"）

# 2) 逐帧出图：--frames 必须显式给且 ≥2
/tmp/avm_seam_build/tools/avm_stitch \
  --calib /home/a1/hik-4/avm_pipeline/20261211-0120_dynenergy_v1 \
  --input data/audit-1840 --out /tmp/frames_%04d.png \
  --dynamic --config avm_seam/config/dynamic-3072x768.json --frames 60

# 3) 动态 bench
/tmp/avm_seam_build/tools/avm_bench \
  --calib /home/a1/hik-4/avm_pipeline/20261211-0120_dynenergy_v1 \
  --input data/audit-1840 --dynamic --config avm_seam/config/dynamic-3072x768.json \
  --frames 32 --warmup 4
```

`avm_stitch` 参数：

| 参数 | 说明 |
| --- | --- |
| `--calib <run_dir>` | 标定 run 目录，覆盖配置里的 `calibration_dir` |
| `--input <dir>` | 目录下 `cam0..cam3`（或 `camera_0..3`）的 png/jpg/bmp；也接受单文件 |
| `--out <path>` | 单图路径；含 `%` 时按帧号格式化（`frames_%04d.png`） |
| `--static` / `--dynamic` | 选方案；`--dynamic` 无 CUDA 直接报错（退出码 2） |
| `--config <json>` | 见第 6 节 |
| `--frames N` | 帧数；`--dynamic` 要求 N ≥ 2 |
| `--backend cpu\|gpu` | 覆盖引擎后端 |
| `--lut-dir <dir>` | LUT/权重目录，默认 = `--calib` |
| `--no-gain` | 关闭增益（复现旧 `hik_quad_stitch` 数值时用） |
| `--verbose` | 打印每帧耗时与动态缝状态 |

## 4. 验收实测输出

```text
$ ctest --test-dir /tmp/avm_seam_build --output-on-failure
1/4 Test #1: dynamic_seam .....................   Passed    0.22 sec
2/4 Test #2: gain .............................   Passed    0.20 sec
3/4 Test #3: validate .........................   Passed    0.17 sec
4/4 Test #4: config ...........................   Passed    0.02 sec

100% tests passed, 0 tests failed out of 4
Total Test time (real) =   0.63 sec
```

```text
$ avm_stitch --calib .../20261211-0120_dynenergy_v1 --input data/audit-1840 \
             --out /tmp/avm_static.png --static --no-gain --verbose
engine: cpu | scheme: static (baked) | image io: opencv(imgcodecs)
calib: .../20261211-0120_dynenergy_v1 (lut root: .../20261211-0120_dynenergy_v1)
output: 3072x768 | source: 1840x1840 | cameras: 4 | frames: 1 | gain: off (legacy parity)
frame    0:   38.59 ms
stitched 1 frame(s): p50 38.59 ms, p95 38.59 ms, mean 38.59 ms; wrote 1 image(s)
output size: 3072x768
```

与旧 `hik_quad_stitch` 同样输入逐位对比：

```text
$ python3 - <<'PY'   # legacy_ref.png = hik_quad_stitch --calib ... --lut-dir ... --input data/audit-1840
shapes (768, 3072, 3) (768, 3072, 3)
max|d| 0  mean|d| 0.0  p99 0.0   pixels>1: 0
PY
```

即 **max|Δ| = 0 DN**（要求 ≤1 DN）。带 `gain.json` 的生产配置与旧实现的差异只来自增益表本身
（旧 `stitchFrames` 不应用 gain，所以逐位对齐要用 `--no-gain`）。

动态（8 帧，CUDA）：

```text
$ avm_stitch --calib ... --input data/audit-1840 --out /tmp/avm_dyn_%04d.png \
             --dynamic --frames 8 --verbose
engine: gpu | scheme: dynamic (per-frame seam + stabiliser) | image io: opencv(imgcodecs)
frame    0:   55.71 ms   frame    1:   67.36 ms   frame    2:   26.16 ms ...
stitched 8 frame(s): p50 34.61 ms, p95 63.28 ms, mean 37.67 ms; wrote 8 image(s)
dynamic seam: active=1 residual(baked cut) p95 0.00 px, residual(unsupported) p95 0.00 px, path 37.7..0.0 px
output size: 3072x768
```

静帧收敛实测（`data/audit-1840` 循环 12 帧）：第 0→1 帧 max 26 DN（从烘焙缝过渡到动态解），
第 1→2 帧 max 27 DN，第 2→…→11 帧**逐帧完全一致（max 0 DN）**，即稳定器在静帧上抖动为 0。

bench（本机与在跑的 8080 共用负载）：

```text
static  --backend gpu: p50 13.54 ms, p95 24.83 ms ~ 73.9 fps
dynamic             : p50 23.56 ms, p95 37.71 ms ~ 42.4 fps
static  --backend cpu: p50 62.54 ms, p95 90.16 ms ~ 16.0 fps
```

## 5. 标定与烘焙

本工程**不含标定算法**，只消费 `/home/a1/hik-4/avm_pipeline/` 烘焙出来的 run 目录：

```bash
cd /home/a1/hik-4
python3 avm_pipeline/tools/avm_build.py geom    --calib Calibration/<calib> --run-id <run>
python3 avm_pipeline/tools/avm_build.py gain    --run <run> --frames data/audit-1840
python3 avm_pipeline/tools/avm_build.py seam    --run <run> --frames data/audit-1840 --corridor-px 192
python3 avm_pipeline/tools/avm_build.py pack    --run <run>
python3 avm_pipeline/tools/avm_build.py selfcheck --run <run>   # 复现已发布 LUT/权重
```

run 目录必须含：`camera_k/{intrinsics.yml,extrinsics.yml,lut.bin,weight.bin,gain.json}`、
可选 `camera_k/weight_motion.bin`；方案 B 另需 `seam.json`、`seam_energy_norm.json`、
可选 `seam_disparity.bin`。细节见 [docs/calibration.md](docs/calibration.md)。

算指标：

```bash
python3 avm_pipeline/tools/avm_eval.py --run <run> --frames data/audit-1840 \
        --baseline 20261211-0120_dynenergy_v1 --out /tmp/avm_eval
```

## 6. 配置项

示例配置：[`config/static-3072x768.json`](config/static-3072x768.json)、
[`config/dynamic-3072x768.json`](config/dynamic-3072x768.json)。
优先级：配置文件 → 命令行覆盖（`--calib/--backend/--frames/--no-gain` 等）。

顶层：

| 键 | 默认 | 说明 |
| --- | --- | --- |
| `camera_count` | 4 | 相机数（1..8） |
| `source_width/height` | 0 | 源图尺寸；0 = 从 intrinsics 推断。给了就必须与实际图一致 |
| `out_width/out_height` | 3072/768 | 输出尺寸，必须与 LUT 尺寸一致 |
| `calibration_dir` | "" | run 目录（`--calib` 覆盖） |
| `lut_dir` | "" | LUT/权重目录，空 = `calibration_dir` |
| `backend` | `cpu`（静态）/`gpu`（动态） | `cpu`/`gpu` |
| `gain` | true | 是否应用 3×256 增益 LUT |
| `require_normalized_weights` | **false** | 打开会要求「每相机权重和 ≈1」，对覆盖型烘焙权重必然失败 |
| `allow_invalid_weight_map` | false | 允许「正权重但采样越界」（默认报错） |
| `frames` | 0 | 同 `--frames` |

静态权重/羽化（`adaptive_feather`）：

| 键 | 默认 | 说明 |
| --- | --- | --- |
| `enabled` | true | rest/motion 双权重集切换 |
| `motion_threshold_rel` | 0.035 | 运动掩膜面积占比阈值 |
| `noise_floor_k` | 3.0 | 噪声底 = k × 静区帧差中位数 |
| `hysteresis_frames` | 3 | 切到 motion 后最少保持帧数 |
| `alt_weight_file` | `weight_motion.bin` | 第二套权重文件名（相对 LUT 目录；绝对路径则共享） |
| `motion_threshold` | 0 | 绝对阈值（>0 时覆盖相对阈值） |

动态缝（`dynamic_seam`）：

| 键 | 默认 | 说明 |
| --- | --- | --- |
| `enabled` | 动态配置 true | 关闭 = 静态路径 |
| `grid_div` | 4 | 解缝网格 1/N（列坐标同样除以 N） |
| `corridor_px` | 192 | 相对烘焙缝的走廊（px，全分辨率）；**96/192/288 解出的路径字节级相同，保持 192** |
| `feather_px` | 16 | 权重改写带的羽化宽度 |
| `interval_frames` | 1 | 每 N 帧解一次 |
| `delay_frames` | 1 | 用第 N−1 帧的解（1 帧延迟） |
| `lambda` / `kappa` / `lambda_t` | 0.2 / 0.05 / 0.10 | 斜率 / 曲率 / 时间先验权重 |
| `max_step_px` | 10 | 相邻行最大列跳变 |
| `row_smooth_cells` | 2 | 路径行平滑窗口（格） |
| `sum_check` | true | 每帧校验权重和，异常回退烘焙权重 |
| `normalize_guard` | false | 强制权重重新归一 |
| `stability.enabled` | true | 时间稳定器总开关（false = 旧行为） |
| `stability.anchor_alpha` | 0.03 | 锚点 EMA 系数 |
| `stability.anchor_lambda` | 0.10 | 锚点先验（软约束） |
| `stability.dead_band_tau` | 0.03 | 数据能量改善 >3% 才接受移动 |
| `stability.vote_k` | 5 | K 帧逐行中位数投票 |
| `stability.anchor_px_max` | 24 | 相对烘焙路径硬限幅（px） |
| `energy.w_color/w_grad/w_disparity` | 0.8/0.15/0.2 | 颜色/梯度/视差项权重 |
| `energy.sigma_d_px` | 24 | 视差项尺度 |
| `energy.norm_json` | "" | 固定归一化常数文件；相对路径按 run 目录解析 |
| `energy.disp_bin` | "" | 静态视差场；相对路径按 run 目录解析 |
| `energy.use_fixed_norm` | true | 用固定归一化（false = 逐帧 min-max，指标不可比） |
| `energy.step_shift_cells` | 1 | step-matched 盒的错位（17 px 盒） |

`manifest.json`：由 `avm_build.py pack` 写入的溯源信息（`run_id`、`created`、参数、各文件 md5），
**运行时故意不读**——它是给人看的复现凭据，不是配置；读它就等于让运行时依赖可变的元数据。

## 7. 指标与验收

口径只认 `avm_pipeline/src/metrics.py`（冻结 v1.0，文档 `avm_pipeline/docs/01-metrics.md`）。
本工程侧的最小验收：

| # | 判据 | 阈值 | 实测 |
| --- | --- | --- | --- |
| 1 | 静态输出尺寸 | 3072×768 | 3072×768 |
| 2 | 静态 vs 旧 `hik_quad_stitch`（`--no-gain`） | max\|Δ\| ≤ 1 DN | **0 DN** |
| 3 | 动态静帧抖动 p95 | ≤ 2 px | **0.000 px** |
| 4 | 动态质量倍率（M1/M1*/M2/M7） | ≤ 1.05× | **1.000×** |
| 5 | 权重和 / 黑洞 | 1.000000 / 0 | 1.000000 / 0 |
| 6 | `ctest` | 全绿 | 4/4 |

**跨帧指标必须显式给 `--frames`**：`avm_stitch --dynamic` 拒绝 `--frames < 2`（退出码 2），
`avm_bench` 默认 30 帧且打印实际帧数，`avm_eval.py` 没有帧集时直接报错（exit 2）。
原因见 [docs/metrics.md](docs/metrics.md) 第 3 节：静默回退到单帧会让时间稳定器根本没跑，
跨帧指标全变 0，报告假绿。

## 8. 已知限制

完整版见 [docs/limitations.md](docs/limitations.md)。要点：

* **近场视差 18–70 px 无解**（1–3 m 近场，near shift p50 69.3 px）：单值缝必然从物体中间切过去。
  需要深度或人工指定缝方位；本工程不提供半成品。
* **二维图割实测不可上线**：穿物体像素 80→33（10.42%→4.30%），但单缝 72/55/83/53 ms，
  4 条缝 263 ms/帧（Python+PyMaxflow），且撕裂 7.50→9.00 DN 变差。
* **局部让行不可上线**：只移动 11 行，穿物体 82（10.68%）反而比基线 80 更差，
  让行段内 M7 0.845→1.399（1.66×）。
* **走廊不是绑定约束**：路径最大偏移 47.1 px（off）/12.3 px（on），96/192/288 路径 md5 相同 → 保持 192。
* **Orin NX 预算**：4 核/8 GB；静态 GPU ≈10 ms，动态 20.33 ms（+0.55 ms），CPU 62.5 ms 跑不动。
  动态只有 GPU 后端；本机与 8080 生产线共用 GPU，耗时会有漂移。
* 1 帧延迟；LUT 与分辨率/镜头绑定；动态能量归一化依赖场景（换场景需重标）；不含同步/曝光/夜景/HDR。

## 9. 范围：从 `hik-quad_gpu` 抽了什么、裁了什么

保留（方案 A/B 必需的最小集）：LUT 加载/圆柱 LUT 现算、静态 CPU/GPU 融合、增益 3×256 LUT、
权重硬化校验、自适应羽化、动态缝（CPU 参考解 + GPU 能量/DP/权重改写）、时间稳定器、
配置解析、图像 IO（OpenCV 或 PPM）、两个 CLI 与 CTest 套件。

裁掉（**没有**打进本工程）：

| 裁掉的 | 原因 | 原实现在哪 |
| --- | --- | --- |
| 相机采集 / MVS SDK / USB3 取流 | 与本工程解耦目标冲突 | `hik-quad_gpu/src/live/camera_source.cpp`、`apps/` |
| MJPEG 编码 / HTTP 推流 / viewer | 显示层依赖 | `hik-quad_gpu/src/live/display*.cpp`、`jpeg_encoder*` |
| 采集同步 / 曝光控制 / 看门狗 | 采集侧策略 | `hik-quad_gpu/src/live/sync_selector.cpp`、`auto_exposure.cpp` |
| 视频回放源（mp4/目录循环） | CLI 只吃图片序列 | `hik-quad_gpu/src/live/replay_source.cpp` |
| 标定算法（内参/外参/鱼眼拟合、缝求解脚本、图割、give-way） | 属于离线烘焙 | `/home/a1/hik-4/avm_pipeline/`（`tools/avm_build.py`、`src/seam_gc.py`） |
| live 运行循环 / 统计上报 / 双缓冲调度 | 无采集即无循环 | `hik-quad_gpu/src/live/stitch_cpu.cpp` 之外的 live 胶水 |
| 视频写盘（`cv::VideoWriter`） | 只写图片，避免 videoio | 旧 `tools/stitch.cpp` |

已知的抽取裁剪：`calibration.hpp` 只保留类型与函数声明（标定相关实现未打包，引擎只用其数据结构）；
GPU 引擎保留原 fused kernel 与 ROI/纹理优化，但去掉了与 live 采集环缓冲的耦合（改为 CLI 逐帧喂图）。
没有不能编译的路径；`TODO(extract)` 仅出现在注释里。

## 10. 目录结构

```text
avm_seam/
  CMakeLists.txt
  README.md
  cmake/AvmCuda.cmake
  include/avm/            # 公共头（lut/gain/stitch/dynamic_seam/config/...）
  src/                    # CPU：lut gain stitch_cpu stitch_validate dynamic_seam adaptive_feather config frame calib_io json image_io
  src/gpu/                # CUDA：gpu_stitch_engine kernels.cu gpu_dynamic_seam gpu_seam_test_hook gpu_stub_cpu
  tools/                  # avm_stitch（--static/--dynamic）、avm_bench
  tests/                  # CTest：dynamic_seam / gain / validate / config（合成场景，无需相机）
  config/                 # static-3072x768.json、dynamic-3072x768.json
  docs/                   # static.md dynamic.md calibration.md metrics.md limitations.md
```

构建产物：`avm_seam_core`（静态库）、`avm_stitch`、`avm_bench`、`avm_seam_tests`。

## 11. 许可

与 `hik-quad_gpu` 仓库一致；该仓库当前**没有** LICENSE 文件，故本目录按**内部使用**处理
（未获授权不得外发）。若仓库后续补 LICENSE，本目录随之适用。
