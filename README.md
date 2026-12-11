# hik-quad

4 路 HIKROBOT USB3 相机的标定与视频拼接。纯 CMake，依赖 OpenCV 4 和 HIK MVS SDK。

## 构建

```bash
sudo apt install build-essential cmake libopencv-dev
# MVS SDK 默认安装到 /opt/MVS，可用 -DHIK_SDK_ROOT=... 覆盖

cmake --preset default      # Release + CUDA，构建目录固定为 build/
cmake --build --preset default -j
ctest --preset default      # 可选：跑不依赖相机的 CTest 套件
```

预设（`CMakePresets.json`）：

| 预设 | 目录 | 说明 |
| --- | --- | --- |
| `default` | `build/` | Release + CUDA，测试与工具全开（默认） |
| `cpu` | `build-cpu/` | Release，`HIK_QUAD_ENABLE_CUDA=OFF` |
| `debug` | `build-debug/` | Debug，CPU only |

不用预设时等价于：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

生成四个程序：`build/hik_quad_capture`、`build/hik_quad_calib`、
`build/hik_quad_stitch`、`build/hik_quad_live`。CUDA 缺失时 `Cuda.cmake`
自动降级为 CPU 构建，不会中断配置。构建产物、`data/`、`output/` 均不进仓库。

## 标定（只需一次）

准备 **8×11 内角点、100 mm 方格**的棋盘格。四路相机按 `config/default.json` 中
`cameras` 的顺序（顺时针）固定好序列号，然后同时拍摄约 20 个视角：

```bash
# 每 1 秒拍一组，移动棋盘后再拍下一组
./build/hik_quad_capture --frames 20 --interval 1 --out data/calib_images

./build/hik_quad_calib --input data/calib_images --output data/calib
```

标定结果在 `data/calib/camera_0..3/`，每个相机包含 `intrinsics.yml`、
`extrinsics.yml`、`lut.bin`、`weight.bin`。

## 启动拼接

### 视频拼接（4 路视频 → 1 路全景视频）

```bash
# 1) 录制四路同步视频，输出 cam0.mp4 ... cam3.mp4
./build/hik_quad_capture --video --frames 200 --fps 20 --out data/videos

# 2) 启动拼接
./build/hik_quad_stitch --calib data/calib --input data/videos --out output/panorama.mp4
```

### 单帧拼接（4 张图片 → 1 张全景图）

```bash
./build/hik_quad_stitch --calib data/calib --input data/frames --out output/panorama.jpg
```

### 输入输出规则

- 输入目录中每路相机一个文件，命名为 `cam0.*`、`cam1.*`、`cam2.*`、`cam3.*`；
  也接受 `camera_0.*`、`cam_0.*` 和 `0.*`。
- 图片支持 png/jpg/bmp/tif，视频支持 mp4/avi/mkv/mov。
- 输出类型由 `--out` 后缀决定：`.jpg`/`.png` 处理单帧，`.mp4`/`.avi` 逐帧处理整段视频。
- 四路输入的顺序必须与标定时的相机顺序一致；需要覆盖视频帧率时加 `--fps 20`。
- 配置文件和命令行中的相对路径都相对当前工作目录解析。

常用参数见 `./build/hik_quad_stitch --help`。

## 全局主从自动曝光（AE）

`hik_quad_live` 的 AE 默认是**启动定一次、之后锁死**（`mode: "oneshot"`）：
以 cam0 为主相机测 1/8 下采样灰度的 `p50` 与高光占比，PI 调曝光（100 µs 步长，
2000–25000 µs），曝光顶到 25 ms 后把剩余 EV **全部转给增益**（0.1 dB 步长，
0–23.5 dB；硬件实测 >23.694 dB 会被读回夹掉，26 dB 请求不可用）。收敛（进入
±5% 死区）或顶到硬件上限时**立即锁定**，打印
`AE: locked expo=…us gain=…dB p50=… sat=…`，之后不再下发任何曝光/增益；AE 线程
只保留监控日志与 CSV。同一组参数下发四路并逐路读回校验，四路相对亮度差仍由
`gain.json` 负责。

为什么默认 oneshot：运动时改曝光会让道缝亮度台阶在时间上跳变，人眼看到闪烁；
锁死保证整段视频的接缝亮度稳定。25 ms 上限是**拖影**定的（机架 25°/s 时
≈5.4 px，90 ms ≈19 px），不是灵敏度定的；本房间偏暗时 AE 会自然停在
25 ms / 23.5 dB 的"上顶"稳态（p50≈70，到不了 90），这是期望行为，不是未收敛。

`mode: "continuous"` 保留旧的持续调节行为（调试用）；`master_slave` 接受为
continuous 的别名。`motion_aware` 只对 continuous 有意义，默认 `false`；
oneshot 下即使打开也会被忽略（Warn 一次），因为锁定后参数不再随运动变化。

可选重锁触发（默认关 = 锁死到底）：
`rerun_on_sustained_saturation{enabled:false, frac:0.05, seconds:5, max_reruns:3}`
—— 锁定后只有饱和像素占比持续 >5% 达 5 s（例如有人把灯全打开）才允许重跑一次
AE，最多 3 次，防止来回抖。

配置写在 `config/*.json` 的根节点 `auto_exposure{}`（也可放在 `camera{}`）：

| 键 | 默认 | 说明 |
| --- | --- | --- |
| `enabled` | `false` | 关闭时不建 AE 线程、不写任何相机参数，行为与旧版本一致 |
| `mode` / `master_index` | `oneshot` / `0` | oneshot 启动收敛后锁死；continuous 持续调节；主相机索引 |
| `target_luma` | `90` | 目标 p50（0–255） |
| `exposure_min_us` / `exposure_max_us` | `2000` / `25000` | 曝光范围（25 ms @25°/s ≈5.4 px 拖影） |
| `gain_min_db` / `gain_max_db` | `0` / `23.5` | 增益范围（>23.694 dB 被硬件夹掉） |
| `update_interval_ms` | `1500` | 调整周期 |
| `kp` / `ki` | `0.35` / `0.05` | PI 参数（对数误差） |
| `max_step_ev` | `0.5` | 单步 EV 上限 |
| `saturation_limit` | `0.09` | 高光占比上限；实测削顶前沿，若要求 ≤0.5% 则 `target_luma≈18` |
| `sleep_band` / `wake_band` / `sleep_updates` | `0.05` / `0.15` / `3` | 收敛死区/唤醒滞回（continuous） |
| `downsample` | `8` | 亮度统计下采样倍数 |
| `per_camera_offset_db` | `[0,0,0,0]` | 每路相对主相机的 dB 偏置（默认全 0） |
| `motion_aware.enabled` | `false` | 仅 continuous 生效；运动时压曝光到 `exposure_max_us_motion` |
| `motion_aware.exposure_max_us_motion` | `15000` | continuous 运动时曝光上限 |
| `motion_aware.recover_frames` | `20` | 停止运动后恢复所需帧数（10 fps ⇒ 2 tick） |
| `motion_aware.motion_threshold` | `3.0` | 与 `stitch.adaptive_feather` 同一标量同一阈值 |
| `rerun_on_sustained_saturation.*` | `enabled:false` | 可选重锁：`frac` 0.05、`seconds` 5、`max_reruns` 3 |
| `csv_path` | 空 | 可选，每 tick 写一行 CSV（锁定后仍写监控行） |

开箱配置：`config/live-avm-ae-3072x768.json`（AE 开、`mode=oneshot`、
`motion_aware.enabled=false`、mjpeg 8092、10 fps、`saturation_limit=0.09`）；
设计与调参见 [docs/AUTO-EXPOSURE.md](docs/AUTO-EXPOSURE.md)，2026-12-10 的
oneshot 实测（锁定时刻、锁后 p50 波动、四路亮度差冻结）见该文档 v3 章节。

## 工程结构

每个目录自带一个 `CMakeLists.txt`，顶层只做选项、依赖发现和 `add_subdirectory`：

```
hik-quad_gpu/
├── CMakeLists.txt          # project()、选项、find_package、子目录
├── CMakePresets.json       # default / cpu / debug 三套预设
├── cmake/
│   ├── HikSDK.cmake        # MVS SDK 定位 + hik_quad_configure_rpath()
│   ├── Cuda.cmake          # CUDA 探测，失败自动降级 CPU
│   └── ProjectWarnings.cmake
├── include/hikquad/        # 公共头文件
│   └── live/               # 实时管线冻结接口（纯 C++）
├── src/
│   ├── CMakeLists.txt      # hikquad_core（相机/标定/LUT/拼接）
│   └── live/
│       ├── CMakeLists.txt  # hikquad_live（glob *.cpp）
│       └── gpu/            # hikquad_gpu（仅 CUDA=ON）
├── apps/                   # hik_quad_capture / calib / stitch / live
├── tests/                  # CTest：test_*.cpp → 一个可执行 + 一个用例
├── tools/                  # 开发工具：*.cpp → 一个可执行；*.py 脚本
├── config/                 # 标定与实时管线 JSON
├── scripts/                # USB/长测/验收 shell 与 python
├── docs/                   # 设计、结果、契约文档
├── avm_seam/               # 独立打包的 AVM 缝引擎（自带 CMake，构建方式见其 README）
├── data/、output/          # 运行数据（gitignore）
└── build/、build-*/        # 构建产物（gitignore）
```

| 路径 | 内容 |
| --- | --- |
| `include/hikquad/` | 公共头文件：相机、标定、LUT、拼接、配置、日志、媒体文件命名 |
| `src/camera*.cpp` | MVS SDK 封装：设备枚举、参数下发、同步抓帧 |
| `src/calibration*.cpp`、`src/lut.cpp` | 棋盘格标定、外参估计、柱面 LUT 与权重生成 |
| `src/stitcher.cpp` | 按 LUT 重映射并做加权融合 |
| `src/config.cpp`、`src/cli.cpp` | JSON 配置与命令行解析 |
| `src/live/` | 采集/同步/拼接/展示/统计的实时管线实现 |
| `src/live/gpu/` | CUDA 拼接与动态缝求解（`HIK_QUAD_ENABLE_CUDA=ON` 时） |
| `apps/` | 四个可执行程序及共享入口工具 |
| `tests/` | 不依赖相机的 CTest 用例，工作目录固定为源码根 |
| `tools/` | 基准、探针、LUT 生成等开发工具 |
| `docs/` | 架构、设计、验收与结果文档 |
