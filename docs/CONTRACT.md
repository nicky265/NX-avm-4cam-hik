# hik-quad_gpu 并行优化契约（Lead 维护，2026-12-03）

本文件是并行开发的唯一协调依据。工程根：`/home/a1/hik-4/hik-quad_gpu`。
参考只读：`/home/a1/hik-4/hik-quad`（**任何情况下不得修改**）。
方向原文：`/home/a1/hik-4/优化方向/01..08*.md`；总体方案：`/home/a1/hik-4/实时融合展示优化方案.md`。

## 1. 目标

在 `hik-quad_gpu` 内实现实时四目管线：采集 → 同步 → 拼接（CPU/GPU） → 无头展示 → 可观测性/可靠性，
保留既有 `hik_quad_capture` / `hik_quad_calib` / `hik_quad_stitch` 三个程序可用，保持清晰的 CMake 工程结构。

- 优化方向：**01 采集同步、02 数据处理与拼接、03 GPU、04 展示编码、05 USB 与系统、07 可观测性**。
- **06 画质与标定本轮不做**（用户明确排除）；08 只是资料索引。
- 不以“能演示”为完成标准：每个方向要有可复现基准/测试数字与文档。

## 2. 阶段与子代理

| 阶段 | 子代理 | 交付 |
| --- | --- | --- |
| P0 | lead | 复制基线、修 aarch64 SDK 路径、录制 replay 数据、本契约、基线数据 |
| P1 | `architect` | 工程骨架、冻结接口、stub 实现、`hik_quad_live` 可跑、replay 源、CMake 分层、测试框架 |
| P2 | `dir01` `dir02` `dir03` `dir04` `dir05` `dir07` | 六个方向并行实现 + 基准 + 设计文档 |
| P3 | `integrator` | 合并、全量构建、真机端到端、验收压测、结果报告 `docs/RESULTS.md` |

P1 完成、接口冻结后 P2 才启动；P2 全部交付后 P3 才启动。Lead 只做调度、评审、提交与汇总。

## 3. 写作用域（硬约束）

只允许写自己作用域内的文件；跨域改动必须先报 Lead。`docs/` 下只写自己的设计文件。

- **architect（P1）**：`CMakeLists.txt`、`cmake/*`、`apps/hik_quad_live.cpp`、`apps/app_live*`、
  `include/hikquad/live/*.hpp`、`src/live/*`（stub）、`tests/*`、`config/live.json`、`docs/ARCHITECTURE.md`。
  P1 结束后接口头文件由 Lead 冻结。
- **dir01 采集同步**：`include/hikquad/live/capture*.hpp`、`sync*.hpp`；`src/live/capture*.cpp`、`sync*.cpp`；
  `src/camera.cpp`、`src/camera_array.cpp`、`include/hikquad/camera.hpp`（采集/时间戳/生命周期相关；新增 raw grab
  必须保持旧 `grab()` 行为不变）；`tools/capture_bench.cpp`；`tests/capture_*`；`docs/DESIGN_01_CAPTURE_SYNC.md`。
- **dir02 数据处理拼接**：`include/hikquad/live/stitch*.hpp`（CPU 部分，尽量不改冻结签名）；`src/live/stitch_cpu*.cpp`；
  `src/lut.cpp`、`src/stitcher.cpp`（保持旧 API 兼容）；`tools/bench_stitch.cpp`；`tests/stitch_*`；
  `docs/DESIGN_02_STITCH.md`。
- **dir03 GPU**：`include/hikquad/live/stitch_gpu.hpp`（不改签名）；`src/live/gpu/*.cu|.cpp`；`cmake/Cuda.cmake`；
  `tools/bench_gpu.cpp`；`tests/gpu_*`；`docs/DESIGN_03_GPU.md`。**不改** CPU 实现与 `lut.cpp`。
- **dir04 展示编码**：`include/hikquad/live/display*.hpp`；`src/live/display*.cpp`；`tools/web/*`；
  `scripts/web_*`；`tools/display_probe.py`；`tests/display_*`；`docs/DESIGN_04_DISPLAY.md`。
  **不改** `apps/hik_quad_live.cpp`（需要接线时找 Lead）。
- **dir05 USB 系统**：`scripts/usb_*.sh`、`scripts/tune_usb.sh`、`docs/USB_SYSTEM.md`、`tools/usb_probe.cpp`、
  `tests/usb_*`；**不改** `config/live.json`（USB 参数建议写进 `docs/USB_SYSTEM.md`，由 Lead 合并）、
  **不改** `src/camera*.cpp`。
- **dir07 可观测性**：`include/hikquad/live/stats.hpp`；`src/live/stats*.cpp`；`tools/status_*`；
  `tests/stats_*`；`docs/DESIGN_07_OBSERVABILITY.md`；**例外**：可改 `apps/hik_quad_live.cpp` 中
  stats/status/watchdog 接线（只加/改这几处，不动 CLI、source、stitch、display 逻辑），改前在
  `docs/DESIGN_07_OBSERVABILITY.md` 记录。
- **integrator（P3）**：可改任意文件，但必须记录到 `docs/RESULTS.md` 的变更清单；不重写方向实现，只做集成修复。

公共文件（`CMakeLists.txt`、`cmake/*`、`config/live.json` 非 usb 段、`apps/hik_quad_live.cpp`）默认由 architect 持有；
P2 期间需要改动时，向 Lead 提出**精确补丁/接口需求**，由 Lead 或 owner 落地。

**P1 完成后的冻结规则（2026-12-03 18:20 生效）**
- `include/hikquad/live/*.hpp`、`docs/ARCHITECTURE.md`、`CMakeLists.txt`、`cmake/Cuda.cmake`（除 dir03 外）冻结；
  签名/结构体变更必须先报 Lead，由 Lead 决定是否放宽。
- `config/live.json` 冻结（dir05 也不改）；各方向要不同参数就新建 `config/live-<dir>.json`（只写自己文件）。
  P3 由 Lead/integrator 合并最佳参数。
- `apps/hik_quad_live.cpp` 只有 dir07 可按上条例外修改 stats/status/watchdog 接线；dir04 的 MJPEG/WebRTC
  通过已有的 `createDisplaySink`/`--display` 接线即可，不需要改 app。
- 新增 `.cpp/.cu` 由 `src/live/CMakeLists.txt`、`src/live/gpu/CMakeLists.txt`、`tools/CMakeLists.txt`、
  `tests/CMakeLists.txt` 的 glob 自动收集，不需要改顶层 CMake。
- 已知 P1 基线：fullres replay + CPU 5.4–5.9fps（stitch 85–92ms），live1440 采集+同步 20fps（e2e 0.015ms），
  sync1440 配对 40/40、skew p50 4.17 / p95 5.01ms；6/6 CTest 通过（CPU-only 构建亦 6/6）。

## 4. 冻结接口（P1 由 architect 细化签名，之后变更须 Lead 批准）

模块边界与数据流：

```
FrameSource(相机 or replay) --raw Frame--> SyncSelector --SyncedSet--> StitchEngine --BGR cv::Mat--> DisplaySink
                                                        \--> Stats（每阶段时间戳、百分位、/status、CSV）
```

必须提供：

1. `live::Frame`/复用 `hikquad::Frame`：**live 热路径保留 Bayer raw**（不早转 BGR）；带
   `camera_index, sequence, width, height, device_ts_ns/ticks, host_rx_ns, exposure_us, gain_db, complete, lost_packets`。
   raw 内存由池/ring 管理，禁止每帧 `clone/create`。
2. `live::FrameSource`：`start()/stop()/waitFrameSet(live::SyncedSet&, timeout)`；实现
   `CameraFrameSource`（4 个持久采集线程 + 设备时间戳配对，dir01）与 `ReplayFrameSource`
   （读 `data/replay/sync1440` 或四路 mp4，可循环/限速，architect 先给 stub）。
3. `live::SyncSelector`：设备时间戳滑窗映射 + 最近邻配对，输出 `skew_ms/pair_ok/stale`；dir01 实现。
4. `live::StitchEngine`：`configure(const StitchConfig&)`、`stitch(const live::FrameSet&, cv::Mat& out_bgr)`、
   `name()`；实现 `CpuStitchEngine`（dir02）、`GpuStitchEngine`（dir03，编译期可选）。CPU 是正确性基线。
5. `live::DisplaySink`：`start/push(bgr)/stop/stats`；实现 `NullSink`、`FileSink`（测试）、`MjpegSink`、
   `RtspSink`、`WebRtcSink`（dir04 至少 WebRTC/RTSP 之一 + MJPEG 兜底）。
6. `live::Stats`：线程安全记录各阶段耗时与计数，`snapshotJson()`、`openCsv()/writeCsv()`、百分位，
   `/status` HTTP 端点（dir07；可独立小 server，不依赖展示模块）。
7. `live::LiveConfig`：从 `config/live.json` 读 capture/gpu/display/stats 段；启动校验
   **配置尺寸 == 标定 intrinsics 尺寸 == LUT 源尺寸**，不一致直接报错。
8. `apps/hik_quad_live.cpp`：CLI（`--config/--source camera|replay/--display/--stitch cpu|gpu/--duration/--status-port/--verbose`）、
   SIGINT 收尾、汇总打印；只做接线，不含优化逻辑。

约束：接口头文件不得包含 MVS/CUDA 类型；CUDA 只在 `src/live/gpu` 内；`stitch.hpp` 不得暴露 `.cu` 细节。

## 5. 构建与测试

- CMake 选项：`HIK_QUAD_ENABLE_CUDA`（默认 ON，未找到 CUDA 则 WARN+OFF）、`HIK_QUAD_BUILD_TESTS`（ON）、
  `HIK_QUAD_BUILD_TOOLS`（ON）、`HIK_QUAD_CUDA_ARCH=87`。
- CUDA 编译器：`/usr/local/cuda/bin/nvcc`（不在 PATH，CMake 需显式设置或初始化 `CMAKE_CUDA_COMPILER`）。
- 目标分层建议：`hikquad_core`（旧）、`hikquad_live`（新，无 CUDA）、`hikquad_gpu`（可选 CUDA）、
  `hik_quad_live` + 既有三程序 + `tools/*` + `tests/*`（CTest）。
- 每个子代理用**自己的构建目录** `build-<agent>`，禁止删别人的 build 目录。
- 基线命令：
  `cmake -S . -B build-<agent> -DCMAKE_BUILD_TYPE=Release && cmake --build build-<agent> -j4`
- 既有三个程序必须继续能以原命令运行；`config/default.json` 保持向后兼容（见 §7）。

## 6. 硬件与 replay 规则（极重要）

- 相机是独占资源：**同一时刻只允许一个进程打开相机**。所有真机命令必须放在
  `scripts/with_cameras.sh <cmd...>` 里（flock `/tmp/hikq-cam.lock`，最多等 300s）。
- 单次真机占用默认 ≤60s；需要更久先报 Lead。1 小时级压测只由 integrator 在 P3 执行。
- 开始真机测试前先 `pgrep -af hik_quad` 确认无其他采集进程；测试后确认进程退出。
- Replay 数据（P0 已录，勿改）：
  - `data/replay/fullres/cam{0,1,2,3}/cam0.mp4`：3072×2048 BGR，120 帧/路，顺序单相机录制；
  - `data/replay/live1440/cam{0,1,2,3}.mp4`：1440×1080，200 帧，四路同时；
  - `data/replay/sync1440/frame_000..039/{cam0..3.png,meta.json}`：1440×1080，四路同时，含设备时间戳；
  - `data/replay/fullres_flat/cam{0..3}.mp4`：指向 fullres 的软链（给 stitch app 用）。
- 标定：`/home/a1/hik-4/Calibration/2026-12-3_1`（intrinsics 3072×2048，LUT 2048×512）。
- 真机权限与系统：udev 规则 `/etc/udev/rules.d/80-drivers-SDK-2bdf.rules` 已生效（设备 0666 root:plugdev）；
  `usbfs_memory_mb=2000`；`nvpmodel` 当前 15W（2 核）；`sudo -n` 可用。

## 7. 已知基线与坑（必须知道）

- 构建：MVS SDK 在 aarch64 位于 `/opt/MVS/lib/aarch64`（不是 `lib/64`）。Lead 已修
  `cmake/HikSDK.cmake`（`HIK_SDK_LIB_SUBDIR`），不得回退。
- 相机：4 路 1440×1080@20fps 可稳定采集，实测 skew 约 36ms；**4 路 3072×2048 当前不稳定**：
  dmesg 频繁 `reset SuperSpeed USB device`，帧 `transport≈5.1–5.8MB < expected 6.29MB`、`lost_packets=0`，
  单相机 3072×2048 正常。node_num 1/2/8/16、ways 1/4/8、transfer 512KB/1MB、fps 2/5 均已复现。
  初步怀疑 hub/供电/SDK 传输调度；dir05 负责定位与最佳努力修复，**不要把全部时间耗在这里**，
  要留下可复现实验脚本与结论。P2 期间 3072 replay 仍可用于性能与正确性开发。
- 当前 `config/default.json`：1440×1080，标定却是 3072×2048 —— 这是 P0 级不一致。
  architect 负责新增 `config/live.json` 默认 3072×2048@20，并在 `default.json` 修正到 3072×2048@20
  （标注：如 4 路仍不稳，运行参数可 `--width 1440 --height 1080` 降级；**不得**让标定/拼接静默错配）。
- `hik_quad_capture --serial` 会重建相机配置丢掉 defaults 的 width/exposure 等（已知小 bug，dir01 可顺手修）。
- `apps/hik_quad_stitch` 对 120 帧 3072 视频 CPU 拼接耗时 24.34s（约 203ms/帧，含解码/编码），
  只能作粗糙基线；正式数字由 `tools/bench_stitch` / `bench_gpu` 产出。
- Lead 实测 2026-12-03 18:0x，`hik_quad_stitch` 图片模式（4×3072×2048 BGR 输入，2048×512 输出）
  `stitchFrames` **117.6–124.4 ms/帧**；LUT 有效像素 49.1–49.5%；四路 weight 每像素和
  精确为 1.000000（|sum-1|>1e-4 的像素为 0）；cam0 有效 bbox x[240,1817]，cam1–3 全宽。
  dir02 以此为基线，目标去掉逐像素除法/每帧分配后显著下降。
- OpenCV 4.8 系统库、CUDA 13.2（cc 8.7, 4 SM）、GStreamer 1.24.2（webrtcbin/nvv4l2h264enc/nvvidconv/
  rtph264pay/appsrc/appsink/x264enc）、无 gst-rtsp-server 开发包、无 aiohttp/websockets、
  Node v24。无 DISPLAY/Wayland。
- 网络：当前机器可能无外网，优先本地实现；需要装包先报 Lead。

## 8. 汇报格式（每个子代理完成时）

在最终消息中给出：
1. 状态：完成/部分完成/阻塞；2. 改动文件清单；3. 构建与测试命令 + 实际输出摘要（P50/P95、PSNR、fps 等）；
4. 未完成项与原因；5. 需要 Lead 协调的接口/合并点。禁止编造数字。

## 9. 纪律

- 不改 `hik-quad`；不 `git commit`（Lead 统一提交）；不覆盖别人文件；不改冻结接口。
- 不用 `rm -rf` 清理非自己目录；不杀别人的进程。
- 遇到接口缺口：先按契约最小改动 stub，再报 Lead。
- 时间用绝对时间（如 2026-12-03 18:05）。
