# hik-quad_gpu P1 架构与接口冻结说明

- 作者：architect（P1）
- 日期：2026-12-03
- 状态：P1 骨架完成，接口冻结候选；P2 六个方向在此骨架上并行实现
- 唯一协调契约：`docs/CONTRACT.md`（本文不替代契约；冲突以契约为准）

## 1. 范围

P1 只做“地基”，不做方向性优化：

- 分层 CMake（旧 `hikquad_core` / 新 `hikquad_live` / 可选 `hikquad_gpu`）；
- 冻结的纯 C++ 接口（`include/hikquad/live/*.hpp`，不出现 MVS/CUDA 类型）；
- 可运行的 `hik_quad_live`：采集/回放 → 同步 → 拼接 → 展示，带 Stats 接线；
- replay 源（four-mp4 与 sync1440 两种）、CPU 拼接基线、Null/File 展示、GPU/WebRTC 等明确报错的 stub；
- CTest 测试（不依赖相机）；
- `config/live.json`，并修正 `config/default.json` 的 3072×2048@20 P0 失配。

**不做**：CUDA kernel、WebRTC/RTSP server、LUT v2、多线程采集、任何逐像素优化。这些在 P2 由对应方向替换 stub。

## 2. 目录树（P1 之后）

```
hik-quad_gpu/
├── CMakeLists.txt                  # 顶层：选项、hikquad_core、legacy apps、hik_quad_live
├── cmake/
│   ├── Cuda.cmake                  # 新增：CUDA 探测、nvcc 路径、arch=87、CUDA::cudart
│   └── HikSDK.cmake                # 未改（aarch64 lib 选择保持 P0 修复）
├── apps/
│   ├── hik_quad_capture.cpp        # 旧程序，未改
│   ├── hik_quad_calib.cpp          # 旧程序，未改
│   ├── hik_quad_stitch.cpp         # 旧程序，未改
│   └── hik_quad_live.cpp           # 新增：实时管线接线 CLI
├── config/
│   ├── default.json                # 改为 3072×2048@20（旧三程序共用）
│   └── live.json                   # 新增：live 管线配置
├── include/hikquad/
│   ├── *.hpp                       # 旧 core 头，未改
│   └── live/                       # 冻结接口（纯 C++）
│       ├── frame.hpp               # Frame / FrameBuffer / FramePool / SyncedSet
│       ├── frame_source.hpp        # FrameSource / ReplayFrameSource / CameraFrameSource
│       ├── sync.hpp                # SyncSelector
│       ├── stitch.hpp              # StitchEngine / CpuStitchEngine
│       ├── stitch_gpu.hpp          # GpuStitchEngine 工厂（P1 stub）
│       ├── display.hpp             # DisplaySink 及 5 个实现声明
│       ├── stats.hpp               # Stats：百分位 / JSON / CSV / watchdog
│       └── config.hpp              # LiveConfig 与启动校验
├── src/
│   ├── *.cpp                       # 旧 core 实现，未改
│   └── live/
│       ├── CMakeLists.txt          # glob *.cpp，新增 .cpp 无需改 CMake
│       ├── frame.cpp
│       ├── replay_source.cpp
│       ├── camera_source.cpp
│       ├── sync_selector.cpp
│       ├── stitch_cpu.cpp
│       ├── display.cpp
│       ├── stats.cpp
│       ├── config.cpp
│       ├── stitch_gpu_stub_cpu.cpp # CUDA OFF 时的 GPU 工厂定义
│       └── gpu/
│           ├── CMakeLists.txt      # hikquad_gpu（仅 CUDA ON）
│           └── stitch_gpu_stub.cpp # CUDA ON 时的 GPU 工厂定义
├── tests/                          # CTest，6 个测试
│   ├── test_common.hpp
│   ├── test_upstream_compat.cpp
│   ├── test_live_config.cpp
│   ├── test_replay_source.cpp
│   ├── test_sync_selector.cpp
│   ├── test_stitch_cpu.cpp
│   └── test_stats.cpp
├── tools/CMakeLists.txt            # glob tools/*.cpp（P1 无工具）
└── docs/ARCHITECTURE.md            # 本文
```

## 3. 构建目标与依赖图

```
hikquad_core (STATIC, 旧) ── OpenCV / MVS MvCameraControl / Threads
        ▲
        │ PUBLIC
hikquad_live (STATIC, 纯 C++)          hikquad_gpu (STATIC, 仅 CUDA ON)
        ▲                                   ▲  OpenCV / hikquad_core / CUDA::cudart
        │                                   │
        ├──────── hik_quad_live ────────────┤（仅当目标存在）
        ├──────── tests/test_* ─────────────┤
        ├──────── tools/* ──────────────────┘
        │
hik_quad_capture / hik_quad_calib / hik_quad_stitch   （只链 hikquad_core，行为不变）
```

- `hikquad_live` **不**链接 CUDA；CUDA 只出现在 `hikquad_gpu` 与最终可执行文件/测试上。
- 顶层选项：`HIK_QUAD_ENABLE_CUDA`（默认 ON；找不到 nvcc/CUDA 则 WARN 并强制 OFF）、
  `HIK_QUAD_BUILD_TESTS`（ON）、`HIK_QUAD_BUILD_TOOLS`（ON）、`HIK_QUAD_CUDA_ARCH`（默认 87）。
- CUDA 编译器固定为 `/usr/local/cuda/bin/nvcc`（不在 PATH），`CMAKE_CUDA_ARCHITECTURES=87`。
- `src/live/CMakeLists.txt`、`src/live/gpu/CMakeLists.txt`、`tools/CMakeLists.txt`、`tests/CMakeLists.txt`
  全部使用 `file(GLOB ... CONFIGURE_DEPENDS)`：P2 新增 `src/live/*.cpp`、`src/live/gpu/*.cu`、
  `tools/*.cpp`、`tests/test_*.cpp` 不需要修改任何 CMake。

## 4. 数据流、线程与时间戳

```
FrameSource(相机 or replay)
   │  每个 SyncedSet：4 个 live::Frame（raw 保留 Bayer/BGR 原始布局，零拷贝引用 FramePool）
   ▼
SyncSelector::select(SyncedSet&)     ← device_ts_ns（优先）或 host_rx_ns
   │  设置 target_ns / skew_ms / pair_ok / stale / drop_reason
   ▼
StitchEngine::stitch(set, out_bgr)   ← CPU: demosaic + remap + blend 写入调用方预分配 Mat
   │  out_bgr 恒为 2048×512 CV_8UC3
   ▼
DisplaySink::push(out_bgr)           ← 非阻塞、深度 1、旧帧丢弃
   │
   └── Stats::recordFrame(FrameRecord) 每帧记录各阶段时间戳
```

- 全部 `FrameRecord` 时间戳与 `Frame::host_rx_ns` 使用 `CLOCK_MONOTONIC_RAW` 纳秒；
  `host_time_ns` 为 `CLOCK_REALTIME`（仅用于展示/日志）。
- `capture_ns` = 本组最新的 host 接收时间；`capture_age_ms = sync_ns - capture_ns`；
  `end_to_end_ms = display_end_ns - capture_ns`。
- 线程模型（P1）：`waitFrameSet` 阻塞调用；FileSink 内部 1 条写线程；其余同步执行。
  没有采集线程池（dir01）、没有 GPU 流（dir03）、没有 HTTP 线程（dir07）。
- 帧池所有权：`Frame.buffer` 是 `shared_ptr<FrameBuffer>`，`Frame.raw` 是它的 `cv::Mat` 视图；
  `FramePool::acquire()` 只在 `use_count()==1` 时返回槽位，永不在热路径 `clone`/`create`。
  下游必须保持 `Frame`（或 `buffer`）存活直到用完 `raw`。

## 5. 冻结接口

命名空间 `hikquad::live`。所有头文件仅依赖 C++17 标准库与 OpenCV core/imgproc，**不得**包含
`MvCameraControl.h` 或 CUDA 头。错误约定：构造/`start` 抛 `std::runtime_error`；
`configure`/`stitch`/`push` 返回 `bool` 并填 `std::string* error`，不抛异常。

### 5.1 Frame / FramePool（`frame.hpp`）

```cpp
enum class PixelFormat { Unknown, BayerRG8, BayerGR8, BayerGB8, BayerBG8, Mono8, BGR8, RGB8 };

struct FrameBuffer { cv::Mat image; int width; int height; };
class FramePool {
  FramePool(int width, int height, int cv_type, std::size_t slot_count);
  std::shared_ptr<FrameBuffer> acquire();  // 满时返回 nullptr
};

struct Frame {
  int camera_index; std::string serial; std::uint64_t sequence;
  std::uint32_t width, height; PixelFormat format;
  cv::Mat raw;                            // 原生布局，不转 BGR
  std::shared_ptr<FrameBuffer> buffer;
  std::int64_t device_ts_ns = -1;          // <0 表示无设备时间戳
  std::uint64_t device_ts_ticks; double device_tick_hz;
  std::int64_t host_rx_ns, host_time_ns;
  double exposure_us, gain_db;
  bool complete; std::uint32_t lost_packets;
  std::size_t transport_size, expected_size;
  bool empty() const; std::int64_t exposureMidNs() const;
};

struct SyncedSet { std::uint64_t index; std::vector<Frame> frames; std::int64_t target_ns;
                   double skew_ms; bool pair_ok, stale; std::string drop_reason; };
```

### 5.2 FrameSource（`frame_source.hpp`）

```cpp
class FrameSource {
  virtual void start(const FrameSourceConfig&) = 0;
  virtual void stop() = 0;
  virtual bool waitFrameSet(SyncedSet&, std::chrono::milliseconds timeout) = 0; // latest-wins
  virtual bool running() const = 0;
  virtual bool exhausted() const;              // replay 读完且 loop=false 时为 true
  virtual std::string name() const = 0;
  virtual int cameraCount() const = 0;
  virtual cv::Size frameSize() const = 0;
};
```

- `ReplaySourceOptions{dir, mode(Auto|SyncedFrames|Videos), loop=true, realtime=true, fps=20,
  device_tick_hz=1e9}`；`ReplayFrameSource` 自动识别 `frame_*/meta.json` 与四路
  `camN.mp4`/`camN/cam0.mp4`/`camera_N/cam0.mp4`。
- `CameraFrameSource(const CameraLiveConfig&)`：P1 是 `hikquad::CameraArray::captureOnce()` 的薄封装
  （单次 4 路阻塞抓取），保留 `keep_raw=true`，直接把 Bayer raw 填入 `Frame.raw`。
  **dir01 替换点**：`src/live/camera_source.cpp` + `include/hikquad/live/frame_source.hpp` 的实现细节；
  接口保持不变（4 个持久采集线程、设备时间戳配对在内部完成）。
- `waitFrameSet` 的 timeout 是“等到下一组的最大时间”，不是帧间隔；`--realtime 0` 时 replay 不 sleep。

### 5.3 SyncSelector（`sync.hpp`）

```cpp
struct SyncConfig { int camera_count=4; double max_skew_ms=50; double max_age_ms=500;
                    bool require_complete=true; bool use_device_timestamps=true;
                    bool exposure_midpoint=true; };
class SyncSelector { bool select(SyncedSet&); const SyncConfig& config() const; ... };
```

P1 算法：校验数量/序号/非空/complete/几何；若四路都有 `device_ts_ns>=0` 则用设备时间戳，
否则用 `host_rx_ns`；可选加曝光中点；`target_ns = (min+max)/2`；`skew_ms=(max-min)/1e6`；
`skew>max_skew_ms` 或 `now-host_rx>max_age_ms` 则 `pair_ok=false` 并设置 `drop_reason`。
**dir01 替换点**：`src/live/sync_selector.cpp`（滑窗、跨相机时钟映射、最近邻配对）；`SyncConfig` 可扩展字段。

### 5.4 StitchEngine（`stitch.hpp` / `stitch_gpu.hpp`）

```cpp
struct StitchConfig { int camera_count=4; int source_width, source_height;
                      int out_width=2048, out_height=512;
                      std::string calibration_dir, lut_dir;
                      bool require_normalized_weights=false; };
class StitchEngine {
  virtual std::string name() const = 0;
  virtual bool available() const = 0;
  virtual bool configure(const StitchConfig&, std::string* error) = 0;
  virtual bool stitch(const SyncedSet&, cv::Mat& out_bgr, std::string* error) = 0;
};
```

- `CpuStitchEngine`：启动时读 `camera_i/intrinsics.yml`、`lut.bin`，缺 `weight.bin` 时用
  `mapx>=0` 生成二值 weight（与旧 `apps/hik_quad_stitch.cpp` 的 `weightFromLut` 一致）；
  预分配 `accum CV_32FC3`/`weight_sum CV_32F`/`warped`/`warped_f`/`weighted_f`；
  每帧对 `Frame.raw` 做 Bayer demosaic（`cvtColor`）或直接使用 BGR，`remap`+加权累加，
  最后一次除法写入调用方 `out_bgr`。`configure` 后 `stitch` 不再分配图像。
- `GpuStitchEngine`：`gpuStitchAvailable()`、`gpuStitchUnavailableReason()`、
  `createGpuStitchEngine(const GpuStitchConfig&)`。P1 在 CUDA ON/OFF 两种构建下都返回
  `nullptr` + 明确错误，`hik_quad_live --stitch gpu` 在打开相机前就失败并退出码 1。
  **dir03 替换点**：只改 `src/live/gpu/*.cu|*.cpp`（以及可加 `include/hikquad/live/stitch_gpu.hpp` 内部实现细节）；
  `cmake/Cuda.cmake` 也归 dir03。不要改 CPU 实现与 `lut.cpp`。
- **dir02 替换点**：`src/live/stitch_cpu*.cpp`、`include/hikquad/live/stitch.hpp`（CPU 部分）、
  `src/stitcher.cpp`/`src/lut.cpp`（保持旧 API 兼容）。

### 5.5 DisplaySink（`display.hpp`）

```cpp
class DisplaySink {
  virtual std::string name() const = 0;
  virtual bool start(const DisplaySinkConfig&, std::string* error) = 0;
  virtual bool push(const cv::Mat& bgr, bool* dropped, std::string* error) = 0; // 非阻塞
  virtual void stop() = 0;
  virtual DisplaySinkStats stats() const = 0;
};
std::unique_ptr<DisplaySink> createDisplaySink(const std::string& backend, std::string* error);
```

- P1 可用：`NullSink`（计数）、`FileSink`（后台 1 线程、队列深度 1、旧帧丢弃；mp4v 或图片序列）。
- 声明但不可用：`MjpegSink`/`RtspSink`/`WebRtcSink`，`start()` 返回
  `"... is not implemented in P1; dir04 owns src/live/display_<backend>.cpp"`。
- `push` 语义：调用方传入的 `cv::Mat` 在下一次 `push` 前可能被复用；实现若需要异步写，
  必须自己持有数据（FileSink 在入队时 clone 一份 2048×512×3 ≈ 3 MB）。
  **dir04 替换点**：`include/hikquad/live/display*.hpp`、`src/live/display*.cpp`、`tools/web/*`、
  `scripts/web_*`；`apps/hik_quad_live.cpp` 归 architect，需要新接线找 Lead。

### 5.6 Stats（`stats.hpp`）

```cpp
void recordFrame(const FrameRecord&);   // 每帧一次；线程安全
void recordTimeout(); void recordPairFailed(); void recordCameraFrame(int camera);
StatsSnapshot snapshot() const; std::string snapshotJson() const;
bool openCsv(const std::string&, std::string* error); void closeCsv();
bool startStatusServer(int port, std::string* error);  // P1: false + "dir07"
void setWatchdogCallback(std::function<void(const std::string&)>);
void setRestartCallback(std::function<void()>); void reportWatchdog(const std::string&);
```

- `FrameRecord` 字段与管线接线点一一对应：`capture_ns`（采集完成）、`sync_ns`（配对完成）、
  `stitch_begin_ns`/`stitch_end_ns`（H2D 在 GPU 引擎内部，P2 由 dir03/dir07 扩展）、
  `display_begin_ns`/`display_end_ns`（入队/完成）。Pipeline 已有 `onWatchdog`/`restart` 回调接线。
- **dir07 替换点**：`src/live/stats*.cpp`、`include/hikquad/live/stats.hpp`、`tools/status_*`；
  `/status` HTTP、百分位窗口策略、CSV 轮转在内部实现，不改 pipeline 结构。

### 5.7 LiveConfig 与启动校验（`config.hpp`）

`LiveConfig{ source, camera_count, calibration_dir, lut_dir, out_width, out_height, stitch_backend,
camera(CameraLiveConfig), replay(ReplaySourceOptions), gpu(GpuLiveConfig), display(DisplaySinkConfig),
stats(Stats::Config) }`。`config/live.json` 支持 `camera`（也可写 `capture` 作为别名）与
`stitch{out_width,out_height,backend}`。

`validateLiveConfig()` 在启动时硬校验：

1. `camera_i/intrinsics.yml` 的 `image_width/image_height` == `config.camera.width/height`
   （不一致报 `"... size mismatch ..."`，绝不静默降级）；
2. 每路 `lut.bin` 是 `CV_32FC2` 且尺寸 == `out_width×out_height`；
3. map 坐标有限且落在源图范围内；
4. 有 `weight.bin` 时其尺寸 == LUT 尺寸。

`--stitch none` 是 P1 的诊断模式（用于 live1440 这类与标定不匹配的录制）：
跳过上述标定校验，只验证源可读与同步，不产生全景。

### 5.8 `apps/hik_quad_live` CLI

```
--config <path>          --source camera|replay      --replay-dir <dir>
--replay-mode auto|synced|videos                     --realtime 0|1 --loop 0|1
--stitch cpu|gpu|none    --display none|file|mjpeg|rtsp|webrtc
--duration <s> --out <path> --status-port <port> --stats-csv <path>
--calib <dir> --lut-dir <dir> --verbose --help
```

`--stitch none` 要求 `--display none`。SIGINT/SIGTERM 置原子停止标志后正常收尾并打印汇总。
汇总包含 fps、每阶段 p50/p95/p99、`skew_ms`、`camera_frames`、`stats_json`。

## 6. 配置

`config/live.json`（默认值）：

```json
{
  "source": "camera",
  "calibration_dir": "../Calibration/2026-12-3_1",
  "camera": { "width": 3072, "height": 2048, "fps": 20.0, "device_tick_hz": 1000000000.0 },
  "replay": { "dir": "data/replay/live1440", "realtime": true },
  "stitch": { "backend": "cpu", "out_width": 2048, "out_height": 512 },
  "display": { "backend": "none" },
  "stats": { "window": 300 }
}
```

相对路径按进程工作目录解析；从仓库根运行示例：`./build-architect/hik_quad_live`。
`config/default.json` 已改为 `defaults.width=3072 / height=2048 / frame_rate=20.0`；
旧三程序仍可用 `--width 1440 --height 1080` 显式降级（配 1440 标定另行处理，P1 不提供）。

## 7. 构建与运行

```bash
cd /home/a1/hik-4/hik-quad_gpu

# 默认 CUDA ON（nvcc 在 /usr/local/cuda/bin）
cmake -S . -B build-architect -DCMAKE_BUILD_TYPE=Release \
      -DHIK_QUAD_BUILD_TESTS=ON -DHIK_QUAD_BUILD_TOOLS=ON
cmake --build build-architect -j4
ctest --test-dir build-architect --output-on-failure

# CPU-only 构建也验证通过
cmake -S . -B build-architect-cpu -DCMAKE_BUILD_TYPE=Release -DHIK_QUAD_ENABLE_CUDA=OFF
cmake --build build-architect-cpu -j4

# replay 端到端（文件输出，真实时间约 5 s）
./build-architect/hik_quad_live --config config/live.json \
  --source replay --replay-dir data/replay/fullres \
  --stitch cpu --display file --duration 5 --out /tmp/p1_pano.mp4

# 无标定的采集/同步吞吐（live1440）
./build-architect/hik_quad_live --config config/live.json \
  --source replay --replay-dir data/replay/live1440 \
  --stitch none --display none --realtime 0 --loop 0 --duration 0

# 真机（独占，必须包在 flock 脚本里；P1 未跑）
scripts/with_cameras.sh ./build-architect/hik_quad_live --source camera --duration 10 --display none
```

## 8. P1 基线（实测，2026-12-03，Jetson Orin / Release / build-architect）

环境：15W 模式、OpenCV 4.8 系统库、CUDA 13.2。所有数字来自实际运行；`p50/p95` 为 Stats 窗口百分位。

| 场景 | 命令要点 | 帧数/时长 | fps | 关键耗时 p50/p95 | 峰值 RSS |
| --- | --- | --- | --- | --- | --- |
| A. fullres replay + CPU + file | 3072×2048→2048×512，realtime | 28 / 5.17 s | 5.42 | stitch 91.5/105.5 ms；display 0.48/0.52；e2e 92.0/110.4 | 749 MiB |
| A'（同场景另一次） | 同上 | 29 / 5.12 s | 5.66 | stitch 85.3/99.3 ms；display 0.46/0.50；e2e 85.7/99.8 | 768 MiB |
| B. fullres throughput | realtime=0，display=none，120 帧 | 120 / 20.48 s | 5.86 | stitch 84.5/90.3 ms | 739 MiB |
| C. live1440 采集+同步 | stitch=none，realtime | 101 / 5.05 s | 20.02 | capture_age 0.003；e2e 0.015/0.018 | 180 MiB |
| D. live1440 吞吐 | stitch=none，realtime=0，200 帧 | 200 / 4.24 s | 47.22 | 解码主导 | 180 MiB |
| E. sync1440 配对 | 40 组 meta.json，设备时间戳 | 40 / 5.94 s | 6.73 | skew p50 4.167 / p95 5.007 ms；40/40 pair_ok | 79 MiB |

说明（避免误读）：

- A/B 的输入是 **BGR 的 mp4 回放**，不含相机 Bayer→BGR 的 demosaic 成本；真机 CPU 路径会更慢。
  A/B 的每帧总时间 ≈ 拼接 85–92 ms + 四路 3072 解码 ≈ 80 ms，所以 5–6 fps 是回放解码与 CPU 拼接共同瓶颈。
- C/D 用 `--stitch none`，`stitch_ms/display_ms` 恒为 0；`end_to_end_ms` 只含同步与记录开销。
- E 的 5.9 s 是 40 组 PNG（libpng）解码耗时，不是实时能力；skew 由 `device_timestamp_ticks` 计算，
  若改用 host 到达时间会看到约 37 ms（USB 完成时间），这正是优先设备时间戳的原因。
- 视频回放（四路 mp4）没有设备时间戳，四帧共享同一 `host_rx_ns`，故 `skew_ms` 恒为 0；
  需要真实 skew 的测试请用 `data/replay/sync1440`。
- 上表 CPU 拼接 84–92 ms 与 Lead 记录的旧 `stitchFrames` 117.6–124.4 ms 同输入对比，P1 的可复用缓冲
  已带来约 20–30% 下降，但距离 20 fps（50 ms/帧）仍有明显差距，属于 dir02/dir03 的目标。
- 输出文件 `/tmp/p1_pano.mp4`：28 帧、2048×512、mp4v，首帧均值 26.4（非全黑）。

CTest：`6/6 passed`（CUDA ON 与 CPU-only 两种构建均通过，总耗时约 7.6–7.7 s）。

## 9. 测试

| 测试 | 覆盖 |
| --- | --- |
| `test_upstream_compat` | live 头文件不引入 MVS/CUDA；Frame 可拷贝、默认配置 3072/2048/2048/512 |
| `test_live_config` | `config/live.json` 加载与真实标定校验；`config/default.json` 已是 3072×2048@20；错误尺寸必须报错 |
| `test_replay_source` | sync1440 40 组 PNG+meta；fullres 四路 mp4 3072×2048；循环/耗尽语义 |
| `test_sync_selector` | 真实 meta 配对与 device skew；+100 ms 必须拒绝；缺相机必须拒绝 |
| `test_stitch_cpu` | 4 张 fullres → 2048×512 非全黑；二次调用确定性；错误几何返回 false |
| `test_stats` | 计数/百分位/JSON/CSV/watchdog；/status 在 P1 明确不可用 |

测试不打开相机、不需要 CUDA；工作目录固定为仓库根（`HIK_QUAD_SOURCE_DIR` 宏）。

## 10. 给 6 个方向子代理：接口冻结与可替换点

接口头文件已冻结为 P1 签名；**新增字段**可以（向后兼容默认值），**改签名/语义**须 Lead 批准。
每个头文件顶部已写 `P2 extension owners:` 注释。

| 方向 | 只改这些文件 | 接口/语义约束 |
| --- | --- | --- |
| dir01 采集同步 | `src/live/camera_source.cpp`、`src/live/replay_source.cpp`、`src/live/sync_selector.cpp`、`include/hikquad/live/frame_source.hpp`、`include/hikquad/live/sync.hpp`（实现细节）、`src/camera*.cpp` | `FrameSource::waitFrameSet` 的 latest-wins/timeout 语义不变；`Frame` 字段可加；`SyncSelector::select(SyncedSet&)` 不变 |
| dir02 CPU 拼接 | `src/live/stitch_cpu*.cpp`、`include/hikquad/live/stitch.hpp`（CPU）、`src/lut.cpp`、`src/stitcher.cpp` | `StitchEngine::stitch` 写调用方 `out_bgr`、不抛异常；保持旧 `stitchFrames` API 兼容 |
| dir03 GPU | `src/live/gpu/*.cu|*.cpp`、`include/hikquad/live/stitch_gpu.hpp`、`cmake/Cuda.cmake` | 只实现 `createGpuStitchEngine`/`available`/`unavailableReason`；不得改 CPU 与 `lut.cpp`；CMake 只改 `src/live/gpu/CMakeLists.txt` 可 glob |
| dir04 展示 | `src/live/display*.cpp`、`include/hikquad/live/display*.hpp`、`tools/web/*`、`scripts/web_*` | `push` 必须非阻塞、深度 1、旧帧丢弃并回填 `dropped`；`apps/hik_quad_live.cpp` 不归 dir04，需接线找 Lead |
| dir05 USB/系统 | `scripts/*.sh`、`config/live.json` 的 `usb` 段、`tools/usb_probe.cpp`、`tests/usb_*` | 不改 `src/camera*.cpp`（先经配置下发）；不改其他配置段 |
| dir07 可观测性 | `src/live/stats*.cpp`、`include/hikquad/live/stats.hpp`、`tools/status_*`、`tests/stats_*` | `Stats` 方法与 `FrameRecord` 时间戳点不变；`/status` 在内部实现，不改 pipeline |
| integrator P3 | 任意，但记录到 `docs/RESULTS.md` | 只做集成修复，不重写方向实现 |

新增源文件规则：`src/live/*.cpp`、`src/live/gpu/*.cu|*.cpp`、`tools/*.cpp`、`tests/test_*.cpp`
直接放入即可（`CONFIGURE_DEPENDS` 自动收集）。`src/live/gpu/` 仅 CUDA ON 时参与构建。

## 11. 已知限制与未决问题

1. **真机路径未验证**：P1 遵守“不跑长时间真机”，`CameraFrameSource` 只编译通过；
   4×3072 的 USB 不稳定问题仍由 dir05 处理。真机首跑需 dir01 + Lead 在 `with_cameras.sh` 下验证。
2. **CPU 拼接 85–92 ms/帧**，20 fps 预算 50 ms；且回放解码本身约 80 ms/帧（4×3072 BGR）。
   dir02 去掉缩放/除法、dir03 上 GPU 是主要手段。
3. **GPU 仅 stub**：CUDA ON 时 `hikquad_gpu` 为空壳静态库，`--stitch gpu` 明确失败。
4. **SyncSelector 是单组最近邻**：没有跨组滑窗/时钟漂移校正；dir01 需在保持接口的前提下实现。
5. **视频回放 skew 恒 0**：无设备时间戳；仅在 sync1440 上验证真实 skew。
6. **FileSink 每帧 clone 一张全景**（3 MB）给写线程，且视频写线程与拼接串行；dir04 可做零拷贝/双缓冲。
7. **`/status` HTTP 未实现**（返回 false + 提示），`--status-port` 只产生 warning。
8. **配置/LUT 相对路径依赖 cwd**：从仓库根运行；P2 若要支持任意 cwd 需统一解析（找 Lead）。
9. **`--stitch none` 绕过标定校验**：只用于采集/同步诊断，不能用于验收拼接画质。
10. `config/default.json` 已改 3072×2048@20；若 4 路仍不稳，用 CLI `--width 1440 --height 1080`
    降级，但此时没有 1440 标定，不能拼接（P1 不提供 1440 LUT）。

## 12. 冻结规则

- 头文件签名冻结；P2 只能新增带默认值的字段/新类，不能改现有方法语义。
- 任何跨方向需要的接口变更：先在 `docs/CONTRACT.md` 提精确补丁，Lead 批准后由 owner 落地。
- 每个方向只写自己作用域；公共文件（顶层 `CMakeLists.txt`、`cmake/HikSDK.cmake`、`config/live.json`
  非 usb 段、`apps/hik_quad_live.cpp`）默认由 architect/Lead 持有。
