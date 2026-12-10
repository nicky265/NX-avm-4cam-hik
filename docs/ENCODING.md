# ENCODING：MJPEG 编码后端（nvJPEG / OpenCV）

`MjpegSink` 的编码从写死的 `cv::imencode(".jpg", ...)` 改成可配置的双后端：

- `nvjpeg`（默认）：nvJPEG 的 **GPU** 编码后端（`NVJPEG_ENC_BACKEND_GPU`），
  H2D 走 pinned staging，编码完 `cudaStreamSynchronize` 后才返回；
  完整调用（host 打包 + H2D + 编码 + bitstream 回取 + 同步）都计入
  `/status.encode_ms`。
- `opencv`：原来的 `cv::imencode` 路径，保留作回退和 A/B。

HTTP 契约不变：`/stream` 仍是 `multipart/x-mixed-replace; boundary=...` +
`image/jpeg`，`/snapshot.jpg` 仍是单帧 JPEG，`/status` 原有字段不变。

## 1. 配置

```json
"display": {
  "jpeg_quality": 80,
  "jpeg_backend": "nvjpeg",
  "jpeg_subsampling": "420"
}
```

| 字段 | 默认 | 取值 | 说明 |
|---|---|---|---|
| `jpeg_backend` | `"nvjpeg"` | `nvjpeg` / `opencv` | 后端选择。`nvjpeg` 初始化失败时打 WARN 并回退 `opencv`，**不会**导致启动失败 |
| `jpeg_subsampling` | `"420"` | `420` / `422` / `444` | 两种后端共用；OpenCV 侧映射到 `IMWRITE_JPEG_SAMPLING_FACTOR` 的 `0x221111/0x211111/0x111111` |
| `jpeg_quality` | `80`（`DisplaySinkConfig`） | 1–100 | 沿用原字段；`<=0`/`>100` 在 `start()` 里纠正为 80 |

`JpegEncoderConfig`（代码内部）默认 `quality=82`，从 `DisplaySinkConfig` 构造时
总是显式传入，所以配置值说了算。

`cmake/Cuda.cmake` 关掉 CUDA 时（`HIK_QUAD_ENABLE_CUDA=OFF`）或找不到
`libnvjpeg` 时，`nvjpeg` 配置同样降级为 OpenCV 并在启动时打印 WARN。

## 2. 实现

```
include/hikquad/live/jpeg_encoder.hpp   JpegEncoder 接口 + JpegEncoderConfig
src/live/jpeg_encoder.cpp               NvjpegEncoder / OpenCvEncoder / 工厂
src/live/jpeg_encoder_bgrx.{hpp,cu}     BGRX -> BGR 的 CUDA kernel（仅 CUDA 构建）
src/live/display_mjpeg.cpp              MjpegSink 接入、/status 字段、运行时回退
tools/bench_encode.cpp                  单帧 A/B 基准
```

- nvJPEG 路径：`nvjpegCreateEx(NVJPEG_BACKEND_DEFAULT)` →
  `nvjpegEncoderStateCreateWithBackend(..., NVJPEG_ENC_BACKEND_GPU, ...)` →
  `nvjpegEncoderParamsSetQuality/SetSamplingFactors/SetOptimizedHuffman(1)`。
  输入用 `NVJPEG_INPUT_BGRI`（interleaved BGR，**3** 字节/像素；不是 BGRX）。
- 硬件编码引擎 `NVJPEG_ENC_BACKEND_HARDWARE` 在 Orin NX（sm_87）返回
  `ARCH_MISMATCH`，不要用。
- `CV_8UC4` 输入：先 H2D 上传 BGRX，再用 `jpeg_encoder_bgrx.cu` 的 kernel
  丢掉 alpha 后交给 nvJPEG。生产链路（`GpuStitchEngine`）输出就是 `CV_8UC3`，
  只有接口兼容/基准会用这条路径。
- 运行时失败（例如 CUDA OOM）也会**只回退一次**并打 WARN，不会让流中断：
  `[mjpeg] WARN nvJPEG encode failed (...); switching to OpenCV`。

`/status` 新增字段（原有字段不动）：

| 字段 | 含义 |
|---|---|
| `jpeg_backend` | 实际生效的后端（`nvjpeg`/`opencv`） |
| `jpeg_backend_configured` | 配置里写的后端 |
| `jpeg_subsampling` | 配置的色度采样 |
| `jpeg_fallbacks` | 启动后因运行时错误回退的次数（初始化回退不计） |
| `jpeg_init_warning` | 初始化回退的 WARN 文本；正常为空 |

## 3. 实测

2026-12-10，同一帧 3072×768（`avm_pipeline/output/20261204-1400_base_v1/
..._pano_ramp8_audit1840.png`），`bench_encode --iters 100 --warmup 15`，
完整 `encode()` 调用（含 H2D 与同步）：

| 后端 | 色度 | q | p50 ms | p95 ms | bytes | PSNR dB | 裁切 PSNR |
|---|---|---|---|---|---|---|---|
| nvjpeg | 420 | 80 | 7.69 | 14.26 | 195,517 | 40.20 | 38.02 |
| nvjpeg | 420 | 82 | 7.84 | 14.47 | 212,291 | 40.38 | 38.25 |
| nvjpeg | 422 | 80 | 9.27 | 15.68 | 208,226 | 40.48 | 38.46 |
| nvjpeg | 422 | 82 | 9.36 | 16.32 | 226,928 | 40.67 | 38.70 |
| nvjpeg | 444 | 80 | 12.46 | 21.93 | 238,219 | 40.97 | 39.03 |
| nvjpeg | 444 | 82 | 12.54 | 21.97 | 261,434 | 41.23 | 39.37 |
| opencv | 420 | 80 | 19.88 | 20.04 | 206,643 | 40.22 | 38.02 |
| opencv | 420 | 82 | 20.11 | 20.27 | 223,780 | 40.43 | 38.29 |

BGRX 输入的两种丢 alpha 方式（420/q80，同帧）：

| 路径 | p50 ms | p95 ms |
|---|---|---|
| host `cv::cvtColor(BGRA2BGR)` + nvJPEG | 9.75 | 19.19 |
| CUDA kernel 丢 alpha + nvJPEG | 9.12 | 18.57 |

生产链路是 BGR（3 通道），这两种只是接口兼容路径的参考：GPU kernel 略快，
但两者都在噪声范围内，没有明显赢家。

真机（`--source replay`，同时有另一条 10 fps 管线在跑，绝对值偏悲观）：
nvJPEG 40 s：`encode_ms p50=10.32 / p95=21.91`、`encode_fps=9.94`、
`frames_dropped=0`、`encoder_errors=0`、快照 212,811 B；
强制 `opencv` 20 s：`p50=22.34 / p95=57.51`。同负载下 nvJPEG 快约 **1.9×**。

## 4. 回退

- 配置 `jpeg_backend="opencv"`：启动日志无 WARN，`/status.jpeg_backend=opencv`，
  `jpeg_fallbacks=0`，`encoder_errors=0`。
- 模拟 nvJPEG 不可用（`CUDA_VISIBLE_DEVICES=99` + CPU 拼接，故意让
  `nvjpegCreateEx` 返回 `EXECUTION_FAILED`）：启动打印
  `[mjpeg] WARN nvJPEG init failed (nvjpegCreateEx: EXECUTION_FAILED); falling back to OpenCV`，
  `/status.jpeg_backend=opencv`, `jpeg_backend_configured=nvjpeg`,
  `jpeg_init_warning` 带同样的文本，流不中断、`encoder_errors=0`。

## 5. 基准工具

```bash
cmake --build build-09-a --target bench_encode
./build-09-a/tools/bench_encode --input frame.png --out-dir <out> --iters 100
```

输出 `bench_encode.csv`、`bench_encode_quality_ab.png`（2×2，1:1 裁切：
原图 / opencv q82 / nvJPEG q80 420 / nvJPEG q80 444）。
