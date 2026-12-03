# P3 集成与验收计划（Lead）

前置：P2 六个方向全部交付并冻结；本文件由 Lead 在派发 integrator 时附带。
工程：`/home/a1/hik-4/hik-quad_gpu`；契约 `docs/CONTRACT.md`；架构 `docs/ARCHITECTURE.md`。

## 1. 合并前检查
1. `git status` 无未说明的改动；每个方向的 `docs/DESIGN_0X*.md` 存在且含实测数字。
2. 六方向各自 `ctest` 通过；`build-dir0X` 不是唯一证据，integrator 必须用**全新目录**重建。
3. 冻结接口的增量改动（dir02 `StitchTimings`、dir04 `MjpegSink::httpPort/statusJson`、
   dir01 `frame.hpp` 注释）已在 `docs/RESULTS.md` 记录，未破坏旧调用。
4. 合并 `config/live.json`：camera 段采用 dir01 验证值（3072×2048、node_num 2、LatestImagesOnly、
   grab_timeout 150、曝光/增益/AWB 锁定）；display 默认 `mjpeg`、port 8080；stats status_port 8081、
   csv `data/bench/live_stats.csv`；stitch 默认 `cpu`，GPU 构建时可 `gpu`。保留 `config/live-dir0X.json` 作为实验变体。

## 2. 构建矩阵
```bash
cmake -S . -B build-p3-cpu -DCMAKE_BUILD_TYPE=Release -DHIK_QUAD_ENABLE_CUDA=OFF \
      -DHIK_QUAD_BUILD_TESTS=ON -DHIK_QUAD_BUILD_TOOLS=ON
cmake --build build-p3-cpu -j4 && ctest --test-dir build-p3-cpu --output-on-failure

cmake -S . -B build-p3-gpu -DCMAKE_BUILD_TYPE=Release -DHIK_QUAD_ENABLE_CUDA=ON \
      -DHIK_QUAD_BUILD_TESTS=ON -DHIK_QUAD_BUILD_TOOLS=ON
cmake --build build-p3-gpu -j4 && ctest --test-dir build-p3-gpu --output-on-failure
```
两套都必须 0 warning/0 error；GPU 不可用时 CPU build 的所有 target 仍可用。

## 3. 验收矩阵（必须逐项给真实输出）

| # | 项 | 命令/方法 | 通过标准 |
| --- | --- | --- | --- |
| 1 | CPU 拼接 | `bench_stitch` 预加载 4×3072 帧 100 次 | total P95 ≤50ms；PSNR≥35dB；稳态 malloc≈0 |
| 2 | GPU 拼接 | `bench_gpu` 200 帧 | total P95 ≤5ms（20fps）/≤8ms（30fps）；PSNR≥35dB；无越界/泄漏 |
| 3 | 同步 replay | `hik_quad_live --source replay --replay-dir data/replay/sync1440 --stitch none --duration 8` | 40/40 pair_ok；skew 与 meta 一致（P50≈4–5ms） |
| 4 | 采集 1440 | `capture_bench --config config/live-dir01.json --duration 60`；再跑软触发+`HIKQ_SOFT_TRIGGER_DELAY_US=0,5000,10000,15000` | 4 路 20fps、0 incomplete；软触发配置 pair=100%、skew P95<20ms |
| 5 | 采集 3072 单路 | 同上，单相机 3072，10s | 20fps、0 丢帧、raw 零拷贝 |
| 6 | 采集 3072 四路/双路 | 4 相机 3072@8 仅记录；2 相机 3072@20 软触发+`0,5000` 60s | 4 路：@8 加看门狗四路出帧但 pairing 0（skew 79–102ms）；2 路：目标 100% pair、skew<10ms、0 截断，作为全分辨率上限 |
| 7 | 展示 MJPEG | `display_bench` 合成 2048×512@20fps 60s；`hik_quad_live --display mjpeg` 真实内容 | 浏览器可见；probe fps≈20；e2e P95≤200ms；CPU<20%；2 客户端 |
| 8 | 状态/CSV | `--status-port 8081 --stats-csv ... --duration 60`；`status_probe.py` | `/status` 200 且字段齐全；CSV 每秒一行无缺行；告警可触发 |
| 9 | 端到端 | 最佳稳定配置跑 20–30min，CPU/GPU 两种 | 无崩溃/花屏；内存不增长；丢帧率<1%；温度记录 |
| 10 | 旧程序回归 | `hik_quad_capture --frames 3 --width 1440 --height 1080`；`hik_quad_stitch` 图片模式；`hik_quad_calib --help` | 原命令可用，输出/退出码正常 |

## 4. 真机规则
- 所有相机命令 `scripts/with_cameras.sh`；同刻一个进程；先 `pgrep -af hik_quad`。
- 单次采集 ≤60s；20–30min 压测只在 P3 由 integrator 执行，期间不并行其它相机任务。
- 4×3072@20 已由 dir05 复现证明不可能（主机侧 USB 接收路径多流塌缩，503 MB/s）；不要再尝试调 node/ways/transfer。
- 全分辨率可用配置：**2×3072@20 软触发错峰 0/5ms（目标低 skew、半全景）**；4×3072@8 虽可四路出帧，但同步需 90ms 错峰→skew 91.7ms，配对 0，**四路全分辨率同步不可达**；4×1440@20 软触发错峰 0/5/10/15ms 是最佳 20fps 同步链路（skew P95 17.8ms），但现有 LUT 是 3072，不能直接拼 1440。
- 端到端全景演示优先用 `data/replay/fullres` + GPU（20fps）；真机全景用 2×3072@20 半全景；4×1440@20 只验证采集/同步/展示链路（无 1440 LUT，不拼全景）。4×3072@8 只作限制证据，不再尝试配对/全景。
- 1440 没有 LUT，不能拼接；1440 只用于采集/同步/展示链路验证；拼接/PSNR 用 3072 replay 或真机 3072（若稳定）。

## 5. 延迟口径
- `capture_ns` = set 内最新 host 接收；`stitch_ms` = 引擎调用（GPU 含 H2D）；`display_ms` = push 入队；
  真端到端以 `display_probe` 的 `recv_ts - frame_ts` 或页面显示为准，报告中注明口径。
- MJPEG 目标 P95≤200ms；WebRTC 若实现，另测。不要把入队时间冒充端到端。

## 6. 失败处理
- 方向实现不达标：退回该方向子代理修一轮（附失败命令/数字），不在 integrator 里重写。
- 硬件限制（4×3072@20 不可能、4×1440 软触发截断）：写进 `docs/RESULTS.md` 的“限制与降级”，给最大稳定配置和复现脚本，不算集成失败。
- 任何接口变更必须 Lead 批准并记录；integrator 不做大重构。

## 7. 交付物
- `docs/RESULTS.md`：结论、最终配置、验收矩阵真实数字、限制/降级、复现命令、变更清单。
- `data/bench/*.csv`（capture/stitch/gpu/display/stats）与 PSNR 输出。
- `config/live.json` 最终版 + 变体说明。
- 访问方式：`http://<jetson-ip>:8080/`、`/stream`、`/status`（写清 IP/端口）。
- 一段 10–30s 的演示录像或截图（可选，若环境允许）。
