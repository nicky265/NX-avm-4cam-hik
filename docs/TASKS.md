# 任务看板（Lead 维护）

更新时间：2026-12-03 18:10（Asia/Shanghai）
工程：`/home/a1/hik-4/hik-quad_gpu`；契约：`docs/CONTRACT.md`。

| 阶段 | 子代理 | 方向 | 核心交付 | 状态 |
| --- | --- | --- | --- | --- |
| P0 | lead | — | 复制基线、aarch64 MVS 路径修复、replay 录制、契约、基线数字 | ✅ 完成 |
| P1 | architect | — | 分层 CMake、冻结接口、stub、`hik_quad_live`、CTest、架构文档 | 🔄 进行中 |
| P2 | dir01 | 01 采集与同步 | 4 个持久采集线程、Bayer 零拷贝环、设备时间戳配对、skew 统计、`capture_bench` | ⏳ 待 P1 |
| P2 | dir02 | 02 数据处理与拼接 | CPU 拼接去分配/去除法/ROI、权重归一、`bench_stitch`、PSNR | ⏳ 待 P1 |
| P2 | dir03 | 03 GPU | fused demosaic+remap+blend CUDA kernel、pinned 管线、`bench_gpu`、PSNR | ⏳ 待 P1 |
| P2 | dir04 | 04 展示编码 | WebRTC/MJPEG 无头展示、浏览器页、延迟测量 | ⏳ 待 P1 |
| P2 | dir05 | 05 USB 与系统 | 4 路全分辨率不稳定定位、udev/usbfs/供电/拓扑、调优脚本、1h 短压测 | ⏳ 待 P1 |
| P2 | dir07 | 07 可观测性 | 每帧阶段时间戳、P50/P95/P99、`/status`、CSV、看门狗/重连 | ⏳ 待 P1 |
| P3 | integrator | 集成 | 全量构建、真机端到端、30min+ 压测、`docs/RESULTS.md` | ⏳ 待 P2 |

## 验收硬指标（详见各方向文档与契约）
- 采集：4 路 20fps 稳定；skew P50/P95/P99 可测；无锁步/积压；热路径无每帧分配。
- 拼接：CPU 回退 ≥10fps；GPU 单帧 ≤5ms（20fps 目标），PSNR ≥35dB vs CPU。
- 展示：2048×512@20fps 无头可见，端到端 ≤200ms（目标 150ms）。
- 可观测：`/status` 可访问、CSV 完整、拔插恢复 ≤5s。
- 系统：全分辨率 4 路问题有结论（修复或明确根因+降级方案），udev 冷启动可用。

## 协调规则
- 相机独占：`scripts/with_cameras.sh`；单次 ≤60s，长压测仅 P3。
- 接口冻结：P1 后由 Lead 冻结；变更先报 Lead。
- 不修改 `/home/a1/hik-4/hik-quad`；不自行 git commit。
