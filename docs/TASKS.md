# 任务看板（Lead 维护）

更新时间：2026-12-03 20:12（Asia/Shanghai）
工程：`/home/a1/hik-4/hik-quad_gpu`；契约：`docs/CONTRACT.md`。

| 阶段 | 子代理 | 方向 | 核心交付 | 状态 |
| --- | --- | --- | --- | --- |
| P0 | lead | — | 复制基线、aarch64 MVS 路径修复、replay 录制、契约、基线数字 | ✅ 完成 |
| P1 | architect | — | 分层 CMake、冻结接口、stub、`hik_quad_live`、CTest、架构文档（6/6 测试，fullres CPU 5.4–5.9fps，live1440 20fps） | ✅ 完成 |
| P2 | dir01 | 01 采集与同步 | ✅ 完成：4 线程/零拷贝环/时间戳配对；4×1440@20 free-run 99.8% pair、skew≈38ms；**软触发节拍+错峰 0/5/10/15ms → 100% pair、skew P95 17.8ms、0 截断**；单路 3072 20fps；sync1440 40/40；incomplete 看门狗（2s/1-2-5s 退避，18/18）；4×3072@8 错峰 45ms 仍截断、90ms 才不截断但 skew 91.7ms → 四路全分辨率同步不可达；2×3072@20 自由运行是推荐全分辨率上限 | ✅ 完成 |
| P2 | dir02 | 02 数据处理与拼接 | ✅ 完成：ROI+融合重写，CPU BGR 16.36ms/Bayer 29.26ms P50、PSNR 60dB、0 alloc；旧 `stitchFrames` 26.35ms（去掉逐像素除法，归一化 LUT 下输出不变） | ✅ 完成 |
| P2 | dir03 | 03 GPU | ✅ 完成：真 CUDA 引擎，Bayer→pano P50 5.27/P95 5.60ms（190fps）、PSNR 59.8–67dB、16/16 CTest；纯 GPU 4.6ms，距 5ms 差 0.27ms | ✅ 完成（5ms 差 0.27ms，接受） |
| P2 | dir04 | 04 展示编码 | ✅ 完成：MJPEG 2048×512@20fps、浏览器页/`/status`/`/stream`、probe P95 30–40ms、5min 稳、双客户端；**WebRTC 因缺 gstreamer-webrtc 开发头未做，记入下一迭代** | ✅ 完成 |
| P2 | dir05 | 05 USB 与系统 | ✅ 完成：根因=主机侧 USB 接收路径多流塌缩；**4×3072@20 不可能**；4×1440@20 稳、2×3072@20 稳、4×3072@10 仅空闲稳、@8+看门狗可用；udev/usbfs 脚本与 389 行报告 | ✅ 完成 |
| P2 | dir07 | 07 可观测性 | ✅ 完成：环形百分位、`/status`+CORS、25 列每秒 CSV、看门狗告警/限频、温度；14/14 测试；开销 0.12% 整机；**自动重启留 P3** | ✅ 完成 |
| P3 | integrator | 集成 | ✅ 完成：build-p3/build-p3-cpu 各 18/18；2×3072@20+GPU+MJPEG 真机 20fps、浏览器 P50 16.1/P95 17.0ms；4×1440 软触发 100% pair/skew P95 22.7ms；20min soak 0 丢帧、RSS +3MB；`docs/RESULTS.md` + 一键脚本 | ✅ 完成 |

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
