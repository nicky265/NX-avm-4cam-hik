# P2 派发方案（Lead）

前置：P1 由 `architect` 完成，接口以 `docs/ARCHITECTURE.md` 与 `include/hikquad/live/*.hpp` 为准。
六个方向各一个子代理，写作用域互斥（见 `docs/CONTRACT.md` §3）。本文件是派发口径，冲突时以契约为准。

## 通用规则（每个子代理都读）
1. 先读：`docs/CONTRACT.md`、`docs/ARCHITECTURE.md`、本方向 `优化方向/0X-*.md`、`实时融合展示优化方案.md` 相关节、
   `docs/DESIGN_0X.md`（若已存在）、`include/hikquad/live/` 接口、`docs/replay-data.md`。
2. 只在 `hik-quad_gpu` 工作；**绝不修改** `/home/a1/hik-4/hik-quad`；不 `git commit`、不改别人文件、不改冻结接口。
3. 构建目录用自己的：`build-dir0X`；`cmake --build build-dir0X -j2`（4 核，避免抢核）。
   只构建自己需要的 target；若因别人文件暂时编译失败，重试或只构建自己的 target 并在汇报里说明。
4. 相机：所有真机命令用 `scripts/with_cameras.sh ...`，单次进程 ≤60 秒；长压测只在 P3。优先用 replay。
5. 每完成一个里程碑就写 `docs/DESIGN_0X.md`（设计、接口、实测数字、与预期差异、未完成项）。
6. 发现冻结接口不够用：**停下**，把需要的字段/签名写进汇报发给 lead，不要自行改接口。
7. 时间为绝对时间；最终汇报按契约 §8：状态、改动文件、构建/测试命令与结果、关键实测数字（表格）、已知问题、下一步。
8. 时间盒：P2 每个方向先做“可测量闭环”，再做优化；不要为了漂亮重构拖时间。没有真实收益的项不做。

## dir01 — 实时采集与同步
目标：4 路 3072×2048@20fps 真机稳定采集（在 dir05 解决完整率前，允许用 1440×1080 验证逻辑、3072 单路验证带宽路径），
设备时间戳配对、skew 可测、无锁步/积压、热路径不每帧分配。
必做：
- 用持久线程实现 `MvsFrameSource`（每相机 1 线程、独占 handle）：`MV_CC_GetImageBuffer`（timeout 100–200ms）→
  校验完整 → 把 Bayer 拷进该相机 pinned ring slot（深度 4）→ 立即 `FreeImageBuffer` → 写 Frame 元数据（设备 ticks、
  host 接收时间、曝光、帧号、lost/transport）→ latest-wins 发布，旧帧覆盖。
- 相机打开：3072×2048、BayerRG8、free-run、`image_node_num=2`、`LatestImagesOnly`、曝光/增益/AWB 锁定；
  软触发模式作为可选（并行 4 线程 + barrier + 逐相机 TriggerDelay 参数，默认关闭），不要默认锁步。
- `BasicSyncSelector`：设备 ticks → host 单调时钟的映射（滑动窗口线性回归或每相机偏移+漂移），按“最接近同一曝光中点”
  取四帧；t_exp = t_dev + exposure/2；输出 `SyncedSet.skew_ms`、stale/drop/pair_fail 统计。不要用 grab 完成时间算 skew。
- `sync1440` replay 模式用 meta.json 的设备时间戳验证配对逻辑（这是无相机也能跑的确定性测试）。
- `tools/capture_bench`：每相机实际 fps、帧间隔 P50/P95/P99、skew P50/P95/P99（真机与 replay）、stale、drop、
  配对失败率、端到端延迟（capture→SyncedSet）、CPU/内存；真机 30–60s，输出 CSV 到 `data/bench/capture_*.csv`。
- 与 dir05 协作：把 3072 全分辨率失败时的 transport/lost/dmesg 证据交给 dir05，不重复深挖 USB。
验收：1440×1080 四路 20fps 连续 60s 无 incomplete、skew 统计可复现；3072 路径在单路/双路可用；
热路径无每帧 new/clone（Frame 内存来自池）；capture_bench 有数字；replay 配对测试通过。

## dir02 — 数据处理与拼接（CPU）
目标：CPU 拼接从 118–124ms/帧降到 ≤50ms（目标 ≤30ms），稳态 0 分配，不改冻结接口；给 GPU 提供正确性基准。
必做：
- `CpuStitchEngine` 直接吃 Bayer raw：每相机 demosaic（BayerRG2BGR）→ 只 remap 有效 ROI（cam0 x[240,1817]，
  cam1–3 全宽；用 LUT 统计生成 ROI，边界外扩 1–2 像素）→ 权重累加（四路 weight 每像素和已精确为 1，**删除逐像素除法**）
  → 写调用方预分配 BGR8。所有中间 Mat 预分配（accum float 12.6MB、weight 4MB、warped、输出），2–3 组轮转。
- `src/lut.cpp` 统一两条构建路径的权重归一化（`buildCylindricalLut` 目前未归一化）；加载时校验尺寸/每像素和
  （|sum-1|≤1e-4），不满足则归一化并告警；保留 v1 读取兼容。
- 消除 `stitchFrames` 的每帧 `create`、float merge、`weight_sum`、双重 for 除法；能并行就 `cv::parallel_for_`（4 核）。
- `tools/bench_stitch`：fullres replay 100 帧，warmup 10；报告 total/demosaic/remap/blend 分解的 P50/P95、fps、RSS；
  与旧 `hik_quad_stitch` 输出逐帧 PSNR（≥35dB）和最大绝对误差；给出每帧 malloc 计数（重载 new 或统计 cv 分配）。
- 文档：ROI 表、每阶段耗时、优化前后对比、剩余瓶颈（demosaic 占比）。
验收：CPU 回退 ≥10fps（≤100ms），目标 ≤50ms；PSNR≥35dB；稳态 malloc≈0；权重重归一化不改变输出；bench 可复跑。

## dir03 — GPU 移植与性能
目标：GPU 单帧 ≤5ms（20fps 目标）、PSNR≥35dB、30min 显存稳定；不改变 CPU 路径。
必做：
- `cmake/Cuda.cmake`：enable_language(CUDA)、`CMAKE_CUDA_ARCHITECTURES 87`、`-O3 --use_fast_math` 先关闭（保精度），
  编译 `src/live/gpu/*.cu` 为 `hikquad_gpu`；`HIK_QUAD_ENABLE_CUDA=ON` 时链接。
- 管线：Bayer（Frame raw，stride=width）→ pinned host ring（2–3 slot，`cudaHostAlloc`）→ `cudaMemcpyAsync` →
  demosaic kernel（RGGB 双线性，输出 BGR float 或 u8）→ fused remap+blend kernel（每线程一输出像素，block 256，
  float2 map，无效 mapx<0 写 0，权重已归一化不除法，4 路循环）→ BGR8/NV12 输出缓冲。2 streams + event 双缓冲，
  只同步“输出就绪”，不每帧 `cudaDeviceSynchronize`。
- 性能实验必须做：纹理对象 vs `__ldg`、pinned vs pageable、融合 vs 分步、demosaic 在 GPU vs CPU；记录取舍。
- `tools/bench_gpu`：fullres replay，warmup 20、200 帧；分解 H2D/demosaic/remap/blend/total 的 P50/P95；fps；
  PSNR vs dir02 CPU 输出；显存/主机内存；`cuda-memcheck` 或 compute-sanitizer（若可用）跑 10 帧无越界。
- 失败降级：无 CUDA 设备/编译失败时 `GpuStitchEngine::available()==false` 并回退 CPU，日志明确。
验收：总耗时 ≤5ms（20fps）、30fps ≤8ms；PSNR≥35dB；bench 数字与方案 §12.2 同量级或更好；无泄漏/越界。

## dir04 — 实时展示与编码
目标：无头环境下浏览器可见 2048×512@20fps，端到端 ≤200ms（目标 150ms），30min 不花屏；不阻塞管线。
必做：
- 先做可靠的 MJPEG：`MjpegDisplaySink` 独立编码线程 + 深度 1 队列（旧帧丢弃），`cv::imencode` JPEG q80，
  内置 HTTP 服务：`/`（页面，含 fps/延迟/分辨率）、`/stream`（multipart/x-mixed-replace）、`/status`（JSON）。
  页面用原生 JS，显示 `<img>` 和状态；不要依赖外网 CDN。
- WebRTC（时间允许再做）：appsrc → videoconvert → nvvidconv NV12 → nvv4l2h264enc(6Mbps, preset-level=1) →
  rtph264pay(config-interval=1) → webrtcbin；最小 HTTP/WS 信令 + 浏览器页；LAN 不配 STUN/TURN。
  若 4 核/编码器不可用，记录 `gst-launch` 实测与失败点，不硬撑。
- 延迟测量：帧进入 sink 打时间戳，页面/客户端显示或回传 `t_recv - t_capture`；提供 `tools/display_probe.py`
  （读 MJPEG 流、按帧头 seq/ts 统计 fps 与延迟 P50/P95），无需浏览器也能验收。
- 编码线程异常自恢复（重启 pipeline），不把异常抛给主循环；队列满计数暴露给 Stats。
- 注意：`/status` 与 dir07 的 Stats 对接（`stats.toJson()`），HTTP 服务只保留一个（若 dir07 也起服务，以 MJPEG 服务为准，
  合并到 `/status`）。
验收：`http://<jetson-ip>:8080/` 可见 2048×512 20fps；`/status` 有 fps/延迟/丢帧；30min 无崩溃/花屏；
display_probe 延迟 P95 ≤200ms；编码 CPU（4 核）<20%；录像/截图可选。

## dir05 — USB 与系统
目标：给 4 路 3072×2048 失败一个明确结论（修复，或量化最大稳定配置 + 根因 + 降级方案）；udev/系统调优可冷启动复现。
必做：
- 复现矩阵：1/2/4 路；3072@20/15/10/5；1440@20；不同 hub 口组合；关掉其它 USB 设备（若有）；记录
  transport/expected/lost/dmesg（`usb ... reset`、`did not claim interface`）、`/sys/bus/usb/devices/*/power/*`、
  `lsusb -t`、`cat /sys/kernel/debug/usb/devices`（若可读）。
- SDK 参数矩阵：node_num 1/2/3/4/8、ways 4/8、transfer_size 512K/1M/2M、LatestImagesOnly/OldestFirst、
  timeout 500/1000/3000；每次 <30s，`scripts/with_cameras.sh` 串行。
- 系统：usbfs_memory_mb 2000→4000/8000（sysctl）、udev 规则持久化（0666+plugdev，验证 reload 后生效）、
  供电/ hub（`/sys/.../power/control`、`power/level` 若存在）、CPU 绑核（4 线程 taskset）、`nvpmodel -m 0/8` 与
  `jetson_clocks`、`tegrastats` 记录温度/降频；任何 sudo 命令先 `sudo -n` 检查，失败则记录不硬来。
- 交付：`scripts/usb_probe.sh`（只读采集）、`scripts/tune_usb.sh`（幂等应用+回滚说明）、`docs/USB_SYSTEM.md`
  （带宽计算、失败证据、根因判断、推荐配置、降级顺序 3072@15 → 1440@20、风险）；`config/live.json` 的 usb 段
  建议值写进文档，由 lead 合并（不要直接改 config/live.json）。
- 结论要能回答：“是 hub/供电/控制器/SDK 哪个层面？4 路 3072 是否可能？代价是什么？”
验收：有可复现的失败/成功矩阵与 dmesg 证据；udev 规则 reload 后 4 路设备 0666 且冷启动说明清楚；
最大稳定配置明确；单次采集进程 ≤60s，长压测（≥10min）只在 P3 由 integrator 执行。

## dir07 — 可观测性与可靠性
目标：每帧阶段时间戳、P50/P95/P99、`/status` JSON、每秒 CSV、看门狗/重连；开销 <2% CPU。
必做：
- `Stats`：固定容量环形（300 帧/相机 + 全局），记录 seq、cam、t_capture(dev/host)、t_pair、t_h2d、t_stitch、
  t_encode、t_display、队列深度、drop、skew、fps、CPU/GPU 温度（`/sys/class/thermal` 与 `/sys/devices/gpu.0/load`，
  tegrastats 可选）；无锁/低锁写入；`toJson()`（/status 用）、`writeCsv(path)` 每秒一行、`snapshot()` 给页面。
- 延迟口径：t_capture = 设备曝光中点；t_display = 展示 sink 编码完成/入队；端到端 = t_display - t_capture。
  明确 host/device 时钟换算来源，测量误差 <20ms。
- 看门狗：采集 2s 无新帧、拼接/展示 2s 无输出、fps<18 持续 5s、配对失败>1%、skew p95>20ms、队列>2、
  e2e p95>250ms、温度>85°C；`checkHealth()` 返回告警列表；限频日志；重连回调交给 dir01 的 source。
- `/status`：与 dir04 的 HTTP 服务合并（优先），或 replay 模式自带最小 HTTP；JSON 字段稳定并写进文档；
  提供 `tools/status_probe.py` 轮询校验。
- CSV 断线/重启不丢（append + flush），文件轮转（按小时/大小）。
验收：replay 与真机下 /status 可访问且字段正确；CSV 连续 60s 无缺行；人为停源 2s 触发告警并恢复；
stats 开销 <2% CPU；延迟与外部秒表/示波器误差 <20ms（可用 LED/手机慢动作粗验）。

## 派发顺序与集成
- P1 完成后 lead 评审接口并冻结 → 同时派发 dir01/02/03/04/05/07（各自 build-dir，-j2）。
- P2 期间 lead 只做：接口仲裁、config 合并、进度看板、争议裁决；不写方向代码。
- 全部完成或时间盒到 → 派 integrator：全量构建、CTest、replay 端到端、真机 4 路 20fps + 20min 压测、
  PSNR/延迟/CSV、`docs/RESULTS.md`；失败项退回对应方向修一轮。
