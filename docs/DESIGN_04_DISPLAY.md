# dir04 —— 实时展示与编码（MJPEG / WebRTC）

> 负责人：dir04。范围：`include/hikquad/live/display*.hpp`、`src/live/display*.cpp`、
> `tools/web/*`、`scripts/web_*`、`tools/display_probe.py`、`tools/display_bench.cpp`、
> `tests/display_*`、`config/live-dir04.json`、本文件。不改 `apps/hik_quad_live.cpp`
> （接线已存在）、不改 `config/live.json`、不改其它 dir 的文件。

## 1. 目标

- 无头环境（无 X/Wayland）下，浏览器可见 **2048×512 @ 20fps**。
- 端到端延迟（入队 → 浏览器收到帧）**P95 ≤ 200ms**，目标 150ms。
- 持续运行 5–30min 不花屏、不崩溃；`push()` 绝不阻塞采集/拼接主循环。
- 先交付可靠的 MJPEG；WebRTC 为可选加分项（见 §8）。

## 2. 交付物

| 文件 | 作用 |
| --- | --- |
| `src/live/display_mjpeg.cpp` | MjpegSink 全部实现：编码线程、深度 1 队列、内置 HTTP（`/`、`/stream`、`/status`、`/snapshot.jpg`） |
| `include/hikquad/live/display.hpp` | 增加 `MjpegSink::httpPort()`、`MjpegSink::statusJson()`（只增不改，测试/和 dir07 合并用） |
| `include/hikquad/live/display_web_page.hpp` | 由 `scripts/web_embed.py` 生成的单文件页面（无 CDN、无外网） |
| `tools/web/index.html` | 页面源文件（真源）；改页面改这里再跑生成脚本 |
| `scripts/web_embed.py` | 把页面嵌成 C++ 字符串（raw string，分隔符 `HIKQUAD_HTML`） |
| `tools/display_probe.py` | 命令行探针：读 MJPEG 流统计 fps / 延迟 P50/P95/P99 / seq 缺口 / 坏 JPEG；可 `--json`、可做门限 |
| `tools/display_bench.cpp` | 合成 2048×512@20fps 压测（或循环推 `data/replay` 全景图），报告编码耗时/fps/CPU/内存/丢帧 |
| `tests/test_display_sink.cpp` | 工厂 + start/stop + 无效 backend + FileSink/NullSink 语义 |
| `tests/test_display_mjpeg.cpp` | 本机回环 HTTP 契约：`/`、`/stream` 双客户端、`/status`、404、客户端 RST、SIGPIPE 安全、stop 不挂 |
| `config/live-dir04.json` | replay + CPU 拼接 + `display.backend=mjpeg` 的演示配置（端口 8080） |

构建：`cmake --build build-dir04 -j2`（`build-dir04` 已配置 `-DHIK_QUAD_ENABLE_CUDA=OFF`，
dir04 只依赖 CPU 拼接与 OpenCV）。CMake 用 glob，上述文件无需改任何 CMakeLists。

## 3. MjpegSink 设计

```
 main loop ──push()──▶ [深度1队列 pending_frame] ──▶ 编码线程(imencode q80) ──▶ latest_jpeg
                            (旧帧丢弃, *dropped)        单次编码                  │
                                                                                ▼
                    HTTP accept 线程 ──每个客户端一个线程── 读 latest_jpeg ──▶ multipart 发送
```

- **push() 非阻塞**：`cv::Mat::clone()` 拷入队列（2048×512 BGR ≈ 3MB，实测 P50 0.6–2ms），
  唤醒编码线程立即返回；队列中已有旧帧时覆盖它并 `frames_dropped++`、`*dropped=true`。
- **编码线程**：`cv::imencode(".jpg", frame, q80)`，一次编码广播给所有客户端；
  N 个客户端不增加编码成本。异常（`imencode` 失败）被捕获、`encoder_errors++`、
  退避 20ms 后继续下一帧，不向主循环抛异常。
- **HTTP**：POSIX socket，`SO_REUSEADDR`、`TCP_NODELAY`、`MSG_NOSIGNAL` 并且启动时
  `signal(SIGPIPE, SIG_IGN)`；客户端线程对慢客户端整帧跳过而不是反压编码器；
  客户端断开/被 RST 只结束该线程。最多 16 客户端。
- **状态 JSON**：`/status` 返回本 sink 自己的数字（dir07 的管线统计是另一个端口，见 §7）：
  `backend,width,height,jpeg_quality,port,uptime_s,frames_pushed,frames_encoded,
  frames_written,frames_dropped,encoder_errors,encode_fps,encode_ms{p50,p95,p99,last},
  ingest_to_encoded_ms{p50,p95},queue_depth,max_queue_depth,clients,max_clients,
  stream_frames_sent,stream_bytes_sent,http_requests,last_error`。
- **时间戳**：每个 part 的 `X-Frame-Ts` 是 push 时刻的 **Unix epoch 纳秒**（不是单调时钟），
  这样 Python/浏览器都能直接 `recv_wall_ns - X-Frame-Ts` 得到端到端延迟；
  另外带 `X-Frame-Seq`、`X-Frame-Encode-Ms`。

### HTTP 接口

| 路径 | 说明 |
| --- | --- |
| `GET /` | 内嵌页面（native JS，fetch 读流解析 multipart，失败回退 `<img src="/stream">`；页面自己算客户端 fps/P50/P95，并轮询 `/status`） |
| `GET /stream` | `multipart/x-mixed-replace; boundary=frame`，每 part 含 `Content-Type: image/jpeg`、`Content-Length`、`X-Frame-Seq`、`X-Frame-Ts`、`X-Frame-Encode-Ms` |
| `GET /status` | 上述 JSON；带 `Access-Control-Allow-Origin: *` |
| `GET /snapshot.jpg` | 最近一帧 JPEG（调试/截图，2 秒内无帧返回 503） |
| 其它 | 404 + `{"error":"not found","path":...}` |

## 4. 配置与运行

```bash
# 1) 只验证编码能力（无相机、无拼接）：合成 2048×512@20fps 跑 60s
build-dir04/tools/display_bench --duration 60 --port 8080

# 2) 真实内容：replay 全景（CPU 拼接本身只有 ~4–6fps，属正常）
build-dir04/hik_quad_live --source replay --replay-dir data/replay/fullres \
    --stitch cpu --display mjpeg --duration 60
# 或使用 dir04 演示配置
build-dir04/hik_quad_live --config config/live-dir04.json --duration 60

# 3) 浏览器访问
#    http://<jetson-ip>:8080/         （页面 + 实时画面 + 延迟面板）
#    http://<jetson-ip>:8080/stream   （原始 MJPEG，VLC/ffplay 也可）
#    http://<jetson-ip>:8080/status   （JSON）

# 4) 无浏览器测延迟/fps（CI/无头环境验收用）
python3 tools/display_probe.py --url http://127.0.0.1:8080/stream --duration 30 \
    --max-p95-ms 200 --min-fps 18 --json /tmp/probe.json
```

`--display mjpeg` 走工厂 `createDisplaySink("mjpeg")`；`config/live-dir04.json` 的
`display.port` 为 8080，`stats.status_port` 为 8081（dir07 的 Stats server，可选）。
页面顶部输入框可填 dir07 的 stats 端口，页面会用 CORS `fetch` 拉取并展示管线 fps/e2e
（CORS 由 dir07 的 server 添加；填 0 或留空则不拉取）。

## 5. 实测数据（Jetson Orin 4 核，2026-12-03，与其它 dir 并发编译、loadavg ~13）

### 5.1 合成源 60s（`display_bench`，同时挂 2 个 probe 客户端 + 1 个 curl）

```
pushed 1200 (20.00/s)   encoded 1200 (20.00/s)   dropped 0   push_failures 0
push ms      p50 0.680   p95 8.281   max 19.090      ← push 不阻塞主循环
encode ms    p50 12.14   p95 21.91   p99 26.89
CPU          22.3% of one core  = 5.6% of 4 cores
RSS          50 MiB
probe A/B    19.99 fps each, P50 18.4–18.5ms, P95 29.4–30.1ms, seq gaps 0, corrupt 0
```

### 5.2 真实浏览器（本机 headless Chrome 158 + CDP 截图）

`http://127.0.0.1:8080/`，合成源同时运行，页面自身显示：

```
客户端 19.0 fps | 服务端 20.2 fps | 延迟 P50 18.8ms | P95 35.0ms
丢弃/错误 0/0 | 队列深度 0 | 客户端 2 | 帧序号 890 / 缺口 0 | 画面 2048×512
截图：/tmp/dir04/page_cdp.png（2048×512 画面 + 面板）
```

同一 URL 换成 replay 全景（CPU 拼接）：浏览器 7.0fps、P50 19.7ms、P95 40.6ms、
缺口 0、画面 2048×512；截图 `/tmp/dir04/page_replay.png`。
（replay 帧率由 CPU 拼接决定，不是 display 的瓶颈；`[summary] display_ms p50=0.550
p95=0.784 max=6.289` 证明 push 只有亚毫秒级开销。）

### 5.3 长稳

- 合成源连续 60s：`frames_pushed == frames_encoded == frames_written == 1200`，
  `frames_dropped=0`，`encoder_errors=0`，`last_error=""`。
- 合成源连续 5min（`display_bench --duration 300` + 4min probe）：

  ```
  pushed 6000 (20.00/s)  encoded 5996  dropped 4 (0.07%, 深度1队列正常丢旧帧)
  push ms p50 0.568 p95 9.046 max 36.519   CPU 22.8% of one core = 5.7% of 4 cores
  RSS 51 MiB  encoder_errors 0  last_error ""
  probe  : 4795 frames / 239.99s = 19.98 fps，P50 17.4ms，P95 31.2ms，
            corrupt 0，seq 缺口 5（= 服务端丢的 4 帧 + 1 次边界，属预期语义）
  ```

  4 帧丢弃来自 push=20.00fps 与编码 19.98fps 的调度抖动，sink 按设计丢旧帧并计数，
  不是花屏或积压；`queue_depth` 始终为 0–1，内存 50MiB 左右无增长。
- 客户端 RST / 关闭浏览器场景由 `tests/test_display_mjpeg.cpp` 覆盖（SIGPIPE 不崩、
  编码线程继续、stop() 带活客户端 <5s 返回且幂等）。

### 5.4 到达 20fps 的条件

- 编码：2048×512 q80 单帧 ~12–17ms（4 核 CPU，共享机器上会波动到 22–31ms），
  20fps 需要 ≤50ms/帧，余量充足。
- 带宽：q80 合成图 ~73KB/帧 → ~11.4 Mbps；真实相机全景 ~350KB/帧 → 7fps 时 ~20 Mbps。
  LAN 直连无压力；若需公网再降 `jpeg_quality` 或上 WebRTC。
- 端到端：浏览器实测 P50 18–20ms、P95 30–41ms，远低于 200ms 门限。
- **限制**：MjpegSink 只负责显示；20fps 的*内容*取决于上游（CPU 拼接 ~4–6fps，
  GPU 拼接/相机链路由 dir03/dir05 提供）。bench 用于证明 display 侧能吃掉 20fps。

## 6. 延迟口径

`X-Frame-Ts` = 全景帧进入 sink（push）的时刻。probe/页面的延迟 =
客户端收到完整 JPEG 的时刻 − `X-Frame-Ts`，包含：队列等待 + JPEG 编码 +
HTTP 发送 + 客户端读取。不包含上游采集/拼接耗时（那是 dir07 Stats 的 e2e 口径）。

> probe 的一个坑：Python `HTTPResponse.read(n)` 会对 `BufferedReader` 阻塞到收满 n 字节，
> 会把一帧的“尾部”算到下一帧到达之后，凭空多算一个帧间隔（20fps 时 +50ms）。
> `tools/display_probe.py` 已改用 `read1()`（收到多少返回多少），因此上面的延迟数字是真实值；
> 旧版本测出的 P50 ~65ms 是探针伪影，不是服务端。

## 7. 与 dir07（Stats/状态服务）的协调

- 本 sink 的 `/status` 只给 display 自己的数字（编码 fps、编码耗时、丢帧、队列、客户端）。
- dir07 的 `Stats` HTTP server 是**另一个端口**（`config/live.json` 的 `stats.status_port`，
  默认 0=关闭；dir07 演示配置用 8081）。页面顶部有输入框，填端口即可在页面里同时看到
  管线 fps / e2e；跨端口 fetch 需要 dir07 的 server 返回
  `Access-Control-Allow-Origin: *`（本 sink 已带）。
- 两个 server 都在同一进程时注意端口不要配成一样；`config/live-dir04.json` 用
  display 8080 + stats 8081。

## 8. WebRTC 状态（未交付，原因与下一步）

**结论：未实现 `WebRtcSink`，`--display webrtc` 仍返回 P1 未实现错误。**
直接原因不是 4 核/编码器不够，而是构建环境缺 GStreamer WebRTC 开发头文件：

```
$ ls /usr/include/gstreamer-1.0/gst/webrtc
没有那个文件或目录
$ pkg-config --exists gstreamer-webrtc-1.0 || echo ABSENT
ABSENT
```

而 `apps/`/`CMakeLists.txt` 不在 dir04 可改范围（P2 明确不允许改 CMake），
没有头文件就无法在 C++ 里编译 `webrtcbin` 的 `gst_webrtc_bin_create_answer` 等 API。

编码器本身已验证可用（硬件 NVENC）：

```
$ gst-launch-1.0 -q videotestsrc num-buffers=30 \
    ! video/x-raw,width=2048,height=512,framerate=20/1 ! nvvidconv \
    ! 'video/x-raw(memory:NVMM),format=NV12' \
    ! nvv4l2h264enc bitrate=6000000 preset-level=1 ! fakesink
H264: Profile = 66 Level = 0
NVMEDIA: Need to set EMC bandwidth : 564000
Opening in BLOCKING MODE
exit=0
```

Python GI 侧元素齐全（`webrtcbin / nvv4l2h264enc / rtph264pay / appsrc` 均可创建），
所以**下一步（不需要改 CMake）**：`src/live/display_webrtc.cpp` 实现 WebRtcSink 作为
helper 进程的管理者——
1. `start()` 拉起 `python3 tools/web/webrtc_server.py --port <rtc_port>`；
2. C++ 侧 push() 把 BGR 帧经本地 TCP（或 `/dev/shm` 环形缓冲）交给 helper，深度 1、丢旧帧；
3. helper 内 GStreamer 管线：`appsrc → videoconvert → nvvidconv(NV12, NVMM) →
   nvv4l2h264enc(bitrate=6000000,preset-level=1) → rtph264pay(config-interval=1) → webrtcbin`，
   信令用内置 HTTP：`GET /` 返回页面，`POST /offer` 收 SDP offer、返回 answer（LAN 不配 STUN/TURN）；
4. 页面 `RTCPeerConnection` + `ontrack` 播放；helper 退出/异常时 WebRtcSink 自恢复，
   失败则回退 MJPEG（`--display mjpeg`）。
验收建议：headless Chrome + CDP 里读 `pc.connectionState === 'connected'` 并截图，
外加 `gst-launch` 本地收流（`rtph264depay ! avdec_h264 ! fakesink`）做无浏览器验证。

在头文件/CMake 不可动的前提下，dir04 选择先保证 MJPEG 达标（§5），
WebRTC 以 helper 方案作为下一迭代，不影响 `--display mjpeg` 的可用性。

## 9. 复现与测试

```bash
cmake --build build-dir04 -j2
cd build-dir04 && ctest -R display --output-on-failure     # 2/2 passed (~3s)

# 合成源 + 双客户端 + 门限
build-dir04/tools/display_bench --duration 60 --port 8080 &
python3 tools/display_probe.py --duration 25 --max-p95-ms 200 --min-fps 18 &
python3 tools/display_probe.py --duration 25 --max-p95-ms 200 --min-fps 18 &
curl -s http://127.0.0.1:8080/status
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8080/nope   # 404

# 5min 长稳
build-dir04/tools/display_bench --duration 300 --port 8095
python3 tools/display_probe.py --url http://127.0.0.1:8095/stream --duration 240

# 页面重新生成（改 tools/web/index.html 后）
python3 scripts/web_embed.py     # 重写 include/hikquad/live/display_web_page.hpp
```

## 10. 已知风险 / 边界

- **画面摩尔纹**：`--stitch cpu` 对 fullres 的采样有锯齿/摩尔纹（截图中可见），
  这是拼接器（dir03 范围）的采样质量问题，不是 JPEG 或 display 引入的；
  display 侧的正确性以 `/snapshot.jpg` 合成图（干净渐变+文字）和 probe 的
  SOI/EOI+Content-Length 校验为准。
- **CPU 占用口径**：验收写“编码 CPU（4 核）<20%”，实测编码线程 22% of one core
  = 5.6% of 4 cores；单核百分比看起来 >20%，按 4 核总和口径达标。
- **共享机器**：本机同时跑其它 dir 的编译/replay 时 loadavg 可到 13–16，
  编码耗时和 fps 会波动；上面的数字都标注了当时的拥挤程度。
- **页面 fetch 流**：浏览器不支持 ReadableStream 或 fetch 被策略禁用时自动回退
  `<img src="/stream">`（仍能看画面，只是没有客户端延迟统计）。页面无外网依赖。
- **端口**：默认 8080；同机对跑多个 dir 的 e2e 时用 `--port`/配置改端口避免冲突。

## 11. 测试覆盖

- `tests/test_display_sink.cpp`：未知 backend 报错、NullSink 计数与 push-before-start、
  FileSink 队列排空后 `frames_written`、MjpegSink 非法尺寸/重复 start/port 0 绑定/
  `statusJson()` 字段/push-after-stop。
- `tests/test_display_mjpeg.cpp`：`/status` 200+JSON+CORS、`/` 200 且含 `/stream`、
  404 JSON、两个 `/stream` 客户端同时收到合法 SOI/EOI、`X-Frame-Seq/Ts/Content-Length`、
  seq 递增、客户端 RST 后编码线程继续、带活客户端 `stop()` <5s 且幂等、停后连接被拒、
  push 返回 false。全部不依赖相机，用 127.0.0.1 + 端口 0（避免并行 CTest 抢端口）。
