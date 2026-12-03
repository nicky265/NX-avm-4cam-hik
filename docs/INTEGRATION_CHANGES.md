# P3 集成变更记录

P3 期间**未修改任何源码、冻结接口或算法**（dir01–dir07 交付即为集成结果）；
所有改动都是“验收资产”，不影响运行时行为。P3 对 `config/live.json`、`docs/ARCHITECTURE.md`、旧 `hik-quad` 零改动。

注意：P2 在 `include/hikquad/live/` 下留有 3 处**纯增量**扩展（`stitch.hpp` 的 `StitchTimings/lastTimings()`、`display.hpp` 的 `httpPort/statusJson()`、`frame.hpp` 注释/`device_ts_ns` 语义说明），无既有签名或调用破坏；见 `RESULTS.md` §11.1。

## 新增文件

| 文件 | 原因 | 影响 |
|---|---|---|
| `config/live-p3-1440-sync.json` | 4×1440@20 四路同步采集需要一个“软触发+错峰”可复跑配置（`config/live.json` 冻结不能改） | 仅用于采集/同步验收（`stitch/display=none`）；需配套 `HIKQ_SOFT_TRIGGER_DELAY_US=0,5000,10000,15000`；无 1440 LUT，不拼全景 |
| `config/live-p3-2x3072-freerun.json` | 全分辨率 20 fps 唯一可行配置（2 路 3072、GPU 拼接、MJPEG、status 18081） | 输出 2048×512 半全景（cam0/cam1 面板有内容，右半黑）；推荐上线配置 |
| `config/live-p3-2x3072-sync.json` | 对照实验：2×3072 软触发错峰 | 实测 6.0 fps（间隔 P95 95 ms、max 3.9 s）→ 不可用，保留为反例/复现证据 |
| `scripts/run_p3_acceptance.sh` | 回放验收无人值守一键复跑（6 段，退出码 0/1） | 不占相机、不依赖显示器；MJPEG 段占用 8080/18081 |
| `docs/RESULTS.md` | P3 验收报告 | — |
| `docs/results/*.png|jpg` | 浏览器页面/相机快照证据 | — |
| `data/bench/p3/*` | 原始 CSV/JSON/日志 | — |

## 集成期发现的配置/行为问题（未改代码，写入报告与推荐配置）

1. **GPU DVFS 与节奏相关**：Orin 在 10 Hz 节奏下把 GPU 降到 306 MHz，管线内 stitch 16.5 ms；
   20 Hz 持续负载保持 ≥612 MHz，stitch 7.67 ms。验收不能只看“回放管线内 stitch”，要看
   `bench_gpu`（稳态）与真机 20 fps 运行。
2. **`--stitch none` 会跳过显示**：`docs/ARCHITECTURE.md` 已写明，属预期行为；因此 1440
   采集+同步验收只能用 `/status` + CSV，显示能力由 2×3072 真机与回放 GPU 链路证明。
3. **看门狗阈值面向 20 fps 真机源**：回放（解码上限 9.7 fps）必然报 `fps_low`；生产应按源 fps
   设 `HIKQ_STATS_FPS_MIN`。
4. **相机启动 ~35 s**（USB 枚举+开流）：`/status` 的 `elapsed_s` 早于有效 fps 起算，
   监控启动宽限（默认 5 s）偏短，建议生产调大。
5. **2×3072 用 4 路 LUT 拼接**：右侧两个面板无数据（黑），属预期；真正“半全景”需 2 路专用 LUT，
   归方向 06/标定范围，P3 不做。
