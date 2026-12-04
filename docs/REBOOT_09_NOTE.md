# 09 任务重启续跑说明（2026-12-04 09:06）

## 为什么必须重启

尝试 xHCI rebind 恢复 1840 带宽时，`tegra-xusb` unbind 后 Falcon 固件无法重新加载：

```
XHCI Controller not ready. Falcon state: 0xffffffff
failed to load firmware: -5
probe of 3610000.usb failed with error -5
```

Bus1(USB2)+Bus2(USB3) 全部注销，`lsusb` 为空，`/dev/bus/usb/002` 不存在。软件层无法恢复，只能整机断电/重启。

**禁止再次 unbind/rebind xHCI。**

## 已提交

- `b54111c fix(capture): add ROI fallback, watchdog fuse and 09 A/B diagnosis`
- 报告：`docs/DIAG_09_LIVE_VS_CAPTURE.md`（事故、带宽悬崖、恢复矩阵、规避清单、复现命令）

## 重启后验收顺序

先确认 USB 和相机回来：

```bash
lsusb | grep -i 2bdf
ls /dev/bus/usb/002/
cd /home/a1/hik-4/hik-quad_gpu
scripts/with_cameras.sh ./build-09-a/hik_quad_capture --frames 1 --no-save
```

然后（每次都必须走 `with_cameras.sh`，单次 ≤15min）：

```bash
# 1. 低带宽对照，确认链路正常
scripts/with_cameras.sh ./build-09-a/hik_quad_live \
  --config config/live-09-1760x1176.json --duration 60 --stitch none --display none
scripts/with_cameras.sh ./build-09-a/hik_quad_live \
  --config config/live-09-1440x1440.json --duration 60 --stitch none --display none

# 2. 1840 冷启动短测
scripts/with_cameras.sh ./build-09-a/hik_quad_live \
  --config config/live-09-1840.json --duration 180 --stitch none --display none

# 3. 1840 10min，连续 3 次冷启动（间隔 ≥10s）
for i in 1 2 3; do
  scripts/with_cameras.sh ./build-09-a/hik_quad_live \
    --config config/live-09-1840.json --duration 600 --stitch none --display none \
    --stats-csv /tmp/09-1840-cold$i.csv
  sleep 10
done
```

判定：`incomplete=0`、`reconnect` 仅允许非预期 0、fps ≥19.5、四路各 ≥11700 帧/10min。
若 1840 首帧 `transport < expected` 且比例 68–75%，立即停，不要连续重试（reset 风暴会放大劣化），按“带宽悬崖/硬件余量”处理：1760 或 1440 交付 + 拓扑拆分建议。

## 已知基线

- exp2 曾达标：11999 帧 / 19.995fps / 0 incomplete / 0 reconnect（08:01–08:11）。
- 当前劣化窗口有效上限 247–271 MB/s：1760（247MB/s）完美，1840（271MB/s）首帧截断。
- 1440×1440 10min：11999 帧 / 19.994fps / 0 incomplete。
