# 相机对应关系

`config/default.json` 中 `cameras` 的顺序即 `cam0..cam3` 的取流顺序，必须与
`Calibration/<date>/camera_0..3/` 的序号一一对应。

| 序号 | 序列号 | 型号 | USB 口 |
| --- | --- | --- | --- |
| cam0 | DB3391027 | MV-CB060-10UC-S | 2-1.3 |
| cam1 | DB3391030 | MV-CB060-10UC-S | 2-1.1 |
| cam2 | DB3391045 | MV-CB060-10UC-S | 2-1.4 |
| cam3 | DB3391073 | MV-CB060-10UC-S | 2-1.2 |

当前标定数据为 `Calibration/2026-12-3_1/`：

| 序号 | center_angle_deg |
| --- | --- |
| camera_0 | 0.00 |
| camera_1 | 270.44 |
| camera_2 | 179.67 |
| camera_3 | 90.60 |

改线序后需要重新标定；只改 USB 口不影响，序列号已在配置中固定，顺序不随枚举变化。
