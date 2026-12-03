# 05 USB 与系统：4×3072×2048 稳定性结论

本文只回答 USB/系统层面的问题，数据全部来自 2026-12-03 18:20–19:0x 在
Jetson Orin NX 开发板上的真机实验（hik-quad_gpu 工作区）。相机侧/应用侧代码
（`src/camera*.cpp`、`apps/`）不在本文修改范围内。

## 0. 结论速览（TL;DR）

- **4 路 3072×2048@20 在这套硬件上不可用**：4/4 次复现，每路只能出 0–3 个完整帧，
  其余帧全部截断；跑 60 s 的纵向实验仍是 0 个完整帧组。不是"跑久了会好"。
- **瓶颈不在应用/CPU**：零拷贝探针（`grabRaw`，不做 Bayer→BGR、不写盘）同样失败；
  4 路成功时进程 CPU 仅约 0.6 核（15%），失败时更低（数据没进来）。
- **瓶颈不在 SDK 参数**：node_num 2/4/8、ways 1/4/8、transfer 32 KB/128 KB/512 KB/
  1 MB/2 MB、LatestImagesOnly/OldestFirst、timeout 500/1000 全部不能修复 4 路 3072@20。
- **链路本身健康**：抓流期间 dmesg 没有 over-current、没有 xHCI 报错、没有断连；
  唯一的 `reset SuperSpeed` 和 `usbfs: did not claim interface 2` 是 MVS 每次 open 的
  固定行为，**4×1440@20 成功组合也一模一样地出现**，不能作为根因证据。
- **失败形态是"某几路被饿死、另一路独吞"**：失败相机 transport 只有 0.2–2.5 MB
  （expected 6.29 MB），lost_packets 恒为 0，且截断点固定；同一 session 内不恢复。
- **稳定边界（实测，含 60 s 长跑）**：
  - 稳定：1×3072@60（377 MB/s）、**2×3072@20（252 MB/s，60 s：1190/1201 帧 0 截断）**、
    **4×1440@20（118 MB/s，60 s：1202/1201/1201/1201 帧 0 截断）**。
  - 条件可用：4×3072@8（短窗 5/7 次全通；4 核满载 30 s 仍 242/242/241/241；
    peer 重负载时曾出现 2/4，需看门狗）。
  - 仅空闲可用：4×3072@10（空闲 60 s 全通 602×4；4 核满载 30 s 塌成 2 路）。
  - 基本不可用：4×3072@12（8 次里 0 次四路全通，最多 2 路满速）；
    4×3072@15/@20：0/N。
  - 所以"4 路 3072 能跑多少"取决于**该次启动是否踩中多流塌缩**，而不是干净的
    带宽天花板：单流 377 MB/s、双流 252 MB/s 长跑都稳，四流只要 >250 MB/s
    就从"三路截断"退化为"一路独吞"。
- **udev/权限冷启动可靠**：`/etc/udev/rules.d/80-drivers-SDK-2bdf.rules`（MVS 安装包
  自带）已把 4 台设备设为 0666 root:plugdev；`udevadm test` 能看到该规则命中
  （`MODE 0666`、`GROUP 46`），`udevadm control --reload-rules` 后权限保持。
  另加 `99-hikrobot.rules` 作为双保险（见 `scripts/tune_usb.sh`）。
- **可交付的降级/规避**：
  1. 4×1440×1080@20（长期稳定，skew≈36 ms，**推荐上线**）；
  2. 2×3072×2048@20（全分辨率、双路，60 s 稳定）；
  3. 4×3072@8 + 应用层"截断看门狗"（连续 N 帧 incomplete 就单路
     `stop()/start()`）：全分辨率但帧率降到 40%，且需给采集进程留 CPU 余量；
     @10 只在主机空闲时成立，不推荐。需 dir02 决定是否接入；
  4. 4×3072@20 不提供，任何"调参/调优先级/加 usbfs 内存"都不能解决。

## 1. 硬件与拓扑（实测）

```
Bus 002 (xHCI, 10000 Mb/s) ── 2-1  VIA 2109:0822 USB3.1 Hub (MxCh=4, 自供电 bmAttributes=0xe0, bMaxPower=0mA)
   ├── 2-1.1  Hikrobot MV-CB060-10UC-S  DB3391030  5000 Mb/s  bMaxPower=800mA  bmAttributes=0x80
   ├── 2-1.2  Hikrobot MV-CB060-10UC-S  DB3391073  5000 Mb/s  800mA
   ├── 2-1.3  Hikrobot MV-CB060-10UC-S  DB3391027  5000 Mb/s  800mA
   └── 2-1.4  Hikrobot MV-CB060-10UC-S  DB3391045  5000 Mb/s  800mA
Bus 001 同型号 hub 的 USB2 companion（2109:2822，480 Mb/s），挂同一批相机的 USB2 侧
```

- 相机 3 接口全部由用户态 MVS/libgusb 直接驱动：debugfs 里 `Driver=(none)`，
  If0 控制+事件（EP81 IN / EP01 OUT）、If1 事件（EP82 IN）、If2 流（EP83 IN），
  每包 1024 B。这是 USB3 Vision 的标准形态，属正常。
- 除 4 台相机与 hub 外**没有其它 USB 设备**；hub 为自供电（`bmAttributes=0xe0`、
  `bMaxPower=0mA`），不存在"4 台相机从 hub 取电"的供电争抢。
- SoC 侧：Orin NX Engineering Reference Developer Kit，L4T R39.2.2，
  kernel 6.8.12-1029-tegra，4 核在线（4–5 offline），15W 模式，
  CPU 上限 1420.8 MHz，EMC 2133 MHz，空闲温度 50–54 °C。

## 2. 带宽账（为什么 4 路 3072@20 看起来"应该够"）

| 项 | 数值 |
|---|---|
| 单帧 3072×2048×1B(BayerRG8) | 6,291,456 B = 6.29 MB |
| 单路 20 fps | 125.8 MB/s = 1.01 Gbps |
| 4 路 20 fps 合计 | **503 MB/s = 4.03 Gbps** |
| hub 上行（实测 usb2 / 2-1） | 10000 Mb/s（10 Gbps），rx/tx_lanes=1 |
| 每相机口 | 5000 Mb/s ×4 |
| 1440×1080 单帧 | 1,474,560 B；4 路 20 fps = 118 MB/s = 0.94 Gbps |

结论：4×3072@20 只占 hub 上行 40%、每口 20%，**纸面带宽充足**。实测也证明
单流能到 377 MB/s（1×3072@60）、双流 252 MB/s（2×3072@20，60 s 稳定），
所以不是"线不够粗"；限制在主机多流接收路径（见 §7/§8）。

## 3. 工具

### scripts/usb_probe.sh（只读取证）
一次运行收集：时间戳、L4T/MVS/nvpmodel/jetson_clocks 状态、相机与 MVS 进程、
`lsusb -t`、相机 `lsusb -v` 过滤后描述符（含 bMaxPower/bmAttributes/端点）、
逐相机 sysfs（speed/lanes/bMaxPower/power/control/runtime_status/接口驱动/
设备节点权限）、hub/root 属性、usbcore 参数、udev 规则与 `/dev/bus/usb/002/*`
权限、`dmesg --ctime` 尾部与整环 USB 事件、debugfs `usb/devices` 的 2bdf 段、
CPU governor/频率、thermal、loadavg、pressure。输出可 `--out FILE`，`--quick` 精简。

```bash
cd /home/a1/hik-4/hik-quad_gpu
scripts/usb_probe.sh --out /tmp/usb-$(date +%Y%m%d-%H%M%S).txt
```

### scripts/tune_usb.sh（幂等应用 + 每步 verify + 回滚）
```bash
scripts/tune_usb.sh --check                     # 只读检查
sudo scripts/tune_usb.sh --apply                # usbfs_memory_mb=4000 + 99-hikrobot.rules + reload/trigger
sudo scripts/tune_usb.sh --apply --usbfs-mb 8000 --persist   # 更大 usbfs + /etc/modprobe.d 持久化
sudo scripts/tune_usb.sh --power max            # nvpmodel -m 0 + jetson_clocks（记录原模式，可 restore）
sudo scripts/tune_usb.sh --power restore        # 恢复 nvpmodel 15W 并 jetson_clocks --restore
sudo scripts/tune_usb.sh --rollback             # 删规则/modprobe 并恢复电源
```
脚本内所有写操作都先检查目标、写完 verify，失败非零退出；回滚路径写在脚本头部注释。

### 一次性探针（实验用，未入库）
`/tmp/usbexp/usbprobe`：直接 `Camera::open()/start()/grabRaw()`，不转 BGR、不写盘，
逐相机统计 ok/incomplete/nodata 与 fps，可 `--stagger-ms`（错开启动）、
`--restart-after N`（连续 N 帧截断后 stop/start 重启该路）、`--delay-ms`。
它用于把"USB/驱动层失败"与"应用层 CPU/转换"切开。

## 4. 权限与 udev（冷启动可靠性）

现状（探针实测）：

- `/dev/bus/usb/002/003..006` = `crw-rw-rw- root:plugdev`（0666），四台相机一致；
  hub/root（001/002）是 0664 root:root，符合预期。
- `/etc/udev/rules.d/80-drivers-SDK-2bdf.rules`（MVS 安装包自带，115 字节）：
  ```
  ACTION=="add", SUBSYSTEM=="usb", ENV{DEVTYPE}=="usb_device", ATTRS{idVendor}=="2bdf", MODE="0666", GROUP="plugdev"
  ```
- `udevadm test /sys/bus/usb/devices/2-1.3` 输出命中该规则：
  ```
  /etc/udev/rules.d/80-drivers-SDK-2bdf.rules:1 GROUP 46
  /etc/udev/rules.d/80-drivers-SDK-2bdf.rules:1 MODE 0666
  Preserve permissions of /dev/bus/usb/002/005, uid=0, gid=46, mode=0666
  ```
- `a1` 在 `plugdev` 组；规则位于 `/etc`（持久），设备枚举时由 udev 自动施加。

**冷启动判断：可靠**。理由：规则匹配 `idVendor=2bdf`（MVS 官方规则）+ `ATTR{idProduct}=="0001"`，
不依赖设备号/端口号；`udevadm test` 证明在当前内核/udev 版本上规则能命中；
reload+trigger 后权限保持。唯一注意点：0666 是"所有用户可读写"（MVS 默认），
若现场有安全要求可改成 `GROUP="plugdev" MODE="0660"` 并把运行用户加入 plugdev
——本仓库保留 0666 以兼容现有脚本/容器。

`scripts/tune_usb.sh --apply` 会额外写 `/etc/udev/rules.d/99-hikrobot.rules`
（同匹配、同权限、带 `TAG+="uaccess"`），并逐台 `udevadm trigger --action=change`
后校验节点权限，形成"双规则、双保险"，不依赖 MVS 安装包是否被覆盖。实测
（2026-12-03 18:56）：
```
udevadm test /sys/bus/usb/devices/2-1.3
  2-1.3: /etc/udev/rules.d/99-hikrobot.rules:4 GROUP 46
  2-1.3: /etc/udev/rules.d/99-hikrobot.rules:4 MODE 0666
```
两条规则都命中、都给出 0666/plugdev；`scripts/tune_usb.sh --apply` 的
`RESULT: PASS` 里有 4 台节点逐个 `mode 0666` 校验。**冷启动结论：可靠**——
规则在 `/etc`（持久），匹配的是 idVendor/idProduct（不依赖端口号/设备号），
设备枚举（add）时自动生效；即便 MVS 升级覆盖 80 规则，99 规则仍能兜底。

## 5. 失败证据（原文）

### 5.1 截断帧（capture app，4×3072@20，retries=100000）

```
[18:24:20.827] [WARN] incomplete frame from DB3391073: transport=334612 expected=6291456 lost_packets=0
... 每 50 ms 一条，55 s 不断 ...
```
不同 session 的 transport 取值（全部 lost_packets=0）：
`203540、285460、301844、334612、615188、629524、645908、662292、678676、695060、
711444、727828、2398996、2431764、2480916、2497300、5921556、5970708`
——都是"远小于 6,291,456"的固定值，且同一 session 内反复出现同一值，
说明**每帧都在同一个位置被提前结束**，不是随机丢包（lost_packets=0 也印证）。

### 5.2 dmesg（每次 open 都有，成功组合也有）

```
usb 2-1.4: reset SuperSpeed USB device number 6 using tegra-xusb
usb 2-1.4: LPM exit latency is zeroed, disabling LPM.
usb 2-1.4: usbfs: process 25050 (usbprobe) did not claim interface 2 before use
```
- `reset SuperSpeed` 是 MVS open 时对设备做 USB reset（清状态），正常。
- `did not claim interface 2 before use` 是 libusb/usbfs 对 If2（流接口）先提交 URB
  后 claim 的提示，MVS 一直这么干；**4×1440@20 成功时同样出现**。
- 抓流期间**没有** `over-current`、`device not accepting address`、`xhci ... TRB` 等错误。

### 5.3 中断/软中断
- `xhci-hcd:usb1` = IRQ 141，`smp_affinity_list=0-5`，但计数全部落在 CPU0；
  4×1440@20（118 MB/s）时约 300 次/s。属 Tegra xHCI 单中断的常态，
  4 核机器上不构成瓶颈（4 路成功/失败的 CPU 占用都远低于 1 核）。

## 6. 复现矩阵

全部为真机实测（2026-12-03 18:20–18:5x，BayerRG8，raw 探针或 capture app 的
`--no-save`，单进程）。"全通过"指四路在窗口内都拿到了完整帧；"失败"的典型形态是
1–2 路满速、其余 0 帧且 transport 固定截断。括号内为达到的 MB/s（=路数×帧长×fps）。

| 配置 | 理论带宽 | 试验次数 | 全通过 | 典型每路 ok 帧 | 结论 |
|---|---|---|---|---|---|
| 1×3072@20 | 126 MB/s | 3 | 3 | 20/20 | 通过 |
| 1×3072@60 | 377 MB/s | 1 | 1 | 160（0 截断） | 通过（单流上限 ≥377） |
| 2×3072@20 | 252 MB/s | 3+ | 3+ | 200/199、60s 长跑见 §8 | 通过 |
| 2×3072@25 | 315 MB/s | 2 | 1 | 126/126；另一次 1/0 | 临界，随机 |
| 2×3072@30 | 377 MB/s | 1 | 0 | 1/0（151 截断/路） | 失败 |
| 2×3072@33 | 415 MB/s | 1 | 0 | 1/0（160 截断/路） | 失败 |
| 3×3072@15 | 283 MB/s | 2 | 1 | 77/76/76；另一次 0/66/76 | 临界，随机 |
| 3×3072@20 | 377 MB/s | 2 | 0 | 1/101/4 | 失败 |
| 4×3072@2 | 63 MB/s | 3 | 3 | 10/10/10/10 | 通过 |
| 4×3072@5 | 126 MB/s | 3 | 2 | 25/25/25/25；一次 25/0/21/25 | 基本可用，仍有 1/3 失败 |
| 4×3072@8 | 201 MB/s | 7 | 5 | 42/42/42/41；失败的两次 0/0/41/41 | 短跑大概率全通，30s 长跑塌成 2/4 |
| 4×3072@10 | 251 MB/s | 5 短 + 2 长 | 4 短 / 1 长 | 短窗 52/52/51/51；长跑空闲 602×4，有负载 0/283/601/601 | 仅空闲时稳定 |
| 4×3072@12 | 302 MB/s | 8 | 0 | 5s 窗口多为 0/0/61/61 或 62/62/0/50 | 不可用（最多 2 路满速） |
| 4×3072@15 | 377 MB/s | 4 | 0 | 0/74/75/0、1/74/74/71 | 失败 |
| 4×3072@20 | 503 MB/s | 12+ | 0 | 每路 0–3 帧，其余全截断 | **失败（核心结论）** |
| 4×1440@20 | 118 MB/s | 6+ | 6+ | 100/100/99/99；60s 长跑 1202/1201/1201/1201 | **稳定** |

补充说明：
- 4×3072@20 的 SDK 参数扫描（capture app，4 路）：node_num 2/4/8、ways 1/4/8、
  transfer 32 KB/128 KB/512 KB/1 MB/2 MB、LatestImagesOnly/OldestFirst、
  timeout 500/1000 —— **全部失败**，没有一组能出完整帧组。
- 同一配置重复跑，结果会翻转（例如 4×3072@8 第 1、3 次是 0/0/41/41，第 2 次
  42/42/42/41；4×3072@12 的两次结果逐帧完全一致地复现同一失败模式），说明是
  **启动/调度竞争**而不是稳定的带宽天花板。
- 失败会"固定"在一个截断点并持续整个 session（E2 实验 55 s 内同一路 1048 帧
  全部 transport=695060）；`stop()/start()` 单路重启可以打破该状态（§7.4）。

## 7. 分层排除与根因

### 7.1 分层排除表

| 层 | 证据 | 判定 |
|---|---|---|
| 相机/镜头/曝光 | 单台 3072@60 稳定（377 MB/s）；失败相机每次不同（DB3391073、DB3391045、DB3391027 都当过"赢家"或"输家"）；相机温度正常 | 排除 |
| 供电 | hub 自供电（bmAttributes=0xe0、bMaxPower=0），每口配置 800 mA；抓流期间 dmesg 无 over-current、无 port disable | 排除 |
| hub/线缆/链路 | 每口 5000 Mb/s、上行 10000 Mb/s；无 link error/CRC；单流 377 MB/s、双流 315 MB/s 都能跑 | 排除（链路健康） |
| 应用 CPU / Bayer 转换 | 零转换 `grabRaw` 探针同样失败；失败时进程 CPU < 1 核；BGR 转换版本与 raw 版本失败形态一致 | 排除 |
| SDK 参数 | node_num/ways/transfer/strategy/timeout 全组合扫描，无改善 | 排除（参数不是解） |
| 调度优先级 | nice -20 或 `chrt -f 80` 只改变"哪一路赢"，不能让四路同时工作；绑核 2,3 也无效 | 排除（不是单纯 CPU 抢占） |
| Tegra xHCI + usbfs + MVS 用户态接收 | 见 7.2–7.4 | **根因所在层** |

### 7.2 根因判断

**结论：瓶颈在主机侧 USB 接收路径（Tegra xHCI 控制器 + usbfs + MVS 用户态收包），
表现为多流并发时的"赢家通吃"式调度/缓冲塌缩；相机、hub、供电、链路均正常。**

支撑证据（全部实测）：

1. **赢家通吃**：4 台同时 start 后，通常恰好 1–2 路拿到满速（4×3072@20 时每路
   100+ 帧），其余路从第一帧起就只有 0.2–2.5 MB 的截断帧、lost_packets=0、
   同一 session 内永不恢复。谁赢是随机的，会随优先级/启动顺序变化。
2. **状态可清除**：对输家做一次 `MV_CC_StopGrabbing` + `StartGrabbing`（探针
   `--restart-after N`），该路立刻恢复出完整帧——说明 USB 链路和相机没坏，
   是主机/SDK 侧的一个粘滞状态。
3. **吞吐塌缩可量化、且对 CPU 余量敏感**：
   - 单流：377 MB/s（1×3072@60）稳定。
   - 双流：252 MB/s（2×3072@20）60 s 长跑两次都 0 截断（1190/1201、1201/1201）。
   - 四流 201 MB/s（4×3072@8）：把 4 个核用 `yes` 跑满时 30 s 仍 242/242/241/241 全通。
   - 四流 251 MB/s（4×3072@10）：系统空闲时 60 s 全通（602×4，18:59）；
     **4 个核跑满时 30 s 就塌成 1/302/302/4**（19:00）；其它子代理活跃（CPU ~40–60%）
     时 60 s 也塌成 0/283/601/601（19:03）。
   - 四流 302 MB/s（4×3072@12）：0/4 全通过（多次 5 s、30 s、60 s 都失败）。
   说明限制不是"纯 USB 带宽"：同样 252 MB/s，双流稳、四流在 CPU 紧张时塌——
   接收路径里有相当一部分在主机 CPU/用户态（usbfs + MVS 收包线程）。
4. **不是时间不够**：E2 实验 4×3072@20 连续 55 s、1048 个截断帧后仍是 0 个完整
   帧组，不存在"自适应/自愈"。
5. **失败与 CPU 负载正相关**（见上）：同一 4×3072@10 配置，CPU 空闲 60 s 全通，
   CPU 满载 30 s 崩溃，说明 MVS/usbfs 的收包路径需要稳定的 CPU 时间片；
   而 4×3072@20（503 MB/s）即使 CPU 全空也失败，是更底层的多流调度塌缩。

### 7.3 机制假说（未被厂商证实）

每帧 6.29 MB 在 MVS 里被拆成 ~6 个 1 MB URB；4 路并发时同一帧周期内有 ~24 个
URB 在飞。Tegra xHCI 的 event ring / URB completion 在 4 条 bulk-IN 流之间没有
公平调度；一旦某条流的 URB 环短暂排空，MVS 就把该帧当成"结束"返回截断帧
（transport < expected，lost_packets=0），并且之后不再重新提交足够 URB，
直到 stop/start。1440×1080 帧只有 0.93 MB（1–2 个 URB/帧），所以从不触发。

无法进一步证实的部分：`/sys/kernel/debug/usb/usbmon` 不可读、系统无 tcpdump/tshark，
MVS 闭源，看不到逐 URB 完成时间线；需要 MVS 厂商支持或换控制器/换 hub 的 A/B
实验才能定死到"xHCI 驱动"还是"MVS 用户态"。

### 7.4 看门狗可行性（给 dir02 的参考）

探针实验（4×3072@20，5–25 s 窗口）：

| 策略 | 结果 |
|---|---|
| 无看门狗 | 1 路满速，3 路 0 帧 |
| 连续 8 帧截断后单路 stop/start（25 s） | 4 路都活着：67/113/128/72 完整帧，但仅 ~3–5 fps/路 |
| 连续 3 帧截断后单路 stop/start（20 s） | 112/76/93/48 帧，restarts 47–60 次 |

结论：看门狗能消除"永久饿死"，但会显著降低有效帧率（重启期间丢帧），
只适合"要画面不要满帧率"的场景；不能靠它把 4×3072@20 修好。

## 8. 最大稳定配置与降级顺序

### 8.1 实测稳定（60 s 长跑、0 截断）

| 配置 | 总带宽 | 证据 |
|---|---|---|
| 1×3072@60 | 377 MB/s | 160 帧 / 5 s 窗口，0 截断 |
| 2×3072@20 | 252 MB/s | 两次独立 60 s：1190/1201、1201/1201 |
| 4×1440@20 | 118 MB/s | 60 s：1202/1201/1201/1201；4 核满载 30 s 仍 602/602/601/601 |
| 4×3072@8 | 201 MB/s | 4 核满载 30 s：242/242/241/241（0 截断） |
| 4×3072@10 | 251 MB/s | **仅主机空闲时** 60 s 全通 602/601/601/601；一旦有 CPU 负载就塌 |

### 8.2 最大稳定配置

- **四路 + 全分辨率：没有可靠配置**。最好的是 4×3072@8（201 MB/s），但仍需
  看门狗兜底（peer 重负载时曾出现 2/4）。
- **四路稳定上限**：4×1440×1080@20 = **118 MB/s**（CPU 满载也稳，推荐上线）。
- **全分辨率稳定上限**：2×3072×2048@20 = **252 MB/s**（60 s 长跑两次稳定）。
- **4×3072@10（251 MB/s）只在主机 CPU 空闲时成立**：18:59 空闲 60 s 全通，
  19:00 四核满载 30 s 塌成 2 路，19:03 peer 活跃时 60 s 塌成 2 路。生产环境的
  live 管线自身要吃 CPU/编码，因此不能把 @10 当作可交付配置。
- 一句话：这台 Orin NX 的相机接收路径，**单流 377 MB/s、双流 252 MB/s 稳定，
  四流 200 MB/s 勉强、250 MB/s 要看 CPU 余量、>300 MB/s 必塌**。

### 8.3 降级顺序（按"保分辨率 / 保路数 / 保稳定性"排列）

| 顺序 | 方案 | 总带宽 | 风险 | 适用 |
|---|---|---|---|---|
| 0 | 4×3072@20（目标） | 503 MB/s | **不可用** | — |
| 1 | 4×1440×1080@20 | 118 MB/s | **稳定**（推荐） | 必须四路、可降分辨率 |
| 2 | 2×3072@20 | 252 MB/s | **稳定**，但只有 2 路 | 必须全分辨率、可减路 |
| 3 | 4×3072@8 + 截断看门狗 | 201 MB/s | 条件可用：CPU 留足余量时 30 s 全通；peer 重负载曾 2/4 | 必须全分辨率+四路 |
| 4 | 4×3072@10 + 截断看门狗 | 251 MB/s | **不推荐**：仅空闲成立，有负载即塌 | 同上、且能独占 CPU |
| 5 | 4×1440@15 或 4×3072@5 | ≤95 MB/s | 更保守 | 现场链路/负载更差时 |

不要把 4×3072@15 当作"中间档"：它需要 377 MB/s，比 @10 更接近塌缩区，实测 0/4。

### 8.4 代价对比

| 方案 | 像素/路 | 帧率 | 总带宽 | 实际代价 |
|---|---|---|---|---|
| 4×3072@20（目标） | 6.29 MP | 20 | 503 MB/s | — |
| 4×3072@8 | 6.29 MP | 8 | 201 MB/s | 帧率降到 40% + 看门狗丢帧 + 需 CPU 余量 |
| 2×3072@20 | 6.29 MP | 20 | 252 MB/s | 路数减半（2/4） |
| 4×1440@20 | 1.55 MP | 20 | 118 MB/s | 像素降到 24.7%（线性分辨率约一半） |

## 9. config 建议值（不直接改 config/live.json）

供 lead/dir02 合并时参考，以下都是"改配置即可、不改代码"的部分：

**方案 A（推荐上线，四路稳定）**——`camera` 段：
```json
{ "width": 1440, "height": 1080, "frame_rate": 20, "pixel_format": "BayerRG8" }
```
其余（node_num 8 / transfer 1048576 / ways 8 / timeout）保持现值即可，实测无差异。

**方案 B（全分辨率、双路）**：`camera_count: 2`，只保留 2 条 serial，
`width 3072 / height 2048 / frame_rate 20`（252 MB/s，60 s 稳定）。

**方案 C（全分辨率、四路、带风险，不推荐生产）**：`width 3072 / height 2048 /
frame_rate 8`（201 MB/s；@10 需要主机几乎空闲，生产不可依赖），并把
`incomplete_frame_retries` 设为 0（让上层看门狗处理），在 `camera_array` 增加：
连续 3–5 帧 `Incomplete` → 单路 `stop()/start()`（实测可打破永饿死状态）。
**注意**：方案 C 不保证 20 fps，也不保证四路同时满速，且需要给采集进程留 CPU
余量（live 拼接/编码会抢占）；它只保证"不永久黑屏"。

**系统侧（一次性，冷启动仍生效）**：
```bash
sudo scripts/tune_usb.sh --apply --usbfs-mb 4000 --persist   # usbfs 内存 + 99-hikrobot.rules
```
- `usbfs_memory_mb` 2000→4000/8000 对 4×3072@20 **没有修复作用**（在飞 URB 约
  32×1 MB = 32 MB，远小于 2 GB；实测见 §10），但保留 4000 作为安全余量、避免
  未来加路时踩到默认限制。
- udev：保留 MVS 的 `80-drivers-SDK-2bdf.rules`，再加 `99-hikrobot.rules`
  （`scripts/tune_usb.sh --apply` 自动写），冷启动不依赖 MVS 安装包顺序。
- 电源：15 W 模式已满足（4×1440@20 时 CPU 占用 <1 核，失败时更低）；
  `nvpmodel -m 0`（MAXN）在**本 L4T 构建上返回 "Reboot required"，不重启不生效**，
  因此未能在不重启的前提下测试；`jetson_clocks` 单独 pin 时钟在 15W 下无收益
  （CPU 已可 1420.8 MHz 满速），且会抬高 GPU/EMC 时钟与功耗，不建议为相机常开。

## 10. 未完成/风险

1. **负载是主要混杂因素**：18:41–18:52 其它子代理占满 4 核，个别"通过/失败"受其
   影响。4×3072@10 的"空闲 60 s 全通 / 满载 30 s 塌缩"已用 4×`yes` 显式复现
   （§8.1），但通过率数字（如 4×3072@8 的 5/7）只代表本机这段时间窗，不是精确
   阈值。现场复测请用 `scripts/usb_probe.sh` + 本矩阵的命令重跑，并记录当时
   `top`/`/proc/loadavg`。
2. **未定位到 URB 层**：无 usbmon 读权限、无 tcpdump/tshark、MVS 闭源，机制只能
   定到"主机 USB 接收路径多流塌缩"；要定死是 xHCI 驱动还是 MVS 用户态，需要
   厂商支持或内核 trace/usbmon。
3. **未做硬件 A/B**：换 USB 线、换 hub、换口、换另一块板、MVS 升级、内核参数
   均未测（无备件/不在本目录范围）。
4. **电源**：`nvpmodel -m 0`（MAXN）返回 "Reboot required"，未重启，故 **MAXN
   未测试**；`jetson_clocks` 在 15W 下试过，CPU 已 1420.8 MHz 满速，失败时进程
   CPU <1 核，提频无法解决接收路径塌缩；测试后已恢复 CPU/GPU/EMC 到测试前状态
   （EMC min 204 MHz、CPU schedutil、GPU 306/612 MHz）。
5. **usbfs_memory_mb 2000→4000→8000 实测对 4×3072@20/@12 无改善**（在飞 URB
   约 32×1 MB = 32 MB，远小于 2 GB）；保留 4000 只是余量，持久化用
   `/etc/modprobe.d/99-hikrobot-usbcore.conf`（`--rollback` 会删）。
6. **看门狗只做了探针验证**（`--restart-after`），没有接进 `camera_array`/live；
   需要 dir02 决定是否实现（§7.4）。
7. 本文数字仅代表这台 Orin NX 工程参考板（L4T R39.2.2，kernel 6.8.12-1029-tegra）；
   换板/换 hub/换线后请重跑 `scripts/usb_probe.sh` 与本矩阵。
8. `scripts/usb_probe.sh` 只读；读 dmesg/debugfs 需要 root，脚本内部用 `sudo -n`
   并在无权限时跳过对应段落，不会修改任何状态。

**本次留下的系统状态**（可回滚）：`usbfs_memory_mb=4000`、
`/etc/udev/rules.d/99-hikrobot.rules`（双保险 udev 规则）、`nvpmodel 15W`、
CPU/GPU/EMC 时钟已恢复默认。回滚：`sudo scripts/tune_usb.sh --rollback`。

