# 标定与烘焙流程

本工程**只消费烘焙产物**，不包含标定算法（内参/外参估计、鱼眼模型拟合、缝求解脚本都留在
`/home/a1/hik-4/avm_pipeline/`）。下图是两侧的边界：

```
   avm_pipeline/tools/avm_build.py               avm_seam（本工程）
   ───────────────────────────────               ────────────────────────
   intrinsics.yml + extrinsics.yml ──┐
   geom    → lut.bin                 │
   weights → weight.bin              ├──────────→  avm_stitch --static
   gain    → gain.json               │             avm_bench --static
   seam    → seam.json, weight.bin   │
   pack    → 自包含 run 目录 ────────┘
                                     │
   seam 能量标定 → seam_energy_norm.json ────────→  avm_stitch --dynamic
   静态视差场   → seam_disparity.bin  ┘
```

## 1. 一条 run 目录长什么样

```
<run_id>/
  camera_0/ … camera_3/
    intrinsics.yml        # 必须：鱼眼模型 + K/D + width/height
    extrinsics.yml        # 必须：R_cw / T_cw
    lut.bin               # 必须（方案 A/B 都要）：3072×768 mapx/mapy
    weight.bin            # 必须：静态烘焙权重
    weight_motion.bin     # 可选：动态羽化双权重集
    gain.json             # 必须：逐相机 3 通道增益
  seam.json               # 必须（方案 B）：4 条缝的烘焙路径 + 能量元数据
  seam_energy_norm.json   # 必须（方案 B，验收口径）：固定归一化常数
  seam_disparity.bin      # 可选（方案 B）：静态视差场，缺省时 w_disparity 项为 0
  manifest.json           # 建议：来源 commit / 参数 / md5，便于复现
```

现役 run：`/home/a1/hik-4/avm_pipeline/20261211-0120_dynenergy_v1`
（与 `20261211-0015_seamrebake_v1` 的权重逐位相同；8080 生产线用的是同一份标定的孪生 run）。

## 2. 用 avm_pipeline 烘焙（在 `/home/a1/hik-4` 下）

```bash
cd /home/a1/hik-4

# ① 几何：由标定 YAML 生成 LUT + 基线权重
python3 avm_pipeline/tools/avm_build.py geom \
    --calib Calibration/<calib_dir> --run-id <YYYYMMDD-HHMM_name>

# ② 增益：由渲染出的相机全景估计逐相机 3 通道增益
python3 avm_pipeline/tools/avm_build.py gain --run <run_id> --frames data/audit-1840

# ③ 缝：解 4 条缝并烘焙 seam 权重
python3 avm_pipeline/tools/avm_build.py seam --run <run_id> \
    --frames data/audit-1840 --corridor-px 192

# ④ 打包成自包含 run 目录（缺文件会在这里报错，而不是运行时）
python3 avm_pipeline/tools/avm_build.py pack --run <run_id>

# ⑤ 复现自检：用打包产物渲染一帧并对比已发布结果
python3 avm_pipeline/tools/avm_build.py selfcheck --run <run_id>
```

每个子命令的完整参数用 `--help` 查。`avm_build.py` 的输出 run 目录即可直接喂给
`avm_stitch --calib`。

## 3. 用 avm_eval.py 算指标

```bash
python3 avm_pipeline/tools/avm_eval.py \
    --run <run_id> --frames data/audit-1840 \
    --baseline 20261211-0120_dynenergy_v1 \
    --out /tmp/avm_eval
# 产物：/tmp/avm_eval/<run_id>/{<run_id>_metrics.json,<run_id>_README.md}
```

* `--frames` **必须显式给**：既不写 `--frames` 也不是 `--run/frames` 时，脚本报错退出（exit 2），
  **不会**回退到别的帧集。这是 2026-12 的一次事故后加的硬约束（见 [metrics.md](metrics.md)）。
* `--baseline` 只提供 M6 真值和差值列，不改变 M1/M1*/M2/M7 的参考带（参考带永远来自被评 run 自己的权重）。

## 4. 本工程侧的验收命令

```bash
# 静态：与旧实现逐位一致（--no-gain 对齐旧 hik_quad_stitch 语义）
avm_stitch --calib <run> --input data/audit-1840 --out /tmp/ref.png --static --no-gain

# 动态：必须有 CUDA，且必须显式给帧数（≥2）
avm_stitch --calib <run> --input data/audit-1840 --out /tmp/dyn_%04d.png \
           --dynamic --config config/dynamic-3072x768.json --frames 60
```

## 5. 常见坑

* **LUT 与分辨率绑定**：`lut.bin` 是 3072×768 的固定尺寸；换输出分辨率/换镜头必须重新 `geom`。
  引擎在 configure 阶段会校验 mapx/mapy 的最大值不超过源图尺寸，超了直接报错（避免边缘色泄漏）。
* **weight.bin 不是逐相机归一**：每像素 4 相机和为 1，单相机总量 ≈ 覆盖面积占比。因此
  `require_normalized_weights` 保持 false（默认），打开会让 GPU 引擎拒绝启动。
* **动态缝依赖 run 里的 norm/disparity**：缺 `seam_energy_norm.json` 会退回逐帧归一化（可跑但指标不可比）；
  缺 `seam_disparity.bin` 只关掉 tear 项，不致命。
* **不要边跑边烘焙**：烘焙会改 run 目录文件；正在跑的 8080 进程读的是旧句柄，但重启后会读到新权重。
  烘焙请用新 run_id，不要原地改现役 run。
