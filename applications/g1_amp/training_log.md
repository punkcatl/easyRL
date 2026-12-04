# G1 AMP Training Log

Paper-faithful AMP reproduction on Unitree G1 (mjlab). Design: `docs/design/amp/spec.md`, plan: `docs/design/amp/plan.md`. Every round is logged here **before** it starts.

## Data (Task 2, 2026-12-04)

**Source:** LAFAN1 G1 retargeting (`lvhaidong/LAFAN1_Retargeting_Dataset`, folder `g1/`), 40 CSV clips at 30 fps. License CC BY-NC-ND 4.0: stored outside the repository.

| Location | Content |
|----------|---------|
| `~/Desktop/myRL/data/lafan1_g1/raw/` | 40 original CSVs (87 MB) |
| `~/Desktop/myRL/data/lafan1_g1/npz/` | 40 mjlab motion npz files at 50 Hz |

**Conversion:** `python -m g1_amp.motion.convert_lafan`. Reproduces mjlab's `csv_to_npz.py` (30 → 50 fps lerp/slerp, `torch.gradient` velocities, SO(3) central difference) and computes body states with plain MuJoCo on mjlab's G1 tracking scene. A test checks body poses and velocities against an mjlab (mujoco-warp, CPU) simulation to within 2e-4. All 40 clips convert in about 30 s.

**Total duration: 2.451 h**, matching the 2.45 h of LAFAN1 used in the SuperMimic paper. Clips with the same take name have identical lengths across subjects.

**Root speed** (horizontal pelvis speed, 1 s moving average, m/s):

| Clip | Duration (s) | Mean | p10 | p50 | p90 | Max |
|------|--------------|------|-----|-----|-----|-----|
| run1_subject2 | 237.8 | 1.21 | 0.21 | 1.11 | 2.25 | 3.23 |
| run1_subject5 | 237.8 | 1.53 | 0.89 | 1.52 | 2.27 | 3.26 |
| run2_subject1 | 244.8 | 1.39 | 0.32 | 1.43 | 2.40 | 3.73 |
| run2_subject4 | 244.8 | 1.51 | 0.50 | 1.43 | 2.63 | 3.94 |
| sprint1_subject2 | 273.1 | 0.97 | 0.06 | 0.36 | 3.00 | 3.98 |
| sprint1_subject4 | 273.1 | 0.96 | 0.01 | 0.23 | 3.30 | 4.34 |
| walk1_subject1 | 261.3 | 0.51 | 0.18 | 0.42 | 1.12 | 1.49 |
| walk1_subject2 | 261.3 | 0.77 | 0.15 | 0.81 | 1.25 | 1.65 |
| walk1_subject5 | 261.3 | 0.77 | 0.24 | 0.86 | 1.13 | 1.38 |
| walk2_subject1 | 238.2 | 0.56 | 0.12 | 0.50 | 1.09 | 2.42 |
| walk2_subject3 | 238.2 | 0.48 | 0.09 | 0.39 | 0.92 | 2.48 |
| walk2_subject4 | 238.2 | 0.50 | 0.20 | 0.46 | 0.88 | 2.09 |
| walk3_subject1 | 246.6 | 0.31 | 0.09 | 0.29 | 0.55 | 0.76 |
| walk3_subject2 | 246.6 | 0.63 | 0.10 | 0.65 | 1.12 | 2.10 |
| walk3_subject3 | 246.6 | 0.23 | 0.08 | 0.23 | 0.38 | 0.73 |
| walk3_subject4 | 246.6 | 0.51 | 0.05 | 0.50 | 0.78 | 2.74 |
| walk3_subject5 | 246.6 | 0.71 | 0.19 | 0.76 | 1.14 | 1.47 |
| walk4_subject1 | 163.9 | 0.33 | 0.07 | 0.34 | 0.56 | 0.72 |

**Proposed clip selection (to confirm at review):**

- **E1 (single-clip imitation):** `walk1_subject5`, the steadiest walk (median 0.86 m/s, p10–p90 0.24–1.13 m/s).
- **E2 (Target Heading):** walk1–walk4 and run1–run2, 16 clips, about 64 min. Sprint is left out: its p90 is 3.0–3.3 m/s and its peak 4.3 m/s, well beyond the G1.
- **Target speed `v*`:** `[0.5, 2.0] m/s`. Walking covers the low end, running (median 1.1–1.5, p90 2.2–2.6 m/s) covers the high end.

## Implementation Decisions (Milestones 1–2)

| Item | Decision | Reason |
|------|----------|--------|
| Key bodies in Phi | 4 end-effectors: ankle roll links and wrist yaw links | AMP §5.3 "hands and feet"; mjlab's G1 has no head body |
| Root tilt in Phi | **On** (`include_root_tilt`, 6D normal-tangent) | §5.3 "local rotation of each joint" includes the root free joint, whose rotation in the heading frame is the tilt; without it D cannot see leaning or falling |
| Root height in Phi | Off (`include_root_height`) | Not in the §5.3 list. `variant="mimickit"` turns it on |
| Phi dimension | 82 (6 tilt + 3 + 3 + 29 + 29 + 4×3) | |
| D input normalization | Running mean/std over dataset **and** policy transitions, updated after the iteration's style rewards and before the D update; gradient penalty w.r.t. normalized inputs | Not in the paper; authors' code normalizes. Using both distributions keeps them on a common bounded scale |
| Policy observation | §6.1 link state in the heading frame: 29 relative link positions, 30 × 6D rotations, 30 × linear and angular velocities (447) + goal (3) | Root's own relative position is always zero and omitted. No explicit root height (not in the paper text) |
| Policy / value input normalization | Running mean/std, updated at the end of each iteration | Not in the paper; updating after PPO keeps rollout log-probs and values consistent with the update |
| Early termination | Contact between the ground and any body except the ankle roll/pitch links | §6.3 |
| RSI | 100% of resets from random motion frames | §6.3; the paper has no default-pose fraction |
| Terminal transitions | `auto_reset=False`: Phi(s') and the bootstrap value use the pre-reset state | Avoids pairing a terminal state with the post-reset RSI state |
| Time-out vs. termination | Time-out bootstraps from V(s_T); termination does not | |
| Replay buffer input | 4096 random transitions per iteration into a 1e5 buffer | Paper: 4096 samples per iteration and a 1e5 buffer (~25 iterations of history) |
| Task reward scale | `scale_rewards_by_dt=False` | Eq. 11 in [0, 1], same scale as Eq. 7 |
| Optimizers | SGD, momentum 0.9; actor 1e-4, critic 1e-4, D 2.5e-4; fixed σ = 0.05 | GPU-scale values from MimicKit (spec §6.2) |
| PPO clip | 0.02 (paper) | **Smoke run shows clip fraction ≈ 0.95**: with σ = 0.05 and 29 action dims, almost every sample leaves the ±2% ratio band after the first minibatch. Keep 0.02 for the first E1 run and compare with 0.2 (MimicKit) if learning stalls |

## Rounds

No training yet (the GPU needs a reboot first).

---

# G1 AMP 训练日志

在 Unitree G1（mjlab）上按论文复现 AMP。设计文档：`docs/design/amp/spec.md`，实施计划：`docs/design/amp/plan.md`。每一轮训练都在**开始前**记录在这里。

## 数据（任务 2，2026-12-04）

**来源：** LAFAN1 的 G1 重定向数据（`lvhaidong/LAFAN1_Retargeting_Dataset`，`g1/` 目录），40 个 30 fps 的 CSV 片段。许可证为 CC BY-NC-ND 4.0，因此存放在仓库之外。

| 位置 | 内容 |
|------|------|
| `~/Desktop/myRL/data/lafan1_g1/raw/` | 40 个原始 CSV（87 MB） |
| `~/Desktop/myRL/data/lafan1_g1/npz/` | 40 个 50 Hz 的 mjlab 动作 npz 文件 |

**转换：** `python -m g1_amp.motion.convert_lafan`。复现了 mjlab 的 `csv_to_npz.py`（30 → 50 fps 的线性插值和球面插值、`torch.gradient` 求速度、SO(3) 中心差分），并在 mjlab 的 G1 tracking 场景上用原生 MuJoCo 计算各连杆状态。有一个测试把连杆位姿和速度与 mjlab（mujoco-warp，CPU）仿真的结果对比，误差在 2e-4 以内。40 个片段转换总共约 30 秒。

**总时长：2.451 小时**，与 SuperMimic 论文所用 LAFAN1 的 2.45 小时一致。同名动作在不同演员之间的片段长度相同。

**根节点速度**（骨盆水平速度，1 秒滑动平均，m/s）：

| 片段 | 时长（秒） | 均值 | p10 | p50 | p90 | 最大 |
|------|-----------|------|-----|-----|-----|-----|
| run1_subject2 | 237.8 | 1.21 | 0.21 | 1.11 | 2.25 | 3.23 |
| run1_subject5 | 237.8 | 1.53 | 0.89 | 1.52 | 2.27 | 3.26 |
| run2_subject1 | 244.8 | 1.39 | 0.32 | 1.43 | 2.40 | 3.73 |
| run2_subject4 | 244.8 | 1.51 | 0.50 | 1.43 | 2.63 | 3.94 |
| sprint1_subject2 | 273.1 | 0.97 | 0.06 | 0.36 | 3.00 | 3.98 |
| sprint1_subject4 | 273.1 | 0.96 | 0.01 | 0.23 | 3.30 | 4.34 |
| walk1_subject1 | 261.3 | 0.51 | 0.18 | 0.42 | 1.12 | 1.49 |
| walk1_subject2 | 261.3 | 0.77 | 0.15 | 0.81 | 1.25 | 1.65 |
| walk1_subject5 | 261.3 | 0.77 | 0.24 | 0.86 | 1.13 | 1.38 |
| walk2_subject1 | 238.2 | 0.56 | 0.12 | 0.50 | 1.09 | 2.42 |
| walk2_subject3 | 238.2 | 0.48 | 0.09 | 0.39 | 0.92 | 2.48 |
| walk2_subject4 | 238.2 | 0.50 | 0.20 | 0.46 | 0.88 | 2.09 |
| walk3_subject1 | 246.6 | 0.31 | 0.09 | 0.29 | 0.55 | 0.76 |
| walk3_subject2 | 246.6 | 0.63 | 0.10 | 0.65 | 1.12 | 2.10 |
| walk3_subject3 | 246.6 | 0.23 | 0.08 | 0.23 | 0.38 | 0.73 |
| walk3_subject4 | 246.6 | 0.51 | 0.05 | 0.50 | 0.78 | 2.74 |
| walk3_subject5 | 246.6 | 0.71 | 0.19 | 0.76 | 1.14 | 1.47 |
| walk4_subject1 | 163.9 | 0.33 | 0.07 | 0.34 | 0.56 | 0.72 |

**建议的片段选择（待审阅确认）：**

- **E1（单片段模仿）：** `walk1_subject5`，最平稳的走路片段（中位数 0.86 m/s，p10 到 p90 为 0.24 到 1.13 m/s）。
- **E2（Target Heading）：** walk1 到 walk4 以及 run1 到 run2，共 16 段，约 64 分钟。不用冲刺片段：它的 p90 为 3.0 到 3.3 m/s，峰值 4.3 m/s，远超 G1 的能力。
- **目标速度 `v*`：** `[0.5, 2.0] m/s`。低速端由走路片段覆盖，高速端由跑步片段覆盖（中位数 1.1 到 1.5，p90 为 2.2 到 2.6 m/s）。

## 实现决定（第 1–2 个节点）

| 项目 | 决定 | 原因 |
|------|------|------|
| Φ 中的关键部位 | 4 个末端：双踝 roll 连杆和双腕 yaw 连杆 | AMP §5.3 写的是“手和脚”；mjlab 的 G1 没有头部连杆 |
| Φ 中的根节点倾斜 | **开启**（`include_root_tilt`，6D 法向-切向编码） | §5.3 的“每个关节的局部旋转”包括根节点的自由关节，它在朝向坐标系中的旋转就是倾斜；没有这一项，判别器看不出前倾或摔倒 |
| Φ 中的根节点高度 | 关闭（`include_root_height`） | 不在 §5.3 的列表里。`variant="mimickit"` 时开启 |
| Φ 的维度 | 82（6 倾斜 + 3 + 3 + 29 + 29 + 4×3） | |
| 判别器输入归一化 | 对数据集转移**和**策略转移一起做滑动均值/方差；在本轮风格 reward 算完之后、判别器更新之前更新；梯度惩罚对归一化后的输入求导 | 论文没写；作者代码做了归一化。两种分布一起统计，可以让它们处在同一个有界尺度上 |
| 策略观测 | §6.1 的朝向坐标系连杆状态：29 个相对连杆位置、30 个 6D 旋转、30 组线速度和角速度（447 维）+ 目标（3 维） | 根节点自身的相对位置恒为零，省略。不显式加入根节点高度（论文正文没有） |
| 策略 / 价值网络输入归一化 | 滑动均值/方差，在每轮迭代结束时更新 | 论文没写；在 PPO 之后更新，保证 rollout 的对数概率和价值估计与更新时使用同一套统计量 |
| 提前终止 | 除双踝 roll/pitch 连杆以外的任何部位与地面接触 | §6.3 |
| RSI | 100% 的重置都从随机动作帧开始 | §6.3；论文没有从默认姿态开始的比例 |
| 终止转移 | `auto_reset=False`：Φ(s′) 和自举价值都用重置前的状态 | 避免把终止状态和重置后的 RSI 状态配成一对 |
| 超时与终止 | 超时从 V(s_T) 自举；真正终止不自举 | |
| 回放池写入 | 每轮随机取 4096 条转移写入容量 1e5 的回放池 | 论文：每轮 4096 个样本、回放池 1e5（约 25 轮历史） |
| 任务 reward 尺度 | `scale_rewards_by_dt=False` | 公式 11 取值在 [0, 1]，与公式 7 同一尺度 |
| 优化器 | 带动量 0.9 的 SGD；actor 1e-4，critic 1e-4，判别器 2.5e-4；固定 σ = 0.05 | 取自 MimicKit 的 GPU 规模参数（spec §6.2） |
| PPO 裁剪 | 0.02（论文） | **冒烟测试显示裁剪比例约 0.95**：σ = 0.05、动作 29 维时，第一个 minibatch 之后几乎所有样本的比值都超出 ±2% 的范围。第一次 E1 训练保持 0.02，如果学习停滞，再与 0.2（MimicKit）对比 |

## 训练轮次

尚未训练（需要先重启机器修复 GPU）。
