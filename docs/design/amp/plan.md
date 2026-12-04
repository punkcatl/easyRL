# AMP Reproduction Implementation Plan

**Goal:** Implement AMP (Peng et al., 2021) from the paper on the Unitree G1 in mjlab, and verify it with the experiments in `spec.md` §7.

**Tech stack:** Python 3.11, mjlab 1.4.0, MuJoCo-Warp 3.8.1, PyTorch 2.12 (existing `mjlab` conda env), RTX A4000 16 GB.

**Rule for every task:** write the unit test first, then the code. Each task ends with its tests passing and a short entry in `applications/g1_amp/training_log.md` when it involves training.

---

## Task 0: Environment Check

- Reboot to fix the NVIDIA driver/library mismatch (`nvidia-smi` must work).
- Confirm `mjlab` env imports `mjlab`, `mujoco_warp`, `torch` with CUDA.
- Smoke test: run `g1_mjlab`'s velocity task for 10 iterations.

**Done when:** a short training run completes on the GPU.

## Task 1: Project Skeleton

- Create `applications/g1_amp/` with the layout from `spec.md` §4, `pyproject.toml` (editable install into the `mjlab` env), empty `training_log.md`, and `.gitignore` covering `data/` and `results*/`.
- Extend the G1 config from `g1_mjlab` to all 29 actuated joints.

**Done when:** `pytest applications/g1_amp/tests` runs (no tests yet) and the 29-DoF G1 loads in the mjlab viewer.

## Task 2: Motion Data

- Download the G1 CSVs from LAFAN1 retargeting into `applications/g1_amp/data/raw/` (local only).
- `convert_lafan.py`: wrap mjlab's `csv_to_npz.py` to produce per-clip npz files with joint positions/velocities and body poses/velocities at 50 Hz.
- Measure root-speed distribution per clip; pick the single walk clip (E1) and the locomotion set (E2); record the choice and the speed range in `training_log.md`.
- Visual check of every selected clip in the viewer for foot sliding and ground penetration.

**Tests:** frame count and fps after conversion; finite-difference velocities match stored velocities.

## Task 3: Discriminator Features Φ

- `features.py`: from body/joint states, compute root linear and angular velocity in the local heading frame, joint angles, joint velocities, and key-body positions in the local frame (§5.3).
- The same function must run on simulator states and on motion-library frames, so that dataset and policy transitions are featurized identically.

**Tests:** invariance to world yaw rotation and horizontal translation; dataset frame and simulator state of the same pose give the same Φ.

## Task 4: Motion Library

- `motion_lib.py`: load clips, sample random `(Φ(s), Φ(s'))` pairs at the control step, and sample full states for RSI.

**Tests:** sampled pairs are consecutive frames; RSI states reproduce the clip pose when written into the simulator.

## Task 5: Discriminator, Loss, Gradient Penalty, Style Reward

- `discriminator.py`: MLP 1024-512 ReLU, linear scalar output; LSGAN loss (Eq. 6); gradient penalty on dataset samples w.r.t. features (Eq. 8, `w_gp = 10`).
- `style_reward.py`: Eq. 7; MimicKit variant behind `variant=mimickit` (`spec.md` §6.1).
- `replay_buffer.py`: FIFO buffer of 10⁵ policy transitions.

**Tests:** loss is zero when D outputs +1 on dataset and −1 on policy samples; style reward is 1 at D = 1 and 0 at D ≤ −1; gradient penalty matches a finite-difference check; buffer overwrites oldest entries.

## Task 6: Environment

- `amp_env_cfg.py`: mjlab manager-based env with full-state policy observations (§6.1), RSI from the motion library, early termination on non-foot ground contact, and an observation of Φ for the agent.
- `heading.py`: Target Heading command (resampled per episode) and reward Eq. 11 using the center-of-mass velocity.

**Tests:** a reset from RSI followed by zero actions does not trigger termination immediately; the heading reward equals 1 when the COM velocity matches `v* · d*`.

## Task 7: PPO + AMP Agent

- `networks.py`: policy MLP 1024-512 with fixed diagonal σ; value MLP of the same shape.
- `ppo_amp.py`: Algorithm 1. Collect a rollout, compute `r_S` for every transition, mix `r = w_G r_G + w_S r_S`, push transitions to the replay buffer, update D with `K` dataset and `K` replay samples, then update π and V with PPO (clip 0.02, GAE λ = 0.95).
- Log everything listed in `spec.md` §7.

**Tests:** one full iteration on a tiny env runs end to end; with `w_S = 0` the agent reduces to plain PPO.

## Task 8: Experiment E1 (Single-Clip Imitation)

- Update `training_log.md` first (config, clip, expectations).
- Train with `w_G = 0`, γ = 0.95.
- Evaluate: 10 s episodes without falling, discriminator accuracy, video.

## Task 9: Experiment E2 (Target Heading)

- Update `training_log.md` first.
- Train with the locomotion set, `w_G = w_S = 0.5`, γ = 0.99.
- Evaluate: normalized task return; gait vs. target speed (stride frequency and flight phase at low vs. high `v*`); video.

## Task 10: Experiment E3 (Ablations) and E4 (Comparison)

- E3: rerun E2 with (a) `w_gp = 0`, (b) `variant=mimickit`, (c) replay buffer disabled.
- E4: compare with `g1_mjlab` round 17 on velocity-tracking error, joint-velocity smoothness, and upper-body motion; side-by-side video.

## Task 11: Documentation

- `applications/g1_amp/docs/`: theory notes (derivation of Eq. 6–8, why LSGAN and the gradient penalty help), the deviation table, and the results of E1–E4. Bilingual.

## Execution Order

`0 → 1 → 2 → 3 → 4 → 5 → 6 → 7 → 8 → 9 → 10 → 11`. Tasks 3 and 5 can proceed in parallel once Task 2 is done.

---

# AMP 复现实施计划

**目标：** 按论文在 mjlab 中用 Unitree G1 实现 AMP（Peng et al., 2021），并用 `spec.md` §7 中的实验验证。

**技术栈：** Python 3.11、mjlab 1.4.0、MuJoCo-Warp 3.8.1、PyTorch 2.12（使用现有的 `mjlab` conda 环境），RTX A4000 16 GB。

**每个任务的规则：** 先写单元测试，再写代码。每个任务以测试通过结束；涉及训练的任务，要在 `applications/g1_amp/training_log.md` 中简要记录。

---

## 任务 0：环境检查

- 重启机器，修复 NVIDIA 驱动和用户态库版本不匹配的问题（`nvidia-smi` 必须能正常运行）。
- 确认 `mjlab` 环境能导入 `mjlab`、`mujoco_warp`，以及带 CUDA 的 `torch`。
- 冒烟测试：用 `g1_mjlab` 的速度任务跑 10 轮。

**完成标准：** 一次短训练能在 GPU 上跑完。

## 任务 1：项目骨架

- 按 `spec.md` §4 的结构创建 `applications/g1_amp/`，包括 `pyproject.toml`（以可编辑方式安装到 `mjlab` 环境）、空的 `training_log.md`，以及覆盖 `data/` 和 `results*/` 的 `.gitignore`。
- 把 `g1_mjlab` 的 G1 配置扩展到全部 29 个驱动关节。

**完成标准：** `pytest applications/g1_amp/tests` 能运行（暂时没有测试），29 自由度的 G1 能在 mjlab 可视化工具中加载。

## 任务 2：动作数据

- 把 LAFAN1 重定向数据中的 G1 CSV 下载到 `applications/g1_amp/data/raw/`（只放本地）。
- `convert_lafan.py`：封装 mjlab 的 `csv_to_npz.py`，为每个片段生成 50 Hz 的 npz 文件，包含关节位置和速度、各连杆的位姿和速度。
- 统计每个片段的根节点速度分布；选出单个走路片段（E1）和运动片段集（E2），把选择结果和速度范围记录到 `training_log.md`。
- 在可视化工具中逐段检查所选片段有没有脚底打滑和穿地。

**测试：** 转换后的帧数和帧率；有限差分得到的速度与存储的速度一致。

## 任务 3：判别器特征 Φ

- `features.py`：根据连杆和关节状态，计算局部朝向坐标系下根节点的线速度和角速度、关节角、关节速度，以及局部坐标系下关键部位的位置（§5.3）。
- 同一个函数要能同时处理仿真器状态和动作库中的帧，保证数据集转移和策略转移的特征计算方式完全一致。

**测试：** 对世界坐标系下的偏航旋转和水平平移保持不变；同一姿态的数据集帧和仿真器状态得到相同的 Φ。

## 任务 4：动作库

- `motion_lib.py`：加载片段，按控制步长随机采样 `(Φ(s), Φ(s'))` 对，并为 RSI 采样完整状态。

**测试：** 采样到的帧对是相邻帧；把 RSI 状态写入仿真器后能复现片段中的姿态。

## 任务 5：判别器、损失、梯度惩罚、风格 reward

- `discriminator.py`：MLP 1024-512，ReLU，线性标量输出；LSGAN 损失（公式 6）；在数据集样本上对特征求梯度惩罚（公式 8，`w_gp = 10`）。
- `style_reward.py`：公式 7；MimicKit 变体通过 `variant=mimickit` 切换（`spec.md` §6.1）。
- `replay_buffer.py`：容量 10⁵ 的先进先出策略转移回放池。

**测试：** 判别器在数据集样本上输出 +1、在策略样本上输出 −1 时损失为 0；风格 reward 在 D = 1 时为 1，在 D ≤ −1 时为 0；梯度惩罚与有限差分结果一致；回放池会覆盖最旧的数据。

## 任务 6：环境

- `amp_env_cfg.py`：mjlab 基于 manager 的环境，策略观测为完整状态（§6.1），用动作库做 RSI，除脚以外的部位触地时提前终止，并把 Φ 作为观测提供给 agent。
- `heading.py`：Target Heading 指令（每个 episode 重新采样）和基于质心速度的 reward（公式 11）。

**测试：** 从 RSI 状态重置后施加零动作，不会立即触发终止；质心速度等于 `v* · d*` 时 heading reward 为 1。

## 任务 7：PPO + AMP agent

- `networks.py`：策略 MLP 1024-512，固定对角 σ；价值函数 MLP 结构相同。
- `ppo_amp.py`：实现算法 1。采集一批 rollout，为每条转移计算 `r_S`，混合得到 `r = w_G r_G + w_S r_S`，把转移放入回放池，用 `K` 条数据集样本和 `K` 条回放样本更新判别器，再用 PPO 更新 π 和 V（裁剪 0.02，GAE λ = 0.95）。
- 记录 `spec.md` §7 中列出的所有指标。

**测试：** 在一个很小的环境上完整跑通一轮；`w_S = 0` 时 agent 退化为普通 PPO。

## 任务 8：实验 E1（单片段模仿）

- 先更新 `training_log.md`（配置、片段、预期结果）。
- 用 `w_G = 0`、γ = 0.95 训练。
- 评估：10 秒 episode 不摔倒、判别器准确率、视频。

## 任务 9：实验 E2（Target Heading）

- 先更新 `training_log.md`。
- 用运动片段集训练，`w_G = w_S = 0.5`，γ = 0.99。
- 评估：归一化任务回报；步态与目标速度的关系（低 `v*` 和高 `v*` 下的步频和腾空相）；视频。

## 任务 10：实验 E3（消融）和 E4（对比）

- E3：在 E2 的基础上分别做 (a) `w_gp = 0`，(b) `variant=mimickit`，(c) 关闭回放池。
- E4：与 `g1_mjlab` 第 17 轮对比速度跟踪误差、关节速度平滑度和上半身动作；视频并排对比。

## 任务 11：文档

- `applications/g1_amp/docs/`：原理笔记（公式 6 到 8 的推导，LSGAN 和梯度惩罚为什么有效）、偏离说明表、E1 到 E4 的结果。中英双语。

## 执行顺序

`0 → 1 → 2 → 3 → 4 → 5 → 6 → 7 → 8 → 9 → 10 → 11`。任务 2 完成后，任务 3 和任务 5 可以并行进行。
