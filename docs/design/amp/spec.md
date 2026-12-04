# AMP Reproduction Design Spec

## 1. Goal

Reproduce **AMP: Adversarial Motion Priors for Stylized Physics-Based Character Control** (Peng, Ma, Abbeel, Levine, Kanazawa; SIGGRAPH 2021, arXiv 2104.02180) on the Unitree G1 in mjlab, for learning purposes.

**Fidelity principle.** The paper is the source of truth. The authors' current code, [xbpeng/MimicKit](https://github.com/xbpeng/MimicKit) (Apache-2.0), is a reference for engineering details only. Every place where we deviate from the paper is listed in §6 with a reason, and MimicKit's variants are available as config switches so they can be compared.

**Non-goals.** Sim-to-real deployment, the latent-space (ASE-like) model in the paper's appendix, non-humanoid characters.

## 2. The Paper in One Page

**Reward (Eq. 4).** `r = w_G · r_G(s, a, s', g) + w_S · r_S(s, s')`, with `w_G = w_S = 0.5` for all tasks.

**Discriminator on state transitions (Eq. 5).** Demonstrations have no actions, so `D` scores transitions `(s, s')` instead of `(s, a)`.

**Least-squares GAN loss (Eq. 6).** `D` regresses to +1 on dataset transitions and −1 on policy transitions:
`min_D  E_M[(D(Φ(s), Φ(s')) − 1)²] + E_π[(D(Φ(s), Φ(s')) + 1)²]`

**Style reward (Eq. 7).** `r_S = max(0, 1 − 0.25 · (D(Φ(s), Φ(s')) − 1)²)`, bounded in [0, 1].

**Discriminator features Φ(s) (§5.3).** All in the character's local frame (origin at the pelvis, x-axis along the facing direction, y-axis along global up):
- root linear and angular velocity
- local rotation of each joint (6D normal-tangent encoding for spherical joints)
- local velocity of each joint
- 3D positions of end-effectors (hands, feet)

**Gradient penalty (Eq. 8).** `+ (w_gp / 2) · E_M[‖∇_φ D(φ)‖²]` with `w_gp = 10`, computed **on dataset samples only**, with respect to the features `φ = (Φ(s), Φ(s'))`.

**Policy and networks (§6.1, §6.2).** The policy state contains each link's position relative to the root, its 6D rotation, and its linear and angular velocity, all in the local frame. No phase variable or target pose is given. The policy is Gaussian with a learned mean (MLP 1024-512, ReLU, linear output) and a **fixed, hand-set diagonal covariance**. The value function and the discriminator are separate MLPs of the same shape.

**Training (§6.3, Algorithm 1).** PPO + GAIL. The style reward is computed for each collected transition and mixed with the task reward. `D` is updated with minibatches of `K` dataset transitions and `K` transitions from a **replay buffer of past policy data** (size 10⁵). Reference state initialization (RSI) samples start states from all clips. Early termination fires when any body other than the feet touches the ground.

**Target Heading task (Appendix A, Eq. 11).** Goal `g = (d̃*, v*)`, the target direction in the local frame plus a target speed. `r_G = exp(−0.25 · (v* − d* · ẋ_com)²)`, where `ẋ_com` is the center-of-mass velocity and `v* ∈ [1, 5] m/s` in the paper.

**Hyperparameters (Table 4).**

| Parameter | Value |
|-----------|-------|
| `w_G`, `w_S` | 0.5, 0.5 |
| `w_gp` | 10 |
| Samples per update iteration | 4096 |
| Batch size / discriminator batch size `K` | 256 / 256 |
| Policy stepsize (single clip / tasks) | 2×10⁻⁶ / 4×10⁻⁶ |
| Value stepsize (single clip / tasks) | 10⁻⁴ / 2×10⁻⁵ |
| Discriminator stepsize | 10⁻⁵ |
| Discriminator replay buffer size | 10⁵ |
| Discount γ (single clip / tasks) | 0.95 / 0.99 |
| Optimizer | SGD, momentum 0.9 |
| GAE(λ), TD(λ) | 0.95, 0.95 |
| PPO clip threshold | **0.02** |

The paper trained each policy with 100–300M samples, about 30–140 h on 16 CPU cores.

## 3. Adaptation to G1 and mjlab

| Aspect | Paper | This reproduction |
|--------|-------|-------------------|
| Character | 34-DoF humanoid with spherical joints | Unitree G1, 29 hinge joints (mjlab asset zoo) |
| Joint rotation in Φ | 6D normal-tangent per spherical joint | Joint angle per hinge (a hinge has one DoF, so the angle is the exact local rotation) |
| End-effectors in Φ | hands, feet | `left/right_ankle_roll_link`, `left/right_wrist_yaw_link` (mjlab's G1 model has no `head_link`, so MimicKit's fifth key body is dropped; this matches the paper's "hands and feet") |
| Root rotation in Φ | "local rotation of each joint", with the root designated as the pelvis | Root tilt (6D normal-tangent of the pelvis rotation in the heading frame) **on** by default: the pelvis is the root free joint, so its local rotation is part of "each joint". Root height **off** (not in the §5.3 list). `variant=mimickit` turns both on |
| Simulator | Custom, CPU | mjlab 1.4.0 on MuJoCo-Warp (GPU), 50 Hz control, 4 substeps |
| Action | Target joint positions for PD control | Target joint positions, MimicKit's zero-centered normalized parameterization (see §6.2); mjlab position actuators with mjlab's G1 gains |
| Policy observation | Full link state in local frame (§6.1) | Same: full link state from the simulator, plus the task goal. No sensor noise (sim-only, as in the paper) |
| Task | Target Heading, `v* ∈ [1, 5] m/s` | Target Heading with the same reward (Eq. 11), `v*` range limited to what the G1 data covers (see §5), initially `[0.5, 2.0] m/s` |
| Early termination | Any non-foot body touches the ground | Same rule via mjlab contact sensors |
| RSI | Sample start states from all clips | Same, using the motion library |

The G1 configuration (actuators, gains, keyframe) is reused from `applications/g1_mjlab/src/robots/g1_cfg.py`, extended from 15 to all 29 actuated joints because AMP should imitate whole-body style, including the arms.

## 4. Architecture

```
applications/g1_amp/
├── pyproject.toml
├── training_log.md                ← updated before every round
├── src/
│   ├── motion/
│   │   ├── motion_lib.py          ← loads clips, samples (s, s') pairs and RSI states
│   │   └── convert_lafan.py       ← LAFAN1 G1 CSV → npz (wraps mjlab csv_to_npz)
│   ├── amp/
│   │   ├── features.py            ← Φ(s): local-frame features (§5.3)
│   │   ├── discriminator.py       ← MLP D, LSGAN loss, gradient penalty
│   │   ├── replay_buffer.py       ← FIFO buffer of policy transitions (size 10⁵)
│   │   └── style_reward.py        ← Eq. 7 (and MimicKit's −log(1−D) as an option)
│   ├── agent/
│   │   ├── ppo_amp.py             ← PPO with fixed σ + discriminator update (Algorithm 1)
│   │   └── networks.py            ← policy / value / discriminator MLPs
│   ├── tasks/
│   │   ├── amp_env_cfg.py         ← mjlab env: full-state obs, RSI, early termination
│   │   └── heading.py             ← Target Heading command and reward (Eq. 11)
│   └── scripts/
│       ├── train.py
│       ├── play.py
│       └── evaluate.py
└── tests/
```

`ppo_amp.py` is our own implementation, not a wrapper around rsl-rl's PPO, so that every term of Algorithm 1 is visible in one file.

## 5. Motion Data

- **Source:** LAFAN1 retargeted to G1, [lvhaidong/LAFAN1_Retargeting_Dataset](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset) (CSV, 30 fps, ungated). LAFAN1 is licensed CC BY-NC-ND 4.0, so the data stays local and is **never committed**. `.gitignore` covers `data/`.
- **Clips:** a locomotion set (walk, run, and their turns) for Target Heading, and one single walk clip for the imitation sanity check.
- **Conversion:** mjlab's `csv_to_npz.py` replays the CSV in the simulator and records body states. On top of that, `motion_lib.py` computes Φ for consecutive frame pairs at the 50 Hz control rate.
- **Speed range:** before fixing the `v*` range, measure the root speed distribution of the selected clips so the target speeds are covered by the data.

## 6. Deviations

### 6.1 Paper vs. MimicKit (selectable by config)

| Item | Paper (default) | MimicKit (`variant=mimickit`) |
|------|-----------------|-------------------------------|
| Discriminator loss | LSGAN, targets ±1 (Eq. 6) | Binary cross-entropy (standard GAIL) |
| Style reward | `max(0, 1 − 0.25(D − 1)²)` (Eq. 7) | `−log(max(1 − sigmoid(D), 10⁻⁴))`, scaled by 2 |
| Discriminator input | one transition `(s, s')` | 10 consecutive observation steps |
| Gradient penalty | dataset samples only | dataset and policy samples, averaged |
| Logit-layer regularization | none | 0.01 · ‖W_out‖² |
| Weight decay on D | none | 10⁻⁴ |

### 6.2 Necessary deviations from the paper

| Item | Paper | Ours | Reason |
|------|-------|------|--------|
| Samples per iteration | 4096 (CPU) | 4096 envs × 32 steps ≈ 131k | Massively parallel GPU simulation |
| Stepsizes | 2×10⁻⁶ – 10⁻⁴, SGD | Start from MimicKit's GPU-scale values (SGD momentum, policy 10⁻⁴, D 2.5×10⁻⁴) | Paper stepsizes are tuned for 4096-sample batches and would be far too slow at 131k |
| Robot | 34-DoF humanoid | 29-DoF G1 | Available robot; hinge joints only |
| Target speed | 1–5 m/s | about 0.5–2 m/s | G1 and LAFAN1 speed range |
| PPO clip threshold | 0.02 | **0.2** (from E1-r2 on) | E1-r1 with 0.02 froze the policy: with fixed σ = 0.05 over 29 action dims, a mean shift of about 2×10⁻⁴ per dimension already changes log π by about 0.02, so the ratio leaves ±2% after the first minibatch. The paper's 0.02 was paired with its own Σ, whose value is not reported |
| Action parameterization | PD target joint positions | **MimicKit's**: `q_tgt = a · 1.4 · max(|q_low|, |q_high|)` per joint, zero-centered, σ = 0.05 in this normalized space (from E1-r3 on) | E1-r2 used mjlab's `q0 + a · G1_ACTION_SCALE`, so the σ copied from MimicKit was about 7× smaller in radians (≈ 0.022 vs. 0.16 rad median) and each unit of policy output moved the joints about 7× less; a σ only has meaning in the action units it was tuned for |
| Replay-buffer input | every collected transition | a random subset of 4096 transitions per iteration | keeps the 10⁵ buffer spanning about 25 iterations, as in the paper; pushing all ~131k GPU samples would overwrite it every iteration |
| Discriminator input normalization | not described | running mean/std over dataset and policy transitions; gradient penalty on the normalized features | as the authors' code; keeps both distributions on a common scale |

Everything else (Eq. 4–8, Φ, `w_gp`, replay buffer, RSI, early termination, fixed σ, network shapes, `w_G = w_S = 0.5`, PPO clip 0.02) follows the paper. The clip of 0.02 did stall learning in E1-r1, so it was replaced by 0.2 and logged as a deviation (table above).

## 7. Experiments and Acceptance

| ID | Experiment | Pass criterion |
|----|------------|----------------|
| E1 | Single-clip imitation, `w_G = 0` | The G1 walks continuously in the clip's style for a 10 s episode without falling; discriminator accuracy stays well below 100% (not collapsed) |
| E2 | Target Heading with the locomotion set, `w_G = w_S = 0.5` | Normalized task return comparable in trend to the paper's Table 1; gait changes with target speed (walk at low `v*`, run at high `v*`), as the paper reports |
| E3 | Ablations on E2: (a) no gradient penalty, (b) MimicKit variant, (c) no replay buffer | (a) reproduces the paper's finding that training becomes unstable without the penalty |
| E4 | Comparison with `g1_mjlab` round 17 (hand-tuned locomotion reward) | Side-by-side videos and metrics: velocity tracking error, joint-velocity smoothness, upper-body motion |

Logged every iteration: task reward, style reward (mean and std), discriminator loss, gradient penalty, discriminator outputs on dataset and policy samples, accuracy on both.

## 8. Risks

- **Discriminator overpowers the policy** (accuracy → 100%, style reward → 0). Mitigations, in order: keep `w_gp = 10`, check feature normalization, then reduce D's learning rate.
- **LAFAN1 retargeting artifacts** (foot sliding, ground penetration) are learned as "style". Inspect clips in the viewer before training.
- **Full-state observations** mean the policy is not deployable as-is. This matches the paper and is acceptable for this project.

## 9. Open Questions

1. Confirm LAFAN1 use is acceptable under your situation (non-commercial license, local only).
2. Confirm the initial target-speed range after measuring the data.

---

# AMP 复现设计文档

## 1. 目标

在 mjlab 中用 Unitree G1 复现 **AMP: Adversarial Motion Priors for Stylized Physics-Based Character Control**（Peng、Ma、Abbeel、Levine、Kanazawa；SIGGRAPH 2021，arXiv 2104.02180），用于学习。

**忠实原则。** 以论文为准。作者现在维护的代码 [xbpeng/MimicKit](https://github.com/xbpeng/MimicKit)（Apache-2.0）只作为工程细节的参考。凡是与论文不同的地方，都在 §6 列出并说明原因；MimicKit 的做法做成配置开关，便于对比。

**不做的事。** 实机部署、论文附录中的隐空间模型（类似 ASE）、非人形角色。

## 2. 论文要点

**Reward（公式 4）。** `r = w_G · r_G(s, a, s', g) + w_S · r_S(s, s')`，所有任务都取 `w_G = w_S = 0.5`。

**基于状态转移的判别器（公式 5）。** 示范数据没有动作，所以 `D` 判断的是状态转移 `(s, s')`，而不是 `(s, a)`。

**最小二乘 GAN 损失（公式 6）。** `D` 对数据集中的转移回归到 +1，对策略产生的转移回归到 −1：
`min_D  E_M[(D(Φ(s), Φ(s')) − 1)²] + E_π[(D(Φ(s), Φ(s')) + 1)²]`

**风格 reward（公式 7）。** `r_S = max(0, 1 − 0.25 · (D(Φ(s), Φ(s')) − 1)²)`，取值在 [0, 1]。

**判别器特征 Φ(s)（§5.3）。** 全部表示在角色局部坐标系中（原点在骨盆，x 轴沿朝向，y 轴沿全局竖直向上）：
- 根节点的线速度和角速度
- 每个关节的局部旋转（球关节用 6D 法向-切向编码）
- 每个关节的局部速度
- 末端执行器（手、脚）的三维位置

**梯度惩罚（公式 8）。** `+ (w_gp / 2) · E_M[‖∇_φ D(φ)‖²]`，`w_gp = 10`，**只在数据集样本上**计算，对特征 `φ = (Φ(s), Φ(s'))` 求梯度。

**策略和网络（§6.1、§6.2）。** 策略的状态包括每个连杆相对根节点的位置、6D 旋转、线速度和角速度，全部在局部坐标系中，不提供相位变量或目标姿态。策略是高斯分布，均值由 MLP 给出（1024-512，ReLU，线性输出层），**协方差是固定的、人工设定的对角阵**。价值函数和判别器是结构相同的独立 MLP。

**训练（§6.3、算法 1）。** PPO + GAIL。对每条采集到的转移计算风格 reward，再与任务 reward 混合。`D` 每次用 `K` 条数据集转移和 `K` 条来自**历史策略数据回放池**（大小 10⁵）的转移更新。参考状态初始化（RSI）从所有动作片段中采样初始状态。除脚以外的任何身体部位触地就提前终止。

**Target Heading 任务（附录 A，公式 11）。** 目标 `g = (d̃*, v*)`，即局部坐标系中的目标方向加目标速度。`r_G = exp(−0.25 · (v* − d* · ẋ_com)²)`，其中 `ẋ_com` 是质心速度，论文中 `v* ∈ [1, 5] m/s`。

**超参数（表 4）。**

| 参数 | 取值 |
|------|------|
| `w_G`、`w_S` | 0.5、0.5 |
| `w_gp` | 10 |
| 每轮更新的样本数 | 4096 |
| batch 大小 / 判别器 batch 大小 `K` | 256 / 256 |
| 策略步长（单片段 / 任务） | 2×10⁻⁶ / 4×10⁻⁶ |
| 价值函数步长（单片段 / 任务） | 10⁻⁴ / 2×10⁻⁵ |
| 判别器步长 | 10⁻⁵ |
| 判别器回放池大小 | 10⁵ |
| 折扣 γ（单片段 / 任务） | 0.95 / 0.99 |
| 优化器 | SGD，动量 0.9 |
| GAE(λ)、TD(λ) | 0.95、0.95 |
| PPO 裁剪阈值 | **0.02** |

论文中每个策略用 1 亿到 3 亿样本训练，在 16 核 CPU 上耗时约 30 到 140 小时。

## 3. 适配到 G1 和 mjlab

| 方面 | 论文 | 本复现 |
|------|------|--------|
| 角色 | 34 自由度、带球关节的人形 | Unitree G1，29 个铰链关节（mjlab 自带模型） |
| Φ 中的关节旋转 | 每个球关节用 6D 法向-切向编码 | 每个铰链关节用关节角（铰链只有一个自由度，关节角就是精确的局部旋转） |
| Φ 中的末端执行器 | 手、脚 | `left/right_ankle_roll_link`、`left/right_wrist_yaw_link`（mjlab 的 G1 模型没有 `head_link`，因此去掉 MimicKit 的第五个关键部位；这与论文的“手和脚”一致） |
| Φ 中的根节点旋转 | “每个关节的局部旋转”，并指定根节点为骨盆 | 根节点倾斜（骨盆在朝向坐标系中的旋转，用 6D 法向-切向编码）默认**开启**：骨盆是根节点自由关节，它的局部旋转属于“每个关节”。根节点高度默认**关闭**（不在 §5.3 的列表中）。`variant=mimickit` 两项都开启 |
| 仿真器 | 自研，CPU | mjlab 1.4.0，基于 MuJoCo-Warp（GPU），控制频率 50 Hz，每步 4 个子步 |
| 动作 | PD 控制的目标关节角 | 目标关节角，采用 MimicKit 以 0 为中心的归一化参数化（见 §6.2）；mjlab 位置执行器，使用 mjlab 的 G1 增益 |
| 策略观测 | 局部坐标系下的完整连杆状态（§6.1） | 相同：仿真器给出的完整连杆状态，加上任务目标。不加传感器噪声（与论文一样只在仿真中） |
| 任务 | Target Heading，`v* ∈ [1, 5] m/s` | Target Heading，reward 相同（公式 11），`v*` 范围限制在 G1 数据覆盖的区间内（见 §5），初定 `[0.5, 2.0] m/s` |
| 提前终止 | 除脚以外的身体部位触地 | 规则相同，用 mjlab 接触传感器实现 |
| RSI | 从所有片段中采样初始状态 | 相同，通过动作库实现 |

G1 的配置（执行器、增益、关键帧）沿用 `applications/g1_mjlab/src/robots/g1_cfg.py`，并从 15 个关节扩展到全部 29 个驱动关节，因为 AMP 要模仿包括手臂在内的全身风格。

## 4. 架构

```
applications/g1_amp/
├── pyproject.toml
├── training_log.md                ← 每轮训练前先更新
├── src/
│   ├── motion/
│   │   ├── motion_lib.py          ← 加载片段，采样 (s, s') 和 RSI 初始状态
│   │   └── convert_lafan.py       ← LAFAN1 G1 CSV → npz（封装 mjlab 的 csv_to_npz）
│   ├── amp/
│   │   ├── features.py            ← Φ(s)：局部坐标系特征（§5.3）
│   │   ├── discriminator.py       ← 判别器 MLP、LSGAN 损失、梯度惩罚
│   │   ├── replay_buffer.py       ← 策略转移的先进先出回放池（大小 10⁵）
│   │   └── style_reward.py        ← 公式 7（MimicKit 的 −log(1−D) 作为可选项）
│   ├── agent/
│   │   ├── ppo_amp.py             ← 固定 σ 的 PPO + 判别器更新（算法 1）
│   │   └── networks.py            ← 策略 / 价值 / 判别器 MLP
│   ├── tasks/
│   │   ├── amp_env_cfg.py         ← mjlab 环境：完整状态观测、RSI、提前终止
│   │   └── heading.py             ← Target Heading 指令和 reward（公式 11）
│   └── scripts/
│       ├── train.py
│       ├── play.py
│       └── evaluate.py
└── tests/
```

`ppo_amp.py` 是我们自己的实现，不封装 rsl-rl 的 PPO，这样算法 1 的每一项都能在同一个文件里看清楚。

## 5. 动作数据

- **来源：** 重定向到 G1 的 LAFAN1，[lvhaidong/LAFAN1_Retargeting_Dataset](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset)（CSV，30 fps，无需申请）。LAFAN1 的许可证是 CC BY-NC-ND 4.0，因此数据只放在本地，**绝不提交到仓库**，`.gitignore` 会覆盖 `data/`。
- **片段：** Target Heading 用一组运动片段（走、跑及转弯）；模仿验证用单个走路片段。
- **转换：** mjlab 的 `csv_to_npz.py` 在仿真器中回放 CSV 并记录各连杆状态。在此基础上，`motion_lib.py` 按 50 Hz 控制频率计算相邻帧对的 Φ。
- **速度范围：** 确定 `v*` 范围之前，先统计所选片段的根节点速度分布，确保目标速度在数据覆盖范围内。

## 6. 偏离说明

### 6.1 论文与 MimicKit 的差异（可通过配置切换）

| 项目 | 论文（默认） | MimicKit（`variant=mimickit`） |
|------|-------------|-------------------------------|
| 判别器损失 | LSGAN，目标 ±1（公式 6） | 二分类交叉熵（标准 GAIL） |
| 风格 reward | `max(0, 1 − 0.25(D − 1)²)`（公式 7） | `−log(max(1 − sigmoid(D), 10⁻⁴))`，再乘以 2 |
| 判别器输入 | 单条转移 `(s, s')` | 连续 10 步观测 |
| 梯度惩罚 | 只用数据集样本 | 数据集样本和策略样本都用，取平均 |
| 输出层正则 | 无 | 0.01 · ‖W_out‖² |
| 判别器权重衰减 | 无 | 10⁻⁴ |

### 6.2 相对论文的必要偏离

| 项目 | 论文 | 本复现 | 原因 |
|------|------|--------|------|
| 每轮样本数 | 4096（CPU） | 4096 个环境 × 32 步 ≈ 13.1 万 | GPU 大规模并行仿真 |
| 步长 | 2×10⁻⁶ 到 10⁻⁴，SGD | 从 MimicKit 的 GPU 规模取值起步（带动量 SGD，策略 10⁻⁴，判别器 2.5×10⁻⁴） | 论文的步长是按 4096 样本的 batch 调的，放到 13.1 万样本下会慢得多 |
| 机器人 | 34 自由度人形 | 29 自由度 G1 | 现有机器人；只有铰链关节 |
| 目标速度 | 1 到 5 m/s | 约 0.5 到 2 m/s | G1 和 LAFAN1 的速度范围 |
| PPO 裁剪阈值 | 0.02 | **0.2**（从 E1-r2 起） | E1-r1 用 0.02 时策略被锁死：σ = 0.05 固定、动作 29 维时，每维均值只变化约 2×10⁻⁴，log π 就会变化约 0.02，第一个 minibatch 之后概率比就超出 ±2%。论文的 0.02 与它自己设定的 Σ 配套，而 Σ 的具体值论文没有给出 |
| 动作参数化 | PD 控制的目标关节角 | **按 MimicKit**：每个关节 `q_tgt = a · 1.4 · max(|q_low|, |q_high|)`，以 0 为中心，σ = 0.05 定义在这个归一化空间里（从 E1-r3 起） | E1-r2 用的是 mjlab 的 `q0 + a · G1_ACTION_SCALE`，从 MimicKit 照搬的 σ 折算成关节角约小 7 倍（中位数约 0.022 rad 对 0.16 rad），策略输出每变化一个单位，关节的移动也小约 7 倍；σ 只有在它被调出来的那套动作单位里才有意义 |
| 回放池写入 | 每条采集到的转移都写入 | 每轮随机写入 4096 条 | 让 10⁵ 容量的回放池覆盖约 25 轮，与论文比例一致；若把 GPU 上每轮约 13.1 万条全部写入，回放池每轮都会被整体覆盖 |
| 判别器输入归一化 | 未说明 | 对数据集和策略转移统计滑动均值和方差；梯度惩罚对归一化后的特征求导 | 与作者代码一致；让两种分布处在同一尺度上 |

其余部分（公式 4 到 8、Φ、`w_gp`、回放池、RSI、提前终止、固定 σ、网络结构、`w_G = w_S = 0.5`、PPO 裁剪 0.02）都按论文实现。裁剪阈值 0.02 在 E1-r1 中确实导致学习停滞，因此改为 0.2 并记录为偏离（见上表）。

## 7. 实验与验收标准

| 编号 | 实验 | 通过标准 |
|------|------|----------|
| E1 | 单片段模仿，`w_G = 0` | G1 能以片段的风格连续行走满 10 秒不摔倒；判别器准确率明显低于 100%（没有塌缩） |
| E2 | 用运动片段集训练 Target Heading，`w_G = w_S = 0.5` | 归一化任务回报的趋势与论文表 1 可比；步态随目标速度变化（低 `v*` 走、高 `v*` 跑），与论文描述一致 |
| E3 | 在 E2 上做消融：(a) 去掉梯度惩罚，(b) MimicKit 变体，(c) 去掉回放池 | (a) 复现论文的结论：没有梯度惩罚时训练变得不稳定 |
| E4 | 与 `g1_mjlab` 第 17 轮（手调运动 reward）对比 | 视频并排对比，以及指标对比：速度跟踪误差、关节速度平滑度、上半身动作 |

每轮记录：任务 reward、风格 reward（均值和标准差）、判别器损失、梯度惩罚、判别器在数据集样本和策略样本上的输出，以及两类样本上的准确率。

## 8. 风险

- **判别器压制策略**（准确率趋于 100%，风格 reward 趋于 0）。依次尝试：保持 `w_gp = 10`，检查特征归一化，再降低判别器学习率。
- **LAFAN1 重定向瑕疵**（脚底打滑、穿地）会被当作“风格”学进去。训练前先在可视化工具里逐段检查。
- **完整状态观测**意味着策略不能直接部署。这与论文一致，对本项目可以接受。

## 9. 待确认事项

1. 确认在你的情况下使用 LAFAN1 可以接受（非商业许可，只在本地使用）。
2. 统计数据后确认初始目标速度范围。
