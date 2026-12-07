# AMP Reproduction: Paper vs. MimicKit vs. Ours

Every difference between the AMP paper (Peng et al., 2021), the authors' current code ([xbpeng/MimicKit](https://github.com/xbpeng/MimicKit)), and this reproduction, as of Milestone 6 (E1–E4). The paper is the default; MimicKit's choices are available with `--variant mimickit`.

## 1. Paper vs. MimicKit (switchable)

| Item | Paper (default) | MimicKit (`--variant mimickit`) | Where |
|------|-----------------|--------------------------------|-------|
| Discriminator loss | Least squares, targets ±1 (Eq. 6) | Binary cross-entropy (GAIL) | `amp/discriminator.py` |
| Style reward | `max(0, 1 − 0.25(D − 1)²)` (Eq. 7) | `−log(max(1 − sigmoid(D), 1e-4))` × 2 | `amp/style_reward.py` |
| Gradient penalty | Dataset samples only, weight `w_gp / 2` | Dataset and policy samples averaged, weight `w_gp` | `amp/discriminator.py` |
| Output-layer L2 | None | 0.01 · ‖W_out‖² | `amp/discriminator.py` |
| D weight decay | None | 1e-4 | `scripts/common.py` |
| Root height in Phi | Not used | Used | `amp/features.py` |
| Discriminator input | One transition `(s, s')` | 10 consecutive observation steps | **Not implemented**: single transition only |

## 2. Necessary Deviations from the Paper

| Item | Paper | Ours | Reason |
|------|-------|------|--------|
| Character | 34-DoF humanoid, spherical joints | Unitree G1, 29 hinge joints | Available robot |
| Joint rotation in Phi | 6D normal-tangent per spherical joint | Joint angle per hinge | A hinge has one DoF; the angle is the exact local rotation |
| End-effectors in Phi | Hands and feet | Ankle roll links and wrist yaw links | mjlab's G1 has no head body (MimicKit's G1 uses `head_link` too) |
| Simulator | Custom, CPU | mjlab 1.4.0 on MuJoCo-Warp, 50 Hz control, 4 × 5 ms substeps | |
| Samples per iteration | 4096 | `num_envs × 32` (131k at 4096 envs) | GPU simulation |
| Step sizes | 2e-6 to 1e-4 (SGD) | Actor 1e-4, critic 1e-4, D 2.5e-4 (SGD, momentum 0.9) | Paper values were tuned for 4096-sample batches |
| Target speed | 1–5 m/s | 0.5–2.0 m/s | G1 capability and LAFAN1 speed range |
| PPO clip threshold | 0.02 (Table 4) | **0.2** (from E1-r2; MimicKit also uses 0.2) | The paper's 0.02 was paired with its own hand-set Σ (value not reported). With σ = 0.05 over 29 dims, a mean shift of ~2e-4 per dim moves log π by ~0.02, so clip 0.02 froze the policy in E1-r1 (output-layer weights unchanged after 200 iterations) |
| Action parameterization | PD target joint positions (§6.1), Σ hand-set (value not reported) | **MimicKit's**: zero-centered `q_tgt = a · 1.4 · max(abs(q_low), abs(q_high))` per joint (hard XML limits), σ = 0.05 in that space (from E1-r3; `--action-param mjlab` keeps mjlab's `default + a · 0.25 · effort / stiffness`) | A σ copied from MimicKit only has meaning in MimicKit's action units. In mjlab units σ = 0.05 was ~7× smaller in rad (median 0.022 vs. 0.16) and each unit of policy output moved the joints ~7× less; E1-r1/r2 stalled |
| Motion data | Public mocap + custom + keyframed clips | LAFAN1 G1 retargeting (E1: 1 clip, E2: 16 walk/run clips) | Licensing; sprint clips excluded (p90 3.0–3.3 m/s) |

## 3. Choices the Paper Leaves Open

| Item | Our choice | Reason |
|------|------------|--------|
| Root tilt in Phi | On (6D normal-tangent of the root in the heading frame) | §5.3 "local rotation of each joint" includes the root free joint |
| D input normalization | Running mean/std over dataset and policy transitions; GP w.r.t. normalized inputs | The authors' code normalizes; using both distributions keeps them on one bounded scale |
| Normalizer update timing | After the iteration's style rewards, before the D update | `r_S` uses the same D statistics D was trained with |
| Policy/value input normalization | Running mean/std, updated after PPO | Rollout log-probs and values stay consistent with the update |
| Policy observation | §6.1 link state in the heading frame (447) + goal (3); no explicit root height | Follows the paper text; root height is in DeepMimic's code but not the text |
| Fixed σ | 0.05 for every action dimension, in MimicKit's normalized action space | MimicKit's G1 value; the paper only says "manually specified" |
| PPO epochs / minibatches | 5 epochs × 4 minibatches | Not given in the paper |
| D steps per iteration | `samples / K` with K = 4096 | Not given at GPU scale |
| Replay buffer input | 4096 random transitions per iteration, capacity 1e5 | Keeps the paper's ~25 iterations of history |
| Dataset transition sampling | Uniform over all valid frames (weighted by clip length) | Not specified |
| Gradient clipping | None | The paper has none |
| Task reward scaling | `scale_rewards_by_dt=False` (Eq. 11 in [0, 1]) | Same scale as Eq. 7 |
| Terminal transitions | `auto_reset=False`; Phi(s') and bootstrap value from the pre-reset state | Correct pairing of terminal transitions |
| Time-out | Bootstraps from V(s_T); termination does not | Standard partial-episode bootstrapping |
| Early-termination bodies | Any body except ankle roll and pitch links | §6.3 "except the feet" |
| RSI | 100% of resets | The paper has no default-pose fraction |
| COM velocity in Eq. 11 | Mass-weighted average of all body COM velocities | Whole-character COM, as in the paper |

## 4. Open Issues to Watch in Training

| Issue | Status |
|-------|--------|
| PPO clip 0.02 (paper) | Froze the policy in E1-r1; replaced by 0.2 from E1-r2 (section 2) |
| No root height in the policy observation | Height is implicit in the foot positions on flat ground; revisit if balance is poor |

## 5. Ablation Switches and Evaluation Choices

| Item | Setting | Notes |
|------|---------|-------|
| `--agent.w-gp 0` | No gradient penalty | E3a |
| `--variant mimickit` | MimicKit variant (section 1) | E3b; **partial**, no 10-step discriminator history |
| `--agent.no-use-replay` | D's policy samples come only from the current iteration (no buffer B) | E3c |
| `--agent.lr-decay-iters N --agent.lr-final-frac 0.1` | Linear decay of all three step sizes to 0.1× over N iterations (default: constant) | E1-r4; not adopted as default (did not meet the pre-registered stability criterion) |
| Run settings for re-use | `evaluate` / `play` / `e4_compare` take experiment, variant and action parameterization from `config.json`, then from the checkpoint's `run_args`, else a legacy default with a warning | Early `config.json` files were regenerated from checkpoint `cfg` (originals kept as `config.orig.json`) |
| Evaluation | Deterministic policy mean, 10 s episodes from RSI states, 256 episodes per checkpoint (512 for final E2 rows) | Survival = fraction of episodes without early termination |
| Gait statistics | Foot contact of the ankle roll links, debounced (contact or air phases shorter than 60 ms removed) | Raw contact flags flicker for single control steps and inflated stride frequency to 2–3 Hz |
| E4 vs. g1_mjlab | Straight walking at 0.5 and 1.0 m/s, metrics after a 2 s warm-up; g1_mjlab without DR and pushes, reset-mode events kept | Setups differ: 12 actuated leg joints with held waist/arms vs. 29 actuated joints |

---

# AMP 复现：论文、MimicKit 与本实现的差异

截至第 6 个节点（E1–E4），AMP 论文（Peng 等，2021）、作者当前代码（[xbpeng/MimicKit](https://github.com/xbpeng/MimicKit)）与本复现之间的所有差异。默认按论文实现；MimicKit 的做法可以通过 `--variant mimickit` 切换。

## 1. 论文与 MimicKit（可切换）

| 项目 | 论文（默认） | MimicKit（`--variant mimickit`） | 代码位置 |
|------|-------------|--------------------------------|----------|
| 判别器损失 | 最小二乘，目标 ±1（公式 6） | 二分类交叉熵（GAIL） | `amp/discriminator.py` |
| 风格 reward | `max(0, 1 − 0.25(D − 1)²)`（公式 7） | `−log(max(1 − sigmoid(D), 1e-4))` × 2 | `amp/style_reward.py` |
| 梯度惩罚 | 只用数据集样本，权重 `w_gp / 2` | 数据集和策略样本取平均，权重 `w_gp` | `amp/discriminator.py` |
| 输出层 L2 正则 | 无 | 0.01 · ‖W_out‖² | `amp/discriminator.py` |
| 判别器权重衰减 | 无 | 1e-4 | `scripts/common.py` |
| Φ 中的根节点高度 | 不用 | 使用 | `amp/features.py` |
| 判别器输入 | 单条转移 `(s, s')` | 连续 10 步观测 | **未实现**：只支持单条转移 |

## 2. 相对论文的必要偏离

| 项目 | 论文 | 本实现 | 原因 |
|------|------|--------|------|
| 角色 | 34 自由度人形，带球关节 | Unitree G1，29 个铰链关节 | 现有机器人 |
| Φ 中的关节旋转 | 每个球关节用 6D 法向-切向编码 | 每个铰链关节用关节角 | 铰链只有一个自由度，关节角就是精确的局部旋转 |
| Φ 中的末端执行器 | 手和脚 | 双踝 roll 连杆和双腕 yaw 连杆 | mjlab 的 G1 没有头部连杆（MimicKit 的 G1 还用了 `head_link`） |
| 仿真器 | 自研，CPU | mjlab 1.4.0，基于 MuJoCo-Warp，50 Hz 控制，4 × 5 ms 子步 | |
| 每轮样本数 | 4096 | `环境数 × 32`（4096 个环境时约 13.1 万） | GPU 仿真 |
| 步长 | 2e-6 到 1e-4（SGD） | actor 1e-4，critic 1e-4，判别器 2.5e-4（带动量 0.9 的 SGD） | 论文的值是按 4096 样本的 batch 调的 |
| 目标速度 | 1 到 5 m/s | 0.5 到 2.0 m/s | G1 的能力和 LAFAN1 的速度范围 |
| PPO 裁剪阈值 | 0.02（表 4） | **0.2**（从 E1-r2 起；MimicKit 也用 0.2） | 论文的 0.02 是和它自己人工设定的 Σ 搭配的（论文没给出具体值）。σ = 0.05、动作 29 维时，每维均值移动约 2e-4 就会让 log π 变化约 0.02，所以在 E1-r1 中裁剪 0.02 把策略冻结了（200 轮后输出层权重没有变化） |
| 动作参数化 | PD 目标关节角（§6.1），Σ 人工设定（论文没给出具体值） | **采用 MimicKit 的方式**：以零为中心，每个关节 `q_tgt = a · 1.4 · max(abs(q_low), abs(q_high))`（XML 硬限位），σ = 0.05 定义在这个空间里（从 E1-r3 起；`--action-param mjlab` 保留 mjlab 的 `默认姿态 + a · 0.25 · 力矩上限 / 刚度`） | 从 MimicKit 照搬的 σ 只有在 MimicKit 的动作单位下才有意义。在 mjlab 的单位下，σ = 0.05 折算成关节角小了约 7 倍（中位数 0.022 对 0.16 rad），策略输出每变化一个单位，关节的移动也小约 7 倍；E1-r1/r2 因此停滞 |
| 动作数据 | 公开动捕 + 自录 + 手工关键帧片段 | LAFAN1 的 G1 重定向数据（E1：1 段，E2：16 段走和跑） | 许可原因；不用冲刺片段（p90 为 3.0 到 3.3 m/s） |

## 3. 论文没有规定、由我们决定的部分

| 项目 | 我们的选择 | 原因 |
|------|------------|------|
| Φ 中的根节点倾斜 | 开启（根节点在朝向坐标系中旋转的 6D 法向-切向编码） | §5.3 的“每个关节的局部旋转”包括根节点的自由关节 |
| 判别器输入归一化 | 对数据集和策略转移做滑动均值/方差；梯度惩罚对归一化后的输入求导 | 作者代码做了归一化；两种分布一起统计，保持在同一个有界尺度上 |
| 归一化器更新时机 | 本轮风格 reward 算完之后、判别器更新之前 | 保证 `r_S` 用的统计量与判别器训练时一致 |
| 策略 / 价值网络输入归一化 | 滑动均值/方差，在 PPO 之后更新 | 让 rollout 的对数概率和价值估计与更新时一致 |
| 策略观测 | §6.1 朝向坐标系下的连杆状态（447 维）+ 目标（3 维）；不显式加入根节点高度 | 按论文正文；根节点高度在 DeepMimic 代码里有，但正文没有 |
| 固定 σ | 每个动作维度都取 0.05，定义在 MimicKit 的归一化动作空间中 | MimicKit 的 G1 取值；论文只说“人工设定” |
| PPO 轮数 / minibatch | 5 轮 × 4 个 minibatch | 论文没给 |
| 每轮判别器更新次数 | `样本数 / K`，K = 4096 | 论文没给 GPU 规模下的值 |
| 回放池写入 | 每轮随机写入 4096 条转移，容量 1e5 | 保持论文约 25 轮的历史 |
| 数据集转移的采样 | 在所有有效帧上均匀采样（按片段长度加权） | 论文没规定 |
| 梯度裁剪 | 无 | 论文没有 |
| 任务 reward 缩放 | `scale_rewards_by_dt=False`（公式 11 取值在 [0, 1]） | 与公式 7 同一尺度 |
| 终止转移 | `auto_reset=False`；Φ(s′) 和自举价值都来自重置前的状态 | 终止转移的配对正确 |
| 超时 | 从 V(s_T) 自举；真正终止不自举 | 截断 episode 的标准自举方式 |
| 提前终止的部位 | 除双踝 roll 和 pitch 连杆以外的任何部位 | §6.3“除脚以外” |
| RSI | 100% 的重置 | 论文没有从默认姿态开始的比例 |
| 公式 11 的质心速度 | 所有连杆质心速度按质量加权平均 | 论文用的是整个角色的质心 |

## 4. 训练中需要关注的问题

| 问题 | 状态 |
|------|------|
| PPO 裁剪阈值 0.02（论文） | 在 E1-r1 中冻结了策略；从 E1-r2 起改为 0.2（见第 2 节） |
| 策略观测中没有根节点高度 | 在平地上，脚的位置已经隐含了高度；如果平衡表现差再考虑 |

## 5. 消融开关和评估方法上的选择

| 项目 | 设置 | 说明 |
|------|------|------|
| `--agent.w-gp 0` | 不加梯度惩罚 | E3a |
| `--variant mimickit` | MimicKit 变体（第 1 节） | E3b；**部分实现**，没有 10 步判别器历史 |
| `--agent.no-use-replay` | 判别器的策略样本只取自本轮（不用回放池 B） | E3c |
| `--agent.lr-decay-iters N --agent.lr-final-frac 0.1` | 三个步长在 N 轮内线性衰减到 0.1 倍（默认恒定） | E1-r4；没有设为默认（未达到事先登记的稳定性标准） |
| 复用 checkpoint 时的运行设置 | `evaluate` / `play` / `e4_compare` 先从 `config.json`、再从 checkpoint 的 `run_args` 读取 experiment、variant 和动作参数化，都没有时使用旧版默认值并打印警告 | 早期的 `config.json` 已按 checkpoint 的 `cfg` 重新生成（原文件保存为 `config.orig.json`） |
| 评估 | 确定性策略均值，从 RSI 状态开始的 10 秒 episode，每个 checkpoint 256 个 episode（E2 最终几行为 512 个） | 生存比例 = 没有提前终止的 episode 所占比例 |
| 步态统计 | 双踝 roll 连杆的脚部接触，经过去抖（去掉短于 60 毫秒的接触或离地相） | 原始接触信号会出现单步抖动，曾把步频高估到 2 到 3 Hz |
| E4 对比 g1_mjlab | 以 0.5 和 1.0 m/s 直线行走，指标只统计 2 秒预热之后；g1_mjlab 不加域随机化和推扰，保留 reset 模式的事件 | 两边设置不同：驱动 12 个腿部关节、锁住腰和手臂，对比驱动全部 29 个关节 |
