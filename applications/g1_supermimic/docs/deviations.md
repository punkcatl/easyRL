# SuperMimic Reproduction: Paper vs. Official Code vs. Ours

The paper is the source of truth; where it is silent we follow the official code ([HybridRobotics/supermimic](https://github.com/hybridrobotics/supermimic), on the `mjlab_research` fork). This table is consistent with `docs/design/supermimic/spec.md` §7 and extends it with items found during implementation.

## 1. Algorithm and Training Loop

| Item | Paper | Official code | Ours |
|------|-------|---------------|------|
| Actor observation | proprioception, last 10 frames (Table A.1) | `actor_obs="rep_state"`, `history_length=1` | paper (proprio, 10 frames); official setting available as `--actor-obs rep_state`. S8: the official setting learns 1.37× faster per update round and explains ≈ 60% of the S7 gap |
| Actor goal | K = 10 future frames, contents not listed | `[joint_pos, joint_vel]` per frame + reference root orientation (rot6d); root position only for WM/critic | official |
| Goal frame spacing | not stated | every 5 control steps (≈ 0.9 s look-ahead) | official |
| World-model window | k = 8 predicted steps, summed (Eq. 1) | 8 rows, 7 predicted steps, averaged | paper: k + 1 rows, 8 predictions, summed |
| WM loss channels / weights | `‖ŝ_j − s_j‖²` | root pose + joint pos/vel, Bryson weights (0.01 m, 0.02 rad, 0.1 rad, 3.14 rad/s) | official |
| "8-step error" (Fig. 3c) | state only, normalized by a nominal error | no separate metric | inferred: the Bryson-weighted per-step state loss on held-out / policy windows |
| WM input normalization | not stated | running mean/std of ŝ and processed action; ξ in [-1, 1] | official |
| WM precision | TF32 (Fig. 5) | bf16 autocast on CUDA | paper: fp32/TF32 |
| Analytic vs. learned heads | "learned or analytic" | dynamics learned; reward, observation, termination analytic | official |
| Termination head | — | `sigmoid((e − 1)/0.05)` from the real thresholds | official |
| Observation head | `g_ω(ŝ, ξ)` | `q − q0`, calibration offset ignored | adds the offset from ξ (matches the env's biased joint observation) |
| Velocity terms in the reward | BeyondMimic reward, frame not stated | yaw-aligned (env and WM head) | official, in the env and the analytic head |
| Actor optimizer | Adam β = (0.9, 0.95) | Muon on hidden matrices, Adam elsewhere | paper |
| LR schedule | cosine to 0.03× over 250k | none | paper, indexed by simulator steps |
| Critic minibatches | 4 shuffled minibatches per epoch | one permutation reused | paper: reshuffle each epoch |
| Bootstrap / λ-return clamp | — | clamped at `v_max = max_step_reward/(1 − γ)` | official |
| Critic during the actor step | — | frozen (its input `ŝ_H` carries gradient) | official |
| Imagined reference at clip end | — | holds the last frame | official |
| Imagination history seeding | — | 10 buffer rows ending at the start state, padded slots share one noise draw | official |
| Update-to-data | 0.4 | `replay_ratio = 16` | same quantity (4096 × 16 / (10 × 2048 × 8) = 0.4); `replay_ratio` kept when batches shrink |
| "Iteration" | 320k iterations | one simulator step of all envs | one simulator step (≈ 0.4 or 0.2 update rounds each) |

## 2. Task, Data and Environment

| Item | Paper | Official code | Ours |
|------|-------|---------------|------|
| Simulator / framework | MuJoCo-Warp | `mjlab_research` fork, Python 3.13 | mjlab 1.4.0, Python 3.11 |
| Motion data | BONES-SEED (129,514 clips) and LAFAN1 (40 clips) | — | LAFAN1 G1 retargeting, 40 clips (BONES-SEED licence excludes us) |
| Motion library | many clips | multi-clip loader with `motion_ends` | our own multi-clip loader (mjlab 1.4.0 loads one clip) |
| Clip end | — | `motion_end` truncation, resets never on a clip's last frame | official |
| Anchor body | root (pelvis) | `pelvis` (BeyondMimic: `torso_link`) | `pelvis` |
| Reset pose/velocity noise | not mentioned | kept from BeyondMimic | kept |
| Sim context sampling | per episode | per env at startup (mjlab DR events) | per env at startup |
| Torso COM offset in ξ | offset | absolute `body_ipos` normalized by the offset range | nominal COM subtracted |
| Forward kinematics | — | from `mjlab_research` | our own, level-batched, verified against MuJoCo to 1e-9 |
| Contact capacity | — | — | `nconmax = 128`, `njmax = 512` (mjlab's 35 / 250 overflow when a G1 lies on the ground) |
| Simulator-side observation | — | built from state by the analytic head + noise, own history ring | official |

## 3. Reset Sampling

| Item | Paper | Official code | Ours |
|------|-------|---------------|------|
| Bins | 1 s | 0.2 s on the concatenated timeline | paper: 1 s on each clip's own timeline |
| 10% "keep" share | ∝ past softmax weight | ∝ accumulated *squared* focus | paper |
| `G_b` estimator | running discounted return | 20-step buffered n-step returns, memory 256 | official |

## 4. Scale and Hardware (RTX A4000 16 GB vs. H100 80 GB)

| Item | Paper | Ours |
|------|-------|------|
| Envs | 4096 | 2048 |
| Imagined rollouts per update | 4096 | 1024 (BPTT memory ≈ 5.1 MB per rollout) |
| WM windows per update | 10 × 2048 | 10 × 2048 |
| Update rounds per simulator step | 0.4 | 0.2 (same `replay_ratio = 16`) |
| Training length | 320k iterations | wall-clock budgets (S3: 32.9 h cumulative) |
| Speed-ups | CUDA graphs, compile (official) | `torch.compile` on FK and dynamics, TF32; no CUDA graphs |

## 5. Evaluation and Baseline

| Item | Paper | Ours |
|------|-------|------|
| Deterministic evaluation | each motion once from its first frame, friction 1.0, no DR or noise | same (`evaluate.py --per-clip`); for single clips also 16 evenly spaced starts |
| Training normalized return | over the full episode | per episode, against the steps it could have tracked (clip end, 10 s limit) |
| PPO-Sim envs | 8192 (2× SuperMimic) | 2048: memory shared with a concurrent job |
| PPO-Sim networks | SuperMimic's actor and critic sizes | same; Gaussian head with learned std (init 1.0), critic input normalization |
| PPO-Sim hyperparameters | BeyondMimic | BeyondMimic (rsl-rl): its adaptive LR reached the 1e-5 floor within 2 h; S4-r2 (non-paper, floor 1e-4, stopped at ~4 h) learns much faster early but stays well below SuperMimic |
| Horizon/critic ablation | 40 clips, H up to 128 | S5-lite: single clip, H ∈ {8, 16, 32} |
| Official-code reference run (S7) | — | run by fork C at our A4000 config: [s7_official_reference.md](s7_official_reference.md); official 0.82 at 8,000 update rounds vs. ours 13,306 |

---

# SuperMimic 复现：论文、官方代码与本实现的差异

以论文为准；论文没有写明的地方沿用官方代码（[HybridRobotics/supermimic](https://github.com/hybridrobotics/supermimic)，基于 `mjlab_research` 分支）。本表与 `docs/design/supermimic/spec.md` §7 一致，并补充了实现过程中发现的条目。

## 1. 算法与训练循环

| 项目 | 论文 | 官方代码 | 本实现 |
|------|------|----------|--------|
| Actor 观测 | 本体感知，最近 10 帧（表 A.1） | `actor_obs="rep_state"`，`history_length=1` | 按论文（本体感知，10 帧）；官方设置可用 `--actor-obs rep_state` 开启。S8：官方设置每轮更新快 1.37 倍，约解释 S7 差距的 60% |
| Actor 目标 | 接下来 K = 10 帧，内容未列出 | 每帧 `[joint_pos, joint_vel]` + 参考根节点朝向（rot6d）；根节点位置只给世界模型和 critic | 沿用官方 |
| 目标帧间隔 | 未说明 | 每隔 5 个控制步（约 0.9 秒前瞻） | 沿用官方 |
| 世界模型窗口 | 预测 k = 8 步，求和（公式 1） | 8 行，预测 7 步，取平均 | 按论文：k + 1 行，预测 8 步，求和 |
| 世界模型损失通道与权重 | `‖ŝ_j − s_j‖²` | 根节点位姿 + 关节位置和速度，Bryson 权重（0.01 m、0.02 rad、0.1 rad、3.14 rad/s） | 沿用官方 |
| “8 步误差”（图 3c） | 只算状态，按名义误差归一化 | 没有单独的指标 | 推断：在留出窗口或策略数据窗口上的 Bryson 加权单步状态损失 |
| 世界模型输入归一化 | 未说明 | ŝ 和处理后动作的滑动均值与标准差；ξ 在 [-1, 1] | 沿用官方 |
| 世界模型数值精度 | TF32（图 5） | CUDA 上用 bf16 autocast | 按论文：fp32/TF32 |
| 解析头与学习头 | “学习或解析” | 动力学学习；reward、观测、终止解析 | 沿用官方 |
| 终止头 | — | 基于真实阈值的 `sigmoid((e − 1)/0.05)` | 沿用官方 |
| 观测头 | `g_ω(ŝ, ξ)` | `q − q0`，忽略标定偏差 | 从 ξ 加上偏差（与环境中带偏差的关节观测一致） |
| reward 中的速度项 | BeyondMimic reward，未说明坐标系 | 按偏航对齐（环境和世界模型头都是） | 沿用官方，环境和解析头都对齐 |
| Actor 优化器 | Adam β = (0.9, 0.95) | 隐藏层矩阵用 Muon，其余用 Adam | 按论文 |
| 学习率调度 | 25 万次内余弦衰减到 0.03 倍 | 无 | 按论文，按仿真步数计 |
| Critic minibatch | 每轮 4 个打乱的 minibatch | 共用一个打乱顺序 | 按论文：每轮重新打乱 |
| 自举值与 λ 回报的上限 | — | 限制在 `v_max = max_step_reward/(1 − γ)` | 沿用官方 |
| Actor 更新时的 critic | — | 冻结（输入 `ŝ_H` 仍带梯度） | 沿用官方 |
| 想象推演到片段末尾时的参考帧 | — | 停在最后一帧 | 沿用官方 |
| 想象推演的历史种子 | — | 回放池中以起始状态结尾的 10 行，填充槽位共享一次噪声 | 沿用官方 |
| 更新与数据比 | 0.4 | `replay_ratio = 16` | 同一个量（4096 × 16 / (10 × 2048 × 8) = 0.4）；缩小批量时保持 `replay_ratio` 不变 |
| “迭代” | 32 万次迭代 | 所有环境的一个仿真步 | 一个仿真步（每步约 0.4 或 0.2 轮更新） |

## 2. 任务、数据与环境

| 项目 | 论文 | 官方代码 | 本实现 |
|------|------|----------|--------|
| 仿真器与框架 | MuJoCo-Warp | `mjlab_research` 分支，Python 3.13 | mjlab 1.4.0，Python 3.11 |
| 动作数据 | BONES-SEED（129,514 段）和 LAFAN1（40 段） | — | LAFAN1 的 G1 重定向版，40 段（BONES-SEED 的许可证不适用于我们） |
| 动作库 | 多段 | 带 `motion_ends` 的多片段加载器 | 自己实现的多片段加载器（mjlab 1.4.0 只能加载一段） |
| 片段末尾 | — | `motion_end` 截断，重置点不落在片段最后一帧 | 沿用官方 |
| 锚点身体 | 根节点（骨盆） | `pelvis`（BeyondMimic 用 `torso_link`） | `pelvis` |
| 重置时的位姿和速度噪声 | 未提及 | 沿用 BeyondMimic | 保留 |
| 仿真上下文的采样 | 每个 episode | 每个环境在启动时采样（mjlab 域随机化事件） | 每个环境在启动时采样 |
| ξ 中的躯干质心偏移 | 偏移量 | 绝对 `body_ipos`，按偏移范围归一化 | 减去名义质心 |
| 正运动学 | — | 来自 `mjlab_research` | 自己实现，按层批量计算，与 MuJoCo 校验到 1e-9 |
| 接触数容量 | — | — | `nconmax = 128`，`njmax = 512`（mjlab 的 35 / 250 在 G1 躺地时会溢出） |
| 仿真端观测 | — | 由解析头从状态生成并加噪声，自己维护历史环 | 沿用官方 |

## 3. 重置采样

| 项目 | 论文 | 官方代码 | 本实现 |
|------|------|----------|--------|
| 分箱 | 1 秒 | 在拼接后的时间轴上按 0.2 秒 | 按论文：在每段片段自己的时间轴上按 1 秒 |
| 10% 的“保留”份额 | 按历史 softmax 权重的比例 | 按焦点权重*平方*的累计和 | 按论文 |
| `G_b` 估计方式 | 折扣回报的滑动估计 | 20 步缓冲的 n 步回报，记忆长度 256 | 沿用官方 |

## 4. 规模与硬件（RTX A4000 16 GB 对 H100 80 GB）

| 项目 | 论文 | 本实现 |
|------|------|--------|
| 环境数 | 4096 | 2048 |
| 每次更新的想象轨迹数 | 4096 | 1024（BPTT 显存约每条 5.1 MB） |
| 每次更新的世界模型窗口数 | 10 × 2048 | 10 × 2048 |
| 每个仿真步的更新轮数 | 0.4 | 0.2（`replay_ratio = 16` 不变） |
| 训练长度 | 32 万次迭代 | 按墙钟预算（S3：累计 32.9 小时） |
| 加速手段 | CUDA graph、compile（官方代码） | 对正运动学和动力学启用 `torch.compile`，TF32；未使用 CUDA graph |

## 5. 评估与基线

| 项目 | 论文 | 本实现 |
|------|------|--------|
| 确定性评估 | 每段动作从第一帧运行一次，摩擦 1.0，无随机化、无噪声 | 相同（`evaluate.py --per-clip`）；单片段时另外用 16 个均匀分布的起点 |
| 训练归一化回报 | 在整个 episode 上计算 | 按 episode 计算，分母是该 episode 理论上能跟踪的步数（片段末尾或 10 秒上限） |
| PPO-Sim 环境数 | 8192（SuperMimic 的 2 倍） | 2048：显存需与另一个任务共享 |
| PPO-Sim 网络 | 与 SuperMimic 的 actor 和 critic 同尺寸 | 相同；高斯输出头，标准差可学习（初始 1.0），critic 输入归一化 |
| PPO-Sim 超参数 | BeyondMimic | BeyondMimic（rsl-rl）：其自适应学习率在 2 小时内降到下限 1e-5；S4-r2（非论文设置，下限 1e-4，约 4 小时时停止）早期学得快得多，但仍远低于 SuperMimic |
| 时域与 critic 消融 | 40 段，H 最大 128 | S5-lite：单片段，H ∈ {8, 16, 32} |
| 官方代码对照运行（S7） | — | 由 fork C 按我们的 A4000 配置运行：[s7_official_reference.md](s7_official_reference.md)；官方 8,000 轮更新达到 0.82，我们 13,306 轮 |
