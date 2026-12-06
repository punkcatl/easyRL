# SuperMimic Reproduction Design Spec

## 1. Goal

Reproduce **SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model** (HybridRobotics; CoRL 2026 Oral, arXiv 2610.28480) on the Unitree G1 in mjlab, for learning purposes.

**Fidelity principle.** The paper is the source of truth. The official code, [HybridRobotics/supermimic](https://github.com/hybridrobotics/supermimic) (Apache-2.0), is the reference for details the paper leaves open. We write our own implementation and check it against the official code module by module. Every difference between paper, official code, and our implementation is listed in §7.

**Reproduction target.** The paper's **controlled LAFAN1 experiment** (Figure 4, §4.1, §4.3): 40 clips, 2.45 h of motion. On one H100, SuperMimic reaches a normalized return of 0.82 within 1.2 h, while PPO in the simulator (PPO-Sim) ends at 0.60 after 18 h on one GPU. This experiment fits our hardware and avoids the BONES-SEED license (§5).

**Non-goals.** The 129,514-motion BONES-SEED benchmark and the 3 h headline number, downstream goal interfaces (Appendix B/G), real-robot transfer.

## 2. The Paper in One Page

**Training loop (§3.1, Algorithm A.1).** One loop with three phases, all updated every iteration:
1. **Collect.** Roll out the policy in the simulator with action noise `ε ~ N(0, 0.1²)`; push transitions into a replay buffer (oldest replaced). Reset points come from return-based sampling.
2. **Fit the world model.** Sample k-step windows from the buffer and roll the dynamics forward autoregressively on the logged actions (Eq. 1).
3. **Improve the policy.** Start from replay-buffer states (Dyna style), imagine `H = 32` steps on-policy through the frozen world model, and backpropagate the imagined return into the policy (Eq. 2). Then fit the critic to GAE targets of the imagined rollout (Eq. 3).

**Return with soft survival weight.** `c_0 = 1`, `c_{t+1} = c_t (1 − d_{t+1})`, `J = E[Σ γ^t c_t r_{t+1}]`. The simulator gives hard terminations; the world model predicts a termination probability `d̂ ∈ [0, 1]` so the survival weight stays differentiable.

**Deterministic world model (§3.2).** Simulator randomness has known sources, so the model is deterministic. It conditions on the per-episode **sim context** `ξ` (friction, joint calibration offsets, torso center-of-mass offset) and predicts the noise-free observation; sensor noise `η` is re-added outside the model.
`ŝ_{t+1} = f_ω(ŝ_t, a_t, ξ)`, `r̂_{t+1} = r_ω(ŝ_t, a_t, g_t)`, `ō̂_t = g_ω(ŝ_t, ξ)`, `d̂_t = d_ω(ŝ_t, g_t)`. Each head is either learned or analytic.

**World-model loss (Eq. 1).** On k-step windows (`k = 8`), seeded at the logged state and rolled on logged actions:
`L_WM = E Σ_{j=1..k} [ ‖ŝ_j − s_j‖² + (r̂_j − r_j)² + ‖ō̂_j − ō_j‖² + BCE(d̂_j, d_j) ]`, where analytic heads contribute no term.

**Policy objective (Eq. 2).** `Ĵ(θ) = E[ Σ_{t=0..H−1} γ^t ĉ_t r̂_{t+1} + γ^H ĉ_H V_ψ(ŝ_H, g_H, ξ) ]`, with `a_t = π_θ(ō̂_t + η_t, g_t)`. The policy is **deterministic**. BPTT gives a first-order gradient through the model's Jacobians.

**Critic (Eq. 3).** GAE-style λ-returns computed backward over the imagined rollout only, `R̂_t = r̂_{t+1} + γ(1 − d̂_{t+1})((1 − λ)V_{t+1} + λ R̂_{t+1})`, starting from `R̂_H = V_H`. Targets are fixed while the critic is fit. No target network (unlike SHAC).

**Task (Appendix A).** BeyondMimic motion tracking with two changes: no self-collision penalty, joint-limit weight −10 → −2. Termination when the root deviates beyond `|e_{p,z}| > 0.25 m` or `e_tilt > 0.8`, with no end-effector termination. No root-velocity pushes in domain randomization.

| Reward term | Form | Weight |
|-------------|------|--------|
| Body position | `exp(−mean_b ‖p_b^des − p_b‖² / 0.3²)` | 1.0 |
| Body orientation | `exp(−mean_b ‖log(R_b^des R_bᵀ)‖² / 0.4²)` | 1.0 |
| Body linear velocity | `exp(−mean_b ‖v_b^des − v_b‖² / 1.0²)` | 1.0 |
| Body angular velocity | `exp(−mean_b ‖ω_b^des − ω_b‖² / 3.14²)` | 1.0 |
| Root position | `exp(−‖p_root^des − p_root‖² / 0.3²)` | 0.5 |
| Root orientation | `exp(−‖log(R_root^des R_rootᵀ)‖² / 0.4²)` | 0.5 |
| Action smoothness | `‖a_t − a_{t−1}‖²` | −0.1 |
| Joint limit | `Σ_j max(0, q_j − q_j^max) + max(0, q_j^min − q_j)` | −2 |

**Observation (Table A.1).** Joint positions relative to default (29, noise ±0.01), joint velocities (29, ±0.5), base angular velocity (3, ±0.2), projected gravity (3, ±0.05), previous action (29). The policy receives the **last 10 observations**. The goal is the next **K = 10** reference frames.

**Action.** `q_sp = α a_t + q_0`. Low PD gains make the setpoint a proxy for torque (as in BeyondMimic).

**Sim context ξ (Table A.3).** Friction `U[0.3, 1.2]`; joint calibration offsets `U[−0.01, 0.01]` rad; torso COM offset `Δx ~ U[−0.025, 0.025]`, `Δy, Δz ~ U[−0.05, 0.05]` m.

**Networks (Table A.4).**

| Network | Input | Output | Architecture |
|---------|-------|--------|--------------|
| Dynamics `f_ω` | `ŝ_t, a_t, ξ` | `ŝ_{t+1}` | MLP (2048, 2048, 2048) |
| Motion encoder | K = 10 future reference frames | latent `z` (32-D, tanh) | MLP (2048, 1024, 512, 256) |
| Shared decoder | `z`, last 10 observations | `a_t` | MLP (2048, 1024, 512, 256) |
| Critic `V_ψ` | `ŝ_t, g_t, ξ` | scalar | MLP (256, 128) |

**Return-based reset sampling (Appendix D.1).** Split the motion timeline into 1 s bins, each with a running discounted-return estimate `G_b`. Resets mix 50% uniform over bins, 40% `softmax_b(−25 G_b / G_max)`, and 10% proportional to each bin's past softmax weight.

**Hyperparameters (Table A.5, one-GPU column).**

| Group | Parameter | Value |
|-------|-----------|-------|
| World model | window `k` | 8 |
| | optimizer / lr | Adam / 2×10⁻⁴ |
| | batch | 10 batches of 2048 windows per update |
| | grad clip | global norm 1.0 |
| Policy | horizon `H` | 32 |
| | optimizer / lr | Adam β = (0.9, 0.95) / 2×10⁻⁴ |
| | batch | 4096 imagined rollouts per update |
| | grad clip | global norm 1.0, then element-wise 0.1 |
| | discount γ | 0.99 |
| Critic | GAE λ | 0.95 |
| | optimizer / lr | Adam / 2×10⁻⁴, grad clip 1.0 |
| | epochs | 5 per update, 4 shuffled minibatches each |
| Collection | envs per GPU | 4096 |
| | action noise | `N(0, 0.1²)` per dim |
| | replay buffer | 1000 steps per env |
| Schedule | update-to-data ratio | 0.4 |
| | policy updates per WM update | 1 |
| | lr schedule | cosine decay to 0.03× over 250k iterations, then constant |
| | length | 320k iterations |

**Key results to reproduce (LAFAN1, Figure 4).**

| Claim | Paper value |
|-------|-------------|
| SuperMimic reaches return 0.82 | within 1.2 h on one H100 |
| PPO-Sim final return in 18 h | 0.60 (1 GPU), 0.70 (4), 0.72 (8) |
| Without critic | training fails at `H ≤ 16`; critic-free `H = 32` ≈ critic `H = 16` |
| `H = 32` with critic | reaches 0.82 fastest; `H = 64 → 128` nearly triples the time |
| World-model 8-step error (normalized, state only) | 0.007–0.011 (Figure 3c, on BONES-SEED sweep) |
| WM vs. MuJoCo-Warp speed | > 10× at 2k–16k envs (Figure 5a) |

## 3. Hardware Scaling

| | Paper | Ours |
|---|---|---|
| GPU | H100 80 GB SXM5 | RTX A4000 16 GB |
| Relative throughput | 1 | roughly 1/6 to 1/8 (fp32/TF32), 1/5 memory |

Plan: keep the algorithm, networks, `k`, `H`, γ, λ, clip values, and reward unchanged. Reduce only batch-like quantities (simulator envs, WM windows per batch, imagined rollouts per update) until training fits in 16 GB, and record the exact values in `training_log.md`. **Success means reproducing the ordering and shape of the results** (SuperMimic ≫ PPO-Sim at matched wall-clock; the H/critic ablation pattern; stable WM error), not the absolute 1.2 h.

Rough memory estimate for BPTT: 4096 rollouts × 32 steps × (dynamics activations 3×2048 + policy activations ≈ 7.7k) × 4 bytes ≈ 7 GB before autograd overhead, so the paper's 4096 rollouts likely need to drop to 1024–2048. To be measured in Task 1.

## 4. Architecture

```
applications/g1_supermimic/
├── pyproject.toml
├── training_log.md
├── src/
│   ├── data/
│   │   └── convert_lafan.py         ← 40 LAFAN1 G1 CSVs → mjlab motion npz
│   ├── task/
│   │   └── tracking_cfg.py          ← mjlab tracking task modified per Appendix A
│   ├── wm/
│   │   ├── representation.py        ← GenCoord state ŝ, analytic obs/reward/termination heads
│   │   ├── sim_context.py           ← ξ from domain-randomization draws (Table A.3)
│   │   ├── dynamics.py              ← f_ω MLP (2048×3)
│   │   └── wm_learner.py            ← Eq. 1, k-step autoregressive fit
│   ├── policy/
│   │   ├── networks.py              ← motion encoder, shared decoder, critic (Table A.4)
│   │   ├── imagination.py           ← H-step on-policy rollout through frozen f_ω
│   │   └── policy_learner.py        ← Eq. 2 (BPTT) and Eq. 3 (critic)
│   ├── runner/
│   │   ├── replay_buffer.py         ← per-env ring buffer, k-step windows, start states
│   │   ├── reset_sampler.py         ← return-based reset sampling (Appendix D.1)
│   │   └── runner.py                ← Algorithm A.1 loop
│   ├── baselines/
│   │   └── ppo_sim.py               ← PPO-Sim with BeyondMimic hyperparameters
│   └── scripts/
│       ├── train.py
│       ├── play.py
│       └── evaluate.py              ← normalized return, failed clips, WM 8-step error
└── tests/
```

## 5. Data

- **Default: LAFAN1 G1 retargeting** ([lvhaidong/LAFAN1_Retargeting_Dataset](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset)): exactly the 40 clips (walk, run, sprint, jumps, dance, fight, fall-and-get-up) that match the paper's LAFAN1 setting. CC BY-NC-ND 4.0, local only, never committed.
- **BONES-SEED is out of scope by default.** Its license (HuggingFace gated, `bones-seed-license`) admits only academic users at non-profit institutions or companies with annual revenue below 1M USD. Using it requires your explicit confirmation that you qualify. It is also 23.5 GB for the G1 subset.
- Conversion reuses mjlab's `csv_to_npz.py`, the same path as the AMP project.

## 6. Analytic vs. Learned Heads

The paper says each head is "either learned or analytic" without listing which. The official code (`envs/world_model_env.py`, `representations.py`, `utils/tracking_reward.py`) uses:

| Head | Official code | Ours |
|------|---------------|------|
| Dynamics `f_ω` | learned MLP | learned MLP |
| Reward `r_ω` | analytic: tracking reward computed from `ŝ` and the reference | same |
| Observation `g_ω` | analytic: proprioceptive terms derived from `ŝ` | same |
| Termination `d_ω` | analytic soft rule: `sigmoid((normalized_error − 1) / 0.05)` from the real thresholds | same |

So in practice Eq. 1 reduces to the state term `Σ ‖ŝ_j − s_j‖²`. The learned-head variant (with BCE on termination) is a possible extension, not the default.

## 7. Paper vs. Official Code vs. Ours

| Item | Paper | Official code default | Ours (default) |
|------|-------|----------------------|----------------|
| Actor observation | proprioception, last 10 frames (Table A.1) | `actor_obs="rep_state"`, `history_length=1` | **paper** (proprio, 10 frames); code setting as a switch |
| State representation | not specified | `gencoord` (also `maxcoord`) | `gencoord` |
| Update-to-data | 0.4 | `replay_ratio = 16` | same quantity: 4096 × 16 / (10 × 2048 × 8) = 0.4 update rounds per simulator step; `replay_ratio` is kept fixed when batch sizes are scaled down |
| "Iteration" | 320k iterations, cosine LR over 250k | loop iteration = one simulator step | **one simulator step** (320k steps ≈ 128k update rounds); the LR schedule is indexed by simulator steps |
| Actor optimizer | Adam β = (0.9, 0.95) | Muon on hidden matrices, Adam elsewhere | **paper**: Adam |
| LR schedule | cosine to 0.03× over 250k | none | **paper** |
| Critic minibatch shuffle | 4 shuffled minibatches per epoch | one permutation reused | **paper**: reshuffle each epoch |
| Reset-sampler bins | 1 s bins | 0.2 s bins on the concatenated timeline | **paper**: 1 s bins on each clip's own timeline; `G_b` estimator details from official |
| Policy learner | actor–critic (BPTT + critic) | `actor-critic` default, `bptt` option | actor–critic; critic-free as ablation |
| Termination head | "learned or analytic" | analytic soft rule | analytic soft rule |
| Python / mjlab | — | Python 3.13 + `mjlab_research` fork | Python 3.11 + mjlab 1.4.0 (our env) |
| Scale | 4096 envs, 4096 rollouts, H100 | same | **A4000 config**: 2048 envs, WM 10 × 2048 windows (as paper), 1024 imagined rollouts per update (memory ≈ 5.1 MB per rollout), `replay_ratio = 16` kept, so 0.2 update rounds per simulator step; TF32 and `torch.compile` on; wall-clock budgets instead of 320k iterations |
| Goal window spacing | K = 10 future frames, spacing not stated | 10 frames, every 5 control steps (≈ 0.9 s look-ahead) | official |
| Velocity terms in the reward | BeyondMimic reward, frame not stated | yaw-aligned (`mjlab_research` env and WM head both rotate reference velocities to the robot heading) | **official, yaw-aligned**, in both the env and the analytic head (mjlab 1.4.0's original BeyondMimic compares in the world frame; body positions are already re-anchored to the robot heading, so aligned velocities are consistent) |
| World-model window | k = 8 predicted steps, summed (Eq. 1) | 8 rows, 7 predicted steps, averaged | **paper**: k + 1 rows, 8 predictions, summed |
| World-model precision | TF32 (Figure 5) | bf16 autocast on CUDA | **paper**: fp32/TF32 |
| Calibration offset in the observation head | `g_ω(ŝ, ξ)` | `q − q0`, offset ignored | adds the offset from ξ, matching the env's biased joint observation |
| Torso COM offset in ξ | offset `Δx, Δy, Δz` | absolute `body_ipos`, normalized by the offset range | nominal COM subtracted, so ξ holds the offset itself |
| Anchor body | root (pelvis) | `pelvis` (BeyondMimic uses `torso_link`) | `pelvis` |
| Reset pose/velocity randomization | not mentioned | kept from BeyondMimic | kept |
| Replay-buffer sampling | not stated | env-stratified (uniform env, then window) | official |
| Sim-context sampling | per episode | per env at startup (mjlab DR events) | per env at startup; noted as a difference |
| Python package layout | — | `src/supermimic/` | `src/g1_supermimic/` (the name `src` collides with other mjlab task packages) |

Any other difference found during implementation is added to this table before training.

## 8. Experiments and Acceptance

| ID | Experiment | Pass criterion |
|----|------------|----------------|
| S1 | WM-only fit on data from a fixed policy | 8-step normalized state error converges and stays flat on held-out windows |
| S2 | SuperMimic on a single walk clip | Clip tracked to the end without termination |
| S3 | SuperMimic on all 40 LAFAN1 clips | Normalized return rises monotonically and approaches 0.82 |
| S4 | PPO-Sim on the same 40 clips, same wall-clock budget | SuperMimic's return ≫ PPO-Sim's at matched time (paper: 0.82 vs. ≤ 0.60) |
| S5 | Horizon/critic ablation: H ∈ {8, 16, 32, 64}, with and without critic | Pattern matches §4.3: no-critic fails at H ≤ 16; H = 32 with critic is fastest |
| S6 | Throughput: world model vs. MuJoCo-Warp at 512–16k envs | World model faster at practical batch sizes (paper: > 10× on H100) |
| S7 | Reference run of the official code on the same machine and data | Our S3 curve within the official run's range at matched settings |

Metrics follow the paper's definitions: normalized return = undiscounted episode reward sum / maximum possible sum; a clip fails if it triggers the training termination; WM error is the 8-step state error normalized by a predefined nominal error, measured online on policy rollouts.

## 9. Risks

- **BPTT instability** (exploding gradients through 32 model steps). The paper's two-stage clipping (global 1.0, then element-wise 0.1) is the first line of defense; keep it exactly.
- **Memory.** The 3×2048 dynamics MLP inside a 32-step graph dominates memory; reduce rollouts per update before touching `H`.
- **Model exploitation.** The policy may exploit world-model errors. Track the gap between imagined and simulator returns.
- **Official code depends on a research fork of mjlab** (Python 3.13). The S7 reference run needs a separate uv environment.

## 10. Open Questions

1. Confirm LAFAN1 use is acceptable (non-commercial, local only), and that BONES-SEED stays out of scope.
2. Confirm that "reproduce the shape of the results at reduced scale" is an acceptable success criterion given the A4000.

---

# SuperMimic 复现设计文档

## 1. 目标

在 mjlab 中用 Unitree G1 复现 **SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model**（HybridRobotics；CoRL 2026 Oral，arXiv 2610.28480），用于学习。

**忠实原则。** 以论文为准。官方代码 [HybridRobotics/supermimic](https://github.com/hybridrobotics/supermimic)（Apache-2.0）作为论文没写清的细节的参考。我们自己实现，并逐模块对照官方代码检查。论文、官方代码和我们实现之间的所有差异都列在 §7。

**复现目标。** 论文中的 **LAFAN1 对照实验**（图 4、§4.1、§4.3）：40 段动作，共 2.45 小时。在 1 张 H100 上，SuperMimic 在 1.2 小时内达到归一化回报 0.82；而在仿真器中用 PPO 训练（PPO-Sim），1 张 GPU 训练 18 小时最终只到 0.60。这个实验适合我们的硬件，也不涉及 BONES-SEED 的许可问题（§5）。

**不做的事。** 12.9 万段动作的 BONES-SEED benchmark 和“3 小时”这个标题数字、下游目标接口（附录 B/G）、实机迁移。

## 2. 论文要点

**训练循环（§3.1，算法 A.1）。** 一个循环包含三个阶段，每轮都会更新：
1. **采集。** 在仿真器中运行策略并加动作噪声 `ε ~ N(0, 0.1²)`，把转移放入回放池（替换最旧的数据）。重置点由按回报采样决定。
2. **拟合世界模型。** 从回放池采样 k 步窗口，用记录的动作让动力学模型自回归地向前推演（公式 1）。
3. **改进策略。** 从回放池中的状态出发（Dyna 方式），在冻结的世界模型中按当前策略想象 `H = 32` 步，把想象回报反向传播到策略（公式 2）。然后用想象轨迹的 GAE 目标拟合 critic（公式 3）。

**带软生存权重的回报。** `c_0 = 1`，`c_{t+1} = c_t (1 − d_{t+1})`，`J = E[Σ γ^t c_t r_{t+1}]`。仿真器给出硬终止；世界模型预测终止概率 `d̂ ∈ [0, 1]`，使生存权重保持可微。

**确定性世界模型（§3.2）。** 仿真器的随机性来源是已知的，所以模型是确定性的。它以每个 episode 的**仿真上下文** `ξ`（摩擦系数、关节标定偏差、躯干质心偏移）为条件，预测无噪声的观测；传感器噪声 `η` 在模型外部重新加上。
`ŝ_{t+1} = f_ω(ŝ_t, a_t, ξ)`，`r̂_{t+1} = r_ω(ŝ_t, a_t, g_t)`，`ō̂_t = g_ω(ŝ_t, ξ)`，`d̂_t = d_ω(ŝ_t, g_t)`。每个预测头要么是学出来的，要么是解析计算的。

**世界模型损失（公式 1）。** 在 k 步窗口（`k = 8`）上，从记录的状态出发，用记录的动作推演：
`L_WM = E Σ_{j=1..k} [ ‖ŝ_j − s_j‖² + (r̂_j − r_j)² + ‖ō̂_j − ō_j‖² + BCE(d̂_j, d_j) ]`，解析头不产生损失项。

**策略目标（公式 2）。** `Ĵ(θ) = E[ Σ_{t=0..H−1} γ^t ĉ_t r̂_{t+1} + γ^H ĉ_H V_ψ(ŝ_H, g_H, ξ) ]`，其中 `a_t = π_θ(ō̂_t + η_t, g_t)`。策略是**确定性的**。BPTT 通过模型的雅可比矩阵得到一阶梯度。

**Critic（公式 3）。** 只在想象轨迹上反向计算 GAE 式的 λ 回报，`R̂_t = r̂_{t+1} + γ(1 − d̂_{t+1})((1 − λ)V_{t+1} + λ R̂_{t+1})`，从 `R̂_H = V_H` 开始。拟合 critic 时目标保持固定。没有目标网络（与 SHAC 不同）。

**任务（附录 A）。** BeyondMimic 动作跟踪，有两处改动：去掉自碰撞惩罚，关节限位惩罚权重从 −10 改为 −2。根节点偏离超过 `|e_{p,z}| > 0.25 m` 或 `e_tilt > 0.8` 时终止，不再因末端执行器偏离而终止。域随机化中不加根节点速度扰动。

| Reward 项 | 形式 | 权重 |
|-----------|------|------|
| 连杆位置 | `exp(−mean_b ‖p_b^des − p_b‖² / 0.3²)` | 1.0 |
| 连杆朝向 | `exp(−mean_b ‖log(R_b^des R_bᵀ)‖² / 0.4²)` | 1.0 |
| 连杆线速度 | `exp(−mean_b ‖v_b^des − v_b‖² / 1.0²)` | 1.0 |
| 连杆角速度 | `exp(−mean_b ‖ω_b^des − ω_b‖² / 3.14²)` | 1.0 |
| 根节点位置 | `exp(−‖p_root^des − p_root‖² / 0.3²)` | 0.5 |
| 根节点朝向 | `exp(−‖log(R_root^des R_rootᵀ)‖² / 0.4²)` | 0.5 |
| 动作平滑 | `‖a_t − a_{t−1}‖²` | −0.1 |
| 关节限位 | `Σ_j max(0, q_j − q_j^max) + max(0, q_j^min − q_j)` | −2 |

**观测（表 A.1）。** 相对默认姿态的关节位置（29 维，噪声 ±0.01）、关节速度（29 维，±0.5）、基座角速度（3 维，±0.2）、重力投影（3 维，±0.05）、上一步动作（29 维）。策略接收**最近 10 帧观测**。目标是接下来 **K = 10** 帧参考动作。

**动作。** `q_sp = α a_t + q_0`。较低的 PD 增益使这个设定值实际上相当于力矩（与 BeyondMimic 相同）。

**仿真上下文 ξ（表 A.3）。** 摩擦系数 `U[0.3, 1.2]`；关节标定偏差 `U[−0.01, 0.01]` rad；躯干质心偏移 `Δx ~ U[−0.025, 0.025]`，`Δy, Δz ~ U[−0.05, 0.05]` m。

**网络（表 A.4）。**

| 网络 | 输入 | 输出 | 结构 |
|------|------|------|------|
| 动力学 `f_ω` | `ŝ_t, a_t, ξ` | `ŝ_{t+1}` | MLP (2048, 2048, 2048) |
| 动作编码器 | 接下来 K = 10 帧参考动作 | 隐变量 `z`（32 维，tanh） | MLP (2048, 1024, 512, 256) |
| 共享解码器 | `z`、最近 10 帧观测 | `a_t` | MLP (2048, 1024, 512, 256) |
| Critic `V_ψ` | `ŝ_t, g_t, ξ` | 标量 | MLP (256, 128) |

**按回报重置采样（附录 D.1）。** 把动作时间轴按 1 秒分段，每段维护一个折扣回报的滑动估计 `G_b`。重置点按以下比例混合采样：50% 在各段间均匀采样，40% 按 `softmax_b(−25 G_b / G_max)` 采样，10% 按各段历史 softmax 权重采样。

**超参数（表 A.5，单 GPU 一列）。**

| 分组 | 参数 | 取值 |
|------|------|------|
| 世界模型 | 窗口 `k` | 8 |
| | 优化器 / 学习率 | Adam / 2×10⁻⁴ |
| | batch | 每次更新 10 个 batch，每个 2048 个窗口 |
| | 梯度裁剪 | 全局范数 1.0 |
| 策略 | 想象时域 `H` | 32 |
| | 优化器 / 学习率 | Adam β = (0.9, 0.95) / 2×10⁻⁴ |
| | batch | 每次更新 4096 条想象轨迹 |
| | 梯度裁剪 | 先全局范数 1.0，再逐元素 0.1 |
| | 折扣 γ | 0.99 |
| Critic | GAE λ | 0.95 |
| | 优化器 / 学习率 | Adam / 2×10⁻⁴，梯度裁剪 1.0 |
| | 训练轮数 | 每次更新 5 轮，每轮 4 个打乱的 minibatch |
| 采集 | 每张 GPU 的环境数 | 4096 |
| | 动作噪声 | 每维 `N(0, 0.1²)` |
| | 回放池 | 每个环境 1000 步 |
| 调度 | 更新与数据比（UTD） | 0.4 |
| | 每次世界模型更新对应的策略更新次数 | 1 |
| | 学习率调度 | 25 万轮内余弦衰减到 0.03 倍，之后保持不变 |
| | 训练长度 | 32 万轮 |

**要复现的关键结果（LAFAN1，图 4）。**

| 结论 | 论文数值 |
|------|----------|
| SuperMimic 达到回报 0.82 | 1 张 H100 上 1.2 小时内 |
| PPO-Sim 18 小时的最终回报 | 0.60（1 张 GPU）、0.70（4 张）、0.72（8 张） |
| 不用 critic | `H ≤ 16` 时训练失败；不用 critic 的 `H = 32` 约等于用 critic 的 `H = 16` |
| 用 critic、`H = 32` | 最快达到 0.82；`H` 从 64 增加到 128，所需时间接近三倍 |
| 世界模型 8 步误差（归一化，只算状态） | 0.007 到 0.011（图 3c，BONES-SEED 数据规模扫描） |
| 世界模型与 MuJoCo-Warp 的速度对比 | 在 2k 到 16k 个环境时快 10 倍以上（图 5a） |

## 3. 硬件规模调整

| | 论文 | 我们 |
|---|---|---|
| GPU | H100 80 GB SXM5 | RTX A4000 16 GB |
| 相对算力 | 1 | 大约 1/6 到 1/8（fp32/TF32），显存 1/5 |

做法：算法、网络、`k`、`H`、γ、λ、裁剪值和 reward 保持不变。只缩小与批量相关的量（仿真环境数、每批世界模型窗口数、每次更新的想象轨迹数），直到训练能放进 16 GB 显存，并把具体数值记录在 `training_log.md` 中。**成功的标准是复现结果的相对关系和曲线形状**（同样墙钟时间下 SuperMimic 远好于 PPO-Sim；H 与 critic 消融的规律；世界模型误差稳定），而不是 1.2 小时这个绝对数字。

BPTT 显存粗估：4096 条轨迹 × 32 步 ×（动力学激活 3×2048 + 策略激活约 7.7k）× 4 字节 ≈ 7 GB，还不算自动求导的额外开销。所以论文的 4096 条轨迹很可能要降到 1024 到 2048 条，具体在任务 1 中实测。

## 4. 架构

```
applications/g1_supermimic/
├── pyproject.toml
├── training_log.md
├── src/
│   ├── data/
│   │   └── convert_lafan.py         ← 40 个 LAFAN1 G1 CSV → mjlab 动作 npz
│   ├── task/
│   │   └── tracking_cfg.py          ← 按附录 A 修改的 mjlab tracking 任务
│   ├── wm/
│   │   ├── representation.py        ← GenCoord 状态 ŝ，解析的观测 / reward / 终止头
│   │   ├── sim_context.py           ← 由域随机化参数构成的 ξ（表 A.3）
│   │   ├── dynamics.py              ← f_ω MLP（2048×3）
│   │   └── wm_learner.py            ← 公式 1，k 步自回归拟合
│   ├── policy/
│   │   ├── networks.py              ← 动作编码器、共享解码器、critic（表 A.4）
│   │   ├── imagination.py           ← 在冻结的 f_ω 中按当前策略推演 H 步
│   │   └── policy_learner.py        ← 公式 2（BPTT）和公式 3（critic）
│   ├── runner/
│   │   ├── replay_buffer.py         ← 按环境划分的环形缓冲，k 步窗口，起始状态
│   │   ├── reset_sampler.py         ← 按回报重置采样（附录 D.1）
│   │   └── runner.py                ← 算法 A.1 的主循环
│   ├── baselines/
│   │   └── ppo_sim.py               ← 使用 BeyondMimic 超参数的 PPO-Sim
│   └── scripts/
│       ├── train.py
│       ├── play.py
│       └── evaluate.py              ← 归一化回报、失败片段数、世界模型 8 步误差
└── tests/
```

## 5. 数据

- **默认：LAFAN1 的 G1 重定向版**（[lvhaidong/LAFAN1_Retargeting_Dataset](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset)）：正好 40 段（走、跑、冲刺、跳跃、舞蹈、格斗、摔倒起身），与论文的 LAFAN1 设置一致。许可证 CC BY-NC-ND 4.0，只放本地，绝不提交。
- **默认不使用 BONES-SEED。** 它的许可证（HuggingFace 需申请，`bones-seed-license`）只允许非营利机构的学术用户，或年营收低于 100 万美元的公司使用。要使用它，需要你明确确认自己符合条件。另外它的 G1 部分有 23.5 GB。
- 转换流程复用 mjlab 的 `csv_to_npz.py`，与 AMP 项目相同。

## 6. 解析头与学习头

论文只说每个预测头“要么学出来，要么解析计算”，没有列出具体哪些。官方代码（`envs/world_model_env.py`、`representations.py`、`utils/tracking_reward.py`）的做法是：

| 预测头 | 官方代码 | 我们 |
|--------|----------|------|
| 动力学 `f_ω` | 学习的 MLP | 学习的 MLP |
| Reward `r_ω` | 解析：由 `ŝ` 和参考动作计算跟踪 reward | 相同 |
| 观测 `g_ω` | 解析：从 `ŝ` 推导本体感知各项 | 相同 |
| 终止 `d_ω` | 解析的软规则：基于真实阈值计算 `sigmoid((归一化误差 − 1) / 0.05)` | 相同 |

所以实际上公式 1 只剩下状态项 `Σ ‖ŝ_j − s_j‖²`。学习式预测头（终止项用 BCE）可以作为扩展，不作为默认。

## 7. 论文、官方代码与我们实现的差异

| 项目 | 论文 | 官方代码默认值 | 我们（默认） |
|------|------|----------------|-------------|
| Actor 观测 | 本体感知，最近 10 帧（表 A.1） | `actor_obs="rep_state"`，`history_length=1` | **按论文**（本体感知，10 帧）；代码的设置作为可切换选项 |
| 状态表示 | 未说明 | `gencoord`（也支持 `maxcoord`） | `gencoord` |
| 更新与数据比 | 0.4 | `replay_ratio = 16` | 是同一个量：4096 × 16 / (10 × 2048 × 8) = 每个仿真步 0.4 轮更新；缩小批量时保持 `replay_ratio` 不变 |
| “迭代” | 32 万次迭代，学习率在 25 万次内余弦衰减 | 循环一次 = 一个仿真步 | **一个仿真步**（32 万步约等于 12.8 万轮更新）；学习率调度按仿真步计数 |
| Actor 优化器 | Adam β = (0.9, 0.95) | 隐藏层矩阵用 Muon，其余用 Adam | **按论文**：Adam |
| 学习率调度 | 余弦衰减到 0.03 倍，25 万次内 | 无 | **按论文** |
| Critic minibatch 打乱 | 每轮 4 个打乱的 minibatch | 共用一个打乱顺序 | **按论文**：每轮重新打乱 |
| 重置采样分箱 | 1 秒一箱 | 0.2 秒一箱，在拼接后的时间轴上 | **按论文**：在每个片段自己的时间轴上 1 秒一箱；`G_b` 的估计细节按官方 |
| 策略学习器 | actor–critic（BPTT + critic） | 默认 `actor-critic`，可选 `bptt` | actor–critic；去掉 critic 作为消融 |
| 终止头 | “学习或解析” | 解析软规则 | 解析软规则 |
| Python / mjlab | — | Python 3.13 + `mjlab_research` 分支 | Python 3.11 + mjlab 1.4.0（我们现有的环境） |
| 规模 | 4096 个环境、4096 条轨迹、H100 | 相同 | **A4000 配置**：2048 个环境，世界模型每次 10 × 2048 个窗口（与论文相同），每次策略更新 1024 条想象轨迹（每条约占 5.1 MB 显存），保持 `replay_ratio = 16`，即每个仿真步 0.2 轮更新；开启 TF32 和 `torch.compile`；按墙钟时间预算训练，不跑满 32 万次迭代 |
| 目标帧间隔 | K = 10 帧未来参考，间隔未说明 | 10 帧，每隔 5 个控制步取一帧（约 0.9 秒前瞻） | 按官方 |
| reward 中的速度项 | BeyondMimic 的 reward，未说明坐标系 | 按偏航对齐（`mjlab_research` 的环境和世界模型解析头都把参考速度转到机器人朝向下） | **按官方，偏航对齐**，环境和解析头同时采用（mjlab 1.4.0 原版 BeyondMimic 在世界系中比较；连杆位置本来就按机器人朝向重新锚定，速度对齐后两者一致） |
| 世界模型窗口 | 预测 k = 8 步，按步求和（公式 1） | 8 行，预测 7 步，取平均 | **按论文**：k + 1 行，预测 8 步，求和 |
| 世界模型数值精度 | TF32（图 5） | CUDA 上用 bf16 autocast | **按论文**：fp32/TF32 |
| 观测头中的关节标定偏差 | `g_ω(ŝ, ξ)` | `q − q0`，忽略偏差 | 从 ξ 中加回偏差，与环境给出的带偏差关节观测一致 |
| ξ 中的躯干质心偏移 | 偏移量 `Δx, Δy, Δz` | 绝对 `body_ipos`，再按偏移范围归一化 | 先减去名义质心，ξ 中存的就是偏移量本身 |
| 锚点身体 | 根节点（骨盆） | `pelvis`（BeyondMimic 用 `torso_link`） | `pelvis` |
| 重置时的姿态和速度随机化 | 未提及 | 沿用 BeyondMimic | 保留 |
| 回放池采样 | 未说明 | 按环境分层（先均匀选环境，再选窗口） | 按官方 |
| 仿真上下文的采样 | 每个 episode 一次 | 启动时每个环境采样一次（mjlab 域随机化事件） | 启动时每个环境一次；作为差异记录 |
| Python 包结构 | — | `src/supermimic/` | `src/g1_supermimic/`（`src` 这个名字会和其他 mjlab 任务包冲突） |

实现过程中发现的其他差异，都在训练前补充到这张表里。

## 8. 实验与验收标准

| 编号 | 实验 | 通过标准 |
|------|------|----------|
| S1 | 只拟合世界模型，数据来自固定策略 | 8 步归一化状态误差收敛，并在留出窗口上保持平稳 |
| S2 | 在单个走路片段上训练 SuperMimic | 片段能完整跟踪到结束，不触发终止 |
| S3 | 在全部 40 段 LAFAN1 上训练 SuperMimic | 归一化回报单调上升并接近 0.82 |
| S4 | 在同样 40 段上训练 PPO-Sim，墙钟时间预算相同 | 同样时间下 SuperMimic 的回报远高于 PPO-Sim（论文：0.82 对 ≤ 0.60） |
| S5 | 时域与 critic 消融：H ∈ {8, 16, 32, 64}，分别带和不带 critic | 规律与 §4.3 一致：不带 critic 时 H ≤ 16 失败；带 critic 的 H = 32 最快 |
| S6 | 吞吐量：世界模型与 MuJoCo-Warp 在 512 到 16k 个环境下对比 | 在实际使用的批量下世界模型更快（论文：H100 上快 10 倍以上） |
| S7 | 在同一台机器、同样数据上跑一次官方代码作为对照 | 设置一致时，我们 S3 的曲线落在官方运行结果的范围内 |

指标按论文定义：归一化回报 = episode 内未折扣 reward 之和 / 可能的最大值；触发训练时的终止条件即视为片段失败；世界模型误差是 8 步状态误差除以预设的名义误差，在策略 rollout 上在线测量。

## 9. 风险

- **BPTT 不稳定**（梯度穿过 32 步模型推演时爆炸）。论文的两级裁剪（先全局 1.0，再逐元素 0.1）是第一道防线，必须严格保留。
- **显存。** 32 步计算图里的 3×2048 动力学 MLP 占用大部分显存；先减少每次更新的轨迹数，不要先动 `H`。
- **模型被钻空子。** 策略可能利用世界模型的误差。需要跟踪想象回报和仿真器实际回报之间的差距。
- **官方代码依赖 mjlab 的研究分支**（Python 3.13）。S7 的对照运行需要单独的 uv 环境。

## 10. 待确认事项

1. 确认使用 LAFAN1 可以接受（非商业，只在本地），以及 BONES-SEED 不在本次范围内。
2. 考虑到 A4000 的条件，确认“在缩小规模下复现结果的相对关系和曲线形状”可以作为成功标准。
