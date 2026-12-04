# MPC + RL Fine-Tuning: Open-Source Survey

Open-source work on using RL to fine-tune MPC-based trajectories for better comfort, accuracy, safety, and energy efficiency.

> Last verified: 2026-12-04. Candidates were found via Google search and arXiv; every entry was then checked against its arXiv abstract/full text and the GitHub API (stars, last push).

## 0. Taxonomy: Where Does RL Act?

| Paradigm | What RL learns | Hard constraints kept? | Fit for this project |
|----------|----------------|------------------------|----------------------|
| A. Residual RL | `δu` added to `u_mpc` | Only if `δu` is clipped or projected (see §1) | Easy first step |
| B. MPC as RL policy / function approximator | MPC parameters θ (cost, model, constraints) | Yes, MPC is still the policy | **Closest to "fine-tune MPC"** |
| C. RL tunes MPC hyperparameters | Cost weights / horizon per state | Yes | Easy, interpretable |
| D. Differentiable MPC | Parameters learned by backprop through the solver | Yes | Needs a differentiable solver |
| E. Learned terminal cost / value | Terminal cost `V(x_N)` | Yes | Lets you use short horizons |
| F. RL decides, MPC tracks | High-level discrete decisions | Yes | **Current `spec.md` design** |

"Yes" means the applied action satisfies the MPC's constraints *with respect to its prediction model, whenever the problem is feasible*. Model mismatch or infeasibility still needs slack variables or a fallback. In B, if RL also learns constraint parameters, it can loosen them, so keep safety-critical constraints fixed.

## 1. Residual RL (MPC Output + RL Correction)

The most direct paradigm: `u = u_mpc + δu_rl`, where RL only learns a small correction.

| Work | Code | Notes |
|------|------|-------|
| Residual Policy Learning (Silver et al., 2018) | [k-r-allen/residual-policy-learning](https://github.com/k-r-allen/residual-policy-learning) (★87, inactive since 2019) | Foundational work |
| Residual RL for Robot Control (Johannink et al., 2019) | No official code | Robot manipulation |
| Traffic expertise meets residual RL (Sheng et al.) | [zihaosheng/traffic-expertise-RL](https://github.com/zihaosheng/traffic-expertise-RL) (★27) | arXiv 2408.17380 (Communications in Transportation Research): injects traffic-flow domain knowledge as a prior and lets RL learn the residual, for CAV trajectory control |
| SAC + MPC blending (arXiv 2608.17258, 2026) | — | Lateral control: blends SAC with the first step of a constrained linear MPC through one coefficient |
| Residual policy learning for racing cars (TUM) | arXiv 2302.07035 | IEEE IV 2023: learned residual on top of a classical vehicle controller at the handling limit |
| DR-MPC (Han et al.) | [James-R-Han/DR-MPC](https://github.com/James-R-Han/DR-MPC) (★50) | RA-L 2025, arXiv 2410.10646: starts from MPC path tracking and gradually blends in a DRL residual, with a safety component. Robot social navigation, trained on real-world data |
| Residual MPC (GPU-parallelized) | arXiv 2510.12717 | T-RO submission: blends RL and whole-body MPC at the torque level for legged locomotion |

**Caveat:** adding `δu` *after* the MPC can break the MPC's constraints. To keep hard constraints, (a) clip `δu` to a small range and re-check the constraints, (b) pass the correction through a safety filter or CBF, or (c) apply the residual to the MPC *reference* or cost instead of the control.

## 2. MPC as RL Policy / Function Approximator (Gros & Zanon line)

The parameterized MPC itself is the policy (and the Q/V function approximator). RL (Q-learning or DPG) updates the MPC's cost, model, and constraint parameters directly. This is the most literal form of "using RL to fine-tune MPC", and the fixed constraints stay enforced by the MPC.

| Project | Link | Notes |
|---------|------|-------|
| mpcrl | [FilippoAiraldi/mpc-reinforcement-learning](https://github.com/FilippoAiraldi/mpc-reinforcement-learning) (★718, active) | `pip install mpcrl`. Built on CasADi (via `csnlp`) and Gymnasium, so it **matches this project's CasADi stack** |
| mpcrl applications | [mpcrl-for-ramp-metering](https://github.com/FilippoAiraldi/mpcrl-for-ramp-metering), [mpcrl-cbf](https://github.com/FilippoAiraldi/mpcrl-cbf) | Highway traffic control; MPC-RL with control barrier functions |
| leap-c | [leap-c/leap-c](https://github.com/leap-c/leap-c) (★178, active) | Differentiable acados layer for PyTorch (`AcadosDiffMpcTorch`). RL training lives in [leap-c-lab](https://github.com/leap-c/leap-c-lab) and [mpc-sac](https://github.com/leap-c/mpc-sac) |
| Fall School on MPC & RL | [mpcrl-school/mpcrl26-exercises](https://github.com/mpcrl-school/mpcrl26-exercises) | 2026 teaching exercises, a good entry point |

## 3. RL Tunes MPC Parameters (Cost Weights / Constraints)

The MPC structure stays fixed; RL only outputs hyperparameters such as `Q_v, Q_a, R_j`, possibly per state. The method itself is simple: add a continuous RL head. The projects below are mostly benchmarks and tools for evaluating it.

| Project | Link | Notes |
|---------|------|-------|
| safe-control-gym | [learnsyslab/safe-control-gym](https://github.com/learnsyslab/safe-control-gym) (★938) | Moved from `utiasDSL`. From UofT DSL, now TUM LSY. Benchmark comparing MPC, learning-based MPC (e.g., GP-MPC), RL, and safety filters on cartpole/quadrotor |
| OmniSafe | [PKU-Alignment/omnisafe](https://github.com/PKU-Alignment/omnisafe) (★1174, last push 2025-03) | PKU safe-RL library, useful as constrained-RL baselines. Its "MPC" baselines are model-based planners (e.g., SafeLOOP, CEM-based PETS variants), not classic MPC, and it does not tune MPC weights |
| diffmpc (TRI) | [ToyotaResearchInstitute/diffmpc](https://github.com/ToyotaResearchInstitute/diffmpc) (★180) | GPU differentiable MPC. Tunes MPC with RL plus domain randomization; showcased on robust drifting of a Toyota Supra through water puddles. arXiv 2510.06179 |
| RL-WMPC (Zarrouki et al., TUM) | arXiv 2402.02624; the authors' NMPC framework is [bzarr/TUM-CONTROL](https://github.com/bzarr/TUM-CONTROL) (★84; its README shows no RL part) | **RL picks one of a catalog of Bayesian-optimization Pareto-optimal weight sets as a discrete action**, context-dependent. Even an untrained agent stays safe because every action is a pre-validated weight set. Vehicle motion control |

## 4. Differentiable MPC

Make the MPC differentiable and optimize cost or constraint parameters end-to-end with gradients.

| Project | Link | Status | Notes |
|---------|------|--------|-------|
| mpc.pytorch | [locuslab/mpc.pytorch](https://github.com/locuslab/mpc.pytorch) | Inactive since 2024-08 | Amos et al., classic but box constraints only |
| theseus | [facebookresearch/theseus](https://github.com/facebookresearch/theseus) | Inactive since 2025-01 | Differentiable nonlinear least squares |
| cvxpylayers | [cvxpy/cvxpylayers](https://github.com/cvxpy/cvxpylayers) | Active | Differentiable convex layers, good for linear MPC |
| l4casadi | [Tim-Salzmann/l4casadi](https://github.com/Tim-Salzmann/l4casadi) | Last push 2025-06 | Embeds PyTorch models *into* CasADi (learned dynamics/cost). Does not differentiate through the solver |
| leap-c | see §2 | Active | Exact acados solution sensitivities |
| diffmpc | see §3 | 2025-10 | GPU SQP + PCG |
| TurboMPC | [ToyotaResearchInstitute/turbompc](https://github.com/ToyotaResearchInstitute/turbompc) (★161, MIT) | Active (arXiv 2606.24039) | GPU SQP + ADMM, batchable and differentiable. Also runs CPU-only |
| SmoothedTurboMPC | arXiv 2611.09937; code linked to the turbompc repo | 2026 paper | Log-barrier-smoothed ADMM for smooth gradients, paired with first-order RL (SHAC) |
| Actor-Critic MPC (Romero et al.) | arXiv 2306.09852; community re-implementation [lmcggg/AC-MPC](https://github.com/lmcggg/AC-MPC) (★122, unofficial) | T-RO 2025 | Embeds a differentiable MPC in the actor of an actor-critic RL loop. Agile quadrotor flight |
| do-mpc | [do-mpc/do-mpc](https://github.com/do-mpc/do-mpc) | Active | Mature MPC toolbox with approximate (NN) MPC support |
| acados | [acados/acados](https://github.com/acados/acados) | Active | High-performance solver. Learning integration goes through leap-c |

## 5. Learned Terminal Cost / Value Function

| Work | Link | Notes |
|------|------|-------|
| TD-MPC2 | [nicklashansen/tdmpc2](https://github.com/nicklashansen/tdmpc2) (★1011) | MPPI planning in a learned latent world model, with a learned terminal value. It replaces the model instead of fine-tuning an existing MPC, so it is less directly applicable here |
| Learned terminal costs for trucks (arXiv 2610.40257, 2026) | — | Short-horizon highway MPC uses a pre-trained RL value as its terminal cost: MPC handles safety, RL handles long-horizon behavior |
| AC4MPC (Reiter et al., Freiburg) | arXiv 2406.03995 | The RL critic approximates the terminal value, and an actor roll-out warm-starts the NMPC. Each MPC is solved in parallel from two initial guesses (actor roll-out and shifted previous solution) |

## 6. MPPI + Learned Cost

| Project | Link | Notes |
|---------|------|-------|
| MPPI-Generic | [ACDSLab/MPPI-Generic](https://github.com/ACDSLab/MPPI-Generic) (★318) | C++/CUDA, templated, with swappable cost |
| pytorch_mppi | [UM-ARM-Lab/pytorch_mppi](https://github.com/UM-ARM-Lab/pytorch_mppi) (★775) | Pure PyTorch, easier to plug a learned cost into |

Idea: keep the MPPI sampling optimizer and learn the cost function with RL/IL to encode comfort and energy objectives.

## 7. Autonomous Driving

### Environments / Benchmarks

| Project | Link | Notes |
|---------|------|-------|
| highway-env | [Farama-Foundation/HighwayEnv](https://github.com/Farama-Foundation/HighwayEnv) (★3349, active) | Lightweight; already used by this project |
| CommonRoad | https://commonroad.in.tum.de | TUM motion-planning benchmark |
| nuPlan devkit | [motional/nuplan-devkit](https://github.com/motional/nuplan-devkit) | Closed-loop planning benchmark |
| tuplan_garage | [autonomousvision/tuplan_garage](https://github.com/autonomousvision/tuplan_garage) (last push 2025-05) | nuPlan baselines (PDM). Its rule-based plus learned-offset planners are a strong reference |
| NAVSIM | [autonomousvision/navsim](https://github.com/autonomousvision/navsim) (★1154) | Pseudo-simulation benchmark (CoRL'25) |

### Recent Papers (2025–2026)

| Paper | arXiv | Code / Env | Combination |
|-------|-------|------------|-------------|
| SRMPC: Safety Reinforced MPC | 2512.03774 | No code link in paper; **uses highway-env** | Constrained RL proposes new reference trajectories so convexified MPC can escape local optima |
| Coupled MPC + DRL at unsignalized intersections | 2604.13891 | No code link in paper; **uses highway-env** | Reports a 21% lower collision rate than pure MPC; zero-shot transfer to merging |
| Learned terminal costs for trucks | 2610.40257 | No code link in paper | RL value as terminal cost for short-horizon MPC |
| Distilling DiffMPC students with DAgger | 2611.25197 | [lucahart/selfplay-to-mpc](https://github.com/lucahart/selfplay-to-mpc) (L4DC submission) | Replaces a self-play PPO teacher's action head with DiffMPC (road boundary and agent constraints). Evaluated on nuPlan, CARLA, and Waymo |
| SAC + MPC lateral blending | 2608.17258 | No code link in paper | A single blending coefficient between SAC and MPC |

The two highway-env papers (SRMPC, coupled MPC + DRL) share this project's environment and are the closest references for reproduction.

## 8. Pure-RL Driving Planners (No MPC): Lessons for Reward and Training

These works do not use MPC, but they are the strongest recent evidence on how to make RL driving planners work, and they directly inform the reward design and training setup here.

| Work | Code | Venue | Key idea | Takeaway for this project |
|------|------|-------|----------|---------------------------|
| CaRL (Jaeger et al., arXiv 2504.17838) | [autonomousvision/CaRL](https://github.com/autonomousvision/CaRL) (★177, Civil-M license) | CoRL 2025 | PPO for privileged planning. The reward is mainly **route completion**: major infractions end the episode, soft ones (e.g., comfort) multiply route completion by a factor in (0, 1). Scales to 300M samples (CARLA) and 500M (nuPlan) with large mini-batches | Summing many shaped rewards made PPO fail at large batch sizes. Add comfort as a **multiplicative soft penalty**, not as another additive term. The repo also reproduces Roach, PlanT, and Think2Drive on CARLA Leaderboard 2.0 |
| RAD (Gao et al., arXiv 2502.13144) | [hustvl/RAD](https://github.com/hustvl/RAD) (★280; core RL training code released 2025-09) | NeurIPS 2025 | End-to-end RL in photorealistic 3DGS reconstructions of real scenes. **Decoupled discrete lateral/longitudinal actions** over 0.5 s, safety-focused rewards plus dense auxiliary objectives, and **IL as a regularizer** during RL post-training. Reports about 3× lower collision rate than IL baselines | The decoupled lateral/longitudinal action design maps naturally onto this project's separate lateral and longitudinal MPCs. IL regularization keeps behavior human-like. Follow-up RAD-2 (arXiv 2604.15308, TPAMI) uses a generator-discriminator framework |
| Think2Drive (Li et al., arXiv 2402.16720) | No official code; reproduction in CaRL. Used as the RL expert/teacher in [Thinklab-SJTU/Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive) | ECCV 2024 | Model-based RL (DreamerV3-style latent world model) as a neural simulator to train the planner. First to report expert-level results on CARLA v2 scenarios | A world model makes RL far more sample-efficient than stepping a slow simulator. Relevant if per-step MPC solves become the bottleneck (see step 4 below) |

## Recommended Paths

| Goal | Recommendation | Rationale |
|------|----------------|-----------|
| Quick validation | highway-env + residual RL on the MPC reference | Minimal change, keeps constraints |
| Lowest-risk weight tuning | RL-WMPC style: discrete PPO picks pre-tuned weight sets | Reuses current discrete PPO; safe even before training |
| Literal "RL fine-tunes MPC" | mpcrl | CasADi-native, so the current MPC can be reused |
| Engineering / speed | acados + leap-c | Fast solver plus exact sensitivities |
| GPU batch training | diffmpc / TurboMPC | Parallel solves for large-scale RL |
| Long horizon at low cost | Learned terminal cost | Short MPC horizon plus an RL value |
| Safety constraints | safe-control-gym / mpcrl-cbf | Explicit constraint handling |

## Core Design Idea

MPC enforces the hard constraints (on its prediction model, when feasible), and RL performs soft optimization for comfort and energy on top of it. The hard-constraint guarantee holds only if the RL output goes *through* the MPC (as parameters, reference, or terminal cost) or through a safety filter, not when it is added after the MPC.

## Relation to This Project (rl-mpc-demo)

The current `spec.md` architecture (discrete PPO decisions + CasADi/IPOPT MPC tracking) is paradigm **F**. Suggested evolution:

1. **Comfort reward first:** highway-env's default reward ignores comfort. Add jerk, lateral acceleration, and energy, but following CaRL (§8), apply them as multiplicative soft penalties on the main progress reward rather than as extra additive terms.
2. **Residual on the reference:** PPO or SAC outputs `δv_ref, δy_ref`, which the MPC tracks. Constraints stay intact.
3. **RL tunes cost weights:** the lowest-risk option reuses the existing discrete PPO. Following RL-WMPC (§3), pre-tune a few `(Q_v, Q_a, R_j)` sets offline (e.g., comfort / balanced / aggressive) and let PPO choose among them. Alternatives: a continuous head that outputs the weights per state, or mpcrl to learn θ directly with Q-learning or DPG.
4. **Solver speed:** solving IPOPT (lateral N=15, longitudinal N=20) at every RL step is slow. Use warm starts, or move to acados (through leap-c) before scaling up training.

---

# MPC + RL 微调：开源工作调研

基于 MPC 计算轨迹，用 RL 微调来提升舒适性、精度、安全和节能指标的相关开源工作。

> 最后核实：2026-12-04。候选工作通过 Google 搜索和 arXiv 找到，每一条都再对照 arXiv 摘要或全文、以及 GitHub API（star 数、最后提交）核实过。

## 0. 分类：RL 作用在哪一层？

| 范式 | RL 学什么 | 是否保留硬约束 | 与本项目的契合度 |
|------|-----------|----------------|------------------|
| A. Residual RL | 叠加在 `u_mpc` 上的 `δu` | 只有对 `δu` 做裁剪或投影才保留（见 §1） | 入门第一步 |
| B. MPC 作为 RL 策略 / 函数逼近器 | MPC 参数 θ（cost、模型、约束） | 保留，MPC 本身仍是策略 | **最贴近“微调 MPC”** |
| C. RL 调 MPC 超参 | 随状态变化的 cost 权重 / 预测时域 | 保留 | 简单，可解释 |
| D. 可微 MPC | 通过求解器反向传播学到的参数 | 保留 | 需要可微求解器 |
| E. 学习终端代价 / 价值函数 | 终端代价 `V(x_N)` | 保留 | 可以用短时域 |
| F. RL 决策 + MPC 跟踪 | 高层离散决策 | 保留 | **当前 `spec.md` 的方案** |

“保留”指实际执行的动作满足 MPC 的约束，但这是*相对于 MPC 的预测模型、且问题可解时*才成立。模型失配或无可行解时，仍需要松弛变量或兜底策略。在范式 B 中，如果 RL 同时学习约束参数，可能把约束放松，因此安全关键的约束应保持固定。

## 1. Residual RL（MPC 输出 + RL 残差修正）

最直接的范式：`u = u_mpc + δu_rl`，RL 只学一个小残差。

| 工作 | 代码 | 说明 |
|------|------|------|
| Residual Policy Learning (Silver et al., 2018) | [k-r-allen/residual-policy-learning](https://github.com/k-r-allen/residual-policy-learning)（★87，2019 年后无更新） | 奠基性工作 |
| Residual RL for Robot Control (Johannink et al., 2019) | 无官方代码 | 机器人操作场景 |
| Traffic expertise meets residual RL (Sheng et al.) | [zihaosheng/traffic-expertise-RL](https://github.com/zihaosheng/traffic-expertise-RL)（★27） | arXiv 2408.17380（Communications in Transportation Research）：把交通流领域知识作为先验，RL 学残差，用于网联自动驾驶车辆（CAV）轨迹控制 |
| SAC + MPC 融合（arXiv 2608.17258，2026） | — | 横向控制：用一个系数在 SAC 和约束线性 MPC 的第一步最优解之间插值 |
| 赛车残差策略学习（TUM） | arXiv 2302.07035 | IEEE IV 2023：在极限工况下给经典车辆控制器叠加学习得到的残差 |
| DR-MPC（Han et al.） | [James-R-Han/DR-MPC](https://github.com/James-R-Han/DR-MPC)（★50） | RA-L 2025，arXiv 2410.10646：从 MPC 路径跟踪起步，逐步混入 DRL 残差，并带安全模块。场景是机器人社交导航，用真实数据训练 |
| Residual MPC（GPU 并行） | arXiv 2510.12717 | 投稿 T-RO：在力矩层面融合 RL 和全身 MPC，用于足式运动 |

**注意：** 在 MPC *之后*叠加 `δu` 可能破坏 MPC 的约束。要保留硬约束，可以 (a) 把 `δu` 裁剪到小范围并重新检查约束；(b) 让修正量经过安全滤波器或 CBF；(c) 把残差加在 MPC 的*参考*或 cost 上，而不是直接加在控制量上。

## 2. MPC 作为 RL 策略 / 函数逼近器（Gros & Zanon 路线）

参数化的 MPC 本身就是策略（同时也是 Q/V 函数逼近器）。RL（Q-learning 或 DPG）直接更新 MPC 的 cost、模型和约束参数。这是“用 RL 微调 MPC”最字面意义的实现，固定的约束仍由 MPC 保证。

| 项目 | 地址 | 说明 |
|------|------|------|
| mpcrl | [FilippoAiraldi/mpc-reinforcement-learning](https://github.com/FilippoAiraldi/mpc-reinforcement-learning)（★718，活跃） | `pip install mpcrl`。基于 CasADi（通过 `csnlp`）和 Gymnasium，**与本项目的 CasADi 技术栈一致** |
| mpcrl 应用案例 | [mpcrl-for-ramp-metering](https://github.com/FilippoAiraldi/mpcrl-for-ramp-metering)、[mpcrl-cbf](https://github.com/FilippoAiraldi/mpcrl-cbf) | 高速公路交通控制；结合控制障碍函数的 MPC-RL |
| leap-c | [leap-c/leap-c](https://github.com/leap-c/leap-c)（★178，活跃） | acados 的可微 PyTorch 层（`AcadosDiffMpcTorch`）。RL 训练在 [leap-c-lab](https://github.com/leap-c/leap-c-lab) 和 [mpc-sac](https://github.com/leap-c/mpc-sac) 中 |
| MPC & RL 秋季学校 | [mpcrl-school/mpcrl26-exercises](https://github.com/mpcrl-school/mpcrl26-exercises) | 2026 年的教学练习，适合入门 |

## 3. RL 调 MPC 参数（cost 权重 / 约束）

MPC 结构不变，RL 只输出 `Q_v, Q_a, R_j` 这类超参，可以随状态变化。方法本身很简单，加一个连续 RL 输出头即可；下面的项目主要是用来评测它的 benchmark 和工具。

| 项目 | 地址 | 说明 |
|------|------|------|
| safe-control-gym | [learnsyslab/safe-control-gym](https://github.com/learnsyslab/safe-control-gym)（★938） | 已从 `utiasDSL` 迁移过来。出自多伦多大学 DSL，现由慕尼黑工大 LSY 维护。在倒立摆和四旋翼上对比 MPC、基于学习的 MPC（如 GP-MPC）、RL 和安全滤波器的 benchmark |
| OmniSafe | [PKU-Alignment/omnisafe](https://github.com/PKU-Alignment/omnisafe)（★1174，最后提交 2025-03） | 北大安全 RL 库，可作为约束 RL 的基线。其中的“MPC”基线是 model-based 规划器（如 SafeLOOP、基于 CEM 的 PETS 变体），不是经典 MPC，它本身也不做 MPC 权重调参 |
| diffmpc (TRI) | [ToyotaResearchInstitute/diffmpc](https://github.com/ToyotaResearchInstitute/diffmpc)（★180） | GPU 可微 MPC。用 RL 加域随机化调 MPC，演示了 Toyota Supra 穿过积水路面的鲁棒漂移。arXiv 2510.06179 |
| RL-WMPC（Zarrouki et al.，TUM） | arXiv 2402.02624；作者的 NMPC 框架是 [bzarr/TUM-CONTROL](https://github.com/bzarr/TUM-CONTROL)（★84；README 中没有 RL 部分） | **RL 用离散动作从一组贝叶斯优化得到的 Pareto 最优权重中挑选一组**，并随工况切换。因为每个动作都是事先验证过的权重，即使 agent 还没训练也是安全的。场景是车辆运动控制 |

## 4. 可微 MPC（Differentiable MPC）

让 MPC 可微，用梯度端到端优化 cost 或约束参数。

| 项目 | 地址 | 状态 | 说明 |
|------|------|------|------|
| mpc.pytorch | [locuslab/mpc.pytorch](https://github.com/locuslab/mpc.pytorch) | 2024-08 后无更新 | Amos 等人的经典工作，但只支持 box 约束 |
| theseus | [facebookresearch/theseus](https://github.com/facebookresearch/theseus) | 2025-01 后无更新 | 可微非线性最小二乘 |
| cvxpylayers | [cvxpy/cvxpylayers](https://github.com/cvxpy/cvxpylayers) | 活跃 | 可微凸优化层，适合线性 MPC |
| l4casadi | [Tim-Salzmann/l4casadi](https://github.com/Tim-Salzmann/l4casadi) | 最后提交 2025-06 | 把 PyTorch 模型嵌入 CasADi（学习得到的动力学或 cost）。它不对求解器本身求导 |
| leap-c | 见 §2 | 活跃 | 精确的 acados 解灵敏度 |
| diffmpc | 见 §3 | 2025-10 | GPU 上的 SQP + PCG |
| TurboMPC | [ToyotaResearchInstitute/turbompc](https://github.com/ToyotaResearchInstitute/turbompc)（★161，MIT） | 活跃（arXiv 2606.24039） | GPU 上的 SQP + ADMM，支持批量求解和求导，也能只用 CPU 运行 |
| SmoothedTurboMPC | arXiv 2611.09937；代码指向 turbompc 仓库 | 2026 年论文 | 用对数障碍平滑 ADMM 得到平滑梯度，搭配一阶 RL（SHAC） |
| Actor-Critic MPC（Romero et al.） | arXiv 2306.09852；社区复现 [lmcggg/AC-MPC](https://github.com/lmcggg/AC-MPC)（★122，非官方） | T-RO 2025 | 把可微 MPC 嵌入 actor-critic RL 的 actor 中。场景是四旋翼敏捷飞行 |
| do-mpc | [do-mpc/do-mpc](https://github.com/do-mpc/do-mpc) | 活跃 | 成熟的 MPC 工具箱，支持近似（神经网络）MPC |
| acados | [acados/acados](https://github.com/acados/acados) | 活跃 | 高性能求解器，学习方面的集成走 leap-c |

## 5. 学习终端代价 / 价值函数

| 工作 | 地址 | 说明 |
|------|------|------|
| TD-MPC2 | [nicklashansen/tdmpc2](https://github.com/nicklashansen/tdmpc2)（★1011） | 在学到的隐空间世界模型里做 MPPI 规划，终端用学到的价值函数。它是替换模型，而不是微调已有 MPC，所以对本项目的直接参考价值有限 |
| 卡车学习终端代价（arXiv 2610.40257，2026） | — | 短时域高速 MPC 用预训练 RL 的价值作为终端代价：MPC 管安全，RL 管长时域行为 |
| AC4MPC（Reiter et al.，弗莱堡大学） | arXiv 2406.03995 | RL 的 critic 近似终端价值，actor 的 roll-out 为 NMPC 提供初值。每个 MPC 从两个初值（actor roll-out 和上一步解的平移）并行求解 |

## 6. MPPI + Learned Cost

| 项目 | 地址 | 说明 |
|------|------|------|
| MPPI-Generic | [ACDSLab/MPPI-Generic](https://github.com/ACDSLab/MPPI-Generic)（★318） | C++/CUDA 模板实现，cost 可替换 |
| pytorch_mppi | [UM-ARM-Lab/pytorch_mppi](https://github.com/UM-ARM-Lab/pytorch_mppi)（★775） | 纯 PyTorch，更容易接入学到的 cost |

思路：保留 MPPI 的采样优化框架，用 RL/IL 学 cost function 来编码舒适性和节能目标。

## 7. 自动驾驶场景

### 环境 / Benchmark

| 项目 | 地址 | 说明 |
|------|------|------|
| highway-env | [Farama-Foundation/HighwayEnv](https://github.com/Farama-Foundation/HighwayEnv)（★3349，活跃） | 轻量，本项目已在使用 |
| CommonRoad | https://commonroad.in.tum.de | 慕尼黑工大的运动规划 benchmark |
| nuPlan devkit | [motional/nuplan-devkit](https://github.com/motional/nuplan-devkit) | 闭环规划 benchmark |
| tuplan_garage | [autonomousvision/tuplan_garage](https://github.com/autonomousvision/tuplan_garage)（最后提交 2025-05） | nuPlan 基线方案（PDM）。其中“规则 + 学习偏移”的规划器是很好的参考 |
| NAVSIM | [autonomousvision/navsim](https://github.com/autonomousvision/navsim)（★1154） | 伪仿真 benchmark（CoRL'25） |

### 近期论文（2025–2026）

| 论文 | arXiv | 代码 / 环境 | 结合方式 |
|------|-------|-------------|----------|
| SRMPC：Safety Reinforced MPC | 2512.03774 | 论文中无代码链接；**使用 highway-env** | 约束 RL 提出新的参考轨迹，帮凸化 MPC 跳出局部最优 |
| 无信号路口的 MPC + DRL 耦合 | 2604.13891 | 论文中无代码链接；**使用 highway-env** | 报告碰撞率比纯 MPC 降低 21%；零样本迁移到汇入场景 |
| 卡车学习终端代价 | 2610.40257 | 论文中无代码链接 | 用 RL 价值作为短时域 MPC 的终端代价 |
| 用 DAgger 蒸馏 DiffMPC 学生 | 2611.25197 | [lucahart/selfplay-to-mpc](https://github.com/lucahart/selfplay-to-mpc)（投稿 L4DC） | 把 self-play PPO 教师的动作头换成 DiffMPC（道路边界和他车约束）。在 nuPlan、CARLA 和 Waymo 上评测 |
| SAC + MPC 横向融合 | 2608.17258 | 论文中无代码链接 | 用单个系数在 SAC 和 MPC 之间插值 |

两篇 highway-env 论文（SRMPC、MPC + DRL 耦合）和本项目用的是同一个环境，是复现时最直接的参考。

## 8. 纯 RL 驾驶规划器（不含 MPC）：reward 与训练方面的借鉴

这些工作不使用 MPC，但它们是近期关于“怎样让 RL 驾驶规划器真正训起来”最有力的证据，可以直接指导本项目的 reward 设计和训练设置。

| 工作 | 代码 | 发表 | 核心思路 | 对本项目的借鉴 |
|------|------|------|----------|----------------|
| CaRL（Jaeger et al.，arXiv 2504.17838） | [autonomousvision/CaRL](https://github.com/autonomousvision/CaRL)（★177，Civil-M 许可证） | CoRL 2025 | 用 PPO 做特权信息规划。reward 以**路线完成度**为主：严重违规直接结束 episode，轻微违规（如舒适性）用 (0, 1) 之间的系数乘到路线完成度上。用大 mini-batch 扩展到 3 亿样本（CARLA）和 5 亿样本（nuPlan） | 多项塑形奖励直接相加时，PPO 在大 batch 下会训练失败。舒适性应作为**乘性软惩罚**加入，而不是再加一个累加项。仓库还在 CARLA Leaderboard 2.0 上复现了 Roach、PlanT 和 Think2Drive |
| RAD（Gao et al.，arXiv 2502.13144） | [hustvl/RAD](https://github.com/hustvl/RAD)（★280；2025-09 已开源核心 RL 训练代码） | NeurIPS 2025 | 在真实场景的 3DGS 照片级重建中做端到端 RL。使用 0.5 秒时长的**横纵向解耦离散动作**、面向安全的 reward 加稠密辅助目标，并在 RL 后训练中**用 IL 做正则**。报告碰撞率约为 IL 基线的 1/3 | 横纵向解耦的动作设计和本项目分开的横向、纵向 MPC 天然对应。IL 正则能让行为更像人类驾驶。后续工作 RAD-2（arXiv 2604.15308，TPAMI）改用生成器-判别器框架 |
| Think2Drive（Li et al.，arXiv 2402.16720） | 无官方代码；CaRL 中有复现。在 [Thinklab-SJTU/Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive) 中作为 RL 专家 / 教师模型 | ECCV 2024 | 用 model-based RL（DreamerV3 风格的隐空间世界模型）作为神经模拟器来训练规划器。首个在 CARLA v2 场景上报告达到专家水平的工作 | 世界模型能让 RL 的样本效率远高于逐步运行慢速仿真器。如果每步 MPC 求解成为瓶颈（见下文第 4 步），这条思路值得考虑 |

## 推荐入手路径

| 目标 | 推荐方案 | 理由 |
|------|----------|------|
| 快速验证 | highway-env + 作用在 MPC 参考上的 residual RL | 改动最小，约束不受影响 |
| 风险最低的权重调参 | RL-WMPC 式：离散 PPO 从预调好的权重组中选择 | 复用现有离散 PPO；训练前就安全 |
| 字面意义的“RL 微调 MPC” | mpcrl | 原生 CasADi，可以复用现有 MPC |
| 工程 / 速度 | acados + leap-c | 求解快，且有精确灵敏度 |
| GPU 批量训练 | diffmpc / TurboMPC | 并行求解，适合大规模 RL |
| 低成本获得长时域 | 学习终端代价 | 短 MPC 时域 + RL 价值函数 |
| 安全约束 | safe-control-gym / mpcrl-cbf | 显式处理约束 |

## 核心设计思路

MPC 负责满足硬约束（相对于其预测模型、且问题可解时），RL 在此基础上做舒适性和节能的软优化。只有当 RL 的输出*经过* MPC（作为参数、参考或终端代价）或经过安全滤波器时，硬约束才有保证；直接加在 MPC 输出之后则没有保证。

## 与本项目 rl-mpc-demo 的关系

当前 `spec.md` 的架构（PPO 离散决策 + CasADi/IPOPT MPC 跟踪）属于范式 **F**。建议的演进路线：

1. **先加舒适性奖励：** highway-env 的默认 reward 不考虑舒适性。加入 jerk、横向加速度和能耗项时，参考 CaRL（§8），把它们作为乘在主进度奖励上的乘性软惩罚，而不是再加几个累加项。
2. **残差作用在参考上：** PPO 或 SAC 输出 `δv_ref, δy_ref`，由 MPC 跟踪，约束不受影响。
3. **RL 调 cost 权重：** 风险最低的做法是复用现有的离散 PPO。参考 RL-WMPC（§3），离线预先调好几组 `(Q_v, Q_a, R_j)`（如舒适 / 均衡 / 激进），让 PPO 在其中选择。其他做法：用连续动作头按状态输出权重，或用 mpcrl 通过 Q-learning 或 DPG 直接学习 θ。
4. **求解速度：** 每个 RL step 都用 IPOPT 求解（横向 N=15、纵向 N=20）会很慢。扩大训练规模前，先加 warm start，或迁移到 acados（通过 leap-c）。
