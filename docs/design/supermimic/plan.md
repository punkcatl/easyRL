# SuperMimic Reproduction Implementation Plan

**Goal:** Implement SuperMimic (arXiv 2610.28480) from the paper on the Unitree G1 in mjlab, and reproduce the LAFAN1 controlled experiment (`spec.md` §8) at reduced scale on an RTX A4000.

**Tech stack:** Python 3.11, mjlab 1.4.0, MuJoCo-Warp 3.8.1, PyTorch 2.12 (existing `mjlab` conda env). A separate uv environment (Python 3.13 + `mjlab_research`) only for the official reference run (Task 11).

**Rules:** unit test first, then code. Before each module, read the corresponding official file and record any paper/code difference in `spec.md` §7. Update `training_log.md` before every training run. Build bottom-up so each layer is verified before the next one depends on it.

**Prerequisite:** AMP Tasks 0–2 (environment check, LAFAN1 download and conversion) are shared. If AMP has not started, do them here first.

---

## Task 0: Environment and Data

- GPU working after reboot; `mjlab` env imports cleanly.
- Convert all 40 LAFAN1 G1 clips to mjlab motion npz (shared converter with AMP). Total duration should be about 2.45 h.

**Done when:** all 40 clips play back in the mjlab viewer and total duration is logged.

## Task 1: Memory and Throughput Probe

- Build a throwaway script that instantiates the 3×2048 dynamics MLP and the policy networks, runs a 32-step imagined rollout with BPTT at 512, 1024, 2048, 4096 rollouts, and records peak memory and time.
- Measure MuJoCo-Warp step throughput for the tracking task at 512 to 8192 envs.

**Output:** the reduced batch sizes for the A4000, written to `training_log.md` and `spec.md` §3. This also produces the data for experiment S6.

## Task 2: Tracking Task per Appendix A

- `task/tracking_cfg.py`: start from mjlab's G1 tracking task (BeyondMimic) and apply Appendix A: remove the self-collision penalty, joint-limit weight −2, root height/tilt termination only (`0.25 m`, `0.8`), no end-effector termination, no root-velocity pushes, domain randomization per Table A.3, observation per Table A.1 with a 10-frame history, goal = next 10 reference frames.

**Tests:** reward weights and termination thresholds match Table A.2 and Appendix A; a robot placed exactly on the reference gets the maximum tracking reward.

## Task 3: Representation and Sim Context

- `wm/representation.py`: GenCoord state `ŝ` (root pose and velocity, joint positions and velocities), conversion from simulator state, and the analytic heads: observation from `ŝ`, tracking reward from `ŝ` and the reference, soft termination `sigmoid((normalized_error − 1) / 0.05)`.
- `wm/sim_context.py`: pack friction, joint calibration offsets, and torso COM offset into `ξ`.

**Tests:** analytic reward on simulator states equals the environment's reward; analytic observation equals the environment's noise-free observation; soft termination crosses 0.5 exactly at the hard threshold. Compare with the official `representations.py` and `gencoord_helpers.py`.

## Task 4: Replay Buffer

- `runner/replay_buffer.py`: per-env ring buffer (1000 steps per env) storing `s`, executed noisy `a`, `ξ`, reference index, reward, termination; samples k-step windows that do not cross episode boundaries, and start states for imagination.

**Tests:** no window crosses a reset; oldest data is overwritten; sampled start states carry their own `ξ`. Compare with the official `test_replay_buffer.py`.

## Task 5: World Model Learner (Experiment S1)

- `wm/dynamics.py`: MLP (2048, 2048, 2048) predicting `ŝ_{t+1}` from `(ŝ_t, a_t, ξ)`, with state normalization.
- `wm/wm_learner.py`: Eq. 1 on k = 8 windows, autoregressive on logged actions, Adam 2×10⁻⁴, grad clip 1.0.
- **S1:** collect data with a fixed policy (zero action plus noise, or a PPO-Sim checkpoint), fit the world model alone, and plot the 8-step normalized error on held-out windows.

**Done when:** the 8-step error converges and does not blow up when the rollout is extended beyond 8 steps.

## Task 6: Policy Learner

- `policy/networks.py`: motion encoder (2048, 1024, 512, 256) → 32-D tanh latent; shared decoder (2048, 1024, 512, 256) taking the latent and 10 observations; critic (256, 128).
- `policy/imagination.py`: H-step on-policy rollout through the frozen dynamics, re-adding sensor noise to the analytic observation each step, accumulating the soft survival weight.
- `policy/policy_learner.py`: Eq. 2 with BPTT (Adam β = (0.9, 0.95), global clip 1.0 then element-wise 0.1); Eq. 3 critic with fixed λ-return targets, 5 epochs × 4 minibatches.
- Reconcile the update-to-data definition (paper 0.4 vs. code `replay_ratio = 16`) by reading the official runner, and record the result in `spec.md` §7.

**Tests:** gradients flow from the return to the policy but not into the dynamics weights; λ-return recursion matches a hand-computed example; survival weight is differentiable. Compare with the official `test_policy_learner.py`.

## Task 7: Reset Sampler and Runner

- `runner/reset_sampler.py`: 1 s bins, running `G_b`, mixture 50% uniform / 40% `softmax(−25 G_b / G_max)` / 10% past softmax weight.
- `runner/runner.py`: Algorithm A.1. Collect with action noise `N(0, 0.1²)` → fit WM → improve policy → fit critic, with the cosine learning-rate schedule.

**Tests:** sampler mixture proportions are correct in expectation; one full iteration runs end to end on a few envs.

## Task 8: Experiment S2 (Single Clip)

- Update `training_log.md` first.
- Train on one walk clip until it is tracked to the end without termination. This is the first end-to-end proof that the loop works.

## Task 9: Experiments S3 and S4 (40 Clips, SuperMimic vs. PPO-Sim)

- `baselines/ppo_sim.py`: PPO in the simulator with BeyondMimic's hyperparameters, sharing motions, observation, reward, termination, domain randomization, network sizes, and evaluation with SuperMimic (as the paper's PPO-Sim does).
- Update `training_log.md` first.
- Run SuperMimic and PPO-Sim on all 40 clips with the same wall-clock budget; evaluate checkpoints with `evaluate.py` (normalized return, failed clips) on all 40 clips.

## Task 10: Experiment S5 (Horizon and Critic Ablation)

- H ∈ {8, 16, 32, 64}, with and without critic. Report final return and time to the target return, as in Figure 4(b, c).

## Task 11: Experiment S7 (Official Reference Run)

- Separate uv environment: clone `HybridRobotics/supermimic` and `HybridRobotics/mjlab_research` as siblings outside this repo.
- Run it on the same 40 clips with the same reduced batch sizes; compare its curve with ours.

## Task 12: Documentation

- `applications/g1_supermimic/docs/`: theory notes (Dyna-style world-model RL, BPTT vs. likelihood-ratio gradients, why the critic allows short horizons, soft survival weight), the difference table, and S1–S7 results. Relate it to AMP and to the world-model section of `docs/design/rl-mpc-demo/survey_mpc_rl_finetune.md`. Bilingual.

## Execution Order

`0 → 1 → 2 → 3 → 4 → 5 → 6 → 7 → 8 → 9 → 10 → 11 → 12`. Task 1 can run as soon as the GPU works. Task 11 can start any time after Task 0 and serves as a debugging reference for Tasks 5–8.

---

# SuperMimic 复现实施计划

**目标：** 按论文在 mjlab 中用 Unitree G1 实现 SuperMimic（arXiv 2610.28480），并在 RTX A4000 上以缩小的规模复现 LAFAN1 对照实验（`spec.md` §8）。

**技术栈：** Python 3.11、mjlab 1.4.0、MuJoCo-Warp 3.8.1、PyTorch 2.12（使用现有的 `mjlab` conda 环境）。另建一个 uv 环境（Python 3.13 + `mjlab_research`），只用于官方代码的对照运行（任务 11）。

**规则：** 先写单元测试，再写代码。实现每个模块前，先读官方代码中对应的文件，把论文和代码的差异记录到 `spec.md` §7。每次训练前先更新 `training_log.md`。自底向上搭建，每一层验证通过后，再让下一层依赖它。

**前置条件：** AMP 的任务 0 到 2（环境检查、LAFAN1 下载和转换）是共用的。如果 AMP 还没开始，先在这里完成。

---

## 任务 0：环境与数据

- 重启后 GPU 可用；`mjlab` 环境能正常导入。
- 把全部 40 段 LAFAN1 G1 片段转换成 mjlab 动作 npz（与 AMP 共用转换脚本）。总时长应约为 2.45 小时。

**完成标准：** 40 段都能在 mjlab 可视化工具中回放，总时长记录到日志。

## 任务 1：显存与吞吐量探测

- 写一个临时脚本：实例化 3×2048 的动力学 MLP 和策略网络，分别用 512、1024、2048、4096 条轨迹做 32 步想象推演和 BPTT，记录显存峰值和耗时。
- 测量 tracking 任务在 512 到 8192 个环境下的 MuJoCo-Warp 步进吞吐量。

**产出：** 适合 A4000 的缩小后批量大小，写入 `training_log.md` 和 `spec.md` §3。同时也得到实验 S6 的数据。

## 任务 2：按附录 A 修改 tracking 任务

- `task/tracking_cfg.py`：以 mjlab 的 G1 tracking 任务（BeyondMimic）为基础，按附录 A 修改：去掉自碰撞惩罚，关节限位权重改为 −2，只保留根节点高度和倾斜终止（`0.25 m`、`0.8`），去掉末端执行器终止，去掉根节点速度扰动，域随机化按表 A.3，观测按表 A.1 并带 10 帧历史，目标为接下来 10 帧参考动作。

**测试：** reward 权重和终止阈值与表 A.2 和附录 A 一致；机器人与参考动作完全重合时得到最大跟踪 reward。

## 任务 3：状态表示与仿真上下文

- `wm/representation.py`：GenCoord 状态 `ŝ`（根节点位姿和速度、关节位置和速度）、从仿真器状态的转换，以及解析预测头：由 `ŝ` 推导观测，由 `ŝ` 和参考动作计算跟踪 reward，软终止 `sigmoid((归一化误差 − 1) / 0.05)`。
- `wm/sim_context.py`：把摩擦系数、关节标定偏差和躯干质心偏移打包成 `ξ`。

**测试：** 在仿真器状态上计算的解析 reward 等于环境给出的 reward；解析观测等于环境的无噪声观测；软终止恰好在硬阈值处越过 0.5。对照官方的 `representations.py` 和 `gencoord_helpers.py`。

## 任务 4：回放池

- `runner/replay_buffer.py`：按环境划分的环形缓冲（每个环境 1000 步），存储 `s`、实际执行的带噪动作 `a`、`ξ`、参考动作索引、reward、终止标志；采样不跨越 episode 边界的 k 步窗口，以及用于想象推演的起始状态。

**测试：** 没有窗口跨越重置；最旧的数据会被覆盖；采样到的起始状态带有各自的 `ξ`。对照官方的 `test_replay_buffer.py`。

## 任务 5：世界模型学习（实验 S1）

- `wm/dynamics.py`：MLP (2048, 2048, 2048)，由 `(ŝ_t, a_t, ξ)` 预测 `ŝ_{t+1}`，带状态归一化。
- `wm/wm_learner.py`：在 k = 8 的窗口上实现公式 1，用记录的动作自回归推演，Adam 2×10⁻⁴，梯度裁剪 1.0。
- **S1：** 用固定策略采集数据（零动作加噪声，或 PPO-Sim 的 checkpoint），单独拟合世界模型，在留出窗口上绘制 8 步归一化误差曲线。

**完成标准：** 8 步误差收敛，并且把推演延长到 8 步以上时误差不会发散。

## 任务 6：策略学习

- `policy/networks.py`：动作编码器 (2048, 1024, 512, 256) → 32 维 tanh 隐变量；共享解码器 (2048, 1024, 512, 256)，输入隐变量和 10 帧观测；critic (256, 128)。
- `policy/imagination.py`：在冻结的动力学模型中按当前策略推演 H 步，每步给解析观测重新加上传感器噪声，并累积软生存权重。
- `policy/policy_learner.py`：用 BPTT 实现公式 2（Adam β = (0.9, 0.95)，先全局裁剪 1.0，再逐元素裁剪 0.1）；用固定的 λ 回报目标实现公式 3 的 critic，5 轮 × 4 个 minibatch。
- 阅读官方 runner，核实更新与数据比的定义（论文 0.4 对代码 `replay_ratio = 16`），把结论记录到 `spec.md` §7。

**测试：** 梯度能从回报传到策略，但不会传进动力学模型的权重；λ 回报递推与手算示例一致；生存权重可微。对照官方的 `test_policy_learner.py`。

## 任务 7：重置采样器与主循环

- `runner/reset_sampler.py`：1 秒分段，维护 `G_b` 滑动估计，按 50% 均匀 / 40% `softmax(−25 G_b / G_max)` / 10% 历史 softmax 权重混合采样。
- `runner/runner.py`：算法 A.1。带 `N(0, 0.1²)` 动作噪声采集 → 拟合世界模型 → 改进策略 → 拟合 critic，学习率按余弦调度。

**测试：** 采样器的混合比例在期望上正确；在少量环境上完整跑通一轮。

## 任务 8：实验 S2（单片段）

- 先更新 `training_log.md`。
- 在一个走路片段上训练，直到能完整跟踪到结束、不触发终止。这是主循环能端到端工作的第一个证明。

## 任务 9：实验 S3 和 S4（40 段，SuperMimic 对 PPO-Sim）

- `baselines/ppo_sim.py`：用 BeyondMimic 超参数在仿真器中训练 PPO，动作数据、观测、reward、终止、域随机化、网络大小和评测方式都与 SuperMimic 相同（与论文的 PPO-Sim 一致）。
- 先更新 `training_log.md`。
- 在全部 40 段上用相同的墙钟时间预算分别训练 SuperMimic 和 PPO-Sim；用 `evaluate.py` 在全部 40 段上评测各个 checkpoint（归一化回报、失败片段数）。

## 任务 10：实验 S5（时域与 critic 消融）

- H ∈ {8, 16, 32, 64}，分别带和不带 critic。报告最终回报和达到目标回报所需的时间，与图 4(b, c) 对应。

## 任务 11：实验 S7（官方代码对照运行）

- 单独的 uv 环境：在本仓库之外，把 `HybridRobotics/supermimic` 和 `HybridRobotics/mjlab_research` 克隆到同一个父目录下。
- 用同样 40 段数据和同样缩小后的批量大小运行，把它的曲线和我们的对比。

## 任务 12：文档

- `applications/g1_supermimic/docs/`：原理笔记（Dyna 式世界模型 RL、BPTT 与似然比梯度的对比、critic 为什么能支持短时域、软生存权重）、差异表，以及 S1 到 S7 的结果。并与 AMP、以及 `docs/design/rl-mpc-demo/survey_mpc_rl_finetune.md` 中世界模型相关的部分联系起来。中英双语。

## 执行顺序

`0 → 1 → 2 → 3 → 4 → 5 → 6 → 7 → 8 → 9 → 10 → 11 → 12`。GPU 可用后即可进行任务 1。任务 11 在任务 0 之后随时可以开始，可作为任务 5 到 8 的调试参照。
