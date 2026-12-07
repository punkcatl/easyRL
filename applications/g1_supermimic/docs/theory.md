# SuperMimic Theory Notes

Notes on *SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model* (arXiv 2610.28480), written while reproducing it on the Unitree G1 in mjlab. Equation numbers follow the paper.

## 1. The Problem: Tracking a Large Motion Library

A motion-tracking controller maps the robot's proprioception and a window of future reference frames to joint setpoints, and is rewarded for following the reference (BeyondMimic's tracking reward). Covering thousands of clips with one policy is expensive with model-free RL: PPO estimates its gradient from sampled returns, so it needs many simulator samples, and adding motions adds variance. SuperMimic keeps the same task, observations and reward, but changes *how the policy gradient is obtained*: from a learned, differentiable model of the robot's dynamics shared by all motions.

## 2. Dyna-Style World-Model RL (Algorithm A.1)

One training loop alternates three phases, all updated every iteration:

1. **Collect.** The current policy acts in the simulator with action noise `ε ~ N(0, 0.1²)`; the *executed* noisy actions and the states go into a replay buffer.
2. **Fit the world model** on short windows of logged data (Eq. 1).
3. **Improve the policy** on imagined rollouts that start from replay-buffer states (Dyna style) and run through the frozen world model (Eq. 2), then fit the critic (Eq. 3).

Data from older policies stays valid for the model, because dynamics do not depend on the policy that collected them. The action noise widens the range of actions the model sees; the policy itself is deterministic.

## 3. The World Model (§3.2, Eq. 1)

The simulator's randomness has known sources, so the model is deterministic and conditions on the per-episode sim context `ξ` (friction, joint calibration offsets, torso COM offset):

`ŝ_{t+1} = f_ω(ŝ_t, a_t, ξ)`, `r̂_{t+1} = r_ω(ŝ_t, a_t, g_t)`, `ō̂_t = g_ω(ŝ_t, ξ)`, `d̂_t = d_ω(ŝ_t, g_t)`.

It is fit on `k`-step autoregressive windows (`k = 8`), seeded at the logged state and driven by the logged actions:

`L_WM(ω) = E Σ_{j=1..k} [ ‖ŝ_j − s_j‖² + (r̂_j − r_j)² + ‖ō̂_j − ō_j‖² + BCE(d̂_j, d_j) ]`

Rolling the model on its own predictions during training teaches it to correct its own errors, which is why it stays stable over imagined rollouts longer than `k`.

**State representation (GenCoord).** `ŝ = [z, g_b, v_b, w_b, q, q̇]`: root height, projected gravity, root linear and angular velocity in the root frame, joint positions and velocities. The network predicts acceleration-level deltas `[Δv_b, Δw_b, Δq̇]`; poses are integrated semi-implicitly, so every prediction is a kinematically consistent state.

**Loss weighting.** The state term scores the integrated root pose and the joint positions and velocities, each group weighted by Bryson's rule `1 / nominal_error²` (0.01 m, 0.02 rad, 0.1 rad, 3.14 rad/s). The same normalized error, averaged over the 8 steps, is the paper's "8-step prediction error".

## 4. Analytic Heads

Each head is "either learned or analytic". Only the dynamics needs learning; the other three are exact functions of `ŝ`:

- **Reward:** forward kinematics turns `ŝ` into world-frame body poses and velocities, and the tracking reward is computed exactly as in the simulator (Gaussian kernels, re-anchored to the robot heading, action-rate and joint-limit penalties).
- **Observation:** projected gravity, base angular velocity and joint states read from `ŝ`, plus the calibration offset from `ξ`; sensor noise is added outside the model.
- **Termination:** a soft version of the simulator's rule, `d̂ = sigmoid((e − 1) / 0.05)` with `e` the larger of the normalized root-height and tilt errors, so `d̂ = 0.5` exactly where the hard rule fires.

Analytic heads add no loss terms, so Eq. 1 reduces to the state term, and the imagined reward is the simulator's reward evaluated on the predicted state.

## 5. Policy Objective and the Soft Survival Weight (Eq. 2)

`Ĵ(θ) = E[ Σ_{t<H} γ^t ĉ_t r̂_{t+1} + γ^H ĉ_H V_ψ(ŝ_H, g_H, ξ) ]`, with `ĉ_0 = 1`, `ĉ_{t+1} = ĉ_t (1 − d̂_{t+1})`.

In the simulator a fall ends the episode: the return is cut by a hard 0/1 survival indicator, which has no gradient. Replacing it with the product of soft survival probabilities keeps the cut-off differentiable, so the policy is pushed away from states the model predicts to be falling. With binary `d̂`, `ĉ` equals the simulator's survival indicator.

## 6. BPTT vs. Likelihood-Ratio Gradients

PPO treats the dynamics as a black box: it weights the score `∇_θ log π_θ(a|s)` of a stochastic policy by sampled advantages (a likelihood-ratio estimate). The estimate is unbiased but noisy, and its variance grows with the action dimension and the horizon.

SuperMimic differentiates the imagined return directly. Because the model is differentiable, `∂Ĵ/∂θ` flows backward through every step via the model's Jacobians with respect to `ŝ_t` and `a_t` (backpropagation through time). This first-order gradient has much lower variance over short horizons, so each imagined step is worth far more than a PPO sample (the paper: about 64× fewer imagined steps than PPO on the same world model). Two safeguards keep BPTT stable: gradients are clipped twice (global norm 1.0, then element-wise 0.1), and the horizon is short.

## 7. Why the Critic Enables Short Horizons (Eq. 3)

Without a value estimate the objective is the `H`-step reward sum, which is myopic: a balance-preserving action whose payoff comes after `H` steps looks useless. The critic adds `γ^H ĉ_H V_ψ(ŝ_H)`, the value beyond the window, so short rollouts still see long-term consequences. It is fit to λ-returns over the imagined rollout only,

`R̂_t = r̂_{t+1} + γ (1 − d̂_{t+1}) ((1 − λ) V_{t+1} + λ R̂_{t+1})`, `R̂_H = V_H`,

computed once per rollout (fixed targets), with no target network. Short horizons are also cheaper and keep model errors from compounding. Our S5-lite ablation reproduces the paper's pattern: without the critic, H ≤ 16 fails; with it, H = 16 trains.

## 8. Return-Based Reset Sampling

Episodes reset to points of the motion library. Each 1 s bin keeps a running estimate `G_b` of the discounted return from it; resets mix 50% uniform, 40% `softmax(−25 G_b / G_max)` (focus on hard parts) and 10% in proportion to past focus (so a learned hard part keeps some practice).

## 9. Diagnostics

- **World-model error on the policy's own data:** should fall and stay low; a blow-up means the policy left the data the model knows.
- **Imagined vs. simulator reward:** they should move together. Imagined return rising while simulator return falls is model exploitation. The strict check starts both from the same simulator states and compares rewards and final states.
- **Normalized return:** undiscounted episode reward over its maximum; an early fall scores low.

## References

- SuperMimic, arXiv 2610.28480 (CoRL 2026).
- BeyondMimic (motion-tracking reward and task), HybridRobotics.
- SHAC: short-horizon actor-critic through a differentiable simulator (Xu et al., 2022).
- Dyna (Sutton, 1991); DreamerV3 (Hafner et al., 2023).

---

# SuperMimic 原理笔记

本文是在 mjlab 中用 Unitree G1 复现 *SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model*（arXiv 2610.28480）时写的笔记。公式编号与论文一致。

## 1. 问题：跟踪一个大型动作库

动作跟踪控制器把机器人的本体感知和一段未来参考帧映射为关节设定值，并因跟上参考动作而获得 reward（BeyondMimic 的跟踪 reward）。用一个策略覆盖成千上万段动作，用无模型 RL 代价很高：PPO 从采样回报中估计梯度，需要大量仿真样本，而且动作越多方差越大。SuperMimic 保留相同的任务、观测和 reward，但改变了*策略梯度的来源*：来自一个学出来的、可微的、所有动作共享的机器人动力学模型。

## 2. Dyna 式世界模型 RL（算法 A.1）

一个训练循环交替进行三个阶段，每次迭代都会更新：

1. **采集。** 当前策略在仿真器中加动作噪声 `ε ~ N(0, 0.1²)` 运行；*实际执行的*带噪动作和状态存入回放池。
2. **拟合世界模型**，使用记录数据中的短窗口（公式 1）。
3. **改进策略**，在从回放池状态出发（Dyna 方式）、经过冻结世界模型的想象轨迹上进行（公式 2），然后拟合 critic（公式 3）。

旧策略采集的数据对模型依然有效，因为动力学与采集数据的策略无关。动作噪声扩大了模型见过的动作范围；策略本身是确定性的。

## 3. 世界模型（§3.2，公式 1）

仿真器的随机性来源是已知的，所以模型是确定性的，并以每个 episode 的仿真上下文 `ξ`（摩擦系数、关节标定偏差、躯干质心偏移）为条件：

`ŝ_{t+1} = f_ω(ŝ_t, a_t, ξ)`，`r̂_{t+1} = r_ω(ŝ_t, a_t, g_t)`，`ō̂_t = g_ω(ŝ_t, ξ)`，`d̂_t = d_ω(ŝ_t, g_t)`。

模型在 `k` 步自回归窗口（`k = 8`）上拟合，从记录的状态出发，用记录的动作推演：

`L_WM(ω) = E Σ_{j=1..k} [ ‖ŝ_j − s_j‖² + (r̂_j − r_j)² + ‖ō̂_j − ō_j‖² + BCE(d̂_j, d_j) ]`

训练时让模型在自己的预测上推演，使它学会纠正自身误差，这也是它在比 `k` 更长的想象轨迹上仍保持稳定的原因。

**状态表示（GenCoord）。** `ŝ = [z, g_b, v_b, w_b, q, q̇]`：根节点高度、重力投影、根节点坐标系下的线速度和角速度、关节位置和速度。网络预测加速度层面的增量 `[Δv_b, Δw_b, Δq̇]`；位姿通过半隐式积分得到，因此每个预测都是运动学上一致的状态。

**损失加权。** 状态项对积分得到的根节点位姿以及关节位置和速度打分，每组按 Bryson 规则以 `1 / 名义误差²` 加权（0.01 m、0.02 rad、0.1 rad、3.14 rad/s）。同样的归一化误差在 8 步上取平均，就是论文中的“8 步预测误差”。

## 4. 解析预测头

每个预测头“要么学出来，要么解析计算”。只有动力学需要学习；另外三个都是 `ŝ` 的精确函数：

- **Reward：** 正运动学把 `ŝ` 变成世界坐标系下的连杆位姿和速度，跟踪 reward 的计算方式与仿真器完全相同（高斯核、对齐到机器人朝向、动作变化率和关节限位惩罚）。
- **观测：** 从 `ŝ` 读出重力投影、基座角速度和关节状态，再从 `ξ` 加上标定偏差；传感器噪声在模型外部添加。
- **终止：** 仿真器规则的软化版本，`d̂ = sigmoid((e − 1) / 0.05)`，其中 `e` 是归一化后的根节点高度误差和倾斜误差中较大的一个，所以 `d̂ = 0.5` 恰好对应硬规则触发的位置。

解析预测头不产生损失项，因此公式 1 只剩状态项，想象中的 reward 就是在预测状态上计算的仿真器 reward。

## 5. 策略目标与软生存权重（公式 2）

`Ĵ(θ) = E[ Σ_{t<H} γ^t ĉ_t r̂_{t+1} + γ^H ĉ_H V_ψ(ŝ_H, g_H, ξ) ]`，其中 `ĉ_0 = 1`，`ĉ_{t+1} = ĉ_t (1 − d̂_{t+1})`。

在仿真器中，摔倒会结束 episode：回报被一个 0/1 的硬生存指示截断，这个指示没有梯度。用软生存概率的连乘代替它，截断就变得可微，策略会被推离模型预测为正在摔倒的状态。当 `d̂` 取 0/1 时，`ĉ` 与仿真器的生存指示完全相同。

## 6. BPTT 与似然比梯度

PPO 把动力学当作黑盒：它用采样得到的优势加权随机策略的得分函数 `∇_θ log π_θ(a|s)`（似然比估计）。这个估计是无偏的，但噪声大，方差随动作维度和时域增长。

SuperMimic 直接对想象回报求导。由于模型可微，`∂Ĵ/∂θ` 经过每一步的模型雅可比矩阵（对 `ŝ_t` 和 `a_t`）反向传播（时间反向传播，BPTT）。在短时域上，这种一阶梯度的方差小得多，所以每一步想象推演的价值远高于一个 PPO 样本（论文：在同一个世界模型上，所需想象步数约为 PPO 的 1/64）。两项措施保证 BPTT 稳定：梯度裁剪两次（先全局范数 1.0，再逐元素 0.1），以及较短的时域。

## 7. 为什么 critic 能支持短时域（公式 3）

没有价值估计时，目标是 `H` 步的 reward 之和，这是短视的：一个回报出现在 `H` 步之后的保持平衡的动作看起来毫无用处。critic 加上 `γ^H ĉ_H V_ψ(ŝ_H)`，即窗口之外的价值，所以短推演也能看到长期后果。critic 只在想象轨迹上拟合 λ 回报：

`R̂_t = r̂_{t+1} + γ (1 − d̂_{t+1}) ((1 − λ) V_{t+1} + λ R̂_{t+1})`，`R̂_H = V_H`，

每条轨迹只计算一次（目标固定），不使用目标网络。短时域的计算量也更小，还能避免模型误差累积。我们的 S5-lite 消融复现了论文的规律：不带 critic 时 H ≤ 16 失败；带 critic 时 H = 16 能训练成功。

## 8. 按回报重置采样

episode 重置到动作库中的某个位置。每个 1 秒的箱子维护一个从它出发的折扣回报的滑动估计 `G_b`；重置点按以下比例混合：50% 均匀，40% 按 `softmax(−25 G_b / G_max)`（关注难的部分），10% 按历史关注度比例（让已经学会的难点仍保留一些练习）。

## 9. 诊断指标

- **世界模型在策略自身数据上的误差：** 应下降并保持较低；如果发散，说明策略离开了模型熟悉的数据。
- **想象与仿真的 reward：** 两者应同步变化。想象回报上升而仿真回报下降，说明模型被钻了空子。严格检查会从同一批仿真状态出发，比较两边的 reward 和最终状态。
- **归一化回报：** episode 内未折扣 reward 之和除以其最大可能值；过早摔倒会得到低分。

## 参考文献

- SuperMimic，arXiv 2610.28480（CoRL 2026）。
- BeyondMimic（动作跟踪 reward 与任务），HybridRobotics。
- SHAC：通过可微仿真器的短时域 actor-critic（Xu et al., 2022）。
- Dyna（Sutton, 1991）；DreamerV3（Hafner et al., 2023）。
