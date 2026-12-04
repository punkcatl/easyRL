# AMP Theory Notes

A learner's walk through **AMP: Adversarial Motion Priors for Stylized Physics-Based Character Control** (Peng et al., SIGGRAPH 2021). Equation numbers follow the paper. Code pointers refer to `applications/g1_amp/src/g1_amp/`.

## 1. The Problem: "What" vs. "How"

Hand-designed rewards tell a robot *what* to do (walk at 1 m/s toward a target) but rarely *how* (with a natural, human-like gait). Tracking a reference clip gives a "how", but needs a phase variable, clip selection, and careful reward tuning, and it ties the policy to one clip.

AMP splits the reward into two parts (Eq. 4):

```
r(s_t, a_t, s_{t+1}, g) = w_G · r_G(s_t, a_t, s_{t+1}, g) + w_S · r_S(s_t, s_{t+1})
```

- `r_G`, the **task reward**: simple and hand-written (for Target Heading, Eq. 11).
- `r_S`, the **style reward**: learned from a dataset of motion clips by a discriminator, the *adversarial motion prior*.

The style reward does not compare the robot with a specific frame. It scores how much a transition *looks like* the dataset as a whole, so the policy is free to choose which behavior to use (walk at low speed, run at high speed) without a planner.

Code: `agent/ppo_amp.py` (`train_iteration`, Eq. 4 is the line `rewards = c.w_G * ... + c.w_S * r_style`).

## 2. From GAIL to Imitation from Observations (Eq. 5)

**GAIL** (Ho and Ermon, 2016) trains a discriminator `D(s, a)` to tell expert state-action pairs from policy pairs and uses `D` as the policy's reward. At the optimum the policy's occupancy measure matches the expert's.

Motion capture has **no actions**: it records poses, not motor torques. Following Torabi et al. (2018), AMP scores **state transitions** instead:

```
min_D  − E_{d_M(s,s')}[ log D(s, s') ] − E_{d_π(s,s')}[ log(1 − D(s, s')) ]        (Eq. 5)
```

A transition `(s, s')` carries velocity and dynamics information that a single pose does not, so the discriminator can tell a natural stride from a stiff shuffle even when individual poses look alike. The demonstrator (a human) and the agent (the G1) have different bodies, so some dataset transitions are physically impossible for the robot; the discriminator still gives a useful signal towards the closest feasible behavior.

## 3. Why a Least-Squares Discriminator (Eq. 6)

With the sigmoid cross-entropy loss, once `D` becomes confident the sigmoid saturates and the gradients that reach the policy vanish. The policy then receives an almost constant reward and stops improving.

AMP uses the **least-squares GAN** loss (Mao et al., 2017):

```
min_D  E_{d_M}[ (D(s, s') − 1)² ] + E_{d_π}[ (D(s, s') + 1)² ]        (Eq. 6)
```

`D` regresses to +1 on dataset transitions and −1 on policy transitions. A quadratic loss does not saturate: the farther a policy sample is from the target, the larger the penalty, so the reward signal stays informative.

The paper notes that this objective minimizes the Pearson χ² divergence between `d_M` and `d_π`. (Mao et al. prove this for the GAN generator objective with target values satisfying `b − c = 1` and `b − a = 2`; AMP uses `a = −1`, `b = 1` for the discriminator and feeds `D` to the policy through the reward of Eq. 7 rather than a generator loss.)

Code: `amp/discriminator.py` (`lsgan_loss`).

## 4. Bounding the Style Reward (Eq. 7)

```
r_S = max(0, 1 − 0.25 · (D(s, s') − 1)²)        (Eq. 7)
```

Reading the formula from the inside out:

- `(D − 1)²` is the squared distance from the "dataset" target +1.
- The factor 0.25 makes the reward reach 0 exactly at `D = −1`, the "policy" target: `1 − 0.25 · 4 = 0`.
- `max(0, ·)` clips scores below −1, so `r_S ∈ [0, 1]`.

| D | r_S | Meaning |
|---|-----|---------|
| +1 | 1 | Looks exactly like the data |
| 0 | 0.75 | Undecided |
| −1 or lower | 0 | Clearly the policy's own motion |

Keeping the reward in [0, 1] puts it on the same scale as the task reward, which is also in [0, 1] (Eq. 11), so `w_G = w_S = 0.5` is a balanced mix. A bounded, non-negative per-step reward also avoids encouraging early termination.

Code: `amp/style_reward.py`.

## 5. What the Discriminator Sees: Phi(s) (§5.3)

`D` does not receive the raw state. An observation map `Phi(s)` extracts motion features in the character's local heading frame:

- root linear and angular velocity,
- the local rotation of each joint (including the root's rotation in the heading frame, its tilt),
- each joint's velocity,
- end-effector positions (hands and feet).

Expressing everything in the heading frame makes the features invariant to where the robot is and which way it faces, so `D` judges *style*, not location. No task information is included, so one motion prior can serve many tasks.

Code: `amp/features.py`; the same function runs on simulator states and on motion data.

## 6. Gradient Penalty on the Data Manifold (Eq. 8)

```
+ (w_gp / 2) · E_{d_M}[ ‖∇_φ D(φ)‖² ],   φ = (Phi(s), Phi(s')),   w_gp = 10        (Eq. 8)
```

Adversarial training tends to oscillate. Mescheder et al. (2018) show that if `D` has non-zero gradients *on the real data*, the generator (here, the policy) is pushed past the data manifold instead of settling on it, and the two players circle around the equilibrium. Penalizing the gradient norm **on dataset samples only** (a zero-centered penalty, also called R1) makes `D` flat on the data, so a policy that reaches the data receives no push away from it. Mescheder et al. prove local convergence for this regularizer.

The penalty is taken with respect to the features `φ` that enter `D`, not the full state. The paper's ablation finds it crucial: without it, training becomes unstable and motion quality drops.

Code: `amp/discriminator.py` (`gradient_penalty`, `discriminator_loss`).

## 7. The Replay Buffer

If `D` only ever sees the latest policy's transitions, it can overfit to them: it learns to reject exactly the current motion, the policy moves elsewhere, and `D` forgets what it learned about earlier motions. The policy can then cycle between behaviors.

AMP trains `D` on policy transitions drawn from a **replay buffer of past iterations** (size 10⁵), which keeps `D`'s view of "policy motion" broad and stabilizes training (Algorithm 1, lines 15–21).

Code: `amp/replay_buffer.py`; `ppo_amp.py` pushes 4096 random transitions per iteration, matching the paper's 4096 samples per iteration, so the buffer spans about 25 iterations.

## 8. The Training Loop (Algorithm 1)

```
repeat:
  collect trajectories with π, recording r_G and transitions (s_t, s_{t+1})
  for every transition:  r_S = Eq. 7 of D;  r = w_G r_G + w_S r_S
  store the policy transitions in the replay buffer B
  for n steps:  update D with K dataset transitions and K transitions from B (Eq. 8)
  update π and V with PPO using r
```

Two further ingredients come from DeepMimic:

- **Reference state initialization (RSI):** episodes start from random frames of the dataset, so the policy sees states from the whole motion early in training.
- **Early termination:** an episode ends when any body except the feet touches the ground, so the policy does not waste samples lying on the floor.

The policy is a Gaussian with a learned mean (MLP 1024-512) and a **fixed** covariance; exploration is constant and only the mean is learned.

## 9. How the Two Rewards Combine

- With `w_G = 0` (single-clip imitation, experiment E1), only the style reward remains and the policy imitates the clip's motion without any phase or target pose.
- With `w_G = w_S = 0.5` (Target Heading, E2), the policy must move in the commanded direction at the commanded speed, and the motion prior decides *how*. The paper reports gait transitions emerging on their own: walking around 1 m/s, jogging around 2.5 m/s, running near 4.5 m/s.
- Because the prior is task-agnostic, the same dataset can drive different tasks, and different datasets can give the same task different styles.

## 10. Diagnostics During Training

| Signal | Healthy | Warning |
|--------|---------|---------|
| `disc/acc_demo`, `disc/acc_agent` | Both well below 1.0 | Both near 1.0: D wins, style reward collapses to 0 |
| `disc/d_demo`, `disc/d_agent` | Separated but not saturated at ±1 | `d_agent ≤ −1` everywhere: r_S = 0, no style gradient |
| `reward/style_mean` | Rises slowly from about 0.75 | Drops to 0 and stays there |
| `disc/grad_penalty` | Small and stable | Growing: D is becoming sharp on the data |
| `ppo/clip_frac` | Typically 0.1–0.3 | Near 1.0: most samples are clipped (see the clip 0.02 note in `training_log.md`) |

## References

- X. B. Peng, Z. Ma, P. Abbeel, S. Levine, A. Kanazawa. *AMP: Adversarial Motion Priors for Stylized Physics-Based Character Control.* SIGGRAPH 2021.
- J. Ho, S. Ermon. *Generative Adversarial Imitation Learning.* NeurIPS 2016.
- F. Torabi, G. Warnell, P. Stone. *Generative Adversarial Imitation from Observation.* 2018.
- X. Mao et al. *Least Squares Generative Adversarial Networks.* ICCV 2017.
- L. Mescheder, A. Geiger, S. Nowozin. *Which Training Methods for GANs do actually Converge?* ICML 2018.
- X. B. Peng et al. *DeepMimic.* SIGGRAPH 2018.

---

# AMP 原理笔记

面向学习者逐步讲解 **AMP: Adversarial Motion Priors for Stylized Physics-Based Character Control**（Peng 等，SIGGRAPH 2021）。公式编号与论文一致。代码路径相对于 `applications/g1_amp/src/g1_amp/`。

## 1. 问题：“做什么”与“怎么做”

手工设计的 reward 能告诉机器人*做什么*（以 1 m/s 朝目标走），却很难告诉它*怎么做*（用自然、像人的步态）。跟踪某段参考动作可以解决“怎么做”，但需要相位变量、片段选择和细致的 reward 调参，而且策略被绑死在一段动作上。

AMP 把 reward 拆成两部分（公式 4）：

```
r(s_t, a_t, s_{t+1}, g) = w_G · r_G(s_t, a_t, s_{t+1}, g) + w_S · r_S(s_t, s_{t+1})
```

- `r_G`，**任务 reward**：简单的手写 reward（Target Heading 任务见公式 11）。
- `r_S`，**风格 reward**：由判别器从动作片段数据集中学出来，也就是*对抗运动先验*。

风格 reward 不把机器人和某一帧做比较，而是评价一次转移有多*像*整个数据集，所以策略可以自己选用哪种行为（低速走、高速跑），不需要额外的规划器。

代码：`agent/ppo_amp.py`（`train_iteration`，公式 4 对应 `rewards = c.w_G * ... + c.w_S * r_style` 这一行）。

## 2. 从 GAIL 到只看观测的模仿（公式 5）

**GAIL**（Ho 和 Ermon，2016）训练一个判别器 `D(s, a)` 区分专家的状态-动作对和策略的状态-动作对，并把 `D` 当作策略的 reward。最优时，策略的占用度量与专家一致。

动作捕捉数据**没有动作**：它记录的是姿态，不是电机力矩。AMP 沿用 Torabi 等人（2018）的做法，改为判别**状态转移**：

```
min_D  − E_{d_M(s,s')}[ log D(s, s') ] − E_{d_π(s,s')}[ log(1 − D(s, s')) ]        （公式 5）
```

一次转移 `(s, s')` 包含了单个姿态没有的速度和动力学信息，所以即使单帧姿态看起来差不多，判别器也能分辨自然的步幅和僵硬的蹭步。示范者（人）和 agent（G1）的身体不同，数据集里有些转移对机器人来说在物理上不可能做到；判别器仍然能给出朝最接近的可行行为靠拢的有用信号。

## 3. 为什么用最小二乘判别器（公式 6）

用 sigmoid 交叉熵损失时，一旦 `D` 变得很有把握，sigmoid 就会饱和，传到策略的梯度随之消失。策略得到的 reward 几乎是常数，于是停止进步。

AMP 改用**最小二乘 GAN** 损失（Mao 等，2017）：

```
min_D  E_{d_M}[ (D(s, s') − 1)² ] + E_{d_π}[ (D(s, s') + 1)² ]        （公式 6）
```

`D` 对数据集转移回归到 +1，对策略转移回归到 −1。二次损失不会饱和：策略样本离目标越远，惩罚越大，因此 reward 信号始终有信息量。

论文指出，这个目标最小化的是 `d_M` 和 `d_π` 之间的 Pearson χ² 散度。（Mao 等人证明的是：当目标值满足 `b − c = 1` 且 `b − a = 2` 时，GAN 生成器的目标最小化 Pearson χ² 散度；AMP 给判别器用的是 `a = −1`、`b = 1`，并且通过公式 7 的 reward 把 `D` 传给策略，而不是通过生成器损失。）

代码：`amp/discriminator.py`（`lsgan_loss`）。

## 4. 风格 reward 的有界化（公式 7）

```
r_S = max(0, 1 − 0.25 · (D(s, s') − 1)²)        （公式 7）
```

从里往外读这个公式：

- `(D − 1)²` 是到“数据集”目标 +1 的平方距离。
- 系数 0.25 使 reward 恰好在“策略”目标 `D = −1` 处为 0：`1 − 0.25 · 4 = 0`。
- `max(0, ·)` 把低于 −1 的分数截断，所以 `r_S ∈ [0, 1]`。

| D | r_S | 含义 |
|---|-----|------|
| +1 | 1 | 看起来和数据完全一样 |
| 0 | 0.75 | 判别器拿不准 |
| −1 或更低 | 0 | 明显是策略自己的动作 |

把 reward 限制在 [0, 1]，就和同样在 [0, 1] 内的任务 reward（公式 11）处于同一尺度，`w_G = w_S = 0.5` 才是均衡的混合。有界且非负的每步 reward 也不会鼓励策略提前终止。

代码：`amp/style_reward.py`。

## 5. 判别器看到什么：Φ(s)（§5.3）

`D` 不直接接收原始状态，而是通过观测映射 `Φ(s)` 在角色的局部朝向坐标系中提取运动特征：

- 根节点的线速度和角速度，
- 每个关节的局部旋转（包括根节点在朝向坐标系中的旋转，也就是倾斜），
- 每个关节的速度，
- 末端执行器（手、脚）的位置。

全部在朝向坐标系中表示，特征就与机器人在哪里、朝哪个方向无关，`D` 评判的是*风格*而不是位置。特征里不含任务信息，所以一个运动先验可以服务多种任务。

代码：`amp/features.py`；同一个函数同时用于仿真器状态和动作数据。

## 6. 数据流形上的梯度惩罚（公式 8）

```
+ (w_gp / 2) · E_{d_M}[ ‖∇_φ D(φ)‖² ]，   φ = (Φ(s), Φ(s'))，   w_gp = 10        （公式 8）
```

对抗训练容易振荡。Mescheder 等人（2018）指出：如果 `D` 在*真实数据上*的梯度不为零，生成器（这里是策略）会被推过数据流形而不是停在上面，两方围绕平衡点打转。**只在数据集样本上**惩罚梯度范数（以零为中心的惩罚，也叫 R1），能让 `D` 在数据上保持平坦，策略一旦到达数据流形就不会再被推开。Mescheder 等人证明了这种正则化的局部收敛性。

梯度是对进入 `D` 的特征 `φ` 求的，而不是对完整状态。论文的消融实验发现它至关重要：去掉之后训练变得不稳定，动作质量下降。

代码：`amp/discriminator.py`（`gradient_penalty`、`discriminator_loss`）。

## 7. 回放池

如果 `D` 只看到最新策略的转移，它可能过拟合：只学会拒绝当前这种动作，策略换到别处，`D` 又忘了之前学到的东西，策略可能在几种行为之间来回循环。

AMP 用**历史策略转移的回放池**（容量 10⁵）训练 `D`，使 `D` 对“策略动作”的认识保持宽泛，让训练更稳定（算法 1 第 15 到 21 行）。

代码：`amp/replay_buffer.py`；`ppo_amp.py` 每轮随机写入 4096 条转移，与论文每轮 4096 个样本一致，所以回放池大约覆盖 25 轮的历史。

## 8. 训练循环（算法 1）

```
重复：
  用 π 采集轨迹，记录 r_G 和转移 (s_t, s_{t+1})
  对每条转移：r_S = 由 D 按公式 7 计算；r = w_G r_G + w_S r_S
  把策略转移存入回放池 B
  执行 n 次：用 K 条数据集转移和 K 条来自 B 的转移更新 D（公式 8）
  用 r 通过 PPO 更新 π 和 V
```

另外两个要素沿用自 DeepMimic：

- **参考状态初始化（RSI）：** episode 从数据集的随机帧开始，让策略在训练早期就能见到整段动作中的各种状态。
- **提前终止：** 除脚以外的任何部位触地就结束 episode，避免策略把样本浪费在躺在地上。

策略是高斯分布，均值由 MLP（1024-512）学习，协方差**固定**；探索强度恒定，只学习均值。

## 9. 两种 reward 如何结合

- `w_G = 0` 时（单片段模仿，实验 E1），只剩风格 reward，策略在没有任何相位或目标姿态的情况下模仿片段中的动作。
- `w_G = w_S = 0.5` 时（Target Heading，E2），策略必须以指令的速度朝指令的方向移动，而运动先验决定*怎么*移动。论文报告步态转换会自然出现：约 1 m/s 时走、约 2.5 m/s 时慢跑、接近 4.5 m/s 时快跑。
- 运动先验与任务无关，所以同一个数据集可以驱动不同任务，不同数据集也可以让同一个任务呈现不同风格。

## 10. 训练中的诊断信号

| 信号 | 正常 | 需要警惕 |
|------|------|----------|
| `disc/acc_demo`、`disc/acc_agent` | 都明显低于 1.0 | 都接近 1.0：判别器完胜，风格 reward 塌缩到 0 |
| `disc/d_demo`、`disc/d_agent` | 分开但没有饱和在 ±1 | `d_agent` 处处 ≤ −1：r_S = 0，没有风格梯度 |
| `reward/style_mean` | 从约 0.75 缓慢上升 | 跌到 0 并一直停在那里 |
| `disc/grad_penalty` | 小且稳定 | 持续增大：判别器在数据上变得尖锐 |
| `ppo/clip_frac` | 通常 0.1 到 0.3 | 接近 1.0：大多数样本被裁剪（见 `training_log.md` 中关于裁剪阈值 0.02 的说明） |

## 参考文献

- X. B. Peng, Z. Ma, P. Abbeel, S. Levine, A. Kanazawa. *AMP: Adversarial Motion Priors for Stylized Physics-Based Character Control.* SIGGRAPH 2021.
- J. Ho, S. Ermon. *Generative Adversarial Imitation Learning.* NeurIPS 2016.
- F. Torabi, G. Warnell, P. Stone. *Generative Adversarial Imitation from Observation.* 2018.
- X. Mao 等. *Least Squares Generative Adversarial Networks.* ICCV 2017.
- L. Mescheder, A. Geiger, S. Nowozin. *Which Training Methods for GANs do actually Converge?* ICML 2018.
- X. B. Peng 等. *DeepMimic.* SIGGRAPH 2018.
