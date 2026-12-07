# AMP Reproduction Results (E1–E4)

Results of the paper-faithful AMP reproduction on the Unitree G1 in mjlab. Run-by-run details, including every configuration logged before launch, are in `../training_log.md`; every deviation from the paper is in `deviations.md`; the theory is in `theory.md`.

All evaluations are deterministic (policy mean action) episodes of 10 s that start from random reference-motion states (RSI). Hardware: one RTX A4000 (16 GB), shared with another project for part of the time.

## Summary

| Experiment | Question | Verdict |
|------------|----------|---------|
| E1 single-clip imitation | Can the discriminator alone teach the clip's style? | **Partially passed**: style learned, D not collapsed on the policy; final 10 s survival **54.0 ± 18.4% over 3 seeds**, oscillating across checkpoints in every seed; LR decay (E1-r4) reached 80.5% but did not remove the oscillation |
| E2 Target Heading | Task + style: does performance match the paper, and does gait change with speed? | **Passed**: normalized task return **0.900 ± 0.012 over 3 seeds** vs. the paper's 0.90 ± 0.01; flight phase rises with target speed in every seed |
| E3 ablations | Gradient penalty, MimicKit variant, replay buffer | No GP: style collapses (paper claim on motion quality reproduced); MimicKit variant: higher return, no gait transition; no replay buffer: no measurable effect at GPU scale |
| E4 vs. hand-tuned g1_mjlab | What does AMP buy over a hand-shaped velocity reward? | Natural whole-body motion (arm swing) at the cost of tracking precision and some robustness |

## E1: Single-Clip Imitation

Clip `walk1_subject5` (261 s), style reward only (`w_G = 0`), γ = 0.95.

![E1 curves](figures/e1_curves.png)

| Run | Change | Outcome |
|-----|--------|---------|
| E1-r1 | Paper settings, PPO clip 0.02, σ = 0.05 in mjlab action units | Policy frozen at initialization (output-layer weights unchanged after 200 iterations); falls after 0.8 s |
| E1-r2 | Clip 0.2 | Policy moves slowly, episode length flat after 400 iterations |
| E1-r3 | + MimicKit action parameterization (σ = 0.05 means ~0.16 rad instead of ~0.022 rad) | Learns: up to 73% of 10 s episodes survived |

Evaluation of E1-r3 (256 episodes per checkpoint):

| Checkpoint | 800 | 1200 | 1600 | 2000 | 2400 | 2800 | 3000 | 3200 | 3400 | 3600 |
|------------|-----|------|------|------|------|------|------|------|------|------|
| Survival 10 s | 61.7% | 69.9% | 39.1% | 27.3% | 73.0% | 53.5% | 29.7% | 55.5% | 57.8% | **72.7%** |
| Mean episode (s) | 7.32 | 7.99 | 6.59 | 5.78 | 8.09 | 7.54 | 5.97 | 7.35 | 7.73 | **8.43** |

- On deterministic rollouts D scores ~99% of policy transitions like data (accuracy on agent samples 0.007–0.02): the policy's motion is close to the clip.
- A single 20 s episode without auto-reset (`results/e1_r3/play_model_3600_single.mp4`) walks upright for 17.4 s.
- Open issue: survival oscillates. Probable causes: D dominates on *noisy* training transitions (training accuracy ≈ 1.0 because of the σ = 0.05 exploration noise; style reward slowly falls from 0.43 to 0.17), and constant learning rates.

### Stability follow-up: learning-rate decay and seeds

**E1-r4** = E1-r3 with one change: all three learning rates decay linearly to 0.1× over the 3600 iterations.

| Checkpoint | 1600 | 2000 | 2400 | 2800 | 3200 | 3600 |
|------------|------|------|------|------|------|------|
| E1-r3, constant LR (seed 0) | 39.1% | 27.3% | 73.0% | 53.5% | 55.5% | 72.7% |
| E1-r4, LR decay to 0.1× (seed 0) | 67.2% | 55.5% | 9.8% | 55.9% | 69.1% | 80.5% |

E1-r4 ends higher (80.5% vs. 72.7%) and its last three checkpoints rise monotonically as the step size falls below ~0.4×, but the dip to 9.8% at 2400 makes its spread larger than E1-r3's, so it did not meet the stability criterion logged before launch. The extra seeds therefore use the E1-r3 setting:

| Seed | Survival @2400 | Survival @3200 | Survival @3600 (final) | Mean episode @3600 (s) | D acc on agent @3600 |
|------|----------------|----------------|------------------------|------------------------|----------------------|
| 0 (`e1_r3`) | 73.0% | 55.5% | **72.7%** | 8.43 | 0.007 |
| 2 (`e1_s2`) | 67.6% | 22.7% | **53.5%** | 7.45 | 0.011 |
| 3 (`e1_s3`) | 20.7% | 58.6% | **35.9%** | 6.55 | 0.020 |
| **mean ± std** | | | **54.0 ± 18.4%** | 7.48 ± 0.94 | |

The oscillation appears in every seed, so it is a property of this setting. D stays uncollapsed on the deterministic policy in all seeds. A probable cause remains the discriminator winning on noisy training transitions; candidate fixes not yet tried are training D on fresh rollout samples as MimicKit does, or a longer and lower final learning-rate phase.

## E2: Target Heading

16 walk/run clips (64 min), `w_G = w_S = 0.5`, γ = 0.99, v* ∈ [0.5, 2.0] m/s, same algorithm as E1-r3.

![E2 curves](figures/e2_curves.png)

| | This reproduction (`model_4000`, 512 episodes) | Paper Table 1 (Humanoid, Locomotion dataset) |
|---|---|---|
| Normalized task return | **0.918** (one seed) | **0.90 ± 0.01** (3 seeds × 32 episodes) |
| Survival over 10 s | 94.7% | — |
| Velocity-tracking error | 0.40 m/s | — |

### Three seeds (2400 iterations)

The paper's Table 1 reports mean ± std over 3 seeds. Two more runs with exactly the E2-r1 settings (seeds 2 and 3), compared at iteration 2400 with 256 deterministic episodes; std is the sample standard deviation (n − 1).

| Seed | Norm. task return | Survival | D acc on deterministic policy | Flight fraction (0.5–1.0 / 1.0–1.5 / 1.5–2.0 m/s) | Stride frequency (Hz) |
|------|-------------------|----------|-------------------------------|------------------------------------------------|-----------------------|
| 0 (`e2_r1`) | 0.889 | 93.4% | 0.032 | 3.1% / 6.9% / 8.6% | 1.15 / 1.11 / 1.38 |
| 2 (`e2_s2`) | 0.897 | 93.8% | 0.050 | 4.6% / 6.4% / 10.5% | 1.10 / 1.06 / 1.39 |
| 3 (`e2_s3`) | 0.913 | 94.9% | 0.239 | 3.7% / 6.0% / 6.1% | 1.22 / 1.13 / 1.21 |
| **mean ± std** | **0.900 ± 0.012** | 94.0 ± 0.8% | 0.107 ± 0.115 | 3.8 ± 0.8 / 6.5 ± 0.4 / 8.4 ± 2.2 % | 1.15 ± 0.06 / 1.10 ± 0.03 / 1.33 ± 0.10 |

| | This reproduction (3 seeds) | Paper Table 1 (3 seeds) |
|---|---|---|
| Normalized task return | **0.900 ± 0.012** | **0.90 ± 0.01** |

The walk-to-run trend holds in every seed: the flight fraction rises strictly from the lowest to the highest speed bin. Stride frequency is highest in the top bin for two of the three seeds. The longer E2-r1 run reached 0.918 at iteration 4000 (single seed).

Per target-speed bin (debounced foot contact, 60 ms minimum phase):

![E2 gait](figures/e2_gait.png)

| Checkpoint | Return per bin | Stride frequency (Hz) | Flight fraction |
|------------|----------------|-----------------------|-----------------|
| 1400 | 0.907 / 0.862 / 0.835 | 1.14 / 1.21 / 1.48 | 5.1% / 7.3% / 17.6% |
| 4000 | 0.924 / 0.903 / 0.923 | 1.13 / 1.10 / 1.32 | 4.0% / 5.3% / 8.1% |

- The paper's qualitative claim holds in the range available to the G1: the flight-phase fraction rises with target speed at every checkpoint and the highest bin has the highest stride frequency, with no explicit clip selection. The clearest walk-to-run transition is at iteration 1400; later checkpoints trade some flight for higher task return.
- The paper's characters walk at ~1 m/s, jog at ~2.5 m/s and run near 4.5 m/s. Our v* tops out at 2.0 m/s (G1 and data limits), right at the human walk–run transition, so a partial transition is the expected outcome.
- Unlike E1, E2 does not oscillate (survival 93–95% at every checkpoint from 1400 on).
- Videos: `results/e2_r1/play_model_4000_v0.6.mp4` (walking, arms hanging) and `play_model_4000_v1.9.mp4` (forward lean, arm swing, long strides).

## E3: Ablations

Three runs identical to E2-r1 except one change each, 2500 iterations, compared at matched iterations (256 deterministic episodes per checkpoint).

![E3 curves](figures/e3_curves.png)

| Run | Iteration | Survival | Norm. task return | D acc on deterministic policy | Flight fraction per speed bin | Joint-vel. smoothness | Upper-body amplitude (rad) |
|-----|-----------|----------|-------------------|-------------------------------|-------------------------------|-----------------------|----------------------------|
| E2-r1 (paper) | 1000 | 86.7% | 0.805 | 0.068 | 5.0% / 6.3% / 4.9% | 0.453 | 0.63 |
| E2-r1 (paper) | 2000 | 93.0% | 0.891 | 0.139 | 4.3% / 6.8% / 7.2% | 0.453 | 0.74 |
| E2-r1 (paper) | 2400 | 93.4% | 0.889 | 0.032 | 3.1% / 6.9% / 8.6% | 0.517 | 0.68 |
| E3a w_gp = 0 | 1000 | 92.6% | 0.881 | 0.727 | 3.8% / 7.2% / 6.2% | 0.579 | 0.90 |
| E3a w_gp = 0 | 2000 | 94.5% | 0.914 | 0.577 | 4.4% / 6.8% / 10.5% | 0.683 | 0.95 |
| E3a w_gp = 0 | 2400 | 94.9% | 0.922 | 0.711 | 3.2% / 6.6% / 4.3% | 0.702 | 0.94 |
| E3b MimicKit (partial) | 1000 | 93.8% | 0.777 | 0.450 | 4.2% / 3.2% / 3.6% | 0.396 | 0.62 |
| E3b MimicKit (partial) | 2000 | 96.9% | 0.901 | 0.476 | 2.8% / 3.1% / 3.4% | 0.497 | 0.72 |
| E3b MimicKit (partial) | 2400 | 97.7% | 0.938 | 0.976 | 2.7% / 3.1% / 5.0% | 0.554 | 0.65 |
| E3c no replay | 1000 | 89.5% | 0.804 | 0.169 | 5.8% / 7.2% / 4.9% | 0.434 | 0.71 |
| E3c no replay | 2000 | 95.3% | 0.901 | 0.062 | 1.9% / 6.1% / 9.2% | 0.452 | 0.74 |
| E3c no replay | 2400 | 96.1% | 0.909 | 0.046 | 1.1% / 6.1% / 5.9% | 0.419 | 0.73 |

**Verdicts** (one seed each; D accuracy = fraction of deterministic-policy transitions that the run's own discriminator classifies as policy; lower = the motion looks more like the data):

- **E3a, no gradient penalty: paper claim reproduced for motion quality, not for task return.** D overpowers the policy: its loss falls to 0.015, the data-gradient norm grows 20× (0.98 vs. 0.048), the style reward collapses from ~0.24 to 0.03, and D recognizes 58–73% of the deterministic policy's transitions (E2-r1: 3–14%). The motion is jerkier (joint-velocity smoothness 0.70 vs. 0.52 at 2400) with larger, flailing arm motion (0.94 vs. 0.68 rad), and the speed-dependent flight pattern disappears at 2400. Task return is slightly *higher* (0.922 vs. 0.889) because, with the style reward near zero, the policy effectively optimizes the task alone. The paper reports unstable training and worse motion; here training stays stable in task terms but the style objective is lost.
- **E3b, MimicKit variant (partial, no 10-step history): better robustness and return, weaker style and no gait transition.** Highest survival (97.7%) and return (0.938) at 2400, but the task reward oscillates with a short period during training, D accuracy rises to 0.98 at 2400 (its BCE discriminator separates policy from data), and the flight fraction is flat across speed bins (3–5%), so the walk-to-run trend of E2 is not reproduced. Its D accuracy is not strictly comparable with the LSGAN runs (different loss), but within the run it shows D winning.
- **E3c, no replay buffer: no measurable effect at our scale; paper claim not reproduced.** All metrics match E2-r1 within run-to-run noise (return 0.909 vs. 0.889, D accuracy 0.05 vs. 0.03, same flight trend). Probable reason: each iteration provides ~131k policy transitions from 4096 parallel environments, so D already sees a broad sample of the current policy, whereas the paper's 4096-sample CPU batches made overfitting to the latest batch much easier.


## E4: AMP vs. Hand-Tuned g1_mjlab Round 17

![E4 side by side](figures/e4_side_by_side.png)

64 episodes of 10 s per speed, walking straight; metrics after a 2 s warm-up.

| Metric | 0.5 m/s AMP | 0.5 m/s g1_mjlab | 1.0 m/s AMP | 1.0 m/s g1_mjlab |
|--------|-------------|------------------|-------------|------------------|
| Velocity-tracking error (m/s) | 0.229 | **0.033** | 0.257 | **0.077** |
| Forward-speed ratio | 1.02 | 0.97 | 0.81 | 0.96 |
| Survival over 10 s | 98.4% | 100% | 87.5% | 100% |
| Smoothness, all 29 joints (mean abs Δq̇) | 0.240 | **0.143** | 0.287 | 0.270 |
| Smoothness, 12 leg joints | 0.364 | **0.315** | **0.435** | 0.582 |
| Upper-body amplitude (rad) | **0.55** | 0.019 | **0.54** | 0.030 |

The setups differ: g1_mjlab round 17 actuates 12 leg joints (waist and arms PD-held), uses a gait phase clock and a hand-shaped velocity reward with domain randomization; AMP actuates all 29 joints with no phase clock and gets half its reward from style. The hand-tuned controller tracks velocity 3–7× more precisely and never falls at these speeds; AMP gives human-like arm swing and smoother legs at 1.0 m/s, but tracks speed less precisely (partly the natural lateral COM sway of a human gait) and survives 87.5% at 1.0 m/s.

---

# AMP 复现结果（E1–E4）

在 mjlab 中用 Unitree G1 按论文复现 AMP 的结果。每次运行的细节（包括启动前登记的全部配置）见 `../training_log.md`；与论文的所有偏离见 `deviations.md`；原理见 `theory.md`。

所有评估都是确定性的（策略均值动作）10 秒 episode，从随机的参考动作状态开始（RSI）。硬件：一张 RTX A4000（16 GB），部分时间与另一个项目共用。

## 总结

| 实验 | 要回答的问题 | 结论 |
|------|--------------|------|
| E1 单片段模仿 | 只靠判别器能否学会片段的风格？ | **部分通过**：学会了风格，判别器在策略上没有塌缩；**3 个种子**的最终 10 秒生存比例为 **54.0 ± 18.4%**，每个种子在不同 checkpoint 之间都有振荡；学习率衰减（E1-r4）达到 80.5%，但没有消除振荡 |
| E2 Target Heading | 任务 + 风格：性能能否达到论文水平，步态是否随速度变化？ | **通过**：**3 个种子**的归一化任务回报为 **0.900 ± 0.012**，论文为 0.90 ± 0.01；每个种子的腾空比例都随目标速度上升 |
| E3 消融 | 梯度惩罚、MimicKit 变体、回放池 | 去掉梯度惩罚：风格塌缩（论文关于动作质量的结论得到复现）；MimicKit 变体：回报更高，但步态不随速度切换；去掉回放池：在 GPU 规模下没有可测量的影响 |
| E4 对比手调的 g1_mjlab | 与手工设计的速度 reward 相比，AMP 带来了什么？ | 自然的全身动作（手臂摆动），代价是跟踪精度和部分稳定性 |

## E1：单片段模仿

片段 `walk1_subject5`（261 秒），只有风格 reward（`w_G = 0`），γ = 0.95。

![E1 曲线](figures/e1_curves.png)

| 运行 | 改动 | 结果 |
|------|------|------|
| E1-r1 | 论文设置，PPO 裁剪 0.02，σ = 0.05 用 mjlab 的动作单位 | 策略停在初始化状态（200 轮后输出层权重没有变化）；0.8 秒后摔倒 |
| E1-r2 | 裁剪改为 0.2 | 策略动得很慢，400 轮后 episode 长度仍未上涨 |
| E1-r3 | 再改用 MimicKit 的动作参数化（σ = 0.05 对应约 0.16 rad，而不是约 0.022 rad） | 学起来了：最多 73% 的 10 秒 episode 没有摔倒 |

E1-r3 的评估（每个 checkpoint 256 个 episode）：

| Checkpoint | 800 | 1200 | 1600 | 2000 | 2400 | 2800 | 3000 | 3200 | 3400 | 3600 |
|------------|-----|------|------|------|------|------|------|------|------|------|
| 10 秒生存比例 | 61.7% | 69.9% | 39.1% | 27.3% | 73.0% | 53.5% | 29.7% | 55.5% | 57.8% | **72.7%** |
| 平均 episode（秒） | 7.32 | 7.99 | 6.59 | 5.78 | 8.09 | 7.54 | 5.97 | 7.35 | 7.73 | **8.43** |

- 在确定性 rollout 上，判别器把约 99% 的策略转移打出了像数据的分数（对策略样本的准确率 0.007 到 0.02）：策略的动作与片段很接近。
- 单个不自动重置的 20 秒 episode（`results/e1_r3/play_model_3600_single.mp4`）中，机器人直立行走了 17.4 秒。
- 待解决的问题：生存比例振荡。可能的原因：判别器在*带噪声的*训练转移上占优（由于 σ = 0.05 的探索噪声，训练准确率约为 1.0；风格 reward 从 0.43 缓慢降到 0.17），以及学习率恒定。

### 稳定性补充实验：学习率衰减与多种子

**E1-r4** = E1-r3 只改一处：三个学习率在 3600 轮内线性衰减到 0.1 倍。

| Checkpoint | 1600 | 2000 | 2400 | 2800 | 3200 | 3600 |
|------------|------|------|------|------|------|------|
| E1-r3，恒定学习率（种子 0） | 39.1% | 27.3% | 73.0% | 53.5% | 55.5% | 72.7% |
| E1-r4，学习率衰减到 0.1 倍（种子 0） | 67.2% | 55.5% | 9.8% | 55.9% | 69.1% | 80.5% |

E1-r4 的最终值更高（80.5% 对 72.7%），并且当步长降到约 0.4 倍以下后，最后三个 checkpoint 单调上升；但第 2400 轮跌到 9.8%，使它的离散程度大于 E1-r3，因此没有达到启动前登记的稳定性标准。所以另外两个种子使用 E1-r3 的设置：

| 种子 | 第 2400 轮生存比例 | 第 3200 轮生存比例 | 第 3600 轮生存比例（最终） | 第 3600 轮平均 episode（秒） | 第 3600 轮判别器对策略样本的准确率 |
|------|----------------|----------------|------------------------|------------------------|----------------------|
| 0 (`e1_r3`) | 73.0% | 55.5% | **72.7%** | 8.43 | 0.007 |
| 2 (`e1_s2`) | 67.6% | 22.7% | **53.5%** | 7.45 | 0.011 |
| 3 (`e1_s3`) | 20.7% | 58.6% | **35.9%** | 6.55 | 0.020 |
| **均值 ± 标准差** | | | **54.0 ± 18.4%** | 7.48 ± 0.94 | |

每个种子都出现了振荡，说明这是该设置本身的特性。所有种子中判别器在确定性策略上都没有塌缩。可能的原因仍是判别器在带噪声的训练转移上占优；尚未尝试的修正包括像 MimicKit 那样用当前 rollout 的样本训练判别器，或者更长、更低的最终学习率阶段。

## E2：Target Heading

16 段走和跑的片段（64 分钟），`w_G = w_S = 0.5`，γ = 0.99，v* ∈ [0.5, 2.0] m/s，算法与 E1-r3 相同。

![E2 曲线](figures/e2_curves.png)

| | 本复现（`model_4000`，512 个 episode） | 论文表 1（Humanoid，Locomotion 数据集） |
|---|---|---|
| 归一化任务回报 | **0.918**（1 个种子） | **0.90 ± 0.01**（3 个种子 × 32 个 episode） |
| 10 秒生存比例 | 94.7% | — |
| 速度跟踪误差 | 0.40 m/s | — |

### 三个种子（第 2400 轮）

论文表 1 报告的是 3 个种子的均值 ± 标准差。我们又用与 E2-r1 完全相同的设置跑了两次（种子 2 和 3），在第 2400 轮用 256 个确定性 episode 对比；标准差为样本标准差（n − 1）。

| 种子 | 归一化任务回报 | 生存比例 | 判别器在确定性策略上的准确率 | 腾空比例（0.5–1.0 / 1.0–1.5 / 1.5–2.0 m/s） | 步频（Hz） |
|------|---------------|----------|---------------------------|-------------------------------------------|-----------|
| 0 (`e2_r1`) | 0.889 | 93.4% | 0.032 | 3.1% / 6.9% / 8.6% | 1.15 / 1.11 / 1.38 |
| 2 (`e2_s2`) | 0.897 | 93.8% | 0.050 | 4.6% / 6.4% / 10.5% | 1.10 / 1.06 / 1.39 |
| 3 (`e2_s3`) | 0.913 | 94.9% | 0.239 | 3.7% / 6.0% / 6.1% | 1.22 / 1.13 / 1.21 |
| **均值 ± 标准差** | **0.900 ± 0.012** | 94.0 ± 0.8% | 0.107 ± 0.115 | 3.8 ± 0.8 / 6.5 ± 0.4 / 8.4 ± 2.2 % | 1.15 ± 0.06 / 1.10 ± 0.03 / 1.33 ± 0.10 |

| | 本复现（3 个种子） | 论文表 1（3 个种子） |
|---|---|---|
| 归一化任务回报 | **0.900 ± 0.012** | **0.90 ± 0.01** |

从走到跑的趋势在每个种子中都成立：腾空比例从最低速档到最高速档严格上升。步频在三个种子中有两个是最高档最高。更长的 E2-r1 运行在第 4000 轮达到了 0.918（单个种子）。

按目标速度分档（脚部接触经过去抖，最短相位 60 毫秒）：

![E2 步态](figures/e2_gait.png)

| Checkpoint | 各档回报 | 步频（Hz） | 腾空比例 |
|------------|----------|-----------|----------|
| 1400 | 0.907 / 0.862 / 0.835 | 1.14 / 1.21 / 1.48 | 5.1% / 7.3% / 17.6% |
| 4000 | 0.924 / 0.903 / 0.923 | 1.13 / 1.10 / 1.32 | 4.0% / 5.3% / 8.1% |

- 在 G1 能达到的速度范围内，论文的定性结论成立：每个 checkpoint 的腾空比例都随目标速度上升，最高档的步频也最高，而且不需要显式选择片段。最明显的走到跑切换出现在第 1400 轮；之后的 checkpoint 为了更高的任务回报减少了一部分腾空。
- 论文中的角色约 1 m/s 时走、约 2.5 m/s 时慢跑、接近 4.5 m/s 时快跑。我们的 v* 上限只有 2.0 m/s（受 G1 和数据限制），正好处在人类从走到跑的切换点附近，所以出现部分切换是预期的结果。
- 与 E1 不同，E2 没有振荡（从第 1400 轮起每个 checkpoint 的生存比例都在 93% 到 95% 之间）。
- 视频：`results/e2_r1/play_model_4000_v0.6.mp4`（走路，手臂下垂）和 `play_model_4000_v1.9.mp4`（身体前倾、手臂摆动、大步前进）。

## E3：消融

三次运行都与 E2-r1 完全相同，各只改一处，跑 2500 轮，在相同迭代次数下对比（每个 checkpoint 256 个确定性 episode）。

![E3 曲线](figures/e3_curves.png)

| 运行 | 迭代 | 生存比例 | 归一化任务回报 | 判别器在确定性策略上的准确率 | 各速度档腾空比例 | 关节速度平滑度 | 上半身幅度（rad） |
|------|------|----------|---------------|---------------------------|----------------|---------------|------------------|
| E2-r1（论文设置） | 1000 | 86.7% | 0.805 | 0.068 | 5.0% / 6.3% / 4.9% | 0.453 | 0.63 |
| E2-r1（论文设置） | 2000 | 93.0% | 0.891 | 0.139 | 4.3% / 6.8% / 7.2% | 0.453 | 0.74 |
| E2-r1（论文设置） | 2400 | 93.4% | 0.889 | 0.032 | 3.1% / 6.9% / 8.6% | 0.517 | 0.68 |
| E3a w_gp = 0 | 1000 | 92.6% | 0.881 | 0.727 | 3.8% / 7.2% / 6.2% | 0.579 | 0.90 |
| E3a w_gp = 0 | 2000 | 94.5% | 0.914 | 0.577 | 4.4% / 6.8% / 10.5% | 0.683 | 0.95 |
| E3a w_gp = 0 | 2400 | 94.9% | 0.922 | 0.711 | 3.2% / 6.6% / 4.3% | 0.702 | 0.94 |
| E3b MimicKit（部分） | 1000 | 93.8% | 0.777 | 0.450 | 4.2% / 3.2% / 3.6% | 0.396 | 0.62 |
| E3b MimicKit（部分） | 2000 | 96.9% | 0.901 | 0.476 | 2.8% / 3.1% / 3.4% | 0.497 | 0.72 |
| E3b MimicKit（部分） | 2400 | 97.7% | 0.938 | 0.976 | 2.7% / 3.1% / 5.0% | 0.554 | 0.65 |
| E3c 无回放池 | 1000 | 89.5% | 0.804 | 0.169 | 5.8% / 7.2% / 4.9% | 0.434 | 0.71 |
| E3c 无回放池 | 2000 | 95.3% | 0.901 | 0.062 | 1.9% / 6.1% / 9.2% | 0.452 | 0.74 |
| E3c 无回放池 | 2400 | 96.1% | 0.909 | 0.046 | 1.1% / 6.1% / 5.9% | 0.419 | 0.73 |

**结论**（每组 1 个种子；判别器准确率 = 本次运行自己的判别器把确定性策略的转移判为“策略”的比例；越低说明动作越像数据）：

- **E3a，不加梯度惩罚：论文关于动作质量的结论得到复现，但任务回报没有变差。** 判别器压过了策略：损失降到 0.015，在数据上的梯度范数增大约 20 倍（0.98 对 0.048），风格 reward 从约 0.24 塌缩到 0.03，判别器能识别出 58% 到 73% 的确定性策略转移（E2-r1 为 3% 到 14%）。动作更不平滑（第 2400 轮关节速度平滑度 0.70 对 0.52），手臂动作幅度更大、像在乱甩（0.94 对 0.68 rad），第 2400 轮时腾空比例随速度变化的规律也消失了。任务回报反而略*高*（0.922 对 0.889），因为风格 reward 接近零后，策略实际上只在优化任务。论文报告的是训练不稳定、动作变差；在我们这里，从任务角度看训练仍然稳定，但风格目标丢失了。
- **E3b，MimicKit 变体（部分实现，没有 10 步历史）：稳定性和回报更好，但风格更弱，步态不再随速度切换。** 第 2400 轮的生存比例（97.7%）和回报（0.938）最高，但训练中任务 reward 有短周期的振荡，第 2400 轮判别器准确率升到 0.98（它的 BCE 判别器能把策略和数据分开），腾空比例在三个速度档之间基本持平（3% 到 5%），E2 中从走到跑的趋势没有复现。它的判别器准确率与 LSGAN 的运行不能严格比较（损失函数不同），但在本次运行内部说明判别器占了上风。
- **E3c，不用回放池：在我们的规模下没有可测量的影响；论文结论没有复现。** 所有指标都和 E2-r1 在运行间噪声范围内一致（回报 0.909 对 0.889，判别器准确率 0.05 对 0.03，腾空比例趋势相同）。可能的原因：每轮有约 13.1 万条来自 4096 个并行环境的策略转移，判别器本来就能看到当前策略的大量样本；而论文在 CPU 上每轮只有 4096 个样本，更容易过拟合最新一批数据。


## E4：AMP 对比手调的 g1_mjlab 第 17 轮

![E4 并排对比](figures/e4_side_by_side.png)

每个速度 64 个 10 秒 episode，直线行走；指标只统计 2 秒预热之后的部分。

| 指标 | 0.5 m/s AMP | 0.5 m/s g1_mjlab | 1.0 m/s AMP | 1.0 m/s g1_mjlab |
|------|-------------|------------------|-------------|------------------|
| 速度跟踪误差（m/s） | 0.229 | **0.033** | 0.257 | **0.077** |
| 前进速度比 | 1.02 | 0.97 | 0.81 | 0.96 |
| 10 秒生存比例 | 98.4% | 100% | 87.5% | 100% |
| 平滑度，全部 29 个关节（平均 abs Δq̇） | 0.240 | **0.143** | 0.287 | 0.270 |
| 平滑度，12 个腿部关节 | 0.364 | **0.315** | **0.435** | 0.582 |
| 上半身幅度（rad） | **0.55** | 0.019 | **0.54** | 0.030 |

两边的设置不同：g1_mjlab 第 17 轮只驱动 12 个腿部关节（腰和手臂用 PD 锁住），使用步态相位时钟和手工设计的速度 reward，并加了域随机化；AMP 驱动全部 29 个关节，没有相位时钟，一半的 reward 来自风格。手调的控制器跟踪速度的精度高 3 到 7 倍，在这些速度下从不摔倒；AMP 有像人一样的手臂摆动，在 1.0 m/s 时腿部动作更平滑，但速度跟踪不够精确（部分来自人类步态中质心的自然左右摆动），在 1.0 m/s 时生存比例为 87.5%。
