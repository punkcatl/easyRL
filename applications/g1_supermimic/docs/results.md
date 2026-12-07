# SuperMimic Reproduction Results (S1–S8)

Unitree G1 in mjlab 1.4.0 on one RTX A4000 (16 GB), mostly shared with other jobs. Paper numbers are from an H100. Scale and other differences: [deviations.md](deviations.md). Raw logs and per-run tables: `../training_log.md`. Figures: `python -m g1_supermimic.scripts.plot_curves`.

## Summary

| ID | Experiment | Result | Paper |
|----|------------|--------|-------|
| S1 | World-model fit on zero-action data (40 clips) | held-out 8-step error 8.39 → 0.033 in 1500 updates | 0.007–0.011 (on trained-policy data) |
| S2 | Single clip `walk1_subject1` (261 s) | **pass**: tracked to the end; deterministic normalized return 0.886, 16/16 starts | — |
| S2 seeds | 3 seeds | 0.82 at 1,645 ± 58 update rounds; deterministic 0.867 ± 0.007, all 16/16 starts | — |
| S3 | SuperMimic, 40 LAFAN1 clips | **0.82 at 15.0 h** (≈ 13.3k update rounds); final 0.882, 40/40 clips at 32.9 h | 0.82 within 1.2 h |
| S4 | PPO-Sim, 40 clips, same 10 h | 0.365 best (18/40 clips) | 0.60 after 18 h |
| S5-lite | Horizon × critic, single clip | no critic: H ≤ 16 fails; critic H16 trains; critic-free H32 fastest (single seed) | no critic: H ≤ 16 fails; critic H32 fastest |
| S6 | Throughput (idle GPU) | WM dynamics 6–10× MuJoCo-Warp physics at 2k–8k | > 10× at 2k–16k |
| S7 | Official-code reference run (fork C) | official 0.82 at 8,000 update rounds vs. ours 13,306 (≈ 1.7×) | — |
| S8 | Official `rep_state` actor observation, single clip | 0.82 at 1,198 rounds vs. 1,645 ± 58 (1.37× faster): explains ≈ 60% of the S7 gap | — |

## S1: World-Model Fit

2048 envs on the 40 clips with zero action plus `N(0, 0.1²)`; 300 collected steps for training, 60 held out; world model 3×2048, 10 × 2048 windows per update, TF32.

| Update | 0 | 100 | 200 | 300 | 500 | 700 | 1000 | 1200 | 1500 |
|--------|---|-----|-----|-----|-----|-----|------|------|------|
| Train Loss/state | – | 0.132 | 0.063 | 0.044 | 0.031 | 0.018 | 0.014 | 0.013 | 0.012 |
| Held-out 8-step error | 8.394 | 0.141 | 0.072 | 0.068 | 0.049 | 0.036 | 0.032 | 0.038 | 0.033 |

The held-out error plateaus because only 300 steps of mostly falling data were collected. On the policy's own data during training the error goes much lower (S2: 0.0036; S3: 0.0066).

## S2: Single Clip

![S2 curves](figures/s2_curves.png)

5 h, 21,699 iterations, 4,318 update rounds. Deterministic evaluation (friction 1.0, no randomization or noise):

| Checkpoint | Frame-0 episode | Norm. return (frame 0 / mean of 16 starts) | Starts reaching end | Body pos err | Body rot err |
|-----------|-----------------|------|------|------|------|
| 10k iterations | reached end | 0.865 / 0.871 | 16/16 | 0.033 m | 0.140 rad |
| 21.7k (final) | reached end | 0.886 / 0.903 | 16/16 | 0.025 m | 0.086 rad |

Imagined and simulator rewards track each other (strict gap 0.01–0.05 per step out of 5.0); the world-model loss on policy data falls to 0.0036.

### S2 seeds

Same config, seeds 0 (S2-r1), 1 and 2, compared at the same ≈ 3 h / 10k-iteration budget (S2-r1 at its 10k checkpoint):

| | seed 0 | seed 1 | seed 2 | mean ± std |
|---|---|---|---|---|
| Update rounds to 0.82 training return | 1,578 | 1,678 | 1,678 | **1,645 ± 58** |
| Iterations to 0.82 | 7,900 | 8,400 | 8,400 | 8,233 ± 289 |
| Wall clock to 0.82 (h; contention differs) | 1.89 | 2.62 | 2.33 | 2.28 ± 0.37 |
| Deterministic normalized return, frame 0 | 0.865 | 0.874 | 0.861 | **0.867 ± 0.007** |
| Deterministic, mean of 16 starts | 0.871 | 0.875 | 0.863 | 0.870 ± 0.006 |

All three seeds track the whole clip from frame 0 and from all 16 starts; the run-to-run spread is small.

## S3 vs. S4: The LAFAN1 Comparison (Figure 4a)

![S3 vs S4](figures/s3_vs_s4.png)

Both on 40 clips, launched together with a 10 h budget and the same GPU contention.

| Wall clock (h) | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|----|----|----|----|----|----|----|----|----|----|----|
| SuperMimic normalized return | 0.255 | 0.482 | 0.500 | 0.573 | 0.558 | 0.702 | 0.681 | 0.715 | 0.744 | 0.734 |
| SuperMimic clips reaching end | 11 | 26 | 23 | 25 | 25 | 34 | 34 | 34 | 37 | 36 |
| PPO-Sim normalized return | 0.000 | 0.006 | 0.009 | 0.016 | 0.157 | 0.240 | 0.269 | 0.351 | 0.365 | 0.334 |
| PPO-Sim clips reaching end | 0 | 0 | 0 | 0 | 1 | 7 | 11 | 16 | 18 | 14 |

SuperMimic reaches PPO-Sim's 10 h level within 1–2 h, reproducing the paper's ordering. PPO-Sim used 2048 envs (paper: 8192) and ran about 2.7× more simulator steps than SuperMimic; its adaptive learning rate sat at the 1e-5 floor from hour 2 (S4-r2 below probes this).

## S3 Continued to 32.9 h

![S3 full](figures/s3_full.png)

| Cumulative wall clock (h) | 10 | 12 | 14 | **15** | 18 | 20 | 24 | 28 | 32.9 |
|---|---|---|---|---|---|---|---|---|---|
| Update rounds (≈) | 6.6k | 9.3k | 12.0k | **13.3k** | 17.5k | 20.1k | 25.4k | 30.9k | 37.8k |
| Normalized return | 0.734 | 0.775 | 0.798 | **0.823** | 0.843 | 0.846 | 0.858 | 0.860 | 0.882 |
| Clips reaching end | 36 | 37 | 38 | **40** | 40 | 40 | 40 | 40 | 40 |

0.82 is first reached at 15.0 h (iteration 66.5k, ≈ 13.3k update rounds), versus 1.2 h on an H100 with 4× the imagined rollouts per update. Final: 0.882, no failed clips, body position error 0.032 m; world-model loss on policy data 0.0066 (paper's band 0.007–0.011); strict gap 0.01–0.03 per step, final-state error after 32 steps 0.10–0.14.

## S5-lite: Horizon and Critic (Figure 4b/c)

![S5 bars](figures/s5_bars.png)

Single clip, 2 h each, one seed (scaled down from the paper's 40 clips).

| Run | Final training norm. return | Reached 0.82 (iteration / h) | Deterministic frame-0 episode |
|-----|-----|-----|-----|
| H32 critic | 0.840 | 8,400 / 1.72 | reached end, 0.887 |
| H16 critic | 0.824 | 8,900 / 1.80 | reached end, 0.833 |
| H8 critic | 0.649 | not reached | reached end, 0.695 |
| H32 no critic | 0.859 | 7,200 / 1.25 | reached end, 0.891 |
| H16 no critic | 0.153 | not reached | fell after 465 steps |
| H8 no critic | 0.095 | not reached | fell after 80 steps |

Reproduced: without the critic H ≤ 16 fails, and the critic lets H = 16 train. Not reproduced: critic H = 32 was not the fastest (critic-free H = 32 was 15% faster in iterations, within single-seed noise; this nominal-tracking test does not exercise recovery, where the paper places the critic's benefit).

## S6: Throughput (Figure 5a)

![S6 throughput](figures/s6_throughput.png)

Idle GPU, TF32, steps per second of one 50 Hz control step:

| Batch | MuJoCo-Warp physics | mjlab `env.step` | WM dynamics (compile) | Imagination step (compile) | WM / physics |
|------:|------:|------:|------:|------:|------:|
| 512 | 60k | 11.6k | 187k | 24k | 3.1× |
| 2048 | 110k | 34.5k | 701k | 111k | 6.4× |
| 4096 | 117k | 47.9k | 1.08M | 226k | 9.2× |
| 8192 | 120k | 60.8k | 1.16M | 284k | 9.6× |

Per update at the A4000 config: world model 1.37 s (eager) / 1.54 s (compile); policy (1024 rollouts, H = 32) 3.39 s / 2.60 s.

## S4-r2: Re-Tuned PPO-Sim (NON-PAPER)

**S4-r2 (non-paper, lr floor 1e-4), stopped early at ~4 h by user decision to free the GPU.** One change from S4-r1: the adaptive-KL learning-rate floor raised from 1e-5 to 1e-4 (in S4-r1 the learning rate reached the 1e-5 floor within 2 h). Compared with S4-r1 at matched hours only (deterministic, 40 clips):

| Wall clock (h) | 1 | 2 | 3 | 4 |
|----|----|----|----|----|
| S4-r1 (BeyondMimic) normalized return | 0.000 | 0.006 | 0.009 | 0.016 |
| S4-r2 (lr floor 1e-4) normalized return | 0.004 | 0.004 | 0.291 | 0.310 |
| S4-r1 / S4-r2 clips reaching end | 0 / 0 | 0 / 0 | 0 / 14 | 0 / 16 |
| SuperMimic (S3) at the same hour | 0.255 | 0.482 | 0.500 | 0.573 |

The learning-rate floor held S4-r1 back early: S4-r2 reaches at 4 h what S4-r1 reached at 8–9 h (0.35–0.37). It stays well below SuperMimic at every matched hour, so the paper's ordering holds with the better-tuned baseline too. The learning rate again sat at its (new) floor from the first hour.

## S7 vs. Ours: Official Code at Matched Settings

Fork C ran the official code at our A4000 config on the same 40 clips; details in [s7_official_reference.md](s7_official_reference.md). On the contention-independent axis (update rounds), the official code reaches 0.82 at **8,000 rounds** versus our **13,306 rounds** (≈ 1.7× slower per round for ours); both curves have the same shape and fail on the same clip families early on. S8 below tests the prime suspect, the actor observation.

## S8: Does the Actor Observation Explain the S7 Gap?

Single clip (S2 setting), 3 h, ONE change: the actor observation switched to the official default, `rep_state` (the noise-free world-model state ŝ, including root height and linear velocity) with history 1, instead of the paper's noisy proprioception with 10 frames.

| | Paper observation (3 seeds) | Official `rep_state` (S8) |
|---|---|---|
| Update rounds to 0.82 | 1,645 ± 58 (range 1,578–1,678) | **1,198** |
| Iterations to 0.82 | 8,233 ± 289 | 6,000 |
| Training return at ≤ 9.8k iterations | 0.851 ± 0.004 | 0.897 |
| Deterministic, frame 0 / 16 starts | 0.867 / 0.870 | 0.908 / 0.906 |

**Conclusion: the observation choice explains most, but not all, of the gap.** It makes learning 1,645 / 1,198 ≈ 1.37× faster per update round, far outside the seed spread. The S7 gap is 13,306 / 8,000 ≈ 1.66×, so the observation accounts for about ln 1.37 / ln 1.66 ≈ 60% of it; the remaining ≈ 1.2× is attributed to the other paper-vs-code differences we followed the paper on (Adam vs. Muon, k = 8 summed vs. 7 averaged WM steps, fp32/TF32 vs. bf16, 1 s per-clip vs. 0.2 s global reset bins, keep-share rule). Caveats: one S8 seed and a single clip, versus 40 clips in S7. The `rep_state` observation is privileged (noise-free root height and velocity are not available to a real robot's proprioception), so we keep the paper's observation as our default.

---

# SuperMimic 复现结果（S1–S8）

在 mjlab 1.4.0 中用 Unitree G1，在一张 RTX A4000（16 GB）上运行，GPU 大部分时间与其他任务共用。论文数值来自 H100。规模和其他差异见 [deviations.md](deviations.md)。原始日志和每个运行的表格：`../training_log.md`。图表：`python -m g1_supermimic.scripts.plot_curves`。

## 总结

| 编号 | 实验 | 结果 | 论文 |
|------|------|------|------|
| S1 | 在零动作数据上拟合世界模型（40 段） | 1500 次更新内留出 8 步误差从 8.39 降到 0.033 | 0.007–0.011（在训练后策略的数据上） |
| S2 | 单片段 `walk1_subject1`（261 秒） | **通过**：跟踪到末尾；确定性归一化回报 0.886，16/16 个起点 | — |
| S2 多种子 | 3 个种子 | 1,645 ± 58 轮更新达到 0.82；确定性评估 0.867 ± 0.007，16 个起点全部到达末尾 | — |
| S3 | SuperMimic，40 段 LAFAN1 | **15.0 小时达到 0.82**（约 1.33 万轮更新）；32.9 小时时最终 0.882，40/40 段 | 1.2 小时内达到 0.82 |
| S4 | PPO-Sim，40 段，同样 10 小时 | 最好 0.365（18/40 段） | 18 小时后 0.60 |
| S5-lite | 时域 × critic，单片段 | 不带 critic：H ≤ 16 失败；带 critic 的 H16 能训练；不带 critic 的 H32 最快（单种子） | 不带 critic：H ≤ 16 失败；带 critic 的 H32 最快 |
| S6 | 吞吐量（GPU 空闲） | 2k–8k 批量下世界模型动力学是 MuJoCo-Warp 物理的 6–10 倍 | 2k–16k 时快 10 倍以上 |
| S7 | 官方代码对照运行（fork C） | 官方 8,000 轮更新达到 0.82，我们 13,306 轮（约 1.7 倍） | — |
| S8 | 官方 `rep_state` actor 观测，单片段 | 1,198 轮达到 0.82，对比 1,645 ± 58 轮（快 1.37 倍）：约解释 S7 差距的 60% | — |

## S1：世界模型拟合

40 段片段上 2048 个环境，零动作加 `N(0, 0.1²)` 噪声；采集 300 步用于训练，60 步作为留出数据；世界模型 3×2048，每次更新 10 × 2048 个窗口，TF32。

| 更新次数 | 0 | 100 | 200 | 300 | 500 | 700 | 1000 | 1200 | 1500 |
|----------|---|-----|-----|-----|-----|-----|------|------|------|
| 训练 Loss/state | – | 0.132 | 0.063 | 0.044 | 0.031 | 0.018 | 0.014 | 0.013 | 0.012 |
| 留出数据 8 步误差 | 8.394 | 0.141 | 0.072 | 0.068 | 0.049 | 0.036 | 0.032 | 0.038 | 0.033 |

留出误差停在平台上，因为只采集了 300 步、且大多是摔倒的数据。训练时在策略自身数据上，误差要低得多（S2：0.0036；S3：0.0066）。

## S2：单片段

![S2 曲线](figures/s2_curves.png)

5 小时，21,699 次迭代，4,318 轮更新。确定性评估（摩擦 1.0，无随机化、无噪声）：

| 检查点 | 从第一帧开始的 episode | 归一化回报（第一帧 / 16 个起点平均） | 到达末尾的起点数 | 连杆位置误差 | 连杆朝向误差 |
|--------|------------------------|------|------|------|------|
| 1 万次迭代 | 到达末尾 | 0.865 / 0.871 | 16/16 | 0.033 m | 0.140 rad |
| 2.17 万次（最终） | 到达末尾 | 0.886 / 0.903 | 16/16 | 0.025 m | 0.086 rad |

想象推演和仿真的 reward 保持同步（严格差距每步 0.01–0.05，满分 5.0）；世界模型在策略数据上的损失降到 0.0036。

### S2 多种子

配置相同，种子 0（S2-r1）、1 和 2，在相同的约 3 小时 / 1 万次迭代预算下比较（S2-r1 取其 1 万次迭代的检查点）：

| | 种子 0 | 种子 1 | 种子 2 | 均值 ± 标准差 |
|---|---|---|---|---|
| 达到训练回报 0.82 的更新轮数 | 1,578 | 1,678 | 1,678 | **1,645 ± 58** |
| 达到 0.82 的迭代次数 | 7,900 | 8,400 | 8,400 | 8,233 ± 289 |
| 达到 0.82 的墙钟时间（小时；GPU 竞争各不相同） | 1.89 | 2.62 | 2.33 | 2.28 ± 0.37 |
| 确定性归一化回报，第一帧 | 0.865 | 0.874 | 0.861 | **0.867 ± 0.007** |
| 确定性评估，16 个起点平均 | 0.871 | 0.875 | 0.863 | 0.870 ± 0.006 |

三个种子都能从第一帧、以及从全部 16 个起点跟踪完整个片段；不同运行之间的差异很小。

## S3 与 S4：LAFAN1 对照实验（图 4a）

![S3 与 S4](figures/s3_vs_s4.png)

两者都在 40 段片段上训练，同时启动，预算 10 小时，面对相同的 GPU 竞争。

| 墙钟时间（小时） | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|----|----|----|----|----|----|----|----|----|----|----|
| SuperMimic 归一化回报 | 0.255 | 0.482 | 0.500 | 0.573 | 0.558 | 0.702 | 0.681 | 0.715 | 0.744 | 0.734 |
| SuperMimic 到达末尾的片段数 | 11 | 26 | 23 | 25 | 25 | 34 | 34 | 34 | 37 | 36 |
| PPO-Sim 归一化回报 | 0.000 | 0.006 | 0.009 | 0.016 | 0.157 | 0.240 | 0.269 | 0.351 | 0.365 | 0.334 |
| PPO-Sim 到达末尾的片段数 | 0 | 0 | 0 | 0 | 1 | 7 | 11 | 16 | 18 | 14 |

SuperMimic 在 1–2 小时内就达到 PPO-Sim 10 小时的水平，复现了论文中的先后关系。PPO-Sim 使用 2048 个环境（论文为 8192），仿真步数约为 SuperMimic 的 2.7 倍；它的自适应学习率从第 2 小时起一直停在下限 1e-5（下文的 S4-r2 专门考察这一点）。

## S3 继续训练到 32.9 小时

![S3 完整曲线](figures/s3_full.png)

| 累计墙钟时间（小时） | 10 | 12 | 14 | **15** | 18 | 20 | 24 | 28 | 32.9 |
|---|---|---|---|---|---|---|---|---|---|
| 更新轮数（约） | 6.6k | 9.3k | 12.0k | **13.3k** | 17.5k | 20.1k | 25.4k | 30.9k | 37.8k |
| 归一化回报 | 0.734 | 0.775 | 0.798 | **0.823** | 0.843 | 0.846 | 0.858 | 0.860 | 0.882 |
| 到达末尾的片段数 | 36 | 37 | 38 | **40** | 40 | 40 | 40 | 40 | 40 |

在 15.0 小时（第 6.65 万次迭代，约 1.33 万轮更新）首次达到 0.82；论文在 H100 上用 4 倍的每次更新想象轨迹数，只需 1.2 小时。最终：0.882，没有失败的片段，连杆位置误差 0.032 m；世界模型在策略数据上的损失 0.0066（论文区间 0.007–0.011）；严格差距每步 0.01–0.03，32 步后最终状态误差 0.10–0.14。

## S5-lite：时域与 critic（图 4b/c）

![S5 柱状图](figures/s5_bars.png)

单片段，每个运行 2 小时，单个种子（相对论文的 40 段做了缩减）。

| 运行 | 最终训练归一化回报 | 达到 0.82（迭代次数 / 小时） | 从第一帧开始的确定性 episode |
|------|-----|-----|-----|
| H32 带 critic | 0.840 | 8,400 / 1.72 | 到达末尾，0.887 |
| H16 带 critic | 0.824 | 8,900 / 1.80 | 到达末尾，0.833 |
| H8 带 critic | 0.649 | 未达到 | 到达末尾，0.695 |
| H32 不带 critic | 0.859 | 7,200 / 1.25 | 到达末尾，0.891 |
| H16 不带 critic | 0.153 | 未达到 | 465 步后摔倒 |
| H8 不带 critic | 0.095 | 未达到 | 80 步后摔倒 |

复现了：不带 critic 时 H ≤ 16 失败，带 critic 后 H = 16 能训练成功。没有复现：带 critic 的 H = 32 不是最快的（不带 critic 的 H = 32 按迭代次数快 15%，在单种子的波动范围内；这次的名义跟踪测试没有考察受扰恢复，而论文认为 critic 的作用正体现在那里）。

## S6：吞吐量（图 5a）

![S6 吞吐量](figures/s6_throughput.png)

GPU 空闲，TF32，每秒能完成的 50 Hz 控制步数：

| 批量 | MuJoCo-Warp 物理 | mjlab `env.step` | 世界模型动力学（编译） | 想象推演一步（编译） | 世界模型 / 物理 |
|------:|------:|------:|------:|------:|------:|
| 512 | 60k | 11.6k | 187k | 24k | 3.1 倍 |
| 2048 | 110k | 34.5k | 701k | 111k | 6.4 倍 |
| 4096 | 117k | 47.9k | 1.08M | 226k | 9.2 倍 |
| 8192 | 120k | 60.8k | 1.16M | 284k | 9.6 倍 |

A4000 配置下的单次更新耗时：世界模型 1.37 秒（不编译）/ 1.54 秒（编译）；策略（1024 条轨迹，H = 32）3.39 秒 / 2.60 秒。

## S4-r2：重新调参的 PPO-Sim（非论文设置）

**S4-r2（非论文设置，学习率下限 1e-4），应用户决定在约 4 小时时提前停止，以释放 GPU。** 相对 S4-r1 只改了一处：把按 KL 自适应的学习率下限从 1e-5 提高到 1e-4（S4-r1 的学习率在 2 小时内就降到了 1e-5 的下限）。只与 S4-r1 在相同小时数下比较（确定性评估，40 段）：

| 墙钟时间（小时） | 1 | 2 | 3 | 4 |
|----|----|----|----|----|
| S4-r1（BeyondMimic）归一化回报 | 0.000 | 0.006 | 0.009 | 0.016 |
| S4-r2（学习率下限 1e-4）归一化回报 | 0.004 | 0.004 | 0.291 | 0.310 |
| S4-r1 / S4-r2 到达末尾的片段数 | 0 / 0 | 0 / 0 | 0 / 14 | 0 / 16 |
| 同一小时的 SuperMimic（S3） | 0.255 | 0.482 | 0.500 | 0.573 |

学习率下限确实拖慢了 S4-r1 的早期训练：S4-r2 在 4 小时达到的水平，S4-r1 要到 8–9 小时才达到（0.35–0.37）。在每个相同的小时数下，它仍远低于 SuperMimic，所以换成调得更好的基线后，论文中的先后关系依然成立。学习率从第一个小时起又停在了（新的）下限上。

## S7 与本实现：相同设置下的官方代码

fork C 用我们的 A4000 配置、在同样 40 段片段上运行了官方代码，详见 [s7_official_reference.md](s7_official_reference.md)。在不受 GPU 共享影响的坐标（更新轮数）上，官方代码在 **8,000 轮**达到 0.82，我们用了 **13,306 轮**（每轮学习效率约慢 1.7 倍）；两条曲线形状相同，早期失败的也是同几类片段。下文的 S8 检验首要怀疑对象：actor 观测。

## S8：actor 观测能否解释 S7 的差距？

单片段（S2 设置），3 小时，只改**一处**：把 actor 观测换成官方默认的 `rep_state`（无噪声的世界模型状态 ŝ，包含根节点高度和线速度），历史长度为 1，而不是论文中带噪声的本体感知加 10 帧历史。

| | 论文观测（3 个种子） | 官方 `rep_state`（S8） |
|---|---|---|
| 达到 0.82 的更新轮数 | 1,645 ± 58（范围 1,578–1,678） | **1,198** |
| 达到 0.82 的迭代次数 | 8,233 ± 289 | 6,000 |
| ≤ 9.8k 次迭代时的训练回报 | 0.851 ± 0.004 | 0.897 |
| 确定性评估，第一帧 / 16 个起点 | 0.867 / 0.870 | 0.908 / 0.906 |

**结论：观测的选择解释了大部分差距，但不是全部。** 它让每轮更新的学习速度快了 1,645 / 1,198 ≈ 1.37 倍，远超种子间的波动范围。S7 的差距是 13,306 / 8,000 ≈ 1.66 倍，所以观测约占其中的 ln 1.37 / ln 1.66 ≈ 60%；剩下约 1.2 倍归因于其他我们按论文实现的论文与代码差异（Adam 对 Muon、世界模型 k = 8 步求和对 7 步取平均、fp32/TF32 对 bf16、按片段 1 秒对全局 0.2 秒的重置分箱、保留份额的规则）。注意事项：S8 只有一个种子、只用了单片段，而 S7 是 40 段。`rep_state` 观测属于特权信息（真实机器人的本体感知拿不到无噪声的根节点高度和速度），所以我们仍以论文的观测作为默认。
