# Weekend Report: AMP and SuperMimic Reproduction (2026-12-04 to 2026-12-07)

Branch `feat/amp-supermimic`, 13 local commits on top of `main` (`d971e14`). **Nothing has been pushed.**

## 1. Headline Results

| Paper claim | Paper | Ours (RTX A4000 16 GB, shared) | Verdict |
|-------------|-------|--------------------------------|---------|
| AMP Target Heading, normalized task return (Table 1, Locomotion) | 0.90 ± 0.01 | **0.900 ± 0.012** (3 seeds) | Reproduced |
| AMP: walk at low target speed, run at high speed | qualitative | flight fraction rises from the lowest to the highest speed bin in all 3 seeds; visible in videos | Reproduced (partial switch, since our top speed is 2 m/s) |
| AMP: gradient penalty is crucial | qualitative | without it the discriminator overpowers the policy (style reward 0.24 → 0.03, jerky arms); task return unaffected | Reproduced for style |
| AMP: replay buffer stabilizes the discriminator | qualitative | no measurable effect at GPU batch sizes (~131k transitions/iteration) | Not reproduced (explained by scale) |
| SuperMimic ≫ PPO in the simulator at matched wall clock (Fig. 4a, LAFAN1 40 clips) | 0.82 in 1.2 h vs. PPO 0.60 in 18 h | SuperMimic 0.74 vs. PPO-Sim 0.37 after 10 h side by side; SuperMimic reaches PPO's 10 h level in 1–2 h | Ordering reproduced |
| SuperMimic reaches 0.82 on LAFAN1 | 1.2 h on one H100 | **15.0 h** cumulative (13.3k update rounds); final **0.882, 40/40 clips** after 32.9 h | Reproduced at our compute |
| Without critic, H ≤ 16 fails; critic enables short horizons (§4.3) | qualitative | no-critic H8/H16: 0.10/0.15; critic H16 reaches 0.82 like H32 (single clip, scaled down) | Reproduced; critic H32 not the fastest (single seed) |
| World-model 8-step error | 0.007–0.011 | 0.0066 on the policy's own data at the end of S3 | Comparable |

## 2. AMP (applications/g1_amp)

| Experiment | Result |
|------------|--------|
| E1 single-clip imitation | Partial pass: best checkpoint survives 10 s in 73% of reference-state starts; a single long episode walks 17.4 s before falling; survival oscillates 27–73% across checkpoints |
| E2 Target Heading | 0.900 ± 0.012 over 3 seeds; survival 94%; videos at v* = 0.6 (walk) and 1.9 m/s (run) |
| E3 ablations | see table in §1 and `applications/g1_amp/docs/results.md` |
| E4 vs. g1_mjlab round 17 | hand-tuned policy tracks velocity 3–7× better (12 DoF, locked arms, phase clock); AMP shows human-like arm swing (29 DoF) |

Code: 72 tests. Docs: `docs/theory.md`, `docs/deviations.md`, `docs/results.md`, figures under `docs/figures/`.

## 3. SuperMimic (applications/g1_supermimic)

| Experiment | Result |
|------------|--------|
| S1 world-model fit | held-out 8-step error 8.39 → 0.033 on zero-action data |
| S2 single clip (261 s walk) | tracked to the end from frame 0 and from 16 starts; normalized return ~0.90; body position error ~2.5 cm |
| S3/S4 40 clips, 10 h side by side | SuperMimic 0.74 (36/40 clips) vs. PPO-Sim 0.37 (18/40) |
| S3 resumed | 0.823 at 15.0 h, 0.882 at 32.9 h, 40/40 clips; strict imagined-vs-sim reward gap within 1% throughout |
| S5 horizon/critic (single clip) | see §1 |
| S6 throughput | measured under contention only (see open items) |
| S7 official-code reference | not run |

Code: 105 tests.

## 4. Arbitration Decisions Made Over the Weekend

| # | Decision | Rationale |
|---|----------|-----------|
| 1 | AMP PPO clip 0.02 → 0.2 | With fixed σ = 0.05 over 29 dims, 0.02 froze the policy (E1-r1); the paper's Σ is not reported |
| 2 | AMP adopts MimicKit's action parameterization (zero-centered, 1.4 × joint range) | The σ copied from MimicKit was ~7× too small in mjlab's action units (E1-r2) |
| 3 | AMP discriminator includes root tilt, excludes root height | "Local rotation of each joint" includes the pelvis root joint |
| 4 | E1 accepted as partial pass; moved on to E2 with identical settings | E1's core claim held; keep E1/E2 comparable |
| 5 | SuperMimic velocity reward yaw-aligned | Authors' code is aligned; positions are already heading-aligned |
| 6 | SuperMimic "iteration" = one simulator step; UTD 0.4 per step | Self-consistent with the paper's own numbers |
| 7 | 1024 imagined rollouts per update (paper 4096); wall-clock budgets | 16 GB memory; speed is the bottleneck |
| 8 | S5 run on a single clip | 8 runs on 40 clips unaffordable |
| 9 | PPO-Sim re-tuning and S7 deferred | Outside the paper protocol / needs a separate Python 3.13 env |

All decisions are also recorded in each project's `training_log.md`, the deviations docs, and the specs.

## 5. Open Items for You

1. **Push**: 13 local commits on `feat/amp-supermimic`; review and decide whether to push or open a PR.
2. **PPO-Sim may be handicapped**: its adaptive learning rate hit the 1e-5 floor within 2 h. A re-tuned baseline would be a separate, non-paper result.
3. **S7**: running the official SuperMimic code on the same data would validate our implementation end to end.
4. **S6 throughput**: re-measure world model vs. MuJoCo-Warp with the GPU idle.
5. **AMP E1 stability**: survival oscillation could be addressed with learning-rate decay.
6. **Single-seed caveat**: everything except AMP E2 is one seed.
7. **Disk**: training results (gitignored) total several GB under `applications/*/results/`.
8. The NVIDIA driver/NVML mismatch remains (`nvidia-smi` fails, CUDA works); a reboot will fix monitoring.

## 7. Follow-up Round (2026-12-07 to 2026-12-08)

All open items from §5 that could be done on this machine were addressed.

| Item | Result |
|------|--------|
| SuperMimic project docs | `applications/g1_supermimic/docs/`: theory, deviations, results, figures |
| S7 official-code reference (40 clips, matched A4000 config) | Official code reaches 0.839 at ~8k update rounds vs. ~13.3k for ours; same curve shape and same hard clips. Our implementation is correct; the official code also needs hours on this GPU, so the absolute gap to the paper is compute |
| S8 attribution (single clip) | Switching only the actor observation to the official noise-free full state reaches 0.82 in 1,198 rounds vs. 1,645 ± 58 (3 seeds): explains ~60% of the 1.66× per-round gap. The paper's proprioceptive observation stays the default (the full state is privileged) |
| S2 seeds | 3 seeds: 1,645 ± 58 update rounds to 0.82; deterministic return 0.867 ± 0.007 |
| S4-r2 PPO-Sim, lr floor 1e-4 (non-paper, stopped at 4 h) | 0.31 at 4 h vs. 0.016 for S4-r1: the old floor held PPO back, but it stays far below SuperMimic (0.57 at 4 h) |
| S6 throughput (idle GPU) | Compiled world-model step 6–10× faster than MuJoCo-Warp (paper: >10× on an H100) |
| AMP E1 stability | LR decay reaches 80.5% survival but still oscillates; 3 seeds: 54.0 ± 18.4%. Remains open |
| AMP early-run configs | `config.json` of E1-r1/r2/r3 corrected; run settings now resolved from config, checkpoint, then legacy defaults with a warning |
| PPO-Sim reward log | Fixed (logged before the time-out bootstrap) |
| Code review of previously unread scripts | Evaluation, imagination, runner, reset sampler, goal windows, sim context, networks, RSI, action scaling: no result-affecting bugs; one latent risk (default action units) fixed |

Tests: AMP 82, SuperMimic 109, all passing.

## 6. Local Commits

```
3f8cea1 docs(g1_supermimic): S3 resume reaches 0.82 on all 40 LAFAN1 clips
c799a50 feat(g1_supermimic): S5 horizon/critic ablation on a single clip
103fa0e feat(g1_amp): three-seed E2 result matches the paper
6cc7e6e feat(g1_supermimic): PPO-Sim baseline and S3/S4 40-clip LAFAN1 comparison
9914704 feat(g1_amp): E3 ablations, E4 comparison with g1_mjlab, results docs
4d00614 feat(g1_supermimic): S2 single-clip result, evaluation script, robust runner
786a7a8 feat(g1_amp): E1 wrap-up and E2 Target Heading results
210814c feat(g1_supermimic): sim-step iterations, strict model gap, level-batched FK, GPU probe
4f90e30 feat(g1_amp): MimicKit action parameterization and PPO clip 0.2 after E1 diagnosis
d4f8a4c feat(g1_supermimic): paper-faithful SuperMimic implementation on G1
8ec1882 feat(g1_amp): paper-faithful AMP implementation on G1 in mjlab
66aea87 docs(design): add AMP and SuperMimic reproduction specs and plans
```

---

# 周末报告：AMP 与 SuperMimic 复现（2026-12-04 至 2026-12-07）

分支 `feat/amp-supermimic`，在 `main`（`d971e14`）之上有 13 个本地提交。**没有推送任何内容。**

## 1. 主要结果

| 论文结论 | 论文 | 我们（RTX A4000 16 GB，共享） | 结论 |
|----------|------|------------------------------|------|
| AMP Target Heading 归一化任务回报（表 1，Locomotion） | 0.90 ± 0.01 | **0.900 ± 0.012**（3 个种子） | 复现 |
| AMP：低速走、高速跑 | 定性 | 3 个种子中腾空比例都从最低速档到最高速档上升；视频可见 | 复现（因为最高速度只有 2 m/s，切换不完全） |
| AMP：梯度惩罚至关重要 | 定性 | 去掉后判别器压过策略（风格 reward 0.24 → 0.03，手臂乱甩）；任务回报不受影响 | 风格方面复现 |
| AMP：回放池让判别器更稳定 | 定性 | 在 GPU 的批量规模下（每轮约 13.1 万条转移）没有可测量的影响 | 未复现（可由规模差异解释） |
| 同样墙钟时间下 SuperMimic 远好于仿真器中的 PPO（图 4a，LAFAN1 40 段） | 1.2 小时 0.82，PPO 18 小时 0.60 | 并行 10 小时后 SuperMimic 0.74，PPO-Sim 0.37；SuperMimic 1 到 2 小时即达到 PPO 10 小时的水平 | 相对关系复现 |
| SuperMimic 在 LAFAN1 上达到 0.82 | 1 张 H100 上 1.2 小时 | 累计 **15.0 小时**（1.33 万轮更新）；32.9 小时后最终 **0.882，40/40 段** | 在我们的算力下复现 |
| 不用 critic 时 H ≤ 16 失败；critic 让短时域可行（§4.3） | 定性 | 不用 critic 的 H8/H16：0.10/0.15；用 critic 的 H16 和 H32 一样达到 0.82（单片段，缩小规模） | 复现；用 critic 的 H32 不是最快的（单种子） |
| 世界模型 8 步误差 | 0.007 到 0.011 | S3 结束时在策略自身数据上为 0.0066 | 相当 |

## 2. AMP（applications/g1_amp）

| 实验 | 结果 |
|------|------|
| E1 单片段模仿 | 部分通过：最佳 checkpoint 在 73% 的参考状态起点上走满 10 秒；单个长 episode 走了 17.4 秒才摔倒；不同 checkpoint 间生存比例在 27% 到 73% 之间振荡 |
| E2 Target Heading | 3 个种子 0.900 ± 0.012；生存比例 94%；v* = 0.6（走）和 1.9 m/s（跑）的视频 |
| E3 消融 | 见 §1 的表和 `applications/g1_amp/docs/results.md` |
| E4 对比 g1_mjlab 第 17 轮 | 手调策略的速度跟踪精度高 3 到 7 倍（12 自由度，手臂锁定，有相位时钟）；AMP 有像人一样的手臂摆动（29 自由度） |

代码：72 个测试。文档：`docs/theory.md`、`docs/deviations.md`、`docs/results.md`，图在 `docs/figures/` 下。

## 3. SuperMimic（applications/g1_supermimic）

| 实验 | 结果 |
|------|------|
| S1 世界模型拟合 | 零动作数据上留出 8 步误差从 8.39 降到 0.033 |
| S2 单片段（261 秒走路） | 从第 0 帧和 16 个起点都能跟踪到结尾；归一化回报约 0.90；连杆位置误差约 2.5 厘米 |
| S3/S4 40 段，并行 10 小时 | SuperMimic 0.74（36/40 段），PPO-Sim 0.37（18/40 段） |
| S3 续训 | 15.0 小时 0.823，32.9 小时 0.882，40/40 段；严格差距评估中想象与仿真 reward 的差距始终在 1% 以内 |
| S5 时域与 critic（单片段） | 见 §1 |
| S6 吞吐量 | 只在共享 GPU 下测过（见待办事项） |
| S7 官方代码对照 | 未运行 |

代码：105 个测试。

## 4. 周末做出的仲裁决定

| # | 决定 | 理由 |
|---|------|------|
| 1 | AMP 的 PPO 裁剪从 0.02 改为 0.2 | σ = 0.05 固定、动作 29 维时，0.02 会锁死策略（E1-r1）；论文没有给出 Σ 的值 |
| 2 | AMP 采用 MimicKit 的动作参数化（以 0 为中心，1.4 × 关节范围） | 从 MimicKit 照搬的 σ 在 mjlab 的动作单位下小了约 7 倍（E1-r2） |
| 3 | AMP 判别器特征包含根节点倾斜，不含根节点高度 | “每个关节的局部旋转”包括骨盆这个根节点关节 |
| 4 | E1 判为部分通过，用相同设置转入 E2 | E1 的核心结论成立；保持 E1 与 E2 可比 |
| 5 | SuperMimic 的速度 reward 按偏航对齐 | 作者代码是对齐的；位置项本来就按朝向对齐 |
| 6 | SuperMimic 的“迭代”= 一个仿真步；每步 0.4 轮更新 | 与论文自己给出的数字自洽 |
| 7 | 每次更新 1024 条想象轨迹（论文 4096 条）；按墙钟预算训练 | 16 GB 显存；速度是瓶颈 |
| 8 | S5 在单片段上做 | 在 40 段上跑 8 组成本太高 |
| 9 | 暂缓 PPO-Sim 调优和 S7 | 超出论文协议 / 需要单独的 Python 3.13 环境 |

所有决定也记录在各项目的 `training_log.md`、偏离文档和 spec 中。

## 5. 需要你处理的事项

1. **推送**：`feat/amp-supermimic` 上有 13 个本地提交，审阅后决定是否推送或开 PR。
2. **PPO-Sim 可能被低估**：它的自适应学习率在 2 小时内就降到了下限 1e-5。调优后的基线属于单独的、非论文设置的结果。
3. **S7**：在同样数据上运行官方 SuperMimic 代码，可以端到端验证我们的实现。
4. **S6 吞吐量**：在 GPU 空闲时重新测量世界模型与 MuJoCo-Warp 的速度。
5. **AMP E1 的稳定性**：生存比例的振荡可以通过学习率衰减来改善。
6. **单种子的局限**：除 AMP E2 外，其余实验都只有一个种子。
7. **磁盘**：训练结果（已被 gitignore 忽略）在 `applications/*/results/` 下共占数 GB。
8. NVIDIA 驱动与 NVML 版本不匹配的问题仍在（`nvidia-smi` 报错，CUDA 正常）；重启后监控即可恢复。

## 7. 后续修复轮（2026-12-07 至 2026-12-08）

§5 中能在这台机器上完成的待办事项都已处理。

| 事项 | 结果 |
|------|------|
| SuperMimic 项目文档 | `applications/g1_supermimic/docs/`：原理、偏离说明、结果、图 |
| S7 官方代码对照（40 段，A4000 配置对齐） | 官方代码约 8000 轮更新达到 0.839，我们约需 1.33 万轮；曲线形状和难跟踪的片段都一致。说明我们的实现正确；官方代码在这张卡上同样需要数小时，与论文的绝对差距来自算力 |
| S8 归因（单片段） | 只把策略观测换成官方的无噪声完整状态，1198 轮即达到 0.82，论文观测为 1645 ± 58 轮（3 个种子）：解释了 1.66 倍差距中的约 60%。默认仍用论文的本体感知观测（完整状态属于特权信息） |
| S2 多种子 | 3 个种子：达到 0.82 需 1645 ± 58 轮更新；确定性回报 0.867 ± 0.007 |
| S4-r2 PPO-Sim，学习率下限 1e-4（非论文设置，4 小时提前停止） | 4 小时 0.31，S4-r1 同期 0.016：旧下限确实拖慢了 PPO，但仍远低于 SuperMimic（4 小时 0.57） |
| S6 吞吐量（GPU 空闲） | 编译后的世界模型单步比 MuJoCo-Warp 快 6 到 10 倍（论文：H100 上快 10 倍以上） |
| AMP E1 稳定性 | 学习率衰减达到 80.5% 生存比例但仍振荡；3 个种子：54.0 ± 18.4%。仍为待解决问题 |
| AMP 早期运行的配置 | 更正了 E1-r1/r2/r3 的 `config.json`；运行设置改为按 config、checkpoint、旧版默认值（带警告）的顺序解析 |
| PPO-Sim reward 日志 | 已修复（在超时自举项之前记录） |
| 审阅此前未逐行读过的脚本 | 评估、想象推演、主循环、重置采样器、目标窗口、仿真上下文、网络、RSI、动作缩放：没有影响结论的 bug；修复了一个潜在风险（默认动作单位） |

测试：AMP 82 个，SuperMimic 109 个，全部通过。

## 6. 本地提交

```
3f8cea1 docs(g1_supermimic): S3 resume reaches 0.82 on all 40 LAFAN1 clips
c799a50 feat(g1_supermimic): S5 horizon/critic ablation on a single clip
103fa0e feat(g1_amp): three-seed E2 result matches the paper
6cc7e6e feat(g1_supermimic): PPO-Sim baseline and S3/S4 40-clip LAFAN1 comparison
9914704 feat(g1_amp): E3 ablations, E4 comparison with g1_mjlab, results docs
4d00614 feat(g1_supermimic): S2 single-clip result, evaluation script, robust runner
786a7a8 feat(g1_amp): E1 wrap-up and E2 Target Heading results
210814c feat(g1_supermimic): sim-step iterations, strict model gap, level-batched FK, GPU probe
4f90e30 feat(g1_amp): MimicKit action parameterization and PPO clip 0.2 after E1 diagnosis
d4f8a4c feat(g1_supermimic): paper-faithful SuperMimic implementation on G1
8ec1882 feat(g1_amp): paper-faithful AMP implementation on G1 in mjlab
66aea87 docs(design): add AMP and SuperMimic reproduction specs and plans
```
