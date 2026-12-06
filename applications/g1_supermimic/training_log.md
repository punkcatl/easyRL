# SuperMimic Training Log

Update this log **before** every training run: config changes, batch sizes chosen for the RTX A4000, the experiment ID from `docs/design/supermimic/spec.md` §8, and expectations. Fill in results afterwards.

## Milestone 1 (Tasks 2-4): no training

- Tracking task per paper Appendix A, GenCoord representation with analytic heads, sim context, replay buffer.
- Batch sizes for the A4000: to be measured in Task 1 (GPU probe) once the GPU driver works again.
- Known difference: the paper describes ξ as per-episode, but mjlab's DR events run in mode `startup`, so each env keeps one ξ for the whole run. Kept as `startup` for now.


## Milestones 2-3: no training yet

- Multi-clip motion library: all 40 LAFAN1 clips load as 441,120 frames = 2.4507 h at 50 fps (paper: 2.45 h).
- Body-velocity reward terms are heading-aligned (official `mjlab_research` version) in both the env and the analytic head.
- Update-to-data: `replay_ratio = 16` replays per collected transition; iterations per env step = `num_envs * 16 / (10 * 2048 * 8)` = 0.4 at paper sizes. Keep `replay_ratio` fixed when batch sizes are reduced for the A4000.
- CPU smoke runs: `python -m g1_supermimic.scripts.s1_smoke` (world model only) and `python -m g1_supermimic.scripts.train --smoke` (full loop, 2 iterations). Not experiments; no results recorded here.
- Note: `nvidia-smi` still reports a driver/library mismatch, but PyTorch and Warp can use `cuda:0`. Tests and smoke runs are pinned to CPU (`SUPERMIMIC_TEST_DEVICE` to override).


## Milestone 4: Task 1 GPU probe and S1 (planned before running)

- Probe (`python -m g1_supermimic.scripts.probe`): policy update (dynamics 3x2048, actor, critic; H = 32 BPTT) at 512/1024/2048/4096 rollouts in fp32 and TF32; world-model update at 10 x {512, 1024, 2048} windows (k = 8); tracking env step at 1024/2048/4096 envs (one subprocess per size). Memory = `torch.cuda.max_memory_allocated` of our process; env memory (Warp allocations) = drop in `torch.cuda.mem_get_info` free memory. **Timings are contaminated**: fork A's AMP E1 run shares the GPU. Goal: pick num_envs / WM batch / rollouts so our total peak stays at or below ~11 GB with `replay_ratio = 16` unchanged.
- S1 (`python -m g1_supermimic.scripts.s1_smoke` with GPU settings): zero action + N(0, 0.1²) on the 40 LAFAN1 clips (or a subset if collection is slow), world model 3x2048 at the proposed batch size, 8-step normalized state error on held-out windows. Expectation: error falls steadily; the paper's 0.007-0.011 is for trained-policy data, so the level is not comparable.


### Task 1 probe results (2026-12-04; GPU shared with fork A's AMP run, so timings are contaminated)

| Probe | Size | Peak (torch, GiB) | Time fp32 (s) | Time TF32 (s) |
|-------|------|-------------------|---------------|---------------|
| Policy update (H = 32 BPTT, 3x2048 dynamics) | 512 rollouts | 2.79 | 1.86 | 2.94 |
| | 1024 rollouts | 5.34 | 2.76 | 2.41 |
| | 2048 rollouts | 10.42 | 2.65 | 2.91 |
| | 4096 rollouts | OOM | - | - |
| World-model update (10 batches, k = 8) | 10 x 512 windows | 0.51 | 1.00 / 0.73 | 1.14 |
| | 10 x 1024 windows | 0.80 | 1.22 / 1.30 | 0.99 |
| | 10 x 2048 windows | 1.39 | 2.12 / 2.16 | 1.26 |
| Tracking env step (40 clips) | 1024 envs | 0.42 (+ Warp) | 0.048 | - |
| | 2048 envs | 0.45 (+ Warp, ~0.9 global delta) | 0.052 | - |
| | 4096 envs | 0.50 (+ Warp, ~1.4 global delta) | 0.082 | - |

Policy memory is about 5.1 MB per rollout (BPTT keeps 32 steps of dynamics, FK and actor activations). The global-free-memory delta for 1024 envs came out negative (the other job released memory), so env memory is uncertain. With NVML broken, PyTorch's OOM path raises an NVML assert instead of `OutOfMemoryError`.

**Proposed A4000 config** (`replay_ratio = 16` unchanged): 2048 envs, replay buffer 1000 steps/env (~1.35 GiB), world model 10 x 2048 windows (paper size), 1024 imagined rollouts per policy update (memory-bound; paper 4096), TF32 on. Update rounds per simulator step = 2048 x 16 / (10 x 2048 x 8) = 0.2. Estimated peak ≈ env 1.4 + buffer 1.35 + motion library 0.3 + policy phase 5.3 ≈ 8.4 GiB.


### S1 on GPU (2026-12-04, result)

Config: 40 LAFAN1 clips, 2048 envs, zero action + N(0, 0.1²), uniform resets; 300 steps for training (614k rows) and 60 separate steps held out; world model 3x2048, 10 x 2048 windows per update, k = 8, Adam 2e-4, TF32. Collection took 71 s; the robots fall about 7 times per env in 300 steps, so the data is mostly standing-up-then-falling.

| Update | 0 | 100 | 200 | 300 | 500 | 700 | 1000 | 1200 | 1500 |
|--------|---|-----|-----|-----|-----|-----|------|------|------|
| Train Loss/state | - | 0.132 | 0.063 | 0.044 | 0.031 | 0.018 | 0.014 | 0.013 | 0.012 |
| Held-out 8-step error | 8.394 | 0.141 | 0.072 | 0.068 | 0.049 | 0.036 | 0.032 | 0.038 | 0.033 |

1500 updates in 2253 s (1.5 s/update, contaminated by the concurrent AMP run); peak torch memory 2.23 GiB (Warp env memory not included). The held-out error plateaus around 0.032-0.038 while the training loss keeps falling, consistent with only 300 collected steps. Raw curve: `results/s1_gpu/curve.json`.


## Milestone 5: S2 (single clip)

### S2-r1 (planned before running, 2026-12-04)

- **Clip:** `walk1_subject1` (261.3 s, mean speed 0.50 m/s, max 1.56 m/s, pelvis never below 0.63 m: plain walking, no crouching).
- **Config (proposed A4000 config):** 2048 envs; replay buffer 1000 steps/env; world model 3x2048, 10 x 2048 windows per update, k = 8; `replay_ratio = 16` → 0.2 update rounds per iteration; 1024 imagined rollouts per policy update, H = 32, γ = 0.99, λ = 0.95; Adam 2e-4 with cosine decay (indexed by iterations = simulator steps); TF32; `torch.compile` on FK and dynamics; return-based resets; strict gap every 2000 iterations; checkpoint every 2500; wall-clock budget 5 h. Run dir `results/s2_r1/`.
- **Expectations:** about 0.7-0.8 s per iteration on the shared GPU, so roughly 20-25k iterations (4-5k update rounds) in 5 h. Simulator reward per step and normalized return should rise and the fall rate drop; the world-model loss on the policy's own data should stay low (order 0.01-0.05); imagined and simulator reward per step should move together.
- **Pass criterion:** in deterministic evaluation (friction 1.0, no randomization, no observation noise) the episode from the clip's first frame tracks to the end of the clip without termination. Also reported: its normalized return, the fraction of 16 evenly spaced starts that reach the end, and mean tracking errors.
- **Red flags:** NaN/inf in an update (the runner stops and saves a checkpoint); imagined return rising while the simulator return falls (model exploitation); world-model error blowing up.


### S2-r1 result (2026-12-05): PASS

Ran 5 h (wall-clock budget), 21,699 iterations = 4,318 update rounds (~0.83 s/iteration on the shared GPU), no red flags, no NaN/inf. Our process used about 6.8 GiB (global free memory dropped from 11.3 to 4.5 GiB at launch).

| Iteration | 1000 | 2000 | 4000 | 8000 | 12000 | 16000 | 21600 |
|-----------|------|------|------|------|-------|-------|-------|
| Training normalized return | 0.049 | 0.42 | 0.69 | 0.82 | 0.88 | 0.89 | 0.90 |
| Sim reward / step (max 5.0) | 1.48 | 2.39 | 3.56 | 4.14 | 4.40 | 4.46 | 4.52 |
| Imagined reward / step | 1.04 | 2.19 | 3.59 | 4.26 | 4.55 | 4.61 | 4.66 |
| World-model Loss/state (policy data) | 0.118 | 0.066 | 0.019 | 0.0075 | 0.0057 | 0.0043 | 0.0036 |
| Strict gap reward / step | - | -0.076 | 0.046 | 0.029 | 0.027 | 0.025 | 0.012 (it 20000) |
| Strict gap final-state error (32 steps) | - | 4.77 | 0.54 | 0.16 | 0.12 | 0.093 | 0.076 (it 20000) |

Deterministic evaluation (friction 1.0, no randomization, no observation noise), 16 evenly spaced starts:

| Checkpoint | First-frame episode | Normalized return (first frame / mean of 16) | Starts reaching the end | Body pos err (m) | Body rot err (rad) | Joint pos err (rad, norm) | Root pos err (m, global) |
|-----------|----------------------|-----|-----|-----|-----|-----|-----|
| 10000 | 13065/13065 steps, reached end | 0.865 / 0.871 | 16/16 | 0.033 | 0.140 | 0.78 | 0.58 |
| 15000 | reached end | 0.900 / 0.899 | 16/16 | 0.027 | 0.097 | 0.51 | 0.51 |
| 20000 | reached end | 0.887 / 0.904 | 16/16 | 0.024 | 0.089 | 0.48 | 0.44 |
| 21699 (final) | reached end | 0.886 / 0.903 | 16/16 | 0.025 | 0.086 | 0.45 | 0.56 |

The global root position drifts by about half a meter over minutes of walking (the body terms are re-anchored to the robot heading, and the global root terms have weight 0.5); body-relative tracking is tight. Video of the first 30 s: `results/s2_r1/s2_r1_final.mp4`.


## Milestone 6: LAFAN1 controlled comparison (paper Figure 4a)

### S3-r1 (SuperMimic) and S4-r1 (PPO-Sim), planned before running (2026-12-05)

Both on all 40 LAFAN1 clips (2.45 h of motion), launched concurrently with the same 10 h wall-clock budget so both see the same GPU contention (plus fork A's AMP runs, ~2-4 GiB).

- **S3-r1 (SuperMimic):** the S2 config: 2048 envs, buffer 1000 steps/env, world model 3x2048 with 10 x 2048 windows, `replay_ratio = 16` (0.2 update rounds per iteration), 1024 rollouts per policy update, H = 32, TF32, `torch.compile`, return-based resets (1 s bins per clip, ~8.8k bins), strict gap every 2000 iterations. Run dir `results/s3_r1/`.
- **S4-r1 (PPO-Sim):** same task, observations, reward, termination, randomization, resets and evaluation; actor = SuperMimic's encoder + decoder as a Gaussian mean with learned std (init 1.0); critic = SuperMimic's (256, 128) with input normalization; BeyondMimic PPO (24 steps/env, 5 epochs x 4 minibatches, Adam 1e-3 adaptive KL 0.01, clip 0.2, entropy 0.005, value coef 1.0 clipped, γ 0.99, λ 0.95, grad norm 1.0). 4096 envs (2x SuperMimic, as in the paper) if memory allows, else 2048 (will be recorded). Run dir `results/s4_r1/`.
- **S4 env count decision (at launch):** after S3 reached steady state the GPU had 4.12 GiB free (S3 ≈ 7.1 GiB); 4096 PPO envs (~3.5 GiB estimated) would leave no margin for the fluctuating AMP job, so S4 uses **2048 envs** (same as SuperMimic, not the paper's 2x). S4 started about 8 min after S3.
- **Checkpoints:** every hour of wall clock: full checkpoint (keep latest 3) + `best.pt` (best training normalized return) + a policy snapshot kept for offline evaluation.
- **Evaluation (offline, after training):** each hourly policy snapshot on all 40 clips from frame 0 (`evaluate.py --per-clip`): mean normalized return and failed clips → return-vs-wall-clock curves.
- **Expectations (paper, H100):** SuperMimic reaches 0.82 within 1.2 h; PPO-Sim ends at 0.60 after 18 h on one GPU. On the shared A4000 we expect SuperMimic to be clearly ahead of PPO-Sim at matched wall clock; whether it reaches 0.82 within 10 h is open.
- **Red flags:** NaN/inf, imagined return rising while simulator return falls, world-model error blowing up; for PPO, collapse (return or action std falling apart, KL spikes).


### S3-r1 / S4-r1 results (2026-12-05)

Both ran their full 10 h budget, concurrently, on the shared A4000. S3: 32,924 iterations (simulator steps of 2048 envs) = 6,583 update rounds. S4: 3,734 PPO iterations = 89,616 simulator steps of 2048 envs (about 2.7x S3's simulator steps). No NaN/inf, no world-model blow-up, no sign of model exploitation.

Deterministic evaluation, every clip once from its first frame (40 clips), hourly policy snapshots:

| Wall clock (h) | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|----|----|----|----|----|----|----|----|----|----|----|
| S3 SuperMimic normalized return | 0.255 | 0.482 | 0.500 | 0.573 | 0.558 | 0.702 | 0.681 | 0.715 | **0.744** | 0.734 |
| S3 clips reaching the end | 11 | 26 | 23 | 25 | 25 | 34 | 34 | 34 | 37 | 36 |
| S4 PPO-Sim normalized return | 0.000 | 0.006 | 0.009 | 0.016 | 0.157 | 0.240 | 0.269 | 0.351 | **0.365** | 0.334 |
| S4 clips reaching the end | 0 | 0 | 0 | 0 | 1 | 7 | 11 | 16 | 18 | 14 |

- SuperMimic did **not** reach 0.82 within 10 h (best 0.744 at 9 h). Walking, running and sprinting clips score 0.76-0.87; the final failures are `dance1_subject1`, `fallAndGetUp1_subject1`, `fallAndGetUp2_subject3`, `jumps1_subject5`.
- PPO-Sim at 10 h fails 26 of 40 clips (all fall-and-get-up clips, most dance and fight clips).
- S3 training signals: world-model Loss/state on the policy's data 0.082 (0.5 h) → 0.042 (1 h) → 0.028 (3 h) → 0.017 (10 h); strict gap reward per step 0.02-0.10 (max 5.0), final-state error after 32 steps 2.79 (0.5 h) → 0.96 (1.8 h) → 0.43 (9.2 h).
- S4 training signals: the adaptive KL schedule drove the learning rate from 1e-3 to its floor of 1e-5 within the first 2 h and it stayed there (KL ≈ 0.015-0.016 per update); action std 1.0 → 0.35.
- Logging note: S4's `Sim/reward_per_step` includes the γ·V time-out bootstrap on truncation steps (slight overestimate); the offline evaluation is unaffected.


**Open question (not run, outside the paper protocol):** PPO-Sim's adaptive learning rate sat at its 1e-5 floor from hour 2 on with SuperMimic's wide (2048) networks. A re-tuned baseline (higher LR floor, or BeyondMimic's original 512-256-128 networks) might score higher; left for the user.

## Milestone 7: S5-lite horizon / critic ablation (paper §4.3, Figure 4b/c), planned before running (2026-12-05)

- **Scale-down:** the paper sweeps H on all 40 LAFAN1 clips; 6+ runs on 40 clips are unaffordable here, so we use the **single clip `walk1_subject1`** (the S2 setting, which reached 0.82 training normalized return in about 2 h). Results show the pattern on one clip, not the paper's 40-clip numbers.
- **Grid:** H ∈ {8, 16, 32} × {critic, no critic}, 6 runs, each 2 h of wall clock, otherwise identical to S2-r1 (2048 envs, buffer 1000/env, world model 10 x 2048 windows, 1024 rollouts, TF32, compile). Without the critic the objective is the H-step survival-weighted reward sum (no bootstrap); the critic is still created but unused.
- **Scheduling:** two runs at a time when memory allows; before each launch, check `torch.cuda.mem_get_info` so that total GPU use (including AMP's seed runs) stays ≤ ~14 GiB, else wait. Pairs: (H32 critic, H8 critic), (H32 no-critic, H8 no-critic), (H16 critic, H16 no-critic). Contention differs between runs, so iterations to 0.82 are reported alongside wall-clock time.
- **Scheduling change (22:56):** with AMP holding the GPU steady, free memory after H32-critic reached steady state was 4.49 GiB, and H8 needs about 3.8 GiB (env + buffer ≈ 2.8 GiB plus BPTT), which would exceed the 14 GiB cap. The fixed-pair driver was replaced by a queue (at most 2 runs, launch when `free ≥ need + 1.6 GiB`), order: H32-critic (already running), H8-critic, H16-critic, H16-no-critic, H8-no-critic, H32-no-critic. While AMP runs, the runs are effectively sequential.
- **Per run:** final training normalized return; wall clock and iterations to reach 0.82 training normalized return (or "not reached"); deterministic evaluation from frame 0 (16 starts) at the end.
- **Expected pattern (paper):** without the critic, H ≤ 16 fails; critic H = 16 ≈ no-critic H = 32; critic H = 32 fastest.
- **After S5-lite:** resume S3 from `results/s3_r1/model_32924.pt` (replay buffer re-warmed from scratch, optimizer and normalizers restored) until about Monday 07:00, hourly snapshots, cumulative wall clock and update rounds counted from the start of S3; then evaluate all snapshots on all 40 clips.


### S5-lite results (2026-12-06, single clip `walk1_subject1`, 2 h each, one seed)

| Run | Iterations | Update rounds | Final training norm. return | Reached 0.82 (iteration / wall clock) | s per 100 it | Det. eval frame 0 (steps, norm. return) | 16 starts (mean norm., reached end) |
|-----|-----------|---------------|-----------------------------|---------------------------------------|--------------|------------------------------------------|-------------------------------------|
| H32 critic | 9,500 | 1,898 | 0.840 | 8,400 / 1.72 h | 75 | 13065/13065, 0.887 | 0.861, 16/16 |
| H16 critic | 9,800 | 1,958 | 0.824 | 8,900 / 1.80 h | 73 | 13065/13065, 0.833 | 0.799, 15/16 |
| H8 critic | 10,900 | 2,178 | 0.649 | not reached (max 0.668) | 66 | 13065/13065, 0.695 | 0.668, 16/16 |
| H32 no critic | 12,300 | 2,458 | 0.859 | 7,200 / 1.25 h | 58 | 13065/13065, 0.891 | 0.897, 16/16 |
| H16 no critic | 10,200 | 2,038 | 0.153 | not reached (max 0.156) | 71 | 465/13065, 0.032 | 0.022, 0/16 |
| H8 no critic | 12,000 | 2,398 | 0.095 | not reached (max 0.097) | 60 | 80/13065, 0.005 | 0.010, 0/16 |

- **Matches the paper:** without the critic, H ≤ 16 fails (0.15 and 0.10, falling within seconds in evaluation); with the critic, H = 16 trains (0.82 at 8.9k iterations) and is close to critic H = 32 (8.4k) and to no-critic H = 32 (7.2k). The critic makes short horizons work: critic H16 ≫ no-critic H16, critic H8 (0.65) ≫ no-critic H8 (0.10).
- **Differs from the paper:** critic H = 32 was not the fastest here; no-critic H = 32 reached 0.82 first, also in iterations (7.2k vs 8.4k), not only in wall clock. With one seed and one clip this gap is within the variation we would expect; the paper also notes the critic's main benefit is beyond the imagination window (recovery after pushes), which this nominal-tracking test does not probe.
- **Contention:** runs overlapped differently with each other and with AMP (58-75 s per 100 iterations); H32 no-critic ran mostly alone at the end. Iterations to 0.82 are the fairer comparison.
- Strict gap reward per step stayed within -0.02 to 0.07 in all runs (no exploitation), including the failing no-critic runs (the model is accurate; the short myopic objective is the problem).


### S3 resume result (2026-12-07): SuperMimic reaches 0.82 on all 40 clips

Resumed from `model_32924.pt` at 10.0 h and ran to 32.9 h of cumulative training wall clock (the S5-lite interlude is not counted; after AMP finished the GPU was mostly ours, so iterations ran faster than in the first 10 h). Final: 188,863 iterations, 37,769 update rounds. No NaN/inf, no world-model blow-up.

Deterministic evaluation on all 40 clips from frame 0 (hourly snapshots; first 10 h as reported above):

| Cumulative wall clock (h) | 10 | 12 | 14 | **15** | 16 | 18 | 20 | 24 | 28 | 32.9 (final) |
|---|---|---|---|---|---|---|---|---|---|---|
| Iterations | 32.9k | 46.4k | 59.9k | 66.5k | 73.9k | 87.5k | 100.5k | 127.2k | 154.6k | 188.9k |
| Update rounds (≈) | 6.6k | 9.3k | 12.0k | 13.3k | 14.8k | 17.5k | 20.1k | 25.4k | 30.9k | 37.8k |
| Normalized return | 0.734 | 0.775 | 0.798 | **0.823** | 0.826 | 0.843 | 0.846 | 0.858 | 0.860 | **0.882** |
| Clips reaching the end | 36/40 | 37/40 | 38/40 | **40/40** | 40/40 | 40/40 | 40/40 | 40/40 | 40/40 | 40/40 |

- **0.82 first reached at 15.0 h cumulative wall clock, iteration 66,528, about 13.3k update rounds** (paper: 1.2 h on an H100). From 18 h on, every snapshot is at or above 0.84 and tracks all 40 clips except one dip (39/40 at 21 h).
- **Final (32.9 h): 0.882, no failed clips (40/40 reach the end).** Lowest clips at 0.84: `fight1_subject2`, `sprint1_subject4`, `run2_subject4`, `dance1_subject2`, `fallAndGetUp2_subject3`. Mean body position error 0.032 m.
- Training signals at the end: world-model Loss/state on the policy's data 0.0066 (paper's 8-step error band 0.007-0.011, measured on 129k motions); training normalized return 0.857 (first ≥ 0.82 at 18.2 h); strict gap reward per step 0.01-0.03 (max 5.0), final-state error after 32 steps 0.10-0.14.

---

# SuperMimic 训练日志

每次训练**之前**先更新本日志：配置改动、为 RTX A4000 选定的批量大小、对应 `docs/design/supermimic/spec.md` §8 中的实验编号，以及预期结果。训练结束后再补充结果。

## 节点 1（任务 2 到 4）：不涉及训练

- 按论文附录 A 修改的 tracking 任务、带解析预测头的 GenCoord 状态表示、仿真上下文、回放池。
- A4000 上的批量大小：等 GPU 驱动恢复后，在任务 1（GPU 探测）中实测。
- 已知差异：论文把 ξ 描述为每个 episode 重新采样，而 mjlab 的域随机化事件是 `startup` 模式，每个环境在整个训练中只采样一次 ξ。目前保持 `startup`。

## 节点 2 到 3：尚未训练

- 多片段动作库：40 段 LAFAN1 全部加载，共 441,120 帧，50 fps 下为 2.4507 小时（论文：2.45 小时）。
- 身体速度的 reward 项在环境和解析头中都改为按机器人朝向对齐（官方 `mjlab_research` 版本）。
- 更新与数据比：`replay_ratio = 16`，即每条采集到的转移被复用 16 次；每个仿真步对应的迭代次数 = `num_envs * 16 / (10 * 2048 * 8)`，按论文规模为 0.4。为 A4000 缩小批量时保持 `replay_ratio` 不变。
- CPU 冒烟运行：`python -m g1_supermimic.scripts.s1_smoke`（只训练世界模型）和 `python -m g1_supermimic.scripts.train --smoke`（完整循环，2 次迭代）。这些不是实验，这里不记录结果。
- 注意：`nvidia-smi` 仍然报驱动和用户态库版本不匹配，但 PyTorch 和 Warp 实际可以使用 `cuda:0`。测试和冒烟运行固定在 CPU 上（可用 `SUPERMIMIC_TEST_DEVICE` 修改）。

## 节点 4：任务 1 GPU 探测与 S1（运行前计划）

- 探测（`python -m g1_supermimic.scripts.probe`）：策略更新（动力学 3x2048、actor、critic；H = 32 的 BPTT），分别在 512/1024/2048/4096 条轨迹、fp32 和 TF32 下测量；世界模型更新在 10 x {512, 1024, 2048} 个窗口（k = 8）下测量；tracking 环境在 1024/2048/4096 个环境下的步进耗时（每种规模一个子进程）。显存 = 本进程的 `torch.cuda.max_memory_allocated`；环境显存（Warp 分配）= `torch.cuda.mem_get_info` 空闲显存的减少量。**耗时数据受到干扰**：fork A 的 AMP E1 训练同时占用 GPU。目标：在 `replay_ratio = 16` 不变的前提下，选出让我们的总峰值显存不超过约 11 GB 的环境数、世界模型 batch 和每次更新的轨迹数。
- S1（`python -m g1_supermimic.scripts.s1_smoke`，GPU 设置）：在 40 段 LAFAN1 上（如果采集太慢则用其中一部分）以零动作加 N(0, 0.1²) 噪声采集，按建议的 batch 训练 3x2048 的世界模型，在留出窗口上计算 8 步归一化状态误差。预期：误差稳定下降；论文的 0.007 到 0.011 是在训练后策略的数据上测得的，数值不可直接比较。

### 任务 1 探测结果（2026-12-04；GPU 与 fork A 的 AMP 训练共用，耗时数据受干扰）

| 探测项 | 规模 | 峰值显存（torch，GiB） | fp32 耗时（秒） | TF32 耗时（秒） |
|--------|------|------------------------|-----------------|-----------------|
| 策略更新（H = 32 的 BPTT，3x2048 动力学） | 512 条轨迹 | 2.79 | 1.86 | 2.94 |
| | 1024 条轨迹 | 5.34 | 2.76 | 2.41 |
| | 2048 条轨迹 | 10.42 | 2.65 | 2.91 |
| | 4096 条轨迹 | OOM | - | - |
| 世界模型更新（10 个 batch，k = 8） | 10 x 512 个窗口 | 0.51 | 1.00 / 0.73 | 1.14 |
| | 10 x 1024 个窗口 | 0.80 | 1.22 / 1.30 | 0.99 |
| | 10 x 2048 个窗口 | 1.39 | 2.12 / 2.16 | 1.26 |
| tracking 环境步进（40 段动作） | 1024 个环境 | 0.42（另加 Warp） | 0.048 | - |
| | 2048 个环境 | 0.45（另加 Warp，全局增量约 0.9） | 0.052 | - |
| | 4096 个环境 | 0.50（另加 Warp，全局增量约 1.4） | 0.082 | - |

策略更新的显存约为每条轨迹 5.1 MB（BPTT 要保存 32 步的动力学、正运动学和 actor 激活值）。1024 个环境时全局空闲显存的变化量为负（另一个任务释放了显存），所以环境显存的数据不确定。由于 NVML 损坏，PyTorch 在 OOM 时抛出的是 NVML 断言错误，而不是 `OutOfMemoryError`。

**A4000 配置建议**（`replay_ratio = 16` 不变）：2048 个环境，回放池每个环境 1000 步（约 1.35 GiB），世界模型 10 x 2048 个窗口（论文规模），每次策略更新 1024 条想象轨迹（受显存限制；论文为 4096），打开 TF32。每个仿真步的更新轮数 = 2048 x 16 / (10 x 2048 x 8) = 0.2。峰值估计 ≈ 环境 1.4 + 回放池 1.35 + 动作库 0.3 + 策略更新阶段 5.3 ≈ 8.4 GiB。

### GPU 上的 S1（2026-12-04，结果）

配置：40 段 LAFAN1，2048 个环境，零动作加 N(0, 0.1²) 噪声，均匀重置；300 步用于训练（61.4 万行），另采 60 步作为留出数据；世界模型 3x2048，每次更新 10 x 2048 个窗口，k = 8，Adam 2e-4，TF32。采集用时 71 秒；300 步内每个环境平均摔倒约 7 次，所以数据大多是“站起再摔倒”的过程。

| 更新次数 | 0 | 100 | 200 | 300 | 500 | 700 | 1000 | 1200 | 1500 |
|----------|---|-----|-----|-----|-----|-----|------|------|------|
| 训练 Loss/state | - | 0.132 | 0.063 | 0.044 | 0.031 | 0.018 | 0.014 | 0.013 | 0.012 |
| 留出数据 8 步误差 | 8.394 | 0.141 | 0.072 | 0.068 | 0.049 | 0.036 | 0.032 | 0.038 | 0.033 |

1500 次更新用时 2253 秒（每次约 1.5 秒，受同时运行的 AMP 训练干扰）；torch 峰值显存 2.23 GiB（不含 Warp 的环境显存）。留出误差稳定在 0.032 到 0.038 左右，而训练损失还在下降，这与只采集了 300 步的数据量一致。原始曲线：`results/s1_gpu/curve.json`。

## 节点 5：S2（单片段）

### S2-r1（运行前计划，2026-12-04）

- **片段：** `walk1_subject1`（261.3 秒，平均速度 0.50 m/s，最高 1.56 m/s，骨盆最低 0.63 m：普通行走，没有下蹲）。
- **配置（建议的 A4000 配置）：** 2048 个环境；回放池每个环境 1000 步；世界模型 3x2048，每次更新 10 x 2048 个窗口，k = 8；`replay_ratio = 16` → 每次迭代 0.2 轮更新；每次策略更新 1024 条想象轨迹，H = 32，γ = 0.99，λ = 0.95；Adam 2e-4，余弦衰减（按迭代数即仿真步数计）；TF32；对正运动学和动力学启用 `torch.compile`；按回报重置；每 2000 次迭代做一次严格差距评估；每 2500 次迭代保存检查点；墙钟预算 5 小时。运行目录 `results/s2_r1/`。
- **预期：** 在共用的 GPU 上每次迭代约 0.7 到 0.8 秒，5 小时大约 2 万到 2.5 万次迭代（4000 到 5000 轮更新）。仿真每步 reward 和归一化回报应上升，摔倒率应下降；世界模型在策略自身数据上的损失应保持较低（0.01 到 0.05 量级）；想象推演和仿真的每步 reward 应同步变化。
- **通过标准：** 在确定性评估中（摩擦 1.0、无随机化、无观测噪声），从片段第一帧开始的 episode 能一直跟踪到片段末尾、不触发终止。同时报告：该 episode 的归一化回报、16 个均匀分布的起点中到达末尾的比例，以及平均跟踪误差。
- **红旗信号：** 更新中出现 NaN/inf（runner 会停止并保存检查点）；想象回报上升而仿真回报下降（模型被钻空子）；世界模型误差发散。

### S2-r1 结果（2026-12-05）：通过

运行 5 小时（墙钟预算），21,699 次迭代 = 4,318 轮更新（在共用的 GPU 上每次迭代约 0.83 秒），没有红旗信号，没有 NaN/inf。本进程约占 6.8 GiB 显存（启动时全局空闲显存从 11.3 GiB 降到 4.5 GiB）。

| 迭代次数 | 1000 | 2000 | 4000 | 8000 | 12000 | 16000 | 21600 |
|----------|------|------|------|------|-------|-------|-------|
| 训练归一化回报 | 0.049 | 0.42 | 0.69 | 0.82 | 0.88 | 0.89 | 0.90 |
| 仿真每步 reward（最大 5.0） | 1.48 | 2.39 | 3.56 | 4.14 | 4.40 | 4.46 | 4.52 |
| 想象推演每步 reward | 1.04 | 2.19 | 3.59 | 4.26 | 4.55 | 4.61 | 4.66 |
| 世界模型 Loss/state（策略自身数据） | 0.118 | 0.066 | 0.019 | 0.0075 | 0.0057 | 0.0043 | 0.0036 |
| 严格差距：每步 reward 差 | - | -0.076 | 0.046 | 0.029 | 0.027 | 0.025 | 0.012（第 20000 次） |
| 严格差距：32 步最终状态误差 | - | 4.77 | 0.54 | 0.16 | 0.12 | 0.093 | 0.076（第 20000 次） |

确定性评估（摩擦 1.0、无随机化、无观测噪声），16 个均匀分布的起点：

| 检查点 | 从第一帧开始的 episode | 归一化回报（第一帧 / 16 个平均） | 到达末尾的起点数 | 连杆位置误差（m） | 连杆朝向误差（rad） | 关节位置误差（rad，范数） | 根节点位置误差（m，全局） |
|--------|------------------------|-----|-----|-----|-----|-----|-----|
| 10000 | 13065/13065 步，到达末尾 | 0.865 / 0.871 | 16/16 | 0.033 | 0.140 | 0.78 | 0.58 |
| 15000 | 到达末尾 | 0.900 / 0.899 | 16/16 | 0.027 | 0.097 | 0.51 | 0.51 |
| 20000 | 到达末尾 | 0.887 / 0.904 | 16/16 | 0.024 | 0.089 | 0.48 | 0.44 |
| 21699（最终） | 到达末尾 | 0.886 / 0.903 | 16/16 | 0.025 | 0.086 | 0.45 | 0.56 |

连续行走几分钟后，根节点的全局位置会漂移约半米（连杆相关的 reward 项会对齐到机器人朝向，而全局根节点项的权重只有 0.5）；相对于身体的跟踪很紧。前 30 秒的视频：`results/s2_r1/s2_r1_final.mp4`。

## 节点 6：LAFAN1 对照实验（论文图 4a）

### S3-r1（SuperMimic）与 S4-r1（PPO-Sim），运行前计划（2026-12-05）

两者都在全部 40 段 LAFAN1（共 2.45 小时动作）上训练，同时启动，墙钟预算都是 10 小时，因此两者面对相同的 GPU 竞争（另有 fork A 的 AMP 训练占用约 2 到 4 GiB）。

- **S3-r1（SuperMimic）：** 沿用 S2 的配置：2048 个环境，回放池每个环境 1000 步，世界模型 3x2048、每次 10 x 2048 个窗口，`replay_ratio = 16`（每次迭代 0.2 轮更新），每次策略更新 1024 条轨迹，H = 32，TF32，`torch.compile`，按回报重置（每段片段按 1 秒分箱，共约 8800 个箱），每 2000 次迭代做一次严格差距评估。运行目录 `results/s3_r1/`。
- **S4-r1（PPO-Sim）：** 任务、观测、reward、终止、随机化、重置和评估都与 SuperMimic 相同；actor 用 SuperMimic 的编码器加解码器作为高斯分布的均值，标准差可学习（初始 1.0）；critic 用 SuperMimic 的 (256, 128) 结构并加输入归一化；PPO 超参数按 BeyondMimic（每个环境 24 步，5 轮 x 4 个 minibatch，Adam 1e-3 按 KL 自适应、目标 0.01，裁剪 0.2，熵 0.005，价值系数 1.0 且裁剪，γ 0.99，λ 0.95，梯度范数 1.0）。显存允许时用 4096 个环境（与论文一样是 SuperMimic 的 2 倍），否则用 2048 个（会记录下来）。运行目录 `results/s4_r1/`。
- **S4 环境数的决定（启动时）：** S3 进入稳定状态后 GPU 空闲 4.12 GiB（S3 约占 7.1 GiB）；4096 个 PPO 环境（估计约 3.5 GiB）会让波动的 AMP 任务没有余量，因此 S4 使用 **2048 个环境**（与 SuperMimic 相同，而不是论文中的 2 倍）。S4 比 S3 晚约 8 分钟启动。
- **检查点：** 每隔 1 小时墙钟时间保存：完整检查点（保留最近 3 个）、`best.pt`（训练归一化回报最好的一个），以及一份策略快照（保留，用于离线评估）。
- **评估（训练结束后离线进行）：** 每个小时的策略快照都在 40 段片段上各从第一帧评估一次（`evaluate.py --per-clip`）：平均归一化回报和失败的片段 → 回报随墙钟时间变化的曲线。
- **预期（论文，H100）：** SuperMimic 在 1.2 小时内达到 0.82；PPO-Sim 在一张 GPU 上训练 18 小时最终为 0.60。在共用的 A4000 上，预期同样墙钟时间下 SuperMimic 明显领先 PPO-Sim；10 小时内能否达到 0.82 尚不确定。
- **红旗信号：** NaN/inf，想象回报上升而仿真回报下降，世界模型误差发散；PPO 方面为训练崩溃（回报或动作标准差崩坏、KL 尖峰）。

### S3-r1 / S4-r1 结果（2026-12-05）

两者都在共用的 A4000 上同时运行，各自跑满 10 小时预算。S3：32,924 次迭代（2048 个环境的仿真步）= 6,583 轮更新。S4：3,734 次 PPO 迭代 = 2048 个环境的 89,616 个仿真步（约为 S3 仿真步数的 2.7 倍）。没有 NaN/inf，世界模型没有发散，也没有模型被钻空子的迹象。

确定性评估，每段片段从第一帧各运行一次（共 40 段），使用每小时的策略快照：

| 墙钟时间（小时） | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|----|----|----|----|----|----|----|----|----|----|----|
| S3 SuperMimic 归一化回报 | 0.255 | 0.482 | 0.500 | 0.573 | 0.558 | 0.702 | 0.681 | 0.715 | **0.744** | 0.734 |
| S3 到达末尾的片段数 | 11 | 26 | 23 | 25 | 25 | 34 | 34 | 34 | 37 | 36 |
| S4 PPO-Sim 归一化回报 | 0.000 | 0.006 | 0.009 | 0.016 | 0.157 | 0.240 | 0.269 | 0.351 | **0.365** | 0.334 |
| S4 到达末尾的片段数 | 0 | 0 | 0 | 0 | 1 | 7 | 11 | 16 | 18 | 14 |

- SuperMimic 在 10 小时内**没有**达到 0.82（最好为 9 小时时的 0.744）。走、跑、冲刺类片段得分 0.76 到 0.87；最终失败的片段是 `dance1_subject1`、`fallAndGetUp1_subject1`、`fallAndGetUp2_subject3`、`jumps1_subject5`。
- PPO-Sim 在 10 小时时 40 段中有 26 段失败（所有摔倒起身片段、大部分舞蹈和格斗片段）。
- S3 训练信号：世界模型在策略数据上的 Loss/state 为 0.082（0.5 小时）→ 0.042（1 小时）→ 0.028（3 小时）→ 0.017（10 小时）；严格差距的每步 reward 差为 0.02 到 0.10（满分 5.0），32 步后最终状态误差 2.79（0.5 小时）→ 0.96（1.8 小时）→ 0.43（9.2 小时）。
- S4 训练信号：按 KL 自适应的调度在前 2 小时内把学习率从 1e-3 降到下限 1e-5，之后一直停在下限（每次更新的 KL 约为 0.015 到 0.016）；动作标准差从 1.0 降到 0.35。
- 日志说明：S4 的 `Sim/reward_per_step` 在截断步包含了 γ·V 的时间截断自举项（略有高估）；离线评估不受影响。

**待决问题（未运行，超出论文协议）：** 在 SuperMimic 那样宽（2048）的网络上，PPO-Sim 的自适应学习率从第 2 小时起一直停在下限 1e-5。重新调参的基线（提高学习率下限，或使用 BeyondMimic 原本的 512-256-128 网络）可能得分更高；留给用户决定。

## 节点 7：S5-lite 时域与 critic 消融（论文 §4.3、图 4b/c），运行前计划（2026-12-05）

- **规模缩减：** 论文在全部 40 段 LAFAN1 上扫描 H；在这里跑 6 个以上 40 段的运行负担不起，因此改用**单个片段 `walk1_subject1`**（即 S2 的设置，约 2 小时达到训练归一化回报 0.82）。结果展示的是单片段上的规律，而不是论文 40 段上的数值。
- **网格：** H ∈ {8, 16, 32} × {带 critic, 不带 critic}，共 6 个运行，每个墙钟预算 2 小时，其余与 S2-r1 完全相同（2048 个环境，回放池每环境 1000 步，世界模型每次 10 x 2048 个窗口，1024 条轨迹，TF32，compile）。不带 critic 时目标是 H 步按生存权重加权的 reward 之和（不做自举）；critic 仍会创建，但不使用。
- **调度：** 显存允许时两个一组同时运行；每次启动前检查 `torch.cuda.mem_get_info`，保证 GPU 总占用（含 AMP 的多种子运行）不超过约 14 GiB，否则等待。分组：(H32 带 critic, H8 带 critic)、(H32 不带 critic, H8 不带 critic)、(H16 带 critic, H16 不带 critic)。不同运行面对的 GPU 竞争不同，所以除墙钟时间外也报告达到 0.82 所需的迭代次数。
- **调度调整（22:56）：** 由于 AMP 持续稳定地占用 GPU，H32 带 critic 的运行进入稳定状态后空闲显存为 4.49 GiB，而 H8 约需 3.8 GiB（环境加回放池约 2.8 GiB，再加 BPTT），会超过 14 GiB 的上限。因此把固定配对的驱动脚本换成队列调度（最多同时 2 个运行，`空闲 ≥ 所需 + 1.6 GiB` 时启动），顺序为：H32 带 critic（已在运行）、H8 带 critic、H16 带 critic、H16 不带 critic、H8 不带 critic、H32 不带 critic。AMP 运行期间，这些运行实际上基本是依次进行的。
- **每个运行报告：** 最终训练归一化回报；达到训练归一化回报 0.82 所需的墙钟时间和迭代次数（或“未达到”）；结束时从第一帧开始的确定性评估（16 个起点）。
- **预期规律（论文）：** 不带 critic 时 H ≤ 16 失败；带 critic 的 H = 16 约等于不带 critic 的 H = 32；带 critic 的 H = 32 最快。
- **S5-lite 之后：** 从 `results/s3_r1/model_32924.pt` 续训 S3（回放池从头重新预热，优化器和归一化器恢复），直到周一 07:00 左右，每小时保存快照，墙钟时间和更新轮数从 S3 开始时累计；之后在 40 段片段上评估所有快照。

### S5-lite 结果（2026-12-06，单片段 `walk1_subject1`，每个 2 小时，单个种子）

| 运行 | 迭代次数 | 更新轮数 | 最终训练归一化回报 | 达到 0.82（迭代次数 / 墙钟时间） | 每 100 次迭代秒数 | 确定性评估第一帧（步数，归一化回报） | 16 个起点（平均归一化回报，到达末尾数） |
|------|---------|---------|-------------------|----------------------------------|------------------|--------------------------------------|----------------------------------------|
| H32 带 critic | 9,500 | 1,898 | 0.840 | 8,400 / 1.72 小时 | 75 | 13065/13065，0.887 | 0.861，16/16 |
| H16 带 critic | 9,800 | 1,958 | 0.824 | 8,900 / 1.80 小时 | 73 | 13065/13065，0.833 | 0.799，15/16 |
| H8 带 critic | 10,900 | 2,178 | 0.649 | 未达到（最高 0.668） | 66 | 13065/13065，0.695 | 0.668，16/16 |
| H32 不带 critic | 12,300 | 2,458 | 0.859 | 7,200 / 1.25 小时 | 58 | 13065/13065，0.891 | 0.897，16/16 |
| H16 不带 critic | 10,200 | 2,038 | 0.153 | 未达到（最高 0.156） | 71 | 465/13065，0.032 | 0.022，0/16 |
| H8 不带 critic | 12,000 | 2,398 | 0.095 | 未达到（最高 0.097） | 60 | 80/13065，0.005 | 0.010，0/16 |

- **与论文一致：** 不带 critic 时 H ≤ 16 失败（0.15 和 0.10，评估中几秒内就摔倒）；带 critic 时 H = 16 能训练成功（8.9k 次迭代达到 0.82），与带 critic 的 H = 32（8.4k）和不带 critic 的 H = 32（7.2k）接近。critic 让短时域能够奏效：带 critic 的 H16 远好于不带 critic 的 H16，带 critic 的 H8（0.65）远好于不带 critic 的 H8（0.10）。
- **与论文不同：** 这里带 critic 的 H = 32 并不是最快的；不带 critic 的 H = 32 最先达到 0.82，而且按迭代次数也更快（7.2k 对 8.4k），不只是墙钟时间。只有一个种子、一个片段，这个差距在预期的波动范围内；论文也指出 critic 的主要作用在想象窗口之外（受推后的恢复），而这次的名义跟踪测试没有考察这一点。
- **GPU 竞争：** 各运行之间以及与 AMP 的重叠情况不同（每 100 次迭代 58 到 75 秒）；不带 critic 的 H32 在最后基本独占 GPU。按迭代次数比较更公平。
- 所有运行的严格差距每步 reward 差都在 -0.02 到 0.07 之间（没有模型被钻空子），包括失败的不带 critic 的运行（模型本身是准确的，问题出在短视的短时域目标）。

### S3 续训结果（2026-12-07）：SuperMimic 在全部 40 段上达到 0.82

从 10.0 小时时的 `model_32924.pt` 续训，一直跑到累计训练墙钟 32.9 小时（S5-lite 期间不计入；AMP 结束后 GPU 基本由我们独占，所以续训阶段的迭代速度比前 10 小时快）。最终：188,863 次迭代，37,769 轮更新。没有 NaN/inf，世界模型没有发散。

在全部 40 段片段上从第一帧开始的确定性评估（每小时快照；前 10 小时的结果见上文）：

| 累计墙钟时间（小时） | 10 | 12 | 14 | **15** | 16 | 18 | 20 | 24 | 28 | 32.9（最终） |
|---|---|---|---|---|---|---|---|---|---|---|
| 迭代次数 | 32.9k | 46.4k | 59.9k | 66.5k | 73.9k | 87.5k | 100.5k | 127.2k | 154.6k | 188.9k |
| 更新轮数（约） | 6.6k | 9.3k | 12.0k | 13.3k | 14.8k | 17.5k | 20.1k | 25.4k | 30.9k | 37.8k |
| 归一化回报 | 0.734 | 0.775 | 0.798 | **0.823** | 0.826 | 0.843 | 0.846 | 0.858 | 0.860 | **0.882** |
| 到达末尾的片段数 | 36/40 | 37/40 | 38/40 | **40/40** | 40/40 | 40/40 | 40/40 | 40/40 | 40/40 | 40/40 |

- **在累计墙钟 15.0 小时、第 66,528 次迭代、约 1.33 万轮更新时首次达到 0.82**（论文：H100 上 1.2 小时）。从 18 小时起，每个快照都在 0.84 及以上，除 21 小时时有一次回落（39/40）外，40 段全部跟踪到末尾。
- **最终（32.9 小时）：0.882，没有失败的片段（40/40 到达末尾）。** 得分最低的片段为 0.84：`fight1_subject2`、`sprint1_subject4`、`run2_subject4`、`dance1_subject2`、`fallAndGetUp2_subject3`。平均连杆位置误差 0.032 m。
- 结束时的训练信号：世界模型在策略数据上的 Loss/state 为 0.0066（论文的 8 步误差区间为 0.007 到 0.011，在 12.9 万段动作上测得）；训练归一化回报 0.857（在 18.2 小时首次 ≥ 0.82）；严格差距每步 reward 差 0.01 到 0.03（满分 5.0），32 步后最终状态误差 0.10 到 0.14。
