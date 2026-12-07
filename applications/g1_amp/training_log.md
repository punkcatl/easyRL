# G1 AMP Training Log

Paper-faithful AMP reproduction on Unitree G1 (mjlab). Design: `docs/design/amp/spec.md`, plan: `docs/design/amp/plan.md`. Every round is logged here **before** it starts.

## Data (Task 2, 2026-12-04)

**Source:** LAFAN1 G1 retargeting (`lvhaidong/LAFAN1_Retargeting_Dataset`, folder `g1/`), 40 CSV clips at 30 fps. License CC BY-NC-ND 4.0: stored outside the repository.

| Location | Content |
|----------|---------|
| `~/Desktop/myRL/data/lafan1_g1/raw/` | 40 original CSVs (87 MB) |
| `~/Desktop/myRL/data/lafan1_g1/npz/` | 40 mjlab motion npz files at 50 Hz |

**Conversion:** `python -m g1_amp.motion.convert_lafan`. Reproduces mjlab's `csv_to_npz.py` (30 → 50 fps lerp/slerp, `torch.gradient` velocities, SO(3) central difference) and computes body states with plain MuJoCo on mjlab's G1 tracking scene. A test checks body poses and velocities against an mjlab (mujoco-warp, CPU) simulation to within 2e-4. All 40 clips convert in about 30 s.

**Total duration: 2.451 h**, matching the 2.45 h of LAFAN1 used in the SuperMimic paper. Clips with the same take name have identical lengths across subjects.

**Root speed** (horizontal pelvis speed, 1 s moving average, m/s):

| Clip | Duration (s) | Mean | p10 | p50 | p90 | Max |
|------|--------------|------|-----|-----|-----|-----|
| run1_subject2 | 237.8 | 1.21 | 0.21 | 1.11 | 2.25 | 3.23 |
| run1_subject5 | 237.8 | 1.53 | 0.89 | 1.52 | 2.27 | 3.26 |
| run2_subject1 | 244.8 | 1.39 | 0.32 | 1.43 | 2.40 | 3.73 |
| run2_subject4 | 244.8 | 1.51 | 0.50 | 1.43 | 2.63 | 3.94 |
| sprint1_subject2 | 273.1 | 0.97 | 0.06 | 0.36 | 3.00 | 3.98 |
| sprint1_subject4 | 273.1 | 0.96 | 0.01 | 0.23 | 3.30 | 4.34 |
| walk1_subject1 | 261.3 | 0.51 | 0.18 | 0.42 | 1.12 | 1.49 |
| walk1_subject2 | 261.3 | 0.77 | 0.15 | 0.81 | 1.25 | 1.65 |
| walk1_subject5 | 261.3 | 0.77 | 0.24 | 0.86 | 1.13 | 1.38 |
| walk2_subject1 | 238.2 | 0.56 | 0.12 | 0.50 | 1.09 | 2.42 |
| walk2_subject3 | 238.2 | 0.48 | 0.09 | 0.39 | 0.92 | 2.48 |
| walk2_subject4 | 238.2 | 0.50 | 0.20 | 0.46 | 0.88 | 2.09 |
| walk3_subject1 | 246.6 | 0.31 | 0.09 | 0.29 | 0.55 | 0.76 |
| walk3_subject2 | 246.6 | 0.63 | 0.10 | 0.65 | 1.12 | 2.10 |
| walk3_subject3 | 246.6 | 0.23 | 0.08 | 0.23 | 0.38 | 0.73 |
| walk3_subject4 | 246.6 | 0.51 | 0.05 | 0.50 | 0.78 | 2.74 |
| walk3_subject5 | 246.6 | 0.71 | 0.19 | 0.76 | 1.14 | 1.47 |
| walk4_subject1 | 163.9 | 0.33 | 0.07 | 0.34 | 0.56 | 0.72 |

**Proposed clip selection (to confirm at review):**

- **E1 (single-clip imitation):** `walk1_subject5`, the steadiest walk (median 0.86 m/s, p10–p90 0.24–1.13 m/s).
- **E2 (Target Heading):** walk1–walk4 and run1–run2, 16 clips, about 64 min. Sprint is left out: its p90 is 3.0–3.3 m/s and its peak 4.3 m/s, well beyond the G1.
- **Target speed `v*`:** `[0.5, 2.0] m/s`. Walking covers the low end, running (median 1.1–1.5, p90 2.2–2.6 m/s) covers the high end.

## Implementation Decisions (Milestones 1–2)

| Item | Decision | Reason |
|------|----------|--------|
| Key bodies in Phi | 4 end-effectors: ankle roll links and wrist yaw links | AMP §5.3 "hands and feet"; mjlab's G1 has no head body |
| Root tilt in Phi | **On** (`include_root_tilt`, 6D normal-tangent) | §5.3 "local rotation of each joint" includes the root free joint, whose rotation in the heading frame is the tilt; without it D cannot see leaning or falling |
| Root height in Phi | Off (`include_root_height`) | Not in the §5.3 list. `variant="mimickit"` turns it on |
| Phi dimension | 82 (6 tilt + 3 + 3 + 29 + 29 + 4×3) | |
| D input normalization | Running mean/std over dataset **and** policy transitions, updated after the iteration's style rewards and before the D update; gradient penalty w.r.t. normalized inputs | Not in the paper; authors' code normalizes. Using both distributions keeps them on a common bounded scale |
| Policy observation | §6.1 link state in the heading frame: 29 relative link positions, 30 × 6D rotations, 30 × linear and angular velocities (447) + goal (3) | Root's own relative position is always zero and omitted. No explicit root height (not in the paper text) |
| Policy / value input normalization | Running mean/std, updated at the end of each iteration | Not in the paper; updating after PPO keeps rollout log-probs and values consistent with the update |
| Early termination | Contact between the ground and any body except the ankle roll/pitch links | §6.3 |
| RSI | 100% of resets from random motion frames | §6.3; the paper has no default-pose fraction |
| Terminal transitions | `auto_reset=False`: Phi(s') and the bootstrap value use the pre-reset state | Avoids pairing a terminal state with the post-reset RSI state |
| Time-out vs. termination | Time-out bootstraps from V(s_T); termination does not | |
| Replay buffer input | 4096 random transitions per iteration into a 1e5 buffer | Paper: 4096 samples per iteration and a 1e5 buffer (~25 iterations of history) |
| Task reward scale | `scale_rewards_by_dt=False` | Eq. 11 in [0, 1], same scale as Eq. 7 |
| Optimizers | SGD, momentum 0.9; actor 1e-4, critic 1e-4, D 2.5e-4; fixed σ = 0.05 | GPU-scale values from MimicKit (spec §6.2) |
| PPO clip | 0.02 (paper) → **0.2 from E1-r2** (see E1-r1/E1-r2) | **Smoke run shows clip fraction ≈ 0.95**: with σ = 0.05 and 29 action dims, almost every sample leaves the ±2% ratio band after the first minibatch. Keep 0.02 for the first E1 run and compare with 0.2 (MimicKit) if learning stalls |

## Rounds

### E1-r1: single-clip imitation (logged 2026-12-04, before launch)

| Setting | Value |
|---------|-------|
| Run tag / output | `e1_r1` → `results/e1_r1/` (log `train.log`, TensorBoard `tb/`, checkpoints every 200 iterations) |
| Clip | `walk1_subject5` (261 s, median 0.86 m/s) |
| Rewards | `w_G = 0`, `w_S = 1` (style only), γ = 0.95 (Table 4, single-clip imitation) |
| Variant | `paper`: LSGAN (Eq. 6), style reward Eq. 7, gradient penalty on dataset samples, `w_gp = 10`, Phi with root tilt (82-D) |
| PPO | clip **0.02** (paper), GAE λ = 0.95, 5 epochs × 4 minibatches, no gradient clipping, advantages normalized |
| Optimizers | SGD momentum 0.9; actor 1e-4, critic 1e-4, D 2.5e-4; fixed σ = 0.05 |
| D | K = 4096 dataset + 4096 replay samples per step, `samples / K` steps per iteration, replay 1e5 with 4096 pushes per iteration |
| Envs / rollout | 4096 envs × 32 steps = 131k samples per iteration (reduce if the dry run shows memory or throughput problems) |
| Precision | TF32 matmuls enabled |
| Budget | 3600 iterations ≈ 3 h (from the dry run) |
| Dry run (20 iterations, 4096 envs) | 3.0 s per iteration, peak GPU memory 1.64 GiB. D separates the two distributions within 2 iterations (accuracy demo/agent 1.00/0.96–1.00), style reward falls from 0.76 to 0.11, episode length flat at ~42 steps (0.84 s), clip fraction ~0.38. Watched at ~200 iterations: if style reward stays near 0 with flat episode length, stop and decide (D steps per iteration = 32 at lr 2.5e-4 may be too strong vs. the paper's ~16 steps at 1e-5) |
| Expected | Episode length rises from ~1 s (untrained falls) toward the 10 s limit; style reward rises from ~0.75; D accuracy stays well below 1.0 |
| Pass criterion (spec §7 E1) | The G1 walks continuously in the clip's style for a 10 s episode without falling; D accuracy clearly below 100% (not collapsed) |
| Red flags | D accuracy → 1.0 with style reward → 0; clip fraction ≈ 1 with flat episode length after ~500 iterations (then relaunch with clip 0.2, logged as a deviation); NaNs |

**E1-r1 result (stopped at iteration 218, ~13 min; last checkpoint `model_200.pt`): red flag, policy stalled at initialization.**

| Iteration | Style reward | D acc demo/agent | D loss | Grad penalty | Episode length (steps) | Clip fraction |
|-----------|--------------|------------------|--------|--------------|------------------------|---------------|
| 1 | 0.757 | 0.97 / 0.53 | 1.459 | 0.0117 | 29.7 | 0.34 |
| 25 | 0.099 | 1.00 / 1.00 | 0.194 | 0.0283 | 41.8 | 0.52 |
| 50 | 0.084 | 1.00 / 1.00 | 0.160 | 0.0238 | 41.6 | 0.53 |
| 100 | 0.072 | 1.00 / 1.00 | 0.131 | 0.0199 | 41.6 | 0.44 |
| 150 | 0.068 | 1.00 / 1.00 | 0.114 | 0.0177 | 42.0 | 0.46 |
| 200 | 0.062 | 1.00 / 1.00 | 0.103 | 0.0161 | 41.7 | 0.31 |

- Iteration time 3.0–4.2 s, peak GPU memory 1.64 GiB. No NaNs.
- Evaluation of `model_200.pt` (64 deterministic episodes): survival 0%, mean episode 0.79 s, D accuracy 1.00 / 1.00.
- **Diagnosis:** the policy has not moved from its initialization. The actor output-layer mean |W| is 0.00511, the same as at initialization (uniform ±0.01 → 0.005), and the mean action is 0.019, below the fixed σ = 0.05. The robot holds the default pose and falls from the RSI walking states. D separating the data is a consequence, not the cause.
- **Likely cause:** policy step size. With σ = 0.05 over 29 dimensions the log-probability is very sensitive, so ~40% of samples leave the ±2% band of clip 0.02 and the remaining gradient is small at SGD 1e-4. MimicKit's GPU configuration uses clip 0.2 and 40 actor steps of 16384 samples per iteration (we use 20 steps of 32768).
- This is outside the pre-agreed clip fallback (that one assumed D not collapsed), so no relaunch was made. Decision: option A (E1-r2 below).

### E1-r2: single-clip imitation, PPO clip 0.2 (logged 2026-12-04, before launch)

**Single change vs. E1-r1:** PPO clip 0.02 → **0.2**. Everything else is identical (clip `walk1_subject5`, `w_G = 0`, γ = 0.95, variant `paper`, 4096 envs × 32 steps, SGD momentum 0.9 with lrs 1e-4 / 1e-4 / 2.5e-4, σ = 0.05, TF32, 3600-iteration budget, checkpoints every 200). Output `results/e1_r2/`. Logging adds the actor output-layer mean |W| (init ≈ 0.005) and the mean |action|; this does not change training.

**Why (coordinator decision, option A):** with a fixed σ = 0.05 over 29 dimensions, a mean shift of about 2e-4 per dimension already moves log π by about 0.02, so the probability ratio leaves the ±2% band after the first minibatch (the 34% clip fraction at iteration 1 of E1-r1 confirms it). Clip 0.02 therefore caps the policy at roughly 1e-4 to 1e-3 action change per iteration and effectively freezes it. The paper's 0.02 was paired with its own hand-set Σ, whose value is not reported; with MimicKit's σ = 0.05 the paper value does not transfer. D saturation (1.0/1.0) in E1-r1 was a consequence of the frozen policy, not its cause. Recorded as a necessary deviation in `docs/deviations.md`.

**Expected:** within ~100–200 iterations the actor output-layer |W| moves away from 0.005 and episode length starts to rise; once the policy moves, D accuracy drops below 1.0 and the style reward recovers. Checks at ~100 and ~300 iterations. **Stop rule:** if episode length is still flat after ~400 iterations, stop and report (no other change on our own; option B would be next). Pass criterion unchanged (spec §7 E1).

**E1-r2 result (stopped at iteration 410 by the stop rule, ~23 min; last checkpoint `model_400.pt`): policy moves, but episode length stays flat.**

| Iteration | Style reward | D acc demo/agent | D loss | Grad penalty | Episode length | Clip fraction | Approx KL | Output-layer mean abs(W) |
|-----------|--------------|------------------|--------|--------------|----------------|---------------|-----------|-----------------------|
| 1 | 0.757 | 0.97 / 0.54 | 1.459 | 0.0117 | 29.7 | 0.015 | 0.0020 | 0.00499 |
| 100 | 0.116 | 1.00 / 1.00 | 0.154 | 0.0234 | 41.8 | 0.095 | 0.0070 | 0.00548 |
| 200 | 0.096 | 1.00 / 1.00 | 0.142 | 0.0223 | 42.4 | 0.093 | 0.0070 | 0.00629 |
| 300 | 0.098 | 1.00 / 1.00 | 0.144 | 0.0228 | 42.7 | 0.092 | 0.0072 | 0.00721 |
| 400 | 0.099 | 1.00 / 1.00 | 0.158 | 0.0247 | 42.5 | 0.098 | 0.0072 | 0.00820 |

- Mean episode length: 41.7 steps over iterations 1–100, 42.4 over 301–400. Iteration time 3.1–3.5 s, 1.64 GiB, no NaNs.
- The policy does move now: output-layer weights grow steadily (+64% by iteration 400), clip fraction ~0.1 and KL ~0.007 are healthy. The style reward stopped falling (~0.10, vs. 0.06 in E1-r1) and D loss and gradient penalty rise slowly, so D's task is getting slightly harder. But the movement is too slow to change behavior within 400 iterations.
- Evaluation of `model_400.pt` (64 episodes): survival 0%, mean episode 0.81 s, D accuracy 1.00 / 1.00.
- **New finding, action parameterization:** MimicKit's policy acts in a *normalized* action space: target = a × 1.4 × max(abs(joint limit)) per joint (its `_build_action_bounds_pos` and action normalizer). Its σ = 0.05 therefore means about 0.16 rad of exploration per joint (median over the G1's 29 joints). We copied σ = 0.05 but act in mjlab units, target = default + a × `G1_ACTION_SCALE` (0.25 × effort / stiffness), so our σ is only about 0.022 rad (median): **about 7× less exploration** (11× at the knee), and each unit of policy output moves the joints about 7× less. This likely explains why the policy learns so slowly even with clip 0.2.
- Stopped per the stop rule; no other change made. Decision: option D1 (E1-r3 below).

### E1-r3: single-clip imitation, MimicKit action parameterization (logged 2026-12-04, before launch)

**Single change vs. E1-r2:** action parameterization D1 (`--action-param mimickit`, now the default). PD target per joint `q_tgt = a · 1.4 · max(|q_low|, |q_high|)`, zero-centered (no default-pose offset), with the model's hard joint ranges (XML `jnt_range`, not mjlab's 0.9 soft limits). σ = 0.05 stays, now in this normalized space. Everything else as E1-r2: clip 0.2, `walk1_subject5`, `w_G = 0`, γ = 0.95, variant `paper`, 4096 envs × 32 steps, SGD momentum 0.9 with lrs 1e-4 / 1e-4 / 2.5e-4, TF32, checkpoints every 200. Output `results/e1_r3/`.

**Why (coordinator decision, option D1):** the paper defines actions as PD target joint positions without an offset, and a σ copied from MimicKit only has meaning in MimicKit's action units. D2 (rescaling σ only) would fix the exploration size but not the joint displacement per unit of policy output. Recorded in `docs/deviations.md`.

**Per-joint scale (1.4 · max|limit|, rad) and resulting σ in rad:** hips pitch/roll/yaw 4.03 / 4.15 / 3.86 (σ 0.20 / 0.21 / 0.19); knee 4.03 (0.20); ankle pitch/roll 1.22 / 0.37 (0.061 / 0.018); waist yaw/roll/pitch 3.67 / 0.73 / 0.73 (0.18 / 0.036 / 0.036); shoulder pitch/roll/yaw 4.33 / 3.15 / 3.67 (0.22 / 0.16 / 0.18); elbow 2.93 (0.15); wrist roll/pitch/yaw 2.76 / 2.26 / 2.26 (0.14 / 0.11 / 0.11). Median σ 0.16 rad vs. 0.022 rad before. Note: with the near-zero initial policy output, the initial target pose is the all-zero pose (straight legs), as in MimicKit.

**Cheap validation (~150 iterations), pass signal:** episode length clearly rising (mean > 60 steps by iteration 150) or D accuracy on agent samples dropping below 1.0. If it passes, the same run continues to the E1 pass criterion or ~3 h (3600 iterations), then evaluation and video. If it fails, stop and report.

**E1-r3 validation at iteration 150: passed** (D accuracy on agent samples 0.97–0.99 from iteration 2 on; episode length rising 41.7 → 51.2 steps). Continuing the same run.

| Iteration | Style reward | D acc demo/agent | D loss | Grad penalty | Episode length | Clip fraction | Approx KL | Output-layer mean abs(W) |
|-----------|--------------|------------------|--------|--------------|----------------|---------------|-----------|-----------------------|
| 1 | 0.773 | 0.96 / 0.62 | 1.325 | 0.0135 | 29.0 | 0.031 | 0.0035 | 0.00499 |
| 10 | 0.211 | 1.00 / 0.99 | 0.236 | 0.0287 | 41.7 | 0.223 | 0.0181 | 0.00499 |
| 50 | 0.434 | 1.00 / 0.99 | 0.356 | 0.0389 | 43.8 | 0.179 | 0.0130 | 0.00520 |
| 100 | 0.409 | 1.00 / 0.99 | 0.622 | 0.0584 | 46.1 | 0.113 | 0.0084 | 0.00558 |
| 150 | 0.356 | 1.00 / 0.99 | 0.641 | 0.0595 | 51.2 | 0.065 | 0.0059 | 0.00595 |

Unlike E1-r1/r2 the style reward recovers (0.18 → 0.43 by iteration 60) and D loss rises from 0.24 to 0.64: D can no longer separate the two distributions easily.

**E1-r3 result at ~3 h (iteration 2800; the run keeps going to 3600 in the background, `model_final.pt` will appear at the end).** From iteration ~2650 on, iterations slowed from ~3.3 s to 6.5–8 s because fork B's SuperMimic jobs share the GPU.

Training curve (32-step rollouts, stochastic policy):

| Iteration | Style reward | D acc demo/agent | D loss | Grad penalty | Episode length (steps) | Terminations per iteration |
|-----------|--------------|------------------|--------|--------------|------------------------|----------------------------|
| 150 | 0.356 | 1.00 / 0.99 | 0.641 | 0.0595 | 51 | 2584 |
| 360 | 0.265 | 1.00 / 0.99 | 0.467 | 0.0508 | 66 | 2021 |
| 561 | 0.250 | 1.00 / 1.00 | 0.412 | 0.0454 | 136 | 881 |
| 762 | 0.231 | 1.00 / 1.00 | 0.385 | 0.0433 | 187 | 671 |
| 1008 | 0.225 | 1.00 / 1.00 | 0.368 | 0.0420 | 268 | 333 |
| 1498 | 0.210 | 1.00 / 1.00 | 0.344 | 0.0427 | 299 | 317 |
| 2004 | 0.183 | 1.00 / 1.00 | 0.333 | 0.0433 | 250 | 431 |
| 2499 | 0.182 | 1.00 / 1.00 | 0.321 | 0.0428 | 324 | 223 |
| 2800 | 0.17 | 1.00 / 1.00 | 0.32 | 0.043 | ~300–360 | ~200–280 |

Deterministic evaluation (policy mean, 256 episodes of 10 s from RSI states):

| Checkpoint | Survival (full 10 s) | Mean episode | D acc on agent / demo |
|------------|----------------------|--------------|-----------------------|
| 800 | 61.7% | 7.32 s | 0.014 / 1.00 (64 eps) |
| 1200 | 69.9% | 7.99 s | 0.014 / 1.00 (64 eps) |
| 1600 | 39.1% | 6.59 s | 0.016 / 1.00 |
| 2000 | 27.3% | 5.78 s | — |
| **2400** | **73.0%** | **8.09 s** | 0.008 / 1.00 |
| 2800 | 53.5% | 7.54 s | 0.012 / 1.00 |

- **The policy learned to walk in the clip's style:** from ~0.8 s (E1-r1/r2) to 73% of 10 s episodes survived at the best checkpoint. Video of `model_2400.pt`: `results/e1_r3/play_model_2400.mp4` (20 s, upright walking).
- **D is not collapsed on the actual policy motion:** on deterministic rollouts D classifies only ~1% of policy transitions as policy (it scores them like data), while training-time accuracy ≈ 1.0 comes from the σ = 0.05 exploration noise, which makes noisy transitions easy to spot. The style reward (~0.17–0.25) never fell to 0.
- **Pass criterion only partly met:** 10 s episodes are walked without falling in up to 73% of RSI starts, but survival oscillates strongly between checkpoints (27–73%), so the policy is not yet reliably at 100%. Failures are spread uniformly over the clip (512-episode breakdown by RSI start time: 20–65% failure per 20 s window at iteration 2800; median time-to-fall 5.4 s), i.e., general robustness rather than one bad segment.
- Other metrics at iteration 2400: joint-velocity smoothness 0.22, upper-body amplitude 0.43 rad.

**E1 final (run finished at iteration 3600; `model_final.pt` = `model_3600.pt`). Verdict: PARTIALLY PASSED.**

| Checkpoint | 800 | 1200 | 1600 | 2000 | 2400 | 2800 | 3000 | 3200 | 3400 | **3600** |
|------------|-----|------|------|------|------|------|------|------|------|----------|
| Survival, 10 s (256 eps) | 61.7% | 69.9% | 39.1% | 27.3% | 73.0% | 53.5% | 29.7% | 55.5% | 57.8% | **72.7%** |
| Mean episode (s) | 7.32 | 7.99 | 6.59 | 5.78 | 8.09 | 7.54 | 5.97 | 7.35 | 7.73 | **8.43** |
| D acc on agent | 0.014 | 0.014 | 0.016 | — | 0.008 | 0.012 | 0.020 | 0.012 | 0.011 | **0.007** |

- **Best checkpoint: `model_3600.pt`** (survival 72.7%, tied with 2400's 73.0%, but the longest mean episode 8.43 s and the lowest D accuracy on agent samples). Videos: `results/e1_r3/play_model_3600.mp4` (20 s, auto-reset) and `results/e1_r3/play_model_3600_single.mp4` (one episode without auto-reset, 20 s limit; recording stops at the first fall). In this episode the G1 walks upright for 17.4 s before falling.
- **Core claim holds:** AMP learns to move in the clip's style from the discriminator reward alone (w_G = 0, no phase, no target pose). On the deterministic policy D is not collapsed: it scores ~99% of policy transitions like data (accuracy on agent ≈ 0.01).
- **Not met:** reliable 10 s survival. Survival oscillates between 27% and 73% across checkpoints, with no upward trend after iteration ~1200.
- **Open issue, probable cause:** (1) D dominance on *noisy* transitions: training rollouts carry the fixed σ = 0.05 exploration noise, D separates them almost perfectly (training accuracy ≈ 1.0) and the style reward slowly falls (0.43 at iteration 60 → 0.17 at 2800), so the reward signal the policy sees comes mostly from noise-level differences; (2) constant GPU-scale learning rates (no decay), which keep the policy moving around a good region instead of settling. Candidate fixes for later (not tried): learning-rate decay, or feeding D fresh rollout samples as MimicKit does.

### E2-r1: Target Heading with the locomotion set (logged 2026-12-04, before launch)

| Setting | Value |
|---------|-------|
| Run tag / output | `e2_r1` → `results/e2_r1/` (checkpoints every 200, TensorBoard) |
| Data | 16 clips: walk1–walk4 (12 clips) + run1–run2 (4 clips), 64.3 min; sprint excluded |
| Task | Target Heading, Eq. 11 with whole-body COM velocity, v* ∈ [0.5, 2.0] m/s, direction uniform, resampled per episode |
| Rewards | `w_G = w_S = 0.5` (Eq. 4), γ = 0.99 (Table 4, tasks) |
| Algorithm | **Identical to E1-r3** so E1 and E2 stay comparable: action parameterization D1 (MimicKit, σ = 0.05 in normalized space), PPO clip 0.2, GAE λ = 0.95, 5 epochs × 4 minibatches, SGD momentum 0.9 with lrs 1e-4 / 1e-4 / 2.5e-4, D variant `paper` (LSGAN, GP on data, `w_gp = 10`, K = 4096, 32 D steps per iteration, replay 1e5 with 4096 pushes per iteration), Phi with root tilt (82-D), TF32 |
| Envs / rollout | 4096 envs × 32 steps; expected memory ~1.7 GiB (limit ~3 GiB, GPU shared with fork B) |
| Budget | ~6 h wall clock (iteration budget 6000; GPU sharing makes iterations 3–8 s) |
| Checks | ~500 and ~1500 iterations: task reward rising, style reward not → 0, episode length rising |
| Allowed change | Only if E2-r1 clearly oscillates like E1 after the policy learns, and only after ~3 h: E2-r2 with a decay of all three learning rates to 0.1× over the run (one change, logged first) |
| Expected (paper §8.2, Table 1) | High normalized task return; gait changes with v*: walking at low speeds, jogging/running at higher speeds; transitions emerge without explicit clip selection |
| Pass criterion (spec §7 E2) | Normalized task return trend comparable to the paper's Table 1; stride frequency and flight-phase fraction increase with the target-speed bin |

**E2-r1 result (stopped at iteration 4170 after ~4.6 h because all metrics had plateaued since ~2400; best checkpoint `model_4000.pt`). Verdict: PASSED.** No oscillation like E1 (survival 93–95% at every checkpoint from 1400 on), so E2-r2 (learning-rate decay) was not needed.

Training curve (stochastic policy):

| Iteration | Task reward | Style reward | D loss | Episode length (steps) | Terminations per iteration |
|-----------|-------------|--------------|--------|------------------------|----------------------------|
| 1 | 0.649 | 0.707 | 1.477 | 24 | 1052 |
| 164 | 0.657 | 0.301 | 0.511 | 50 | 2543 |
| 404 | 0.789 | 0.243 | 0.402 | 329 | 161 |
| 489 | 0.867 | 0.245 | 0.405 | 392 | 84 |
| 794 | 0.932 | 0.217 | 0.387 | 407 | 66 |
| 1467 | 0.946 | 0.241 | 0.392 | 465 | 22 |
| 2500 | 0.961 | 0.230 | 0.381 | — | — |
| 4153 | 0.967 | 0.266 | 0.412 | — | — |

Deterministic evaluation (256 episodes; 512 for the final rows). Speed bins are v* ∈ [0.5, 1.0), [1.0, 1.5), [1.5, 2.0] m/s. Gait statistics use debounced foot contact (single-step contact flicker removed, 60 ms minimum phase):

| Checkpoint | Survival | Norm. task return | Return per bin | Stride frequency per bin (Hz) | Flight fraction per bin | D acc agent |
|------------|----------|-------------------|----------------|-------------------------------|-------------------------|-------------|
| 800 | 83.2% | 0.771 | 0.777 / 0.806 / 0.744 | 1.32 / 1.19 / 1.32 | 0.057 / 0.076 / 0.060 | 0.316 |
| 1400 (512) | 92.4% | 0.867 | 0.907 / 0.862 / 0.835 | 1.14 / 1.21 / 1.48 | 0.051 / 0.073 / **0.176** | 0.110 |
| 2000 | 93.0% | 0.891 | 0.925 / 0.896 / 0.863 | 1.15 / 1.07 / 1.19 | 0.043 / 0.068 / 0.072 | 0.139 |
| 2400 | 93.4% | 0.889 | 0.924 / 0.888 / 0.863 | 1.15 / 1.11 / 1.38 | 0.031 / 0.069 / 0.086 | 0.032 |
| 2800 | 94.1% | 0.884 | 0.936 / 0.861 / 0.861 | 1.17 / 1.06 / 1.34 | 0.026 / 0.067 / 0.061 | 0.016 |
| 3200 | 94.5% | 0.904 | 0.913 / 0.878 / 0.914 | 1.22 / 1.15 / 1.27 | 0.037 / 0.061 / 0.062 | 0.020 |
| 3600 | 94.1% | 0.899 | 0.913 / 0.890 / 0.893 | 1.30 / 1.23 / 1.27 | 0.047 / 0.061 / 0.070 | 0.015 |
| **4000 (512)** | **94.7%** | **0.918** | 0.924 / 0.903 / 0.923 | 1.13 / 1.10 / 1.32 | 0.040 / 0.053 / 0.081 | 0.020 |

`model_4000` also: mean episode 9.49 s, velocity-tracking error 0.40 m/s (COM velocity vs. v*·d*), joint-velocity smoothness 0.48, upper-body amplitude 0.66 rad.

**Comparison with the paper (Table 1, §8.2):**
- Normalized task return: **0.918** (one seed, 512 episodes) vs. the paper's **0.90 ± 0.01** for the Humanoid Target Heading task with its Locomotion dataset (3 seeds × 32 episodes). The paper's walk-only and run-only priors reach 0.46 and 0.63. The overall level matches.
- Gait vs. speed: flight-phase fraction rises monotonically with the target-speed bin at every checkpoint, and the top bin has the highest stride frequency. The clearest transition is at iteration 1400 (flight 5% → 7% → 18%, stride 1.14 → 1.48 Hz); later checkpoints trade some flight for higher task return (top-bin flight ~6–9%). The paper reports walking around 1 m/s, jogging around 2.5 m/s and running near 4.5 m/s; our v* tops out at 2.0 m/s (G1 and data limits), right at the human walk–run transition, so a partial transition is the expected outcome in this range.
- D is not collapsed on the deterministic policy (accuracy on agent samples 0.02 at iteration 4000).
- Videos: `results/e2_r1/play_model_4000.mp4` (20 s, random v*), `play_model_4000_single.mp4` (one 20 s episode, no auto-reset), `play_model_4000_v0.6.mp4` and `play_model_4000_v1.9.mp4` (one episode each with v* fixed at 0.6 and 1.9 m/s).
- Video check: the single 20 s episode ends by time-out (no fall), and both fixed-speed episodes last the full 10 s. At v* = 0.6 the G1 walks upright with the arms hanging; at v* = 1.9 it leans forward, swings bent arms and takes long strides (jog/run posture), with the target and actual velocity arrows nearly overlapping.
- Metric fix during E2: raw foot-contact flags flicker for single control steps, which inflated stride frequency to 2–3 Hz. `metrics.debounce_contact` (60 ms minimum phase) is now applied in `stride_frequency` and `flight_fraction`, with tests.

### E3: ablations on E2 (logged 2026-12-05, before launching E3a)

Three runs, each **identical to E2-r1 except one change**, 2500 iterations each (E2-r1 plateaued around 2400), run one at a time. All compared with E2-r1's own checkpoints at matched iterations (1000 / 2000 / 2400) using the same 256-episode deterministic evaluation. Common command: `--experiment e2 --num-envs 4096 --agent.clip 0.2 --action-param mimickit --iterations 2500 --save-every 200`.

| Run | Single change | Flag | Paper / question |
|-----|---------------|------|------------------|
| E3a `e3_nogp` | No gradient penalty, `w_gp = 0` | `--agent.w-gp 0` | Paper (§5.4, ablation): without the penalty training becomes unstable and motion quality drops |
| E3b `e3_mimickit` | MimicKit variant: BCE loss, `−log(1 − D)` × 2 reward, gradient penalty on data and policy samples averaged, logit-weight L2 0.01, D weight decay 1e-4, root height in Phi (83-D). **Partial**: MimicKit's 10-step discriminator history is not implemented | `--variant mimickit` | How much do the authors' later code changes matter? |
| E3c `e3_noreplay` | D's policy samples drawn only from the current iteration's transitions (no replay buffer B) | `--agent.no-use-replay` | Paper (§6.3): the buffer stabilizes training by keeping D from overfitting the latest policy |

Reported per run: training curves (task/style reward, episode length), deterministic D accuracy and evaluation at 1000 / 2000 / 2400 / final, and a short verdict. Expected: (a) worse or unstable; (b) similar overall, possibly different reward scale; (c) worse or more oscillating.

### E4: AMP (E2-r1 `model_4000`) vs. g1_mjlab round 17 (`results_r17/model_2998.pt`), 2026-12-05

Script `python -m g1_amp.scripts.e4_compare` (g1_mjlab used read-only through its own env config in play mode, fixed straight command, reset-mode events only, i.e. no DR and no pushes; its checkpoint loaded with mjlab's rsl-rl runner). 64 deterministic episodes of 10 s per speed, walking straight; metrics on the steady state after a 2 s warm-up (AMP starts from random mocap states, g1_mjlab from its default stance). Output: `results/e4/e4_metrics.json`, figure `docs/figures/e4_side_by_side.png`.

| Metric | 0.5 m/s AMP | 0.5 m/s g1_mjlab | 1.0 m/s AMP | 1.0 m/s g1_mjlab |
|--------|-------------|------------------|-------------|------------------|
| Velocity-tracking error (m/s, COM vs. command) | 0.229 | **0.033** | 0.257 | **0.077** |
| Forward-speed ratio | 1.02 | 0.97 | 0.81 | 0.96 |
| Survival over 10 s | 98.4% | 100% | 87.5% | 100% |
| Joint-velocity smoothness, all 29 joints (mean abs Δq̇) | 0.240 | **0.143** | 0.287 | 0.270 |
| Joint-velocity smoothness, 12 leg joints | 0.364 | **0.315** | **0.435** | 0.582 |
| Upper-body amplitude (rad, waist + arms) | **0.55** | 0.019 | **0.54** | 0.030 |

**Setups differ, read accordingly:** g1_mjlab round 17 actuates 12 leg joints with the waist and arms PD-held, uses a gait phase clock and a hand-shaped velocity-tracking reward with domain randomization; AMP actuates all 29 joints, has no phase clock, and gets only half its reward from the task (the other half is style). The "all joints" smoothness favors g1_mjlab because 17 of its joints are held still; the leg-only column is the fairer comparison.

**Verdict:** the hand-tuned tracker follows the commanded velocity 3–7× more precisely and never falls at these speeds. AMP produces visibly human-like whole-body motion (arm swing ~0.54 rad vs. locked arms ~0.02–0.03 rad; see the figure) and, at 1.0 m/s, smoother leg motion, but tracks speed less precisely (part of the error is the natural lateral COM sway of a human gait) and is less robust at 1.0 m/s (87.5% vs. 100%).

**E3 results (2026-12-05/06).** All three runs completed 2500 iterations; evaluations are 256 deterministic episodes per checkpoint. GPU was shared with fork B's SuperMimic S3/S4 runs (6–10 s per iteration). E3b's `config.json` was written before the variant settings were applied (fixed in `train.py`; the file was corrected by hand, and the checkpoint `cfg` was always correct). Figure: `docs/figures/e3_curves.png`.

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

### E2 seeds: e2_s2, e2_s3 (logged 2026-12-06, before launch)

Purpose: the paper's Table 1 reports mean ± std over 3 seeds; all our runs so far are single-seed. Two more E2 runs with **exactly the E2-r1 settings**, 2500 iterations each (matched to E3), run sequentially, each launched only when ≥ 3 GiB of GPU memory is free.

| Run | Seed | Command difference vs. E2-r1 |
|-----|------|------------------------------|
| E2-r1 (existing) | 0 | — (seeded with `torch.manual_seed(0)` only; env `cfg.seed` was None) |
| `e2_s2` | 2 | `--seed 2 --iterations 2500` |
| `e2_s3` | 3 | `--seed 3 --iterations 2500` |

Seeding: `train.py` calls `torch.manual_seed(seed)` and now also passes the seed to the mjlab env (`cfg.seed`), which seeds Python, NumPy, Warp and torch at env construction. All env randomness the task uses (RSI frame sampling, heading commands, policy noise) goes through torch, so the seed change is effective; MuJoCo-Warp itself is not fully deterministic. Verified by comparing the first-iteration logs with E2-r1.

Evaluation: the 2400 checkpoint of all three seeds with the 256-episode protocol; report mean ± std of normalized task return, survival, D accuracy on the deterministic policy, and per-speed flight fraction.

**E2 seeds result (2026-12-06).** Seeds verified effective (env log "Environment seed 2/3"; first-iteration metrics differ from E2-r1). Both runs completed 2500 iterations. Evaluation: 2400 checkpoint, 256 deterministic episodes; std is the sample standard deviation over the 3 seeds (n − 1).

| Seed | Norm. task return | Survival | D acc on deterministic policy | Flight fraction (0.5–1.0 / 1.0–1.5 / 1.5–2.0 m/s) | Stride frequency (Hz) |
|------|-------------------|----------|-------------------------------|------------------------------------------------|-----------------------|
| 0 (`e2_r1`) | 0.889 | 93.4% | 0.032 | 3.1% / 6.9% / 8.6% | 1.15 / 1.11 / 1.38 |
| 2 (`e2_s2`) | 0.897 | 93.8% | 0.050 | 4.6% / 6.4% / 10.5% | 1.10 / 1.06 / 1.39 |
| 3 (`e2_s3`) | 0.913 | 94.9% | 0.239 | 3.7% / 6.0% / 6.1% | 1.22 / 1.13 / 1.21 |
| **mean ± std** | **0.900 ± 0.012** | 94.0 ± 0.8% | 0.107 ± 0.115 | 3.8 ± 0.8 / 6.5 ± 0.4 / 8.4 ± 2.2 % | 1.15 ± 0.06 / 1.10 ± 0.03 / 1.33 ± 0.10 |

- **Normalized task return 0.900 ± 0.012 vs. the paper's 0.90 ± 0.01** (Table 1, Humanoid Target Heading, Locomotion dataset, also 3 seeds). The match holds across seeds, not only for the best single run.
- **Walk-to-run trend is consistent:** in all three seeds the flight fraction rises strictly from the lowest to the highest speed bin (3.8% → 6.5% → 8.4% on average). Stride frequency is highest in the top bin for seeds 0 and 2 but not for seed 3 (1.21 vs. 1.22 Hz in the lowest bin), so stride frequency is the weaker signal.
- D accuracy on the deterministic policy is low for seeds 0 and 2 (0.03–0.05) and higher for seed 3 (0.24), hence the large spread: seed 3's motion is somewhat less data-like at this checkpoint.

### Fix: config.json of early runs (2026-12-07)

`train.py` used to write `config.json` before `apply_experiment()` overrode experiment-specific agent values, so the `agent` section of early runs showed the pre-override values. Checked every run against its checkpoint `cfg`: **e1_r1, e1_r2, e1_r3 and smoke_e1** recorded `w_G = 0.5, w_S = 0.5, γ = 0.99` while training used `0, 1, 0.95`. All E2/E3 runs were correct apart from list-vs-tuple formatting (e3_mimickit had been fixed by hand). For the four affected runs the `agent` section was regenerated from the checkpoint `cfg`, all top-level fields were kept unchanged, the original is preserved as `config.orig.json`, and e1_r1/e1_r2 got an explicit `action_param: "mjlab"` (they predate the switch). From now on checkpoints also store `run_args` (experiment, variant, action_param, seed, num_envs), and evaluate / play / e4_compare resolve run settings with `resolve_run_settings` (override > config.json > checkpoint `run_args` > legacy default with a warning). Tests: `tests/test_scripts.py`.

### E1-r4: single-clip imitation with learning-rate decay (logged 2026-12-07, before launch)

**Single change vs. E1-r3:** linear decay of all three learning rates (actor 1e-4, critic 1e-4, D 2.5e-4) to 0.1× over the 3600 iterations (`--agent.lr-decay-iters 3600 --agent.lr-final-frac 0.1`). Everything else identical: `walk1_subject5`, `w_G = 0`, γ = 0.95, variant `paper`, action parameterization D1 (MimicKit), clip 0.2, 4096 envs × 32 steps, seed 0, 3600 iterations, checkpoints every 200. Output `results/e1_r4/`. Launched only after `/tmp/pwsearch/S6_DONE` exists and with enough free GPU memory.

**Why:** open issue from E1-r3, survival oscillates 27–73% across checkpoints; constant GPU-scale step sizes are a probable cause.

**Evaluation:** 256-episode protocol every 400 iterations from 1600 on (1600, 2000, 2400, 2800, 3200, 3600). "Clearly more stable" = smaller spread of survival over these checkpoints than E1-r3 (27.3–73.0% over 1600–3600, i.e. 39.1/27.3/73.0/53.5/55.5/72.7%) without a lower final survival. Then 2 more seeds (3600 iterations each, sequential) of whichever E1 setting is better, for mean ± std of final survival.

**E1-r4 result (finished 3600 iterations).** Deterministic evaluation, 256 episodes:

| Checkpoint | 1600 | 2000 | 2400 | 2800 | 3200 | 3600 |
|------------|------|------|------|------|------|------|
| E1-r4 survival (LR decay to 0.1×) | 67.2% | 55.5% | **9.8%** | 55.9% | 69.1% | **80.5%** |
| E1-r4 mean episode (s) | 7.96 | 7.52 | 4.49 | 7.21 | 7.81 | 8.46 |
| E1-r4 D acc on agent | 0.013 | 0.016 | 0.048 | 0.012 | 0.008 | 0.005 |
| E1-r3 survival (constant LR) | 39.1% | 27.3% | 73.0% | 53.5% | 55.5% | 72.7% |

**Verdict against the pre-registered criterion: not clearly more stable.** The final survival is higher (80.5% vs. 72.7%) and the last three checkpoints rise monotonically as the step size falls below ~0.4× (55.9 → 69.1 → 80.5%), but the dip to 9.8% at 2400 makes the spread over 1600–3600 *larger* than E1-r3's (range 9.8–80.5% vs. 27.3–73.0%; std 24.6 vs. 18.0 points). Following the rule logged before launch, the two extra E1 seeds use the **E1-r3 setting** (constant LR).

### E1 seeds: e1_s2, e1_s3 (logged 2026-12-07, before launch)

Two more runs of the **E1-r3 setting** (constant LR; `walk1_subject5`, `w_G = 0`, γ = 0.95, paper variant, D1 actions, clip 0.2, 4096 envs × 32 steps), seeds 2 and 3, 3600 iterations each, checkpoints every 200. Output `results/e1_s2/`, `results/e1_s3/`. **Run concurrently** (coordinator's scheduling change; ~2 GiB each; launched together only if ≥ 4.5 GiB is free): GPU contention makes per-iteration time not comparable with E1-r3, so all comparisons are by iteration. Evaluation: final checkpoint (3600) with 256 episodes; report mean ± std of final survival over seeds 0 (E1-r3), 2 and 3.

**E1 seeds result (2026-12-08).** Both runs completed 3600 iterations (concurrently). 256 deterministic episodes per checkpoint; std is the sample standard deviation over 3 seeds.

| Seed | Survival @2400 | Survival @3200 | Survival @3600 (final) | Mean episode @3600 (s) | D acc on agent @3600 |
|------|----------------|----------------|------------------------|------------------------|----------------------|
| 0 (`e1_r3`) | 73.0% | 55.5% | **72.7%** | 8.43 | 0.007 |
| 2 (`e1_s2`) | 67.6% | 22.7% | **53.5%** | 7.45 | 0.011 |
| 3 (`e1_s3`) | 20.7% | 58.6% | **35.9%** | 6.55 | 0.020 |
| **mean ± std** | | | **54.0 ± 18.4%** | 7.48 ± 0.94 | |

- **Final survival of the E1-r3 setting: 54.0 ± 18.4%** over 3 seeds (seed 0 = E1-r3).
- The oscillation is reproduced in the new seeds (seed 2: 67.6 → 22.7 → 53.5%; seed 3: 20.7 → 58.6 → 35.9% at 2400/3200/3600), so the open issue is a property of the setting, not of one run. D accuracy on the deterministic policy stays low in all seeds (0.011–0.020).
- For reference, E1-r4 (LR decay, one seed) ended at 80.5%, above every constant-LR seed, but it did not meet the pre-registered stability criterion because of its dip at 2400.

---

# G1 AMP 训练日志

在 Unitree G1（mjlab）上按论文复现 AMP。设计文档：`docs/design/amp/spec.md`，实施计划：`docs/design/amp/plan.md`。每一轮训练都在**开始前**记录在这里。

## 数据（任务 2，2026-12-04）

**来源：** LAFAN1 的 G1 重定向数据（`lvhaidong/LAFAN1_Retargeting_Dataset`，`g1/` 目录），40 个 30 fps 的 CSV 片段。许可证为 CC BY-NC-ND 4.0，因此存放在仓库之外。

| 位置 | 内容 |
|------|------|
| `~/Desktop/myRL/data/lafan1_g1/raw/` | 40 个原始 CSV（87 MB） |
| `~/Desktop/myRL/data/lafan1_g1/npz/` | 40 个 50 Hz 的 mjlab 动作 npz 文件 |

**转换：** `python -m g1_amp.motion.convert_lafan`。复现了 mjlab 的 `csv_to_npz.py`（30 → 50 fps 的线性插值和球面插值、`torch.gradient` 求速度、SO(3) 中心差分），并在 mjlab 的 G1 tracking 场景上用原生 MuJoCo 计算各连杆状态。有一个测试把连杆位姿和速度与 mjlab（mujoco-warp，CPU）仿真的结果对比，误差在 2e-4 以内。40 个片段转换总共约 30 秒。

**总时长：2.451 小时**，与 SuperMimic 论文所用 LAFAN1 的 2.45 小时一致。同名动作在不同演员之间的片段长度相同。

**根节点速度**（骨盆水平速度，1 秒滑动平均，m/s）：

| 片段 | 时长（秒） | 均值 | p10 | p50 | p90 | 最大 |
|------|-----------|------|-----|-----|-----|-----|
| run1_subject2 | 237.8 | 1.21 | 0.21 | 1.11 | 2.25 | 3.23 |
| run1_subject5 | 237.8 | 1.53 | 0.89 | 1.52 | 2.27 | 3.26 |
| run2_subject1 | 244.8 | 1.39 | 0.32 | 1.43 | 2.40 | 3.73 |
| run2_subject4 | 244.8 | 1.51 | 0.50 | 1.43 | 2.63 | 3.94 |
| sprint1_subject2 | 273.1 | 0.97 | 0.06 | 0.36 | 3.00 | 3.98 |
| sprint1_subject4 | 273.1 | 0.96 | 0.01 | 0.23 | 3.30 | 4.34 |
| walk1_subject1 | 261.3 | 0.51 | 0.18 | 0.42 | 1.12 | 1.49 |
| walk1_subject2 | 261.3 | 0.77 | 0.15 | 0.81 | 1.25 | 1.65 |
| walk1_subject5 | 261.3 | 0.77 | 0.24 | 0.86 | 1.13 | 1.38 |
| walk2_subject1 | 238.2 | 0.56 | 0.12 | 0.50 | 1.09 | 2.42 |
| walk2_subject3 | 238.2 | 0.48 | 0.09 | 0.39 | 0.92 | 2.48 |
| walk2_subject4 | 238.2 | 0.50 | 0.20 | 0.46 | 0.88 | 2.09 |
| walk3_subject1 | 246.6 | 0.31 | 0.09 | 0.29 | 0.55 | 0.76 |
| walk3_subject2 | 246.6 | 0.63 | 0.10 | 0.65 | 1.12 | 2.10 |
| walk3_subject3 | 246.6 | 0.23 | 0.08 | 0.23 | 0.38 | 0.73 |
| walk3_subject4 | 246.6 | 0.51 | 0.05 | 0.50 | 0.78 | 2.74 |
| walk3_subject5 | 246.6 | 0.71 | 0.19 | 0.76 | 1.14 | 1.47 |
| walk4_subject1 | 163.9 | 0.33 | 0.07 | 0.34 | 0.56 | 0.72 |

**建议的片段选择（待审阅确认）：**

- **E1（单片段模仿）：** `walk1_subject5`，最平稳的走路片段（中位数 0.86 m/s，p10 到 p90 为 0.24 到 1.13 m/s）。
- **E2（Target Heading）：** walk1 到 walk4 以及 run1 到 run2，共 16 段，约 64 分钟。不用冲刺片段：它的 p90 为 3.0 到 3.3 m/s，峰值 4.3 m/s，远超 G1 的能力。
- **目标速度 `v*`：** `[0.5, 2.0] m/s`。低速端由走路片段覆盖，高速端由跑步片段覆盖（中位数 1.1 到 1.5，p90 为 2.2 到 2.6 m/s）。

## 实现决定（第 1–2 个节点）

| 项目 | 决定 | 原因 |
|------|------|------|
| Φ 中的关键部位 | 4 个末端：双踝 roll 连杆和双腕 yaw 连杆 | AMP §5.3 写的是“手和脚”；mjlab 的 G1 没有头部连杆 |
| Φ 中的根节点倾斜 | **开启**（`include_root_tilt`，6D 法向-切向编码） | §5.3 的“每个关节的局部旋转”包括根节点的自由关节，它在朝向坐标系中的旋转就是倾斜；没有这一项，判别器看不出前倾或摔倒 |
| Φ 中的根节点高度 | 关闭（`include_root_height`） | 不在 §5.3 的列表里。`variant="mimickit"` 时开启 |
| Φ 的维度 | 82（6 倾斜 + 3 + 3 + 29 + 29 + 4×3） | |
| 判别器输入归一化 | 对数据集转移**和**策略转移一起做滑动均值/方差；在本轮风格 reward 算完之后、判别器更新之前更新；梯度惩罚对归一化后的输入求导 | 论文没写；作者代码做了归一化。两种分布一起统计，可以让它们处在同一个有界尺度上 |
| 策略观测 | §6.1 的朝向坐标系连杆状态：29 个相对连杆位置、30 个 6D 旋转、30 组线速度和角速度（447 维）+ 目标（3 维） | 根节点自身的相对位置恒为零，省略。不显式加入根节点高度（论文正文没有） |
| 策略 / 价值网络输入归一化 | 滑动均值/方差，在每轮迭代结束时更新 | 论文没写；在 PPO 之后更新，保证 rollout 的对数概率和价值估计与更新时使用同一套统计量 |
| 提前终止 | 除双踝 roll/pitch 连杆以外的任何部位与地面接触 | §6.3 |
| RSI | 100% 的重置都从随机动作帧开始 | §6.3；论文没有从默认姿态开始的比例 |
| 终止转移 | `auto_reset=False`：Φ(s′) 和自举价值都用重置前的状态 | 避免把终止状态和重置后的 RSI 状态配成一对 |
| 超时与终止 | 超时从 V(s_T) 自举；真正终止不自举 | |
| 回放池写入 | 每轮随机取 4096 条转移写入容量 1e5 的回放池 | 论文：每轮 4096 个样本、回放池 1e5（约 25 轮历史） |
| 任务 reward 尺度 | `scale_rewards_by_dt=False` | 公式 11 取值在 [0, 1]，与公式 7 同一尺度 |
| 优化器 | 带动量 0.9 的 SGD；actor 1e-4，critic 1e-4，判别器 2.5e-4；固定 σ = 0.05 | 取自 MimicKit 的 GPU 规模参数（spec §6.2） |
| PPO 裁剪 | 0.02（论文）→ **从 E1-r2 起改为 0.2**（见 E1-r1/E1-r2） | **冒烟测试显示裁剪比例约 0.95**：σ = 0.05、动作 29 维时，第一个 minibatch 之后几乎所有样本的比值都超出 ±2% 的范围。第一次 E1 训练保持 0.02，如果学习停滞，再与 0.2（MimicKit）对比 |

## 训练轮次

### E1-r1：单片段模仿（2026-12-04 启动前登记）

| 设置 | 取值 |
|------|------|
| 运行名 / 输出 | `e1_r1` → `results/e1_r1/`（日志 `train.log`，TensorBoard `tb/`，每 200 轮保存 checkpoint） |
| 片段 | `walk1_subject5`（261 秒，中位速度 0.86 m/s） |
| Reward | `w_G = 0`，`w_S = 1`（只有风格 reward），γ = 0.95（表 4，单片段模仿） |
| 变体 | `paper`：LSGAN（公式 6）、风格 reward 公式 7、只在数据集样本上加梯度惩罚、`w_gp = 10`、Φ 带根节点倾斜（82 维） |
| PPO | 裁剪 **0.02**（论文），GAE λ = 0.95，5 轮 × 4 个 minibatch，不做梯度裁剪，优势归一化 |
| 优化器 | 带动量 0.9 的 SGD；actor 1e-4，critic 1e-4，判别器 2.5e-4；固定 σ = 0.05 |
| 判别器 | 每步用 K = 4096 条数据集样本 + 4096 条回放样本，每轮 `样本数 / K` 步；回放池 1e5，每轮写入 4096 条 |
| 环境 / rollout | 4096 个环境 × 32 步 = 每轮 13.1 万样本（如果试跑发现显存或吞吐有问题再减少） |
| 精度 | 开启 TF32 矩阵乘法 |
| 预算 | 3600 轮 ≈ 3 小时（根据试跑结果） |
| 试跑（20 轮，4096 个环境） | 每轮 3.0 秒，GPU 显存峰值 1.64 GiB。判别器在 2 轮内就把两种分布分开（准确率 demo/agent 1.00/0.96 到 1.00），风格 reward 从 0.76 降到 0.11，episode 长度停在约 42 步（0.84 秒），裁剪比例约 0.38。约 200 轮时检查：如果风格 reward 仍接近 0 且 episode 长度不涨，就停下来做决定（每轮 32 步、学习率 2.5e-4 的判别器更新，相比论文约 16 步、1e-5 可能过强） |
| 预期 | episode 长度从约 1 秒（未训练时摔倒）上升到 10 秒上限；风格 reward 从约 0.75 上升；判别器准确率明显低于 1.0 |
| 通过标准（spec §7 E1） | G1 以片段的风格连续行走满 10 秒不摔倒；判别器准确率明显低于 100%（没有塌缩） |
| 危险信号 | 判别器准确率趋于 1.0 且风格 reward 趋于 0；约 500 轮后裁剪比例约为 1 且 episode 长度不涨（此时改用裁剪 0.2 重新启动，并记录为偏离）；出现 NaN |

**E1-r1 结果（在第 218 轮停止，约 13 分钟；最后的 checkpoint 是 `model_200.pt`）：危险信号，策略停留在初始化状态。**

| 迭代 | 风格 reward | 判别器准确率 demo/agent | 判别器损失 | 梯度惩罚 | episode 长度（步） | 裁剪比例 |
|------|-------------|------------------------|-----------|----------|-------------------|----------|
| 1 | 0.757 | 0.97 / 0.53 | 1.459 | 0.0117 | 29.7 | 0.34 |
| 25 | 0.099 | 1.00 / 1.00 | 0.194 | 0.0283 | 41.8 | 0.52 |
| 50 | 0.084 | 1.00 / 1.00 | 0.160 | 0.0238 | 41.6 | 0.53 |
| 100 | 0.072 | 1.00 / 1.00 | 0.131 | 0.0199 | 41.6 | 0.44 |
| 150 | 0.068 | 1.00 / 1.00 | 0.114 | 0.0177 | 42.0 | 0.46 |
| 200 | 0.062 | 1.00 / 1.00 | 0.103 | 0.0161 | 41.7 | 0.31 |

- 每轮 3.0 到 4.2 秒，GPU 显存峰值 1.64 GiB。没有出现 NaN。
- 评估 `model_200.pt`（64 个确定性 episode）：生存比例 0%，平均 episode 0.79 秒，判别器准确率 1.00 / 1.00。
- **诊断：** 策略完全没有离开初始化状态。actor 输出层权重的平均绝对值为 0.00511，与初始化时相同（均匀分布 ±0.01 → 0.005）；平均动作为 0.019，小于固定的 σ = 0.05。机器人保持默认姿态，从 RSI 采样到的走路状态直接摔倒。判别器把数据分开是结果，而不是原因。
- **可能的原因：** 策略的更新步长。σ = 0.05、动作 29 维时对数概率非常敏感，约 40% 的样本超出裁剪 0.02 的 ±2% 范围，剩下的梯度在 SGD 1e-4 下也很小。MimicKit 的 GPU 配置用的是裁剪 0.2，每轮 40 步、每步 16384 个样本的 actor 更新（我们是 20 步、每步 32768 个样本）。
- 这超出了事先约定的裁剪回退条件（那个条件假设判别器没有塌缩），所以没有重新启动。决定：方案 A（见下面的 E1-r2）。

### E1-r2：单片段模仿，PPO 裁剪 0.2（2026-12-04 启动前登记）

**相对 E1-r1 只改一处：** PPO 裁剪阈值 0.02 → **0.2**。其余完全相同（片段 `walk1_subject5`，`w_G = 0`，γ = 0.95，变体 `paper`，4096 个环境 × 32 步，带动量 0.9 的 SGD，学习率 1e-4 / 1e-4 / 2.5e-4，σ = 0.05，TF32，预算 3600 轮，每 200 轮保存 checkpoint）。输出在 `results/e1_r2/`。日志里新增 actor 输出层权重的平均绝对值（初始化时约 0.005）和平均动作幅度；这不改变训练过程。

**原因（协调者决定，方案 A）：** 固定 σ = 0.05、动作 29 维时，每一维均值只要移动约 2e-4，log π 就会变化约 0.02，所以第一个 minibatch 之后比值就超出 ±2% 的范围（E1-r1 第 1 轮 34% 的裁剪比例印证了这一点）。因此裁剪 0.02 把策略每轮的动作变化限制在大约 1e-4 到 1e-3，实际上把策略冻结了。论文的 0.02 是和它自己人工设定的 Σ 搭配使用的，而这个 Σ 的值论文没有给出；换成 MimicKit 的 σ = 0.05 之后，论文的值不能直接沿用。E1-r1 中判别器饱和（1.0/1.0）是策略被冻结的结果，而不是原因。已作为必要偏离写入 `docs/deviations.md`。

**预期：** 大约 100 到 200 轮内，actor 输出层的 |W| 开始偏离 0.005，episode 长度开始上升；策略动起来之后，判别器准确率降到 1.0 以下，风格 reward 回升。在约 100 轮和约 300 轮时检查。**停止规则：** 如果约 400 轮后 episode 长度仍然不涨，就停止并上报（不自行做其他改动；下一步考虑方案 B）。通过标准不变（spec §7 E1）。

**E1-r2 结果（按停止规则在第 410 轮停止，约 23 分钟；最后的 checkpoint 是 `model_400.pt`）：策略在动，但 episode 长度没有变化。**

| 迭代 | 风格 reward | 判别器准确率 demo/agent | 判别器损失 | 梯度惩罚 | episode 长度 | 裁剪比例 | 近似 KL | 输出层权重平均绝对值 |
|------|-------------|------------------------|-----------|----------|--------------|----------|---------|-------------------|
| 1 | 0.757 | 0.97 / 0.54 | 1.459 | 0.0117 | 29.7 | 0.015 | 0.0020 | 0.00499 |
| 100 | 0.116 | 1.00 / 1.00 | 0.154 | 0.0234 | 41.8 | 0.095 | 0.0070 | 0.00548 |
| 200 | 0.096 | 1.00 / 1.00 | 0.142 | 0.0223 | 42.4 | 0.093 | 0.0070 | 0.00629 |
| 300 | 0.098 | 1.00 / 1.00 | 0.144 | 0.0228 | 42.7 | 0.092 | 0.0072 | 0.00721 |
| 400 | 0.099 | 1.00 / 1.00 | 0.158 | 0.0247 | 42.5 | 0.098 | 0.0072 | 0.00820 |

- 平均 episode 长度：第 1 到 100 轮为 41.7 步，第 301 到 400 轮为 42.4 步。每轮 3.1 到 3.5 秒，显存 1.64 GiB，没有 NaN。
- 策略现在确实在动：输出层权重稳步增大（到第 400 轮增加了 64%），裁剪比例约 0.1、KL 约 0.007，都在健康范围。风格 reward 不再下降（约 0.10，E1-r1 是 0.06），判别器损失和梯度惩罚缓慢上升，说明判别器的任务在稍微变难。但策略变化太慢，400 轮内行为没有改变。
- 评估 `model_400.pt`（64 个 episode）：生存比例 0%，平均 episode 0.81 秒，判别器准确率 1.00 / 1.00。
- **新发现：动作参数化方式。** MimicKit 的策略在*归一化的*动作空间中输出：每个关节的目标值 = a × 1.4 × 关节限位的最大绝对值（见它的 `_build_action_bounds_pos` 和动作归一化器）。因此它的 σ = 0.05 对应每个关节约 0.16 rad 的探索噪声（G1 的 29 个关节取中位数）。我们照搬了 σ = 0.05，但动作用的是 mjlab 的单位，目标值 = 默认姿态 + a × `G1_ACTION_SCALE`（0.25 × 力矩上限 / 刚度），所以我们的 σ 只有约 0.022 rad（中位数）：**探索幅度小了约 7 倍**（膝关节小 11 倍），策略输出每变化一个单位，关节的移动也小了约 7 倍。这很可能是即使裁剪改成 0.2，策略仍然学得这么慢的原因。
- 按停止规则停止；没有做其他改动。决定：方案 D1（见下面的 E1-r3）。

### E1-r3：单片段模仿，MimicKit 的动作参数化（2026-12-04 启动前登记）

**相对 E1-r2 只改一处：** 动作参数化改为 D1（`--action-param mimickit`，现在是默认值）。每个关节的 PD 目标 `q_tgt = a · 1.4 · max(|q_low|, |q_high|)`，以零为中心（不加默认姿态偏移），关节范围用模型的硬限位（XML 的 `jnt_range`，而不是 mjlab 打 0.9 折的软限位）。σ = 0.05 不变，但现在定义在这个归一化空间里。其余与 E1-r2 相同：裁剪 0.2，`walk1_subject5`，`w_G = 0`，γ = 0.95，变体 `paper`，4096 个环境 × 32 步，带动量 0.9 的 SGD，学习率 1e-4 / 1e-4 / 2.5e-4，TF32，每 200 轮保存 checkpoint。输出在 `results/e1_r3/`。

**原因（协调者决定，方案 D1）：** 论文把动作定义为不带偏移的 PD 目标关节角，而从 MimicKit 照搬的 σ 只有在 MimicKit 的动作单位下才有意义。D2（只缩放 σ）能修正探索幅度，但修正不了策略输出每变化一个单位时关节的移动量。已记录到 `docs/deviations.md`。

**各关节的缩放系数（1.4 · max|限位|，rad）和对应的 σ（rad）：** 髋 pitch/roll/yaw 4.03 / 4.15 / 3.86（σ 0.20 / 0.21 / 0.19）；膝 4.03（0.20）；踝 pitch/roll 1.22 / 0.37（0.061 / 0.018）；腰 yaw/roll/pitch 3.67 / 0.73 / 0.73（0.18 / 0.036 / 0.036）；肩 pitch/roll/yaw 4.33 / 3.15 / 3.67（0.22 / 0.16 / 0.18）；肘 2.93（0.15）；腕 roll/pitch/yaw 2.76 / 2.26 / 2.26（0.14 / 0.11 / 0.11）。σ 的中位数为 0.16 rad，之前是 0.022 rad。注意：初始策略输出接近零，所以初始目标姿态是全零姿态（腿伸直），这和 MimicKit 一样。

**低成本验证（约 150 轮）的通过信号：** episode 长度明显上升（到第 150 轮平均超过 60 步），或者判别器在策略样本上的准确率降到 1.0 以下。如果通过，同一次运行继续跑到 E1 通过标准或约 3 小时（3600 轮），然后做评估和视频。如果不通过，停止并上报。

**E1-r3 在第 150 轮的验证：通过**（判别器对策略样本的准确率从第 2 轮起为 0.97 到 0.99；episode 长度从 41.7 涨到 51.2 步）。同一次运行继续进行。

| 迭代 | 风格 reward | 判别器准确率 demo/agent | 判别器损失 | 梯度惩罚 | episode 长度 | 裁剪比例 | 近似 KL | 输出层权重平均绝对值 |
|------|-------------|------------------------|-----------|----------|--------------|----------|---------|-------------------|
| 1 | 0.773 | 0.96 / 0.62 | 1.325 | 0.0135 | 29.0 | 0.031 | 0.0035 | 0.00499 |
| 10 | 0.211 | 1.00 / 0.99 | 0.236 | 0.0287 | 41.7 | 0.223 | 0.0181 | 0.00499 |
| 50 | 0.434 | 1.00 / 0.99 | 0.356 | 0.0389 | 43.8 | 0.179 | 0.0130 | 0.00520 |
| 100 | 0.409 | 1.00 / 0.99 | 0.622 | 0.0584 | 46.1 | 0.113 | 0.0084 | 0.00558 |
| 150 | 0.356 | 1.00 / 0.99 | 0.641 | 0.0595 | 51.2 | 0.065 | 0.0059 | 0.00595 |

与 E1-r1/r2 不同，风格 reward 回升了（到第 60 轮从 0.18 升到 0.43），判别器损失从 0.24 升到 0.64：判别器已经不能轻易分开两种分布。

**E1-r3 在约 3 小时时的结果（第 2800 轮；训练继续在后台跑到 3600 轮，结束时会生成 `model_final.pt`）。** 从约第 2650 轮起，因为 fork B 的 SuperMimic 任务共用 GPU，每轮从约 3.3 秒变慢到 6.5 到 8 秒。

训练曲线（每次 rollout 32 步，随机策略）：

| 迭代 | 风格 reward | 判别器准确率 demo/agent | 判别器损失 | 梯度惩罚 | episode 长度（步） | 每轮终止次数 |
|------|-------------|------------------------|-----------|----------|-------------------|-------------|
| 150 | 0.356 | 1.00 / 0.99 | 0.641 | 0.0595 | 51 | 2584 |
| 360 | 0.265 | 1.00 / 0.99 | 0.467 | 0.0508 | 66 | 2021 |
| 561 | 0.250 | 1.00 / 1.00 | 0.412 | 0.0454 | 136 | 881 |
| 762 | 0.231 | 1.00 / 1.00 | 0.385 | 0.0433 | 187 | 671 |
| 1008 | 0.225 | 1.00 / 1.00 | 0.368 | 0.0420 | 268 | 333 |
| 1498 | 0.210 | 1.00 / 1.00 | 0.344 | 0.0427 | 299 | 317 |
| 2004 | 0.183 | 1.00 / 1.00 | 0.333 | 0.0433 | 250 | 431 |
| 2499 | 0.182 | 1.00 / 1.00 | 0.321 | 0.0428 | 324 | 223 |
| 2800 | 0.17 | 1.00 / 1.00 | 0.32 | 0.043 | 约 300 到 360 | 约 200 到 280 |

确定性评估（策略均值，从 RSI 状态开始的 256 个 10 秒 episode）：

| Checkpoint | 生存比例（满 10 秒） | 平均 episode | 判别器对策略 / 数据的准确率 |
|------------|---------------------|--------------|--------------------------|
| 800 | 61.7% | 7.32 秒 | 0.014 / 1.00（64 个 episode） |
| 1200 | 69.9% | 7.99 秒 | 0.014 / 1.00（64 个 episode） |
| 1600 | 39.1% | 6.59 秒 | 0.016 / 1.00 |
| 2000 | 27.3% | 5.78 秒 | — |
| **2400** | **73.0%** | **8.09 秒** | 0.008 / 1.00 |
| 2800 | 53.5% | 7.54 秒 | 0.012 / 1.00 |

- **策略学会了以片段的风格行走：** 从 E1-r1/r2 的约 0.8 秒，提升到最好的 checkpoint 有 73% 的 episode 撑满 10 秒。`model_2400.pt` 的视频：`results/e1_r3/play_model_2400.mp4`（20 秒，直立行走）。
- **在策略的实际动作上，判别器没有塌缩：** 在确定性 rollout 上，判别器只把约 1% 的策略转移判为策略（其余都打出了像数据的分数）；训练时准确率约为 1.0，是因为 σ = 0.05 的探索噪声让带噪声的转移很容易被识破。风格 reward（约 0.17 到 0.25）从未降到 0。
- **通过标准只部分达到：** 最多有 73% 的 RSI 起点能走满 10 秒不摔倒，但不同 checkpoint 之间生存比例波动很大（27% 到 73%），策略还不能稳定达到 100%。失败均匀分布在整段片段中（第 2800 轮按 RSI 起始时间统计 512 个 episode：每 20 秒一段的失败率在 20% 到 65% 之间；摔倒时间中位数 5.4 秒），说明是整体稳定性问题，而不是某一段数据有问题。
- 第 2400 轮的其他指标：关节速度平滑度 0.22，上半身幅度 0.43 rad。

**E1 最终结果（在第 3600 轮结束；`model_final.pt` 即 `model_3600.pt`）。结论：部分通过。**

| Checkpoint | 800 | 1200 | 1600 | 2000 | 2400 | 2800 | 3000 | 3200 | 3400 | **3600** |
|------------|-----|------|------|------|------|------|------|------|------|----------|
| 满 10 秒的生存比例（256 个 episode） | 61.7% | 69.9% | 39.1% | 27.3% | 73.0% | 53.5% | 29.7% | 55.5% | 57.8% | **72.7%** |
| 平均 episode（秒） | 7.32 | 7.99 | 6.59 | 5.78 | 8.09 | 7.54 | 5.97 | 7.35 | 7.73 | **8.43** |
| 判别器对策略样本的准确率 | 0.014 | 0.014 | 0.016 | — | 0.008 | 0.012 | 0.020 | 0.012 | 0.011 | **0.007** |

- **最佳 checkpoint：`model_3600.pt`**（生存比例 72.7%，与第 2400 轮的 73.0% 持平，但平均 episode 最长，为 8.43 秒，判别器对策略样本的准确率也最低）。视频：`results/e1_r3/play_model_3600.mp4`（20 秒，自动重置）和 `results/e1_r3/play_model_3600_single.mp4`（单个 episode，不自动重置，上限 20 秒；第一次摔倒时录制就停止）。在这个 episode 中，G1 直立行走了 17.4 秒才摔倒。
- **核心结论成立：** AMP 只靠判别器给出的 reward（w_G = 0，没有相位，没有目标姿态）就学会了以片段的风格运动。在确定性策略上判别器没有塌缩：它把约 99% 的策略转移打出了像数据的分数（对策略样本的准确率约 0.01）。
- **未达到：** 稳定地撑满 10 秒。不同 checkpoint 之间生存比例在 27% 到 73% 之间振荡，约第 1200 轮之后没有上升趋势。
- **待解决的问题和可能原因：** (1) 判别器在*带噪声的*转移上占优：训练 rollout 带着固定 σ = 0.05 的探索噪声，判别器几乎能完全把它们分开（训练准确率约 1.0），风格 reward 缓慢下降（第 60 轮 0.43 → 第 2800 轮 0.17），所以策略得到的 reward 信号主要来自噪声层面的差异；(2) 学习率是恒定的 GPU 规模取值（没有衰减），使策略在较好的区域附近来回移动，而不能稳定下来。以后可以尝试的修正（尚未尝试）：学习率衰减，或者像 MimicKit 那样把当前 rollout 的样本也喂给判别器。

### E2-r1：用运动片段集训练 Target Heading（2026-12-04 启动前登记）

| 设置 | 取值 |
|------|------|
| 运行名 / 输出 | `e2_r1` → `results/e2_r1/`（每 200 轮保存 checkpoint，开启 TensorBoard） |
| 数据 | 16 段：walk1 到 walk4（12 段）+ run1 到 run2（4 段），共 64.3 分钟；不用冲刺片段 |
| 任务 | Target Heading，公式 11，用整机质心速度，v* ∈ [0.5, 2.0] m/s，方向均匀采样，每个 episode 重新采样一次 |
| Reward | `w_G = w_S = 0.5`（公式 4），γ = 0.99（表 4，任务设置） |
| 算法 | **与 E1-r3 完全相同**，保证 E1 和 E2 可比：动作参数化 D1（MimicKit 方式，σ = 0.05 定义在归一化空间中），PPO 裁剪 0.2，GAE λ = 0.95，5 轮 × 4 个 minibatch，带动量 0.9 的 SGD，学习率 1e-4 / 1e-4 / 2.5e-4，判别器变体 `paper`（LSGAN、只在数据上加梯度惩罚、`w_gp = 10`、K = 4096、每轮 32 步判别器更新、回放池 1e5、每轮写入 4096 条），Φ 带根节点倾斜（82 维），TF32 |
| 环境 / rollout | 4096 个环境 × 32 步；预计显存约 1.7 GiB（上限约 3 GiB，GPU 与 fork B 共用） |
| 预算 | 约 6 小时墙钟时间（迭代预算 6000 轮；因为共用 GPU，每轮 3 到 8 秒） |
| 检查点 | 约 500 轮和约 1500 轮：任务 reward 上升，风格 reward 没有趋于 0，episode 长度上升 |
| 允许的改动 | 只有当 E2-r1 在策略学会之后像 E1 一样明显振荡，并且已经跑了约 3 小时，才可以启动 E2-r2：三个学习率在整个训练过程中衰减到 0.1 倍（只改这一处，先登记） |
| 预期（论文 §8.2、表 1） | 归一化任务回报高；步态随 v* 变化：低速时走，较高速度时慢跑或跑；步态切换自然出现，不需要显式选择片段 |
| 通过标准（spec §7 E2） | 归一化任务回报的趋势与论文表 1 可比；步频和腾空比例随目标速度档位升高而增加 |

**E2-r1 结果（约 4.6 小时后在第 4170 轮停止，因为从约第 2400 轮起所有指标都进入平台期；最佳 checkpoint 为 `model_4000.pt`）。结论：通过。** 没有出现 E1 那样的振荡（从第 1400 轮起，每个 checkpoint 的生存比例都在 93% 到 95% 之间），所以不需要 E2-r2（学习率衰减）。

训练曲线（随机策略）：

| 迭代 | 任务 reward | 风格 reward | 判别器损失 | episode 长度（步） | 每轮终止次数 |
|------|-------------|-------------|-----------|-------------------|-------------|
| 1 | 0.649 | 0.707 | 1.477 | 24 | 1052 |
| 164 | 0.657 | 0.301 | 0.511 | 50 | 2543 |
| 404 | 0.789 | 0.243 | 0.402 | 329 | 161 |
| 489 | 0.867 | 0.245 | 0.405 | 392 | 84 |
| 794 | 0.932 | 0.217 | 0.387 | 407 | 66 |
| 1467 | 0.946 | 0.241 | 0.392 | 465 | 22 |
| 2500 | 0.961 | 0.230 | 0.381 | — | — |
| 4153 | 0.967 | 0.266 | 0.412 | — | — |

确定性评估（256 个 episode；最后两行的大样本为 512 个）。速度档为 v* ∈ [0.5, 1.0)、[1.0, 1.5)、[1.5, 2.0] m/s。步态统计使用去抖后的脚部接触（去掉单步的接触抖动，最短相位 60 毫秒）：

| Checkpoint | 生存比例 | 归一化任务回报 | 各档回报 | 各档步频（Hz） | 各档腾空比例 | 判别器对策略样本的准确率 |
|------------|----------|---------------|----------|---------------|-------------|------------------------|
| 800 | 83.2% | 0.771 | 0.777 / 0.806 / 0.744 | 1.32 / 1.19 / 1.32 | 0.057 / 0.076 / 0.060 | 0.316 |
| 1400（512） | 92.4% | 0.867 | 0.907 / 0.862 / 0.835 | 1.14 / 1.21 / 1.48 | 0.051 / 0.073 / **0.176** | 0.110 |
| 2000 | 93.0% | 0.891 | 0.925 / 0.896 / 0.863 | 1.15 / 1.07 / 1.19 | 0.043 / 0.068 / 0.072 | 0.139 |
| 2400 | 93.4% | 0.889 | 0.924 / 0.888 / 0.863 | 1.15 / 1.11 / 1.38 | 0.031 / 0.069 / 0.086 | 0.032 |
| 2800 | 94.1% | 0.884 | 0.936 / 0.861 / 0.861 | 1.17 / 1.06 / 1.34 | 0.026 / 0.067 / 0.061 | 0.016 |
| 3200 | 94.5% | 0.904 | 0.913 / 0.878 / 0.914 | 1.22 / 1.15 / 1.27 | 0.037 / 0.061 / 0.062 | 0.020 |
| 3600 | 94.1% | 0.899 | 0.913 / 0.890 / 0.893 | 1.30 / 1.23 / 1.27 | 0.047 / 0.061 / 0.070 | 0.015 |
| **4000（512）** | **94.7%** | **0.918** | 0.924 / 0.903 / 0.923 | 1.13 / 1.10 / 1.32 | 0.040 / 0.053 / 0.081 | 0.020 |

`model_4000` 的其他指标：平均 episode 9.49 秒，速度跟踪误差 0.40 m/s（质心速度对比 v*·d*），关节速度平滑度 0.48，上半身幅度 0.66 rad。

**与论文对比（表 1、§8.2）：**
- 归一化任务回报：**0.918**（1 个种子，512 个 episode），论文中 Humanoid 用 Locomotion 数据集做 Target Heading 是 **0.90 ± 0.01**（3 个种子 × 32 个 episode）。论文中只用走路或只用跑步数据集的运动先验分别为 0.46 和 0.63。整体水平一致。
- 步态与速度：在每个 checkpoint 上，腾空比例都随目标速度档位单调上升，最高档的步频也最高。最明显的切换出现在第 1400 轮（腾空比例 5% → 7% → 18%，步频 1.14 → 1.48 Hz）；之后的 checkpoint 为了更高的任务回报减少了一部分腾空（最高档腾空约 6% 到 9%）。论文报告约 1 m/s 时走、约 2.5 m/s 时慢跑、接近 4.5 m/s 时快跑；我们的 v* 上限只有 2.0 m/s（受 G1 和数据的限制），正好处在人类从走到跑的切换点附近，所以在这个范围内出现部分切换是预期的结果。
- 在确定性策略上判别器没有塌缩（第 4000 轮对策略样本的准确率为 0.02）。
- 视频：`results/e2_r1/play_model_4000.mp4`（20 秒，随机 v*）、`play_model_4000_single.mp4`（单个 20 秒 episode，不自动重置）、`play_model_4000_v0.6.mp4` 和 `play_model_4000_v1.9.mp4`（各一个 episode，v* 分别固定为 0.6 和 1.9 m/s）。
- 视频检查：单个 20 秒 episode 以超时结束（没有摔倒），两个固定速度的 episode 都撑满了 10 秒。v* = 0.6 时 G1 直立行走，手臂自然下垂；v* = 1.9 时它身体前倾、弯臂摆动、大步前进（慢跑或跑步的姿态），目标速度箭头和实际速度箭头几乎重合。
- E2 过程中修正的指标问题：原始的脚部接触信号会出现单步抖动，导致步频被高估到 2 到 3 Hz。现在 `stride_frequency` 和 `flight_fraction` 都先经过 `metrics.debounce_contact`（最短相位 60 毫秒）处理，并配有测试。

### E3：在 E2 上做消融（2026-12-05 启动 E3a 之前登记）

三次运行，每次都**与 E2-r1 完全相同，只改一处**，各跑 2500 轮（E2-r1 大约在第 2400 轮进入平台期），依次运行。都与 E2-r1 自身在相同迭代次数（1000 / 2000 / 2400）的 checkpoint 对比，评估方式同样是 256 个确定性 episode。共同的命令参数：`--experiment e2 --num-envs 4096 --agent.clip 0.2 --action-param mimickit --iterations 2500 --save-every 200`。

| 运行 | 唯一改动 | 参数 | 论文结论 / 要回答的问题 |
|------|----------|------|------------------------|
| E3a `e3_nogp` | 去掉梯度惩罚，`w_gp = 0` | `--agent.w-gp 0` | 论文（§5.4，消融）：没有梯度惩罚时训练不稳定，动作质量下降 |
| E3b `e3_mimickit` | MimicKit 变体：BCE 损失、`−log(1 − D)` × 2 的 reward、梯度惩罚在数据和策略样本上取平均、输出层权重 L2 0.01、判别器权重衰减 1e-4、Φ 加入根节点高度（83 维）。**部分实现**：没有实现 MimicKit 的 10 步判别器历史 | `--variant mimickit` | 作者后来在代码里做的改动影响有多大？ |
| E3c `e3_noreplay` | 判别器的策略样本只取自本轮的转移（不用回放池 B） | `--agent.no-use-replay` | 论文（§6.3）：回放池防止判别器过拟合最新策略，从而让训练更稳定 |

每次运行报告：训练曲线（任务/风格 reward、episode 长度），第 1000 / 2000 / 2400 / final 轮的确定性判别器准确率和评估结果，以及简短结论。预期：(a) 更差或不稳定；(b) 整体相近，reward 的尺度可能不同；(c) 更差或振荡更明显。

### E4：AMP（E2-r1 的 `model_4000`）对比 g1_mjlab 第 17 轮（`results_r17/model_2998.pt`），2026-12-05

脚本 `python -m g1_amp.scripts.e4_compare`（g1_mjlab 只读使用：用它自己的环境配置（play 模式），固定直行指令，只保留 reset 模式的事件，即不加域随机化、不加推扰；它的 checkpoint 用 mjlab 的 rsl-rl runner 加载）。每个速度跑 64 个 10 秒的确定性 episode，直线行走；指标只统计 2 秒预热之后的稳态（AMP 从随机动捕状态开始，g1_mjlab 从默认站姿开始）。输出：`results/e4/e4_metrics.json`，图片 `docs/figures/e4_side_by_side.png`。

| 指标 | 0.5 m/s AMP | 0.5 m/s g1_mjlab | 1.0 m/s AMP | 1.0 m/s g1_mjlab |
|------|-------------|------------------|-------------|------------------|
| 速度跟踪误差（m/s，质心速度对比指令） | 0.229 | **0.033** | 0.257 | **0.077** |
| 前进速度比 | 1.02 | 0.97 | 0.81 | 0.96 |
| 10 秒生存比例 | 98.4% | 100% | 87.5% | 100% |
| 关节速度平滑度，全部 29 个关节（平均 abs Δq̇） | 0.240 | **0.143** | 0.287 | 0.270 |
| 关节速度平滑度，12 个腿部关节 | 0.364 | **0.315** | **0.435** | 0.582 |
| 上半身幅度（rad，腰 + 手臂） | **0.55** | 0.019 | **0.54** | 0.030 |

**两边的设置不同，解读时要注意：** g1_mjlab 第 17 轮只驱动 12 个腿部关节，腰和手臂用 PD 锁住，使用步态相位时钟和手工设计的速度跟踪 reward，并加了域随机化；AMP 驱动全部 29 个关节，没有相位时钟，只有一半的 reward 来自任务（另一半是风格）。“全部关节”的平滑度对 g1_mjlab 有利，因为它有 17 个关节保持不动；只看腿部关节的那一行比较更公平。

**结论：** 手调的跟踪策略对指令速度的跟踪精度高 3 到 7 倍，在这些速度下从不摔倒。AMP 产生了明显像人的全身动作（手臂摆动约 0.54 rad，而锁死的手臂只有约 0.02 到 0.03 rad；见图），并且在 1.0 m/s 时腿部动作更平滑，但速度跟踪不够精确（部分误差来自人类步态中质心的自然左右摆动），在 1.0 m/s 时稳定性也较差（87.5% 对 100%）。

**E3 结果（2026-12-05/06）。** 三次运行都完成了 2500 轮；每个 checkpoint 用 256 个确定性 episode 评估。GPU 与 fork B 的 SuperMimic S3/S4 共用（每轮 6 到 10 秒）。E3b 的 `config.json` 是在变体设置生效之前写出的（`train.py` 已修复；该文件已手动更正，checkpoint 中的 `cfg` 一直是正确的）。图：`docs/figures/e3_curves.png`。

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

### E2 多种子：e2_s2、e2_s3（2026-12-06 启动前登记）

目的：论文表 1 报告的是 3 个种子的均值 ± 标准差，而我们目前的运行都只有 1 个种子。再用**与 E2-r1 完全相同的设置**跑两次 E2，各 2500 轮（与 E3 对齐），依次运行，每次只在 GPU 空闲显存不少于 3 GiB 时启动。

| 运行 | 种子 | 与 E2-r1 的命令差别 |
|------|------|-------------------|
| E2-r1（已有） | 0 | —（只调用了 `torch.manual_seed(0)`；环境的 `cfg.seed` 为 None） |
| `e2_s2` | 2 | `--seed 2 --iterations 2500` |
| `e2_s3` | 3 | `--seed 3 --iterations 2500` |

种子设置：`train.py` 调用 `torch.manual_seed(seed)`，现在还会把种子传给 mjlab 环境（`cfg.seed`），环境构建时会同时设置 Python、NumPy、Warp 和 torch 的随机数。任务用到的环境随机性（RSI 采样帧、heading 指令、策略噪声）都经过 torch，所以换种子是有效的；MuJoCo-Warp 本身不是完全确定性的。通过对比与 E2-r1 第一轮的日志来确认。

评估：用 256 个 episode 的协议评估三个种子的第 2400 轮 checkpoint；报告归一化任务回报、生存比例、判别器在确定性策略上的准确率、各速度档腾空比例的均值 ± 标准差。

**E2 多种子结果（2026-12-06）。** 确认种子生效（环境日志显示 "Environment seed 2/3"；第一轮的指标与 E2-r1 不同）。两次运行都完成了 2500 轮。评估：第 2400 轮 checkpoint，256 个确定性 episode；标准差为 3 个种子的样本标准差（n − 1）。

| 种子 | 归一化任务回报 | 生存比例 | 判别器在确定性策略上的准确率 | 腾空比例（0.5–1.0 / 1.0–1.5 / 1.5–2.0 m/s） | 步频（Hz） |
|------|---------------|----------|---------------------------|-------------------------------------------|-----------|
| 0 (`e2_r1`) | 0.889 | 93.4% | 0.032 | 3.1% / 6.9% / 8.6% | 1.15 / 1.11 / 1.38 |
| 2 (`e2_s2`) | 0.897 | 93.8% | 0.050 | 4.6% / 6.4% / 10.5% | 1.10 / 1.06 / 1.39 |
| 3 (`e2_s3`) | 0.913 | 94.9% | 0.239 | 3.7% / 6.0% / 6.1% | 1.22 / 1.13 / 1.21 |
| **均值 ± 标准差** | **0.900 ± 0.012** | 94.0 ± 0.8% | 0.107 ± 0.115 | 3.8 ± 0.8 / 6.5 ± 0.4 / 8.4 ± 2.2 % | 1.15 ± 0.06 / 1.10 ± 0.03 / 1.33 ± 0.10 |

- **归一化任务回报 0.900 ± 0.012，论文为 0.90 ± 0.01**（表 1，Humanoid Target Heading，Locomotion 数据集，同样是 3 个种子）。这个结果在多个种子上都成立，而不只是最好的那一次运行。
- **从走到跑的趋势是一致的：** 三个种子的腾空比例都从最低速档到最高速档严格上升（平均 3.8% → 6.5% → 8.4%）。步频在种子 0 和 2 中最高档最高，但种子 3 并非如此（1.21 Hz，低速档为 1.22 Hz），所以步频是较弱的信号。
- 判别器在确定性策略上的准确率在种子 0 和 2 中较低（0.03 到 0.05），在种子 3 中较高（0.24），所以离散程度较大：在这个 checkpoint 上，种子 3 的动作不那么像数据。

### 修正：早期运行的 config.json（2026-12-07）

`train.py` 以前在 `apply_experiment()` 覆盖实验相关的 agent 参数之前就写出 `config.json`，所以早期运行的 `agent` 部分记录的是覆盖前的值。逐一对照每次运行的 checkpoint `cfg`：**e1_r1、e1_r2、e1_r3 和 smoke_e1** 记录的是 `w_G = 0.5、w_S = 0.5、γ = 0.99`，而训练实际用的是 `0、1、0.95`。E2/E3 的所有运行除了列表和元组的格式差异外都是正确的（e3_mimickit 之前已手动修正）。对受影响的四次运行，`agent` 部分按 checkpoint 的 `cfg` 重新生成，所有顶层字段保持不变，原文件保存为 `config.orig.json`；e1_r1/e1_r2 补上了显式的 `action_param: "mjlab"`（它们早于该开关）。从现在起 checkpoint 还会保存 `run_args`（experiment、variant、action_param、seed、num_envs），evaluate / play / e4_compare 通过 `resolve_run_settings` 确定运行设置（显式指定 > config.json > checkpoint 的 `run_args` > 旧版默认值并打印警告）。测试：`tests/test_scripts.py`。

### E1-r4：带学习率衰减的单片段模仿（2026-12-07 启动前登记）

**相对 E1-r3 只改一处：** 三个学习率（actor 1e-4、critic 1e-4、判别器 2.5e-4）在 3600 轮内线性衰减到 0.1 倍（`--agent.lr-decay-iters 3600 --agent.lr-final-frac 0.1`）。其余完全相同：`walk1_subject5`，`w_G = 0`，γ = 0.95，变体 `paper`，动作参数化 D1（MimicKit），裁剪 0.2，4096 个环境 × 32 步，种子 0，3600 轮，每 200 轮保存 checkpoint。输出在 `results/e1_r4/`。只在 `/tmp/pwsearch/S6_DONE` 出现且 GPU 空闲显存足够时启动。

**原因：** E1-r3 的待解决问题，生存比例在不同 checkpoint 之间在 27% 到 73% 之间振荡；恒定的 GPU 规模步长是一个可能原因。

**评估：** 从第 1600 轮起每 400 轮用 256 个 episode 的协议评估一次（1600、2000、2400、2800、3200、3600）。“明显更稳定”的定义：这些 checkpoint 的生存比例离散程度小于 E1-r3（第 1600 到 3600 轮为 27.3% 到 73.0%，即 39.1/27.3/73.0/53.5/55.5/72.7%），并且最终生存比例不更低。然后对更好的那种 E1 设置再跑 2 个种子（各 3600 轮，依次运行），报告最终生存比例的均值 ± 标准差。

**E1-r4 结果（完成 3600 轮）。** 确定性评估，256 个 episode：

| Checkpoint | 1600 | 2000 | 2400 | 2800 | 3200 | 3600 |
|------------|------|------|------|------|------|------|
| E1-r4 生存比例（学习率衰减到 0.1 倍） | 67.2% | 55.5% | **9.8%** | 55.9% | 69.1% | **80.5%** |
| E1-r4 平均 episode（秒） | 7.96 | 7.52 | 4.49 | 7.21 | 7.81 | 8.46 |
| E1-r4 判别器对策略样本的准确率 | 0.013 | 0.016 | 0.048 | 0.012 | 0.008 | 0.005 |
| E1-r3 生存比例（恒定学习率） | 39.1% | 27.3% | 73.0% | 53.5% | 55.5% | 72.7% |

**按事先登记的标准判定：不算明显更稳定。** 最终生存比例更高（80.5% 对 72.7%），并且当步长降到约 0.4 倍以下后，最后三个 checkpoint 单调上升（55.9 → 69.1 → 80.5%）；但第 2400 轮跌到 9.8%，使第 1600 到 3600 轮的离散程度*大于* E1-r3（范围 9.8% 到 80.5%，对比 27.3% 到 73.0%；标准差 24.6 对 18.0 个百分点）。按启动前登记的规则，另外两个 E1 种子使用 **E1-r3 的设置**（恒定学习率）。

### E1 多种子：e1_s2、e1_s3（2026-12-07 启动前登记）

用 **E1-r3 的设置**（恒定学习率；`walk1_subject5`，`w_G = 0`，γ = 0.95，论文变体，D1 动作参数化，裁剪 0.2，4096 个环境 × 32 步）再跑两次，种子 2 和 3，各 3600 轮，每 200 轮保存 checkpoint。输出在 `results/e1_s2/`、`results/e1_s3/`。**同时运行**（协调者的调度变更；每个约 2 GiB；只有空闲显存不少于 4.5 GiB 时才一起启动）：GPU 争用使每轮耗时不能与 E1-r3 比较，所有对比都按迭代数进行。评估：最终 checkpoint（第 3600 轮），256 个 episode；报告种子 0（E1-r3）、2、3 的最终生存比例均值 ± 标准差。

**E1 多种子结果（2026-12-08）。** 两次运行都完成了 3600 轮（同时运行）。每个 checkpoint 256 个确定性 episode；标准差为 3 个种子的样本标准差。

| 种子 | 第 2400 轮生存比例 | 第 3200 轮生存比例 | 第 3600 轮生存比例（最终） | 第 3600 轮平均 episode（秒） | 第 3600 轮判别器对策略样本的准确率 |
|------|----------------|----------------|------------------------|------------------------|----------------------|
| 0 (`e1_r3`) | 73.0% | 55.5% | **72.7%** | 8.43 | 0.007 |
| 2 (`e1_s2`) | 67.6% | 22.7% | **53.5%** | 7.45 | 0.011 |
| 3 (`e1_s3`) | 20.7% | 58.6% | **35.9%** | 6.55 | 0.020 |
| **均值 ± 标准差** | | | **54.0 ± 18.4%** | 7.48 ± 0.94 | |

- **E1-r3 设置的最终生存比例：54.0 ± 18.4%**（3 个种子，种子 0 即 E1-r3）。
- 振荡在新种子中同样出现（种子 2 在第 2400/3200/3600 轮为 67.6 → 22.7 → 53.5%；种子 3 为 20.7 → 58.6 → 35.9%），说明这个待解决的问题是该设置本身的特性，而不是某一次运行的偶然。所有种子中判别器在确定性策略上的准确率都很低（0.011 到 0.020）。
- 作为参考，E1-r4（学习率衰减，1 个种子）最终达到 80.5%，高于所有恒定学习率的种子，但由于第 2400 轮的低谷，它没有达到事先登记的稳定性标准。
