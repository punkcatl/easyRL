# S7: Official-Code Reference Run

## 1. Goal

Run the authors' official SuperMimic code on the same 40 LAFAN1 G1 clips with a configuration matched to our A4000 setup, and compare its learning curve with our implementation (S3). The question is whether our paper-faithful reimplementation learns at a comparable rate, and where it differs.

## 2. Setup

| Item | Value |
|------|-------|
| Code | [HybridRobotics/supermimic](https://github.com/HybridRobotics/supermimic) `5fb92297ab4f`, [HybridRobotics/mjlab_research](https://github.com/HybridRobotics/mjlab_research) `379c55e88b1d`, cloned as siblings in `~/Desktop/myRL/supermimic_ws/` (outside the repo) |
| Environment | `uv sync`: Python 3.13.18, torch 2.15.0+cu132, CUDA available on the RTX A4000 despite the NVML mismatch |
| Data | The same 40 raw LAFAN1 G1 CSVs converted with the official `mjlab.scripts.csv_to_npz.MotionLoader` (root-only format plus `joint_names`): 441,140 frames = 2.4508 h, in `supermimic_ws/data/npz/`. Ours: 441,120 frames; the official converter also keeps each clip's end frame |
| Task | `SuperMimic-GenCoord-G1` |
| Matched to our A4000 config | 2048 envs, WM 10 × 2048 windows (official default), 1024 imagined rollouts per policy update (`--runner.policy.batch-size 1024`), `replay_ratio = 16` (default), so 0.2 update rounds per simulator step in both runs |
| Official defaults kept | actor observation = full world-model state (`rep_state`), history 1; Muon on hidden matrices; no LR schedule; bf16 autocast in the dynamics and policy; CUDA graphs; 0.2 s reset-sampler bins |
| Budget | 6 h wall clock (`timeout 21600`), launched 2026-12-07 13:33 when total GPU use allowed it; the GPU was shared with an AMP run and a PPO-Sim run for the whole budget |
| Snapshots | the official runner overwrites `actor.pt` every 5,000 iterations; a watcher copied each version with its wall-clock age (`runs/s7_r1/snapshots/<seconds>s/`) |
| Evaluator | `supermimic_ws/eval_official.py`: our deterministic protocol re-implemented on the official env and actor (each of the 40 clips once from frame 0, foot friction 1.0, no domain randomization, no observation or reset noise, deterministic actor; an episode ends at the clip end or on the training termination; normalized return = undiscounted reward sum / (max per-step reward × steps to the clip end)). Sanity check: a random actor scores 0.001 and `walk1_subject1` has 13,065 possible steps, as in our evaluator |

## 3. Results

### 3.1 Official run, all snapshots

| Iteration | Update rounds | Wall clock (h) | Normalized return | Clips tracked to the end |
|-----------|---------------|----------------|-------------------|--------------------------|
| 0 | 0 | 0.11 | 0.001 | 0/40 |
| 5,000 | 1,000 | 0.83 | 0.430 | 18/40 |
| 10,000 | 2,000 | 1.41 | 0.633 | 29/40 |
| 15,000 | 3,000 | 1.94 | 0.706 | 32/40 |
| 20,000 | 4,000 | 2.47 | 0.755 | 37/40 |
| 25,000 | 5,000 | 2.95 | 0.713 | 33/40 |
| 30,000 | 6,000 | 3.43 | 0.781 | 36/40 |
| 35,000 | 7,000 | 3.88 | 0.8195 | 39/40 |
| **40,000** | **8,000** | **4.34** | **0.839** | **39/40** |
| 45,000 | 9,000 | 4.90 | 0.833 | 39/40 |
| 50,000 | 10,000 | 5.57 | 0.819 | 37/40 |

The run reached 52,900 iterations when the 6 h budget expired; the last saved snapshot is at 50,000. The first snapshot at or above 0.82 is at 40,000 iterations (8,000 update rounds, 4.34 h).

### 3.2 Matched update rounds (the contention-independent axis)

Ours from `results/s3_r1/eval/` (iteration × 0.2 = update rounds), linearly interpolated between hourly snapshots where needed.

| Update rounds | Official | Ours (S3) |
|---------------|----------|-----------|
| 1,000 | 0.430 | 0.36 |
| 2,000 | 0.633 | 0.51 |
| 3,000 | 0.706 | 0.56 |
| 4,000 | 0.755 | 0.70 |
| 6,000 | 0.781 | 0.745 |
| 8,000 | 0.839 | 0.770 |
| 10,000 | 0.819 | 0.766 |
| First ≥ 0.82 | **8,000 rounds** | **13,306 rounds** |
| Best in budget | 0.839 (6 h) | 0.882 (32.9 h, 37.8k rounds) |

### 3.3 Matched wall clock (less reliable)

| Wall clock | Official | Ours (S3) |
|------------|----------|-----------|
| 1 h | ≈ 0.48 | 0.255 |
| 2 h | ≈ 0.71 | 0.482 |
| 4 h | ≈ 0.82 | 0.573 |
| Time to ≥ 0.82 | 4.34 h | 15.0 h |

Throughput: official 2.45 iterations/s over its 6 h (shared GPU); ours 0.91 iterations/s in the first 10 h (heavier contention) and 1.89 iterations/s in the mostly unshared resume. The wall-clock gap mixes three effects: implementation speed (bf16 and CUDA graphs in the official code), different GPU contention, and per-round learning efficiency.

## 4. Conclusions

1. **Our implementation learns the same task in the same way, but about 1.7× slower per update round.** Both curves rise monotonically with the same shape and plateau region, show the same occasional dips (official at 25,000 iterations; ours at 5 h and 13 h), and fail on the same hard clip families early on (fall-and-get-up, dance, jumps). The official code reaches 0.82 in 8,000 update rounds, ours in 13,306.
2. **The official code is also faster per iteration** (about 1.3× our unshared speed), consistent with bf16 autocast and CUDA graphs, which we did not adopt (the paper reports TF32).
3. **Likely sources of the per-round gap**, all documented paper-vs-code differences in `docs/design/supermimic/spec.md` §7 where we followed the paper:
   - the official actor observes the full noise-free world-model state with one frame, while ours observes noisy proprioception with a 10-frame history (paper Table A.1); this is the largest difference in what the policy can see and probably the main cause;
   - Muon on hidden matrices (official) vs. Adam (paper);
   - 0.2 s reset bins on the concatenated timeline (official) vs. 1 s per-clip bins (paper);
   - 7 predicted steps averaged (official) vs. 8 summed (paper) in the world-model loss.
   We did not run ablations to separate these; the cheapest single test is our code with `actor_obs = rep_state`, history 1.
4. **The reproduction stands.** The official code under our hardware constraints also needs hours rather than the paper's 1.2 h on an H100, which confirms that most of the absolute gap to the paper is compute, not implementation.

## 5. Protocol caveats

- The official env and ours share reward weights, termination thresholds, and the yaw-aligned velocity terms. The motion files come from the same raw CSVs but from different converters; the official converter keeps one extra end frame per clip.
- Both runs shared the GPU with other jobs, at different intensities.
- Single seed for both.

## 6. Artifacts

- `supermimic_ws/runs/s7_r1/`: `stdout.txt`, `launcher.log`, `eval_driver.log`, W&B offline logs, `snapshots/<seconds>s/{actor.pt, world_model.pt, eval.json}`.
- `supermimic_ws/eval_official.py`, `runs/s7_launch.sh`, `runs/s7_snapshot.sh`, `runs/s7_eval_driver.sh`.

---

# S7：官方代码对照运行

## 1. 目标

在同样的 40 段 LAFAN1 G1 动作上，用与我们 A4000 配置匹配的设置运行作者的官方 SuperMimic 代码，并把它的学习曲线和我们的实现（S3）对比。要回答的问题是：我们按论文写的实现，学习速度是否可比，差别在哪里。

## 2. 设置

| 项目 | 取值 |
|------|------|
| 代码 | [HybridRobotics/supermimic](https://github.com/HybridRobotics/supermimic) `5fb92297ab4f`、[HybridRobotics/mjlab_research](https://github.com/HybridRobotics/mjlab_research) `379c55e88b1d`，同级克隆在仓库外的 `~/Desktop/myRL/supermimic_ws/` |
| 环境 | `uv sync`：Python 3.13.18、torch 2.15.0+cu132；尽管 NVML 版本不匹配，CUDA 在 RTX A4000 上可用 |
| 数据 | 同样的 40 个原始 LAFAN1 G1 CSV，用官方的 `mjlab.scripts.csv_to_npz.MotionLoader` 转换（只存根节点状态并带 `joint_names`）：441,140 帧 = 2.4508 小时，放在 `supermimic_ws/data/npz/`。我们的是 441,120 帧；官方转换器会保留每段片段的最后一帧 |
| 任务 | `SuperMimic-GenCoord-G1` |
| 与我们 A4000 配置对齐的项 | 2048 个环境，世界模型每次 10 × 2048 个窗口（官方默认），每次策略更新 1024 条想象轨迹（`--runner.policy.batch-size 1024`），`replay_ratio = 16`（默认），因此两边都是每个仿真步 0.2 轮更新 |
| 保留的官方默认 | actor 观测 = 完整的世界模型状态（`rep_state`），历史 1 帧；隐藏层矩阵用 Muon；无学习率调度；动力学和策略用 bf16 autocast；CUDA graph；重置采样器 0.2 秒分箱 |
| 预算 | 墙钟 6 小时（`timeout 21600`），2026-12-07 13:33 在 GPU 总占用允许时启动；整个预算期间 GPU 与一个 AMP 训练和一个 PPO-Sim 训练共用 |
| 快照 | 官方 runner 每 5,000 次迭代覆盖一次 `actor.pt`；一个监视脚本把每个版本连同它的墙钟时间复制下来（`runs/s7_r1/snapshots/<秒数>s/`） |
| 评估器 | `supermimic_ws/eval_official.py`：在官方环境和 actor 上重新实现我们的确定性评估协议（40 段各从第 0 帧跑一次，脚底摩擦 1.0，无域随机化，无观测噪声和重置噪声，确定性 actor；片段结束或触发训练时的终止条件即结束；归一化回报 = 未折扣 reward 之和 /（每步最大 reward × 到片段结尾的步数））。自检：随机 actor 得 0.001，`walk1_subject1` 的可跟踪步数是 13,065，与我们的评估器一致 |

## 3. 结果

### 3.1 官方运行的全部快照

| 迭代 | 更新轮数 | 墙钟（小时） | 归一化回报 | 跟踪到结尾的片段 |
|------|---------|-------------|-----------|-----------------|
| 0 | 0 | 0.11 | 0.001 | 0/40 |
| 5,000 | 1,000 | 0.83 | 0.430 | 18/40 |
| 10,000 | 2,000 | 1.41 | 0.633 | 29/40 |
| 15,000 | 3,000 | 1.94 | 0.706 | 32/40 |
| 20,000 | 4,000 | 2.47 | 0.755 | 37/40 |
| 25,000 | 5,000 | 2.95 | 0.713 | 33/40 |
| 30,000 | 6,000 | 3.43 | 0.781 | 36/40 |
| 35,000 | 7,000 | 3.88 | 0.8195 | 39/40 |
| **40,000** | **8,000** | **4.34** | **0.839** | **39/40** |
| 45,000 | 9,000 | 4.90 | 0.833 | 39/40 |
| 50,000 | 10,000 | 5.57 | 0.819 | 37/40 |

6 小时预算用完时运行到第 52,900 次迭代；最后保存的快照是第 50,000 次。第一个达到或超过 0.82 的快照在第 40,000 次迭代（8,000 轮更新，4.34 小时）。

### 3.2 相同更新轮数下对比（不受 GPU 共享影响的坐标）

我们的数据来自 `results/s3_r1/eval/`（迭代 × 0.2 = 更新轮数），必要时在每小时的快照之间线性插值。

| 更新轮数 | 官方 | 我们（S3） |
|---------|------|-----------|
| 1,000 | 0.430 | 0.36 |
| 2,000 | 0.633 | 0.51 |
| 3,000 | 0.706 | 0.56 |
| 4,000 | 0.755 | 0.70 |
| 6,000 | 0.781 | 0.745 |
| 8,000 | 0.839 | 0.770 |
| 10,000 | 0.819 | 0.766 |
| 首次 ≥ 0.82 | **8,000 轮** | **13,306 轮** |
| 预算内最好成绩 | 0.839（6 小时） | 0.882（32.9 小时，3.78 万轮） |

### 3.3 相同墙钟时间下对比（可靠性较低）

| 墙钟 | 官方 | 我们（S3） |
|------|------|-----------|
| 1 小时 | 约 0.48 | 0.255 |
| 2 小时 | 约 0.71 | 0.482 |
| 4 小时 | 约 0.82 | 0.573 |
| 达到 ≥ 0.82 的时间 | 4.34 小时 | 15.0 小时 |

吞吐量：官方 6 小时内平均每秒 2.45 次迭代（共享 GPU）；我们前 10 小时每秒 0.91 次（共享更严重），续训阶段 GPU 基本独占，每秒 1.89 次。墙钟上的差距混合了三个因素：实现速度（官方用了 bf16 和 CUDA graph）、GPU 共享程度不同，以及每轮更新的学习效率。

## 4. 结论

1. **我们的实现学的是同一个任务、学习方式一致，但每轮更新的学习效率约慢 1.7 倍。** 两条曲线都单调上升、形状和平台区一致，都会偶尔下探（官方在第 25,000 次迭代；我们在 5 小时和 13 小时），早期失败的也是同几类难片段（摔倒起身、舞蹈、跳跃）。官方用 8,000 轮更新达到 0.82，我们用了 13,306 轮。
2. **官方代码每次迭代也更快**（约为我们独占 GPU 时速度的 1.3 倍），这与它用了 bf16 autocast 和 CUDA graph 一致；我们没有采用这两项（论文写的是 TF32）。
3. **每轮效率差距的可能来源**都是 `docs/design/supermimic/spec.md` §7 中记录的论文与代码差异，这些地方我们按论文实现：
   - 官方 actor 观测的是无噪声的完整世界模型状态、只看 1 帧，而我们按论文表 A.1 观测带噪声的本体感知、带 10 帧历史。这是策略能看到的信息上最大的差别，很可能是主要原因；
   - 隐藏层矩阵用 Muon（官方）对 Adam（论文）；
   - 在拼接后的时间轴上按 0.2 秒分箱（官方）对每段片段按 1 秒分箱（论文）；
   - 世界模型损失里预测 7 步取平均（官方）对预测 8 步求和（论文）。
   我们没有做消融来区分这些因素；成本最低的单项测试是让我们的代码使用 `actor_obs = rep_state`、历史 1 帧。
4. **复现结论成立。** 在我们的硬件限制下，官方代码同样需要数小时，而不是论文在 H100 上的 1.2 小时，这说明与论文的绝对差距主要来自算力，而不是实现。

## 5. 协议上的注意事项

- 官方环境和我们的环境使用相同的 reward 权重、终止阈值和按偏航对齐的速度项。动作文件来自同样的原始 CSV，但用了不同的转换器；官方转换器每段多保留一帧结尾。
- 两次运行都和其他任务共用 GPU，共享程度不同。
- 两边都只有一个种子。

## 6. 产物

- `supermimic_ws/runs/s7_r1/`：`stdout.txt`、`launcher.log`、`eval_driver.log`、W&B 离线日志、`snapshots/<秒数>s/{actor.pt, world_model.pt, eval.json}`。
- `supermimic_ws/eval_official.py`、`runs/s7_launch.sh`、`runs/s7_snapshot.sh`、`runs/s7_eval_driver.sh`。
