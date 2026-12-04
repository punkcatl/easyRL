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
