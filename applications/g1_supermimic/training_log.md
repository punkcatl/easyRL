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
