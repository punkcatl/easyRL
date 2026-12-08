# AMP and SuperMimic: Open Items

Status as of 2026-12-08. Results and decisions so far: `docs/design/weekend_report_2026-12-07.md`, `docs/design/review_log_2026-12-08.md`, and each project's `docs/` and `training_log.md`.

## Decisions for the Owner

- [ ] Merge `feat/amp-supermimic` into `main` or open a pull request (the branch is pushed; `main` is untouched).

## AMP (applications/g1_amp)

- [ ] **E1 survival oscillates** across checkpoints (3 seeds: 54.0 ± 18.4% at the final checkpoint; LR decay reached 80.5% but did not remove the oscillation). Untried ideas, one at a time:
  - train the discriminator on the current rollout's transitions as well as the replay buffer (as MimicKit does);
  - a longer or lower final low-learning-rate phase;
  - the 10-step discriminator observation history of MimicKit (not implemented; the current MimicKit variant is partial).
- [ ] E3 ablations and E4 comparison are single-seed; add seeds if they are to be cited.
- [ ] The paper's "replay buffer stabilizes the discriminator" claim did not reproduce at GPU batch sizes; a test with CPU-scale batches (4096 samples per iteration) would show whether it is a scale effect.

## SuperMimic (applications/g1_supermimic)

- [ ] **Single-seed runs**: S3 (40 clips), S4, S5 and S8 have one seed each.
- [ ] **Remaining ~1.2× per-round gap to the official code** after the actor observation (S8 explains ~60%). Candidates, not yet ablated: Adam vs. Muon, 1 s per-clip vs. 0.2 s global reset bins, world-model loss (8 summed vs. 7 averaged steps), fp32/TF32 vs. bf16.
- [ ] S8 was run on a single clip; repeat on the 40 clips to confirm the attribution at the paper's scale.
- [ ] S4-r2 (PPO-Sim with LR floor 1e-4, non-paper) was stopped at 4 h; a full 10 h run would give a fair tuned-PPO baseline.
- [ ] S5 (horizon/critic) was scaled down to one clip; the paper ran it on the 40 LAFAN1 clips.
- [ ] BONES-SEED (the paper's 129,514-motion benchmark) is out of scope because of its license; only usable after confirming eligibility.

## Environment and Housekeeping

- [ ] Reboot the machine to fix the NVIDIA driver/NVML mismatch (`nvidia-smi` fails; CUDA works).
- [ ] Training results under `applications/*/results/` (gitignored) and `../supermimic_ws/` take several GB; prune old checkpoints when no longer needed.
- [ ] `docs/superpowers/plans/*.md` on `main` still contain absolute `/home/...` paths (pre-existing, already public; not touched by this branch).
- [ ] `go2_mjlab` and `g1_mjlab` both register a task package named `src`, which prints a harmless import warning in every mjlab process; renaming their packages would remove it.

---

# AMP 与 SuperMimic：待办事项

截至 2026-12-08 的状态。已有的结果和决定见 `docs/design/weekend_report_2026-12-07.md`、`docs/design/review_log_2026-12-08.md`，以及各项目的 `docs/` 和 `training_log.md`。

## 需要负责人决定的事项

- [ ] 把 `feat/amp-supermimic` 合并到 `main`，或者开一个 pull request（分支已推送，`main` 未改动）。

## AMP（applications/g1_amp）

- [ ] **E1 的生存比例在不同 checkpoint 之间振荡**（3 个种子在最终 checkpoint 为 54.0 ± 18.4%；学习率衰减达到 80.5%，但没有消除振荡）。尚未尝试的方向，一次只改一项：
  - 判别器除了回放池，也使用当前 rollout 的转移（MimicKit 的做法）；
  - 把最后的低学习率阶段拉得更长或降得更低；
  - MimicKit 的 10 步判别器观测历史（未实现；当前的 MimicKit 变体只是部分实现）。
- [ ] E3 消融和 E4 对比都只有一个种子；如果要引用，需要补种子。
- [ ] 论文中“回放池让判别器更稳定”的结论在 GPU 批量规模下没有复现；用 CPU 规模的批量（每轮 4096 个样本）测试一次，可以确认是否是规模造成的。

## SuperMimic（applications/g1_supermimic）

- [ ] **单种子的实验**：S3（40 段）、S4、S5 和 S8 都只有一个种子。
- [ ] **与官方代码剩余约 1.2 倍的每轮差距**（策略观测已解释约 60%）。尚未消融的候选：Adam 对 Muon、每段 1 秒分箱对全局 0.2 秒分箱、世界模型损失（8 步求和对 7 步平均）、fp32/TF32 对 bf16。
- [ ] S8 只在单片段上做过；需要在 40 段上重复，确认论文规模下的归因结论。
- [ ] S4-r2（学习率下限 1e-4 的 PPO-Sim，非论文设置）在 4 小时时停止；完整跑满 10 小时才能得到公平的调优 PPO 基线。
- [ ] S5（时域与 critic）缩小到了单片段；论文是在 40 段 LAFAN1 上做的。
- [ ] BONES-SEED（论文的 129,514 段动作 benchmark）因许可证问题不在范围内；只有确认符合条件后才能使用。

## 环境与清理

- [ ] 重启机器，修复 NVIDIA 驱动与 NVML 版本不匹配的问题（`nvidia-smi` 报错，CUDA 正常）。
- [ ] `applications/*/results/`（已被 gitignore 忽略）和 `../supermimic_ws/` 下的训练结果占用数 GB；不再需要时清理旧的 checkpoint。
- [ ] `main` 上的 `docs/superpowers/plans/*.md` 里仍有 `/home/...` 绝对路径（早已存在且已公开；本分支未改动）。
- [ ] `go2_mjlab` 和 `g1_mjlab` 都注册了名为 `src` 的任务包，导致每个 mjlab 进程都打印一条无害的导入警告；给它们的包改名即可消除。
