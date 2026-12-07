# Review Log (Night of 2026-12-07 to 2026-12-08)

Extra review rounds after the follow-up round, hunting obvious bugs only: math that disagrees with the paper, shape/frame/sign errors, numbers in docs that disagree with evaluation files, broken scripts. Each entry lists what was read and the outcome.

| # | Area | Files | Outcome |
|---|------|-------|---------|
| 1 | SuperMimic evaluation protocol | `scripts/evaluate.py` | OK: play mode keeps the training terminations; normalized return numerator and denominator both dt-scaled; one episode per clip from frame 0 (paper Appendix F) |
| 2 | SuperMimic imagination | `policy/imagination.py` | OK: reward scored against the pre-step reference (same order as the env), history shift and noise correct, reference holds at clip end |
| 3 | SuperMimic runner and reset sampler | `runner/runner.py`, `runner/reset_sampler.py` | OK: UTD credit accumulator; G_b bootstraps (0 after a fall, mean after clip end, next bin on time-out); 50/40/10 mixture; never resets on a clip's last frame |
| 4 | AMP evaluation | `scripts/evaluate.py` | OK; one latent risk found: a missing `action_param` silently defaulted to the old units. Fixed by `resolve_run_settings` (commit "fix(g1_amp): correct early-run configs ...") |
| 5 | AMP vs. g1_mjlab comparison | `scripts/e4_compare.py` | OK: same metrics, 2 s warm-up excluded for both, g1_mjlab used read-only without DR or pushes |
| 6 | SuperMimic goal window | `task/observations.py`, `task/motion_library.py` | OK: K = 10 frames, stride 5, clamped to the current clip; 6D rotation from the first two matrix columns; env and imagination share one function |
| 7 | SuperMimic sim context ξ | `wm/sim_context.py` | OK: each field normalized by its randomization range; COM offset relative to nominal; zeroed ranges in evaluation do not affect the actor |
| 8 | SuperMimic networks | `policy/networks.py` | OK: matches paper Table A.4 (32-D tanh latent, 2048-1024-512-256 encoder/decoder, 256-128 critic) |
| 9 | AMP reference state initialization | `tasks/amp_env_cfg.py` (`reset_from_motion`) | OK: env-origin offset on xy, wxyz quaternion, world-frame velocities |
| 10 | AMP action scaling | `robots/g1_cfg.py` | OK: 1.4 × max(\|q_low\|, \|q_high\|) from hard XML limits, zero-centered; asserts every joint is limited |
| 11 | Docs vs. evaluation files | `g1_supermimic/docs/results.md`, `g1_amp/docs/results.md` | OK: S3 (0.823 at 15 h, 0.882 final), S4 best 0.365, all six S5 frame-0 values, and the AMP E3 table at iteration 2400 match the eval JSON files |
| 12 | SuperMimic PPO-Sim baseline | `baselines/ppo_sim.py` (`gae`, `update`) | OK: matches rsl-rl PPO (time-out bootstrap folded into the reward, GAE cut at dones, diagonal-Gaussian KL, adaptive LR ×/÷1.5 at 2× / 0.5× the target KL, clipped value loss, entropy, grad clipping); its earlier handicap was the 1e-5 LR floor, not the implementation |
| 13 | Entry-point scripts | all 13 `scripts/*` and `motion/convert_lafan` modules of both projects | OK: every `--help` exits 0 after the path refactor; the only traceback is the known harmless `go2_mjlab` entry-point warning (`No module named 'src'`) from another installed project |
| 14 | AMP gait debouncing | `metrics.py` (`debounce_contact`, `_runs`) | OK: per-foot closing (fill air gaps < 3 steps) then opening (drop contact blips < 3 steps), checked on a synthetic signal; flight phases are not affected because each foot is in a long swing while both are airborne |
| 15 | Follow-up numbers in docs and weekend report | `g1_supermimic/docs/results.md`, `docs/design/weekend_report_2026-12-07.md` | OK: S4-r2 hourly evals (0.004 / 0.004 / 0.291 with 14 clips / 0.310 with 16 clips) match the eval JSON files; the report's S4-r1 (0.016) and SuperMimic (0.573) values at 4 h match as well |

---

# 审阅日志（2026-12-07 晚至 2026-12-08）

后续修复轮之后追加的审阅，只找明显的 bug：与论文不一致的公式、维度/坐标系/符号错误、文档数字与评估文件不一致、跑不通的脚本。每条记录审阅了什么以及结论。

| # | 范围 | 文件 | 结论 |
|---|------|------|------|
| 1 | SuperMimic 评估协议 | `scripts/evaluate.py` | 没问题：play 模式保留训练时的终止条件；归一化回报的分子分母都按 dt 缩放；每段从第 0 帧开始跑一次（论文附录 F） |
| 2 | SuperMimic 想象推演 | `policy/imagination.py` | 没问题：reward 用推进前的参考帧打分（与环境顺序一致），观测历史的平移和噪声正确，参考帧在片段末尾保持不动 |
| 3 | SuperMimic 主循环与重置采样器 | `runner/runner.py`、`runner/reset_sampler.py` | 没问题：UTD 累加器；G_b 的自举（摔倒为 0、片段结束取均值、超时取下一箱）；50/40/10 混合；不会在片段最后一帧重置 |
| 4 | AMP 评估 | `scripts/evaluate.py` | 没问题；发现一个潜在风险：缺少 `action_param` 时会悄悄按旧单位处理。已通过 `resolve_run_settings` 修复（提交 “fix(g1_amp): correct early-run configs ...”） |
| 5 | AMP 与 g1_mjlab 的对比 | `scripts/e4_compare.py` | 没问题：指标相同，两边都排除前 2 秒，g1_mjlab 只读使用且不加域随机化和推扰 |
| 6 | SuperMimic 目标窗口 | `task/observations.py`、`task/motion_library.py` | 没问题：K = 10 帧、间隔 5 步，截断在当前片段内；6D 旋转取矩阵前两列；环境与想象推演共用同一函数 |
| 7 | SuperMimic 仿真上下文 ξ | `wm/sim_context.py` | 没问题：各项按随机化范围归一化；质心偏移相对名义值；评估时范围为 0 不影响 actor |
| 8 | SuperMimic 网络 | `policy/networks.py` | 没问题：与论文表 A.4 一致（32 维 tanh 隐变量，2048-1024-512-256 编码器/解码器，256-128 critic） |
| 9 | AMP 参考状态初始化 | `tasks/amp_env_cfg.py`（`reset_from_motion`） | 没问题：水平方向加环境原点偏移，四元数为 wxyz，速度为世界系 |
| 10 | AMP 动作缩放 | `robots/g1_cfg.py` | 没问题：按 XML 硬限位取 1.4 × max(\|q_low\|, \|q_high\|)，以 0 为中心；断言每个关节都有限位 |
| 11 | 文档与评估文件 | `g1_supermimic/docs/results.md`、`g1_amp/docs/results.md` | 没问题：S3（15 小时 0.823、最终 0.882）、S4 最高 0.365、S5 六组从第 0 帧开始的评估值、AMP E3 第 2400 轮的表格，都与评估 JSON 一致 |
| 12 | SuperMimic PPO-Sim 基线 | `baselines/ppo_sim.py`（`gae`、`update`） | 没问题：与 rsl-rl 的 PPO 一致（超时自举并入 reward，GAE 在 done 处截断，对角高斯 KL，KL 超过目标 2 倍或低于一半时学习率除/乘 1.5，截断的价值损失，熵项，梯度裁剪）；之前被低估的原因是 1e-5 的学习率下限，不是实现问题 |
| 13 | 入口脚本 | 两个项目的全部 13 个 `scripts/*` 和 `motion/convert_lafan` | 没问题：路径重构后每个 `--help` 都以 0 退出；唯一的 traceback 是已知的、来自另一个已安装项目 `go2_mjlab` 的无害入口点警告（`No module named 'src'`） |
| 14 | AMP 步态去抖 | `metrics.py`（`debounce_contact`、`_runs`） | 没问题：逐只脚先做闭运算（补上短于 3 步的空隙）再做开运算（去掉短于 3 步的触地），用合成信号验证过；腾空期不受影响，因为双脚同时离地时每只脚都处在很长的摆腿期 |
| 15 | 文档和周末报告中的后续数字 | `g1_supermimic/docs/results.md`、`docs/design/weekend_report_2026-12-07.md` | 没问题：S4-r2 各小时评估（0.004 / 0.004 / 0.291、14 段 / 0.310、16 段）与评估 JSON 一致；报告中 4 小时时 S4-r1（0.016）和 SuperMimic（0.573）的数值也一致 |
