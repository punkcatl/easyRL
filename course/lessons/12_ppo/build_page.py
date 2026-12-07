"""12 PPO：近端策略优化 → 生成 index.html。

运行：  make page LESSON=12_ppo
   或： env PYTHONPATH= ~/miniconda3/envs/rl-course/bin/python lessons/12_ppo/build_page.py
输出：  lessons/12_ppo/index.html
页面上的数字全部来自 experiments.py / figures.py 里的实验（缓存在 course/.cache/12_ppo/）。
冷启动约 183 次训练（4 进程并行，合计约 4400 CPU·秒，视机器负载约 10~20 分钟）；有缓存时 1 分钟内重建。
"""
import math
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
COURSE = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(COURSE, "site"))
sys.path.insert(0, HERE)
import rl_page as pp  # noqa: E402

from rlcourse.common import set_torch_threads  # noqa: E402

set_torch_threads(1)

import numpy as np  # noqa: E402

import experiments as E  # noqa: E402
import figures as F  # noqa: E402
from rlcourse.algos.ppo import gaussian_kl  # noqa: E402
from rlcourse.algos.ppo_lane_keeping import lqr_lane_keeping  # noqa: E402

T0 = time.time()
E.run_all()                      # 先并行训练 / 读缓存（fork 前父进程不做 torch 训练）
print(f"训练/读缓存用时 {time.time() - T0:.1f} s")

# ---------------------------------------------------------------------------
# 页面里用到的数字
# ---------------------------------------------------------------------------
B = E.BASE
GT = F.grid_table()
ABL = dict(F.ablation_table())
KLS = F.kl_stop_table()
KAP = F.kappa_table()
TRJ = F.traj_stats()
LQR = F.lqr_return()
_, K_LQR = lqr_lane_keeping()
NO = E.NO_CLIP


def g(eps, k, lr, key, red="mean"):
    v = GT[(eps, k, lr)][key]
    return getattr(np, "nan" + red)(v) if red in ("mean", "min", "max") else v


def f0(x):
    return f"{x:.0f}"


def f1(x):
    return f"{x:.1f}"


def f2(x):
    return f"{x:.2f}"


def f3(x):
    return f"{x:.3f}"


def kl_fmt(x):
    return f"{x:.3f}" if x < 1 else f"{x:.1f}"


def steps_fmt(x):
    return "未达到" if np.isnan(x) else f"{x:,.0f}"


toy100 = F.toy_data(100, 0.2)
_mu = F.TOY_MU
_best_is = _mu[np.argmax(toy100["is"], axis=1)]
_cl_nc = F.climb_summary(E.NO_CLIP)
_cl_c = F.climb_summary("0.2")
_climb_line = np.mean([r["true"] for r in F.climb_runs(E.NO_CLIP)], axis=0)   # 图中黄线（10 个 seed 的均值）
abl_full = ABL["完整 PPO（本课默认）"]
kls = {name: (m, ep) for name, m, ep in KLS}
kls_names = [n for n, _, _ in KLS]
batch = B.n_envs * B.n_steps

V = {
    # 配置
    "batch": f"{batch:,}", "n_envs": f"{B.n_envs}", "n_steps": f"{B.n_steps}", "mb": f"{batch // B.n_minibatches}",
    "n_mb": f"{B.n_minibatches}", "epochs": f"{B.epochs}", "lr": f"{B.lr:g}", "eps": f"{B.clip_eps}",
    "total": f"{B.total_steps:,}", "n_upd": f"{B.total_steps // batch}", "gamma": f"{B.gamma}", "lam": f"{B.lam}",
    "grad_steps": f"{B.epochs * B.n_minibatches}", "nseeds": f"{len(E.SEEDS)}",
    "n_runs": f"{len(E.all_jobs())}", "target_kl": f"{E.TARGET_KL}",
    "rscale": f"{B.reward_scale}", "std0": f2(math.exp(B.log_std_init)),
    # 环境与 LQR
    "v": f0(F.P.v), "dt": f"{F.P.dt}", "horizon": f"{F.P.horizon}", "T_s": f0(F.P.horizon * F.P.dt),
    "dmax_deg": f0(F.P.delta_max * 180 / np.pi), "half_w": f"{F.P.half_width}",
    "R_min": f0(1 / F.P.kappa_max), "lqr": f1(LQR), "lqr_nf": f1(KAP["lqr_nf"]),
    "k1": f2(K_LQR[0]), "k2": f2(K_LQR[1]),
    # 默认配置
    "def_final": f1(g("0.2", 10, 3e-4, "final")), "def_first": steps_fmt(g("0.2", 10, 3e-4, "first")),
    "def_kl": f3(g("0.2", 10, 3e-4, "kl")), "def_cf": f0(g("0.2", 10, 3e-4, "clipfrac") * 100),
    "def_sec": f0(g("0.2", 10, 3e-4, "seconds")),
    "init_ret": f0(np.mean([E.run(B, s)["eval_return"][0] for s in E.SEEDS])),
    # 危险组合
    "nc_klfirst": kl_fmt(g(NO, 30, 3e-3, "kl_first")), "nc_klmax": kl_fmt(g(NO, 30, 3e-3, "kl_max", "max")),
    "nc_worst": f0(g(NO, 30, 3e-3, "worst_after", "min")), "nc_final": f1(g(NO, 30, 3e-3, "final")),
    "nc_cf": f0(g(NO, 30, 3e-3, "clipfrac") * 100),
    "c_klfirst": kl_fmt(g("0.2", 30, 3e-3, "kl_first")), "c_klmax": kl_fmt(g("0.2", 30, 3e-3, "kl_max", "max")),
    "c_worst": f0(g("0.2", 30, 3e-3, "worst_after", "min")), "c_final": f1(g("0.2", 30, 3e-3, "final")),
    "c_cf": f0(g("0.2", 30, 3e-3, "clipfrac") * 100),
    # K=1
    "k1_first": steps_fmt(g("0.2", 1, 3e-4, "first")), "k1_final": f1(g("0.2", 1, 3e-4, "final")),
    "k1_kl": f"{g('0.2', 1, 3e-4, 'kl'):.1e}",
    # 一维实验
    "toy_best": f2(np.median(_best_is)), "toy_gain": f3(np.median(F.toy_true_J(_best_is) - F.toy_true_J(0.0))),
    "toy_opt_gain": f3(F.toy_true_J(1.0) - F.toy_true_J(0.0)),
    "toy_true2": f2(toy100["true"][0, np.argmin(abs(_mu - 2.0))]),
    "toy_true25": f2(toy100["true"][0, np.argmin(abs(_mu - 2.5))]),
    "toy_med25": f3(np.median(toy100["is"][:, np.argmin(abs(_mu - 2.5))])),
    "toy_kl1": f1(toy100["kl"][np.argmin(abs(_mu - 1.0))]),
    "kl_ex": f3(gaussian_kl(0.0, 0.5, 0.1, 0.5)),
    # 在替代目标上一直爬
    "climb_sur": f2(_cl_nc["surrogate_max"].mean()), "climb_true_end": f2(_cl_nc["true"].mean()), "climb_true": f2(_cl_nc["true_max"].mean()),
    "climb_sig": f"{np.median(_cl_nc['sigma']):.3f}", "climb_kl": f"{np.median(_cl_nc['kl']):,.0f}",
    "climb_sur_c": f3(_cl_c["surrogate_max"].mean()), "climb_true_c": f2(_cl_c["true"].mean()),
    "climb_kl_c": f2(np.median(_cl_c["kl"])), "climb_sig_c": f2(np.median(_cl_c["sigma"])),
    "climb_line_max": f2(_climb_line.max()), "climb_line_step": f"{int(round(_climb_line.argmax(), -1))}",
    # 轨迹
    "ppo_rms": f"{TRJ['ppo']['ey_rms'] * 100:.1f}", "lqr_rms": f"{TRJ['lqr']['ey_rms'] * 100:.1f}",
    "ppo_max": f"{TRJ['ppo']['ey_max'] * 100:.1f}", "lqr_max": f"{TRJ['lqr']['ey_max'] * 100:.1f}",
    "ppo_da": f2(TRJ["ppo"]["da_rms"]), "lqr_da": f2(TRJ["lqr"]["da_rms"]),
    "nf_rms": f"{TRJ['lqr_nf']['ey_rms'] * 100:.1f}", "nk_rms": f"{TRJ['ppo_nk']['ey_rms'] * 100:.1f}",
    "c30_kl": f3(g("0.2", 30, 3e-3, "kl")), "c1_kl": f3(g("0.2", 1, 3e-3, "kl")),
    # 曲率观测
    "kap_final": f1(KAP["ppo"]["final"].mean()), "nk_final": f1(KAP["ppo_nk"]["final"].mean()),
}


def _abl_effect(name):
    m = ABL[name]
    return (f"全程平均 {abl_full['auc'].mean():.1f} → {m['auc'].mean():.1f}，"
            f"最后 5 轮 {abl_full['final'].mean():.1f} → {m['final'].mean():.1f}")


DETAILS = [
    ("并行环境 + 固定长度 rollout", "8 个向量化环境各走 128 步，episode 结束自动重置", "`LaneKeepingVec`、`train_ppo` 第 1 步", None),
    ("存截断前的原始动作", "环境内部截断到 [−1, 1]，buffer 存采样值", "`train_ppo` 第 1 步", "bug：用截断后的动作算 log π"),
    ("截断时自举", "terminated 不自举；truncated 用最后观测的 V 自举", "`compute_gae`、`buf_trunc_v`", "bug：截断当终止"),
    ("GAE(λ)", "γ = 0.99，λ = 0.95", "`compute_gae`", None),
    ("小批量内优势归一化", "每个小批量减均值除以标准差", "`train_ppo` 第 3 步", "去掉优势归一化"),
    ("梯度范数裁剪", "全部参数的梯度范数裁到 0.5", "`clip_grad_norm_`", "去掉梯度范数裁剪"),
    ("学习率线性退火", "从 3e-4 线性降到 0", "`anneal_lr`", "去掉学习率退火"),
    ("正交初始化", "隐藏层增益 √2，策略输出层 0.01，价值输出层 1", "`make_actor_critic`", "默认初始化（非正交）"),
    ("状态无关的 log σ", "可学习参数，初值 −0.5", "`make_actor_critic`", None),
    ("奖励缩放", "奖励 × 0.1，让价值目标在 0～10 量级", "`reward_scale`", "奖励不缩放（×1）"),
    ("价值裁剪（本课默认不用）", "式 (7)，c = 0.2", "`ppo_loss(clip_vloss=…)`", "加上价值裁剪 c=0.2"),
    ("Adam ε = 1e-5", "比 PyTorch 默认的 1e-8 大（沿用 OpenAI baselines / CleanRL 的取值）", "`train_ppo`", None),
]


def details_table():
    head = "| 细节 | 本课的做法 | 代码位置 | 消融：改掉它会怎样 |\n|---|---|---|---|"
    rows = [f"| {a} | {b} | {c} | {_abl_effect(d) if d else '—（未单独消融）'} |" for a, b, c, d in DETAILS]
    return head + "\n" + "\n".join(rows)


V["details_table"] = details_table()
V["total_grad"] = f"{B.epochs * B.n_minibatches * (B.total_steps // batch):,}"
V["n_grid"] = f"{len(E.GRID_EPS) * len(E.GRID_EPOCHS) * len(E.GRID_LR)}"
V["trunc_effect"] = _abl_effect("bug：截断当终止")


def T(text):
    """把 @名字@ 换成上面 V 里的数字；有漏掉的占位符就报错。"""
    out = text
    for k, v in V.items():
        out = out.replace(f"@{k}@", v)
    left = re.findall(r"@[A-Za-z_0-9]+@", out)
    if left:
        raise KeyError(f"未替换的占位符：{left}")
    return out


def try_it(body):
    return pp.Callout("tip", "试试看", T(body))


def answer(body, summary="点击查看答案"):
    return pp.Answer(T(body), summary)


def grid_md(lr):
    """lr 固定时 ε × K 的表：最后 5 轮回报 / 学会后最低回报（最差 seed）/ 平均 KL。"""
    head = "| ε ＼ K | " + " | ".join(f"K = {k}" for k in E.GRID_EPOCHS) + " |\n|---|" + "---|" * len(E.GRID_EPOCHS)
    rows = []
    for e in E.GRID_EPS:
        cells = []
        for k in E.GRID_EPOCHS:
            m = GT[(e, k, lr)]
            w = np.nanmin(m["worst_after"]) if not np.isnan(m["worst_after"]).all() else float("nan")
            ws = "—" if np.isnan(w) else f"{w:.0f}"
            cells.append(f"{m['final'].mean():.1f} / {ws} / {m['kl'].mean():.2g}")
        rows.append(f"| {e} | " + " | ".join(cells) + " |")
    return head + "\n" + "\n".join(rows)


def ablation_md():
    head = "| 变体 | 全程平均回报 | 最后 5 轮回报 | 首次 ≥190 的步数 | 平均 KL |\n|---|---|---|---|---|"
    rows = []
    for name, _ in E.ABLATIONS:
        m = ABL[name]
        first = m["first"]
        fs = "未达到" if np.isnan(first).all() else (f"{np.nanmean(first):,.0f}" + ("*" if np.isnan(first).any() else ""))
        rows.append(f"| {name} | {m['auc'].mean():.1f}（{m['auc'].min():.0f}~{m['auc'].max():.0f}） | "
                    f"{m['final'].mean():.1f} | {fs} | {m['kl'].mean():.3f} |")
    return head + "\n" + "\n".join(rows)


def kl_stop_md():
    head = "| 设置（K=30，学习率 3e-3） | 最后 5 轮回报 | 学会后最低回报 | 平均 KL | 每轮实际更新轮数 |\n|---|---|---|---|---|"
    rows = []
    for name, m, ep in KLS:
        w = m["worst_after"]
        ws = "—" if np.isnan(w).all() else f"{np.nanmin(w):.0f}"
        rows.append(f"| {name} | {m['final'].mean():.1f} | {ws} | {m['kl'].mean():.3g} | {ep:.1f} |")
    return head + "\n" + "\n".join(rows)



_def_runs = E.seeds_runs(B)
V["ev_last"] = f"{np.mean([np.nanmean(o['explained_var'][-10:]) for o in _def_runs]):.2f}"
V["std_last"] = f2(np.mean([o["std"][-1] for o in _def_runs]))


def _w(e, k, lr):
    return f0(g(e, k, lr, "worst_after", "min"))


V["grid_comment"] = T(f"""
    读表时先看中间那个数（学会后最低回报），它回答"学会以后会不会再崩"。

    - **学习率 3e-4**：只有"不裁剪 + K=30"一格明显掉坑（最低 {_w(NO, 30, 3e-4)}）。K=1 那一列四行完全一样：每批数据只走 @n_mb@ 小步，
      $\\rho$ 几乎不离开 1（平均 KL {g('0.2', 1, 3e-4, 'kl'):.1e}），裁剪根本没有机会起作用。
    - **学习率 3e-3**：不裁剪那一行 K=1 时就已经不如 ε=0.1、0.2 稳（最低 {_w(NO, 1, 3e-3)}），K=3 时掉到 {_w(NO, 3, 3e-3)}，K=10、30 时直接崩到 {_w(NO, 10, 3e-3)}、{_w(NO, 30, 3e-3)}，
      最后回报也只剩 {f1(g(NO, 10, 3e-3, 'final'))}、{f1(g(NO, 30, 3e-3, 'final'))}；ε=0.4 一行最低 {min(int(_w('0.4', k, 3e-3)) for k in E.GRID_EPOCHS)}～{max(int(_w('0.4', k, 3e-3)) for k in E.GRID_EPOCHS)}；
      ε=0.1、0.2 两行始终不低于 {min(int(_w(e, k, 3e-3)) for e in ('0.1', '0.2') for k in E.GRID_EPOCHS)}。
    - **平均 KL** 沿着 ε 变大、K 变多、学习率变大三个方向大体上都在变大：ε=0.2 时在 {g('0.2', 1, 3e-4, 'kl'):.4f}～{g('0.2', 30, 3e-3, 'kl'):.3f} 之间，
      不裁剪 + K=30 + 3e-3 时是 {g(NO, 30, 3e-3, 'kl'):.1f}。
    - 大多数格子的**最后 5 轮回报**都在 199 左右：学习率线性退火到 0，最后几轮几乎不更新，崩过的也有时间爬回来。只看最终回报，会错过中途的崩溃。

    结论：ε 和 K、学习率是**同一件事的三个旋钮**——都在决定每批数据上策略能走多远。本课这个任务里，ε=0.1～0.2、K=3～10、学习率 3e-4～1e-3 都是安全区；
    学习率或 K 一大，裁剪就是那道救命的保险。
""")

_abl_aucs = [ABL[n]["auc"].mean() for n, _ in E.ABLATIONS]


def _seeds(name):
    return " / ".join(f"{v:.0f}" for v in ABL[name]["final"])

V["ablation_comment"] = T(f"""
    结果可能出乎意料：在这个任务上，**单独去掉任何一个细节，全程平均回报都在 {min(_abl_aucs):.0f}～{max(_abl_aucs):.0f} 之间**，
    和默认配置（{abl_full['auc'].mean():.1f}）的差别不比 seed 之间的差别大；连故意引入的 bug 也只让最后 5 轮回报从 {abl_full['final'].mean():.1f} 降到
    {ABL['bug：截断当终止']['final'].mean():.1f}（截断当终止）和 {ABL['bug：用截断后的动作算 log π']['final'].mean():.1f}（用截断后的动作算 log π）。原因有三：

    1. **Adam 对梯度的整体尺度不敏感**。Adam 每个参数的步长约等于"学习率 × 梯度 / 梯度的均方根"，把所有梯度放大 10 倍，步长几乎不变。
       所以"不归一化优势""奖励不缩放"，甚至两者再加上"去掉梯度裁剪"的组合，最后 5 轮回报也都在 {min(ABL[n]['final'].mean() for n in ('组合：不归一化优势 + 奖励不缩放', '组合：再去掉梯度范数裁剪')):.1f} 以上。
       演员和评论家是两个独立的网络，各自的参数也不会互相"抢"梯度尺度。
    2. **任务短、训练短**：@n_upd@ 轮迭代，学习率退不退火、梯度偶尔被裁一下，差别很小。
    3. **截断和越界都不多**：每 @horizon@ 步才截断一次，$\\gamma = @gamma@$ 时截断处的错误只影响最后几十步；σ ≈ 0.5、均值多在 0 附近，只有少数采样动作超出 [−1, 1]。

    细看最后 5 轮回报最低的几项——**价值裁剪**（c = 0.2，三个 seed 分别是 {_seeds('加上价值裁剪 c=0.2')}）、**截断当终止**（{_seeds('bug：截断当终止')}）
    和"不归一化优势 + 奖励不缩放"（{_seeds('组合：不归一化优势 + 奖励不缩放')}）——都是被**某一个 seed** 拉低的，3 个 seed 还不足以断定谁更差
    （"再去掉梯度范数裁剪"的组合 {_seeds('组合：再去掉梯度范数裁剪')} 则是几个 seed 都略低一点，但差距也只有一两分）。
    机理上它们确实有害：价值目标在 0～10 的量级，价值裁剪每次只许改 ±0.2，评论家跟不上；截断当终止则让 episode 末尾的价值被系统性低估。这和 Andrychowicz 等（2021）的大规模研究一致：很多细节的作用依赖任务，
    **"正确性"类细节（存原始动作、截断自举）必须做对**，其余的是"保险"，要在自己的任务上用消融验证，不要照搬，也不要迷信。
""")

_k = {n: (m, ep) for n, m, ep in KLS}
_n0, _n1, _n2, _n3 = kls_names
V["klstop_comment"] = T(f"""
    KL 早停把不裁剪的版本救了回来：每轮平均只跑 {_k[_n1][1]:.1f} 轮就停，最后 5 轮回报从 {_k[_n0][0]['final'].mean():.1f} 回到 {_k[_n1][0]['final'].mean():.1f}，
    学会后最低回报从 {np.nanmin(_k[_n0][0]['worst_after']):.0f} 提到 {np.nanmin(_k[_n1][0]['worst_after']):.0f}。但它没有裁剪那么稳：早停是在**一整轮结束后**才检查，
    一轮里的 @n_mb@ 个小批量就可能已经走过头（平均 KL {_k[_n1][0]['kl'].mean():.3f}，超过了阈值 @target_kl@）。
    ε=0.2 本来就稳，再加上早停后每轮平均跑 {_k[_n3][1]:.1f} 轮，学会后最低回报从 {np.nanmin(_k[_n2][0]['worst_after']):.0f} 提到 {np.nanmin(_k[_n3][0]['worst_after']):.0f}。
    结论：**裁剪 + KL 早停一起用最稳**；检查得越勤（例如每个小批量检查一次），早停越可靠。
""")

page = pp.LessonPage(
    "12_ppo",
    lead="策略梯度告诉我们\"往哪个方向改\"，却没说\"一步改多大\"。一步改太大，就像发现车偏了一把把方向盘打到底——"
         "车会冲到另一边。PPO 用一个简单的\"裁剪\"把每次更新限制在旧数据还可信的范围里，于是同一批数据可以放心地多学几遍。"
         "这一课从信赖域的直觉讲到 PPO-Clip 的推导，从零写出完整的 PPO，在自己写的车道保持环境上和 LQR 比一比，"
         "并逐个检验那些\"论文里没写、代码里必须有\"的实现细节。",
    prerequisites=[("10 策略梯度：REINFORCE", "10_reinforce"), ("11 Actor-Critic 与 GAE", "11_actor_critic"),
                   "会读 PyTorch 小网络（第 08 课有入门小贴士）", "高斯分布、期望"],
    roadmap_note="阶段 3「策略方法」的第三课：10 课推出策略梯度，11 课用评论家和 GAE 降方差，"
                 "这一课解决\"每批数据只能用一次、步子一大就崩\"的问题。PPO 是今天最常用的同策略算法；"
                 "第 13、14 课转向能反复利用旧数据的离策略方法（DDPG / TD3 / SAC）。",
    reading_minutes=70,
)

# ===========================================================================
# 1 地图定位
# ===========================================================================
page.section(
    "map",
    """
    **本课要回答的问题**：策略梯度为什么"一步走大了"就会崩？怎样衡量新旧两个策略"离得多远"？
    PPO 的裁剪目标是怎么来的、到底裁掉了什么？一个能用的 PPO 由哪几段代码组成，哪些实现细节最要紧？
    """,
    pp.Cards([
        ("学完这一课，你能", "- 说清 PPO \"估计什么\"（策略 $\\pi_\\theta$、价值 $V_\\phi$、优势 $\\hat A$）、"
                          "\"用什么目标更新\"（裁剪替代目标 $L^{\\text{CLIP}}$）\n"
                          "- 用重要性采样解释\"旧数据评估新策略\"，并说出它为什么只在旧策略附近可信\n"
                          "- 写出 TRPO 的 KL 约束，并推导 PPO-Clip 目标在四种情形下的行为（哪里梯度为 0）\n"
                          "- 从零写出 PPO：并行采样、GAE、多轮小批量更新、优势归一化、价值裁剪、梯度裁剪、学习率退火、KL 早停\n"
                          "- 读懂 KL 与裁剪比例曲线，判断 ε、更新轮数 K、学习率是否合适\n"
                          "- 审查 easyRL `algorithms/ppo`（racetrack-v0 横向控制）的实现并指出可改进之处"),
        ("本课代码", "- `rlcourse/algos/ppo.py`：`clip_objective`、`compute_gae`、`ppo_loss`（含价值裁剪与 KL 估计）、"
                   "`make_actor_critic`、`PPOConfig`、`train_ppo`；一维\"转角\"小实验 `toy_surrogates`\n"
                   "- `rlcourse/algos/ppo_lane_keeping.py`：向量化车道保持环境（运动学自行车模型、Frenet 误差）、"
                   "gymnasium 包装、LQR + 曲率前馈基线\n"
                   "- `lessons/12_ppo/experiments.py`：" + V["n_runs"] + " 次训练（参数网格、消融、KL 早停、曲率观测对照），带缓存\n"
                   "- `lessons/12_ppo/figures.py`：全部交互图；`test_ppo.py`：12 组测试（裁剪梯度、GAE 极限、KL 估计无偏、能学会……）"),
    ]),
    T("""
    阅读建议：第 2 节只讲直觉。第 3 节分三块：**为什么步子不能大**（第 1～3 步：重要性采样与它的失效）、
    **怎么限制步子**（第 4～5 步：TRPO 的 KL 约束、PPO 的裁剪）、**完整的损失与监控**（第 6～8 步）。
    第 4 节先看伪代码再看 Python，最后一张表列出本课实现的关键细节。第 5 节的 ε × K × 学习率交互图是本课的核心实验，
    建议读完第 5 步再去拖。第 6 节的消融实验回答"那些细节到底有多重要"。
    """),
)

# ===========================================================================
# 2 直觉
# ===========================================================================
page.section(
    "intuition",
    T("""
    ### 方向盘一次打太多

    回忆刚学车的时候：车往右偏了半米，新手的反应常常是一把把方向盘往左打很多。车确实回来了，可是冲过了车道中心，
    又偏到左边；于是再猛打回右边……车在车道里画起了蛇形，严重的时候直接冲出车道。
    老司机的做法是：**小幅修正，看看车的反应，再修正**。每一次修正都在"自己有把握的范围"里。

    策略梯度（第 10 课）面临同样的问题。梯度 $\\nabla_\\theta J$ 告诉我们"参数往哪个方向改，回报会变大"，
    但它只是**在当前参数附近**的一个局部判断，就像"刚才方向盘往左转一点，车往左回了一点"。
    据此推断"往左转 90° 会怎样"，就是在拿局部信息做远距离外推。步子一大，策略可能一下变成另一个样子，
    回报不升反降；更糟的是，**下一批数据是用这个变坏了的策略采集的**，坏数据又带来更坏的更新——
    监督学习里一次步子太大还能被下一步拉回来，强化学习里却可能一路崩下去。

    ### 为什么不干脆把学习率调小

    调小学习率当然能让每一步变小，可是学习率衡量的是**参数**走了多远，我们真正关心的是**策略**（动作的概率分布）变了多少。
    同样的参数步长，在网络的某些区域几乎不改变动作，在另一些区域却能把动作分布彻底改掉。
    而且每批数据的采集很贵（要和环境交互 @batch@ 步），只更新一小步就扔掉太浪费——我们希望**同一批数据多学几遍**，
    又不让策略离采集数据时的那个策略太远。

    PPO（近端策略优化，proximal policy optimization）就是为这件事设计的："近端"的意思是"留在旧策略附近"。
    它的做法出奇地简单：用旧数据估计新策略好不好时，**一旦某个动作的概率已经被改动超过 ±ε（例如 ±20%），就不再奖励继续往那个方向改**。
    """),
    pp.Callout("tip", "一句话直觉",
               "PPO = 策略梯度 + 评论家（第 11 课）+ **在旧数据上多学几遍，但每个动作的概率改动超过 ±ε 就不再给甜头**。"
               "就像教练说：\"每次修正方向盘别超过一小格，看完效果再说。\""),
    pp.Cards([
        ("它在估计什么", "演员：随机策略 $\\pi_\\theta(a|s)$，这里是高斯分布 $\\mathcal N(\\mu_\\theta(s), \\sigma^2)$，输出前轮转角；"
                       "评论家：状态价值 $V_\\phi(s)$；由它们用 GAE 算出优势 $\\hat A_t$（第 11 课）。"),
        ("用什么目标更新", "演员最大化**裁剪替代目标** $L^{\\text{CLIP}} = \\mathbb E[\\min(\\rho_t\\hat A_t,\\ \\mathrm{clip}(\\rho_t, 1\\pm\\varepsilon)\\hat A_t)]$，"
                         "$\\rho_t = \\pi_\\theta(a_t|s_t)/\\pi_{\\theta_\\text{old}}(a_t|s_t)$；评论家回归 GAE 回报 $\\hat R_t = \\hat A_t + V_{\\phi_\\text{old}}(s_t)$。"),
        ("和 11 课 A2C 比", "估计对象、优势估计完全一样。A2C 每批数据只做**一次**梯度更新；PPO 在同一批数据上做 $K$ 轮 × 若干小批量的更新，"
                          "靠裁剪防止走远。同样的环境交互量，PPO 能榨出多得多的学习信号。"),
        ("和 TRPO 比", "TRPO 把\"别走远\"写成硬约束 $\\mathrm{KL}(\\pi_\\text{old}\\|\\pi_\\theta)\\le\\delta$，要用二阶方法求解；"
                     "PPO 用一阶梯度 + 裁剪近似同样的效果，代码只多几行，成了今天最常用的同策略算法。"),
    ]),
    T("""
    ### 先看一眼"打太多"的后果

    下面是本课车道保持环境上的两组训练（第 5 节详细介绍环境）。两组都在每批数据上做 $K=30$ 轮更新、学习率 3e-3（都偏激进），
    唯一的区别是有没有裁剪。不裁剪的那组，第一轮更新后新旧策略的 KL 散度（衡量两个分布差多远，第 4 步讲）平均就有 @nc_klfirst@，
    学会以后评估回报最差的一个 seed 还会掉到 @nc_worst@；加了 ε=0.2 的裁剪，第一轮 KL 只有 @c_klfirst@，学会后最低回报 @c_worst@。
    """),
    pp.Figure(F.fig_teaser(), caption=T("车道保持，@nseeds@ 个随机种子：实线为均值，色带为最小~最大范围。"
                                        "左：每轮更新后用确定性策略（取高斯均值）在 8 条固定道路上评估的回报，满分 200；"
                                        "右：每轮更新前后策略的 KL 散度（对数轴）。")),
)

# ===========================================================================
# 3 原理
# ===========================================================================
page.section(
    "theory",
    T(r"""
    ### 第 1 步：回顾策略梯度——数据只能用一次

    第 10、11 课推出的策略梯度是

    $$
    \nabla_\theta J(\theta) = \mathbb{E}_{s,a\sim\pi_\theta}\bigl[\nabla_\theta \log\pi_\theta(a|s)\,\hat A(s,a)\bigr] \tag{1}
    $$

    期望下标 $s,a\sim\pi_\theta$ 说的是：**数据必须由当前策略 $\pi_\theta$ 产生**。A2C 的做法是：用 $\pi_\theta$ 采一批数据，
    按式 (1) 估计梯度，更新一步，然后把数据扔掉。为什么必须扔？因为更新以后参数变成了 $\theta'$，
    这批数据却是 $\pi_\theta$ 采的，不再满足式 (1) 的前提。这叫**同策略**（on-policy）。

    在车道保持上，一批数据是 @n_envs@ 辆车各开 @n_steps@ 步，共 @batch@ 步。只做一次梯度更新就扔掉，相当于开了 100 秒的车，只总结出一句话。
    我们想多用几次。要做到这一点，需要一个工具：能用**旧策略**的数据，评估**新策略**的好坏。
    """),
    pp.Callout("math", "数学小贴士：重要性采样",
               "想求 $\\mathbb E_{x\\sim p}[f(x)]$，手里却只有从另一个分布 $q$ 抽出的样本。把期望写成积分再乘除同一个 $q(x)$：\n\n"
               "$$\\mathbb E_{x\\sim p}[f(x)] = \\int p(x) f(x)\\,dx = \\int q(x)\\,\\frac{p(x)}{q(x)}\\,f(x)\\,dx = \\mathbb E_{x\\sim q}\\Bigl[\\frac{p(x)}{q(x)} f(x)\\Bigr]$$\n\n"
               "也就是：用 $q$ 的样本，每个样本乘上权重 $p(x)/q(x)$ 再平均。**算一个数**：$q$ 是公平骰子，$p$ 是\"6 点概率 1/3、其余各 2/15\"的作弊骰子，"
               "想求作弊骰子出 6 点的频率：公平骰子掷出 6 时权重 $(1/3)/(1/6) = 2$，其余点数 $f=0$，"
               "所以估计值 = 平均每次 $\\frac16 \\times 2 \\times 1 = \\frac13$，正确。"
               "代价是：$p$ 和 $q$ 差得越多，权重越极端，估计的方差越大。"),
    T(r"""
    ### 第 2 步：替代目标——用旧数据给新策略打分

    设采集数据的旧策略参数是 $\theta_\text{old}$，正在优化的新参数是 $\theta$。定义**概率比**

    $$
    \rho_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_\text{old}}(a_t|s_t)} \tag{2}
    $$

    $\rho_t > 1$ 表示新策略比旧策略更愿意在 $s_t$ 做 $a_t$；$\rho_t = 1$ 表示没变。

    第 1 步，回忆优势的含义（第 11 课）：$A^{\pi_\text{old}}(s,a) = Q^{\pi_\text{old}}(s,a) - V^{\pi_\text{old}}(s)$ 是"在 $s$ 先做 $a$、之后照旧策略开"比"一直照旧策略开"多得的回报。
    所以在状态 $s$ 改用新策略选动作、之后照旧，单步的"好处"就是 $\mathbb E_{a\sim\pi_\theta}[A^{\pi_\text{old}}(s,a)]$——
    新策略越偏爱旧策略眼中"比平均好"（$A>0$）的动作，好处越大。把每一步的好处沿新策略的轨迹加起来，恰好就是 $J(\theta) - J(\theta_\text{old})$
    （这叫**性能差分引理**，Kakade & Langford 2002；严格写法是 $J(\theta) - J(\theta_\text{old}) = \frac{1}{1-\gamma}\mathbb E_{s\sim d^{\pi_\theta}}\mathbb E_{a\sim\pi_\theta}[A^{\pi_\text{old}}(s,a)]$，
    $d^{\pi_\theta}$ 是新策略的折扣状态访问分布）。

    第 2 步，动作 $a$ 是旧策略采的，用重要性采样把 $a\sim\pi_\theta$ 换成 $a\sim\pi_{\theta_\text{old}}$：

    $$
    \mathbb E_{a\sim\pi_\theta}\bigl[A(s,a)\bigr] = \mathbb E_{a\sim\pi_{\theta_\text{old}}}\Bigl[\frac{\pi_\theta(a|s)}{\pi_{\theta_\text{old}}(a|s)}A(s,a)\Bigr]
    $$

    第 3 步，状态 $s$ 本该来自新策略访问的分布，但我们只有旧策略访问过的状态，**就近似地用旧的**。于是得到**替代目标**（surrogate objective）：

    $$
    L(\theta) = \mathbb{E}_{t}\bigl[\rho_t(\theta)\,\hat A_t\bigr] \;\propto\; J(\theta) - J(\theta_\text{old})\quad(\text{近似}) \tag{3}
    $$

    $\mathbb E_t$ 就是"对这批数据里的所有时间步取平均"；$\propto$（正比于）是因为对时间步取平均和真实回报之间还差一个正的常数倍（上面引理里的 $\frac{1}{1-\gamma}$），不影响"往哪个方向改更好"。式 (3) 只用旧数据就能算，可以对 $\theta$ 反复求梯度、反复优化。

    第 4 步，检查它和策略梯度的关系。对 $\theta$ 求梯度，用 $\nabla_\theta \pi_\theta = \pi_\theta\nabla_\theta\log\pi_\theta$：

    $$
    \nabla_\theta L = \mathbb E_t\Bigl[\frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_\text{old}}(a_t|s_t)}\nabla_\theta\log\pi_\theta(a_t|s_t)\,\hat A_t\Bigr]
    = \mathbb E_t\bigl[\rho_t\,\nabla_\theta\log\pi_\theta(a_t|s_t)\,\hat A_t\bigr]
    $$

    在 $\theta = \theta_\text{old}$ 处 $\rho_t = 1$，正好就是式 (1)。所以**替代目标在旧策略处和真实目标"相切"**：第一步更新和 A2C 一模一样，
    区别在于之后还能接着沿 $L$ 往上爬（测试 `test_ppo_loss_equals_policy_gradient_at_ratio_one` 验证了这一点）。

    **算一个数**：某一步旧策略选这个转角的概率密度是 0.4，新策略是 0.6，于是 $\rho = 1.5$；这个动作的优势 $\hat A = 2$，它对 $L$ 的贡献是 $1.5\times 2 = 3$。
    """),
    pp.Callout("warn", "注意：式 (3) 只在旧策略附近成立",
               "上面第 3 小步\"就近似地用旧的状态分布\"只有在新旧策略差不多时才成立——新策略开得完全不一样，会去到旧数据里根本没有的状态"
               "（比如一直贴着车道边缘开）。再加上第 1 步小贴士里说的：$\\rho$ 越极端，估计的方差越大。两个误差都随\"离旧策略的距离\"增长。"),
    T(r"""
    ### 第 3 步：离旧策略越远，替代目标越不可信

    用一个只有一步的小问题把这件事看清楚。策略只输出一个归一化转角 $a\sim\mathcal N(\mu, \sigma^2)$，奖励是一个以 $a^*=1$ 为中心的"钟形"
    $r(a) = \exp(-(a-1)^2/(2\times0.4^2))$。旧策略 $\mu_\text{old} = 0$、$\sigma_\text{old} = 0.5$（方向打得不够）。
    真实的期望奖励 $J(\mu,\sigma)$ 有闭式解，所以我们知道每个新策略真正的提升 $J - J_\text{old}$。

    现在只给你旧策略的 $N$ 个样本，用式 (3) 估计"把 $\mu$ 改成某个值能提高多少"。下图红色带是 30 组独立样本给出的重要性采样（IS）估计（10%~90% 分位），黄色虚线是真值。
    $N=100$ 时，在 $\mu$ 离 0 不远的地方，红带很窄、以真值为中心；越往右，红带越宽（离旧策略越远，权重 $\rho$ 越极端，方差越大）。
    更麻烦的在最右边：$\mu \ge 2$ 时转角已经打过头，真实提升在 $\mu=2$ 处降到 @toy_true2@（和不改一样），$\mu=2.5$ 处是 @toy_true25@（变差了），
    可 30 组样本的估计几乎全是正数或 0（$\mu=2.5$ 处中位数 @toy_med25@）——旧策略几乎从来没有把方向打到那么大，旧数据里没有那里的信息，
    估计器**看不见那里的坏处**。拿这样的估计去做优化，就可能被带到一个"看起来不亏、实际很糟"的地方。
        """),
    pp.Figure(F.fig_toy(), caption="一步决策的小问题，旧策略 N(0, 0.5²)。红：重要性采样估计 mean(ρÂ)，"
                                   "青：裁剪估计（第 5 步），色带都是 30 组独立样本的 10%~90% 分位；黄色虚线：真实提升。"
                                   "下图：新旧策略之间的 KL 散度，μ 越远 KL 越大。Â = r − mean(r)。"),
    try_it("""
    把样本数 N 拖到 30：红带在 $\\mu > 1$ 以后又宽又偏低；拖到 1000：红带变窄，可信的范围往外扩了一些，但 $\\mu > 2$ 处红带依然在真值上方——
    **数据再多，离旧策略太远的估计也不可靠**。再看青色的裁剪估计（第 5 步讲）：它在旧策略附近和 IS 一样，离远了就不再上涨，
    到 $\\mu = 2.5$ 处甚至给出负值（指标栏），比 IS 估计更早"看见"坏处。把 ε 从 0.1 拖到 0.3，青色曲线的峰变高，由正转负的位置也往外移：ε 就是"愿意相信多远"。
    """),
    T(r"""
    ### 第 3 步（续）：在替代目标上一直爬，会发生什么

    PPO 想做的是"在同一批数据上多学几遍"，也就是沿着替代目标的梯度连续爬很多步。把这件事推到极端：在同一批 100 个样本上，
    用 Adam 对 $(\mu, \log\sigma)$ 连续做 300 步梯度上升，看优化器眼中的替代目标和真实提升各怎么变。

    不裁剪时，替代目标一路涨到 @climb_sur@（10 个 seed 的平均最大值），而真实提升最多只有 @climb_true@（各 seed 最大值的平均）：优化器找到了替代目标的一个**漏洞**——
    把 $\sigma$ 缩到几乎为 0（中位数 @climb_sig@）、正对着某个奖励高的样本，这个样本的 $\rho$ 就能变得任意大。此时新旧策略的 KL 高达 @climb_kl@。
    在一步问题里这还不算灾难，可在开车这种序贯决策里，$\sigma \approx 0$ 意味着**不再探索**，下一批数据几乎没有信息量；
    策略还会开进旧数据里从没见过的状态，式 (3) 里"用旧状态分布代替新状态分布"的近似也随之失效。加上 $\varepsilon = 0.2$ 的裁剪，替代目标到 @climb_sur_c@ 就封顶了，$\sigma$ 几乎不变（300 步后中位数 @climb_sig_c@，旧策略 0.5），
    真实提升 @climb_true_c@——比不裁剪少，但每一步都"心里有数"。（裁剪目标是悲观的下界，数值比真实提升小很多，这没关系：
    我们只用它的梯度方向，并靠它的"封顶"知道什么时候该停。）
    """),
    pp.Figure(F.fig_toy_climb(), caption="同一批 100 个旧样本、10 组不同的样本（seed）：实线为均值，色带为最小~最大范围。"
                                         "左：优化器看到的替代目标值（红）与真实提升（黄）；右：策略标准差 σ（对数轴）。"),
    try_it("""
    把 ε 拖到"∞（不裁剪）"：左图红线冲天而起（很快冲出纵轴范围），黄线（真实提升的均值）却在第 @climb_line_step@ 步左右到顶（约 @climb_line_max@），之后反而回落到 @climb_true_end@；右图 σ 一路掉到 $10^{-2}$ 以下（300 步后中位数 @climb_sig@）。
    再把 ε 从 0.1 拖到 0.3：允许走得越远，真实提升越大，σ 也开始缩小——ε 是在"每批数据学多少"和"冒多大风险"之间的折中。
    """),
    T(r"""
    ### 第 4 步：TRPO——给步子加一根"绳子"

    既然替代目标只在旧策略附近可信，最直接的办法是：**在可信范围内**最大化它。用什么衡量"范围"？
    参数距离 $\|\theta - \theta_\text{old}\|$ 不合适（第 2 节说过：同样的参数步长，对策略的影响可大可小），
    TRPO（信赖域策略优化，trust region policy optimization，Schulman 等 2015）直接衡量**两个动作分布**差多少：

    $$
    \max_\theta\ \mathbb E_t\bigl[\rho_t(\theta)\hat A_t\bigr]\qquad \text{s.t.}\quad \mathbb E_t\bigl[\mathrm{KL}\bigl(\pi_{\theta_\text{old}}(\cdot|s_t)\,\|\,\pi_\theta(\cdot|s_t)\bigr)\bigr] \le \delta \tag{4}
    $$

    $\delta$ 一般取 0.01 左右。可信范围叫**信赖域**（trust region），这个概念来自数值优化：模型（这里是替代目标）只在一个小区域里可信，
    就只在这个区域里找最优，然后在新位置重新建模型。熟悉 MPC 的读者可以这样类比：SQP 每次迭代只在当前解附近线性化，
    并用信赖域限制步长，否则线性化模型会把你带偏（见 classic-pnc 第 19 课的非线性 MPC）。

    TRPO 求解式 (4) 要用到 KL 的二阶近似（费舍尔信息矩阵）、共轭梯度和线搜索，实现起来相当繁琐，也不方便和共享参数的网络、小批量训练结合。
    这里只需要记住它的思想：**限制的是策略分布的变化，而不是参数的变化**。
    """),
    pp.Callout("math", "数学小贴士：KL 散度",
               "KL 散度衡量\"用分布 $q$ 去近似 $p$ 会损失多少信息\"：$\\mathrm{KL}(p\\|q) = \\mathbb E_{x\\sim p}\\bigl[\\log p(x) - \\log q(x)\\bigr] \\ge 0$，"
               "两个分布相同时为 0。它不对称：$\\mathrm{KL}(p\\|q) \\ne \\mathrm{KL}(q\\|p)$。\n\n"
               "两个一维高斯 $p = \\mathcal N(\\mu_0, \\sigma_0^2)$、$q = \\mathcal N(\\mu_1, \\sigma_1^2)$ 之间有闭式解：\n\n"
               "$$\\mathrm{KL}(p\\|q) = \\log\\frac{\\sigma_1}{\\sigma_0} + \\frac{\\sigma_0^2 + (\\mu_0-\\mu_1)^2}{2\\sigma_1^2} - \\frac12$$\n\n"
               "方差不变时只剩 $(\\mu_0-\\mu_1)^2 / (2\\sigma^2)$：**均值移动了几个标准差**的平方的一半。"
               + T("**算一个数**：$\\sigma = 0.5$，均值移动 0.1（转角约 1.7°），KL = $0.1^2/(2\\times0.25)$ = @kl_ex@。"
                   "上面小实验里 $\\mu$ 从 0 移到 1，KL = @toy_kl1@，远远超出 TRPO 常用的 0.01。")),
    T(r"""
    ### 第 5 步：PPO-Clip——把"绳子"换成"裁剪"

    PPO（Schulman 等 2017）不去解带约束的优化，而是改造目标函数本身，让它**在离旧策略太远的地方不再给奖励**：

    $$
    L^{\text{CLIP}}(\theta) = \mathbb{E}_t\Bigl[\min\bigl(\rho_t(\theta)\hat A_t,\ \ \mathrm{clip}(\rho_t(\theta),\,1-\varepsilon,\,1+\varepsilon)\,\hat A_t\bigr)\Bigr] \tag{5}
    $$

    $\mathrm{clip}(x, l, u)$ 把 $x$ 截到 $[l, u]$ 里；$\varepsilon$ 是裁剪系数，常用 0.1～0.3。我们分情况看一个样本的贡献。

    第 1 步，$\hat A_t > 0$（这个动作比平均好，应该提高它的概率）：

    - $\rho_t \le 1+\varepsilon$：两项里 $\rho_t \hat A_t$ 不比裁剪项大，$\min$ 取 $\rho_t\hat A_t$，梯度照常，鼓励继续提高概率；
    - $\rho_t > 1+\varepsilon$：裁剪项 $= (1+\varepsilon)\hat A_t$ 更小，$\min$ 取它——这是一个**常数**，对 $\theta$ 的梯度为 0。概率已经提高了 $\varepsilon$ 以上，**不再给甜头**。

    第 2 步，$\hat A_t < 0$（这个动作比平均差，应该降低它的概率）：

    - $\rho_t \ge 1-\varepsilon$：$\min$ 取 $\rho_t\hat A_t$，梯度照常，鼓励降低概率；
    - $\rho_t < 1-\varepsilon$：裁剪项 $= (1-\varepsilon)\hat A_t$ 更小（更负），$\min$ 取这个常数，梯度为 0。概率已经降低了 $\varepsilon$ 以上，**不再继续压**。

    第 3 步，还剩两种"往错误方向走过头"的情形：$\hat A_t>0$ 但 $\rho_t < 1-\varepsilon$（好动作的概率反而被降低了），
    以及 $\hat A_t<0$ 但 $\rho_t > 1+\varepsilon$（差动作的概率反而被提高了）。这时 $\min$ 取的是未裁剪的 $\rho_t\hat A_t$，**梯度保留**，把它拉回来。

    把三步合起来：**$\min$ 让目标永远取两者中更悲观的那个**。改进的方向上有上限（最多算 $1\pm\varepsilon$ 倍），变坏的方向上照单全收。
    所以 $L^{\text{CLIP}}$ 是未裁剪目标 $L$ 的一个**下界**，并且在 $\rho = 1$ 附近和 $L$ 完全相同（梯度也相同）。

    | 情形 | $\rho_t$ 的位置 | $\min$ 取到 | 对 $\theta$ 的梯度 |
    |---|---|---|---|
    | $\hat A>0$ | $\rho \le 1+\varepsilon$ | $\rho\hat A$ | $\hat A\,\nabla\rho$（继续提高概率） |
    | $\hat A>0$ | $\rho > 1+\varepsilon$ | $(1+\varepsilon)\hat A$ | **0**（够了） |
    | $\hat A<0$ | $\rho \ge 1-\varepsilon$ | $\rho\hat A$ | $\hat A\,\nabla\rho$（继续降低概率） |
    | $\hat A<0$ | $\rho < 1-\varepsilon$ | $(1-\varepsilon)\hat A$ | **0**（够了） |

    **算一个数**：$\varepsilon = 0.2$。$\rho = 1.5$、$\hat A = 2$：$\min(3,\ 1.2\times 2) = 2.4$，梯度为 0（第 2 步的那个样本被"封顶"了）。
    $\rho = 0.5$、$\hat A = -1$：$\min(-0.5,\ 0.8\times(-1)) = -0.8$，梯度为 0。$\rho = 1.5$、$\hat A = -1$：$\min(-1.5,\ -1.2) = -1.5$，梯度保留。
    """),
    pp.Figure(F.fig_clip(), caption="单个样本的裁剪目标随概率比 ρ 的变化（Â = ±1）。黄色区域是 [1−ε, 1+ε]；"
                                    "红色粗线标出梯度为 0 的区段——ρ 一旦在\"有利方向\"走出黄色区域，这个样本就不再推动参数。"),
    try_it("""
    把 ε 从 0.2 拖到 0.5：黄色区域变宽，红色区段向外退——允许策略一次改得更多。拖到 0.1：几乎一离开 ρ = 1 就被封顶。
    注意左图 ρ < 1−ε 的部分、右图 ρ > 1+ε 的部分**没有**被削平：往错误方向走远了，PPO 照样会把它拉回来。
    """),
    pp.Callout("warn", "注意：裁剪并不能保证 ρ 留在 [1−ε, 1+ε] 里",
               "裁剪只是让\"走出区间的样本不再贡献梯度\"，并没有硬性禁止。其他样本的梯度、共享的网络参数、Adam 的动量都还会把这些样本的 ρ 继续带着走。"
               "更新轮数 $K$ 越多、学习率越大，最后的 KL 就越大——第 5 节的交互图里能看到这一点。所以实践中要**监控 KL**，必要时提前停止（第 8 步）。"),
    T(r"""
    ### 第 6 步：完整的损失——策略、价值、熵

    实际训练时，演员和评论家一起优化一个总损失（要最小化，所以策略目标取负号）：

    $$
    \mathcal L(\theta, \phi) = -L^{\text{CLIP}}(\theta) + c_v\, L^{V}(\phi) - c_e\, \mathbb E_t\bigl[\mathcal H(\pi_\theta(\cdot|s_t))\bigr] \tag{6}
    $$

    - 价值损失 $L^V = \tfrac12\mathbb E_t[(V_\phi(s_t) - \hat R_t)^2]$，目标 $\hat R_t = \hat A_t + V_{\phi_\text{old}}(s_t)$ 是 GAE 回报（第 11 课），$c_v = 0.5$；
    - 熵 $\mathcal H$ 鼓励保持随机性（探索），$c_e$ 常取 0～0.01。本课的车道保持任务探索不难，取 $c_e = 0$，探索的幅度由可学习的 $\sigma$ 自己决定。

    一些实现（OpenAI baselines、CleanRL）还会对价值做类似的**价值裁剪**：

    $$
    L^{V}_{\text{clip}} = \tfrac12\mathbb E_t\Bigl[\max\bigl((V_\phi - \hat R_t)^2,\ (V_{\phi_\text{old}} + \mathrm{clip}(V_\phi - V_{\phi_\text{old}}, -c, c) - \hat R_t)^2\bigr)\Bigr] \tag{7}
    $$

    同样是"取更悲观的那个"：价值一次也只允许改动 $\pm c$。它是否有用众说纷纭，第 6 节用实验回答。

    ### 第 7 步：优势从哪来、为什么要归一化

    优势用第 11 课的 GAE：$\hat A_t = \sum_{l\ge 0}(\gamma\lambda)^l\delta_{t+l}$，$\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$（本课把执行 $a_t$ 后拿到的奖励记作 $r_t$，就是第 11 课的 $r_{t+1}$，只是下标写法不同），本课 $\gamma = @gamma@$、$\lambda = @lam@$。
    两个细节和第 11 课一样重要：episode **终止**时不自举；**截断**（到时间）时用最后观测的价值 $V(s_T)$ 自举。

    **优势归一化**：每个小批量里把 $\hat A$ 减去均值、除以标准差。这样做有两个好处：
    ① 不管奖励的量级是 1 还是 1000，策略梯度的大小都差不多，学习率不用跟着奖励尺度重调；
    ② 减均值相当于又加了一个基线，大约一半的动作被提高概率、一半被降低。
    注意它只改变式 (5) 里 $\hat A$ 的尺度，不改变 $\rho$，所以裁剪区间 $[1-\varepsilon, 1+\varepsilon]$ 的含义不变。
    """),
    T(r"""
    ### 第 8 步：怎么知道步子迈多大了——近似 KL 与裁剪比例

    训练时最该看的两条曲线：

    - **裁剪比例**（clip fraction）：一个小批量里 $|\rho_t - 1| > \varepsilon$ 的样本占多少。太高说明更新太猛，大部分样本已经不贡献梯度。
    - **近似 KL**：用这批数据估计 $\mathrm{KL}(\pi_\text{old}\|\pi_\theta)$。动作是旧策略采的，所以可以用

    $$
    \widehat{\mathrm{KL}} = \mathbb{E}_t\bigl[(\rho_t - 1) - \log\rho_t\bigr] \tag{8}
    $$

    它为什么是 KL 的无偏估计？第 1 步，按 KL 的定义，$\mathrm{KL}(\pi_\text{old}\|\pi_\theta) = \mathbb E_{a\sim\pi_\text{old}}[\log\pi_\text{old} - \log\pi_\theta] = \mathbb E_{a\sim\pi_\text{old}}[-\log\rho]$。
    第 2 步，$\mathbb E_{a\sim\pi_\text{old}}[\rho] = \int\pi_\text{old}\frac{\pi_\theta}{\pi_\text{old}}\,da = \int\pi_\theta\,da = 1$，所以 $\mathbb E[\rho - 1] = 0$。
    第 3 步，两者相加，期望不变，仍是 KL；而且 $(\rho-1)-\log\rho \ge 0$ 对每个样本都成立（$\log x \le x - 1$），比单用 $-\log\rho$ 方差小，也不会出现负数。
    测试 `test_k3_kl_estimator_unbiased` 用 40 万个样本验证了它和解析 KL 的差距在 3% 以内。

    有了 KL 估计，还可以加一道保险——**KL 早停**：每做完一轮更新就算一次 KL，超过阈值（例如 @target_kl@）就不再继续用这批数据。
    这其实就是把 TRPO 的约束 (4) 以最粗暴的方式"补"回来。
    """),
    pp.Callout("key", "要点：PPO 有三道\"限速\"",
               "① 裁剪：走出 $[1-\\varepsilon, 1+\\varepsilon]$ 的样本不再贡献梯度（第 5 步）；"
               "② 小学习率 + 梯度范数裁剪 + 学习率退火：每一步参数本身就走不远；"
               "③ KL 早停：整批数据上策略变化超过阈值就停。实践中三者一起用，单靠哪一道都不完全可靠。"),
)

# ===========================================================================
# 4 算法与实现
# ===========================================================================
page.section(
    "algorithm",
    T("""
    ### 整体流程

    PPO 的一轮迭代分四步，和第 11 课的 A2C 相比只多了"同一批数据训练 $K$ 轮"这一层循环。
    """),
    pp.Steps([
        ("采样", T("用当前策略 $\\pi_{\\theta_\\text{old}}$ 在 @n_envs@ 个并行环境里各走 @n_steps@ 步，记下 $(s_t, a_t, r_t, \\log\\pi_{\\theta_\\text{old}}(a_t|s_t), V(s_t))$，"
                   "以及每一步是终止还是截断。")),
        ("算优势", "用 GAE 倒着递推出 $\\hat A_t$，回报目标 $\\hat R_t = \\hat A_t + V(s_t)$。之后这两样**固定不变**。"),
        ("多轮小批量更新", T("把 @batch@ 条数据打乱、切成 @n_mb@ 个小批量（每批 @mb@ 条），每个小批量按式 (6) 做一步 Adam；"
                          "整批数据重复 $K$ = @epochs@ 轮，共 @grad_steps@ 步梯度更新。可选：每轮结束算一次 KL，超过阈值就提前结束。")),
        ("监控", "记录 KL、裁剪比例、价值损失、解释方差、策略标准差；然后丢掉这批数据，回到第 1 步。"),
    ]),
    pp.Pseudo(
        """
        输入：并行环境数 N，每轮步数 T，更新轮数 K，小批量数 M，裁剪系数 ε，学习率 α
        初始化演员 π_θ、评论家 V_φ（正交初始化，策略输出层增益 0.01）
        for 迭代 i = 1, 2, …:
            α_i ← α · (1 − (i−1)/总迭代数)                    # 学习率线性退火
            ▸ 采样
            for t = 0 … T−1（N 个环境同时）:
                a_t ~ N(μ_θ(s_t), σ²)，记下 log π_old(a_t|s_t)、V(s_t)
                执行 clip(a_t, −1, 1)，得到 r_t、终止/截断标志、s_{t+1}
            ▸ 优势
            δ_t = r_t + γ·V(s_{t+1})·(1 − 终止_t) − V(s_t)      # 截断时 V(s_{t+1}) 用最后观测的价值
            Â_t = δ_t + γλ·(1 − 结束_t)·Â_{t+1}；R̂_t = Â_t + V(s_t)
            ▸ 多轮小批量更新
            for k = 1 … K:
                把 N·T 条数据打乱，切成 M 份
                for 每个小批量 b:
                    Â ← (Â − mean) / std                         # 小批量内优势归一化
                    ρ = exp(log π_θ(a|s) − log π_old(a|s))
                    L_clip = mean(min(ρÂ, clip(ρ, 1−ε, 1+ε)Â))
                    L_V = mean((V_φ(s) − R̂)²) / 2
                    loss = −L_clip + c_v·L_V − c_e·熵
                    梯度范数裁剪到 0.5，Adam 走一步
                如果 KL(π_old‖π_θ) > 目标 KL：提前结束   # 可选
        """,
        title="PPO-Clip（连续动作，演员-评论家分开两个网络）",
    ),
    T("""
    ### 第 1 段：裁剪目标与损失（式 5～8）

    先是逐样本的裁剪目标（numpy 版，画图和测试用），然后是训练用的 torch 版总损失。`ppo_loss` 里同时算出两个监控量：
    `approx_kl` 就是式 (8)，`clipfrac` 是 $|\\rho - 1| > \\varepsilon$ 的比例。
    """),
    pp.CodeFile("rlcourse/algos/ppo.py", snippet="clip-objective", collapsed=False),
    pp.CodeFile("rlcourse/algos/ppo.py", snippet="ppo-loss", collapsed=False,
                caption="价值裁剪 clip_vloss 默认关闭（第 6 节的消融实验说明为什么）。"),
    T("""
    ### 第 2 段：GAE

    和第 11 课相同，输入是 $(T, N)$ 的数组：$T$ 步 × $N$ 个并行环境。`terminated` 决定要不要自举，`ends`（终止或截断）决定递推在哪里切断。
    截断时 `next_values` 里放的是旧 episode 最后一个观测的价值——向量化环境自动重置以后，下一步的观测已经属于新 episode 了。
    """),
    pp.CodeFile("rlcourse/algos/ppo.py", snippet="gae"),
    T("""
    ### 第 3 段：网络

    演员和评论家各一个 64-64 的 tanh 网络，不共享参数。演员输出高斯分布的均值 $\\mu_\\theta(s)$；标准差 $\\sigma = e^{\\log\\sigma}$
    是一个**与状态无关**的可学习参数，初值 @std0@。两个初始化细节：隐藏层正交初始化（增益 $\\sqrt2$），
    策略输出层增益 0.01——一开始 $\\mu \\approx 0$，所有动作被一视同仁，避免初始策略就偏向某个方向。
    """),
    pp.CodeFile("rlcourse/algos/ppo.py", snippet="net"),
    T("""
    ### 第 4 段：训练循环

    `train_ppo` 和伪代码一一对应，四个注释"第 1 步～第 4 步"分别是采样、GAE、多轮小批量更新、监控。几个容易写错的地方：

    - **存原始动作**：环境内部会把动作截到 $[-1, 1]$，但 buffer 里存的、后面重新算 $\\log\\pi_\\theta(a|s)$ 用的，必须是**截断前**从高斯里采出来的那个值。
      存截断后的值，$\\log\\pi_\\text{old}$ 和 $\\log\\pi_\\theta$ 就不是同一个动作的概率了，第一次更新时 $\\rho$ 就不等于 1（第 6 节消融里的 bug 之一）。
    - **奖励缩放**：训练时把奖励乘 @rscale@，让价值目标落在 0～10 的量级；评估回报仍按原始奖励报告。
    - **小批量内归一化优势**、**梯度范数裁剪 0.5**、**学习率线性退火到 0**：都在循环里，各一两行。
    """),
    pp.CodeFile("rlcourse/algos/ppo.py", snippet="train"),
    T("""
    ### "37 个实现细节"里最关键的几个

    Huang 等人在 2022 年整理了 OpenAI 官方 PPO 实现里的 37 个细节，很多在论文里只字未提。下表列出本课实现了的、对连续控制最要紧的那些，
    右列是第 6 节消融实验的结论（默认配置下一次只去掉一个，@nseeds@ 个 seed）。
    """),
    pp.Markdown(T("@details_table@")),
    pp.Code("""
        import math
        from rlcourse.algos.ppo import PPOConfig, train_ppo

        cfg = PPOConfig(clip_eps=0.2, epochs=10, lr=3e-4)       # 本课默认配置
        out = train_ppo(cfg, seed=0)                           # 约 30 轮迭代，单核十几秒
        print(out["eval_return"][-5:])                         # 评估回报（满分 200）
        print(out["kl"][1:6], out["clipfrac"][1:6])            # 每轮的 KL 和裁剪比例

        bad = train_ppo(PPOConfig(clip_eps=math.inf, epochs=30, lr=3e-3), seed=0)   # 不裁剪 + 激进
        print(bad["kl"][1:6], bad["std"][-1])
        """, title="自己跑一下"),
)

# ===========================================================================
# 5 交互仿真
# ===========================================================================
page.section(
    "simulation",
    T(r"""
    ### 实验环境：车道保持（横向控制）

    车以恒定车速 $v$ = @v@ m/s 沿一条随机生成的弯道行驶，智能体每 @dt@ s 给一次前轮转角。状态用相对车道中心线的误差描述——
    和 classic-pnc 第 5 课（Frenet 坐标）、第 14 课（LQR 横向控制）用的误差模型一样：

    - $e_y$：横向误差（m，车在中心线左侧为正）；$e_\psi$：航向误差（rad，车头相对道路切线的夹角）；$\kappa$：道路曲率（1/m，左弯为正）。
    - 运动学自行车模型（classic-pnc 第 1 课），欧拉离散：$\dot e_y = v\sin e_\psi$，$\dot e_\psi = \dfrac{v\tan\delta}{L} - \dfrac{v\,\kappa\cos e_\psi}{1-\kappa e_y}$，轴距 $L$ = 2.7 m。
    - 动作 $a\in[-1,1]$，前轮转角 $\delta = a\cdot\delta_{\max}$，$\delta_{\max}$ ≈ @dmax_deg@°。观测 $[e_y,\ e_\psi/0.2,\ \kappa/\kappa_{\max},\ a_\text{prev}]$，都缩放到 1 左右。
    - 道路：分段等曲率弯道，转弯半径不小于 @R_min@ m，相邻两段之间曲率线性过渡（近似缓和曲线）。初始 $|e_y| \le 0.8$ m、$|e_\psi| \le 0.1$ rad。
    - 奖励：$r = 1 - (0.5\,e_y^2 + 5\,e_\psi^2 + 0.1\,a^2 + 0.2\,(a - a_\text{prev})^2)$；$|e_y| >$ @half_w@ m 算出车道，**终止**并额外扣 5 分。
      每个 episode 最多 @horizon@ 步（@T_s@ s），到时间是**截断**。满分约 200。

    对照基线是 classic-pnc 第 14 课的做法：在直道附近线性化误差模型，用与奖励相同的权重求离散 LQR 增益 $K$ = [@k1@, @k2@]，再加曲率前馈 $\delta_\text{ff} = \arctan(L\kappa)$。
    它在 8 条固定评估道路上的平均回报是 @lqr@。完全不打方向的策略只有 @init_ret@ 左右（几秒内冲出车道）——这也是 PPO 训练开始时的水平。
    """),
    pp.CodeFile("rlcourse/algos/ppo_lane_keeping.py", snippet="dynamics", title="环境的动力学与奖励（rlcourse/algos/ppo_lane_keeping.py）"),
    pp.CodeFile("rlcourse/algos/ppo_lane_keeping.py", snippet="lqr", title="LQR + 曲率前馈基线"),
    T("""
    ### 交互：裁剪系数 ε × 更新轮数 K × 学习率

    下面一共 @n_grid@ 种组合，每种 @nseeds@ 个 seed，每次训练 @total@ 个环境步（@n_upd@ 轮迭代，每轮 @batch@ 步）。
    上图是评估回报；左下是每轮迭代"更新前 vs 更新后"策略的精确 KL（两个高斯之间用闭式解，对整批数据平均）；右下是更新结束时 $|\\rho - 1| > \\varepsilon$ 的样本比例。
    默认组合（ε = 0.2、K = 10、学习率 3e-4）就是本课的推荐配置：最后 5 轮平均回报 @def_final@（LQR @lqr@），平均每轮 KL @def_kl@，裁剪比例约 @def_cf@%。
    """),
    pp.Figure(F.fig_grid(), wide=True,
              caption=T("车道保持，@nseeds@ 个随机种子：实线为均值，色带为最小~最大范围。横轴为环境步数。"
                        "评估回报：每轮迭代后用确定性策略（高斯均值）在 8 条固定道路上跑满 20 s 的平均回报。"
                        "\"学会后最低回报\"= 第一次达到 190 之后评估回报的最小值，衡量学会以后会不会再崩。")),
    try_it("""
    ① 先把学习率拖到 3e-3、K 拖到 30，再把 ε 从 0.2 拖到"∞（不裁剪）"：KL 从 $10^{-2}$ 量级跳到 1 以上，评估回报在学会以后又崩下去
    （学会后最低回报 @nc_worst@，ε=0.2 时是 @c_worst@）。这就是"方向盘一次打太多"。
    ② 保持学习率 3e-3、ε=0.2，把 K 从 30 拖到 1：KL 降到一半左右（@c30_kl@ → @c1_kl@），曲线照样很稳——裁剪和少量更新轮数都在限制步长。
    ③ 回到默认组合，把 K 拖到 1：KL 只有 @k1_kl@，每批数据只做 @n_mb@ 步梯度更新，第一次达到 190 要 @k1_first@ 步（默认 K=10 时 @def_first@ 步）——
    步子太小，样本效率低，这就是为什么要"多学几遍"。
    ④ 学习率 3e-4 时把 ε 拖到"∞"、K = 30：也会出现明显的掉坑，只是没有 3e-3 时那么严重。
    """),
    T("""
    ### 学到的策略和 LQR 比

    默认配置训练完（seed 0），在第 1 条评估道路上和 LQR + 前馈对比。开头 3 s 两者都在消除初始误差，走势几乎一样；
    之后的"稳态"段（3 s 以后）：横向误差均方根 PPO @ppo_rms@ cm、LQR @lqr_rms@ cm，最大横向误差 PPO @ppo_max@ cm、LQR @lqr_max@ cm；
    相邻两步转角变化的均方根 PPO @ppo_da@°、LQR @lqr_da@°。
    """),
    pp.Figure(F.fig_traj(), caption="第 1 条评估道路，初始横向误差和航向误差相同。上左：横向误差（开头的初始误差超出纵轴范围）；上右：前轮转角；下：道路曲率。"),
    pp.Callout("note", "PPO 学到的是什么",
               T("两者回报几乎一样（PPO @def_final@ vs LQR @lqr@），可 LQR 的曲率前馈 $\\arctan(L\\kappa)$ 在运动学模型上是精确的，稳态误差几乎为 0；"
                 "PPO 在弯道上留着几厘米的误差。原因藏在奖励里：横向误差 4～5 cm 时，$0.5\\,e_y^2$ 每步只扣约 0.001 分，"
                 "比动作噪声带来的波动还小，PPO **没有动力**把它消掉。RL 只会优化你写进奖励的东西："
                 "想要厘米级的精度，奖励就要对厘米级的误差敏感（第 7 节还会讨论）。"
                 "在模型已知、近似线性、代价是二次型的问题上，LQR 几乎就是最优解；RL 的价值在于**不知道模型时**也能自己摸索到差不多的位置。")),
)

# ===========================================================================
# 6 调参与失效模式
# ===========================================================================
page.section(
    "tuning",
    T("""
    ### ε 和 K：一张表看清

    把交互图里的数字整理成表。每格三个数：**最后 5 轮回报 / 学会后最低回报（最差 seed）/ 平均每轮 KL**。"—"表示没有 seed 达到 190。

    **学习率 3e-3（激进）：**
    """),
    pp.Markdown(grid_md(3e-3)),
    T("""
    **学习率 3e-4（本课默认）：**
    """),
    pp.Markdown(grid_md(3e-4)),
    T("""
    @grid_comment@
    """),
    T("""
    ### 实现细节消融：哪些细节真的要紧

    在默认配置上一次只改一处，@nseeds@ 个 seed。"全程平均回报"是 30 轮评估回报的平均，越高说明学得越快；括号里是 seed 间的范围。
    """),
    pp.Figure(F.fig_ablation(), caption=T("黄：默认配置；青：去掉/加上某个细节；红：故意引入的 bug。横轴不从 0 开始（已放大）。条形为 @nseeds@ 个 seed 的均值，"
                                         "须线为最小~最大，黑点为各 seed。")),
    pp.Markdown(ablation_md()),
    T("""
    @ablation_comment@
    """),
    T("""
    ### KL 早停能不能替代裁剪

    回到最危险的组合（K = 30、学习率 3e-3），每轮更新结束算一次式 (8) 的 KL，超过 @target_kl@ 就停止使用这批数据：
    """),
    pp.Figure(F.fig_kl_stop(), caption=T("左：评估回报；右：每轮迭代实际跑完的更新轮数（上限 30）。@nseeds@ 个 seed 的均值与范围。")),
    pp.Markdown(kl_stop_md()),
    T("""
    @klstop_comment@
    """),
    T("""
    ### 失效模式与诊断
    """),
    pp.Cards([
        ("KL 爆炸 / 回报崩塌", "症状：KL 远超 0.05，裁剪比例 > 50%，回报学会后又掉下去。原因：K 太大、学习率太大、没裁剪。"
                           "处理：减小学习率或 K，开 KL 早停，确认裁剪真的生效了（ε 没写成 inf、ratio 没被 detach）。"),
        ("σ 塌缩", "症状：策略标准差掉到 0.05 以下，回报停滞或下降。原因：替代目标被过度优化（第 3 步续）。"
                   "处理：同上；或给 log σ 设下限、加一点熵奖励 $c_e$。"),
        ("几乎不学", "症状：KL < 1e-4、裁剪比例 ≈ 0，回报上升很慢。原因：学习率太小、K 太少、优势尺度太小（没归一化）。"
                    "处理：增大学习率或 K，打开优势归一化。"),
        ("价值学不动", "症状：价值损失不降，解释方差（explained variance）在训练早期就为负。原因：奖励尺度太大、价值裁剪范围太小、截断处理错误。"
                     "处理：奖励缩放或归一化，关掉价值裁剪，检查 terminated / truncated。"),
        ("第一次更新 ρ 就不等于 1", "症状：第一个小批量的裁剪比例就不为 0。原因：存的动作和算 log π 的动作不是同一个（截断后的动作），"
                                 "或采样和训练时的网络前向不一致（dropout、观测归一化统计量变了）。处理：存原始动作，训练前断言 ρ ≈ 1。"),
        ("不同 seed 差别巨大", "症状：有的 seed 很好、有的完全不学。原因：本身就不稳定，或者初始化/探索偶然性大。"
                           "处理：至少 3～5 个 seed 才下结论；看最差 seed 而不是最好 seed。"),
    ], columns=2),
    pp.Callout("key", "要点：健康的 PPO 训练曲线长什么样",
               T("每轮 KL 在 0.001～0.02 之间（本课默认配置平均 @def_kl@），裁剪比例 5%～30%，策略标准差缓慢下降，价值损失下降，"
                 "评估回报上升、学会后不再大幅回落。任何一项明显偏离，先查学习率和 K，再查实现细节。")),
    pp.Callout("warn", "注意：解释方差要结合任务看",
               T("解释方差 $1 - \\mathrm{Var}(\\hat R - V)/\\mathrm{Var}(\\hat R)$ 衡量价值网络能解释多少回报的差别。"
                 "本课默认配置学会以后，它一直在 0 附近、甚至略为负（最后 10 轮平均 @ev_last@）——这不是 bug：车不再出车道以后，几乎所有状态都\"一样好\"，"
                 "回报之间的差别主要来自动作噪声（σ ≈ @std_last@ 带来的转角惩罚），任何价值函数都解释不了。"
                 "所以别把\"解释方差低\"直接当成评论家坏了，先看价值损失和任务本身。")),
)

# ===========================================================================
# 7 工程实践
# ===========================================================================
page.section(
    "production",
    T("""
    ### easyRL `algorithms/ppo`：racetrack-v0 上的横向控制

    仓库里的 PPO 在 highway-env 的 `racetrack-v0`（一条带弯道的赛道）上做纯横向控制：纵向速度由环境控制，智能体只输出转向。
    关键配置（`algorithms/ppo/config.py` 与 `envs/highway_lane_keeping.py`）：

    | 项目 | 仓库设置 | 本课设置 |
    |---|---|---|
    | 观测 | `lat_off, ang_off, vx, vy, cos_h, sin_h`（6 维，无曲率） | $e_y, e_\\psi, \\kappa, a_\\text{prev}$（4 维，含曲率） |
    | 奖励 | 车道居中奖励（`lane_centering_cost=8`）、出界 −5、不惩罚转向 | 二次型误差 + 转角与转角变化惩罚、出界 −5 |
    | 决策频率 | 5 Hz（仿真 15 Hz），episode 300 s | 10 Hz，episode 20 s |
    | rollout / 小批量 / 轮数 | 2048 / 64 / 10 | @batch@ / @mb@ / @epochs@ |
    | 学习率 | 演员 3e-4，评论家 9e-4（两个优化器） | 3e-4，一个优化器，线性退火 |
    | ε / 熵系数 / γ / λ | 0.2 / 0.005 / 0.99 / 0.95 | 0.2 / 0 / @gamma@ / @lam@ |
    | 策略 | tanh 64-64，状态无关 log σ 初值 −0.5，存原始动作算 log π | 相同，另加正交初始化 |

    **做得好的地方**：存截断前的原始动作来算 $\\log\\pi$（第 4 节第 4 段说的坑它避开了）；GAE、优势归一化、梯度范数裁剪 0.5 都有；
    评论家学习率是演员的 3 倍，让价值估计跟得上。

    **可以改进的地方**（每一条都能在本课找到对应实验）：
    """),
    pp.Steps([
        ("截断被当成终止", T("`train.py` 里 `done = terminated or truncated`，GAE 里乘 `(1 - dones[t])`，到时间截断的那一步也不自举；"
                          "rollout 末尾若恰好 `dones[-1]` 为真，`next_value` 也直接置 0。修法：buffer 分开存 terminated 与 truncated，"
                          "截断时用最后观测的 $V$ 自举（本课 `compute_gae` 的写法）。本课消融里这个 bug 的影响：@trunc_effect@。"
                          "racetrack 的 episode 长达 300 s（1500 步），截断很少发生，影响会比本课小，但改动只有几行，没有理由不改。")),
        ("观测里没有弯道信息", T("仓库观测只有误差和自身速度/航向，注释说\"`ang_off` 在弯道时自然增大，隐含弯道信息\"——"
                             "这意味着策略只能在**已经偏了以后**才知道进弯，相当于只有反馈、没有前馈。"
                             "本课的对照实验（下图）：LQR 去掉前馈后，稳态横向误差均方根从 @lqr_rms@ cm 变成 @nf_rms@ cm，回报 @lqr@ → @lqr_nf@；"
                             "PPO 去掉曲率观测后，稳态误差 @ppo_rms@ cm → @nk_rms@ cm，最后 5 轮回报 @kap_final@ → @nk_final@。"
                             "PPO 这边差别不大，是因为本课的奖励对几厘米的误差几乎不扣分（第 5 节），有没有前馈 PPO 都没把误差压到 LQR 的水平。"
                             "两条建议：① 观测里加入前方若干点的曲率或参考路径点（预瞄），这正是 classic-pnc 第 12 课纯跟踪、第 18 课 MPC 用到的信息；"
                             "② 奖励对误差的敏感度要和精度要求匹配——仓库把 `lane_centering_cost` 调到 8，让偏离中心的惩罚更陡，方向是对的，"
                             "可以再用本课的方法检查稳态误差。")),
        ("训练时开着渲染", "`make_racetrack_env(render_mode=\"human\")` 在训练时实时画图，highway-env 本身就慢，渲染会再慢好几倍。"
                         "建议训练时关闭渲染、开多个并行环境（`gymnasium.vector`），只在评估时渲染。"),
        ("可复现性与监控", "小批量打乱用的是全局 `np.random.shuffle`，没有设种子；日志里只有训练回报。"
                         "建议固定所有种子，并像本课一样记录 KL、裁剪比例、策略标准差和解释方差，另外定期在固定的评估赛道上测确定性策略。"),
        ("少了几个便宜的细节", T("学习率退火、正交初始化、KL 早停都只要几行。本课消融显示，在这个小任务上它们单独去掉影响不大（见第 6 节），"
                              "但它们几乎零成本，在训练上百万步、奖励尺度不固定的 racetrack 任务上通常是\"保险\"；KL 早停尤其值得加（第 6 节：它能把不裁剪的激进设置救回来）。")),
    ]),
    pp.Figure(F.fig_kappa(), caption=T("上：观测有无道路曲率时 PPO 的评估回报（@nseeds@ 个 seed 的均值与范围），黄色虚线/点线为 LQR 有/无前馈。"
                                       "中、下：第 1 条评估道路上的横向误差、转角和曲率。")),
    T("""
    ### 自动驾驶与机器人里的 PPO

    - **仿真里训练专家/教练**：CARLA 上的 Roach（Zhang 等 2021）先用 PPO 在特权信息（鸟瞰语义图）上训练一个驾驶"教练"，
      再用它去教只有摄像头输入的学生网络（模仿学习，第 16 课）。PPO 的稳定性让它很适合这种"大规模仿真 + 长时间训练"的场景。
    - **大规模并行仿真**：腿足机器人行走（Rudin 等 2022）用 GPU 上几千个并行环境 + PPO，几分钟就能学会行走。
      同策略方法吃数据，但只要仿真够快够并行，它的简单和稳定就很划算。
    - **对齐大语言模型（RLHF）**：InstructGPT 等用 PPO 根据人类偏好微调语言模型，并在奖励里加入对参考模型的 KL 惩罚——又是"别离旧策略太远"。

    在量产自动驾驶里，横向控制仍然是 LQR / MPC / 纯跟踪的地盘（见 classic-pnc 第 12、14、18 课）：模型清楚、约束明确、可解释、可验证。
    PPO 更常出现在**决策层**（换道时机、博弈交互）和**仿真里的对手/交通参与者建模**上，输出再经过规则和安全层的校验（第 17 课；见 classic-pnc 第 49 课）。
    """),
    pp.Callout("prod", "工程经验：上线一个 PPO 之前的检查清单",
               "① 先在一个有已知解的小问题上（像本课的车道保持 + LQR）验证实现，再上大环境；"
               "② 监控 KL、裁剪比例、σ、解释方差，设 KL 早停作为保险；"
               "③ 观测里给足\"前馈\"信息（预瞄的曲率/路径），不要指望网络从误差里猜出前方的路；"
               "④ terminated / truncated 分开处理，存原始动作算 log π；"
               "⑤ 动作的幅值和变化率在环境里限幅，执行前过安全层；"
               "⑥ 至少 3～5 个 seed，报告最差 seed；"
               "⑦ 评估用确定性策略和固定场景，和经典基线（LQR / MPC）同场对比。"),
)

# ===========================================================================
# 8 练习与延伸阅读
# ===========================================================================
page.section(
    "exercises",
    T("""
    ### 本课小结

    1. 策略梯度只在当前策略附近可信。用重要性采样可以拿旧数据给新策略打分（替代目标 $\\mathbb E[\\rho\\hat A]$），它和真实目标在旧策略处相切，离远了就既有方差又有偏差。
    2. TRPO 用 KL 约束把更新限制在信赖域里；PPO 用裁剪目标 $\\min(\\rho\\hat A, \\mathrm{clip}(\\rho, 1\\pm\\varepsilon)\\hat A)$ 近似同样的效果：
       改进方向上封顶、变坏方向上照单全收，是一个悲观的下界。
    3. 裁剪并不严格限制 KL：更新轮数 $K$ 和学习率越大，KL 越大。监控 KL 与裁剪比例，必要时 KL 早停。
       本课激进设置（K=30、学习率 3e-3）下，不裁剪时 KL 达到 @nc_klfirst@ 量级并在学会后崩到 @nc_worst@；加上 ε=0.2 后 KL 约 @c_klfirst@，没有崩。
    4. 实现细节：存原始动作算 log π、截断时自举这类"正确性"细节必须做对；优势归一化、梯度裁剪、学习率退火、正交初始化等在本课的小任务上影响很小
       （Adam 本身对梯度尺度不敏感），它们是"保险"。用消融实验而不是直觉判断它们的作用。
    5. PPO 是同策略方法，数据用完就扔。第 13 课的 DDPG / TD3 把经验存进回放缓冲反复利用，换来更高的样本效率，也换来新的不稳定性。
    """),
    """
    ### 练习一：确认理解

    **1.** 旧策略选某个动作的概率是 0.25，新策略是 0.35，这个动作的优势 $\\hat A = -2$，ε = 0.2。求 $\\rho$、未裁剪目标、裁剪目标，以及它对 θ 有没有梯度。
    """,
    answer("$\\rho = 0.35/0.25 = 1.4$。未裁剪 $1.4\\times(-2) = -2.8$；裁剪项 $\\mathrm{clip}(1.4, 0.8, 1.2)\\times(-2) = -2.4$；"
           "$\\min(-2.8, -2.4) = -2.8$，取的是未裁剪项，**有梯度**——差动作的概率反而提高了，PPO 要把它拉回来（第 5 步第 3 小步）。"),
    """
    **2.** 两个高斯策略 $\\mathcal N(0.2, 0.5^2)$ 和 $\\mathcal N(0.3, 0.5^2)$ 之间的 KL 是多少？如果标准差都是 0.1 呢？这说明了什么？
    """,
    answer("$\\sigma=0.5$：$0.1^2/(2\\times0.25) = 0.02$。$\\sigma=0.1$：$0.1^2/(2\\times0.01) = 0.5$，大了 25 倍。"
           "同样的均值移动，策略越\"确定\"（σ 越小），分布变化越大。这就是为什么 PPO 要限制 ρ / KL 而不是参数步长：训练后期 σ 变小，同样的参数步长会让策略变得更剧烈。"),
    """
    **3.** 为什么第一个小批量、第一轮更新时，裁剪比例一定是 0？如果你在自己的实现里发现它不是 0，可能是什么原因？
    """,
    answer("第一步更新之前 θ = θ_old，所有样本 ρ = 1，不可能超出 [1−ε, 1+ε]。不为 0 说明 $\\log\\pi_\\text{old}$ 和重新计算的 $\\log\\pi_\\theta$ 不一致："
           "存了截断后的动作、采样时和训练时用了不同的观测归一化统计量、网络里有 dropout / batchnorm、或者 old_logp 存的不是这个动作的。"),
    T("""
    **4.** 本课一轮迭代采集 @batch@ 步，切成 @n_mb@ 个小批量，K = @epochs@，总共 @total@ 步。整个训练做了多少次梯度更新？每条数据被用了几次？
    """),
    answer("每轮 $@n_mb@ \\times @epochs@ = @grad_steps@$ 次更新，共 @n_upd@ 轮，合计 $@grad_steps@ \\times @n_upd@ = @total_grad@$ 次；每条数据被用了 K = @epochs@ 次。"
           "A2C 同样的数据只用 1 次。"),
    """
    ### 练习二：动手实践

    **5.** 在交互图里固定学习率 1e-3，比较 ε = 0.1、0.2、0.4、∞ 在 K = 30 时的 KL 曲线和"学会后最低回报"。KL 的平均值大致和 ε 是什么关系？

    **6.**（编程）给 `PPOConfig` 设 `target_kl=0.01`，在默认配置和激进配置（K=30、学习率 3e-3）下各跑 3 个 seed，统计每轮实际跑完的更新轮数 `epochs_done`。
    早停在哪种配置下触发得多？对样本效率有什么影响？

    **7.**（编程）把 `make_actor_critic` 里的 `log_std` 换成一个由网络输出的、与状态有关的 $\\log\\sigma(s)$（多一个输出头），其余不变。
    比较 σ 的变化和回报。提示：状态有关的 σ 更容易在某些状态塌缩，常配合 `clamp(log_std, -5, 1)` 使用。

    **8.**（编程）把环境车速改成 20 m/s（`LaneKeepingParams(v=20)`），LQR 要重新求增益。PPO 用默认配置还能学会吗？需要调哪些超参数？和 LQR 的差距变大还是变小？
    """,
    answer("**第 5 题**：ε 越大，允许的单轮变化越大，平均 KL 大致随 ε 单调增大（本课的表格里可以读出具体数值）；ε = ∞ 时 KL 再跳一个数量级。"
           "\n\n**第 6 题**：激进配置下 KL 很快超过阈值，每轮只跑几轮就停，相当于自动把 K 调小；默认配置下很少触发。"
           "早停越频繁，每批数据被利用得越少，但训练更稳。"
           "\n\n**第 8 题**：车速越高，同样的转角带来的航向变化越快，系统更\"灵敏\"，需要更小的转角和更早的反应（前馈更重要）。"
           "PPO 通常仍能学会，但可能需要更多步数或更小的初始 σ；LQR 只要重新算增益，这正是模型已知时经典方法的优势。",
           summary="第 5、6、8 题提示"),
    """
    ### 练习三：思考题

    **9.** PPO 的裁剪目标是未裁剪目标的下界，而且在 ρ = 1 处梯度相同。这和 MPC / SQP 里"在当前点附近建立局部模型、只在信赖域内优化"的做法有什么异同？

    **10.** 第 7 节里，LQR 去掉曲率前馈后在弯道上出现了约 5 cm 的稳态误差。如果不给曲率，只给更长的历史（过去 10 步的误差和转角），PPO 能不能自己"推断"出曲率？
    这和控制里的积分项、扰动观测器（classic-pnc 第 27 课）有什么联系？

    **11.** 有人说"PPO 之所以好用，主要靠的是那些实现细节，而不是裁剪"（Engstrom 等 2020 的观点）。结合本课的消融和 ε 网格实验，你怎么看？
    在本课的小任务上，哪些结论可能不能推广到大任务？
    """,
    answer("**第 9 题**：相同点：都承认\"局部模型只在附近可信\"，都限制每一步走多远，然后在新位置重新建模（重新采样）。"
           "不同点：SQP 的信赖域通常是对**决策变量**的硬约束，并根据\"模型预测的改进 vs 实际改进\"的比值自适应调整半径；"
           "PPO 限制的是**策略分布**的变化，用裁剪的软方式实现，ε 一般固定（自适应 KL 惩罚版 PPO 和 KL 早停更接近信赖域的自适应思想）。"
           "\n\n**第 10 题**：可以部分推断：弯道上维持 $e_\\psi \\approx 0$ 所需的转角就是 $\\arctan(L\\kappa)$，"
           "从\"一直在往一侧打方向却还在往外偏\"的历史里能估计出 κ，这就是扰动观测器的思想，也和 PID 的积分项消除稳态误差同理。"
           "代价是总要先偏一点才知道，响应比直接预瞄慢。用循环网络（LSTM/GRU）或帧堆叠给 PPO 历史信息是常见做法。"
           "\n\n**第 11 题**：本课的数据显示，在小学习率、少轮数时裁剪几乎不起作用（不裁剪也能学会）；在激进设置下裁剪决定了会不会崩。"
           "实现细节里，存原始动作、截断自举这类\"正确性\"细节一旦写错影响明显，而学习率退火等在短训练、小任务上影响很小。"
           "小任务训练短、状态空间小、奖励尺度固定，很多细节（观测归一化、价值裁剪、熵奖励）的作用在长训练和高维任务里才会显现，结论不能直接外推。",
           summary="第 9～11 题参考思路"),
    """
    ### 延伸阅读

    - Schulman, Levine, Abbeel, Jordan, Moritz. *Trust Region Policy Optimization*. ICML 2015.（TRPO）
    - Schulman, Wolski, Dhariwal, Radford, Klimov. *Proximal Policy Optimization Algorithms*. arXiv:1707.06347, 2017.（PPO）
    - Schulman, Moritz, Levine, Jordan, Abbeel. *High-Dimensional Continuous Control Using Generalized Advantage Estimation*. ICLR 2016.（GAE）
    - Huang, Dossa, Raffin, Kanervisto, Wang. *The 37 Implementation Details of Proximal Policy Optimization*. ICLR Blog Track 2022.
    - Engstrom, Ilyas, Santurkar, Tsipras, Janoos, Rudolph, Madry. *Implementation Matters in Deep Policy Gradients: A Case Study on PPO and TRPO*. ICLR 2020.
    - Andrychowicz 等. *What Matters in On-Policy Reinforcement Learning? A Large-Scale Empirical Study*. ICLR 2021.
    - OpenAI Spinning Up：PPO 与 TRPO 的讲解和参考实现。
    - Zhang, Liniger, Dai, Yu, Van Gool. *End-to-End Urban Driving by Imitating a Reinforcement Learning Coach*（Roach）. ICCV 2021.

    下一课（第 13 课）换一条路：不再用随机策略和同策略数据，而是学一个确定性策略 + Q 评论家，把所有经验存进回放缓冲反复使用——DDPG 与 TD3。
    """,
)

if __name__ == "__main__":
    page.write()
    print(f"总用时 {time.time() - T0:.1f} s")
