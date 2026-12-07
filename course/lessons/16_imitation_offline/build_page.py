"""16 模仿学习与离线 RL：BC、DAgger、CQL → 生成 index.html。

运行：  make page LESSON=16_imitation_offline
   或： env PYTHONPATH= ~/miniconda3/envs/rl-course/bin/python lessons/16_imitation_offline/build_page.py
输出：  lessons/16_imitation_offline/index.html
页面上的数字全部来自 figures.py 里的实验（缓存在 course/.cache/16_imitation_offline/）。
冷启动约 130 个训练任务（4 进程并行，机器空闲时约 8~10 分钟）；有缓存时 1 分钟内重建。
"""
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

import figures as F  # noqa: E402
from rlcourse.algos import imitation_offline as IO  # noqa: E402

T0 = time.time()
F.run_all()                      # 先并行训练（fork 前父进程不做 torch 训练）
print(f"训练/读缓存用时 {time.time() - T0:.1f} s")

# ---------------------------------------------------------------------------
# 页面里用到的数字
# ---------------------------------------------------------------------------
P = F.P
ex = F.expert_stats()
il = F.il_table()
off = F.offline_table()
tr = F.tightrope_numbers()
bcl = F.bc_loss_stats()
toy = F.toy_numbers()
D_EXP, D_MIX, D_RND = list(F.DATASETS)


def sci_up(x):
    """正数 x 向上取一位有效数字，写成 KaTeX 的 m×10^e（"不到 …" 用）。"""
    e = int(np.floor(np.log10(x)))
    m = int(np.ceil(x / 10 ** e - 1e-9))
    if m == 10:
        m, e = 1, e + 1
    return f"${m}\\times 10^{{{e}}}$"


def pct(x):
    return f"{np.mean(x) * 100:.0f}%"


def f1(x):
    return f"{np.mean(x):.1f}"


def f2(x):
    return f"{np.mean(x):.2f}"


def rng_txt(x, scale=100, unit="%"):
    x = np.asarray(x) * scale
    return f"{x.min():.0f}{unit}～{x.max():.0f}{unit}"


# 表格 CQL 的数值例（第 8 步）
tab_pb = np.array([0.6, 0.3, 0.05, 0.05])
tab_r = np.array([1.0, 0.8, 0.2, 0.0])
tab_mu = np.exp(tab_r) / np.exp(tab_r).sum()
tab_q = IO.cql_tabular_fixed_point(tab_r, tab_pb, tab_mu, 1.0)
chi = float((tab_mu ** 2 / tab_pb).sum() - 1)

V = {
    "K1": f"{ex['K'][0]:.2f}", "K2": f"{ex['K'][1]:.2f}", "ex_ret": f1(ex["ret"]),
    "ex_ey": f"{ex['abs_ey'].mean() * 100:.1f}", "qmax": f"{F.Q_MAX:.0f}",
    "nseeds": f"{len(F.SEEDS)}", "horizon": f"{P.horizon}", "hsec": f"{P.horizon * P.dt:.0f}",
    "raster_dim": f"{len(F.RASTER_X) * len(F.RASTER_Y)}",
    # 模仿学习
    "bc_off1": pct(il[(1, 0.0)]["bc_off"]), "bc_off1_rng": rng_txt(il[(1, 0.0)]["bc_off"]),
    "bc_off2": pct(il[(2, 0.0)]["bc_off"]), "bc_off4": pct(il[(4, 0.0)]["bc_off"]),
    "bc_off8": pct(il[(8, 0.0)]["bc_off"]), "bc_off8_rng": rng_txt(il[(8, 0.0)]["bc_off"]),
    "dag_off2": pct(il[(2, 0.0)]["dag_off"]), "dag_off4": pct(il[(4, 0.0)]["dag_off"]),
    "dag_off8": pct(il[(8, 0.0)]["dag_off"]),
    "bc_ey1": f"{il[(1, 0.0)]['bc_ey'].mean():.2f}", "bc_ey8": f"{il[(8, 0.0)]['bc_ey'].mean() * 100:.1f}",
    "dag_ey8": f"{il[(8, 0.0)]['dag_ey'].mean() * 100:.1f}",
    "bc_n8": f"{il[(8, 0.0)]['bc_n']}", "dag_n8": f"{il[(8, 0.0)]['dag_n']}",
    "bc_off1_n02": pct(il[(1, 0.02)]["bc_off"]), "bc_off1_n05": pct(il[(1, 0.05)]["bc_off"]),
    "bc_off1_n10": pct(il[(1, 0.1)]["bc_off"]), "bc_ey1_n05": f"{il[(1, 0.05)]['bc_ey'].mean() * 100:.1f}",
    "bc_ey8_n05": f"{il[(8, 0.05)]['bc_ey'].mean() * 100:.1f}",
    # 走钢丝
    "tr_bc": f1(tr["bc"]), "tr_sim": f1(tr["sim"]), "tr_approx": f1(tr["approx"]), "tr_dag": f1(tr["dag"]),
    # 玩具
    "toy0_a": f"{toy[0.0]['argmax'].mean():+.2f}", "toy0_q": f2(toy[0.0]["qhat"]),
    "toy0_t": f2(toy[0.0]["qtrue"]), "toy5_a": f"{toy[0.3]['argmax'].mean():+.2f}",
    "toy5_q": f2(toy[0.3]["qhat"]), "toy5_t": f2(toy[0.3]["qtrue"]),
    # 离线 RL
    "n_exp": f"{off[(D_EXP, 'data')]['n']:,}", "n_rnd": f"{off[(D_RND, 'data')]['n']:,}",
    "ep_rnd": f"{off[(D_RND, 'data')]['episodes']}",
    "beh_exp": f1(off[(D_EXP, "data")]["ret"]), "beh_mix": f1(off[(D_MIX, "data")]["ret"]),
    "beh_rnd": f1(off[(D_RND, "data")]["ret"]),
    "frac_exp": f"{np.sort(off[(D_EXP, 'data')]['act_frac'])[-3:].sum() * 100:.0f}",
    "dqn_exp_q": f1(off[(D_EXP, 0.0)]["q"]), "dqn_exp_r": f1(off[(D_EXP, 0.0)]["ret"]),
    "dqn_exp_off": pct(off[(D_EXP, 0.0)]["off"]),
    "cql_exp_q": f1(off[(D_EXP, 0.5)]["q"]), "cql_exp_r": f1(off[(D_EXP, 0.5)]["ret"]),
    "cql_exp_off": pct(off[(D_EXP, 0.5)]["off"]),
    "dqn_mix_q": f1(off[(D_MIX, 0.0)]["q"]), "dqn_mix_r": f1(off[(D_MIX, 0.0)]["ret"]),
    "cql_mix_r": f1(off[(D_MIX, 0.5)]["ret"]), "cql3_mix_q": f1(off[(D_MIX, 3.0)]["q"]),
    "cql3_mix_r": f1(off[(D_MIX, 3.0)]["ret"]),
    "dqn_rnd_q": f1(off[(D_RND, 0.0)]["q"]), "dqn_rnd_r": f1(off[(D_RND, 0.0)]["ret"]),
    "cql_rnd_r": f1(off[(D_RND, 0.5)]["ret"]), "cql3_rnd_r": f1(off[(D_RND, 3.0)]["ret"]),
    "cql3_rnd_off": pct(off[(D_RND, 3.0)]["off"]),
    "bc_exp_r": f1(off[(D_EXP, "bc")]["ret"]), "bc_mix_r": f1(off[(D_MIX, "bc")]["ret"]),
    "bc_rnd_r": f1(off[(D_RND, "bc")]["ret"]), "bc_rnd_off": pct(off[(D_RND, "bc")]["off"]),
    "bcl_max": sci_up(bcl[:, 0].max()), "act_var": f"{bcl[:, 1].mean():.3f}",
    "off_steps": f"{F.OFF_CFG.steps:,}", "n_mix": f"{off[(D_MIX, 'data')]['n']:,}",
    "cql3_rnd_q": f1(off[(D_RND, 3.0)]["q"]), "cql10_rnd_r": f1(off[(D_RND, 10.0)]["ret"]),
    "cql10_rnd_q": f1(off[(D_RND, 10.0)]["q"]), "cql10_rnd_off": pct(off[(D_RND, 10.0)]["off"]),
    "cql10_mix_q": f1(off[(D_MIX, 10.0)]["q"]), "cql5_rnd_r": f1(off[(D_RND, 0.5)]["ret"]),
    "dqn_mix_qmax": f"{off[(D_MIX, 0.0)]['q'].max():.0f}", "dqn_mix_off": pct(off[(D_MIX, 0.0)]["off"]),
    "toy0_far": f"{int(np.sum(np.abs(toy[0.0]['argmax'] - toy[0.0]['da'].mean()) > 0.3))}",
    "toy5_far": f"{int(np.sum(np.abs(toy[0.3]['argmax'] - toy[0.3]['da'].mean()) > 0.3))}",
    # 表格 CQL 数值例
    "mu0": f2(tab_mu[0]), "mu2": f2(tab_mu[2]), "pen0": f"{1.0 * (tab_mu[0] / tab_pb[0] - 1):+.2f}",
    "pen2": f"{1.0 * (tab_mu[2] / tab_pb[2] - 1):+.2f}", "q0": f2(tab_q[0]), "q2": f2(tab_q[2]),
    "chi": f2(chi),
}


def _cov_vars():
    c, u = F.coverage_data(), F.raster_unseen_counts()
    return {"cov_ey_e": f"{c['ey_expert'] * 100:.2f}", "cov_ey_n": f"{c['ey_noisy'] * 100:.2f}",
            "cov_ps_e": f"{c['epsi_expert']:.4f}", "cov_ps_n": f"{c['epsi_noisy']:.4f}",
            "cov_ey_x": f"{c['ey_noisy'] / c['ey_expert']:.0f}", "cov_ps_x": f"{c['epsi_noisy'] / c['epsi_expert']:.0f}",
            "unseen_e45": f"{u[('expert', 0.45)]}", "unseen_e60": f"{u[('expert', 0.6)]}",
            "unseen_n45": f"{u[('noisy', 0.45)]}", "unseen_n60": f"{u[('noisy', 0.6)]}"}


def _shift_vars():
    sh = F.shift_numbers()
    a, b = sh[F.SHIFT_NOISES[0]], sh[F.SHIFT_NOISES[1]]
    return {"sh_beyond0": pct(a["beyond"]), "sh_beyond0_rng": rng_txt(a["beyond"]),
            "sh_beyond5": pct(b["beyond"]), "sh_off0": pct(a["offroad"]), "sh_off5": pct(b["offroad"]),
            "sh_ps0": f"{a['train_epsi'].mean():.3f}", "sh_ps5": f"{b['train_epsi'].mean():.3f}"}


def _toy_vars():
    out = {}
    for a, tag in ((3.0, "toy30"), (1.0, "toy10")):
        for sp, sfx in ((0.1, ""), (0.6, "w")):
            r = F._toy(a, sp)
            out[f"{tag}{sfx}_a"] = f"{r['argmax'].mean():+.2f}"
            out[f"{tag}{sfx}_q"] = f2(r["qhat"])
            out[f"{tag}{sfx}_t"] = f2(r["qtrue"])
    out["toy01w_t"] = f2(F._toy(0.1, 0.6)["qtrue"])
    out["toy003w_t"] = f2(F._toy(0.03, 0.6)["qtrue"])
    r = F._toy(0.0, 0.6)
    out["toy0w_t"] = f2(r["qtrue"])
    out["toy0w_near"] = f"{int(np.sum(np.abs(r['argmax'] - 0.3) <= 0.2))}"
    return out


V.update(_cov_vars())
V.update(_shift_vars())
V.update(_toy_vars())
_ns = [off[(nm, "data")]["n"] for nm in F.DATASETS]
V.update({"n_lo": f"{min(_ns):,}", "n_hi": f"{max(_ns):,}"})
_ln = F.long_numbers()
V.update({"long_steps": f"{F.LONG_STEPS:,}", "long_q0": " / ".join(f"{q:.0f}" for q in np.sort(_ln[0.0]["q"])),
          "long_r0": f1(_ln[0.0]["ret"]), "long_q5": f1(_ln[0.5]["q"]), "long_r5": f1(_ln[0.5]["ret"]),
          "state_bc_off": " / ".join(pct(x) for x in F.state_bc_offroad())})
_lm = F.long_mix_numbers()
V.update({"lm_q0_5k": " / ".join(f"{q:.0f}" for q in _lm[0.0]["q5k"]),
          "lm_q0": " / ".join(f"{q:,.0f}" for q in _lm[0.0]["q"]),
          "lm_r0": " / ".join(f"{r:.1f}" for r in _lm[0.0]["ret"]),
          "lm_off0": " / ".join(pct(x) for x in _lm[0.0]["off"]),
          "lm_q5_5k": f1(_lm[0.5]["q5k"]), "lm_q5": f1(_lm[0.5]["q"]), "lm_r5": f1(_lm[0.5]["ret"])})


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


def offline_rows():
    heads = ["离线 DQN（α=0）"] + [f"CQL α={a:g}" for a in F.ALPHAS[1:]]
    rows = ["| 数据集 | 行为策略回报 | 离散 BC | " + " | ".join(heads) + " |",
            "|---" * (3 + len(F.ALPHAS)) + "|"]
    for name in F.DATASETS:
        cells = [name, f1(off[(name, "data")]["ret"]), f1(off[(name, "bc")]["ret"])]
        for a in F.ALPHAS:
            o = off[(name, a)]
            cells.append(f"{f1(o['ret'])} / {f1(o['q'])}")
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


page = pp.LessonPage(
    "16_imitation_offline",
    lead="自动驾驶公司手里最多的数据，是人类司机开车的记录：只有\"看到了什么、怎么操作的\"，没有奖励，也不能让车在路上随便试错。"
         "这一课讲怎么从这样的数据里学策略：行为克隆（BC）为什么会\"越开越偏\"，DAgger 怎么治；"
         "离线强化学习为什么会\"自我感觉良好\"，CQL 又怎么用一个保守的正则项把它拉回来。",
    prerequisites=[("08 DQN", "08_dqn"), ("09 DQN 改进：过估计与 Double DQN", "09_dqn_improvements"),
                   "监督学习的基本概念：训练集、回归、交叉熵", "classic-pnc 第 14 课（LQR 横向控制）的大致思路即可"],
    roadmap_note="阶段 4「进阶与应用」的第二课：第 15 课从数据里学模型，这一课从数据里直接学策略或价值；"
                 "第 17 课把奖励设计、安全层和 MPC 放进同一个驾驶系统里（那里不再用模仿学习，规则司机只作为对照基线）。",
    reading_minutes=60,
)

# ===========================================================================
# 1 地图定位
# ===========================================================================
page.section(
    "map",
    """
    **本课要回答的问题**：只有专家示范、不能和环境交互时，怎样学一个策略？为什么\"照着专家学\"在训练集上几乎零误差，
    一上路却越开越偏？离线数据上直接跑 DQN 为什么会高估自己、学出一个很差的策略？CQL 的\"保守\"到底保守在哪里？
    """,
    pp.Cards([
        ("学完这一课，你能", "- 写出行为克隆的目标函数，并用\"走钢丝\"的例子推出误差随时域 $T$ **平方**增长的直觉\n"
                          "- 说清 DAgger 改了什么（训练数据的分布），以及它为什么只让误差线性增长\n"
                          "- 解释离线 RL 的**外推误差**：$\\max_{a'}Q(s',a')$ 会专挑数据里没有的动作，并通过自举把高估传开\n"
                          "- 从 CQL 的目标函数推出表格情形的不动点 $Q = \\mathcal B Q - \\alpha(\\mu/\\pi_\\beta - 1)$，并说明它在哪里压低、在哪里抬高 Q 值\n"
                          "- 用一句话说出 BCQ、IQL 各自的思路，知道它们和 CQL 是同一个问题的不同解法"),
        ("本课代码", "- `rlcourse/algos/imitation_offline_env.py`：车道保持环境、LQR 专家、\"摄像头\"车道线栅格图\n"
                   "- `rlcourse/algos/imitation_offline.py`：走钢丝公式、`bc_fit`、`train_bc`、`train_dagger`、"
                   "一维外推误差玩具、`cql_dqn_loss`、`train_offline`、表格 CQL 不动点\n"
                   "- `lessons/16_imitation_offline/figures.py`：全部实验与交互图\n"
                   "- `lessons/16_imitation_offline/test_imitation_offline.py`：13 组测试（$O(T^2)$ 公式与蒙特卡洛对照、"
                   "LQR 最优性、CQL 损失手算值、表格不动点、外推误差玩具……）"),
    ]),
    """
    阅读建议：第 2 节只讲直觉。第 3 节分三块：**行为克隆与复合误差**（第 1～3 步）、**DAgger**（第 4 步）、
    **离线 RL 与 CQL**（第 5～9 步）。三块各自配一张第 5 节的交互图，建议读完一块就去拖对应的图。
    只关心工程落地的读者，可以读完第 2 节直接跳到第 6、7 节。
    """,
)

# ===========================================================================
# 2 直觉
# ===========================================================================
page.section(
    "intuition",
    T("""
    ### 两种学开车的方法

    想象你在学开车，有两种学法。

    **学法一：看录像。** 你把教练开车的视频看了几十遍，记住\"看到这种路况，方向盘打多少\"。
    教练开得很稳，车永远在车道正中间。可轮到你自己开，手一抖，车往左偏了 30 cm——
    这个画面你在录像里**从没见过**，因为教练从来不会偏。你不知道该怎么办，于是越偏越多，最后压线。

    **学法二：教练坐副驾。** 你自己开，教练在旁边随时告诉你\"现在应该往右打一点\"。
    你偏了，他就教你偏了以后怎么回来。几次下来，你学会的恰好是**你自己会遇到的**那些情况。

    学法一就是**行为克隆**（behavior cloning，BC）：把专家示范当成监督学习的训练集，输入观测、输出专家动作。
    学法二就是 **DAgger**（dataset aggregation，数据集聚合）：让学生自己开，专家在学生到过的状态上补标签。

    ### 为什么\"看录像\"会越开越偏

    监督学习默认训练集和测试集来自**同一个分布**。可模仿学习里，测试时的状态是**学生自己开出来的**：
    学生一犯错，就到了专家没去过的状态；那里没有训练数据，学生更容易犯错；再犯错，离得更远……
    误差像滚雪球一样**复合**（compounding error），这种\"训练分布 ≠ 测试分布\"的现象叫**分布偏移**（distribution shift）。

    本课的实验用一个车道保持问题来看这件事：专家是 classic-pnc 第 14 课那样的 **LQR 横向控制器**（曲率前馈 + 状态反馈），
    它看得到真实的横向误差 $e_y$ 和航向误差 $e_\\psi$；学生则像端到端网络一样，只看一张 @raster_dim@ 维的\"摄像头\"图——
    车前方两条车道线的鸟瞰栅格。下图左边是专家示范里每个格子**最亮到过多少**：专家开得太稳——起步时的一点初始偏差在 1 s 内就被拉回，
    之后 $|e_y|$ 最大只有 @cov_ey_e@ cm。远处的格子因为各条弯道曲率不同，几乎都亮过；可**近处**（前方 2 m、4 m 这两行，最能反映\"车偏了多少\"）
    每条车道线只落在紧挨着的 2～3 列格子上，再往外一两格就从没亮过。把右图的横向偏移拖到 0.45 m、0.6 m，
    车道线就落在了训练数据里**从没亮过**的格子上（红叉，分别 @unseen_e45@、@unseen_e60@ 个）——网络对这些输入的反应完全没有被训练过。
    """),
    pp.Figure(F.fig_raster(), wide=True,
              caption="\"摄像头\"栅格：前方 2～24 m（12 行）× 横向 ±3 m（25 列，每格 0.25 m）。左：4 条专家示范里每个格子的最大亮度；"
                      "右：车在给定横向偏移下（航向误差 0、直路）的当前一帧（黄）叠在训练覆盖（灰）上，红叉是\"当前很亮（>0.5）、训练里几乎没亮过（<0.2）\"的格子。"),
    try_it("把\"训练数据\"换成\"扰动示范 σ = 0.05\"：示范时给专家的方向盘加一点随机抖动（标签仍然记专家本来想打的角度），"
           "专家会被抖离中心、再自己拉回来。看指标栏：1 s 后的最大 $|e_y|$ 从 @cov_ey_e@ cm 变成 @cov_ey_n@ cm（约 @cov_ey_x@ 倍），"
           "最大航向误差从 @cov_ps_e@ rad 变成 @cov_ps_n@ rad（约 @cov_ps_x@ 倍）。偏移 0.45 m / 0.6 m 时的红叉从 @unseen_e45@ / @unseen_e60@ 个减到 "
           "@unseen_n45@ / @unseen_n60@ 个——覆盖只是**稍微**变宽，可第 5 节会看到，1 条示范的 BC 驶出率因此从 @bc_off1@ 降到 @bc_off1_n05@。"
           "关键不在\"覆盖了多远\"，而在数据里第一次出现了\"偏了、车道线歪了，专家往回打\"的样本，网络这才学到偏离和转角之间的**关系**。"
           "这就是后面会讲的 DART 思路：**让示范数据里包含\"偏了怎么回来\"**。"),
    pp.Callout("tip", "一句话直觉",
               "BC 只学了专家**会去**的地方；学生一犯错就去了专家**不会去**的地方。DAgger 把学生真正会去的地方也标上答案。"
               "离线 RL 的毛病是同一个问题换了个位置：不是**状态**没见过，而是**动作**没见过。"),
    """
    ### 换个角度：没见过的动作

    如果数据里除了 (观测, 动作) 还有奖励，我们可以不只是\"模仿\"，而是用 Q-learning 学一个**比示范更好**的策略——这叫**离线强化学习**
    （offline RL，也叫 batch RL）：只用一份固定的数据集，训练时不和环境交互。

    麻烦出在 Q-learning 的目标 $r + \\gamma\\max_{a'}Q(s',a')$ 上。$\\max$ 会在**所有**动作里挑最大的那个，
    包括数据里**从没出现过**的动作。网络对这些动作的 Q 值是随便猜的（第 08 课的网络初始值），猜高了也没有数据来纠正，
    $\\max$ 又专挑猜高的——于是 Q 值越学越高，学出来的策略专门去做\"数据里没有、但网络以为很好\"的动作。
    在线 RL 里这不要紧：智能体真去试一下就知道不好了。离线 RL 没有这个机会。

    **CQL**（conservative Q-learning，保守 Q 学习）的办法很直接：在损失里加一项，**压低所有动作的 Q 值，同时抬高数据里出现过的动作的 Q 值**。
    这样\"没见过的动作\"就不会被高估，策略自然留在数据覆盖的范围里。
    """,
    pp.Cards([
        ("BC：估计什么 / 用什么目标", "估计专家策略 $\\pi^*(s)$ 本身（这里是转角）。目标：示范里专家的动作 $a^*_i$，"
                                  "做回归 $\\min_\\theta \\sum_i \\|\\pi_\\theta(s_i)-a^*_i\\|^2$。没有奖励，也不需要环境。"),
        ("DAgger：估计什么 / 用什么目标", "同样估计 $\\pi^*$，目标同样是专家动作；区别是**状态从哪来**："
                                      "学生自己开出来的状态 $s\\sim d_{\\pi_\\theta}$，由专家现场标注 $a^*(s)$。需要一个能随时问的专家。"),
        ("离线 DQN：估计什么 / 用什么目标", "估计最优动作价值 $Q^*(s,a)$；目标 $r+\\gamma\\max_{a'}Q_{\\theta^-}(s',a')$（和第 08 课一样），"
                                       "但数据只来自固定的数据集，$\\max$ 会查询数据里没有的动作。"),
        ("CQL：估计什么 / 用什么目标", "估计一个**保守的**（偏低的）Q；目标仍是 TD 目标，外加正则项 "
                                    "$\\alpha\\,[\\log\\sum_a e^{Q(s,a)} - Q(s,a_{\\text{数据}})]$，把没见过的动作压下去。"),
    ]),
)

# ===========================================================================
# 3 原理
# ===========================================================================
page.section(
    "theory",
    T(r"""
    ### 第 1 步：把行为克隆写成监督学习

    设专家策略为 $\pi^*$，它开车时经过的状态服从某个分布，记作 $d_{\pi^*}$（"专家会去的地方"）。
    我们收集了 $N$ 个示范样本 $\{(s_i, a^*_i)\}$，$s_i\sim d_{\pi^*}$，$a^*_i = \pi^*(s_i)$。行为克隆就是

    $$
    \hat\pi = \arg\min_{\pi}\ \mathbb{E}_{s\sim d_{\pi^*}}\bigl[\ell\bigl(\pi(s), \pi^*(s)\bigr)\bigr] \tag{1}
    $$

    $\ell$ 是损失：连续动作用均方误差，离散动作用交叉熵（或 0-1 损失"选错了记 1"）。式 (1) 就是普通的监督学习，
    训练集上的误差可以做得很小。记学生在**专家分布**上每一步选错的概率为

    $$
    \varepsilon = \mathbb{P}_{s\sim d_{\pi^*}}\bigl[\hat\pi(s)\ne\pi^*(s)\bigr]. \tag{2}
    $$

    问题是：上路以后，学生经过的状态服从的是**它自己的**分布 $d_{\hat\pi}$，不是 $d_{\pi^*}$。式 (2) 的 $\varepsilon$ 只保证了专家分布上的表现。

    ### 第 2 步：走钢丝——误差为什么是 T²

    用一个最极端的例子看 $d_{\hat\pi}$ 和 $d_{\pi^*}$ 能差多远。车在一根"钢丝"（很窄的车道）上开 $T$ 步，每步代价 = 是否犯错（0 或 1）：

    - 只要学生还在专家走过的状态上，它每一步以概率 $\varepsilon$ 犯错（这就是式 (2)）；
    - 一旦犯错，就掉到专家**从没去过**的状态，那里没有训练数据，我们按最坏情况算：之后**每一步都算犯错**，再也回不到钢丝上。

    第 1 步，前 $t$ 步都没犯错的概率是 $(1-\varepsilon)^t$（每步独立）。

    第 2 步，所以"第 $t$ 步是错的"概率 = "前 $t$ 步里至少错过一次" $= 1-(1-\varepsilon)^t$。

    第 3 步，期望总代价把每一步加起来：

    $$
    J_{\text{BC}} = \sum_{t=1}^{T}\bigl[1-(1-\varepsilon)^t\bigr]. \tag{3}
    $$

    第 4 步，用伯努利不等式 $(1-\varepsilon)^t \ge 1-t\varepsilon$（见下面的小贴士），每一项 $\le t\varepsilon$：

    $$
    J_{\text{BC}} \le \sum_{t=1}^{T} t\,\varepsilon = \varepsilon\,\frac{T(T+1)}{2} \approx \frac{\varepsilon T^2}{2}. \tag{4}
    $$

    当 $\varepsilon T$ 很小时，不等式几乎取等号，所以 $J_{\text{BC}}\approx \varepsilon T^2/2$：**时域翻倍，代价变成 4 倍**。

    对照一下，如果学生在**它自己会去的**状态上也学过（每一步犯错概率都是 $\varepsilon$），每步代价的期望就是 $\varepsilon$，总代价

    $$
    J_{\text{DAgger}} = \varepsilon T. \tag{5}
    $$

    **算一个数**：$\varepsilon = 0.01$（训练准确率 99%）、$T = 100$ 步。式 (3) 给出 $J_{\text{BC}} = @tr_bc@$，近似式 (4) 给出 @tr_approx@，
    4000 次蒙特卡洛模拟的平均是 @tr_sim@；而式 (5) 只有 @tr_dag@。同样 99% 的单步准确率，闭环代价差了几十倍。
    """),
    pp.Callout("math", "数学小贴士：伯努利不等式",
               r"对 $0\le\varepsilon\le 1$ 和正整数 $t$，$(1-\varepsilon)^t \ge 1 - t\varepsilon$。"
               r"直观理解：$t$ 次里至少错一次的概率，不会超过“每次错的概率加起来” $t\varepsilon$（这叫**联合界** union bound）。"
               r"$t=2$ 时可以直接展开验证：$(1-\varepsilon)^2 = 1-2\varepsilon+\varepsilon^2 \ge 1-2\varepsilon$。"),
    pp.Figure(F.fig_tightrope(), caption="走钢丝的期望累计失误数：实线为式 (3) 与式 (5)，虚线为近似 $\\varepsilon T^2/2$，"
                                         "空心圆为 3000 次蒙特卡洛模拟的平均。"),
    try_it("把 ε 拖到 0.002：BC 曲线和虚线 εT²/2 贴得很近，基本是一条抛物线（T 越大，εT 越不小，实线略低于虚线）。再拖到 0.05：BC 曲线后半段变直——"
           "几乎所有轨迹都已经\"掉下钢丝\"，每步代价都是 1，再也不能更坏了（总代价最多是 T）。"),
    T(r"""
    ### 第 3 步：一般的结论，以及它什么时候成立

    Ross 和 Bagnell（2010）把上面的例子推广成一般定理：若每步代价在 $[0,1]$ 之间，BC 学到的策略满足

    $$
    J(\hat\pi) \le J(\pi^*) + T^2\varepsilon , \tag{6}
    $$

    而且存在像走钢丝这样的问题让这个界几乎取到。关键在于**最坏情况**：犯一次错就再也回不来。

    对 PnC 工程师来说，这里有一个很重要的补充：**如果学到的策略本身构成一个稳定的闭环，小偏差会被自动拉回来，误差就不会复合**。
    第 5 节实验里，学生如果能从图里正确读出 $e_y$，它学到的就是一个类似 LQR 的稳定反馈律，偏一点也能回来；
    真正出问题的是**训练数据里从来没有"偏了怎么回来"的样本**，于是学生对偏离状态的反应是没被训练过的，闭环在那里可能是不稳定的。
    "复合误差"本质上是"在没有数据的地方，闭环稳定性没有保证"。

    下图把这件事画出来：横轴 $e_y$、纵轴 $e_\psi$，黑点是 1 条示范里的状态，红点是 BC 学生在 24 条评估道路上自己开到的状态。
    这就是第 1 步里 $d_{\pi^*}$ 和 $d_{\hat\pi}$ 的样子。
    """),
    pp.Figure(F.fig_shift(), caption="分布偏移：示范数据的状态（黑，1 条示范 150 个点）与 BC 学生闭环开出来的状态（红，抽样 900 个）。"
                                     "黄框为示范数据的范围，灰色虚线为驶出边界 ±1.2 m。"),
    try_it("无扰动示范时，黑点挤在原点附近一小团（专家开得太稳），红点却散到了黄框外很远——3 个 seed 平均有 @sh_beyond0@ 的学生状态 "
           "$|e_y|$ 超出了示范范围（各 seed @sh_beyond0_rng@），驶出率 @sh_off0@。换成\"扰动 σ = 0.05\"：黑点在 $e_\psi$ 方向明显拉长"
           "（最大航向误差平均从 @sh_ps0@ 变成 @sh_ps5@ rad），红点也收拢了（超出比例 @sh_beyond5@），驶出率 @sh_off5@。"
           "切换 seed 看看：同样的数据，不同初始化的网络在黄框外的表现可以完全不同——没有数据的地方，网络的输出是\"运气\"。"),
    pp.Callout("warn", "注意：训练集损失小 ≠ 开得好",
               T("1 条示范、无扰动时，BC 在示范数据上的均方损失最后不到 @bcl_max@（专家动作本身的方差约 @act_var@），评估时却有一半道路驶出车道。模仿学习一定要做**闭环**评估（让学生自己开），"
               "只看开环指标（预测动作和专家动作的误差、轨迹 ADE）会严重高估它。")),
    T(r"""
    ### 第 4 步：DAgger——让训练分布跟着学生走

    式 (6) 的根源是"训练在 $d_{\pi^*}$ 上，测试在 $d_{\hat\pi}$ 上"。DAgger 的想法很朴素：**那就在 $d_{\hat\pi}$ 上训练**。
    可 $d_{\hat\pi}$ 取决于 $\hat\pi$，$\hat\pi$ 又取决于训练数据——鸡生蛋、蛋生鸡。DAgger 用迭代来解：

    第 1 步（第 1 轮），用专家示范训练出 $\hat\pi_1$（就是 BC）。

    第 2 步，第 $i$ 轮（$i = 2, 3, \ldots$）让上一轮的学生 $\hat\pi_{i-1}$ 去开（或者以概率 $\beta_i$ 让专家开、否则学生开，$\beta_i$ 逐轮减小），记录走过的状态 $s$。

    第 3 步，请专家在**这些状态上**标注 $a^*(s)$——学生开偏了，专家告诉它"在这里应该怎么打方向盘"。

    第 4 步，把新数据**并入**（aggregate）所有旧数据，在全部数据上重新训练得到 $\hat\pi_i$，进入下一轮、回到第 2 步。

    为什么要"聚合"而不是只用最新一轮的数据？因为只用新数据，学生会忘掉旧的状态，下一轮又开回去（像在两个错误之间来回振荡）。
    聚合后的数据集近似包含了"所有学生版本会去的地方"。理论上，DAgger 可以看作一个**无悔**（no-regret）的在线学习过程，
    能保证某一轮的策略满足 $J(\hat\pi) \le J(\pi^*) + u\,T\,\varepsilon_N + O(\cdot)$，其中 $u$ 衡量"犯一次错以后专家能多快把车拉回来"——
    **从 $T^2$ 变成了 $T$**，和式 (5) 一致。

    代价是：DAgger 需要一个**能随时提问的专家**。仿真里专家是 LQR，随便问；现实里专家是人，要让人看着学生开的录像逐帧标注方向盘角度，
    既贵又不准。所以工程上更常见的是两种变体：**HG-DAgger**（安全员接管时的操作当作标签）和 **DART**（示范时故意给专家加扰动，让数据里自带"回来"的样本，
    就是第 2 节那张图的"扰动 σ"）。
    """),
    pp.Callout("note", "β 的作用",
               "如果第 2 轮直接让很差的学生开，它可能开几步就出车道，收集到的数据很少。"
               "本课的实现用 $\\beta_i = 0.5^{\\,i-1}$：第 2 轮一半时间由专家开，第 3 轮 1/4……既能到达偏离状态，又不至于一下子开出去。"),
    T(r"""
    ### 第 5 步：离线 RL 的核心难题——外推误差

    现在换一个问题：数据集 $\mathcal D = \{(s,a,r,s')\}$ 由某个**行为策略** $\pi_\beta$ 收集（可能是人类司机、规则策略、或它们的混合），
    我们想学一个比 $\pi_\beta$ 更好的策略，**训练时不能和环境交互**。直接用第 08 课的 DQN：

    $$
    \min_\theta\ \mathbb{E}_{(s,a,r,s')\sim\mathcal D}\Bigl[\tfrac12\bigl(Q_\theta(s,a) - r - \gamma\max_{a'}Q_{\theta^-}(s',a')\bigr)^2\Bigr]. \tag{7}
    $$

    第 1 步，注意式 (7) 的损失**只**约束了数据里出现过的 $(s,a)$。对 $\pi_\beta$ 几乎不选的动作 $a'$，$Q_\theta(s',a')$ 没有任何数据来纠正，
    它的值来自网络的**外推**（extrapolation）——可能偏高，也可能偏低，记误差为 $e(s',a')$。

    第 2 步，目标里的 $\max_{a'}$ 会挑最大的那个。偏低的不会被挑中，偏高的会。所以即使误差 $e$ 平均为 0，
    $\mathbb E[\max_{a'}(Q+e)] \ge \max_{a'} \mathbb E[Q+e]$——**取最大值把"有正有负的误差"变成了"系统性的高估"**（第 09 课讲过同样的道理）。

    第 3 步，高估进入目标 $y$，再通过回归传给 $Q_\theta(s,a)$；下一轮 $Q_\theta(s,a)$ 又作为别的状态的目标……
    每传一步乘一个 $\gamma$，传到最后高估量的量级约是 $\bar e/(1-\gamma)$。在线 RL 里，策略会真的去执行这些被高估的动作，
    拿到真实奖励后误差被纠正；离线 RL 里这一环断了，高估**只增不减**。

    第 4 步，学出的贪心策略 $\arg\max_a Q$ 恰好会选这些被高估的、数据里没有的动作（out-of-distribution，OOD 动作）。
    于是出现本课实验里最典型的现象：**Q 值估计一路上涨，真实表现却很差**。

    本课环境里每步奖励 $\le 1$，所以任何策略的折扣回报都 $\le 1/(1-\gamma) = @qmax@$——Q 估计超过 @qmax@ 就一定是高估。
    """),
    T(r"""
    ### 第 6 步：CQL 的目标函数

    CQL（Kumar 等，2020）在式 (7) 前面加一个正则项。先写一般形式：取一个"挑动作"的分布 $\mu(a|s)$，

    $$
    \min_Q\ \alpha\Bigl(\underbrace{\mathbb{E}_{s\sim\mathcal D,\,a\sim\mu}[Q(s,a)]}_{\text{压低 }\mu\text{ 挑中的动作}}
    - \underbrace{\mathbb{E}_{(s,a)\sim\mathcal D}[Q(s,a)]}_{\text{抬高数据里的动作}}\Bigr)
    + \tfrac12\,\mathbb{E}_{\mathcal D}\bigl[(Q(s,a) - \mathcal{B}Q(s,a))^2\bigr]. \tag{8}
    $$

    $\mathcal B Q(s,a) = r + \gamma\,\mathbb E_{s'}[\ldots]$ 是贝尔曼备份（第 02 课），$\alpha\ge 0$ 控制保守程度（这里的 $\alpha$ 是 CQL 的惩罚系数，不是学习步长），$\alpha = 0$ 就退回普通的离线 Q 学习。
    直观上：第一项把 $\mu$ 认为"好"的动作的 Q 往下按，第二项把数据里真实出现过的动作的 Q 往上托。
    如果 $\mu$ 挑的正好是数据里的动作，两项抵消，没有影响；如果 $\mu$ 想去 OOD 动作，就会被按下去。

    ### 第 7 步：表格情形的不动点

    为了看清式 (8) 到底把 Q 变成了什么，考虑表格情形，并记 $d(s)$ 为数据里状态 $s$ 的比例、$\pi_\beta(a|s)$ 为数据里在 $s$ 选 $a$ 的比例。
    把式 (8) 写成对每个格子 $Q(s,a)$ 的求和：

    $$
    \alpha\sum_{s,a} d(s)\bigl[\mu(a|s) - \pi_\beta(a|s)\bigr]Q(s,a) + \tfrac12\sum_{s,a} d(s)\,\pi_\beta(a|s)\bigl(Q(s,a)-\mathcal BQ(s,a)\bigr)^2 .
    $$

    第 1 步，对某一个格子 $Q(s,a)$ 求偏导（把 $\mathcal B Q$ 当作常数，和 DQN 的"目标不求导"一样）：

    $$
    \alpha\, d(s)\bigl[\mu(a|s)-\pi_\beta(a|s)\bigr] + d(s)\,\pi_\beta(a|s)\bigl(Q(s,a)-\mathcal BQ(s,a)\bigr).
    $$

    第 2 步，令它等于 0，两边除以 $d(s)\,\pi_\beta(a|s)$：

    $$
    Q(s,a) = \mathcal B Q(s,a) - \alpha\left[\frac{\mu(a|s)}{\pi_\beta(a|s)} - 1\right]. \tag{9}
    $$

    第 3 步，读懂式 (9)：每个格子的值 = 普通贝尔曼备份 − 一个惩罚。惩罚的大小取决于 $\mu$ **和数据分布之比**：

    - $\pi_\beta(a|s)$ 很小（数据里几乎没有这个动作）而 $\mu$ 想选它 → 比值很大 → **重罚**；
    - $\pi_\beta(a|s) > \mu(a|s)$（数据里常见，但 $\mu$ 不怎么选） → 惩罚为负 → 这个格子反而被**抬高**一点。
    """),
    T(r"""
    ### 第 8 步：为什么说它"保守"

    逐格看，式 (9) 有的地方压低、有的地方抬高。CQL 的保证是关于**按 $\mu$ 平均以后的价值** $V(s)=\mathbb E_{a\sim\mu}[Q(s,a)]$ 的。

    第 1 步，对式 (9) 两边按 $\mu(a|s)$ 求期望：

    $$
    \mathbb E_{a\sim\mu}[Q(s,a)] = \mathbb E_{a\sim\mu}[\mathcal BQ(s,a)] - \alpha\Bigl(\sum_a \frac{\mu(a|s)^2}{\pi_\beta(a|s)} - 1\Bigr). \tag{10}
    $$

    第 2 步，括号里的量 $\ge 0$（见下面的小贴士），而且只有 $\mu = \pi_\beta$ 时才等于 0。
    所以在 $\mu$ 下的价值**一定被低估**，低估量随 $\mu$ 偏离数据分布的程度增大——**离数据越远，越悲观**。
    这正是我们想要的：宁可低估没把握的动作，也不要被它们骗。

    **算一个数**：一个状态有 4 个动作，数据比例 $\pi_\beta = (0.6,\,0.3,\,0.05,\,0.05)$，备份值 $\mathcal BQ = (1.0,\,0.8,\,0.2,\,0)$，
    $\mu = \mathrm{softmax}(\mathcal BQ) \approx (@mu0@,\ \ldots,\ @mu2@,\ \ldots)$，$\alpha = 1$。
    动作 1（数据里最多）：惩罚 $= @mu0@/0.6 - 1 = @pen0@$，$Q = @q0@$，**被抬高**；
    动作 3（数据里只有 5%）：惩罚 $= @mu2@/0.05 - 1 = @pen2@$，$Q = @q2@$，被大幅压低。
    式 (10) 括号里的量 $=@chi@$，即按 $\mu$ 平均的价值被压低了 $@chi@\alpha$。
    """),
    pp.Callout("math", "数学小贴士：为什么 $\\sum_a \\mu^2/\\pi_\\beta \\ge 1$",
               r"柯西-施瓦茨不等式：$\left(\sum_a \mu(a)\right)^2 = \left(\sum_a \frac{\mu(a)}{\sqrt{\pi_\beta(a)}}\sqrt{\pi_\beta(a)}\right)^2 "
               r"\le \sum_a \frac{\mu(a)^2}{\pi_\beta(a)}\cdot\sum_a \pi_\beta(a)$。左边 $=1$，$\sum_a\pi_\beta(a) = 1$，"
               r"所以 $\sum_a \mu^2/\pi_\beta \ge 1$，等号当且仅当 $\mu \propto \pi_\beta$。这个量减 1 在统计里叫 **卡方散度** $\chi^2(\mu\,\|\,\pi_\beta)$。"),
    pp.Callout("warn", "注意：CQL 不保证每个 Q(s,a) 都偏低",
               "式 (9) 说明，数据里常见、但 μ 不太选的动作会被**抬高**。α 很大时这种抬高也很大——第 6 节的实验里，"
               "在\"专家 + 30% 随机\"数据上取 α = 3，Q 估计反而超过了上限 20。保守性是按 μ 平均的意义上成立的，不是逐格的。"),
    T(r"""
    ### 第 9 步：μ 怎么选——logsumexp 形式

    式 (8) 里的 $\mu$ 还没定。CQL 让 $\mu$ "尽量挑 Q 大的动作"，同时加一个熵 $\mathcal H(\mu)$ 防止它退化成只选一个动作：

    $$
    \max_\mu\ \mathbb{E}_{a\sim\mu}[Q(s,a)] + \mathcal H(\mu). \tag{11}
    $$

    第 1 步，这是第 14 课 SAC 里见过的问题，解是 $\mu(a|s) = \exp Q(s,a) / \sum_{a'}\exp Q(s,a')$（softmax）。

    第 2 步，把这个 $\mu$ 代回式 (11)，最大值正好是 $\log\sum_a \exp Q(s,a)$（logsumexp，一个"软的最大值"）。

    第 3 步，于是式 (8) 的正则项变成（离散动作的 CQL(H)，本课实现的版本）：

    $$
    \alpha\ \mathbb{E}_{(s,a)\sim\mathcal D}\Bigl[\log\sum_{a'} e^{Q(s,a')} - Q(s,a)\Bigr]. \tag{12}
    $$

    方括号里的量总是 $\ge 0$（软最大值不小于任何一个分量）。它对 $Q(s,a')$ 的梯度是 $\mathrm{softmax}(Q)_{a'}$，对数据动作是 $\mathrm{softmax}(Q)_a - 1$：
    **压低所有动作（Q 越大压得越狠），抬高数据动作**；所有动作的梯度加起来为 0，所以它不改变 Q 的整体水平，只改变"动作之间的相对高低"，整体水平仍由 TD 项决定。

    **算一个数**：某状态三个动作 $Q = (1.0,\ 2.0,\ 0.5)$，数据里的动作是第 1 个。$\log(e^{1}+e^{2}+e^{0.5}) \approx 2.46$，
    正则项 $= 2.46 - 1.0 = 1.46$。如果数据里的动作恰好是 Q 最大的第 2 个，正则项只有 $2.46-2.0 = 0.46$。
    """),
    pp.Callout("math", "数学小贴士：logsumexp 是\"软的 max\"",
               r"$\log\sum_a e^{x_a}$ 总是介于 $\max_a x_a$ 和 $\max_a x_a + \log|\mathcal A|$ 之间：最大的那个分量占主导。"
               r"它处处可导，导数 $\partial/\partial x_a = e^{x_a}/\sum_b e^{x_b}$ 正好是 softmax。PyTorch 里用 `torch.logsumexp` 计算，数值稳定。"),
    """
    ### 另外两个常见的离线 RL 方法（一句话）

    - **BCQ**（batch-constrained Q-learning，Fujimoto 等 2019）：先用生成模型学数据里的动作分布，策略**只在"数据里像会出现的动作"中挑**最大的 Q——直接把 OOD 动作排除在 $\\max$ 之外。
    - **IQL**（implicit Q-learning，Kostrikov 等 2022）：TD 目标里**根本不出现** $\\max_{a'}$，只用数据里的 $(s',a')$，用期望分位数回归（expectile）逼近"数据内的最好动作"的价值，再用带优势权重的 BC 抽出策略。不查询 OOD 动作，也就没有外推误差。

    三者解决的是同一个问题：**别让 $\\max$ 去碰数据里没有的动作**。CQL 是"碰了也给它打低分"，BCQ 是"不让碰"，IQL 是"根本不用 max"。
    连续动作时，CQL 通常建在第 14 课的 SAC 上：把 logsumexp 换成对策略采样动作和均匀随机动作的估计，原理相同。
    """,
)

# ===========================================================================
# 4 算法与实现
# ===========================================================================
page.section(
    "algorithm",
    """
    ### 环境与专家

    车道保持环境就是 classic-pnc 第 14 课的误差模型：$e_y' = v\\sin e_\\psi$，$e_\\psi' = v\\tan\\delta/L - v\\kappa$，
    道路是随机分段的弯道（曲率 $|\\kappa|\\le 0.025$，转弯半径 ≥ 40 m），车速 10 m/s，每 0.1 s 决策一次，一个 episode 15 s。
    $|e_y| > 1.2$ m 算驶出车道（终止，奖励 −5），否则每步奖励 $1 - (0.5e_y^2 + 2e_\\psi^2 + 0.1a^2)\\le 1$。
    """,
    pp.CodeFile("rlcourse/algos/imitation_offline_env.py", snippet="dynamics", title="一步动力学与奖励"),
    T("""
    专家是曲率前馈 + 离散 LQR 反馈，增益由离散 Riccati 方程算出：$K = [@K1@,\\ @K2@]$（单位：rad/m、rad/rad）。
    在 24 条评估道路上，专家的平均折扣回报 @ex_ret@（上限 @qmax@），平均 $|e_y|$ 只有 @ex_ey@ cm，从不驶出车道。
    """),
    pp.CodeFile("rlcourse/algos/imitation_offline_env.py", snippet="expert", title="LQR 专家", collapsed=False),
    """
    学生看不到 $e_y$、$e_\\psi$，只看车道线的鸟瞰栅格（模拟摄像头经过车道线检测后的输出）。车道线在车辆坐标系里的横向位置是
    $y(x) = \\pm 1.75 - e_y - x\\tan e_\\psi + \\kappa x^2/2$，每个格子的亮度按到车道线的距离做高斯衰减。
    """,
    pp.CodeFile("rlcourse/algos/imitation_offline_env.py", snippet="raster", title="\"摄像头\"：车道线栅格图"),
    pp.Callout("note", "为什么要让学生看图",
               "如果直接把真实的 $(e_y, e_\\psi, \\kappa)$ 喂给学生，专家又是线性的，网络从很少的示范里就能把 LQR 增益\"辨识\"出来，"
               "外推到偏离状态也是对的——这时 BC 几乎不会失败（练习 6 让你验证）。真实的端到端驾驶网络看的是图像，"
               "偏离中心时的图像和训练图像在像素上完全不同，网络在那里的输出没有任何保证。本课用 300 维的栅格图模拟这一点。"),
    """
    ### 行为克隆与 DAgger
    """,
    pp.Pseudo(
        """
        输入：专家 π*，示范道路数 N，学生网络 π_θ
        ── BC ──
        专家开 N 条道路（可选：执行时加扰动 σ，标签记专家本来的动作）→ 数据 D = {(图像 x_i, a*_i)}
        θ ← argmin Σ_i (π_θ(x_i) − a*_i)²                      # 式 (1)，均方误差
        ── DAgger（同样的标注预算：N 条道路）──
        第 1 轮：专家开 1 条道路 → D；训练 π_1（= BC）
        for i = 2 … N:
            β ← 0.5^(i−1)
            开 1 条新道路：每步以概率 β 执行专家动作，否则执行学生动作 π_{i−1}(x)
            对走过的每个状态 s，请专家标注 a*(s)，并入 D                # 数据聚合
            在 D 上继续训练（热启动）得到 π_i
        """,
        title="BC 与 DAgger",
    ),
    pp.CodeFile("rlcourse/algos/imitation_offline.py", snippet="bc", title="BC：监督回归（式 (1)）", collapsed=False),
    pp.CodeFile("rlcourse/algos/imitation_offline.py", snippet="dagger", title="DAgger：学生开、专家标、数据聚合"),
    """
    ### 离线 DQN 与 CQL

    为了用 DQN，把转角离散成 7 档 $\\{-0.6, -0.4, \\ldots, 0.6\\}$（归一化转角），观测用低维状态 $(e_y, e_\\psi, \\kappa)$——
    这一部分要看的是**动作**的分布外问题，所以不再让状态成为难点。行为策略 = 离散化的专家，每步以概率 ε 换成随机档位。
    """,
    pp.Pseudo(
        """
        输入：固定数据集 D = {(s, a, r, s', d)}，CQL 系数 α（α = 0 即离线 DQN）
        初始化 Q_θ，目标网络 θ⁻ ← θ
        for k = 1 … K:                                   # 只做梯度更新，不和环境交互
            从 D 均匀抽一批 (s, a, r, s', d)
            y ← r + γ (1 − d) max_a' Q_θ⁻(s', a')          # TD 目标（不求导）
            L_TD  ← ½ mean (Q_θ(s, a) − y)²
            L_CQL ← mean [ logsumexp_a' Q_θ(s, a') − Q_θ(s, a) ]   # 式 (12)
            θ ← θ − η ∇(L_TD + α L_CQL)
            θ⁻ ← (1 − τ) θ⁻ + τ θ                          # 软更新
        """,
        title="离线 DQN / CQL（离散动作）",
    ),
    pp.CodeFile("rlcourse/algos/imitation_offline.py", snippet="cql_loss", title="损失：TD + α·CQL（式 (7)、(12)）",
                collapsed=False),
    pp.CodeFile("rlcourse/algos/imitation_offline.py", snippet="offline_train", title="离线训练循环与诊断量"),
    pp.Callout("prod", "诊断量：Q 估计 vs 真实回报",
               "训练循环每 500 次更新记录两样东西：评估道路起点上的 $\\max_a Q(s_0,a)$（智能体\"自以为\"能拿到的回报），"
               "和贪心策略真去开一遍拿到的折扣回报。两者的差就是高估量。离线 RL 的现实困难是：**部署前你通常只有前者**——"
               "这也是为什么工程上要配高保真仿真或离线策略评估（OPE）。"),
    """
    ### 两个小工具：玩具与表格不动点

    第 5 节的一维玩具用 RBF 特征的线性模型 $Q_w(a) = w^\\top\\phi(a)$ 拟合单状态问题，可以直接看到外推误差和 CQL 的效果；
    表格 CQL 的不动点式 (9) 用来在测试里和梯度下降的结果对照。
    """,
    pp.CodeFile("rlcourse/algos/imitation_offline.py", snippet="toy_cql", title="一维外推误差玩具"),
    pp.CodeFile("rlcourse/algos/imitation_offline.py", snippet="cql_tabular", title="表格 CQL 不动点（式 (9)）"),
)

# ===========================================================================
# 5 交互仿真
# ===========================================================================
page.section(
    "simulation",
    T("""
    ### 实验一：BC vs DAgger 的偏离曲线

    每个组合 @nseeds@ 个 seed，每个 seed 在同一组 24 条评估道路上闭环评估。学生网络 300 → 64 → 64 → 1（ReLU，输出 tanh）。
    \"专家标注的道路条数\"对两种方法是同一个预算：BC 用 N 条专家示范；DAgger 用 1 条专家示范 + (N−1) 条混合司机开、专家标注的道路。
    右图横轴就是这个预算（DAgger 的 1～8 轮来自同一次运行）。
    """),
    pp.Figure(F.fig_il(), wide=True,
              caption="左：评估道路上平均 |e_y| 随时间的变化，驶出车道后记为边界值 1.2 m；实线为 3 个 seed 的均值，色带为最小～最大范围。"
                      "虚线是 LQR 专家。右：驶出车道的比例随标注预算的变化，黑圈标出当前滑块位置。"),
    try_it("先看默认设置（1 条示范、无扰动）：BC 和 DAgger 此时是同一个策略（DAgger 第 1 轮就是 BC），平均驶出率 @bc_off1@。"
           "左图的偏离曲线不是一开始就偏，而是开着开着越来越偏——这就是复合误差。"
           "把示范数量拖到 4、8：DAgger 的驶出率降到 @dag_off4@、@dag_off8@，BC 却是 @bc_off4@、@bc_off8@（不同 seed 之间 @bc_off8_rng@），"
           "多给同样分布的数据，BC 也在变好，但慢得多，而且全看 seed 的运气。再把扰动 σ 拖到 0.05：1 条示范的 BC 驶出率就降到 @bc_off1_n05@——"
           "数据里有了\"偏了怎么回来\"，比多给几倍\"开得很稳\"的数据都管用。"),
    T("""
    ### 实验二：外推误差，一维看清楚

    一个只有一个状态的问题，动作 $a\\in[-1,1]$，真实 $Q(a) = 1 - 2(a-0.3)^2$（最好的动作在 0.3）。
    离线数据只有 20 个点，集中在行为策略常选的 $a\\approx-0.2$ 附近。我们用 15 个高斯基函数的线性模型拟合 $Q$，
    5 次随机初始化分别训练，然后取 $\\arg\\max_a \\hat Q(a)$ 当作策略。
    """),
    pp.Figure(F.fig_toy(), wide=True,
              caption="黄色虚线为真实 Q；青色为 5 次随机初始化拟合的 Q̂（均值与范围）；黑点为离线数据；红三角为每次初始化的 argmax Q̂。"),
    try_it("α = 0 时，数据附近的 Q̂ 拟合得很好，可远离数据的地方 Q̂ 由随机初始值决定，红三角跑到了没数据的地方："
           "5 次初始化里有 @toy0_far@ 次选到了离数据 0.3 以上的动作，Q̂ 平均自以为 @toy0_q@，真实只有 @toy0_t@。把 α 拖到 0.3～1：两侧被压下去，红三角回到数据附近"
           "（α = 0.3 时 5 次都选在 a ≈ @toy5_a@，Q̂ = @toy5_q@，真实 @toy5_t@）。再把数据分散程度 σ_β 拖到 0.6：数据覆盖了真正的最优动作 0.3，"
           "不加约束时 5 次里多数也能选到 0.3 附近（只有数据稀疏的边缘还会被外推骗到）——外推误差的根源是**数据覆盖不够**。最后把 α 拖到 3（σ_β = 0.1）：数据最密的 a ≈ @toy30_a@ 处 Q̂ 被抬到 @toy30_q@，真实只有 @toy30_t@——这就是第 8 步提醒的\"逐格不保证偏低\"。"
           "反过来，σ_β = 0.6 时数据本来就覆盖了好动作：不加约束时 5 次里 @toy0w_near@ 次选在最优 0.3 附近（真实 Q 平均 @toy0w_t@），α = 0.03、0.1 这样轻轻一压最好（@toy003w_t@、@toy01w_t@），"
           "α 加到 1、3，argmax 被拉回数据中心 a ≈ @toy10w_a@、@toy30w_a@，真实 Q 降到 @toy10w_t@、@toy30w_t@——再强压就是过度保守。"),
    T("""
    ### 实验三：离线 DQN vs CQL

    三份离线数据集，每份 @n_lo@～@n_hi@ 条转移（3 个数据 seed 的平均；专家 @n_exp@ 条；纯随机策略开不了多久就出车道，平均要开 @ep_rnd@ 条道路才攒够 @n_rnd@ 条）。
    每个组合 @nseeds@ 个 seed，各训练 @off_steps@ 次梯度更新，**全程不和环境交互**，只在记录诊断量时拿去评估。
    """),
    pp.Figure(F.fig_offline(), wide=True,
              caption="左：起点 Q 估计（红）与贪心策略的真实折扣回报（青），3 个 seed 的均值与最小～最大范围；黄色虚线为收集数据的行为策略；"
                      "灰色点线为任何策略都不可能超过的上限 1/(1−γ) = 20。右：同一份数据上，最终真实回报（实线）与 Q 估计（虚线）随 α 的变化，灰色点划线为离散 BC。"
                      "两图纵轴都截在 45：Q 值发散的情形（如\"专家 + 30% 随机\"、α = 0 时有一个 seed 涨到几百）会画出图外，具体数值看指标栏。"),
    try_it("默认是\"专家（ε = 0）\"+ α = 0（普通离线 DQN）：Q 估计涨到 @dqn_exp_q@（有一个 seed 超过了上限 20），真实回报却只有 @dqn_exp_r@，驶出率 @dqn_exp_off@。"
           "专家数据里 7 档转角几乎只用到中间 3 档（占 @frac_exp@%），其余动作的 Q 全靠外推。"
           "把 α 拖到 0.5：真实回报 @cql_exp_r@，驶出率 @cql_exp_off@，Q 估计 @cql_exp_q@，略低于真实值——这就是\"保守\"。"
           "换成\"专家 + 30% 随机\"、α = 0：3 个 seed 里有一个 Q 值发散到 @dqn_mix_qmax@，那个 seed 的策略驶出车道。"
           "再换成\"纯随机动作\"：行为策略本身只有 @beh_rnd@，离线 DQN 却学出了 @dqn_rnd_r@——**离线 RL 能学得比数据更好**，这是 BC 做不到的"
           "（离散 BC 只有 @bc_rnd_r@，驶出率 @bc_rnd_off@），但它的 Q 估计 @dqn_rnd_q@ 仍超过上限。α = 0.5 最好（@cql5_rnd_r@）；"
           "α = 10 时 Q 被压到 @cql10_rnd_q@，真实回报降到 @cql10_rnd_r@、驶出率 @cql10_rnd_off@——太保守，开始向\"模仿随机策略\"退化。"),
)

# ===========================================================================
# 6 调参与失效模式
# ===========================================================================
page.section(
    "tuning",
    T("""
    ### 模仿学习：数据覆盖比数据量更重要

    下表把实验一的所有组合汇总成驶出率（左半 BC，右半 DAgger）。纵向看（同样的示范数量，加一点扰动）比横向看（加示范数量）改善得多。
    """),
    pp.Figure(F.fig_noise_heat(), caption="驶出率（3 个 seed 平均，每个 seed 24 条评估道路）。颜色越红驶出越多。"),
    T("""
    | 现象 | 原因 | 对策 |
    |---|---|---|
    | 训练损失很小，闭环一半驶出（1 条示范、无扰动：@bc_off1@，各 seed @bc_off1_rng@） | 示范只覆盖车道中心，偏离后的输入没被训练过 | DAgger / 扰动示范 / 数据增强（侧向相机、轨迹扰动合成） |
    | 示范从 1 条加到 8 条，BC 驶出率 @bc_off1@ → @bc_off8@，seed 之间差别大 | 新示范和旧示范的分布一样，覆盖没变宽；哪个 seed 碰巧\"学对了偏离时的反应\"全凭运气 | 先看覆盖，再看数量 |
    | 扰动 σ 从 0 加到 0.05，1 条示范的驶出率 @bc_off1@ → @bc_off1_n05@ | 专家被扰动后自己拉回来，数据里有了\"回来\"的样本 | DART：扰动只加在执行上，标签记专家本来的动作 |
    | 扰动太大（本课网格只到 0.1，没有出现） | 专家自己也可能被扰动推出车道，数据里混入失败样本；标签若记执行后的动作，就是在学噪声 | 扰动小到专家能稳住，标签用干净动作 |
    | DAgger 前一两轮没起色（2 条：@dag_off2@） | 学生太差，混合司机开的那条道路信息有限 | β 混合、多轮、每轮多开几条 |
    """),
    pp.Callout("warn", "BC 的另一个经典失败：因果混淆",
               "如果把\"上一时刻的方向盘角度\"或\"自车速度\"也喂给 BC，网络很可能学成\"照抄上一步的动作\"——在示范数据上这几乎总是对的"
               "（人开车很平滑），训练损失极低，闭环却对偏差毫无反应。自动驾驶里叫 copycat / inertia problem（Codevilla 等 2019、Wen 等 2020），"
               "常见对策是对历史输入做 dropout（ChauffeurNet 的 past motion dropout）。练习 9 让你复现它。"),
    T("""
    ### 离线 RL：α 是在\"相信数据\"和\"相信自己\"之间调

    最终评估（@off_steps@ 次更新后），每格为\"真实折扣回报 / 起点 Q 估计\"，@nseeds@ 个 seed 平均，上限 @qmax@：
    """),
    offline_rows(),
    T("""
    - **α 太小**：数据覆盖窄的时候（专家数据），α = 0 时 Q 估计远高于真实回报，策略去做数据里没有的动作，驶出率 @dqn_exp_off@（本课网格里 α = 0.1 就已经压住了）；
      \"专家 + 30% 随机\"上还有一个 seed 的 Q 发散到 @dqn_mix_qmax@。
      数据覆盖宽的时候（随机数据），DQN 能学好，但 Q 值仍然不可信（@dqn_rnd_q@ > @qmax@）。
    - **α 太大**：策略被拉在数据动作附近，逐渐退化成\"带权重的 BC\"。数据好时无所谓（专家数据上 α = 10 仍然满分），
      数据差时就学不到比数据更好的东西：随机数据上 α 从 0.5 加到 3、10，Q 估计从高估变成明显低估（@cql3_rnd_q@、@cql10_rnd_q@），
      真实回报从 @cql5_rnd_r@ 降到 @cql3_rnd_r@、@cql10_rnd_r@，α = 10 时驶出率 @cql10_rnd_off@。
    - **α 太大还会抬高 Q**：\"专家 + 30% 随机\"数据上 α = 3、10 时 Q 估计 @cql3_mix_q@、@cql10_mix_q@，超过上限——式 (9) 里 $\\pi_\\beta > \\mu$ 的动作被抬高了。
      CQL 的 Q 值同样不能直接当作\"策略有多好\"的证据。
    - 经验做法：先用 BC 当基线；α 从 0.1～1 之间扫；数据越窄、越接近单一专家，α 越要大。原论文还给了自动调 α 的拉格朗日版本（让 CQL 项不超过一个阈值）。
    """),
    T("""
    ### 失效模式：训练越久，离线 DQN 越\"自信\"

    上面的表是 @off_steps@ 次更新时的快照。把专家数据上的训练延长到 @long_steps@ 次，离线 DQN 的 Q 估计不会停下来：
    3 个 seed 的最终 Q 估计 @long_q0@（上限 @qmax@），真实回报却只有 @long_r0@；同样的数据和网络，CQL（α = 0.5）的 Q 估计稳定在 @long_q5@，真实回报 @long_r5@。
    外推误差通过自举一轮轮累积，没有任何真实数据来纠正——这正是第 5 步第 3 小步描述的过程。
    """),
    pp.Figure(F.fig_long(), wide=True,
              caption="专家数据（ε = 0）上训练 20000 次更新：左为起点 Q 估计（对数纵轴），右为贪心策略的真实折扣回报；"
                      "3 个 seed 的均值与最小～最大范围。灰色点线为上限 20，灰色虚线标出前面实验的训练长度 5000。"),
    pp.Callout("key", None, "离线 RL 最难的不是训练，而是**不能上车之前怎么知道它好不好**。Q 估计会骗人（本课三份数据上都出现过），"
                            "必须配合闭环仿真、离线策略评估（OPE）或保守的上线流程。"),
)

# ===========================================================================
# 7 工程实践
# ===========================================================================
page.section(
    "production",
    T("""
    ### 自动驾驶里，模仿学习是\"主菜\"，不是\"配菜\"

    今天大量量产和研究中的学习型规划器（端到端或\"感知结果 → 规划\"），核心训练方式都是模仿人类驾驶日志：数据量大、不需要设计奖励、不需要上路试错。
    本课讲的问题在工业界都有对应的名字和解法：

    | 本课的概念 | 工业界的对应 |
    |---|---|
    | 分布偏移、复合误差 | 开环指标（L2 / ADE / 碰撞率预测）很好、闭环一跑就漂；nuPlan 等基准专门区分开环与闭环得分 |
    | DART：示范时加扰动 | NVIDIA PilotNet 用左右侧相机 + 视角变换合成\"偏离车道\"的样本；ChauffeurNet 对专家轨迹做扰动合成 |
    | DAgger：在学生的状态上要标签 | 影子模式 + 安全员接管数据（HG-DAgger）：接管时刻正是\"学生开偏了、专家给出纠正\"的样本 |
    | 因果混淆 | 历史自车运动 dropout、去掉\"泄露答案\"的输入 |
    | 离线 RL 的保守性 | 用 CQL / IQL 在日志上微调 BC 策略，奖励来自规则（舒适、进度、安全裕度），并用规则/安全层兜底 |

    ### 和经典 PnC 怎么配合

    - **专家就是经典控制器**：本课的专家是 LQR（classic-pnc 第 14 课）。仿真里用 MPC / LQR / 规则做专家，可以随时提问，DAgger 很便宜——
      常见做法是\"用经典 PnC 当老师，蒸馏出一个快速的网络策略\"，网络推理比在线求解 MPC（classic-pnc 第 17、18 课）快得多。
    - **学习模块的输出要过安全层**：BC / 离线 RL 都没有约束满足的保证。把它的输出当作候选轨迹或参考，再由经典的安全过滤、TTC 检查（classic-pnc 第 41 课）
      或 MPC 跟踪（classic-pnc 第 18 课）把关，见第 17 课和 classic-pnc 第 49 课的对比。
    - **闭环评估是硬指标**：本课的 BC 在训练集上的回归误差极小，但闭环有一半道路驶出。任何学习型规划器在进入车队之前，
      都要在闭环仿真（含反应式交通参与者）里跑足够多的场景，classic-pnc 第 42 课的完整 PnC 闭环就是这样的测试台。
    """),
    pp.Callout("prod", "工程经验：先把 BC 做好",
               "在真实项目里，离线 RL 往往是在一个**已经很好的 BC 策略**上做小幅改进，而不是从零开始。"
               "先保证数据覆盖（扰动合成、接管数据、困难场景挖掘），再考虑奖励和保守 Q；"
               "否则 Q 网络学到的\"改进\"很可能就是本课实验三里那种 Q 值虚高的 OOD 动作。"),
    pp.Callout("note", "这一课没讲的",
               "逆强化学习（IRL，从示范反推奖励）、GAIL（对抗式模仿学习）、多模态示范（同一场景人有时左绕有时右绕，"
               "均方误差回归会学出\"从中间撞上去\"的平均动作，需要混合密度网络 / 扩散策略）、离线到在线的微调。延伸阅读里有入口。"),
)

# ===========================================================================
# 8 练习与延伸阅读
# ===========================================================================
page.section(
    "exercises",
    T("""
    ### 本课小结

    1. 行为克隆 = 在专家分布 $d_{\\pi^*}$ 上做监督学习；上路后状态来自学生自己的分布 $d_{\\hat\\pi}$，误差会复合，最坏情况下随时域 $T^2$ 增长（走钢丝：$\\varepsilon T^2/2$）。
    2. DAgger 让学生自己开、专家在学生到过的状态上标注、数据聚合，把训练分布拉到 $d_{\\hat\\pi}$，误差变成 $O(T)$。实验里同样 8 条道路的标注预算，DAgger 驶出率 @dag_off8@、BC @bc_off8@。
    3. 示范数据的**覆盖**比数量重要：示范时加一点扰动（DART），1 条示范的 BC 驶出率就从 @bc_off1@ 降到 @bc_off1_n05@。
    4. 离线 RL 的核心难题是外推误差：$\\max_{a'}Q$ 专挑数据里没有、被高估的动作，自举把高估传开，Q 估计虚高而策略很差（专家数据上的离线 DQN：Q @dqn_exp_q@、真实 @dqn_exp_r@）。
    5. CQL 在 TD 损失外加 $\\alpha[\\log\\sum e^{Q} - Q_{\\text{数据}}]$：表格不动点 $Q=\\mathcal BQ-\\alpha(\\mu/\\pi_\\beta-1)$，按 $\\mu$ 平均的价值被低估 $\\alpha\\chi^2(\\mu\\|\\pi_\\beta)$。
       α 太小压不住高估，太大向 BC 退化。下一课把奖励设计、RL 与安全层、MPC 组合成一个完整的驾驶决策系统（那里不再用模仿学习，规则司机只作为对照基线）。
    """),
    """
    ### 练习一：确认理解

    **1.** 单步犯错概率 ε = 0.02、时域 T = 50。按走钢丝模型，BC 和 DAgger 的期望累计失误数大约各是多少？时域加倍到 100 呢？
    """,
    answer("BC ≈ εT²/2 = 0.02 × 2500 / 2 = 25（精确式 (3) 约 18.9，因为 εT = 1 已不算小，近似偏大）；DAgger = εT = 1。"
           "T = 100 时 BC 近似式给 100，但上限是 T = 100，精确值约 57.5；DAgger = 2。εT 不小时 BC 的增长会从二次变缓，因为几乎所有轨迹都已经\"掉下去\"了。"),
    """
    **2.** DAgger 和\"BC + 更多专家示范\"相比，多出来的数据有什么本质区别？为什么实验一里后者帮助有限？
    """,
    answer("DAgger 的新数据来自**学生自己的状态分布** $d_{\\hat\\pi}$（偏离车道中心的状态），标签由专家补；"
           "更多专家示范仍然来自 $d_{\\pi^*}$，专家开得很稳，新示范的车道线永远落在同几列格子上，覆盖没有变宽。"),
    """
    **3.** 离线数据只包含某状态下的动作 1 和 2。离线 DQN 的目标 $r+\\gamma\\max_{a'}Q(s',a')$ 为什么会用到动作 3 的 Q 值？在线 DQN 为什么不怕这个？
    """,
    answer("$\\max$ 对所有动作取最大，不管数据里有没有。动作 3 的 Q 值只来自网络外推，可能被高估，而 $\\max$ 恰好会选中被高估的那个。"
           "在线 DQN 会真的去执行动作 3（贪心或探索），拿到真实奖励后 Q 值被纠正；离线时没有这个纠正渠道。"),
    T("""
    **4.** 按式 (12)，某状态 Q = (0, 0, 0)（三个动作一样），数据里的动作是第 1 个。CQL 项是多少？对三个 Q 值的梯度各是多少？
    """),
    answer("logsumexp = log 3 ≈ 1.10，CQL 项 = 1.10 − 0 = 1.10。softmax = (1/3, 1/3, 1/3)，梯度 = (1/3 − 1, 1/3, 1/3) = (−2/3, 1/3, 1/3)。"
           "梯度下降会抬高动作 1、压低动作 2、3，三者梯度之和为 0。"),
    """
    **5.** 用式 (9) 解释：为什么 α 很大时，数据里出现得最多的动作，其 Q 值反而可能高于真实值？
    """,
    answer("式 (9) 的惩罚是 $\\alpha(\\mu/\\pi_\\beta - 1)$。数据里最常见的动作 $\\pi_\\beta$ 大，如果 $\\mu$（softmax(Q)）给它的概率小于 $\\pi_\\beta$，"
           "惩罚为负，Q 被抬高，抬高量与 α 成正比。实验三里\"专家 + 30% 随机\"数据、α = 3 时 Q 估计超过上限 20 就是这个原因。"),
    """
    ### 练习二：动手实践

    **6.**（编程）把 `ILConfig(features="state")` 传给 `train_bc`，让学生直接看真实的 $(e_y, e_\\psi, \\kappa)$。1 条示范、无扰动时 BC 还会驶出吗？
    结合第 3 步\"闭环稳定性\"的说法解释。

    **7.**（交互）在实验一里固定扰动 σ = 0，记录 BC 在 N = 1、2、4、8 时的驶出率；再固定 N = 1，记录 σ = 0、0.02、0.05、0.1 时的驶出率。哪种\"多花数据\"的方式更划算？

    **8.**（编程）把 `train_dagger` 里的 β 改成恒为 0（第 2 轮起完全由学生开），每轮只开 1 条道路。前两三轮的数据量和效果有什么变化？为什么？

    **9.**（编程，因果混淆）给观测加上\"上一步转角\"，并把专家改成平滑版：$a = a_{\\text{prev}} + 0.3(a_{\\text{LQR}} - a_{\\text{prev}})$。
    看图的 BC 会不会学成\"照抄上一步\"？对\"上一步转角\"这一维做 50% 的 dropout 后呢？

    **10.**（编程）第 6 节在专家数据上看到了离线 DQN 训练越久越发散。换成\"专家 + 30% 随机\"数据，把 `OfflineConfig.steps` 从 5000 加到 20000，α = 0 和 α = 0.5 的 Q 估计各会怎样变化？会超过上限 20 吗？
    """,
    answer("**第 6 题**：基本不会（我们跑过：3 个 seed 的驶出率 @state_bc_off@）。真实状态是低维的，专家是线性的，网络从 150 个样本里就能把\"前馈 + 反馈增益\"学对，外推到偏离状态也是对的，"
           "闭环稳定，偏差被拉回来——复合误差需要\"学生在偏离状态上的反应没被训练过\"。"
           "\n\n**第 7 题**：加扰动远比加示范划算（见第 6 节的热力表）：扰动让数据里出现了\"偏了、专家往回打\"的样本，加示范只是在同一片区域里重复。"
           "\n\n**第 8 题**：β = 0 时，前几轮的学生还很差，常常开到一半就出车道，收集到的样本变少（我们跑过 3 个 seed、4 轮：有一个 seed 第 2 轮只开了十几步；4 轮后驶出率平均约 20%，而 β 混合版 3 个 seed 都已降到 0）。β 混合让专家先把车带到偏离不太严重的状态，学生不会一下子开出去，数据更有用。"
           "\n\n**第 10 题**（我们跑过，3 个 seed）：这份数据覆盖更宽（每个档位至少约 9%）。α = 0 时，3 个 seed 的 Q 估计在 5000 次时是 @lm_q0_5k@，"
           "20000 次时是 @lm_q0@（真实回报 @lm_r0@，驶出率 @lm_off0@）——5000 次时已经发散的那个 seed 一路涨到天文数字、策略驶出车道；"
           "另外两个 seed 在 20 出头徘徊，其中一个还从 45 回落了；可另一个在训练末段 Q 又开始往上爬，真实回报随之下滑、开始有道路驶出。"
           "所以覆盖宽一些时发散**不是必然的**，但会不会发散要看运气（也要看你在哪一步停下），而且部署前你分不清自己拿到的是哪一种。"
           "α = 0.5 时 Q 估计从 @lm_q5_5k@ 慢慢涨到 @lm_q5@，超过了上限 20，真实回报却稳定在 @lm_r5@——数据里常见的动作被抬高（见练习 5），"
           "CQL 保住了策略，但它的 Q 值依然不能直接当成\"策略有多好\"的证据。",
           summary="第 6、7、8、10 题提示"),
    """
    ### 练习三：思考题

    **11.** 第 3 步说\"如果学到的策略构成稳定闭环，误差不会复合\"。请用 classic-pnc 第 45 课鲁棒控制的语言（增益裕度、扇区条件）描述：
    学生策略和专家策略相差多少时，闭环仍然稳定？这对\"模仿学习需要多少数据\"有什么启发？

    **12.** 自动驾驶公司有海量人类驾驶日志，但几乎没有\"驶出车道\"的样本。有人提议：在仿真里让 BC 策略开，出问题时用 MPC 接管，把接管数据加回训练集。
    这和 DAgger 有什么异同？MPC 当专家有什么好处和风险？

    **13.** 离线 RL 声称能\"学得比数据更好\"，CQL 又要求策略\"别离数据太远\"。这两个要求矛盾吗？实验三的三份数据集分别说明了什么？
    """,
    answer("**第 11 题**：开放问题。若专家闭环有一定增益裕度，学生策略在相关状态区域内与专家的偏差（看作一个有界扰动/扇区内的非线性）足够小时，闭环仍稳定；"
           "所以模仿学习需要的不是\"处处精确\"，而是\"在闭环可能到达的区域内足够接近专家\"。数据覆盖要包含这个区域的边界（偏离状态），这正是扰动示范和 DAgger 做的事。"
           "\n\n**第 12 题**：这就是 HG-DAgger 的思路：学生开，专家只在必要时接管并给出标签。区别是标签只在接管片段上有，而不是每个状态都有。"
           "MPC 当专家的好处是随时可问、满足约束、可复现；风险是学生学到的上限就是 MPC，而且 MPC 的模型误差和代价函数偏好也会被一并模仿。"
           "\n\n**第 13 题**：不矛盾。\"更好\"指的是在数据覆盖的范围内重新组合（把不同轨迹里好的片段拼起来，即 stitching），而不是去做数据里从没有的动作。"
           "随机数据覆盖宽，离线 RL 能学得远好于行为策略；专家数据覆盖窄，保守是必须的，最多学到和专家差不多；α 决定了\"在覆盖范围内探索多远\"。",
           summary="第 11、12、13 题提示"),
    """
    ### 延伸阅读

    - D. A. Pomerleau, *ALVINN: An Autonomous Land Vehicle in a Neural Network*, NeurIPS 1989.（最早的端到端行为克隆驾驶，已经用合成偏离图像解决复合误差）
    - S. Ross, J. A. Bagnell, *Efficient Reductions for Imitation Learning*, AISTATS 2010.（$T^2\\varepsilon$ 界）
    - S. Ross, G. Gordon, J. A. Bagnell, *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning*, AISTATS 2011.（DAgger）
    - M. Laskey et al., *DART: Noise Injection for Robust Imitation Learning*, CoRL 2017.
    - M. Kelly et al., *HG-DAgger: Interactive Imitation Learning with Human Experts*, ICRA 2019.
    - M. Bojarski et al., *End to End Learning for Self-Driving Cars*, arXiv 2016.（PilotNet，侧向相机数据增强）
    - M. Bansal, A. Krizhevsky, A. Ogale, *ChauffeurNet: Learning to Drive by Imitating the Best and Synthesizing the Worst*, RSS 2019.
    - F. Codevilla et al., *Exploring the Limitations of Behavior Cloning for Autonomous Driving*, ICCV 2019.（inertia / copycat 问题）
    - S. Levine, A. Kumar, G. Tucker, J. Fu, *Offline Reinforcement Learning: Tutorial, Review, and Perspectives on Open Problems*, arXiv 2020.
    - S. Fujimoto, D. Meger, D. Precup, *Off-Policy Deep Reinforcement Learning without Exploration*, ICML 2019.（BCQ，外推误差）
    - A. Kumar, A. Zhou, G. Tucker, S. Levine, *Conservative Q-Learning for Offline Reinforcement Learning*, NeurIPS 2020.（CQL，式 (8)～(12)）
    - I. Kostrikov, A. Nair, S. Levine, *Offline Reinforcement Learning with Implicit Q-Learning*, ICLR 2022.（IQL）
    - H. Caesar et al., *nuPlan: A closed-loop ML-based planning benchmark for autonomous vehicles*, 2021.（开环 vs 闭环评估）
    """,
)

if __name__ == "__main__":
    out = page.write()
    print(f"写出 {out}，总用时 {time.time() - T0:.1f} s")
