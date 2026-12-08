"""14 SAC 最大熵强化学习 → 生成 index.html。

运行：  make page LESSON=14_sac
   或： env PYTHONPATH= ~/miniconda3/envs/rl-course/bin/python lessons/14_sac/build_page.py
输出：  lessons/14_sac/index.html
页面上的数字全部来自 experiments.py / figures.py 的计算（缓存在 course/.cache/14_sac/）。
冷启动（无缓存）75 个训练任务，4 进程并行；有缓存时 1 分钟内重建。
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

T0 = time.time()
E.run_all()                       # 先并行训练 / 读缓存（fork 前父进程不做 torch 训练）
print(f"[14_sac] 训练/读缓存用时 {time.time() - T0:.1f} s")

# ---------------------------------------------------------------------------
# 页面里用到的数字
# ---------------------------------------------------------------------------
GT = F.grid_table()
CMP = F.compare_summary()
FAIL = F.failure_summary()
ROB = F.robustness_data()
LQR = F.lqr_return()
SVI = F.soft_vi_data()
SC = F.scale_summary()
_good, _bad, _, _ = F.failure_data()
_BAD_ALPHA = F._stack(_bad, "alpha").mean(axis=0)
_GOOD_ALPHA = F._stack(_good, "alpha").mean(axis=0)
_DEF_RUNS = F.grid_summary(E.DEFAULT_ALPHA, E.DEFAULT_LR)["runs"]
_ALPHA_MEAN_DEF = F._stack(_DEF_RUNS, "alpha").mean(axis=0)
_ENT_MEAN_DEF = F._stack(_DEF_RUNS, "entropy").mean(axis=0)
A_DEF, LR_DEF = E.DEFAULT_ALPHA, E.DEFAULT_LR
A_LBL = [o[0] for o in E.ALPHA_OPTS]


def f0(x):
    return f"{x:,.0f}"


def f1(x):
    return f"{x:.1f}"


def f2(x):
    return f"{x:.2f}"


def f3(x):
    return f"{x:.3f}"


def g(k, lr=LR_DEF):
    return GT[(k, lr)]


# 单步两动作的数值例：Q = [1, 0.8]，α = 0.1
q2 = np.array([1.0, 0.8])
pi2 = np.exp(q2 / 0.1) / np.exp(q2 / 0.1).sum()
v2 = 0.1 * np.log(np.exp(q2 / 0.1).sum())
h2 = -(pi2 * np.log(pi2)).sum()
# 软 TD 目标数值例（与第 08 课练习同一组数）：r = −1，γ = 0.9，Q(s′,·) = [4, 6]，α = 0.5
vsoft_ex = 0.5 * np.log(np.exp(4 / 0.5) + np.exp(6 / 0.5))
# 自动 α 的目标熵对应的高斯 σ
sig_h = {h: math.exp(h) / math.sqrt(2 * math.pi * math.e) for h in (-2.0, -1.0, 0.0)}
# 鲁棒性
rp, rl = ROB["Pendulum-v1"], ROB["LaneKeep"]
im = {m: i for i, m in enumerate(F.PEND_MASS)}
iv = {v: i for i, v in enumerate(F.LANE_SPEED)}

V = {
    # 单步例子
    "pi2a": f3(pi2[0]), "pi2b": f3(pi2[1]), "v2": f"{v2:.4f}", "h2": f3(h2), "eq2": f3(pi2 @ q2),
    "ah2": f"{0.1 * h2:.4f}",
    "vsoft_ex": f"{vsoft_ex:.4f}", "ysoft_ex": f"{-1 + 0.9 * vsoft_ex:.3f}",
    "sig_h1": f"{sig_h[-1.0]:.3f}", "sig_h2": f"{sig_h[-2.0]:.3f}", "sig_h0": f"{sig_h[0.0]:.3f}",
    "ent_sig01": f2(0.5 * math.log(2 * math.pi * math.e * 0.01)),
    # 玩具
    "toy_pl_01": f"{F.toy_stats(0.1)['p_left'] * 100:.0f}", "toy_pl_1": f"{F.toy_stats(1.0)['p_left'] * 100:.0f}",
    "toy_pl_003": f"{F.toy_stats(0.03)['p_left'] * 100:.1f}",
    # 软值迭代
    "svi_hard": f2(SVI["V_hard"]), "svi_small": f2(SVI["V"][0]), "svi_h0": f3(SVI["H"][0]),
    "ln2": f3(math.log(2)), "ln4": f3(math.log(4)),
    # 主实验（Pendulum 网格）
    "g_steps": f"{E.GRID_STEPS:,}", "nseeds": f"{len(E.SEEDS)}",
    "def_final": f0(g(A_DEF)["final"]), "def_reach": g(A_DEF)["reach"], "def_alpha": f"{g(A_DEF)['alpha']:.3f}",
    "def_ent": f2(g(A_DEF)["entropy"]),
    "hm2_final": f0(g(A_LBL[0])["final"]), "hm2_ent": f2(g(A_LBL[0])["entropy"]),
    "hm2_alpha": f"{g(A_LBL[0])['alpha']:.3f}", "hm2_reach": g(A_LBL[0])["reach"],
    "h0_final": f0(g(A_LBL[2])["final"]), "h0_ent": f2(g(A_LBL[2])["entropy"]), "h0_alpha": f"{g(A_LBL[2])['alpha']:.3f}",
    "h0_reach": g(A_LBL[2])["reach"],
    "fx005_final": f0(g(A_LBL[3])["final"]), "fx005_ent": f2(g(A_LBL[3])["entropy"]), "fx005_reach": g(A_LBL[3])["reach"],
    "fx1_final": f0(g(A_LBL[4])["final"]), "fx1_ent": f2(g(A_LBL[4])["entropy"]),
    "lr_lo_final": f0(g(A_DEF, 3e-4)["final"]), "lr_lo_reach": g(A_DEF, 3e-4)["reach"],
    "lr_hi_final": f0(g(A_DEF, 3e-3)["final"]), "lr_hi_reach": g(A_DEF, 3e-3)["reach"],
    "fx1_lo_final": f0(g(A_LBL[4], 3e-4)["final"]), "fx1_hi_final": f0(g(A_LBL[4], 3e-3)["final"]),
    # 对比
    "p_sac": CMP["Pendulum-v1"]["SAC"]["reach"], "p_td3": CMP["Pendulum-v1"]["TD3"]["reach"],
    "p_ppo": CMP["Pendulum-v1"]["PPO"]["reach"],
    "l_sac": CMP["LaneKeep"]["SAC"]["reach"], "l_td3": CMP["LaneKeep"]["TD3"]["reach"],
    "l_ppo": CMP["LaneKeep"]["PPO"]["reach"],
    "p_sac_f": f0(CMP["Pendulum-v1"]["SAC"]["final"]), "p_td3_f": f0(CMP["Pendulum-v1"]["TD3"]["final"]),
    "p_ppo_f": f0(CMP["Pendulum-v1"]["PPO"]["final"]),
    "l_sac_f": f1(CMP["LaneKeep"]["SAC"]["final"]), "l_td3_f": f1(CMP["LaneKeep"]["TD3"]["final"]),
    "l_ppo_f": f1(CMP["LaneKeep"]["PPO"]["final"]),
    "p_sac_s": f0(CMP["Pendulum-v1"]["SAC"]["secs"]), "p_td3_s": f0(CMP["Pendulum-v1"]["TD3"]["secs"]),
    "p_ppo_s": f0(CMP["Pendulum-v1"]["PPO"]["secs"]),
    "l_sac_s": f0(CMP["LaneKeep"]["SAC"]["secs"]), "l_td3_s": f0(CMP["LaneKeep"]["TD3"]["secs"]),
    "l_ppo_s": f0(CMP["LaneKeep"]["PPO"]["secs"]),
    "p_steps": f"{E.CMP_STEPS['Pendulum-v1']:,}", "l_steps": f"{E.CMP_STEPS['LaneKeep']:,}",
    "p_ppo_steps": f"{E.PPO_STEPS['Pendulum-v1']:,}", "l_ppo_steps": f"{E.PPO_STEPS['LaneKeep']:,}",
    "lqr": f1(LQR),
    "p_alpha_end": f"{np.mean([r['alpha'][-1] for r in F.compare_runs('Pendulum-v1')['SAC']]):.3f}",
    "l_alpha_end": f"{np.mean([r['alpha'][-1] for r in F.compare_runs('LaneKeep')['SAC']]):.3f}",
    # 反面教材
    "good_ret": f1(FAIL["good_ret"]), "bad_ret": f1(FAIL["bad_ret"]),
    "good_sat": f"{FAIL['good_sat'] * 100:.0f}", "bad_sat": f"{FAIL['bad_sat'] * 100:.0f}",
    "good_ent": f2(FAIL["good_ent"]), "bad_ent": f2(FAIL["bad_ent"]),
    "bad_alpha0": f"{_BAD_ALPHA[0]:.3f}", "bad_alpha1": f"{_BAD_ALPHA[-1]:.3f}", "good_alpha1": f"{_GOOD_ALPHA[-1]:.3f}",
    "ppo_ok": f1(FAIL["ppo_ok"]), "ppo_bad": f1(FAIL["ppo_bad"]), "ppo_bad_peak": f1(FAIL["ppo_bad_peak"]),
    "ppo_bad_peak_step": f0(FAIL["ppo_bad_peak_step"]),
    "ppo_mclip_peak": f"{FAIL['ppo_bad_mclip_peak'] * 100:.0f}", "ppo_mclip_end": f"{FAIL['ppo_bad_mclip_end'] * 100:.0f}",
    "ppo_clip0": f"{FAIL['ppo_bad_clip0'] * 100:.0f}", "ppo_clip_end": f"{FAIL['ppo_bad_clip_end'] * 100:.0f}",
    "ppo_ok_mclip_end": f"{FAIL['ppo_ok_mclip_end'] * 100:.0f}", "ppo_ok_clip_end": f"{FAIL['ppo_ok_clip_end'] * 100:.0f}",
    # 鲁棒性
    "rp_sac_1": f0(rp["SAC"][:, im[1.0]].mean()), "rp_td3_1": f0(rp["TD3"][:, im[1.0]].mean()),
    "rp_sac_16": f0(rp["SAC"][:, im[1.6]].mean()), "rp_td3_16": f0(rp["TD3"][:, im[1.6]].mean()),
    "rp_sac_14": f0(rp["SAC"][:, im[1.4]].mean()), "rp_td3_14": f0(rp["TD3"][:, im[1.4]].mean()),
    "rl_sac_15": f1(rl["SAC"][:, iv[15.0]].mean()), "rl_td3_15": f1(rl["TD3"][:, iv[15.0]].mean()),
    "rl_sac_30": f1(rl["SAC"][:, iv[30.0]].mean()), "rl_td3_30": f1(rl["TD3"][:, iv[30.0]].mean()),
    "rl_lqr_30": f1(rl["LQR"][0, iv[30.0]]), "rl_lqr_15": f1(rl["LQR"][0, iv[15.0]]),
    "rl_sac_25": f1(rl["SAC"][:, iv[25.0]].mean()), "rl_td3_25": f1(rl["TD3"][:, iv[25.0]].mean()),
    "rl_lqr_25": f1(rl["LQR"][0, iv[25.0]]),
    "rp_sac_16_min": f0(rp["SAC"][:, im[1.6]].min()), "rp_td3_16_min": f0(rp["TD3"][:, im[1.6]].min()),
    "rl_sac_min": f1(rl["SAC"].min()), "rl_td3_30_min": f1(rl["TD3"][:, iv[30.0]].min()),
    # 奖励尺度（车道保持上的固定 α）
    "sc_auto": f1(SC["auto"]), "sc_02": f1(SC[0.2]), "sc_1": f1(SC[1.0]),
    "sc_auto_ent": f2(SC["auto_ent"]), "sc_02_ent": f2(SC["0.2_ent"]), "sc_1_ent": f2(SC["1.0_ent"]),
    # tanh 修正图的默认参数
    "tanh_naive": f2(F.tanh_integrals(0.5, 1.0)[1]), "tanh_good": f3(F.tanh_integrals(0.5, 1.0)[0]),
    "tanh_u1": f3(math.tanh(1.0)), "tanh_j1": f3(1 - math.tanh(1.0) ** 2), "tanh_c1": f3(-math.log(1 - math.tanh(1.0) ** 2)),
}
# 由数字派生的比较
V["fx1_reach"] = g(A_LBL[4])["reach"]
V["def_alpha_min"] = f"{_ALPHA_MEAN_DEF.min():.3f}"
V["def_ent_min"] = f2(_ENT_MEAN_DEF.min())
V["p_speedup"] = f1(np.nanmean(CMP["Pendulum-v1"]["TD3"]["reach_vals"]) / np.nanmean(CMP["Pendulum-v1"]["SAC"]["reach_vals"]))
V["l_speedup"] = f1(np.nanmean(CMP["LaneKeep"]["TD3"]["reach_vals"]) / np.nanmean(CMP["LaneKeep"]["SAC"]["reach_vals"]))
V["p_ppo_ratio"] = f0(np.nanmean(CMP["Pendulum-v1"]["PPO"]["reach_vals"]) / np.nanmean(CMP["Pendulum-v1"]["SAC"]["reach_vals"]))
# 第 6 题答案：学习率 1e-3 下三个目标熵的最终熵与目标的最大偏差
V["ent_gap_max"] = f2(max(abs(g(A_LBL[i])["entropy"] - h) for i, h in ((0, -2.0), (1, -1.0), (2, 0.0))))
# 反面教材 1：不修正时 "熵" = −E[log N(u)] = log σ + ½log(2πe)，倒推出 log σ（对照上限 LOG_STD_MAX = 2）
V["bad_logstd"] = f2(FAIL["bad_ent"] - 0.5 * math.log(2 * math.pi * math.e))
V["l_ppo_ratio"] = f0(np.nanmean(CMP["LaneKeep"]["PPO"]["reach_vals"]) / np.nanmean(CMP["LaneKeep"]["SAC"]["reach_vals"]))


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


def math_tip(title, body):
    return pp.Callout("math", f"数学小贴士：{title}", T(body))


page = pp.LessonPage(
    "14_sac",
    lead="TD3 学的是一个确定性策略，探索全靠外面加的噪声。SAC 换了一个目标：在拿高分的同时，"
         "让策略**尽可能保持随机**。这一个改动带来了软价值、软贝尔曼方程和一套漂亮的推导；"
         "再加上双 Q、重参数化、tanh 修正和自动温度四个工程部件，就是今天连续控制里最常用的基线之一。",
    prerequisites=[("13 连续控制：DDPG 与 TD3", "13_ddpg_td3"), ("10 策略梯度 REINFORCE", "10_reinforce"),
                   ("02 MDP 与贝尔曼方程", "02_mdp"), "会读 PyTorch 的 MLP；概率密度、期望、对数"],
    roadmap_note="阶段 3「策略方法」的最后一课，也是 Actor-Critic 一列的终点：13 课的 TD3 解决了连续动作的"
                 "过估计，这一课把\"探索\"写进目标函数。第 15 课开始进入基于模型的方法。",
    reading_minutes=70,
)

# ===========================================================================
# 1 地图定位
# ===========================================================================
page.section(
    "map",
    """
    **本课要回答的问题**：为什么要在奖励之外再奖励"随机性"？加了熵以后，价值函数和贝尔曼方程变成什么样？
    SAC 怎样把这套理论变成能在连续动作上跑的算法（双 Q、重参数化、tanh 压缩的对数概率修正、自动温度 α）？
    和 TD3、PPO 比，它的样本效率到底怎么样，代价是什么？
    """,
    pp.Cards([
        ("学完这一课，你能", "- 说清最大熵目标 $\\mathbb{E}[\\sum_t \\gamma^t (r_t + \\alpha\\mathcal{H})]$ 的含义，以及\"保持随机\"带来的探索与鲁棒性\n"
                          "- 一步一步推出玻尔兹曼策略 $\\pi \\propto e^{Q/\\alpha}$、软价值 $V = \\alpha\\log\\int e^{Q/\\alpha}$ 和软贝尔曼方程\n"
                          "- 写出 SAC 的三个损失（评论家、演员、温度），并解释重参数化与 tanh 修正各自解决什么问题\n"
                          "- 读懂温度 α、目标熵、学习率的敏感性曲线，认出\"忘了 tanh 修正\"\"噪声太大学成 bang-bang\"这类失败\n"
                          "- 评审 easyRL 仓库 `algorithms/sac` 的实现，指出能改进的地方"),
        ("本课代码", "- `rlcourse/algos/sac.py`：玻尔兹曼玩具、表格软值迭代、`squashed_sample`（重参数化 + tanh 修正）、"
                   "`soft_td_target`、`actor_loss_fn`、`alpha_loss_fn`、`SACAgent`、`train_sac`\n"
                   "- `rlcourse/algos/sac_baselines.py`：同一套评估协议下的精简 TD3 / PPO（只用于对比）\n"
                   "- 复用：第 13 课的车道保持环境 `ddpg_td3_env.py`、`rlcourse/common` 的回放、MLP、缓存与并行\n"
                   "- `lessons/14_sac/experiments.py`、`figures.py`：全部实验与交互图；`test_sac.py`：17 个测试"
                   "（软贝尔曼残差、tanh 密度、重参数化无偏、学到理论最优策略……）"),
    ]),
    """
    阅读建议：第 2 节只讲直觉，配一个"左绕还是右绕"的小玩具。第 3 节分三块：**最大熵的理论**（第 1～8 步：单步玻尔兹曼策略、软贝尔曼方程）、
    **把理论变成算法**（演员损失、重参数化、tanh 修正）、**自动温度**。数学最密的是 tanh 修正和自动温度两段，第一遍可以先看结论和数值例子。
    第 5 节的第一张交互图（温度 × 学习率）是本课的核心实验。
    """,
)

# ===========================================================================
# 2 直觉
# ===========================================================================
page.section(
    "intuition",
    T("""
    ### 左绕还是右绕？

    设想你在一条宽马路上开车，正前方停着一辆故障车。从左边绕、从右边绕都行，左边车道稍宽一点，所以左绕"稍微好一点"。

    一个只追求最高分的司机（也就是到目前为止我们学过的所有 RL 算法）会学到：**永远左绕**。
    这在训练环境里没有问题。可是有一天，左边恰好来了一辆电动车，他会怎样？他从来没认真练过右绕，
    右绕这条路在他的价值函数里可能估得一塌糊涂。

    一个老司机的做法不一样：左绕、右绕他都练过，平时多数时候左绕，偶尔也右绕，**两种都保持"会"的状态**。
    这就是最大熵强化学习（maximum entropy RL）想要的策略：**在拿到高回报的前提下，尽可能地保持随机**。
    """),
    pp.Callout("tip", "一句话直觉", "SAC 的目标 = 回报 + α × 策略的\"随机程度\"（熵）。温度 α 越大，越舍得为了\"保留选择余地\"牺牲一点回报。"),
    T("""
    "保持随机"带来两个好处：

    - **探索是目标的一部分**。TD3 的探索靠外加的高斯噪声，噪声多大要人来定，而且整个状态空间一个样。
      SAC 的策略自己学"在这个状态下该多随机"：有把握的地方收紧，没把握的地方放开。
    - **鲁棒**。保留了多个"差不多好"的选项，环境稍有变化时，备选动作的价值也是学过的，不会一下子崩掉。

    下面这张图把"左绕还是右绕"做成了一个只有一步的玩具：横轴是归一化的方向盘转角 $a$（负数向左），
    左边的峰（$Q=1.0$）比右边的峰（$Q=0.8$）稍高。最大熵策略是 $\\pi(a) \\propto \\exp(Q(a)/\\alpha)$（第 3 节会推出来）。
    """),
    pp.Figure(F.fig_boltzmann(), wide=True,
              caption="一维绕障玩具：左图是动作价值 Q(a) 和软价值 V（虚线），右图是对应的最大熵策略。数值在 401 个格点上计算。"),
    try_it("""
    把温度 α 从 0.01 慢慢拖到 3。α = 0.03 时几乎只向左（向左概率 @toy_pl_003@%），和"只追求最高分"的策略差不多；
    α = 0.1 时右边的峰长了出来（向左 @toy_pl_01@%）；α = 1 时左右几乎各一半（向左 @toy_pl_1@%），
    连正前方"撞障碍"的方向也有了不小的概率——温度太高，随机性压过了回报。
    再看指标栏：$\\mathbb{E}_\\pi[Q] + \\alpha H$ 总是正好等于软价值 $V$，这是第 3 节第 4 步要证明的结论。
    你可能注意到 α 在 0.01～0.3 时虚线 $V$ 比最高的 $Q = 1$ 还低。原因有两个：$\\mathbb{E}_\\pi[Q]$ 本身小于 1（概率摊到了峰旁边 $Q$ 较低的地方）；
    连续动作的熵用概率密度计算，可以是负数（α ≤ 0.1 时指标栏里 $H < 0$），这时"熵奖励"$\\alpha H$ 其实是扣分。第 3 节的数学小贴士会解释负熵。
    """),
    pp.Cards([
        ("它在估计什么", "**软 Q 值** $Q^\\pi_{\\text{soft}}(s,a)$：把以后每一步的熵奖励也算进回报的 Q 值；"
                     "两个评论家 $Q_{\\phi_1}, Q_{\\phi_2}$ 估计它，取小的那个。另外学一个随机策略 $\\pi_\\theta(a|s)$（压缩高斯）和温度 $\\alpha$。"),
        ("用什么目标更新", "评论家：**软 TD 目标** $y = r + \\gamma\\,[\\min_i Q_{\\phi_i'}(s',a') - \\alpha\\log\\pi(a'|s')]$，$a'\\sim\\pi(\\cdot|s')$。"
                       "演员：最小化 $\\mathbb{E}[\\alpha\\log\\pi(a|s) - Q(s,a)]$。温度：让策略熵追踪目标熵 $\\bar{\\mathcal H}$。"),
        ("和 TD3 比", "同样是离策略 + 回放 + 双 Q + 软更新的目标网络。不同点：策略是随机的、探索不靠外加噪声、"
                    "目标里多了熵、没有目标演员和延迟更新。"),
        ("适用场景", "连续动作、仿真数据比较贵（需要样本效率）、不想花太多精力调探索噪声。"
                  "需要严格确定、可解释的控制律时，经典 LQR / MPC 仍是首选（见 classic-pnc 第 14、17 课）。"),
    ]),
)

# ===========================================================================
# 3 原理
# ===========================================================================
page.section(
    "theory",
    T("""
    ### 熵：衡量"有多随机"

    策略 $\\pi(\\cdot|s)$ 在状态 $s$ 的**熵**（entropy）定义为

    $$ \\mathcal{H}\\bigl(\\pi(\\cdot|s)\\bigr) = -\\,\\mathbb{E}_{a\\sim\\pi(\\cdot|s)}\\bigl[\\log \\pi(a|s)\\bigr]. \\tag{1} $$

    读法："动作的对数概率取负，再求平均"。概率越分散，每个动作的概率越小，$-\\log\\pi$ 越大，熵越大。几个数：

    | 分布 | 熵（单位 nat，自然对数） |
    |---|---|
    | 确定性地选一个动作 | $0$ |
    | 4 个动作均匀随机 | $\\log 4 = @ln4@$ |
    | 两个动作各 50% | $\\log 2 = @ln2@$ |
    | 一维高斯 $\\mathcal N(\\mu, \\sigma^2)$ | $\\tfrac12\\log(2\\pi e\\sigma^2)$，$\\sigma = 0.1$ 时为 $@ent_sig01@$ |
    """),
    math_tip("连续分布的熵可以是负数", """
    离散分布的熵 $\\ge 0$。连续分布用概率**密度**算熵（叫微分熵），密度可以大于 1，于是 $-\\log\\pi$ 可以是负数：
    $\\sigma = 0.1$ 的高斯的熵是 @ent_sig01@。所以后面看到"目标熵 $=-1$"不要奇怪，它只表示"相当窄的分布"。
    熵的数值只有相对意义：越大越分散。
    """),
    T("""
    ### 最大熵目标

    普通 RL 最大化期望回报 $\\mathbb{E}\\bigl[\\sum_t \\gamma^t r_t\\bigr]$。最大熵 RL 在每一步的奖励上加一项"熵奖励"：

    $$ J(\\pi) = \\mathbb{E}_{\\pi}\\Bigl[\\sum_{t=0}^{\\infty} \\gamma^t \\bigl( r(s_t,a_t) + \\alpha\\, \\mathcal{H}(\\pi(\\cdot|s_t)) \\bigr)\\Bigr]. \\tag{2} $$

    温度 $\\alpha > 0$ 是"汇率"：1 nat 的熵值多少奖励。$\\alpha \\to 0$ 就回到普通 RL。
    （注意：这里的 $\\alpha$ 是温度，和第 01–07 课（表格方法与线性函数逼近）里的步长 $\\alpha$ 不是一回事；SAC 的学习率在代码里另记作 `lr`。）
    注意熵奖励不仅在当前一步拿，**以后每一步也拿**，所以策略会主动去"以后还能保持随机"的状态（例如不把车逼到只剩一条路可走的地方）。

    ### 单步问题：最优策略是玻尔兹曼分布

    先看只有一步的情形（第 2 节的玩具）：已知每个动作的价值 $Q(a)$，选一个策略 $\\pi(a)$ 最大化

    $$ \\max_\\pi \\; \\int \\pi(a)\\,Q(a)\\,da \\;-\\; \\alpha\\int \\pi(a)\\log\\pi(a)\\,da, \\qquad \\text{约束 } \\int\\pi(a)\\,da = 1 . \\tag{3} $$

    **第 1 步**，用拉格朗日乘子 $\\lambda$ 把约束写进目标：
    $\\mathcal L = \\int \\pi Q\\,da - \\alpha\\int\\pi\\log\\pi\\,da + \\lambda\\bigl(\\int\\pi\\,da - 1\\bigr)$。

    **第 2 步**，对每个 $a$ 处的 $\\pi(a)$ 求导并令其为 0（$\\pi\\log\\pi$ 的导数是 $\\log\\pi + 1$）：
    $Q(a) - \\alpha\\bigl(\\log\\pi(a) + 1\\bigr) + \\lambda = 0$。

    **第 3 步**，解出 $\\log\\pi(a) = Q(a)/\\alpha + (\\lambda/\\alpha - 1)$，也就是 $\\pi(a) \\propto \\exp\\bigl(Q(a)/\\alpha\\bigr)$。
    常数由"概率积分为 1"决定，记

    $$ V = \\alpha \\log \\int \\exp\\bigl(Q(a)/\\alpha\\bigr)\\,da, \\qquad \\pi^*(a) = \\exp\\Bigl(\\frac{Q(a) - V}{\\alpha}\\Bigr). \\tag{4} $$

    这就是**玻尔兹曼分布**（Boltzmann distribution）：价值高的动作概率大，但价值低的动作也有概率，温度决定"有多偏心"。

    **第 4 步**，把 $\\pi^*$ 代回目标：$\\log\\pi^* = (Q - V)/\\alpha$，所以
    $\\mathbb{E}_{\\pi^*}[Q] + \\alpha\\mathcal H = \\mathbb{E}_{\\pi^*}[Q] - \\mathbb{E}_{\\pi^*}[Q - V] = V$。
    **最优的"回报 + 熵"正好等于 $V$**，所以把它叫**软价值**（soft value）。

    算一个数：两个动作 $Q = [1.0,\\ 0.8]$，$\\alpha = 0.1$。$\\pi^* = \\text{softmax}([10,\\ 8]) = [@pi2a@,\\ @pi2b@]$；
    $\\mathbb{E}[Q] = @eq2@$，熵 $= @h2@$，$\\alpha\\mathcal{H} = @ah2@$，两者相加 $= @v2@$；
    而 $V = 0.1\\log(e^{10} + e^{8}) = @v2@$，一模一样。
    """),
    math_tip("拉格朗日乘子", """
    "在约束 $g(x)=0$ 下最大化 $f(x)$"，可以改成"对 $f(x) + \\lambda g(x)$ 求驻点"。直觉：最优点处目标的梯度必须和约束面垂直，
    否则沿约束面挪一点还能更好。这和 classic-pnc 第 16 课讲 QP 的 KKT 条件是同一个工具。
    """),
    T("""
    两个极限帮助理解式 (4)：

    - $\\alpha \\to 0$：$\\exp(Q/\\alpha)$ 被最大的 $Q$ 完全主导，$\\pi^*$ 变成贪心策略，$V \\to \\max_a Q(a)$。**"软最大"变回"硬最大"**。
    - $\\alpha \\to \\infty$：$Q/\\alpha \\to 0$，$\\pi^*$ 变成均匀分布，回报不再重要。

    $V = \\alpha\\log\\int e^{Q/\\alpha}$ 也因此叫 **log-sum-exp** 或"软最大值"（soft-max）。

    ### 多步问题：软价值与软贝尔曼方程

    回到 MDP。给定策略 $\\pi$，定义**软状态价值**：从 $s$ 出发，把每一步的奖励和熵奖励都算上（熵写成 $-\\alpha\\log\\pi$ 的样本形式）：

    $$ V^\\pi(s) = \\mathbb{E}_\\pi\\Bigl[\\sum_{t=0}^\\infty \\gamma^t \\bigl(r_t - \\alpha\\log\\pi(a_t|s_t)\\bigr) \\Bigm| s_0 = s\\Bigr]. \\tag{5} $$

    **第 5 步**，把 $t=0$ 这一项单独拿出来，剩下的部分从 $s_1$ 开始，正好是 $\\gamma V^\\pi(s_1)$：

    $$ V^\\pi(s) = \\mathbb{E}_{a\\sim\\pi}\\Bigl[\\, r(s,a) - \\alpha\\log\\pi(a|s) + \\gamma\\,\\mathbb{E}_{s'}\\bigl[V^\\pi(s')\\bigr] \\Bigr]. $$

    **第 6 步**，定义**软 Q 值** $Q^\\pi(s,a) = r(s,a) + \\gamma\\,\\mathbb{E}_{s'}[V^\\pi(s')]$（注意：当前这一步的熵**不**算在 $Q$ 里，
    因为动作 $a$ 已经给定了）。代入上式，得到**软贝尔曼方程**（soft Bellman equation）：

    $$ Q^\\pi(s,a) = r(s,a) + \\gamma\\,\\mathbb{E}_{s'}\\bigl[V^\\pi(s')\\bigr], \\qquad V^\\pi(s) = \\mathbb{E}_{a\\sim\\pi}\\bigl[Q^\\pi(s,a) - \\alpha\\log\\pi(a|s)\\bigr]. \\tag{6} $$

    和第 02 课的贝尔曼方程相比，只多了 $-\\alpha\\log\\pi$ 一项。

    **第 7 步**，找最优策略。在每个状态 $s$，选 $\\pi(\\cdot|s)$ 让 $\\mathbb{E}_a[Q(s,a) - \\alpha\\log\\pi(a|s)]$ 最大——
    这正是式 (3) 的单步问题！所以最优策略在每个状态都是玻尔兹曼分布：

    $$ \\pi^*(a|s) = \\exp\\Bigl(\\frac{Q^*(s,a) - V^*(s)}{\\alpha}\\Bigr), \\qquad V^*(s) = \\alpha\\log\\int\\exp\\bigl(Q^*(s,a)/\\alpha\\bigr)\\,da. \\tag{7} $$

    **第 8 步**，把 $V^*$ 代回 $Q^*$ 的式子，得到**软贝尔曼最优方程**：

    $$ Q^*(s,a) = r(s,a) + \\gamma\\,\\mathbb{E}_{s'}\\Bigl[\\alpha\\log\\int\\exp\\bigl(Q^*(s',a')/\\alpha\\bigr)\\,da'\\Bigr]. \\tag{8} $$

    和 Q-learning 的 $r + \\gamma\\max_{a'}Q(s',a')$ 一对照就明白了：**软版本只是把 max 换成了 soft-max**。

    算一个数（和第 08 课练习同一组数）：$r=-1$，$\\gamma=0.9$，下一状态两个动作 $Q = [4,\\ 6]$，$\\alpha = 0.5$。
    软价值 $V(s') = 0.5\\log(e^{8} + e^{12}) = @vsoft_ex@$，软目标 $= -1 + 0.9\\times @vsoft_ex@ = @ysoft_ex@$；
    硬目标是 $-1 + 0.9\\times 6 = 4.4$。两个动作差得越多，软最大越接近硬最大。

    ### 在网格世界上验证

    离散动作时式 (8) 的积分变成求和，可以像第 03 课的值迭代一样反复迭代，称为**软值迭代**（代码 `soft_value_iteration`）。
    下图是 4×4 网格世界（打滑概率 0.1，$\\gamma = 0.9$，每步 −1）起点的软价值和软最优策略的熵：
    """),
    pp.Figure(F.fig_soft_vi(), wide=True,
              caption="表格软值迭代：α 从 0.01 到 1。左：起点软价值（虚线是普通值迭代的 V*）；右：起点处软最优策略的熵（点线是 4 个动作均匀随机的 log 4）。"),
    T("""
    几个可以对上理论的现象：

    - $\\alpha = 0.01$ 时软价值 $@svi_small@$，几乎等于普通值迭代的 $@svi_hard@$（式 (4) 后面讲的 $\\alpha\\to 0$ 极限）。
    - $\\alpha \\to 0$ 时起点的熵不是 0，而是 $@svi_h0@ \\approx \\log 2$：起点向右、向下两条路一样短，
      **软最优策略把概率平分给两个同样好的动作**，而不是像 argmax 那样随便挑一个。这正是第 2 节"老司机两种都会"的数学版本。
    - $\\alpha$ 变大后软价值超过普通价值，因为熵奖励也算进了回报。

    测试 `test_sac.py` 里还检查了：软贝尔曼方程 (6) 的残差小于 $10^{-8}$；按式 (7) 得到的策略再做软策略评估，价值和软值迭代完全一致；
    换成均匀策略、贪心策略或者"一半软最优、一半均匀"的混合策略，软价值在**每个状态**都不更高（软策略改进定理，Haarnoja et al. 2018 引理 2）。
    """),
    T("""
    ### 从理论到算法：用神经网络近似

    连续动作下式 (7) 的积分算不出来，而且 $\\exp(Q/\\alpha)$ 可能是任意形状。SAC 的做法：

    - 策略用一个参数化的分布 $\\pi_\\theta(a|s)$（压缩高斯，下面讲），**在这个分布族里找最接近玻尔兹曼分布的那一个**；
    - 软 Q 值用神经网络 $Q_\\phi(s,a)$ 拟合式 (6)；
    - 两者交替改进（软策略迭代）。

    **第 9 步**，"最接近"用 KL 散度衡量：

    $$ \\min_\\theta\\; D_{\\mathrm{KL}}\\Bigl(\\pi_\\theta(\\cdot|s)\\;\\Big\\|\\;\\frac{\\exp(Q(s,\\cdot)/\\alpha)}{Z(s)}\\Bigr)
       = \\mathbb{E}_{a\\sim\\pi_\\theta}\\Bigl[\\log\\pi_\\theta(a|s) - \\frac{Q(s,a)}{\\alpha} + \\log Z(s)\\Bigr]. $$

    **第 10 步**，$\\log Z(s)$ 与 $\\theta$ 无关，扔掉；两边乘 $\\alpha$，再对回放里的状态求平均，得到**演员损失**：

    $$ J_\\pi(\\theta) = \\mathbb{E}_{s\\sim\\mathcal D}\\,\\mathbb{E}_{a\\sim\\pi_\\theta(\\cdot|s)}\\bigl[\\alpha\\log\\pi_\\theta(a|s) - Q_\\phi(s,a)\\bigr]. \\tag{9} $$

    读法：既要 $Q$ 大（第二项），又要 $\\log\\pi$ 小、也就是熵大（第一项）。

    **第 11 步**，评论家拟合式 (6)：把 $V(s')$ 用一个样本 $a'\\sim\\pi_\\theta(\\cdot|s')$ 来估计，就是**软 TD 目标**

    $$ y = r + \\gamma\\,(1-d)\\Bigl[\\min_{i=1,2} Q_{\\phi_i'}(s',a') - \\alpha\\log\\pi_\\theta(a'|s')\\Bigr], \\qquad a'\\sim\\pi_\\theta(\\cdot|s'), \\tag{10} $$

    评论家最小化 $(Q_{\\phi_i}(s,a) - y)^2$。这里借用了 TD3 的**双 Q 取小**来抑制过估计（第 13 课），$\\phi'$ 是软更新的目标网络，$d$ 只在真正终止时为 1。
    """),
    pp.Callout("warn", "注意：$a'$ 从当前策略采样，不是从回放里取", T("""
    式 (10) 里的 $a'$ 必须**现场**从当前策略 $\\pi_\\theta(\\cdot|s')$ 采样，对数概率也用当前策略算。回放里存的动作是旧策略产生的，
    只用在 $Q_\\phi(s,a)$ 的 $a$ 上。SAC 依然是离策略算法：$(s,a,r,s')$ 可以来自任何旧策略，因为 $Q$ 的定义只要求"在 $s$ 做 $a$"之后按当前策略走。
    """)),
    T("""
    ### 重参数化技巧：让梯度穿过采样

    式 (9) 的期望是对 $a\\sim\\pi_\\theta$ 求的，分布本身依赖 $\\theta$，梯度不能直接移进期望里。有两条路：

    - **对数导数技巧**（第 10 课 REINFORCE）：$\\nabla_\\theta\\mathbb{E}[f(a)] = \\mathbb{E}[f(a)\\nabla_\\theta\\log\\pi_\\theta(a)]$。无偏，但方差大，而且用不上 $Q$ 对动作的梯度。
    - **重参数化**（reparameterization）：把随机性"挪到外面"。先抽一个与 $\\theta$ 无关的噪声 $\\varepsilon\\sim\\mathcal N(0, I)$，
      再用确定性函数生成动作 $a = f_\\theta(\\varepsilon; s) = \\tanh\\bigl(\\mu_\\theta(s) + \\sigma_\\theta(s)\\,\\varepsilon\\bigr)$。

    **第 12 步**，期望改成对 $\\varepsilon$ 求，分布不再依赖 $\\theta$，梯度可以移进去：

    $$ \\nabla_\\theta J_\\pi = \\mathbb{E}_{s,\\varepsilon}\\Bigl[\\nabla_\\theta\\bigl(\\alpha\\log\\pi_\\theta(f_\\theta(\\varepsilon;s)|s) - Q_\\phi(s, f_\\theta(\\varepsilon;s))\\bigr)\\Bigr]. $$

    第二项按链式法则展开是 $\\nabla_a Q_\\phi(s,a)\\cdot\\nabla_\\theta f_\\theta$——和 DDPG/TD3 的确定性策略梯度一样，用的是"Q 对动作的斜率"。
    PyTorch 里只要用 `mu + std * eps` 生成动作，自动求导会替我们做完这些。
    """),
    math_tip("重参数化的一维例子", """
    $a = \\mu + \\sigma\\varepsilon$，求 $\\frac{d}{d\\mu}\\mathbb{E}[(a-c)^2]$。重参数化：$\\mathbb{E}_\\varepsilon\\bigl[\\frac{d}{d\\mu}(\\mu+\\sigma\\varepsilon-c)^2\\bigr]
    = \\mathbb{E}[2(\\mu+\\sigma\\varepsilon-c)] = 2(\\mu-c)$。直接算：$\\mathbb{E}[(a-c)^2] = (\\mu-c)^2 + \\sigma^2$，导数也是 $2(\\mu-c)$。
    $\\mu=0.2$、$c=0.4$ 时两者都是 $-0.4$。测试 `test_reparameterization_gradient_unbiased` 对带 tanh 的情形做了同样的检验：
    2 万个样本的重参数化梯度与数值积分得到的真实梯度之差在 4 倍标准误以内。
    """),
    T("""
    ### tanh 压缩与对数概率修正

    高斯分布的取值是整条实数轴，而方向盘转角、油门都有上下限。SAC 先采样 $u\\sim\\mathcal N(\\mu,\\sigma^2)$，再压缩 $a = \\tanh(u)\\in(-1,1)$，
    最后乘上最大动作。问题来了：式 (9)、(10) 需要的是 **$a$ 的**对数概率 $\\log\\pi(a|s)$，不是 $u$ 的。

    **第 13 步**，概率守恒：$u$ 落在 $[u, u+du]$ 的概率等于 $a$ 落在对应的 $[a, a+da]$ 的概率，即 $\\pi(a)\\,|da| = p_u(u)\\,|du|$。

    **第 14 步**，$\\tanh$ 的导数是 $1 - \\tanh^2 u$，所以 $da = (1-\\tanh^2 u)\\,du$，代入得 $\\pi(a) = p_u(u) / (1-\\tanh^2 u)$。

    **第 15 步**，取对数，动作有多维时各维相加（各维独立）：

    $$ \\log\\pi(a|s) = \\sum_{i}\\Bigl[\\log\\mathcal N(u_i;\\mu_i,\\sigma_i^2) - \\log\\bigl(1 - \\tanh^2 u_i\\bigr)\\Bigr]. \\tag{11} $$

    算一个数：$u = 1$ 时 $a = \\tanh 1 = @tanh_u1@$，$1 - a^2 = @tanh_j1@$，修正项 $-\\log @tanh_j1@ = +@tanh_c1@$ nat。
    $u$ 越靠近饱和区，同样宽的 $du$ 被挤进越窄的 $da$，密度越高，修正越大。

    数值上，$1-\\tanh^2 u$ 在 $|u|$ 大时会变成 0，直接取对数得到 $-\\infty$。代码用等价的稳定写法
    $\\log(1-\\tanh^2 u) = 2\\bigl(\\log 2 - u - \\text{softplus}(-2u)\\bigr)$（`log_one_minus_tanh_sq`）。
    """),
    pp.Figure(F.fig_tanh(), wide=True,
              caption="压缩高斯：灰色直方图是 20 万个样本 tanh(u)；青色实线是式 (11) 的修正后密度，红色虚线是忘了修正、直接把高斯密度当成 a 的密度。密度在端点处截到 4 以内显示。"),
    try_it("""
    默认 μ = 0.5、σ = 1 时，修正后的曲线和直方图严丝合缝，积分是 @tanh_good@；不修正的曲线积分只有 @tanh_naive@，根本不是一个概率分布。
    把 σ 拖到 2.5：大量样本挤到 ±1 附近，直方图在两端翘起，修正后的密度跟着翘起，不修正的那条却在两端趋于 0——
    它会严重**低估**饱和动作的概率、高估它们的熵，演员就会被"骗"去饱和区刷熵。第 6 节会看到这个错误在车道保持上的后果。
    """),
    T("""
    ### 自动调节温度 α

    固定 α 有一个麻烦：熵奖励和环境奖励要在同一个尺度上比较。倒立摆每步奖励在 $[-16, 0]$，车道保持每步在 $(0, 1]$，
    同一个 $\\alpha$ 在两个环境里的分量完全不同；而且训练初期需要多探索、后期需要收敛，最好的 α 也在变。
    Haarnoja 等人（2018b）把问题改写成**带约束的优化**：

    $$ \\max_\\pi\\;\\mathbb{E}\\Bigl[\\sum_t\\gamma^t r_t\\Bigr] \\quad \\text{约束：每个状态的熵 } \\mathbb{E}_{a\\sim\\pi}[-\\log\\pi(a|s)] \\ge \\bar{\\mathcal H}. $$

    $\\bar{\\mathcal H}$ 叫**目标熵**（target entropy），意思是"至少要这么随机"。

    **第 16 步**，用拉格朗日乘子把约束写进目标，乘子记作 $\\alpha\\ge 0$：
    $\\mathcal L(\\pi,\\alpha) = \\mathbb{E}[\\sum_t\\gamma^t r_t] + \\alpha\\bigl(\\mathbb{E}[-\\log\\pi] - \\bar{\\mathcal H}\\bigr)$。

    **第 17 步**，固定 α 时对 π 最大化 $\\mathcal L$，除去常数 $-\\alpha\\bar{\\mathcal H}$，就是温度为 α 的最大熵 RL——原来**温度就是熵约束的拉格朗日乘子**。

    **第 18 步**，对 α 则要最小化 $\\mathcal L$（对偶问题）。$\\partial\\mathcal L/\\partial\\alpha = \\mathbb{E}[-\\log\\pi] - \\bar{\\mathcal H}$：
    熵**高于**目标时导数为正，梯度下降让 α 变小（少奖励熵）；熵**低于**目标时 α 变大。写成损失就是

    $$ J(\\alpha) = \\mathbb{E}_{a\\sim\\pi}\\bigl[-\\alpha\\,(\\log\\pi(a|s) + \\bar{\\mathcal H})\\bigr]. \\tag{12} $$

    实现上通常对 $\\log\\alpha$ 求梯度（保证 $\\alpha>0$，步长对 α 的数量级不敏感），把式 (12) 里的 α 换成 $\\log\\alpha$，方向不变。
    算一个数：目标 $\\bar{\\mathcal H}=-1$，一个批次的平均 $\\log\\pi = 1.5$（熵 $-1.5$，太确定了），括号 $= 0.5 > 0$，
    损失 $= -0.5\\log\\alpha$，梯度 $-0.5$，梯度下降让 $\\log\\alpha$ 增大，α 变大，策略被推得更随机。

    目标熵默认取 $\\bar{\\mathcal H} = -\\dim(\\mathcal A)$（动作维数取负），这是 SAC 论文的经验值。在归一化动作空间里，
    一维动作熵为 $-1$ 大约对应 tanh 前标准差 $\\sigma \\approx @sig_h1@$（$\\bar{\\mathcal H}=-2$ 对应 $@sig_h2@$，$\\bar{\\mathcal H}=0$ 对应 $@sig_h0@$，在动作中心附近估算）。
    测试 `test_auto_alpha_reaches_target_entropy` 在一个一步连续赌博机上验证：训练结束时策略熵确实停在目标熵附近。
    """),
    T("""
    ### SAC 和 TD3 对照

    | | TD3（第 13 课） | SAC（本课） |
    |---|---|---|
    | 策略 | 确定性 $\\mu_\\theta(s)$ | 随机 $\\pi_\\theta(a|s)$：压缩高斯 |
    | 探索 | 外加高斯噪声，σ 人工设定 | 策略自己的随机性，α / 目标熵控制 |
    | 评论家目标 | $r + \\gamma\\min_i Q_i'(s', \\tilde a')$，$\\tilde a'$ = 目标演员 + 截断噪声 | $r + \\gamma[\\min_i Q_i'(s',a') - \\alpha\\log\\pi(a'|s')]$，$a'\\sim$ 当前策略 |
    | 演员目标 | 最大化 $Q_1(s,\\mu(s))$ | 最小化 $\\mathbb{E}[\\alpha\\log\\pi - \\min_i Q_i]$ |
    | 目标网络 | 演员 + 两个评论家 | 只有两个评论家 |
    | 延迟更新 | 演员每 2 步更新一次 | 每步都更新 |
    | 评估 / 部署 | 直接用 $\\mu(s)$ | 用分布中心 $\\tanh(\\mu_\\theta(s))$ |

    TD3 的"目标策略平滑"给目标动作加噪声，让 Q 在动作方向上更平滑；SAC 的 $a'$ 本来就是随机采样的，自动起到类似作用。
    """),
)

# ===========================================================================
# 4 算法与实现
# ===========================================================================
page.section(
    "algorithm",
    pp.Pseudo(
        """
        输入：温度设置（固定 α 或目标熵 H̄）、学习率、γ、τ、批大小 B
        初始化 演员 π_θ，评论家 Q_φ1、Q_φ2，目标网络 φ1' ← φ1，φ2' ← φ2，log α，回放 D
        for t = 1 … T:
            若 t ≤ 预热步数：a ← 均匀随机；否则：a ~ π_θ(·|s)          （行为策略就是随机策略本身）
            执行 a，得到 r、s'、terminated；把 (s, a, r, s', terminated) 存入 D
            若 episode 结束（终止或截断）：重置环境
            若 t > 预热步数：                                                  （每个环境步一次更新）
                从 D 均匀抽 B 条样本
                a' ~ π_θ(·|s')，y ← r + γ(1 − d)[min_i Q_φi'(s', a') − α log π_θ(a'|s')]     式 (10)
                φ_i ← φ_i − η ∇ Σ (Q_φi(s, a) − y)²，i = 1, 2
                ε ~ N(0, I)，ã ← tanh(μ_θ(s) + σ_θ(s) ε)                              重参数化
                θ ← θ − η ∇_θ mean[α log π_θ(ã|s) − min_i Q_φi(s, ã)]                 式 (9)、(11)
                若自动 α：log α ← log α − η ∇ mean[−log α (log π_θ(ã|s) + H̄)]        式 (12)
                φ_i' ← (1 − τ) φ_i' + τ φ_i
        """,
        title="SAC（Haarnoja et al. 2018b，带自动温度）",
    ),
    T("""
    下面按伪代码的顺序看 `rlcourse/algos/sac.py`。第一段是整课最关键的十行：重参数化采样 + tanh 压缩 + 式 (11) 的修正。
    """),
    pp.CodeFile("rlcourse/algos/sac.py", snippet="squash", collapsed=False,
                caption="式 (11)：`log N(u)` 直接用 ε 写出（因为 (u−μ)/σ = ε），再减去 log(1 − tanh²u)。`correction=False` 只给第 6 节的反面教材用。"),
    pp.CodeFile("rlcourse/algos/sac.py", snippet="nets", collapsed=True,
                caption="演员：共享躯干 + 均值头 + log σ 头，log σ 截断在 [−5, 2]；评估用 tanh(μ)。评论家与第 13 课相同。"),
    pp.CodeFile("rlcourse/algos/sac.py", snippet="target", collapsed=False, caption="式 (10)：软 TD 目标。"),
    pp.CodeFile("rlcourse/algos/sac.py", snippet="update", collapsed=False,
                caption="一次更新 = 评论家 → 演员 → 温度 → 目标网络。回放里存真实动作，进网络前除以 max_action 归一化。"),
    pp.Callout("note", "演员损失和温度损失", T("""
    `actor_loss_fn` 就是式 (9) 的样本平均 `(alpha * logp - min(q1, q2)).mean()`；`alpha_loss_fn` 是式 (12) 对 $\\log\\alpha$ 的版本
    `-(log_alpha * (logp.detach() + target_entropy)).mean()`。`logp.detach()` 很重要：温度损失只更新 α，不能把梯度传回演员。
    """)),
    pp.CodeFile("rlcourse/algos/sac.py", snippet="train", collapsed=True,
                caption="训练循环：每个环境步一次梯度更新；只有 terminated 才把目标里的 (1 − d) 置 0，时间截断照常自举；每 500 步做一次确定性评估。"),
    pp.Code(
        """
        from rlcourse.common import set_torch_threads
        from rlcourse.algos.sac import SACConfig, train_sac

        set_torch_threads(1)
        cfg = SACConfig(env_id="Pendulum-v1", total_steps=5000, lr=1e-3)   # 默认：自动 α，目标熵 = -1
        log = train_sac(cfg, seed=0)
        print(log["step"], log["return"].round(0))      # 评估回报：几千步后升到 -200 以上（见第 5 节）
        print(log["alpha"].round(3), log["entropy"].round(2))
        """,
        title="自己跑一下（单线程 CPU，约 1～2 分钟）",
    ),
)

# ===========================================================================
# 5 交互仿真
# ===========================================================================
page.section(
    "simulation",
    T("""
    ### 温度 × 学习率：α 和熵是怎么变的

    环境是 gymnasium 的倒立摆 Pendulum-v1：把一根摆从任意角度甩到竖直向上并稳住，动作是 $[-2, 2]$ 的力矩，
    每步奖励 $-(\\theta^2 + 0.1\\dot\\theta^2 + 0.001u^2)$，一个 episode 200 步。学好的策略回报在 −150 左右，本课把**评估回报首次达到 −200** 记为"学会"。
    每个组合训练 @g_steps@ 步（前 1,000 步随机预热），@nseeds@ 个 seed。
    """),
    pp.Figure(F.fig_alpha_grid(), wide=True,
              caption="Pendulum-v1，3 个 seed：线为均值，带为 3 个 seed 的最小~最大。上：评估回报（确定性策略，5 个固定初始状态）；左下：温度 α（对数轴）；右下：策略熵（归一化动作空间里 −log π 的批平均），虚线为目标熵。α 与熵每 250 步取一次区间平均。"),
    try_it("""
    先看默认设置（自动 α，目标熵 −1，学习率 1e-3）：最后 1,000 步评估回报 @def_final@，首次达到 −200 平均在 @def_reach@ 步。
    右下图里熵从预热后的高位一路下降，一度冲到目标熵下面（最低 @def_ent_min@），然后被拉回来**贴着目标熵的虚线走**（最终 @def_ent@）。
    左下图的 α 正好反着走：熵高于目标时 α 下降（最低 @def_alpha_min@），熵掉到目标以下后 α 又涨回来（最终 @def_alpha@）——
    α 就像一个自动的"油门"，熵高了松一点，熵低了踩一点。

    然后切换"温度设置"：
    目标熵 0（更随机）时熵停在 @h0_ent@，α 一路升到 @h0_alpha@；目标熵 −2（更确定）时熵停在 @hm2_ent@，α 只有 @hm2_alpha@。
    固定 α = 0.05 时没有人管熵，它一路掉到 @fx005_ent@；固定 α = 1 时熵一直偏高（@fx1_ent@）。

    出乎意料的是**回报**：在这个学习率下五种温度设置（依次为目标熵 −2、−1、0，固定 α = 0.05、1）最后都学会了（@hm2_final@、@def_final@、@h0_final@、@fx005_final@、@fx1_final@），
    首次达到 −200 的步数也很接近（@hm2_reach@、@def_reach@、@h0_reach@、@fx005_reach@、@fx1_reach@ 步），
    最大差距只比评估间隔（500 步）多一点，3 个 seed 下分不出明确的快慢。
    原因有两个：评估用的是确定性动作 $\\tanh\\mu$，训练时多随机一点不直接扣分；倒立摆每步奖励在 −16~0 之间，
    α = 1 的熵奖励在它面前不算大。第 6 节会看到，**同样的 α = 1 换到奖励只有 0~1 的车道保持上就会出问题**。

    真正敏感的是学习率：3e-4 时 @g_steps@ 步内一次也没达到 −200（最终 @lr_lo_final@）；3e-3 时 @lr_hi_reach@ 步、@lr_hi_final@。
    本课网络小、训练短，论文默认的 3e-4 在这里明显偏慢。
    """),
    T("""
    ### SAC vs TD3 vs PPO：样本效率

    同一套网络宽度（64×64）、同一套评估协议（确定性策略、固定的 5 个评估 episode），三种算法各 3 个 seed。
    SAC 与 TD3 每个环境步做一次梯度更新；PPO 是同策略算法，4 个并行环境各采 512 步后做 10 轮小批量更新，所以给它多得多的步数。
    车道保持用的是第 13 课的环境（车速 15 m/s，随机弯道，每步奖励 $1/(1+c)$，出车道终止），满分接近 200；黄色点划线是第 13 课的 LQR + 曲率前馈基线（见 classic-pnc 第 14 课），灰色虚线是"学会"的阈值（倒立摆 −200、车道保持 180）。
    """),
    pp.Figure(F.fig_compare(), wide=True,
              caption="样本效率对比，横轴是环境步数（对数轴）。SAC、TD3 的训练长度见正文表格；PPO 训练更久。指标栏是评估回报首次达到阈值的环境步数（3 个 seed 的平均）。"),
    T("""
    | | Pendulum：首次达到 −200 | Pendulum：最终回报 | 车道保持：首次达到 180 | 车道保持：最终回报 | 每次训练耗时（Pendulum / 车道保持） |
    |---|---|---|---|---|---|
    | SAC | @p_sac@ 步 | @p_sac_f@ | @l_sac@ 步 | @l_sac_f@ | @p_sac_s@ s / @l_sac_s@ s |
    | TD3 | @p_td3@ 步 | @p_td3_f@ | @l_td3@ 步 | @l_td3_f@ | @p_td3_s@ s / @l_td3_s@ s |
    | PPO | @p_ppo@ 步 | @p_ppo_f@ | @l_ppo@ 步 | @l_ppo_f@ | @p_ppo_s@ s / @l_ppo_s@ s |

    训练长度：SAC/TD3 在 Pendulum 上 @p_steps@ 步、车道保持 @l_steps@ 步；PPO 分别 @p_ppo_steps@ 步和 @l_ppo_steps@ 步。LQR 基线在车道保持上的回报是 @lqr@。
    "最终回报"是最后两次评估的平均。耗时是单线程 CPU 的墙钟时间（机器同时在跑别的任务，只看相对大小）。

    读法：两个环境里 SAC 都最快，达到阈值所需的步数是 TD3 的 1/@p_speedup@（倒立摆）和 1/@l_speedup@（车道保持）；
    PPO 需要的步数是 SAC 的约 @p_ppo_ratio@ 倍和 @l_ppo_ratio@ 倍。车道保持上 TD3 的最终回报（@l_td3_f@）也低于 SAC（@l_sac_f@），
    SAC 与 LQR 基线（@lqr@）几乎持平。只有 3 个 seed、训练很短，这些倍数只说明量级，不要当成精确结论。
    """),
    pp.Callout("key", "样本效率 ≠ 计算效率", T("""
    离策略的 SAC/TD3 用更少的**环境步数**学会，因为每条经验在回放里被反复使用；但它们每走一步就做一次梯度更新，
    **每一步的计算量**比 PPO 大得多。仿真很便宜、能开几百个并行环境时，PPO 的墙钟时间往往更短（第 12 课）；
    数据贵（实车、慢仿真器、高保真传感器仿真）时，离策略方法的优势才真正体现。
    """)),
    T("""
    ### "保持随机"真的更鲁棒吗？

    把训练好的确定性策略（SAC 用 $\\tanh\\mu_\\theta$，TD3 用 $\\mu_\\theta$）放到训练时没见过的参数下：倒立摆改变摆的质量，
    车道保持改变车速（策略观测里没有车速，所以它不知道车速变了）。每个点是 10 个 episode 的平均，带是 3 个 seed 的范围。
    """),
    pp.Figure(F.fig_robust(), wide=True,
              caption="鲁棒性测试：横轴是被改变的环境参数，训练时的值分别是 m = 1 kg、v = 15 m/s。SAC 与 TD3 各 3 个 seed 的最终演员，LQR 用名义车速 15 m/s 设计。"),
    T("""
    倒立摆：在训练用的 m = 1 kg 上两者差不多（SAC @rp_sac_1@，TD3 @rp_td3_1@）；摆越重差距越大，
    m = 1.4 时 SAC @rp_sac_14@、TD3 @rp_td3_14@，m = 1.6 时 SAC @rp_sac_16@、TD3 @rp_td3_16@（最差的 seed 分别是 @rp_sac_16_min@ 和 @rp_td3_16_min@）。
    车道保持：SAC 在 10~30 m/s 上回报几乎不变（所有 seed、所有车速最低 @rl_sac_min@），TD3 从 15 m/s 的 @rl_td3_15@ 掉到 30 m/s 的 @rl_td3_30@；
    LQR + 前馈在 30 m/s 上是 @rl_lqr_30@，同样很稳。

    这和"最大熵策略更鲁棒"的说法一致：训练时 SAC 的动作本来就带着随机扰动，它见过、也学会了从偏差状态拉回来；
    TD3 的确定性策略只在噪声较小的轨迹附近学得好。不过这里只有 3 个 seed、两种扰动，属于"一个现象"而不是证明，
    理论上的联系见延伸阅读里 Eysenbach & Levine (2022)。
    """),
)

# ===========================================================================
# 6 调参与失效模式
# ===========================================================================
page.section(
    "tuning",
    pp.Cards([
        ("温度 α 太大", T("熵奖励压过环境奖励，策略一直很随机，评估回报上不去：车道保持上固定 α = 1 最终只有 @sc_1@（自动 α 为 @sc_auto@）。")),
        ("温度 α 太小", T("退化成\"不太会探索的 TD3\"：熵迅速塌缩，在难探索的任务里容易早早收敛到次优。固定 α = 0.05 时熵掉到 @fx005_ent@；"
                         "不过倒立摆不难探索，它反而最快达到 −200（@fx005_reach@ 步），可见 α 小的代价要看任务。")),
        ("目标熵", T("比 −dim(A) 高很多：太随机，回报变差；低很多：等价于 α 很小。默认值在大多数任务上够用，通常不是首先要调的。")),
        ("学习率", T("3e-4 是论文默认值，稳但慢；本课小网络、短训练用 1e-3。学习率太大时 Q 值会抖，"
                   "α 的学习率也要一起考虑（本课三者共用）。")),
        ("奖励尺度", T("同一个固定 α 在不同任务里分量完全不同：α = 1 在倒立摆上无害（@fx1_final@），在车道保持上明显变差（@sc_1@）。"
                    "而自动 α 的终值（第 5 节样本效率对比的训练结束时：倒立摆 @p_alpha_end@、车道保持 @l_alpha_end@）并不简单地正比于奖励大小，"
                    "它取决于 Q 对动作有多敏感——很难事先算出来，这正是用目标熵代替 α 的价值。")),
        ("更新与数据比", T("每个环境步更新 1 次（UTD = 1）是默认值；UTD 更大能更省样本，但更容易过拟合回放、Q 值发散，需要配合集成 / 正则化（REDQ、DroQ 等）。")),
    ], columns=2),
    T("""
    ### 反面教材 1：忘了 tanh 修正

    把式 (11) 的修正项删掉（`SACConfig(logp_correction=False)`），在车道保持上训练，其它一切不变：
    """),
    pp.Figure(F.fig_failures(), wide=True,
              caption="车道保持，3 个 seed（线 = 均值，带 = 最小~最大）。上：SAC 有无 tanh 修正——评估回报、演员采样动作中 |a| > 0.99（几乎打满方向盘）的比例；下：PPO 两种初始探索噪声——评估回报、每轮采样的状态里高斯均值 |μ(s)| > 1 的比例。"),
    T("""
    结果：去掉修正后评估回报只剩 @bad_ret@（正确版本 @good_ret@），右上图里演员采样的动作有 @bad_sat@% 贴在 ±1（正确版本 @good_sat@%）。
    原因正是第 3 节第 13～15 步：不修正的"对数概率"在饱和区被严重低估，算法自以为的熵高达 @bad_ent@
    （正确版本是 @good_ent@，贴着目标熵）。为了"刷熵"，演员把 σ 一路推到上限：不修正时算出来的"熵"就是 $\\log\\sigma + \\tfrac12\\log(2\\pi e)$，
    由 @bad_ent@ 倒推得 $\\log\\sigma \\approx @bad_logstd@$，正好顶在代码里的截断上限 `LOG_STD_MAX = 2`（$\\sigma\\approx 7.4$）。
    这么宽的高斯经过 tanh 后几乎全落在 ±1 附近，方向盘被左右打满，车在车道里来回摆。
    更糟的是自动温度也被骗了：它看到的熵远高于目标，于是不断降低 α（从 @bad_alpha0@ 一路降到 @bad_alpha1@，正确版本最终 @good_alpha1@），整个调节回路失效。

    ### 反面教材 2：PPO 的探索噪声太大

    PPO 的高斯策略没有 tanh，采样后直接截断到 $[-1, 1]$。初始 $\\sigma = 1$ 时，探索噪声和整个动作范围一样宽，
    车道保持奖励里的转角变化惩罚 $0.3(\\Delta a/0.1)^2$ 让每一步都很"疼"。上面图中下排左图：它的回报在约 @ppo_bad_peak_step@ 步时一度到 @ppo_bad_peak@，随后崩塌，最后只剩 @ppo_bad@；
    把初始 σ 调到 $e^{-2}\\approx 0.14$ 后稳定在 @ppo_ok@。

    机制是：噪声大时，把均值推到远超 ±1 的地方，截断后动作就恒为 ±1、不再抖动，转角变化惩罚反而变小——
    这是一个"截断造成的漏洞"，策略被引向打满方向盘的 bang-bang。下排右图把它量了出来：回报峰值附近，均值 $|\\mu(s)|>1$ 的状态只占 @ppo_mclip_peak@%；
    崩塌之后这个比例一路涨到 @ppo_mclip_end@%（评估用的确定性动作在这些状态上就是 ±1），
    采样动作被截断的比例也从一开始的 @ppo_clip0@% 涨到 @ppo_clip_end@%。初始 σ 小的那组最后分别只有 @ppo_ok_mclip_end@% 和 @ppo_ok_clip_end@%。
    SAC 没有这个漏洞：tanh 压缩 + 正确的对数概率让"贴边"在熵上付出代价，只要别忘了修正项（反面教材 1）。
    """),
    T("""
    ### 反面教材 3：固定 α 不随任务调整

    第 5 节里固定 α = 1 在倒立摆上学得不错。把同样的 α = 1 搬到车道保持（每步奖励在 0~1 之间）：
    """),
    pp.Figure(F.fig_scale(), wide=True,
              caption="车道保持，3 个 seed：自动 α（目标熵 −1）与固定 α = 0.2、1 的评估回报和策略熵。"),
    T("""
    固定 α = 1 的最终回报只有 @sc_1@，策略熵停在 @sc_1_ent@，明显比自动 α（@sc_auto@，熵 @sc_auto_ent@）随机；
    α = 0.2 时（熵 @sc_02_ent@）回报 @sc_02@，和自动 α 差不多。一个 α 在这个任务里刚好、在另一个任务里过大——
    用固定 α 就得每个任务重调一遍，用目标熵则一个默认值 $-\\dim\\mathcal A$ 两边都能用。
    """),
    pp.Callout("warn", "注意：几个最常见的 SAC 实现错误", T("""
    1. **截断当终止**：把 `terminated or truncated` 存成 done，时间到了的状态目标被置成 $r$，价值被系统性低估（第 08 课）。
    2. **忘了 tanh 修正**，或者用 $\\log(1-a^2+10^{-6})$ 这种近似：动作饱和时修正项被常数截住，熵被高估。
    3. **log σ 不截断**：σ 趋于 0 时 $\\log\\pi\\to+\\infty$，损失炸掉；σ 太大时全部动作挤在 ±1。
    4. **温度损失没有 detach**：梯度从 α 的损失流回演员，演员被推着"迎合"α。
    5. **评估用随机动作**：训练曲线看的是带噪声的行为策略，比确定性策略差，结论会偏悲观。
    6. **目标熵符号写反**：$\\bar{\\mathcal H} = +\\dim\\mathcal A$ 会让策略越来越随机。
    """)),
    pp.Callout("key", None, "调参结论要看多个 seed：本课所有曲线都是 3 个 seed 的均值和范围，单个 seed 的\"好曲线\"可能只是运气。"),
)

# ===========================================================================
# 7 工程实践
# ===========================================================================
page.section(
    "production",
    T("""
    ### easyRL 仓库 `algorithms/sac` 的实现评审

    仓库里的 SAC（`algorithms/sac/agent.py`，在 highway-env 的 racetrack 上做横向控制）结构清晰：压缩高斯策略 + 双 Q + 自动 α + 软更新，
    公式与本课一一对应。对照本课的实现和测试，有这些可以改进的地方：

    | 位置 | 现状 | 问题 | 建议 |
    |---|---|---|---|
    | `train.py` 存经验 | `done = terminated or truncated` 一起存进回放 | racetrack 有时间上限，截断被当成终止，价值被低估（第 08 课） | 只存 `terminated`；截断时照常自举 |
    | `agent.py` 对数概率 | `log(1 - action² + 1e-6)` | 饱和时修正被 $\\log 10^{-6}\\approx -13.8$ 截住，熵被高估；1e-6 的偏差在 $|a|>0.999$ 时不可忽略 | 用 `2*(log2 - u - softplus(-2u))`（本课 `log_one_minus_tanh_sq`） |
    | `agent.py` 动作范围 | 直接输出 tanh 值 | 依赖环境动作空间恰好是 $[-1,1]$ | 显式乘 `max_action`，回放存真实动作、进网络前归一化 |
    | `agent.py` 回放 | `deque` + `random.sample` + 逐条 `np.array` | 每次抽样都在 Python 里拼数组，慢；没有显式种子 | numpy 环形数组 + 传入 `Generator`（`rlcourse.common.replay`） |
    | `agent.py` 演员更新 | 演员损失的反向传播也会给 Q 网络累积梯度 | 不影响结果（下次更新前 Q 的梯度被清零），但浪费计算 | 演员更新时临时 `requires_grad_(False)` 冻结 Q，或忽略 |
    | `agent.py` 温度初值 | 自动 α 时 `log_alpha = zeros(1)`，即 α 从 1 开始 | `config.py` 里的 `"alpha": 0.2` 在自动模式下被忽略，注释"初始熵系数"名不副实 | `log_alpha` 初始化为 `log(config["alpha"])` |
    | `agent.py` log σ 截断 | `clamp(-20, 2)` | 下限 $\\sigma=e^{-20}\\approx 2\\times10^{-9}$，$\\log\\pi$ 可大到 +20 量级，损失容易出现尖峰 | 下限取 −5 左右（本课 `LOG_STD_MIN`） |
    | `train.py` / `eval.py` 评估 | 训练中只记录带噪声的训练回报；确定性评估只在训练结束后的 `eval.py` 里做（渲染、无固定种子） | 训练过程中看不到确定性策略的真实水平（见第 6 节第 5 条），不同 checkpoint 之间也没法公平比较 | 训练中定期用 `deterministic=True` 在固定种子上评估 |
    | `config.py` | `hidden_dim=64`，`batch_size=256`，`lr=3e-4`，`start_steps=500` | 合理；目标熵 −1（一维转角）也合理 | 多 seed 跑、记录 α 和熵曲线，像本课第 5 节那样检查熵是否贴住目标 |
    """),
    pp.Callout("prod", "工程经验：先看 α 和熵两条曲线", T("""
    SAC 训练"不对劲"时，第一眼看 α 和策略熵：熵贴着目标熵、α 平稳——温度部分正常，问题多半在奖励或 Q 值；
    α 一路涨到很大——策略怎么也达不到目标熵，常见原因是动作饱和（检查 tanh 修正、动作缩放）；
    α 掉到接近 0、熵仍高于目标——奖励尺度太小或 Q 值学不动。本课把这两条曲线放在交互图里，就是为了养成这个习惯。
    """)),
    T("""
    ### 在自动驾驶里怎么用

    - **研究界的主力基线**：端到端驾驶（CARLA 等）、赛车（Sony 的 GT Sophy 用的就是 SAC 的分布式变体 QR-SAC）、机器人运动控制，
      SAC 都是连续动作的首选基线之一。
    - **部署时不随机**：上车的是确定性动作 $\\tanh\\mu_\\theta(s)$，随机性只在训练时用来探索。车上的"鲁棒性"仍要靠
      领域随机化、安全层和冗余设计来保证，不能指望熵项（见第 17 课的安全层）。
    - **平顺性要写进奖励**：最大熵策略天生"抖"，训练时的动作噪声会让舒适性代价很难看；部署用均值动作，再在奖励里加 $\\Delta a$ 惩罚，
      或者在输出端加速率限制器（classic-pnc 第 10 课）、低通滤波。
    - **与经典方法对照**：车道保持这类线性化后接近 LQ 问题的任务，LQR + 前馈用一行黎卡提方程就能得到接近最优、可解释、可证明稳定的控制律
      （classic-pnc 第 14、15 课）；RL 的价值在于模型难写、目标难写成二次型、或者需要从高维观测直接决策的场合（见 classic-pnc 第 49 课）。
    - **鲁棒性的另一条路**：classic-pnc 第 45 课用 H∞ / 小增益定理在设计阶段就保证一族模型下的稳定性；最大熵 RL 的鲁棒性是"统计意义上的、经验的"，
      两者可以互补：用鲁棒控制做底层，用 RL 做高层决策或残差修正。
    """),
)

# ===========================================================================
# 8 练习与延伸阅读
# ===========================================================================
page.section(
    "exercises",
    T("""
    ### 本课小结

    1. 最大熵 RL 在每一步奖励上加熵奖励 $\\alpha\\mathcal H$：探索成了目标的一部分，策略会保留多个"差不多好"的选项。
    2. 单步时最优策略是玻尔兹曼分布 $\\pi\\propto e^{Q/\\alpha}$，最优值是软价值 $V = \\alpha\\log\\int e^{Q/\\alpha}$；多步时得到软贝尔曼方程——**把 max 换成 soft-max**，$\\alpha\\to0$ 退回普通 RL。
    3. SAC = 软策略迭代的神经网络近似：评论家拟合软 TD 目标（双 Q 取小），演员最小化 $\\mathbb{E}[\\alpha\\log\\pi - Q]$（即投影到玻尔兹曼分布），
       靠**重参数化**让梯度穿过采样，靠 **tanh 修正**得到正确的对数概率。
    4. 自动温度把 α 当成"熵 ≥ 目标熵"约束的拉格朗日乘子，用梯度下降调节；实践中熵会贴着目标熵走，省去了随奖励尺度调 α 的麻烦。
    5. 本课实验里 SAC 比 TD3 更省样本、两者都远比 PPO 省样本，但每步计算量更大；忘了 tanh 修正会学成打满方向盘的 bang-bang。
       下一课换一个思路：**先学环境模型，再用模型规划**，看能不能更省样本。
    """),
    """
    ### 练习一：确认理解

    **1.** 两个动作 $Q = [2,\\ 2]$，$\\alpha = 0.5$。最大熵最优策略是什么？软价值是多少？如果 $\\alpha$ 换成 5 呢？
    """,
    answer("两个动作一样好，无论 α 多大策略都是 $[0.5,\\ 0.5]$。软价值 $V = \\alpha\\log(e^{2/\\alpha}\\cdot 2) = 2 + \\alpha\\log 2$："
           "α = 0.5 时 $2.347$，α = 5 时 $5.466$。多出来的 $\\alpha\\log 2$ 正是熵奖励 $\\alpha\\mathcal H$。"),
    """
    **2.** $\\gamma = 0.9$，$r = 0$，$\\alpha = 0.2$，目标网络给出 $Q_1'(s',a') = 3.0$、$Q_2'(s',a') = 2.5$，采样到的 $\\log\\pi(a'|s') = 0.5$。
    软 TD 目标是多少？如果 $s'$ 是终止状态呢？
    """,
    answer("非终止：$y = 0 + 0.9\\times(\\min(3.0,2.5) - 0.2\\times0.5) = 0.9\\times2.4 = 2.16$。终止：$y = 0$。"
           "注意 $\\log\\pi = 0.5 > 0$ 说明这是一个很\"尖\"的分布（熵为负），熵奖励 $-\\alpha\\log\\pi$ 在这里是负的。"),
    """
    **3.** $u = 2$ 时 $a = \\tanh 2 \\approx 0.964$。tanh 修正项 $-\\log(1-\\tanh^2u)$ 是多少？它让 $\\log\\pi(a)$ 比 $\\log\\mathcal N(u)$ 大还是小？
    """,
    answer("$1 - 0.964^2 \\approx 0.0707$，修正项 $-\\log 0.0707 \\approx 2.65$，所以 $\\log\\pi(a)$ 比 $\\log\\mathcal N(u)$ **大** 2.65："
           "饱和区被挤压得很密，密度高、熵贡献低。忘了修正就会把饱和动作的熵高估 2.65 nat。"),
    """
    **4.** 自动温度时，某一时刻一个批次的平均熵是 $0.3$，目标熵是 $-1$。下一步 α 会变大还是变小？为什么？
    """,
    answer("熵 0.3 高于目标 −1，$\\log\\pi + \\bar{\\mathcal H} = -0.3 - 1 = -1.3 < 0$，损失 $-\\log\\alpha\\times(-1.3) = 1.3\\log\\alpha$，"
           "梯度为正，梯度下降让 $\\log\\alpha$ 减小，α **变小**：策略已经够随机了，少奖励一点熵。"),
    """
    **5.** 为什么 SAC 不需要像 TD3 那样在行为策略上额外加探索噪声？部署时又为什么不用随机动作？
    """,
    answer("SAC 的策略本身就是随机的，采样动作就带着探索，而且随机程度由 α / 目标熵按状态自动调节。部署时我们要的是回报最高、最平顺的动作，"
           "随机性只是训练手段，所以用分布中心 $\\tanh\\mu_\\theta(s)$。"),
    T("""
    ### 练习二：动手实践

    **6.** 在第 5 节第一张交互图里固定学习率 1e-3，依次选目标熵 −2、−1、0。记下最终熵、最终 α 和首次达到 −200 的步数。
    最终熵和目标熵差多少？哪个目标熵学得最快？

    **7.**（编程）把 `sac.py` 里 `soft_td_target` 的 `torch.min(...)` 换成只用 `critic1_t`（单 Q），在 Pendulum 上跑 3 个 seed，
    记录训练中的 `q_mean` 和实际折扣回报（可以参考第 13 课的过估计测量方法）。过估计出现了吗？

    **8.**（编程）把车道保持的奖励乘以 10（在 `make_env` 外面包一层），分别用固定 α = 0.05 和自动 α 训练。
    哪一个对奖励缩放不敏感？用第 3 节第 16～18 步解释。

    **9.**（编程）SAC 论文用 3e-4 的学习率和 256×256 的网络。在 Pendulum 上把 `hidden` 改成 (256, 256)、`lr=3e-4`，3 个 seed，
    和本课默认设置比较首次达到 −200 的步数和墙钟时间。
    """),
    answer("**第 6 题**：熵最后贴住目标熵（本课数据里三者的最大偏差只有 @ent_gap_max@），α 随目标熵升高而升高"
           "（@hm2_alpha@ → @def_alpha@ → @h0_alpha@）。首次达到 −200 的步数分别是 @hm2_reach@、@def_reach@、@h0_reach@，"
           "差距在一个评估间隔左右，3 个 seed 下谈不上谁明显更快；倒立摆对目标熵不敏感。"
           "\n\n**第 7 题**：单 Q 时 `q_mean` 往往明显高于实际折扣回报，而且随训练增长；双 Q 取小把它压回去。注意 SAC 的熵奖励也算在 Q 里，"
           "比较时实际回报要用软回报 $\\sum\\gamma^t(r_t - \\alpha\\log\\pi)$，或者在 α 很小时比较。"
           "\n\n**第 8 题**：自动 α 不敏感：奖励放大 10 倍后 Q 也大 10 倍，自动 α 会相应变大约 10 倍，熵仍然贴住目标；"
           "固定 α 相当于把熵的权重缩小到原来的 1/10，策略更早变确定，探索不足。",
           summary="第 6～8 题提示"),
    """
    ### 练习三：思考题

    **10.** 第 3 节说"软最优策略会把概率平分给两个同样好的动作"。在自动驾驶里，这一性质什么时候是优点，什么时候是隐患？
    （提示：左绕/右绕；路口犹豫不决。）

    **11.** 软值迭代里 $\\alpha\\to0$ 退化为普通值迭代。那么为什么不干脆用一个很小的固定 α，而要费劲做自动温度？

    **12.** PPO 也有一个"熵正则"系数（第 11、12 课的 `ent_coef`）。它和 SAC 的最大熵目标有什么区别？
    （提示：熵出现在哪里——只在当前步的损失里，还是在回报里、会被 Q 值向前传播？）

    **13.**（编程，开放）第 6 节"初始 σ = 1"的 PPO 被截断漏洞引向了 bang-bang。试两种补法，各跑 3 个 seed：
    (a) 像 SAC 一样用 tanh 压缩动作、并按式 (11) 修正对数概率；(b) 保留截断，但在损失里加一项惩罚 $\\max(|\\mu(s)|-1, 0)^2$。
    `train_ppo` 记录的 `mclip`（均值 $|\\mu|>1$ 的状态比例）还会涨吗？回报还会崩吗？
    """,
    answer("**第 10 题**：优点是保留备选方案、对扰动鲁棒、多模态行为不会被平均掉。隐患是：部署时如果用的是采样动作，"
           "两个模式之间来回切换会造成\"犹豫\"（这一帧左、下一帧右），这也是部署用确定性动作、并在决策层加迟滞/锁定逻辑的原因；"
           "而高斯策略本身是单峰的，真正的多模态需要混合模型或离散决策层（classic-pnc 第 40 课的状态机就是一种\"锁定\"机制）。"
           "\n\n**第 11 题**：α 的合适大小取决于奖励尺度和训练阶段，很小的固定 α 等于几乎不探索；而且\"小\"是相对 Q 值而言的，换一个任务就要重调。"
           "自动温度把要调的量换成了与奖励尺度无关的目标熵。"
           "\n\n**第 12 题**：PPO 的熵正则只在当前状态的策略损失里加 $c\\,\\mathcal H(\\pi(\\cdot|s))$，鼓励\"现在\"别太确定；"
           "SAC 把熵写进了回报，熵奖励会被软 Q 值沿时间向前传播，策略会主动去\"以后还能保持随机\"的状态。前者是正则化技巧，后者改变了最优策略本身。",
           summary="第 10～12 题提示"),
    """
    ### 延伸阅读

    - T. Haarnoja, A. Zhou, P. Abbeel, S. Levine, *Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor*, ICML 2018.（SAC 原文：软策略迭代、带 V 网络的版本）
    - T. Haarnoja et al., *Soft Actor-Critic Algorithms and Applications*, arXiv:1812.05905, 2018.（本课实现的版本：去掉 V 网络、自动温度）
    - T. Haarnoja, H. Tang, P. Abbeel, S. Levine, *Reinforcement Learning with Deep Energy-Based Policies*, ICML 2017.（软 Q-learning，软贝尔曼方程）
    - B. D. Ziebart, *Modeling Purposeful Adaptive Behavior with the Principle of Maximum Causal Entropy*, PhD thesis, CMU, 2010.（最大熵 RL / 逆 RL 的源头）
    - S. Levine, *Reinforcement Learning and Control as Probabilistic Inference: Tutorial and Review*, arXiv:1805.00909, 2018.（从概率推断角度理解最大熵 RL）
    - B. Eysenbach, S. Levine, *Maximum Entropy RL (Provably) Solves Some Robust RL Problems*, ICLR 2022.（最大熵与鲁棒性的理论联系）
    - S. Fujimoto, H. van Hoof, D. Meger, *Addressing Function Approximation Error in Actor-Critic Methods*, ICML 2018.（TD3，双 Q 取小）
    - P. R. Wurman et al., *Outracing champion Gran Turismo drivers with deep reinforcement learning*, Nature 602, 2022.（GT Sophy，QR-SAC）
    - A. Raffin et al., *Stable-Baselines3: Reliable Reinforcement Learning Implementations*, JMLR 2021；S. Huang et al., *CleanRL*, JMLR 2022.（参考实现）
    """,
)

if __name__ == "__main__":
    out = page.write()
    print("wrote", out, f"{os.path.getsize(out) / 1e6:.2f} MB", f"总用时 {time.time() - T0:.1f} s")
