"""11 Actor-Critic 与 GAE → 生成 index.html。

运行：  make page LESSON=11_actor_critic
   或： env PYTHONPATH= ~/miniconda3/envs/rl-course/bin/python lessons/11_actor_critic/build_page.py
输出：  lessons/11_actor_critic/index.html
页面上的数字全部来自 figures.py 里的实验（缓存在 course/.cache/11_actor_critic/）。
冷启动（无缓存）约 109 个训练任务 + 18 个 numpy 偏差-方差实验，4 进程并行；有缓存时 1 分钟内重建。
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

T0 = time.time()
F.road_all()
print(f"偏差-方差实验用时 {time.time() - T0:.1f} s")
F.run_all()                      # 先并行训练（fork 前父进程不做 torch 训练）
print(f"训练/读缓存用时 {time.time() - T0:.1f} s")

# ---------------------------------------------------------------------------
# 页面里用到的数字
# ---------------------------------------------------------------------------
B = F.BASE
road = F.road_table()
lg = F.lam_gamma_table()
ee = F.ent_envs_table()
cmp_ = F.compare_table()
we = F.worked_example()
le = F.loss_example()
rx = F.road_exact_values(0.95)
ro = F.rollout_stats()


def f0(x):
    return f"{x:.0f}"


def f1(x):
    return f"{x:.1f}"


def f2(x):
    return f"{x:.2f}"


def kstep(x):
    return "未达到" if not np.isfinite(x) else f"{x / 1000:.0f}k"


r95 = {k: road[(k, 0.95)] for k in F.RC_KAPPAS}
a_cp, r_cp = cmp_["cp_a2c"], cmp_["cp_rf"]
V = {
    # 默认超参数
    "N": f"{B['n_envs']}", "Tn": f"{B['n_steps']}", "NT": f"{B['n_envs'] * B['n_steps']}",
    "gamma": f"{B['gamma']}", "lam": f"{B['lam']}", "lr": f"{B['lr']:g}", "ent": f"{B['ent_coef']}",
    "vf": f"{B['vf_coef']}", "clip": f"{B['max_grad_norm']}", "steps": f"{B['total_steps']:,}",
    "steps_k": f"{B['total_steps'] // 1000}k", "nseeds": f"{len(F.SEEDS)}", "ngrid": f"{len(F.GRID_SEEDS)}",
    "n_upd": f"{lg[(0.95, 0.99)]['n_updates']:,}",
    # 数值例子
    "d0": f2(we["delta"][0]), "d1": f2(we["delta"][1]), "d2": f2(we["delta"][2]),
    "g05_0": f2(we[0.5][0]), "g05_1": f2(we[0.5][1]), "g05_2": f2(we[0.5][2]),
    "g1_0": f2(we[1.0][0]), "g1_1": f2(we[1.0][1]),
    "lp0": f"{le['p'][0]:.3f}", "lp1": f"{le['p'][1]:.3f}", "lpg": f"{le['info']['pg']:.3f}",
    "lent": f"{le['info']['entropy']:.4f}", "ln2": f"{np.log(2):.4f}",
    # RoadChain
    "rc_n": f"{rx['n']}", "rc_slip": f"{rx['slip']}", "rc_p": f"{rx['p']}", "rc_rs": f"{rx['rs']}",
    "rc_v0": f1(rx["V"][0]), "rc_v7": f1(rx["V"][-1]),
    "rc_q3f": f2(rx["Q"][3, 1]), "rc_q3b": f2(rx["Q"][3, 0]), "rc_v3": f2(rx["V"][3]),
    "rc_a3f": f2(rx["Q"][3, 1] - rx["V"][3]), "rc_a3b": f2(rx["Q"][3, 0] - rx["V"][3]),
    "k0_star": f"{r95[0.0]['lam_star']:g}", "k0_mse0": f2(r95[0.0]["mse0"]), "k0_mse1": f2(r95[0.0]["mse1"]),
    "k2_star": f"{r95[0.2]['lam_star']:g}", "k2_mse0": f2(r95[0.2]["mse0"]), "k2_mse1": f2(r95[0.2]["mse1"]),
    "k2_msestar": f2(r95[0.2]["mse_star"]), "k2_bias0": f2(r95[0.2]["bias0"]),
    "k5_star": f"{r95[0.5]['lam_star']:g}", "k5_mse0": f2(r95[0.5]["mse0"]), "k5_bias0": f2(r95[0.5]["bias0"]),
    "k5_msestar": f2(r95[0.5]["mse_star"]),
    "var_ratio": f1(r95[0.0]["var1"] / r95[0.0]["var0"]),
    "g99_k2_star": f"{road[(0.2, 0.99)]['lam_star']:g}", "g90_k2_star": f"{road[(0.2, 0.9)]['lam_star']:g}",
    "g99_var_ratio": f0(road[(0.0, 0.99)]["var1"] / road[(0.0, 0.99)]["var0"]),
    # rollout 图
    "ro_term": f"{ro['n_term']}",
    # λ × γ
    "lg0": f0(lg[(0.0, 0.99)]["last"]), "lg5": f0(lg[(0.5, 0.99)]["last"]), "lg9": f0(lg[(0.9, 0.99)]["last"]),
    "lg95": f0(lg[(0.95, 0.99)]["last"]), "lg1": f0(lg[(1.0, 0.99)]["last"]),
    "lg0_auc": f0(lg[(0.0, 0.99)]["auc"]), "lg95_auc": f0(lg[(0.95, 0.99)]["auc"]), "lg1_auc": f0(lg[(1.0, 0.99)]["auc"]),
    "lg95_g90": f0(lg[(0.95, 0.9)]["last"]), "lg95_g97": f0(lg[(0.95, 0.97)]["last"]),
    "lg0_g90": f0(lg[(0.0, 0.9)]["last"]), "lg1_g90": f0(lg[(1.0, 0.9)]["last"]),
    # 熵 × N
    "e0": f0(ee[(0.0, 8)]["last"]), "e01": f0(ee[(0.01, 8)]["last"]), "e05": f0(ee[(0.05, 8)]["last"]),
    "e2": f0(ee[(0.2, 8)]["last"]),
    "n1": f0(ee[(0.01, 1)]["last"]), "n4": f0(ee[(0.01, 4)]["last"]), "n16": f0(ee[(0.01, 16)]["last"]),
    "n1_upd": f"{ee[(0.01, 1)]['n_updates']:,}", "n16_upd": f"{ee[(0.01, 16)]['n_updates']:,}",
    "n_wall_ratio": f0(ee[(0.01, 1)]["wall"] / ee[(0.01, 16)]["wall"]),
    "n1_wall": f0(ee[(0.01, 1)]["wall"]), "n16_wall": f0(ee[(0.01, 16)]["wall"]), "n8_wall": f0(ee[(0.01, 8)]["wall"]),
    # A2C vs REINFORCE
    "cpa_hit": kstep(a_cp["hit_mean"]), "cpa_nhit": f"{a_cp['n_hit']}", "cpr_hit": kstep(r_cp["hit_mean"]),
    "cpr_nhit": f"{r_cp['n_hit']}", "cpa_auc": f0(a_cp["auc"]), "cpr_auc": f0(r_cp["auc"]),
    "cpa_last": f0(a_cp["last"]), "cpr_last": f0(r_cp["last"]), "cpa_eval": f0(a_cp["eval"]),
    "cpr_eval": f0(r_cp["eval"]), "cpa_wall": f0(a_cp["wall"]), "cpr_wall": f0(r_cp["wall"]),
    "cpr_ep": f0(r_cp["n_episodes"]), "cpa_ep": f0(a_cp["n_episodes"]),
    "ac0_auc": f0(cmp_["ac_0"]["auc"]), "ac95_auc": f0(cmp_["ac_0.95"]["auc"]), "ac1_auc": f0(cmp_["ac_1"]["auc"]),
    "acr_auc": f0(cmp_["ac_rf"]["auc"]), "ac0_last": f0(cmp_["ac_0"]["last"]), "ac95_last": f0(cmp_["ac_0.95"]["last"]),
    "ac1_last": f0(cmp_["ac_1"]["last"]), "acr_last": f0(cmp_["ac_rf"]["last"]),
    "ac0_nhit": f"{cmp_['ac_0']['n_hit']}", "ac95_nhit": f"{cmp_['ac_0.95']['n_hit']}",
    "ac1_nhit": f"{cmp_['ac_1']['n_hit']}", "acr_nhit": f"{cmp_['ac_rf']['n_hit']}",
    "acr_ep": f0(cmp_["ac_rf"]["n_episodes"]),
    "cpa_early": f0(np.mean([lg_["curve"][9] for lg_ in F.a2c_runs("CartPole-v1", F.SEEDS)])),
    "cpr_early": f0(np.mean([lg_["curve"][9] for lg_ in F.rf_runs("CartPole-v1", F.SEEDS)])),
    "k5_nbest": f2(F.road_stats(0.5, 0.95)["mse_n"].min()),
    "lg5_auc": f0(lg[(0.5, 0.99)]["auc"]), "lg9_auc": f0(lg[(0.9, 0.99)]["auc"]),
    "n1_auc": f0(ee[(0.01, 1)]["auc"]), "n4_auc": f0(ee[(0.01, 4)]["auc"]), "n8_auc": f0(ee[(0.01, 8)]["auc"]),
    "n16_auc": f0(ee[(0.01, 16)]["auc"]),
    "n1e2": f0(ee[(0.2, 1)]["last"]), "n1e05": f0(ee[(0.05, 1)]["last"]), "n16e2": f0(ee[(0.2, 16)]["last"]),
    "n1e2_ent": f2(F.stack(F.a2c_runs("CartPole-v1", F.GRID_SEEDS, ent_coef=0.2, n_envs=1), "entropy")[:, -10:].mean()),
    "n8e2_ent": f2(F.stack(F.a2c_runs("CartPole-v1", F.GRID_SEEDS, ent_coef=0.2, n_envs=8), "entropy")[:, -10:].mean()),
    "n8e0_ent": f2(F.stack(F.a2c_runs("CartPole-v1", F.GRID_SEEDS, ent_coef=0.0, n_envs=8), "entropy")[:, -10:].mean()),
    # 解释方差（3 seed 均值曲线）：默认 γ=0.99 全程的最大值；γ=0.9 后半程的平均
    "ev99_early": f2(F.stack(F.a2c_runs("CartPole-v1", F.GRID_SEEDS), "expl_var").mean(0)[:20].max()),
    "ev90_late": f1(F.stack(F.a2c_runs("CartPole-v1", F.GRID_SEEDS, gamma=0.9), "expl_var").mean(0)[25:].mean()),
}


def lg_row(label, lam, g, note=""):
    s_ = lg[(lam, g)]
    return f"| {label} | {s_['auc']:.0f} | {s_['last']:.0f} | {note} |"


def ee_row(label, e, n, note=""):
    s_ = ee[(e, n)]
    return f"| {label} | {s_['auc']:.0f} | {s_['last']:.0f} | {note} |"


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


page = pp.LessonPage(
    "11_actor_critic",
    lead="REINFORCE 要等一整局结束才知道每个动作好不好，而且这个\"分数\"噪声很大。Actor-Critic 请来一位\"教练\"——"
         "评论家（critic）在每一步就估计\"这一步比平时好多少\"（优势），演员（actor）照着它改进策略。"
         "这一课推导优势函数、TD 误差和 GAE(λ)，在一个能精确求解的小 MDP 上量出偏差与方差，"
         "再在 CartPole、Acrobot 上从零实现 A2C，和第 10 课的 REINFORCE 比一比谁更省样本。",
    prerequisites=[("10 策略梯度 REINFORCE 与基线", "10_reinforce"), ("05 时序差分", "05_td_learning"),
                   ("06 n 步回报与资格迹 TD(λ)", "06_nstep_eligibility"),
                   "会读简单的 PyTorch（第 08 课有入门小贴士）"],
    roadmap_note="阶段 3「策略方法」的第二课，也是谱系图上「Actor-Critic」这一列的起点："
                 "第 10 课的策略梯度 + 第 05、06 课的 TD 思想 = Actor-Critic。下一课的 PPO 原封不动地沿用本课的 GAE 和 A2C 框架，"
                 "只是把\"一次梯度更新\"换成更稳的裁剪目标。",
    reading_minutes=60,
)

# ===========================================================================
# 1 地图定位
# ===========================================================================
page.section(
    "map",
    """
    **本课要回答的问题**：REINFORCE 的梯度为什么方差那么大？用一个学出来的价值函数（评论家）代替整局回报，换来了什么、又付出了什么？
    TD 误差、n 步优势、GAE(λ) 之间是什么关系，λ 该怎么选？A2C 里的"并行环境"和"熵正则"各管什么？
    """,
    pp.Cards([
        ("学完这一课，你能", "- 说清 Actor-Critic 里演员\"估计什么\"（策略 $\\pi_\\theta$）、评论家\"估计什么\"（$V^\\pi$），各自\"用什么目标更新\"\n"
                          "- 从策略梯度定理一步步推出：基线不改变期望 → 优势 $A=Q-V$ → TD 误差是优势的估计\n"
                          "- 推导 GAE(λ) = n 步优势的指数加权平均 = TD 误差的 $(\\gamma\\lambda)^k$ 加权和，并写出它的偏差公式\n"
                          "- 从零写出 A2C：同步多环境、GAE、演员/评论家/熵三项损失，正确处理终止与截断\n"
                          "- 读懂 λ、γ、熵系数、并行环境数的敏感性曲线，知道 A2C 什么时候比 REINFORCE 省样本"),
        ("本课代码", "- `rlcourse/algos/actor_critic.py`：`compute_gae`、`nstep_advantage`、`gae_weights`、"
                   "精确小 MDP `RoadChain` 与偏差-方差测量、`VecEnv`、`a2c_loss`、`train_a2c`、对照用的 `train_reinforce`\n"
                   "- 复用：`rlcourse/common` 的 `mlp`、种子、缓存与并行\n"
                   "- `lessons/11_actor_critic/figures.py`：全部实验与交互图\n"
                   "- `lessons/11_actor_critic/test_actor_critic.py`：14 组测试、18 个用例（GAE 与 n 步加权和恒等、λ=1 无偏的统计检验、"
                   "准确评论家时 λ\\*=0、损失与梯度数值、截断的处理、小规模 A2C 能学会……）"),
    ]),
    """
    阅读建议：第 2 节只讲直觉。第 3 节分三块：**从回报到优势**（第 1～4 步）、**评论家与 TD 误差**（第 5～6 步）、
    **GAE 与偏差-方差**（第 7～10 步），第 10 步之后是熵正则。第 3 节的推导多，但每一步只做一件事，建议拿纸笔跟着写。
    第 5 节的 (a) 图用一个能精确求解的小例子验证第 9、10 步的结论，(b)～(d) 是 CartPole/Acrobot 上的真实训练。
    """,
)

# ===========================================================================
# 2 直觉
# ===========================================================================
page.section(
    "intuition",
    T("""
    ### 考官和教练

    回想学车。路考的考官坐在副驾，一言不发，开完一圈只告诉你一个结果：\"通过\"或\"不通过\"。
    这一圈里你做了上百个动作——哪一脚刹车踩早了、哪一次并线犹豫了？只凭一个总分，你很难知道。
    要想从总分里分辨出每个动作的好坏，只能**考很多很多次**，让好动作和高分在统计上慢慢对上号。
    第 10 课的 REINFORCE 就是这样学的：等一整局结束，用整局回报 $G_t$ 给这一局的每个动作打分。

    驾校教练则不一样。他坐在旁边，**每个动作之后**就会说：\"这一下打方向早了点\"\"这次跟车距离刚好\"。
    教练的点评不是从这一圈的最终结果里倒推的，而是凭他的经验——他心里有一杆秤，知道\"在这种路况下，平时大概能开成什么样\"。
    你的动作比他心里的\"平时\"好，就是加分；比\"平时\"差，就是减分。

    Actor-Critic（演员-评论家）就是给 RL 智能体请一位教练：

    - **演员**（actor）是学员：策略 $\\pi_\\theta(a\\mid s)$，负责开车（选动作）；
    - **评论家**（critic）是教练：价值函数 $V_\\phi(s)$，估计\"在状态 $s$ 下，按现在的水平，平均能拿多少回报\"；
    - 每走一步，评论家用 $r + \\gamma V_\\phi(s') - V_\\phi(s)$ 给这一步打分：**这一步之后的局面比预想的好多少**。这就是第 05 课的 TD 误差。

    ### 教练的点评也会错

    教练的好处是**及时**、**稳定**：不用等一整圈，也不会因为最后一个路口运气不好就把前面的好动作全判成错。
    代价是：教练心里的那杆秤可能不准。新教练对\"平时水平\"估计错了，他的点评就会系统性地偏——这叫**偏差**（bias）。
    考官的总分没有偏差（结果就是结果），但噪声大——这叫**方差**（variance）。

    能不能两者兼顾？可以折中：**多看几步再点评**。看 1 步就评（全靠教练的秤），偏差最大、噪声最小；
    看到这一圈结束再评（全靠结果），没有偏差、噪声最大；中间可以看 $n$ 步，也可以把各种 $n$ 按比例混起来。
    这个\"按比例混起来\"的旋钮就是本课的 **GAE(λ)**：λ = 0 只听教练，λ = 1 只看结果。
    """),
    pp.Callout("tip", "一句话直觉", "演员按\"这一步比平时好多少\"（优势）改进策略；评论家负责估计\"平时\"有多好。"
               "λ 决定优势估计里有多少来自评论家（低方差、可能有偏），有多少来自真实奖励（无偏、高方差）。"),
    pp.Cards([
        ("演员估计什么、怎么更新", "策略 $\\pi_\\theta(a\\mid s)$。沿 $\\hat A_t\\,\\nabla_\\theta\\log\\pi_\\theta(a_t\\mid s_t)$ 做梯度上升——"
                               "优势为正的动作概率调大，为负的调小。"),
        ("评论家估计什么、怎么更新", "当前策略的状态价值 $V^\\pi(s)$，网络 $V_\\phi(s)$。回归到目标 $\\hat R_t = \\hat A_t + V_\\phi(s_t)$"
                                 "（λ-回报；λ=0 时就是 TD 目标 $r+\\gamma V_\\phi(s')$）。"),
        ("和第 10 课 REINFORCE 比", "REINFORCE 用整局回报 $G_t$（减去基线）当分数，必须等一局结束；"
                                  "Actor-Critic 用评论家自举，**每走几步就能更新**，方差小，但评论家不准时有偏差。"),
        ("和第 08 课 DQN 比", "DQN 只学 $Q$，策略是 $\\arg\\max Q$，只能离散动作，可以用回放（离策略）。"
                            "A2C 同时学策略和 $V$，动作可以是连续的；它是**同策略**的，用完的数据就扔。"),
    ]),
    T("""
    ### 一个能算清楚的小例子：单车道路段

    为了把\"偏差\"和\"方差\"真正量出来，本课用一个小到能精确求解的问题（第 5 节 (a) 图）：一条 @rc_n@ 格长的单车道，
    车从某个位置出发，到达尽头的路口就结束。每步可以前进或后退一格，但以 @rc_slip@ 的概率\"打滑\"走反（被迫让行、路面湿滑）；
    每步奖励 −1（耗时），再叠加标准差 @rc_rs@ 的随机噪声（路况时好时坏）。策略固定：每步以 @rc_p@ 的概率前进。

    这个问题的 $V^\\pi$、$Q^\\pi$ 可以解线性方程精确算出（第 02 课）。取 $\\gamma=0.95$：起点的价值 $V(0) = @rc_v0@$，
    离路口一格的 $V(7) = @rc_v7@$。在位置 3，前进的 $Q = @rc_q3f@$、后退的 $Q = @rc_q3b@$，平均下来 $V = @rc_v3@$，
    所以**优势** $A(3,\\text{前进}) = @rc_a3f@$、$A(3,\\text{后退}) = @rc_a3b@$：前进比\"平时\"好一点，后退比\"平时\"差很多。
    有了真值，我们就能检查各种优势估计到底准不准。
    """),
)

# ===========================================================================
# 3 原理
# ===========================================================================
page.section(
    "theory",
    T(r"""
    ### 第 1 步：回顾策略梯度和基线

    第 10 课推导过策略梯度定理。目标是最大化期望回报 $J(\theta) = \mathbb{E}_{\pi_\theta}[G_0]$，它的梯度可以写成

    $$
    \nabla_\theta J(\theta) = \mathbb{E}_{\pi_\theta}\Bigl[\,\sum_{t} \nabla_\theta \log\pi_\theta(a_t\mid s_t)\,\bigl(G_t - b(s_t)\bigr)\Bigr] \tag{1}
    $$

    其中 $G_t = r_{t+1} + \gamma r_{t+2} + \gamma^2 r_{t+3} + \cdots$ 是从第 $t$ 步起的折扣回报，
    $b(s_t)$ 是**基线**（baseline），可以是任何只依赖状态、不依赖动作的函数。
    （严格的折扣目标还要乘 $\gamma^t$，实践中几乎都省略，这里也省略。）

    读法：$\nabla_\theta\log\pi_\theta(a_t\mid s_t)$ 是"让动作 $a_t$ 更可能发生"的方向，$G_t - b(s_t)$ 是这个动作的"分数"。
    分数为正，就往这个方向走；为负，就往反方向走。

    为什么减去基线不改变期望？关键是对任何状态 $s$：

    $$
    \mathbb{E}_{a\sim\pi_\theta(\cdot\mid s)}\bigl[\nabla_\theta\log\pi_\theta(a\mid s)\bigr]
    = \sum_a \pi_\theta(a\mid s)\,\frac{\nabla_\theta \pi_\theta(a\mid s)}{\pi_\theta(a\mid s)}
    = \nabla_\theta \sum_a \pi_\theta(a\mid s) = \nabla_\theta 1 = 0 .
    $$

    所以 $\mathbb{E}[\nabla_\theta\log\pi_\theta(a_t\mid s_t)\,b(s_t)] = 0$：基线项的期望是零，它只改变方差，不改变平均方向。
    """),
    pp.Callout("math", "数学小贴士：对数导数技巧与条件期望",
               "**对数导数**：$\\nabla\\log f = \\nabla f / f$，所以 $\\pi\\,\\nabla\\log\\pi = \\nabla\\pi$。上面第二个等号用的就是它。\n\n"
               "**条件期望**：$\\mathbb{E}[X\\mid Y=y]$ 是\"已知 $Y=y$ 时 $X$ 的平均值\"。它有一个常用性质（全期望公式）："
               "$\\mathbb{E}[X] = \\mathbb{E}\\bigl[\\mathbb{E}[X\\mid Y]\\bigr]$——先在每个 $Y$ 内部求平均，再对 $Y$ 求平均，结果和直接求平均一样。"
               "下面第 2 步会用到它。"),
    T(r"""
    ### 第 2 步：把回报换成动作价值 Q

    式 (1) 里的 $G_t$ 是一个随机数：同样在 $s_t$ 做了 $a_t$，之后的路况、之后的动作都是随机的，$G_t$ 每次都不一样。
    这正是 REINFORCE 方差大的根源。

    第 1 步，回忆动作价值的定义（第 02 课）：

    $$
    Q^\pi(s,a) = \mathbb{E}_\pi\bigl[\,G_t \mid s_t = s,\ a_t = a\,\bigr] \tag{2}
    $$

    即"在 $s$ 做 $a$、之后按 $\pi$ 走"的平均回报。

    第 2 步，用全期望公式，先固定 $(s_t, a_t)$ 对之后的随机性求平均。$\nabla_\theta\log\pi_\theta(a_t\mid s_t)$ 只依赖 $(s_t,a_t)$，可以提到里层期望外面：

    $$
    \mathbb{E}\bigl[\nabla_\theta\log\pi_\theta(a_t\mid s_t)\,G_t\bigr]
    = \mathbb{E}\Bigl[\nabla_\theta\log\pi_\theta(a_t\mid s_t)\,\mathbb{E}[G_t\mid s_t,a_t]\Bigr]
    = \mathbb{E}\bigl[\nabla_\theta\log\pi_\theta(a_t\mid s_t)\,Q^\pi(s_t,a_t)\bigr].
    $$

    所以在式 (1) 里把 $G_t$ 换成 $Q^\pi(s_t,a_t)$，梯度的期望不变，而一个"平均过的"分数方差更小。
    """),
    T(r"""
    ### 第 3 步：用状态价值 V 当基线，得到优势函数

    基线该选什么？一个自然的选择是"在这个状态下平均能拿多少"，也就是状态价值 $V^\pi(s) = \mathbb{E}_{a\sim\pi}[Q^\pi(s,a)]$。
    把 $b(s_t) = V^\pi(s_t)$ 代入，分数变成

    $$
    A^\pi(s,a) = Q^\pi(s,a) - V^\pi(s) \tag{3}
    $$

    这就是**优势函数**（advantage function）：动作 $a$ 比"按策略平均地选"好多少。它有两个好性质：

    - 按策略取平均为零：$\mathbb{E}_{a\sim\pi}[A^\pi(s,a)] = V^\pi(s) - V^\pi(s) = 0$。好动作为正、坏动作为负，正负自然平衡；
    - 和状态本身好不好无关：在"本来就快到路口"的好状态里，所有动作的 $Q$ 都大，但优势只看动作之间的差别。

    **算一个数**：第 2 节的单车道，$\gamma = 0.95$，在位置 3：$A(\text{前进}) = @rc_q3f@ - (@rc_v3@) = @rc_a3f@$，
    $A(\text{后退}) = @rc_q3b@ - (@rc_v3@) = @rc_a3b@$。按策略加权：$@rc_p@ \times @rc_a3f@ + (1-@rc_p@)\times(@rc_a3b@) \approx 0$。

    如果不减基线，分数就是 $Q$ 本身：两个动作的 $Q$ 都是负数，梯度会把**两个**动作的概率都往下压，只是压后退压得更狠——
    最终方向是对的，但要靠大量样本把这两个"都往下压"的力抵消掉，这就是方差。
    """),
    pp.Callout("note", "\"最好的基线\"严格说是什么",
               "使梯度方差最小的基线，严格来说是按 $\\|\\nabla\\log\\pi\\|^2$ 加权的回报平均，不完全等于 $V^\\pi$。"
               "但 $V^\\pi$ 已经非常接近、而且好学（就是普通的价值估计），所以几乎所有 Actor-Critic 算法都用它。"),
    T(r"""
    ### 第 4 步：写成 PyTorch 能用的"损失"

    PyTorch 只会**最小化**一个标量损失。我们希望梯度等于 $\hat A_t\,\nabla_\theta\log\pi_\theta(a_t\mid s_t)$ 的平均（$\hat A_t$ 是优势的估计，下面几步讲怎么得到），
    并沿它**上升**。构造

    $$
    L_{\text{actor}}(\theta) = -\frac{1}{B}\sum_{i=1}^{B} \log\pi_\theta(a_i\mid s_i)\;\hat A_i \tag{4}
    $$

    第 1 步，把 $\hat A_i$ 当作常数（不对它求导；它来自评论家和奖励，与 $\theta$ 无关）。

    第 2 步，对 $\theta$ 求梯度：$\nabla_\theta L_{\text{actor}} = -\frac1B\sum_i \hat A_i\,\nabla_\theta\log\pi_\theta(a_i\mid s_i)$。

    第 3 步，梯度**下降** $\theta \leftarrow \theta - \alpha\nabla_\theta L_{\text{actor}}$ 就等于沿策略梯度**上升**。

    注意 $L_{\text{actor}}$ 本身的数值没有意义（它不是"回报"），只是一个梯度恰好对的"替代函数"。
    **算一个数**：两个动作，当前 $\pi = [@lp0@,\ @lp1@]$，采到动作 2、优势 $\hat A = 2$：
    $L_{\text{actor}} = -\log(@lp1@)\times 2 = @lpg@$。梯度下降会让 $\log\pi(\text{动作 2})$ 变大。
    """),
    T(r"""
    ### 第 5 步：请一位评论家——TD 误差作为优势

    式 (3) 要用到 $Q^\pi$ 和 $V^\pi$，都不知道。我们只学一个网络 $V_\phi(s) \approx V^\pi(s)$（评论家），然后用它来估计优势。

    第 1 步，把 $Q^\pi$ 展开一步（贝尔曼方程，第 02 课）：$Q^\pi(s_t,a_t) = \mathbb{E}\bigl[r_{t+1} + \gamma V^\pi(s_{t+1}) \mid s_t,a_t\bigr]$。

    第 2 步，代入式 (3)：$A^\pi(s_t,a_t) = \mathbb{E}\bigl[r_{t+1} + \gamma V^\pi(s_{t+1}) - V^\pi(s_t) \mid s_t,a_t\bigr]$。

    第 3 步，去掉期望、把 $V^\pi$ 换成评论家 $V_\phi$，得到一个**单样本**估计——它正是第 05 课的 TD 误差：

    $$
    \delta_t = r_{t+1} + \gamma\,(1-d_{t+1})\,V_\phi(s_{t+1}) - V_\phi(s_t) \tag{5}
    $$

    $d_{t+1} = 1$ 表示 $s_{t+1}$ 是**终止**状态（杆倒了、车到了路口），之后没有奖励，不再自举。

    **算一个数**：$\gamma = 0.9$，$r = 1$，评论家给 $V(s_t) = 10$、$V(s_{t+1}) = 9$：$\delta_t = 1 + 0.9\times 9 - 10 = @d0@$。
    比"预想"的差了一点点，这一步的动作会被轻微地"扣分"。

    如果评论家完全准确（$V_\phi = V^\pi$），上面的第 2 步说明 $\mathbb{E}[\delta_t\mid s_t,a_t] = A^\pi(s_t,a_t)$：**TD 误差是优势的无偏估计**。
    它只含一个随机奖励和一个随机的下一状态，方差比整局回报 $G_t$ 小得多。
    但评论家永远只是近似；不准的时候 $\delta_t$ 就有偏差，第 9 步会精确算出偏多少。
    """),
    pp.Callout("warn", "注意：截断不是终止",
               "CartPole 坚持满 500 步、Acrobot 满 500 步时，环境返回的是 `truncated=True`（时间到了被截断），不是 `terminated`。"
               "这时车/杆还好好的，后面本来还有奖励，所以式 (5) 要照样用 $V_\\phi(s_{t+1})$ 自举，而且要用**真实的最后一个观测**"
               "（而不是自动重置后的新初始观测）。第 08 课的 DQN 有同样的问题。"),
    T(r"""
    ### 第 6 步：评论家怎么学

    评论家就是第 05、07 课的价值估计，做一次回归：

    $$
    L_{\text{critic}}(\phi) = \frac{1}{B}\sum_{i=1}^{B} \tfrac12\bigl(\hat R_i - V_\phi(s_i)\bigr)^2 ,\qquad \hat R_i = \hat A_i + V_\phi(s_i) \tag{6}
    $$

    目标 $\hat R_i$ 当常数（半梯度，第 07 课）。用式 (5) 的 $\delta$ 当优势时，$\hat R = r + \gamma V_\phi(s')$，就是 TD(0) 的目标；
    下面用 GAE 时，$\hat R$ 就是第 06 课的 **λ-回报**。

    这样就有了一个循环：评论家越准，优势估计越准，演员改进得越好；演员一变，$V^\pi$ 也跟着变，评论家又要追。
    这和 PID 调参时"被控对象一直在变"有点像——所以评论家最好学得比演员快一些、准一些（第 6 节失效模式二会看到它跟不上时的样子）。
    本课两个网络各自独立（不共享隐藏层），用同一个 Adam 优化器，评论家损失乘系数 $c_v = @vf@$。
    """),
    T(r"""
    ### 第 7 步：多看几步——n 步优势

    第 5 步的 TD 误差只看 1 步就靠评论家自举。和第 06 课一样，可以多看几步再自举，得到 **n 步优势**：

    $$
    \hat A_t^{(n)} = r_{t+1} + \gamma r_{t+2} + \cdots + \gamma^{n-1} r_{t+n} + \gamma^n V_\phi(s_{t+n}) - V_\phi(s_t) \tag{7}
    $$

    它和 TD 误差有一个漂亮的关系。把 $\delta_t, \delta_{t+1}, \ldots$ 按 $1, \gamma, \gamma^2, \ldots$ 加权求和：

    第 1 步，写出前两项：$\delta_t + \gamma\delta_{t+1} = \bigl[r_{t+1} + \gamma V(s_{t+1}) - V(s_t)\bigr] + \gamma\bigl[r_{t+2} + \gamma V(s_{t+2}) - V(s_{t+1})\bigr]$。

    第 2 步，$+\gamma V(s_{t+1})$ 和 $-\gamma V(s_{t+1})$ 抵消：$= r_{t+1} + \gamma r_{t+2} + \gamma^2 V(s_{t+2}) - V(s_t) = \hat A_t^{(2)}$。

    第 3 步，继续加到第 $n$ 项，每次中间的 $V$ 都两两抵消（像望远镜一节节收起来，叫"裂项相消"）：

    $$
    \hat A_t^{(n)} = \sum_{k=0}^{n-1} \gamma^k\,\delta_{t+k}.
    $$

    $n$ 的取舍很直观：$n$ 越大，评论家的值 $V_\phi(s_{t+n})$ 被乘上 $\gamma^n$、影响越小（**偏差越小**），
    但式子里随机的奖励越多（**方差越大**）。$n \to \infty$（直到一局结束）时就是 $G_t - V_\phi(s_t)$，即 REINFORCE + 基线。
    """),
    T(r"""
    ### 第 8 步：GAE——把所有 n 步优势按比例混起来

    选一个 $n$ 是"硬切"。第 06 课的 λ-回报给了另一个办法：把所有 $n$ 按几何级数加权平均。
    **广义优势估计**（generalized advantage estimation，GAE）对优势做同样的事：

    $$
    \hat A_t^{\text{GAE}(\gamma,\lambda)} = (1-\lambda)\sum_{n=1}^{\infty}\lambda^{n-1}\,\hat A_t^{(n)} = \sum_{k=0}^{\infty} (\gamma\lambda)^k\,\delta_{t+k} \tag{8}
    $$

    权重 $(1-\lambda), (1-\lambda)\lambda, (1-\lambda)\lambda^2, \ldots$ 加起来正好是 1（等比数列求和 $(1-\lambda)\cdot\frac{1}{1-\lambda} = 1$）。
    第二个等号是怎么来的？我们数一数 $\delta_{t+k}$ 一共出现了几次、带什么系数。

    第 1 步，由第 7 步，$\hat A_t^{(n)} = \sum_{k=0}^{n-1}\gamma^k\delta_{t+k}$。所以 $\delta_{t+k}$ 出现在所有 $n \ge k+1$ 的 $\hat A_t^{(n)}$ 里，每次系数都是 $\gamma^k$。

    第 2 步，把这些出现处的权重加起来：$(1-\lambda)\sum_{n=k+1}^{\infty}\lambda^{n-1}\cdot\gamma^k = (1-\lambda)\,\gamma^k\,\frac{\lambda^k}{1-\lambda} = (\gamma\lambda)^k$。

    第 3 步，所以 $\hat A_t^{\text{GAE}} = \sum_k (\gamma\lambda)^k\delta_{t+k}$。

    这个形式还能写成一个**倒着算的递推**（把 $k=0$ 那一项单独拿出来，剩下的提出一个 $\gamma\lambda$）：

    $$
    \hat A_t = \delta_t + \gamma\lambda\,(1 - \mathrm{end}_{t+1})\,\hat A_{t+1} \tag{9}
    $$

    $\mathrm{end}_{t+1} = 1$ 表示这一步之后一局结束了（终止**或**截断；伪代码和代码里记作 endₜ、`ends[t]`）：下一步属于新的一局，递推必须切断。代码就是从 rollout 的最后一步往前扫一遍，$O(T)$。

    两个端点：

    - $\lambda = 0$：$\hat A_t = \delta_t$，只看 1 步，全靠评论家（第 5 步）；
    - $\lambda = 1$：$\hat A_t = \sum_k\gamma^k\delta_{t+k} = G_t - V_\phi(s_t)$（裂项相消到底），全靠真实回报，就是 REINFORCE + 基线。

    **算一个数**：一局 3 步后终止，$r = [1, 1, 1]$，$V = [10, 9, 6]$，$\gamma = 0.9$。
    TD 误差：$\delta_0 = 1 + 0.9\times 9 - 10 = @d0@$，$\delta_1 = 1 + 0.9\times 6 - 9 = @d1@$，$\delta_2 = 1 + 0 - 6 = @d2@$（终止，不自举）。
    取 $\lambda = 0.5$（$\gamma\lambda = 0.45$），从后往前用式 (9)：$\hat A_2 = @g05_2@$，$\hat A_1 = @d1@ + 0.45\times(@g05_2@) = @g05_1@$，
    $\hat A_0 = @d0@ + 0.45\times(@g05_1@) = @g05_0@$。取 $\lambda = 1$：$\hat A_0 = G_0 - V_0 = (1 + 0.9 + 0.81) - 10 = @g1_0@$。
    同一个动作，λ = 0 时优势是 @d0@，λ = 1 时是 @g1_0@：后面几步的"坏消息"（评论家对 $s_2$ 太乐观）传回来了多少，由 λ 决定。
    """),
    pp.Figure(F.fig_gae_weights(), wide=True,
              caption="左：GAE 对每个 n 步优势的权重（黄色是 n ≥ 20 的全部尾巴）；右：等价地，对每个 TD 误差 δ 的权重 (γλ)ᵏ。"
                      "λ = 0 时只有 n = 1；λ = 1 时全部权重都在\"一直看到底\"那一项上。"),
    try_it("把 λ 从 0 拖到 1：左图的权重从\"全在 n=1\"逐渐摊平，最后全部压到尾巴上；右图里 δ 的权重衰减得越来越慢。"
           "再把 γ 换成 0.9，同样的 λ=0.95 下有效视野从约 17 步缩到约 7 步——γ 和 λ 一起决定\"看多远\"。"),
    pp.Callout("math", "数学小贴士：等比数列",
               "$1 + q + q^2 + \\cdots = \\frac{1}{1-q}$（$|q|<1$）。第 2 步里 $\\sum_{n=k+1}^{\\infty}\\lambda^{n-1} = \\lambda^k(1 + \\lambda + \\lambda^2 + \\cdots) = \\frac{\\lambda^k}{1-\\lambda}$。"
               "\"有效视野\" $\\frac{1}{1-\\gamma\\lambda}$ 也来自这里：权重 $(\\gamma\\lambda)^k$ 的总和。"),
    T(r"""
    ### 第 9 步：偏差从哪里来——一个精确的公式

    设评论家的误差是 $e(s) = V_\phi(s) - V^\pi(s)$，终止状态 $e = 0$。估计目标是 $Q^\pi(s_t,a_t) - V_\phi(s_t)$
    （演员用 $V_\phi$ 当基线，基线不改变期望，所以只要求把 $Q^\pi$ 那一部分估准）。

    第 1 步，把 $V_\phi = V^\pi + e$ 代入式 (5)：$\delta_k = \delta_k^{\text{真}} + \gamma\,e(s_{k+1}) - e(s_k)$，其中 $\delta^{\text{真}}$ 是用真 $V^\pi$ 算的 TD 误差。

    第 2 步，代入式 (8)，误差部分是 $\sum_k(\gamma\lambda)^k\bigl[\gamma e(s_{k+1}) - e(s_k)\bigr]$。把同一个 $e(s_j)$ 的系数合并：
    $e(s_0)$ 只有 $-1$；$j \ge 1$ 时来自第 $k=j-1$ 项的 $+\gamma(\gamma\lambda)^{j-1}$ 和第 $k=j$ 项的 $-(\gamma\lambda)^j$，合起来是 $\gamma^j\lambda^{j-1}(1-\lambda)$。

    第 3 步，真 TD 误差那部分的期望是 $Q^\pi - V^\pi$：$k=0$ 那一项的期望是 $Q^\pi(s_t,a_t) - V^\pi(s_t)$（第 5 步）；
    $k \ge 1$ 的项里动作按 $\pi$ 选，$\mathbb{E}_{a\sim\pi}[Q^\pi(s,a)] = V^\pi(s)$，所以期望都是 0。目标是 $Q^\pi - V^\pi - e(s_0)$。相减，$-e(s_0)$ 正好抵消：

    $$
    \mathbb{E}\bigl[\hat A_t^{\text{GAE}}\bigr] - \bigl(Q^\pi(s_t,a_t) - V_\phi(s_t)\bigr) = (1-\lambda)\sum_{j=1}^{\infty}\gamma^j\lambda^{j-1}\;\mathbb{E}\bigl[e(s_{t+j})\bigr] \tag{10}
    $$

    读这个式子：

    - $\lambda = 1$：系数 $(1-\lambda) = 0$，**无偏**，不管评论家多不准；
    - $\lambda = 0$：偏差 $= \gamma\,\mathbb{E}[e(s_{t+1})]$，评论家在下一状态错多少，优势就偏多少；
    - 评论家完全准确（$e \equiv 0$）：任何 λ 都无偏，这时 λ 越小方差越小，**λ = 0 最好**。
    """),
    T(r"""
    ### 第 10 步：方差与折中

    方差的直觉同第 7 步：$\hat A^{\text{GAE}}$ 是 $\delta$ 的加权和，λ 越大，后面越多的 $\delta$（各带着随机的奖励和状态转移）权重越大，方差越大。
    第 5 节 (a) 图在单车道上精确地量出了这两件事（偏差用状态分布递推精确算，方差用 2000 条轨迹估计）：

    - 评论家准确（κ = 0）、$\gamma = 0.95$：偏差处处为 0，均方误差最小的 $\lambda^* = @k0_star@$；从 λ = 0 到 λ = 1，方差涨了 @var_ratio@ 倍；
    - 评论家有中等误差（κ = 0.2）：λ = 0 的偏差² 是 @k2_bias0@，均方误差 @k2_mse0@；λ = 1 无偏但均方误差 @k2_mse1@；
      最好的是中间的 $\lambda^* = @k2_star@$，均方误差 @k2_msestar@；
    - 评论家很差（κ = 0.5）：$\lambda^* = @k5_star@$，再往 λ = 0 靠，偏差就占了大头。

    所以**λ 的最优值取决于评论家有多准**。训练初期评论家很差，训练后期较准；实践中取一个折中的常数，最常见的是 $\lambda = 0.95$。
    """),
    T(r"""
    ### 第 11 步：熵正则——别太早"认死理"

    策略梯度有一个坏习惯：一旦某个动作的优势碰巧为正，它的概率就被调高，于是它被采到得更多、又被调得更高……
    策略可能很早就变成几乎确定的，再也不尝试别的动作（相当于 ε-greedy 里 ε 过早降到 0）。
    解决办法是在损失里奖励"不确定"：策略的**熵**

    $$
    \mathcal{H}\bigl(\pi_\theta(\cdot\mid s)\bigr) = -\sum_a \pi_\theta(a\mid s)\log\pi_\theta(a\mid s),
    \qquad L = L_{\text{actor}} + c_v\,L_{\text{critic}} - c_{\text{ent}}\,\bar{\mathcal{H}} \tag{11}
    $$

    熵在均匀分布时最大（两个动作时是 $\ln 2 = @ln2@$ nats），确定性策略时为 0。损失里**减去** $c_{\text{ent}}\bar{\mathcal H}$，
    梯度下降就会把策略往"更随机"推一点，和演员项拉锯。$c_{\text{ent}}$ 太大，策略被按在接近均匀随机，学不到东西；太小，可能过早收敛到次优。
    本课默认 $c_{\text{ent}} = @ent@$。第 4 步的例子里，网络刚初始化，策略接近均匀，熵 $= @lent@$，几乎就是 $\ln 2$。
    """),
    pp.Callout("key", "第 3 节要点",
               "① 用 $Q^\\pi$ 代替 $G_t$、用 $V^\\pi$ 当基线，得到优势 $A = Q - V$，梯度期望不变、方差变小。"
               "② TD 误差 $\\delta$ 是优势的一步估计；n 步优势是 $\\delta$ 的 $\\gamma^k$ 加权和；GAE 是 $\\delta$ 的 $(\\gamma\\lambda)^k$ 加权和。"
               "③ 偏差公式 (10)：λ=1 无偏，λ 越小越依赖评论家；方差随 λ 增大。④ 总损失 = 演员 + $c_v$·评论家 − $c_{\\text{ent}}$·熵。"),
)

# ===========================================================================
# 4 算法与实现
# ===========================================================================
page.section(
    "algorithm",
    T("""
    ### A2C：同步并行的 Actor-Critic

    把第 3 节拼起来，就是 **A2C**（advantage actor-critic）。\"同步并行\"指：同时开 $N$ 个环境副本，
    用同一个策略让它们**一起**各走 $T$ 步，凑成一个 $N\\times T$ 的 batch，做一次梯度更新，然后接着走。
    这样做有两个好处：一是一个 batch 里的样本来自 $N$ 个不同的局，相关性比单个环境的连续 $N T$ 步小（第 08 课讲过相关样本的坏处）；
    二是同样的环境步数里，可以更频繁地更新——不用等一局结束。

    （它的前身 A3C 是\"异步\"的：多个线程各自算梯度、异步地写到共享参数上。后来发现同步版本一样好、更简单、更容易用 GPU，于是 A2C 成了标准写法。）
    """),
    pp.Steps([
        ("采样", T("$N = @N@$ 个环境同步各走 $T = @Tn@$ 步，记录 $(s_t, a_t, r_{t+1}, s_{t+1}, \\text{terminated}, \\text{truncated})$。一局结束的环境自动重置，接着走。")),
        ("评论家打分", "对所有 $s_t$ 和真实的下一观测 $s_{t+1}$ 算 $V_\\phi$，按式 (5) 得到 TD 误差。"),
        ("GAE", "从 $t = T-1$ 往前用式 (9) 递推得到 $\\hat A_t$，回归目标 $\\hat R_t = \\hat A_t + V_\\phi(s_t)$；rollout 最后一步用 $V_\\phi(s_T)$ 自举。"),
        ("更新", T("按式 (11) 算总损失，一次梯度下降（Adam，学习率 @lr@，梯度范数裁剪到 @clip@），然后把这批数据**扔掉**（同策略）。")),
    ]),
    pp.Pseudo(
        """
        输入：并行环境数 N，rollout 长度 T，折扣 γ，GAE 参数 λ，系数 c_v、c_ent，学习率 α
        初始化演员 π_θ、评论家 V_φ；N 个环境各自 reset，得到 s⁽¹⁾…s⁽ᴺ⁾
        repeat 直到用完环境步数:
            for t = 0 … T−1:                                  ← N 个环境同步走
                aₜ ~ π_θ(·|sₜ)（N 个一起采样）
                执行 aₜ，得到 rₜ₊₁、s'ₜ₊₁（真实下一观测）、termₜ、truncₜ
                endₜ ← termₜ 或 truncₜ；结束的环境自动 reset
            δₜ ← rₜ₊₁ + γ (1 − termₜ) V_φ(s'ₜ₊₁) − V_φ(sₜ)   ← 式 (5)，截断照样自举
            end_{T−1} ← 真                                     ← rollout 末尾切断递推
            Â_{T−1} ← δ_{T−1}；for t = T−2 … 0: Âₜ ← δₜ + γλ (1 − endₜ) Âₜ₊₁   ← 式 (9)
            R̂ₜ ← Âₜ + V_φ(sₜ)
            L ← −mean(log π_θ(aₜ|sₜ) Âₜ) + c_v · mean(½ (R̂ₜ − V_φ(sₜ))²) − c_ent · mean(H(π_θ(·|sₜ)))   ← 式 (4)(6)(11)
            (θ, φ) ← (θ, φ) − α ∇L（梯度范数裁剪）
        """,
        title="A2C + GAE",
    ),
    pp.Figure(F.fig_rollout(), wide=True,
              caption=T("CartPole 上随机策略的一次真实 rollout（N = 4、T = 40）：同一种颜色是同一局，红叉处杆倒了（这一次共 @ro_term@ 处）。"
                        "GAE 在每一行里从右往左递推，遇到红叉就切断；最右边一列不是一局的结束，而是用评论家的 V(s_T) 自举。")),
    T("""
    下面逐段对照伪代码看 `rlcourse/algos/actor_critic.py`。默认超参数：$N = @N@$、$T = @Tn@$（每次更新 @NT@ 个样本）、
    $\\gamma = @gamma@$、$\\lambda = @lam@$、学习率 @lr@、$c_v = @vf@$、$c_{\\text{ent}} = @ent@$、梯度范数裁剪 @clip@、
    两个隐藏层各 64 个 tanh 单元，共 @steps@ 个环境步（约 @n_upd@ 次更新）。

    **第一段：GAE**，对应式 (5) 和式 (9)。输入可以是 $(T,)$ 也可以是 $(T, N)$，一次处理所有并行环境：
    """),
    pp.CodeFile("rlcourse/algos/actor_critic.py", snippet="gae", collapsed=False),
    """
    `terminated` 只影响"要不要自举"（乘在 `next_values` 上），`ends` 只影响"递推要不要切断"（乘在 `running` 上）——
    两者分开，正是截断和终止的区别。

    **第二段：同步多环境**。为了让读者看清楚，这里没有用 gymnasium 的 `SyncVectorEnv`，而是手写一个最小版本。
    关键是 `step` 返回的 `next_obs` 是**真实的下一观测**（一局结束时就是最后那个观测），而 `self.obs` 已经换成新一局的初始观测：
    """,
    pp.CodeFile("rlcourse/algos/actor_critic.py", snippet="vecenv"),
    """
    **第三段：网络**。演员和评论家是两个独立的 MLP（复用公共的 `mlp`）。演员最后一层用很小的增益初始化，开始时策略接近均匀分布、熵接近最大：
    """,
    pp.CodeFile("rlcourse/algos/actor_critic.py", snippet="net"),
    """
    **第四段：损失**，对应式 (4)、(6)、(11)。注意 `advantages` 和 `returns` 都是从 numpy 算好传进来的，天然不带梯度：
    """,
    pp.CodeFile("rlcourse/algos/actor_critic.py", snippet="loss", collapsed=False),
    """
    **第五段：训练循环**，对应伪代码的 repeat 块：
    """,
    pp.CodeFile("rlcourse/algos/actor_critic.py", snippet="a2c", collapsed=False),
    """
    **对照：REINFORCE + 基线**。为了公平比较，第 10 课的 REINFORCE 在这里用**同一套网络和损失**重写了一遍，
    唯一的区别是优势怎么估：等整局结束，相当于 GAE 取 λ = 1、并且 rollout 不截断。每次更新至少用 128 步（与 A2C 每次更新的样本数相同），但必须是完整的局：
    """,
    pp.CodeFile("rlcourse/algos/actor_critic.py", snippet="reinforce"),
    pp.Callout("warn", "注意：rollout 末尾不是一局的结束",
               "代码里 `end_buf[-1] = True` 只是让递推在 rollout 末尾停下，并**不**代表终止：`term_buf[-1]` 保持原样，"
               "所以最后一步仍然用 $V_\\phi(s_T)$ 自举。把它误写成 terminated，相当于告诉评论家\"每 16 步世界就结束一次\"，"
               "价值会被系统性地低估。"),
    pp.Callout("note", "为什么不做优势标准化",
               "很多实现（包括下一课的 PPO）会把一个 batch 的 $\\hat A$ 减均值、除以标准差。它能让学习率对奖励尺度不那么敏感，"
               "但会改变优势的含义（全部动作里总有一半被判为\"差\"）。本课为了让公式和代码一一对应，没有做；第 12 课再讨论这个工程细节。"),
)

# ===========================================================================
# 5 交互仿真
# ===========================================================================
page.section(
    "simulation",
    T("""
    ### (a) 偏差与方差：在能精确求解的单车道上量一量

    第 2 节的单车道（@rc_n@ 格，打滑 @rc_slip@，奖励噪声 @rc_rs@，固定策略前进概率 @rc_p@）。我们人为做一个\"不准的评论家\"：
    $V_\\phi(s) = V^\\pi(s) + \\kappa\\cdot\\overline{|V^\\pi|}\\cdot z_s$，$z_s$ 是固定的标准正态随机数，κ 越大评论家越差。
    在全部 16 个 (状态, 动作) 起点上，分别计算 GAE(λ) 的**偏差²**（用状态分布递推精确算）和**方差**（2000 条轨迹），再取平均。
    """),
    pp.Figure(F.fig_bias_variance(), wide=True,
              caption="左：GAE(λ) 优势估计的偏差²、方差、均方误差随 λ 的变化，圆点是均方误差最小的 λ\\*。右：同一批样本上 n 步优势的同样三项。"
                      "估计目标是 Q(s,a) − V̂(s)，对 16 个起点取平均。"),
    try_it("先把 κ 拖到 0（评论家完全准确）：红线贴着 0，λ\\* = 0——评论家准的时候，只听评论家最好。"
           "再把 κ 慢慢加大：红线（偏差²）在 λ = 0 处抬起来、在 λ = 1 处始终为 0，λ\\* 往右移。"
           "最后把 γ 换成 0.99：黄线（方差）在 λ 接近 1 时陡然变高——视野越长，λ=1 的回报里累积的噪声越多。"),
    pp.Callout("key", "和公式对上",
               T("λ = 1 处偏差恒为 0，对应式 (10) 的系数 $(1-\\lambda)$；κ = 0 时任何 λ 偏差都为 0，也对应式 (10)。"
                 "右图里 n 步优势的 n 和 GAE 的 λ 扮演同样的角色，但 GAE 在 λ\\* 处的均方误差总是不高于最好的 n 步，评论家越差差距越大"
                 "（κ = 0.5、γ = 0.95：GAE 最低 @k5_msestar@，n 步最低 @k5_nbest@）：指数加权比硬截断更平滑。")),
    T("""
    ### (b) CartPole 上的 A2C：λ 与 γ

    下面是真实训练。CartPole：小车上立一根杆，每多立住一步 +1 分，杆倒下终止，满 500 步截断。
    每个设置 @ngrid@ 个 seed，各训练 @steps@ 个环境步；左图是训练时最近 20 局的平均回报（带探索的随机策略），
    右图是评论家的**解释方差** $1 - \\mathrm{Var}[\\hat R - V_\\phi] / \\mathrm{Var}[\\hat R]$：1 表示评论家完全预测了回归目标，0 表示和猜一个常数一样。
    """),
    pp.Figure(F.fig_lam_gamma(), wide=True,
              caption=T("A2C，N = @N@、T = @Tn@，@ngrid@ 个 seed：线 = 均值，带 = 最小~最大。灰色虚线是默认设置（λ = 0.95，γ = 0.99）。"
                        "指标栏的\"后 20% 训练回报\"是最后 20k 步的平均，\"最终贪心评估\"是训练结束后用 argmax 动作跑 10 局的平均。")),
    try_it("γ 保持 0.99，把 λ 拖到 0：学习明显变慢，全程平均回报只有 @lg0_auc@（默认 λ = 0.95 是 @lg95_auc@）——训练初期评论家几乎是随机的，"
           "λ = 0 时优势全靠它，偏差太大。再依次拖到 0.5、0.9：全程平均 @lg5_auc@、@lg9_auc@，逐步变好。"
           "λ = 1（REINFORCE 式的优势，但仍然每 16 步更新一次）是 @lg1_auc@，和 0.95 差不多。"
           "单看\"后 20%\"一栏会被 A2C 的大起大落干扰（见第 6 节失效模式一），全程平均更能反映样本效率。"
           "再把 γ 换成 0.9：折扣视野 1/(1−γ) 只剩约 10 步（δ 的有效视野 1/(1−γλ) 约 7 步），价值只有 10 左右，评论家很容易学（后半程解释方差约 @ev90_late@，"
           "而默认 γ = 0.99 前 40k 步都不超过 @ev99_early@），但它学的是一个\"短视\"的目标。"),
    T("""
    ### (c) 熵系数与并行环境数

    固定 λ = @lam@、γ = @gamma@，改熵系数和并行环境数 $N$（每个环境仍走 $T = @Tn@$ 步，所以每次更新的样本数是 $16N$）。
    注意总的环境步数是固定的：$N$ 越大，梯度更新次数越少（N = 1 时 @n1_upd@ 次，N = 16 时只有 @n16_upd@ 次），每次更新用的样本越多。
    """),
    pp.Figure(F.fig_ent_envs(), wide=True,
              caption=T("@ngrid@ 个 seed：线 = 均值，带 = 最小~最大。右图是策略的平均熵，2 个动作时最大值 ln 2 ≈ 0.69（黄色虚线）。"
                        "\"单次训练用时\"是本机在多任务并行负载下的实测，仅供相对比较。")),
    try_it("熵系数保持 0.01，把 N 从 16 拖到 1：出乎意料，N = 1 学得最快（全程平均 @n16_auc@ → @n1_auc@）——"
           "同样的环境步数，它做了 16 倍的梯度更新。可是看指标栏的用时：N = 1 要 @n1_wall@ s，N = 16 只要 @n16_wall@ s。"
           "然后在 N = 1 下把熵系数拖到 0.2：右图的熵停在 @n1e2_ent@（接近 ln 2），回报上不去（后 20% 平均 @n1e2@）；"
           "同样的熵系数在 N = 16 时却没事（@n16e2@）。"),
    T("""
    这两个现象值得多说两句。

    **并行环境买的主要是\"墙钟时间\"，不一定是样本效率。** 在 CartPole 这种便宜的小问题上，\"每个样本用来做多少次更新\"比\"每次更新有多准\"更要紧，
    所以 N = 1 的样本效率反而最高。但它在本机上的用时是 N = 16 的约 @n_wall_ratio@ 倍：每走一步都要做一次网络前向、每 16 步做一次反向传播，Python 和 PyTorch 的固定开销占了大头。
    N 个环境同步走时，一次前向就算出 N 个动作，换到 GPU 和慢速仿真器上，这个优势会大得多。
    所以实践中的选择是：在\"每秒能采多少样本\"和\"每个样本有多大用处\"之间平衡，而不是 N 越大越好。

    **熵项的作用要和演员项相比。** CartPole 的优势量级是几到几十，熵系数 0.01～0.2 的熵项相对演员项并不大，所以 N ≥ 4 时熵曲线差别不大
    （N = 8 时熵系数 0 和 0.2 的最终熵分别是 @n8e0_ent@ 和 @n8e2_ent@）。N = 1 时每次更新只有 16 个样本，演员项的梯度方向每次都不一样、前后互相抵消；
    熵项的梯度却**每次都指向\"更随机\"**，@n1_upd@ 次更新累积下来，就把策略按在了接近均匀的地方。
    熵系数不是一个可以脱离奖励尺度、batch 大小单独设定的数。
    """),
    T("""
    ### (d) 和 REINFORCE 比样本效率

    最后把 A2C（默认设置，@nseeds@ 个 seed）和第 10 课的 REINFORCE + 基线（同样的网络、损失、学习率，每次更新至少 128 步的完整局）放在一起。
    横轴都是环境步数——RL 里\"样本效率\"说的就是**用多少环境交互**达到某个水平。
    注意这里的 REINFORCE 已经是一个\"加强版\"：有学出来的基线 $V_\\phi$、有熵正则、有梯度裁剪、用 Adam，每次更新的样本数也和 A2C 相同。
    """),
    pp.Figure(F.fig_vs_reinforce(), wide=True,
              caption=T("左：CartPole，@nseeds@ 个 seed；黄色虚线是 195 分（传统的\"解决\"线）。右：Acrobot（双连杆摆，每步 −1，把末端甩过横线就结束，满 500 步截断），@ngrid@ 个 seed。"
                        "线 = 均值，带 = 最小~最大。")),
    T("""
    | CartPole（@nseeds@ 个 seed，@steps_k@ 步） | A2C（λ = @lam@） | REINFORCE + 基线 |
    |---|---|---|
    | 首次达到 195 分的环境步数（平均） | @cpa_hit@（@cpa_nhit@/@nseeds@ 个 seed 达到） | @cpr_hit@（@cpr_nhit@/@nseeds@ 个 seed 达到） |
    | 全程平均训练回报（学习曲线下面积） | @cpa_auc@ | @cpr_auc@ |
    | 后 20% 训练回报 | @cpa_last@ | @cpr_last@ |
    | 最终贪心评估（10 局） | @cpa_eval@ | @cpr_eval@ |
    | 单次训练用时 | @cpa_wall@ s | @cpr_wall@ s |

    结果比\"A2C 完胜\"要微妙：在 CartPole 上，A2C 前期涨得快一些（2 万步时最近 20 局平均 @cpa_early@ 对 @cpr_early@），
    首次达到 195 分也稍早，但到训练后期两者差不多，REINFORCE 的最终贪心评估甚至更高。原因是 CartPole 一开始每局只有二十来步，
    REINFORCE 凑够一批完整的局很快，\"要等一局结束\"的代价不大。

    Acrobot 就完全不同了：随机策略几乎每局都要走满 500 步，每步 −1。REINFORCE 每次更新都要等至少一整局，100k 步里只有约 @acr_ep@ 局、
    同样数量级的更新次数，而且 500 步的回报里噪声巨大——@ngrid@ 个 seed 都没有学会（达到 −100 的 seed 数：@acr_nhit@）。
    A2C 每 @NT@ 步就更新一次、靠评论家自举，不必等一局结束，3 个 λ 的回报都明显离开了 −500
    （达到 −100 的 seed 数：λ = 0 为 @ac0_nhit@/@ngrid@，λ = 0.95 为 @ac95_nhit@/@ngrid@，λ = 1 为 @ac1_nhit@/@ngrid@）。**局越长、奖励越稀，Actor-Critic 的优势越明显。**
    """),
    pp.Figure(F.fig_acrobot_lambda(),
              caption=T("Acrobot 上不同 λ 的 A2C，@ngrid@ 个 seed。全程平均回报：λ = 0 为 @ac0_auc@，λ = 0.95 为 @ac95_auc@，λ = 1 为 @ac1_auc@；REINFORCE 为 @acr_auc@。")),
    T("""
    另一个有意思的差别：一开始策略是随机的，Acrobot 一局要走满 500 步，奖励**处处都是 −1**。
    截断时照样自举（观测里也没有时间），所以评论家要学的价值几乎处处是同一个常数 $-1/(1-\\gamma) = -100$，非常简单，很快就学得不错，λ = 0 的偏差并不大，反而因为方差小而占便宜。
    这正好是 (a) 图里\"κ 小 → λ\\* 小\"的情形。**没有一个对所有问题都最好的 λ**，0.95 是一个\"大多数时候不会太差\"的默认值。
    """),
)

# ===========================================================================
# 6 调参与失效模式
# ===========================================================================
page.section(
    "tuning",
    T("""
    ### 敏感性汇总（CartPole，@ngrid@ 个 seed 平均）

    | 改动（其余保持默认） | 全程平均回报 | 后 20% 训练回报 | 现象 |
    |---|---|---|---|
    """ + "\n".join("    " + x for x in [
        lg_row("默认：λ = 0.95，γ = 0.99，$c_{\\text{ent}}$ = 0.01，N = 8", 0.95, 0.99),
        lg_row("λ = 0（纯 TD 误差）", 0.0, 0.99, "早期评论家不准，偏差大，学得最慢"),
        lg_row("λ = 0.5", 0.5, 0.99),
        lg_row("λ = 0.9", 0.9, 0.99),
        lg_row("λ = 1（整段回报，仍每 16 步更新）", 1.0, 0.99, "无偏，方差大；在 CartPole 上和 0.95 差不多"),
        lg_row("γ = 0.9（λ = 0.95）", 0.95, 0.9, "折扣视野 1/(1−γ) 约 10 步"),
        lg_row("γ = 0.97（λ = 0.95）", 0.95, 0.97),
        ee_row("$c_{\\text{ent}}$ = 0", 0.0, 8, "CartPole 上不需要额外探索"),
        ee_row("$c_{\\text{ent}}$ = 0.05", 0.05, 8),
        ee_row("$c_{\\text{ent}}$ = 0.2", 0.2, 8, "N = 8 时影响不大；N = 1 时策略被按在均匀附近"),
        ee_row("N = 1", 0.01, 1, "更新次数 8 倍，样本效率最高，墙钟最慢"),
        ee_row("N = 4", 0.01, 4),
        ee_row("N = 16", 0.01, 16, "更新次数只有一半，几档 N 里学得最慢"),
    ]) + """
    """),
    pp.Cards([
        ("λ 太小", "优势几乎全靠评论家。训练初期评论家是随机初始化的，偏差（式 10）很大，演员被\"错误的点评\"带着走。"),
        ("λ 太大", "接近 REINFORCE：无偏，但方差大，需要更多样本；γ 接近 1、一局又很长时尤其明显。"),
        ("γ 太小", "评论家和演员都只看几步之后。CartPole 里\"杆在慢慢歪\"的后果要几十步后才显现，γ = 0.9 的视野只有约 10 步。"),
        ("熵系数太大", T("熵项压过演员项，策略停在接近均匀随机，熵停在 @n1e2_ent@、接近 ln 2（(c) 图 N = 1、熵系数 0.2）。熵系数的合适大小和奖励尺度、batch 大小有关。")),
        ("熵系数为 0", "在 CartPole 这种简单问题上影响不大；在需要持续探索的问题上，策略可能过早变成确定性的、卡在次优。"),
        ("并行环境数", "固定环境步数时，N 小 → 更新多、样本效率高，但墙钟慢、每个 batch 噪声大，对熵系数等超参数更敏感；"
                     "N 大 → 吞吐高、梯度准，但更新次数少。CartPole 上 N = 1 样本效率最高、N = 16 最低。"),
    ], columns=2),
    T("""
    ### 失效模式一：学会了又掉下来

    看 (b)、(d) 图的范围带（最小~最大，由单个 seed 的大起大落撑开）：单个 seed 的 A2C 在 CartPole 上常常冲到四五百分，又掉回一两百。这不是 bug，而是\"同策略 + 一次大步更新\"的老毛病：
    某一次更新步子迈大了，策略变差；变差的策略采到的数据又是\"差\"的，评论家要重新追，演员靠着不准的评论家再更新……
    REINFORCE 也有同样的问题。下一课的 PPO 正是为了解决它：限制每次更新让策略变化多少（信赖域），并且同一批数据多用几次。
    """),
    T("""
    ### 失效模式二：评论家拖后腿

    (b) 图右边的解释方差（默认 γ = 0.99）在前 40k 步里一直接近 0（3 个 seed 平均不超过 @ev99_early@），之后才升起来：在这之前评论家几乎没比\"猜一个常数\"好多少。
    原因之一是尺度：γ = 0.99 时 CartPole 的价值是几十，而评论家从 0 起步，Adam 每次更新每个参数只挪动约一个学习率（@lr@），
    输出要几百次更新才爬得上去，一直在追一个移动的目标；γ = 0.9 时价值只有 10 左右，后半程解释方差约 @ev90_late@。
    评论家跟不上时，λ 小的设置吃亏最大（它的优势全靠评论家）。
    常见的补救：评论家学习率比演员大（或损失系数 $c_v$ 大）；用更大的 λ；把奖励缩放到 O(1) 的量级，让价值不要太大（第 12 课的“奖励缩放”就是这样做的）。
    另一个常见错误是让演员和评论家**共享**隐藏层而 $c_v$ 太大：评论家的梯度压过演员的梯度，共享特征只为预测价值服务。本课用两个独立网络，避开了这个问题。
    """),
    T("""
    ### 失效模式三：把截断当成终止

    如果把 CartPole 满 500 步的截断当成终止（$d = 1$），评论家会学到\"在第 500 步附近价值突然变成 0\"——可是观测里根本没有\"时间\"，
    同样的状态在第 100 步和第 499 步看起来一模一样，评论家只能学一个折中的错误值。
    策略越好、越常坚持到 500 步，这个错误的影响越大。练习 **6.** 让你亲手试一试。
    """),
    pp.Callout("warn", "注意：只看一个 seed 下结论",
               "A2C 的曲线方差很大：同样的设置，3 个 seed 的最终回报可能从一百多到五百。本课每个设置只有 3～5 个 seed，"
               "表里相邻两档的差别有不少在噪声范围内——要看趋势（λ = 0 明显差、N = 1 时熵系数 0.2 明显差、N = 16 学得慢），不要纠结个位数。"),
)

# ===========================================================================
# 7 工程实践
# ===========================================================================
page.section(
    "production",
    T("""
    ### GAE 几乎无处不在

    今天直接用 A2C 的场合不多了，但它的两个部件是几乎所有同策略深度 RL 的标配：
    **同步并行环境**和 **GAE**。下一课的 PPO（机器人、游戏、大语言模型 RLHF 里最常用的算法）就是\"A2C + 裁剪目标 + 同一批数据多轮小批量更新\"，
    GAE 的默认值几乎总是 $\\lambda = 0.95$、$\\gamma = 0.99$——你会在 Stable-Baselines3、CleanRL、Isaac Lab 等库的 PPO 默认配置里一再看到这两个数。

    自动驾驶研究里，并行环境的意义更大：仿真器（CARLA、highway-env、各家自研的日志回放仿真）一步往往要几毫秒到几十毫秒，
    比 CartPole 慢上百倍，所以要开很多个仿真实例同步采样，GPU 上一次前向算出所有实例的动作。
    这时\"一个 batch 里有多少个独立场景\"（N）比\"每个场景连续走多少步\"（T）更影响训练稳定性。
    """),
    pp.Callout("prod", "工程经验：时间上限与截断",
               "驾驶仿真几乎都有时间上限（一个场景 20 s、30 s）。到时间结束的场景要按**截断**处理，用最后一帧的价值自举；"
               "只有碰撞、驶出道路、到达目的地才是终止。如果到时间就判终止，评论家会觉得\"开到第 30 s 世界就结束了\"，"
               "给出的价值和时间有关、却又看不到时间，优势就会有系统偏差。另一个做法是把\"剩余时间\"放进观测。"),
    T("""
    ### 评论家和经典 PnC 里的"代价函数"

    评论家 $V_\\phi(s)$ 估计的是\"从这里开始、按当前策略走下去的累计回报\"。在最优控制里，它的对应物是**值函数 / cost-to-go**：
    LQR 的 $x^\\top P x$ 就是一个精确的\"评论家\"，HJB 方程就是连续时间的贝尔曼方程（见 classic-pnc 第 15 课）。
    MPC 在有限时域上优化，时域末端的**终端代价**本质上是在估计\"时域之后还要付出多少\"——这正是 n 步优势里 $\\gamma^n V(s_{t+n})$ 那一项扮演的角色。

    所以 GAE 的 λ 在 PnC 的语言里也有一个对应：**MPC 的预测时域长短和终端代价准不准之间的权衡**。终端代价很准时，短时域就够了（λ 小）；
    终端代价粗糙时，要靠更长的时域把误差\"折扣掉\"（λ 大），代价是对模型误差和扰动更敏感（方差）。
    classic-pnc 第 49 课把 RL 和经典 PnC 放在同一个停车任务上对比，可以对照着读。
    """),
    pp.Callout("prod", "工程经验：A2C 类算法上线前要盯的曲线",
               "① 训练回报和贪心评估分开画，多 seed；② 策略熵：降得太快说明过早收敛，一直不降说明熵系数太大或优势全是噪声；"
               "③ 评论家的解释方差：长期 ≤ 0 说明评论家没学会，λ 小的设置会被它拖累；④ 优势和回报的数值范围：奖励尺度变了（比如改了碰撞惩罚），"
               "熵系数和学习率往往要跟着调；⑤ 梯度范数（裁剪前），突然变大往往是评论家目标出了问题（例如截断处理错了）。"),
    T("""
    ### 在换道、跟车这类问题上

    第 08 课的 DQN 适合离散的元动作（换道 / 保持 / 加减速）。Actor-Critic 的策略头可以换成高斯分布，直接输出连续的加速度或方向盘转角，
    这是它比 DQN 灵活的地方；第 13、14 课的 DDPG/TD3/SAC 也属于 Actor-Critic 家族，只是评论家换成了 $Q$、可以离策略地用回放。
    量产系统里，学到的策略同样要经过规则和安全层（第 17 课），并与 ACC/MPC 基线在同一组场景上对比（见 classic-pnc 第 49 课）。
    """),
)

# ===========================================================================
# 8 练习与延伸阅读
# ===========================================================================
page.section(
    "exercises",
    T("""
    ### 本课小结

    1. 策略梯度里把回报 $G_t$ 换成 $Q^\\pi$、再减去基线 $V^\\pi$，得到**优势** $A = Q - V$：梯度期望不变，方差变小。
    2. 评论家 $V_\\phi$ 一步估计优势就是 **TD 误差** $\\delta_t = r + \\gamma V_\\phi(s') - V_\\phi(s)$；评论家准确时无偏，不准时有偏。
    3. **GAE(λ)** = n 步优势的指数加权平均 = $\\sum_k(\\gamma\\lambda)^k\\delta_{t+k}$，倒着递推 $O(T)$。偏差 ∝ $(1-\\lambda)$ × 评论家误差，方差随 λ 增大；
       最优 λ 取决于评论家有多准（单车道上 κ = 0 时 λ\\* = @k0_star@，κ = 0.2 时 λ\\* = @k2_star@）。
    4. **A2C** = N 个环境同步走 T 步 → GAE → 演员 + 评论家 + 熵三项损失一次更新。CartPole 上首次达到 195 分平均用 @cpa_hit@ 步（REINFORCE + 基线 @cpr_hit@ 步），
       差距不大；在局很长的 Acrobot 上，REINFORCE 100k 步内一直停在 −500，A2C 的三种 λ 都学到了明显更好的策略。
    5. 终止才不自举；截断和 rollout 末尾都要用 $V_\\phi$ 自举。A2C 仍会\"学会又掉下来\"——下一课的 PPO 用裁剪的目标限制每次更新的步子。
    """),
    """
    ### 练习一：确认理解

    **1.** 某状态下两个动作，策略概率 $[0.3, 0.7]$，$Q^\\pi = [4, 6]$。求 $V^\\pi$ 和两个动作的优势，并验证优势按策略加权的平均为 0。
    """,
    answer("$V = 0.3\\times4 + 0.7\\times6 = 5.4$；$A = [4-5.4,\\ 6-5.4] = [-1.4,\\ 0.6]$；$0.3\\times(-1.4) + 0.7\\times0.6 = -0.42 + 0.42 = 0$。"),
    """
    **2.** $\\gamma = 0.99$，$r = 1$，$V_\\phi(s) = 50$，$V_\\phi(s') = 52$。求 TD 误差。如果 $s'$ 是终止状态呢？如果只是到了时间上限被截断呢？
    """,
    answer("非终止：$\\delta = 1 + 0.99\\times52 - 50 = 2.48$。终止：$\\delta = 1 - 50 = -49$。截断：仍是 $2.48$（用真实的最后一个观测 $s'$ 自举）。"),
    """
    **3.** $\\gamma = 0.99$，λ 分别取 0、0.9、0.95、1 时，GAE 里 $\\delta_{t+k}$ 的权重衰减到 0.1 以下大约需要多少步（$k$）？
    """,
    answer("解 $(\\gamma\\lambda)^k < 0.1$，即 $k > \\ln 0.1 / \\ln(\\gamma\\lambda)$。λ=0：$k=1$ 起就是 0；λ=0.9（γλ=0.891）：约 20 步；"
           "λ=0.95（γλ=0.9405）：约 38 步；λ=1（γλ=0.99）：约 230 步。"),
    """
    **4.** 用式 (10) 说明：为什么评论家对**所有**状态都高估同一个常数 $c$（$e(s) \\equiv c$，终止状态除外）时，λ = 0 的优势也是有偏的？偏多少？
    """,
    answer("λ = 0 时偏差 $= \\gamma\\,\\mathbb{E}[e(s_{t+1})]$。若 $s_{t+1}$ 不是终止状态，$e = c$，偏差 $= \\gamma c$，不为零。"
           "直觉：$\\delta = r + \\gamma(V+c) - (V+c) = \\delta^{\\text{真}} - (1-\\gamma)c$，再与目标里的 $-c$ 比较，得到 $\\gamma c$。"
           "常数误差在\"减基线\"时会抵消，但在\"自举\"时只被乘了 γ，抵消不干净。"),
    """
    **5.** 第 4 步的例子里，为什么 $L_{\\text{actor}}$ 的数值在训练中上下乱跳、甚至变成负数，并不说明训练出了问题？
    """,
    answer("$L_{\\text{actor}} = -\\text{mean}(\\log\\pi\\cdot\\hat A)$ 只是梯度恰好对的替代函数，它的数值依赖于这一批优势的正负和大小，"
           "而优势每个 batch 都在变（评论家也在变）。判断训练好坏要看回报、熵、解释方差，而不是演员损失的数值。"),
    """
    ### 练习二：动手实践

    **6.**（编程）在 `train_a2c` 里把 `term_buf[t]` 换成 `term_buf[t] | trunc`（把截断当终止），CartPole 上跑 3 个 seed、20 万步。
    和默认实现比较训练回报与解释方差。提示：差别要等策略经常坚持到 500 步以后才会出现。

    **7.**（编程）把 `end_buf[-1] = True` 改成同时 `term_buf[-1] = True`（rollout 末尾当终止）。T 分别取 5 和 64，各跑 3 个 seed。哪种 T 下坏得更厉害？为什么？

    **8.**（调参）在 (c) 图里找到 N = 1 的设置，再自己跑一组 N = 1、T = 128（每次更新同样 128 个样本，但来自同一个环境的连续 128 步）。
    和 N = 8、T = 16 比，谁更稳？这说明了什么？

    **9.**（编程）把演员和评论家改成共享前两层（一个 `mlp` 主干，两个线性头），$c_v$ 分别取 0.5 和 5，3 个 seed 比较。
    """,
    answer("**第 6 题**：把截断当终止后，坚持到 500 步的那些状态被要求价值为 0，评论家在\"好状态\"上被往下拉，解释方差下降，"
           "回报可能在接近 500 时反复掉下来。CartPole 前期很少满 500 步，所以前半段几乎看不出差别。"
           "\n\n**第 7 题**：T = 5 时每 5 步就\"终止\"一次，评论家学到的价值上限约为 $\\sum_{k<5}\\gamma^k \\approx 5$，远小于真实的几十上百，"
           "坏得更厉害；T = 64 时错误只影响每段的最后几步。"
           "\n\n**第 8 题**：两者每次更新的样本数和更新次数都相同，区别只在于样本来自 8 个不同的局，还是同一局的连续 128 步。"
           "预期 N = 8、T = 16 的曲线更平滑：样本相关性更小，和第 08 课经验回放打破相关性是同一个道理；N = 1、T = 128 还会让 GAE 在一段里看得更远。"
           "请用多个 seed 下结论——在 CartPole 这种简单问题上差别可能不大。对比 (c) 图里 N = 1、T = 16：那里赢在\"更新次数多\"，是另一回事。"
           "\n\n**第 9 题**：共享主干时 $c_v$ 太大，评论家的梯度主导共享特征，演员的学习变慢甚至变差；$c_v$ 太小，评论家学不好。"
           "这就是为什么很多实现对小问题用两个独立网络，对图像输入（必须共享卷积层）才共享。",
           summary="第 6～9 题提示"),
    """
    ### 练习三：思考题

    **10.** 第 5 节 (b) 图里 CartPole 上 λ = 0 明显最差，(d) 部分的 Acrobot 上 λ = 0 却不差。用式 (10) 和\"评论家学得快不快\"解释这个差别。

    **11.** 有人说：\"GAE 的 λ 和第 06 课 TD(λ) 的 λ 是同一个东西。\"你同意吗？它们分别用在哪里（演员还是评论家）？
    本课的评论家回归目标 $\\hat R = \\hat A + V$ 是不是 λ-回报？

    **12.** 自动驾驶的跟车任务里，碰撞是稀有事件（比如千分之一的局），碰撞惩罚 −100，平时每步奖励在 −0.1 左右。
    这样的奖励结构对评论家的学习、对 λ 的选择各有什么影响？你会怎样设计实验去验证？
    """,
    answer("**第 10 题**：偏差 ∝ $(1-\\lambda)\\,\\mathbb{E}[e(s')]$。Acrobot 前期每步都是 −1、几乎每局都满 500 步，截断又照样自举，价值几乎处处是同一个常数（约 $-1/(1-\\gamma) = -100$），"
           "评论家很快学准（$e$ 小），λ = 0 的偏差小、方差小，所以不差；CartPole 前期的回报取决于杆什么时候倒，和状态关系复杂，"
           "评论家学得慢（解释方差低），λ = 0 的偏差大。"
           "\n\n**第 11 题**：数学上是同一个指数加权：TD(λ) 的 λ-回报 $G^\\lambda_t = (1-\\lambda)\\sum_n\\lambda^{n-1}G_t^{(n)}$ 减去 $V(s_t)$ 就是 GAE 优势（权重之和为 1，所以 $G^\\lambda_t - V(s_t) = (1-\\lambda)\\sum_n\\lambda^{n-1}\\hat A_t^{(n)}$，正是式 (8) 的第一个等号）。"
           "TD(λ) 用它来学价值（评论家），GAE 用它来给演员打分。本课评论家的目标 $\\hat R = \\hat A^{\\text{GAE}} + V_\\phi$ 正是（rollout 内截断的）λ-回报，"
           "所以同一个 λ 同时控制了演员和评论家两边的偏差-方差。"
           "\n\n**第 12 题**：开放问题。稀有的大惩罚让回报分布极度偏斜：λ 大时，一次碰撞会让整段的优势剧烈波动（方差大）；λ 小时，要靠评论家先学会"
           "\"危险状态价值低\"，而危险状态很少被访问，评论家在那里很不准（偏差大）。可以考虑：奖励缩放/裁剪、把危险信号做成稠密的成本（如 TTC 惩罚）、"
           "对危险场景过采样、安全层兜底（第 17 课）。实验上可以在 `CarFollowingEnv` 上扫 λ 和碰撞惩罚，多 seed 看碰撞率和评论家在急刹场景的价值误差。",
           summary="第 10～12 题提示"),
    """
    ### 延伸阅读

    - R. S. Sutton, A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed., 2018，第 13.5 节（Actor-Critic）、第 12 章（λ-回报）。
    - J. Schulman, P. Moritz, S. Levine, M. Jordan, P. Abbeel, *High-Dimensional Continuous Control Using Generalized Advantage Estimation*, ICLR 2016.（GAE 的原始论文，本课第 8～10 步）
    - V. Mnih et al., *Asynchronous Methods for Deep Reinforcement Learning*, ICML 2016.（A3C，以及同步版本 A2C 的起点）
    - V. R. Konda, J. N. Tsitsiklis, *Actor-Critic Algorithms*, NeurIPS 1999.（Actor-Critic 的收敛性分析）
    - R. J. Williams, J. Peng, *Function Optimization using Connectionist Reinforcement Learning Algorithms*, Connection Science, 1991.（熵正则的早期用法）
    - Y. Wu, E. Mansimov, S. Liao, R. Grosse, J. Ba, *Scalable trust-region method for deep reinforcement learning using Kronecker-factored approximation*（ACKTR）, NeurIPS 2017；以及 OpenAI Baselines 关于 A2C 的博客（2017）。
    - S. Huang et al., *CleanRL: High-quality Single-file Implementations of Deep Reinforcement Learning Algorithms*, JMLR 2022.（单文件 A2C/PPO 参考实现）
    """,
)

if __name__ == "__main__":
    out = page.write()
    print("wrote", out, f"{os.path.getsize(out) / 1e6:.2f} MB", f"总用时 {time.time() - T0:.1f} s")
