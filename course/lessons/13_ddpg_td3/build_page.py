"""13 连续控制：DDPG 与 TD3。

运行：  make page LESSON=13_ddpg_td3
   或： env PYTHONPATH= ~/miniconda3/envs/rl-course/bin/python lessons/13_ddpg_td3/build_page.py
输出：  lessons/13_ddpg_td3/index.html

训练任务清单见 experiments.py（35 个配置 × 3 个 seed，4 进程并行，结果缓存在 .cache/13_ddpg_td3/）；
图在 figures.py；本文件只写正文。正文里的数字用 @名字@ 占位，由 figures.key_numbers() 算出后替换。
"""
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
COURSE = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(COURSE, "site"))
sys.path.insert(0, HERE)
import rl_page as pp  # noqa: E402

from rlcourse.common import set_torch_threads  # noqa: E402

set_torch_threads(1)

import experiments as X  # noqa: E402

T0 = time.time()
# 先在父进程还没有做任何 torch 计算时并行跑完训练（fork 安全），之后都从缓存读
print(f"[13] 训练（或读缓存）用时 {X.ensure_all():.0f} s", flush=True)

import figures as F  # noqa: E402
from rlcourse.algos.ddpg_td3_theory import ScalarLQ, propagation_time_constant  # noqa: E402

N = F.key_numbers()
print(f"[13] 汇总数字用时 {time.time() - T0:.0f} s", flush=True)


# ---------------------------------------------------------------------------
# 正文数字
# ---------------------------------------------------------------------------
def _m(x, f="{:.0f}"):
    x = np.asarray(x, dtype=float)
    return "—" if np.all(np.isnan(x)) else f.format(float(np.nanmean(x)))


def _r(x, f="{:.0f}"):
    x = np.asarray(x, dtype=float)
    return f"{f.format(np.nanmin(x))} ~ {f.format(np.nanmax(x))}"


V = {"nseed": str(len(X.SEEDS))}
for tag in ("p", "l"):
    for lab, key in (("DDPG", "dd"), ("TD3", "td"), ("双Q", "twin"), ("延迟", "delay"), ("平滑", "smooth"),
                     ("双Q+延迟", "twin_delay"), ("双Q+平滑", "twin_smooth"), ("延迟+平滑", "delay_smooth")):
        s = N[(tag, lab)]
        V[f"{tag}_{key}_final"] = _m(s["final"])
        V[f"{tag}_{key}_final_r"] = _r(s["final"])
        V[f"{tag}_{key}_auc"] = _m(s["auc"])
        V[f"{tag}_{key}_gap"] = _m(s["gap"], "{:+.1f}")
        V[f"{tag}_{key}_gap_r"] = _r(s["gap"], "{:+.1f}")
        V[f"{tag}_{key}_drop"] = _m(s["worst_drop"])
        V[f"{tag}_{key}_drop_max"] = f"{np.max(s['worst_drop']):.0f}"
s = N[("l", "TD3s")]
V["l_tds_final"], V["l_tds_final_r"], V["l_tds_auc"] = _m(s["final"]), _r(s["final"]), _m(s["auc"])
for noise in X.NOISES:
    for tau in X.TAUS:
        for algo in ("DDPG", "TD3"):
            s = N[("grid", algo, noise, tau)]
            k = f"g_{algo}_{noise:g}_{tau:g}".replace(".", "")
            V[k + "_final"] = _m(s["final"])
            V[k + "_auc"] = _m(s["auc"])
            V[k + "_gap"] = _m(s["gap"], "{:+.1f}")
            V[k + "_drop"] = f"{np.max(s['worst_drop']):.0f}"
            V[k + "_gap_seeds"] = "、".join("—" if np.isnan(x) else f"{x:+.1f}" for x in s["gap"])
ev = N["lane_eval"]
for name, key in (("DDPG", "dd"), ("TD3（σ=0.2）", "td"), ("TD3（σ=0.05）", "tds"), ("LQR", "lqr")):
    V[f"e_{key}_ret"] = f"{ev[name][0]:.1f}"
    V[f"e_{key}_off"] = f"{ev[name][1] * 100:.0f}%"
    V[f"e_{key}_ey"] = f"{ev[name][2]:.1f}"
    V[f"e_{key}_rate"] = f"{ev[name][3]:.2f}"
toy = N["toy"]
for sg in (0.2, 0.8):
    k = f"{sg:g}".replace(".", "")
    V[f"toy_single_{k}"] = f"{toy[sg]['single']:+.3f}"
    V[f"toy_double_{k}"] = f"{toy[sg]['double']:+.3f}"
    V[f"toy_clipped_{k}"] = f"{toy[sg]['clipped']:+.3f}"
    V[f"toy_regret_{k}"] = f"{toy[sg]['regret']:.3f}"
V["drop_delay_on"] = f"{np.mean([np.mean(N[('p', k)]['worst_drop']) for k in ('延迟', '双Q+延迟', '延迟+平滑', 'TD3')]):.0f}"
V["drop_delay_off"] = f"{np.mean([np.mean(N[('p', k)]['worst_drop']) for k in ('DDPG', '双Q', '平滑', '双Q+平滑')]):.0f}"
V["l_td_gap_end"] = f"{np.mean(N[('l', 'TD3')]['gap_end']):+.1f}"
V["l_td_lag_end"] = f"{abs(np.mean(N[('l', '延迟')]['gap_end'])):.1f}"
_lq = ScalarLQ(gamma=0.9)
V["lq_kstar"] = f"{_lq.optimal_k():.3f}"
V["tc99"] = f"{propagation_time_constant(0.99, 0.005):,.0f}"
V["tc90"] = f"{propagation_time_constant(0.9, 0.005):,.0f}"
_fig_tau, _tau_data = F.fig_tau_propagation()
_st, _q, _g = _tau_data["DDPG"]
V["g99_q_end"] = f"{_q[:, -1].mean():.1f}"
V["g99_g_end"] = f"{_g[:, -1].mean():.1f}"
_n = _st[-1] - X.BASE["LaneKeep"].start_steps
V["g99_theory"] = f"{0.97 / 0.01 * (1 - np.exp(-_n / propagation_time_constant(0.99, 0.005))):.1f}"
_st, _q, _g = _tau_data["TD3"]
V["g99_td_q_end"] = f"{_q[:, -1].mean():.1f}"


def T(text):
    """把 @名字@ 换成 V 里的数字；有漏掉的占位符就报错。"""
    out = text
    for k, v in V.items():
        out = out.replace(f"@{k}@", v)
    left = re.findall(r"@[A-Za-z_0-9]+@", out)
    if left:
        raise KeyError(f"未替换的占位符：{left}")
    return out


def Fig(layout, caption="", wide=False):
    return pp.Figure(layout, caption=T(caption), wide=wide)


def md(text):
    return pp.Markdown(T(text))


def math_tip(title, body):
    return pp.Callout("math", f"数学小贴士：{title}", T(body))


def caution(title, body):
    return pp.Callout("warn", f"注意：{title}", T(body))


def eng(title, body):
    return pp.Callout("prod", f"工程经验：{title}", T(body))


def try_it(body):
    return pp.Callout("tip", "试试看", T(body))


def answer(body, summary="点击查看答案"):
    return pp.Answer(T(body), summary)


page = pp.LessonPage(
    "13_ddpg_td3",
    lead="方向盘转角、油门开度都是连续的数，DQN 那种“把每个动作的 Q 都算一遍再挑最大”行不通了。"
         "这一课让一个确定性的“演员”直接输出动作、让一个“评论家”告诉它往哪边调更好（确定性策略梯度），"
         "这就是 DDPG；再看清 DDPG 为什么会高估、为什么不稳，以及 TD3 的三个技巧各修了哪个毛病。"
         "实验在倒立摆和自己写的车道保持环境上做，多 seed 对比、直接测量过估计、逐个技巧做消融，并与 LQR 对照。",
    prerequisites=["会用 PyTorch 写一个 MLP、知道 Adam 优化器", "多元函数的链式法则（文中会复习）",
                   ("08 DQN：经验回放与目标网络", "08_dqn"), ("09 DQN 改进（过估计、Double DQN）", "09_dqn_improvements"),
                   ("10 策略梯度 REINFORCE", "10_reinforce"), ("11 Actor-Critic", "11_actor_critic")],
    roadmap_note="DDPG/TD3 站在两条线的交汇处：从 DQN 那一列继承了经验回放、目标网络和“过估计”这个老问题，"
                 "从策略梯度那一列继承了“直接优化策略”。下一课的 SAC 在 TD3 的骨架上再加一个熵项。",
    reading_minutes=60,
)

# ===========================================================================
# 1 地图定位
# ===========================================================================
page.section(
    "map",
    md("""
    **本课要回答的问题**：动作连续时，怎样像 DQN 一样用回放数据离策略地学习，又不用每一步都解一个 $\\arg\\max_a$？
    确定性策略梯度是怎么来的？DDPG 为什么会系统性地高估 Q、训练曲线为什么会突然崩？
    TD3 的“双 Q 取小、延迟策略更新、目标策略平滑”三个技巧各自修的是哪一个毛病、各有什么代价？
    """),
    pp.Cards([
        ("学完这一课，你能", "- 一步一步推导**确定性策略梯度定理**，并在一个 LQR 小例子上验证它\n"
                          "- 写出 DDPG 的评论家目标、演员梯度、软更新和探索噪声\n"
                          "- 解释“演员找评论家的最大值”为什么会带来**过估计**，并用实验测出来\n"
                          "- 说清 TD3 三个技巧各解决什么、各有什么副作用\n"
                          "- 判断 τ、探索噪声、平滑噪声该怎么调，看懂常见的失败曲线"),
        ("本课代码", "- `rlcourse/algos/ddpg_td3.py`：演员/评论家网络、TD 目标（三个开关）、更新、训练与过估计测量\n"
                   "- `rlcourse/algos/ddpg_td3_env.py`：车道保持环境（运动学自行车模型）+ LQR 基线\n"
                   "- `rlcourse/algos/ddpg_td3_theory.py`：DPG 定理验证、过估计与平滑的 numpy 小实验\n"
                   "- `lessons/13_ddpg_td3/experiments.py`：全部 105 个训练任务（带缓存）\n"
                   "- `lessons/13_ddpg_td3/figures.py`、`build_page.py`、`test_ddpg_td3.py`"),
    ]),
    md("""
    阅读建议：第 2 节只讲直觉，先读完再看公式；第 3 节的“确定性策略梯度定理”是全课的数学核心，推导分 5 步，
    每一步都可以对照下面的交互小图检查；第 3 节后半和第 5 节的消融实验一一对应，建议对照着读。
    如果你只关心“怎么用”，可以直接跳到第 4 节伪代码和第 6 节的调参表。
    """),
)

# ===========================================================================
# 2 直觉
# ===========================================================================
page.section(
    "intuition",
    md("""
    ### 方向盘不是挡位

    第 08、09 课的 DQN 做决策的方式是：把每个动作的 $Q(s,a)$ 都算出来，挑最大的那个。动作只有“左、右、不动”几个时，这很方便。

    可开车时的方向盘转角是一个连续的数：$-5.7°$ 到 $+5.7°$ 之间任何值都可以。
    要“把每个动作都算一遍”，就得在每一个控制周期里解一个优化问题 $\\max_a Q(s,a)$。
    把转角离散成 0.1° 一格，就有 115 个动作；如果还要同时控制油门，就是 $115 \\times 50$ 个组合，维数一高就爆炸了。

    换个思路：**让一个网络直接输出转角** $a = \\mu_\\theta(s)$，就像司机看一眼路面就直接给出方向盘角度，
    而不是在脑子里把所有角度都试一遍。这个网络叫**演员**（actor）。

    演员怎么知道自己打得好不好？旁边坐一位驾校**教练**，也就是**评论家**（critic）$Q_\\phi(s,a)$。
    教练不会告诉你“正确答案是 2.3°”，他只会说“再往左一点会更好”。
    “往左一点更好”就是 $Q$ 对动作的导数 $\\partial Q / \\partial a > 0$。演员顺着这个方向微调自己，这就是**确定性策略梯度**。
    """),
    pp.Callout("tip", "一句话直觉", "评论家学“这个状态下打这个角度值多少分”，演员沿着评论家打分**上升最快的方向**调整自己的输出。"
                                  "DDPG = DQN 的稳定器（经验回放 + 目标网络）+ 这样一对演员-评论家。"),
    md("""
    ### 它在估计什么、用什么目标更新

    和前面的算法对照着看：
    """),
    pp.Cards([
        ("DDPG 的评论家", "**估计**：当前确定性策略的动作价值 $Q^{\\mu}(s,a)$。\n\n"
                        "**目标**：$y = r + \\gamma\\,Q_{\\phi'}\\bigl(s', \\mu_{\\theta'}(s')\\bigr)$。"
                        "和 DQN 的 $r + \\gamma \\max_{a'} Q$ 很像，只是“下一步选哪个动作”由目标演员直接给出，不用 max。"),
        ("DDPG 的演员", "**估计**：确定性策略 $\\mu_\\theta(s)$（直接输出动作，不是概率分布）。\n\n"
                      "**目标**：让评论家打分最高，$\\max_\\theta \\, Q_\\phi(s, \\mu_\\theta(s))$，"
                      "梯度 = $\\nabla_\\theta \\mu_\\theta(s)\\,\\nabla_a Q_\\phi(s,a)$。"),
        ("对照：DQN（第 08 课）", "估计 $Q^*$，目标 $r + \\gamma \\max_{a'} Q(s',a')$；动作必须是有限个。离策略，可以用回放。"),
        ("对照：A2C / PPO（第 11、12 课）", "估计随机策略 $\\pi_\\theta(a|s)$ 和 $V^\\pi$，用 $\\nabla \\log \\pi \\cdot A$ 更新；"
                                        "同策略，数据用一次就扔。DDPG 是**离策略**的，样本效率高得多。"),
    ]),
    md("""
    ### DDPG 的毛病：学生专挑教练的口误

    教练也会看走眼。假设教练对“向右打 3°”这个动作的打分**碰巧偏高**了一点。演员的任务就是找教练打分最高的动作，
    于是它很快就学会了向右打 3°，而那恰恰是教练**说错**的地方。更糟的是，这个偏高的分数还会通过
    $y = r + \\gamma Q(s', \\mu(s'))$ 一步步传给前面的状态。这就是第 09 课见过的**过估计**，在 DDPG 里一样存在，
    而且因为演员会主动去“钻空子”，往往还更严重。

    TD3（Twin Delayed DDPG）用三个技巧来治：
    """),
    pp.Cards([
        ("技巧 1：双 Q 取小", "请**两位教练**独立打分，算目标时取**较低**的那个分数。两位教练同时在同一个地方看走眼的可能性小得多。"
                           "宁可保守一点，也不让演员去追一个虚高的分数。"),
        ("技巧 2：延迟策略更新", "教练每学两次，学生才改一次动作。教练的打分还没稳定时，学生跟着它的“指点”改，"
                              "很可能改错方向。先让评论家站稳，再更新演员（和串级控制里“内环比外环快”是一个道理）。"),
        ("技巧 3：目标策略平滑", "相近的动作，价值也应该相近。算目标时不只看演员给出的那一个动作，而是在它附近加一点噪声“抽查”几下再平均，"
                              "教练在某个很窄的角度上的孤立“幻觉高分”就被抹平了。"),
        ("代价", "三个技巧都让学习**更保守**：双 Q 取小会轻微低估，延迟更新让演员学得慢一倍，平滑噪声如果比任务需要的精度还粗，"
               "会把真正好的动作也一起抹掉。第 5、6 节会在实验里看到这三个代价。"),
    ]),
)

# ===========================================================================
# 3 原理
# ===========================================================================
page.section(
    "theory",
    md("""
    ### 确定性策略与它的目标

    第 10 课的策略是一个概率分布 $\\pi_\\theta(a|s)$，动作是抽样抽出来的。这一课的策略是一个**确定性函数**：

    $$ a = \\mu_\\theta(s), $$

    同一个状态永远给出同一个动作，比如一个输入是车道误差、输出是方向盘转角的神经网络。
    LQR 的 $u = -Kx$ 就是一个（线性的）确定性策略，见 classic-pnc 第 14 课。

    沿用前面的记号：$V^\\mu(s)$ 是从 $s$ 出发、一直按 $\\mu_\\theta$ 行动的期望折扣回报，
    $Q^\\mu(s,a)$ 是“这一步先做 $a$、之后再按 $\\mu_\\theta$ 行动”的期望折扣回报。我们要最大化

    $$ J(\\theta) = \\mathbb{E}_{s_0 \\sim p_0}\\bigl[ V^{\\mu}(s_0) \\bigr]. \\tag{1} $$

    ### 确定性策略梯度定理

    问题是：$\\theta$ 一变，不仅这一步的动作变了，**以后经过的状态**也全变了。直接对 (1) 求导似乎要对“状态分布”求导，
    而状态分布取决于我们不知道的环境动力学。下面一步一步看，这个麻烦会自己消失。
    """),
    math_tip("链式法则", """
    若 $y = f(a)$、$a = g(\\theta)$，则 $\\dfrac{dy}{d\\theta} = \\dfrac{df}{da}\\,\\dfrac{dg}{d\\theta}$。
    向量情形：$\\theta \\in \\mathbb{R}^n$、$a \\in \\mathbb{R}^m$ 时，$\\nabla_\\theta f(g(\\theta)) = \\nabla_\\theta g(\\theta)\\, \\nabla_a f(a)$，
    其中 $\\nabla_\\theta g$ 是 $n \\times m$ 的雅可比矩阵（的转置），$\\nabla_a f$ 是 $m$ 维梯度。
    如果 $f$ 还直接依赖 $\\theta$，例如 $f(a, \\theta)$，就再加上“把 $a$ 固定、只对 $\\theta$ 求导”的那一项。
    """),
    md("""
    **第 1 步**，把 $V$ 写成 $Q$。按定义，在 $s$ 处按策略行动就是选 $a = \\mu_\\theta(s)$：

    $$ V^\\mu(s) = Q^\\mu\\bigl(s, \\mu_\\theta(s)\\bigr). $$

    **第 2 步**，两边对 $\\theta$ 求梯度。右边的 $\\theta$ 出现在两个地方：动作 $\\mu_\\theta(s)$ 里，以及 $Q^\\mu$ 本身里（$Q^\\mu$ 描述的是“之后按 $\\mu_\\theta$ 行动”）。
    用链式法则分成两项：

    $$ \\nabla_\\theta V^\\mu(s) = \\underbrace{\\nabla_\\theta \\mu_\\theta(s)\\, \\nabla_a Q^\\mu(s,a)\\big|_{a=\\mu_\\theta(s)}}_{\\text{这一步的动作变了}}
       \\; + \\; \\underbrace{\\nabla_\\theta Q^\\mu(s,a)\\big|_{a=\\mu_\\theta(s)}}_{\\text{以后的动作变了}} . $$

    **第 3 步**，处理第二项。用贝尔曼方程展开 $Q^\\mu(s,a) = r(s,a) + \\gamma\\, \\mathbb{E}_{s' \\sim p(\\cdot|s,a)}\\bigl[V^\\mu(s')\\bigr]$。
    把 $a$ 固定时，奖励 $r(s,a)$ 和转移概率 $p(s'|s,a)$ 都不含 $\\theta$，只有 $V^\\mu(s')$ 含 $\\theta$：

    $$ \\nabla_\\theta Q^\\mu(s,a) = \\gamma\\, \\mathbb{E}_{s' \\sim p(\\cdot|s,a)}\\bigl[\\nabla_\\theta V^\\mu(s')\\bigr]. $$

    **第 4 步**，代回第 2 步，得到一个递推式：“$s$ 处的梯度 = 这一步的项 + γ × 下一状态的梯度”：

    $$ \\nabla_\\theta V^\\mu(s) = \\nabla_\\theta \\mu_\\theta(s)\\, \\nabla_a Q^\\mu(s,a)\\big|_{a=\\mu_\\theta(s)} + \\gamma\\, \\mathbb{E}_{s'}\\bigl[\\nabla_\\theta V^\\mu(s')\\bigr]. $$

    **第 5 步**，把递推式从 $s_0$ 一直展开下去（每展开一次多一个 $\\gamma$，$s_1, s_2, \\dots$ 是按策略 $\\mu_\\theta$ 走出来的状态），再对 $s_0$ 取期望：

    $$ \\begin{aligned} \\nabla_\\theta J(\\theta) &= \\sum_{t=0}^{\\infty} \\gamma^t\\, \\mathbb{E}\\Bigl[ \\nabla_\\theta \\mu_\\theta(s_t)\\, \\nabla_a Q^\\mu(s_t,a)\\big|_{a=\\mu_\\theta(s_t)} \\Bigr] \\\\
       &= \\frac{1}{1-\\gamma}\\, \\mathbb{E}_{s \\sim \\rho^\\mu}\\Bigl[ \\nabla_\\theta \\mu_\\theta(s)\\, \\nabla_a Q^\\mu(s,a)\\big|_{a=\\mu_\\theta(s)} \\Bigr], \\end{aligned} \\tag{2} $$

    其中 $\\rho^\\mu(s) = (1-\\gamma)\\sum_t \\gamma^t \\Pr(s_t = s)$ 是**折扣状态分布**（“按策略走，越早到的状态权重越大”）。
    这就是 Silver 等人 2014 年的**确定性策略梯度定理**（deterministic policy gradient，DPG）。
    """),
    pp.Callout("key", "式 (2) 说了什么", """
    - **不需要对状态分布求导**：第 3 步里环境动力学 $p(s'|s,a)$ 在“动作固定”时与 $\\theta$ 无关，所以“以后经过哪些状态”的影响全部被递推吸收了。
    - **只需要 $Q$ 对动作的导数**：评论家告诉演员“往哪个方向调动作更好”，演员再用链式法则把这个方向传给自己的参数。
    - **不需要对动作积分**：随机策略梯度 $\\mathbb{E}[\\nabla \\log \\pi \\cdot Q]$ 要对动作取期望（靠抽样，方差大）；式 (2) 只在一个点 $a = \\mu(s)$ 上求导，方差小得多。
      Silver 等人还证明了：随机策略的方差 $\\sigma \\to 0$ 时，随机策略梯度的极限正是式 (2)。
    """),
    md("""
    ### 在一个能手算的例子上验证

    取最简单的线性-二次问题（标量版的 LQR）：状态 $s$ 可以看成横向偏差，动作 $a$ 是修正量，

    $$ s' = A s + B a, \\qquad r = -(q s^2 + \\rho a^2), \\qquad \\mu_k(s) = -k s . $$

    闭环是 $s_{t+1} = c\\, s_t$，$c = A - Bk$。把每一步的代价按等比级数加起来，价值是二次型 $V^\\mu(s) = -P s^2$（$P$ 是一个正数）：

    $$ P(k) = \\frac{q + \\rho k^2}{1 - \\gamma c^2}, \\qquad J(k) = -P(k)\\, s_0^2 . $$

    这里 $J(k)$ 有解析式，可以直接求导；同时又可以按式 (2) “沿轨迹把 $\\nabla_k\\mu \\cdot \\partial Q / \\partial a$ 加起来”，两者应该完全相等。

    **算一个数**：$A = B = q = \\rho = 1$、$\\gamma = 0.9$、$s_0 = 1$、$k = 1$。这时 $c = 0$，一步就回到 0，$P = (1+1)/(1-0) = 2$，$J = -2$。

    - 直接求导：$\\dfrac{dJ}{dk} = -\\dfrac{2(\\rho k - \\gamma P B c)}{1 - \\gamma c^2}\\, s_0^2 = -2(1 - 0) = -2$。
    - 按式 (2)：$Q^\\mu(s,a) = -(s^2 + a^2) - \\gamma P (s + a)^2$，所以 $\\partial Q/\\partial a = -2a - 2\\gamma P (s+a)$。
      $t = 0$ 时 $s_0 = 1$、$a = -1$：$\\partial Q/\\partial a = 2 - 0 = 2$，$\\nabla_k \\mu = -s_0 = -1$，这一项是 $-2$；
      之后 $s_1 = 0$，所有项都是 0。合计 $-2$，一致。

    梯度为负，说明 $k = 1$ 太大了（修得太猛，修正量本身的代价太高），应该减小 $k$。最优增益可以用 Riccati 方程算出 $k^* = @lq_kstar@$。
    """),
    Fig(F.fig_dpg_lq(), caption="标量 LQ 问题（A = B = q = ρ = 1）：灰线是解析的 J(k)，青色短线是在当前 k 处按式 (2) "
                                       "沿轨迹累加出的梯度画出的切线，黄星是 Riccati 方程给出的最优增益。指标栏里的“DPG 梯度”和“有限差分”在每个组合下都相同到小数点后 4 位"
                                       "（测试文件里验证到相对误差 1e-6）。"),
    try_it("把 k 从 0.2 拖到 1.4：切线始终贴着曲线，斜率在黄星处为 0、左边为正、右边为负。再把 γ 调到 0.99：曲线变陡，"
           "最优 k 变大，因为越看重未来，越值得多花一点修正代价把偏差尽快消掉。"),
    md("""
    ### DDPG：把 DQN 的稳定器装到演员-评论家上

    式 (2) 里的 $Q^\\mu$ 不知道，用一个神经网络评论家 $Q_\\phi(s,a)$ 来近似；期望用回放缓冲里的样本平均来近似。
    Lillicrap 等人 2015 年的 **DDPG**（Deep DPG）就是把这件事和 DQN 的两个稳定器拼在一起：

    **评论家**：最小化 TD 误差的平方，目标由**目标网络** $\\phi'$、$\\theta'$ 给出（$d$ 是终止标志）：

    $$ L(\\phi) = \\mathbb{E}_{(s,a,r,s',d) \\sim \\mathcal{D}} \\Bigl[ \\bigl( Q_\\phi(s,a) - y \\bigr)^2 \\Bigr], \\qquad
       y = r + \\gamma (1-d)\\, Q_{\\phi'}\\bigl(s', \\mu_{\\theta'}(s')\\bigr). \\tag{3} $$

    **演员**：沿式 (2) 的方向上升，实现时写成“最小化负的 Q”，让自动求导去做链式法则：

    $$ \\nabla_\\theta J \\approx \\frac{1}{|B|}\\sum_{s \\in B} \\nabla_\\theta \\mu_\\theta(s)\\, \\nabla_a Q_\\phi(s,a)\\big|_{a = \\mu_\\theta(s)}
       = \\nabla_\\theta \\Bigl( \\frac{1}{|B|}\\sum_{s \\in B} Q_\\phi\\bigl(s, \\mu_\\theta(s)\\bigr) \\Bigr). \\tag{4} $$

    **目标网络软更新**：每次更新后把目标网络往在线网络拉一点点，而不是像 DQN 那样每隔 C 步整个复制：

    $$ \\phi' \\leftarrow (1-\\tau)\\,\\phi' + \\tau\\,\\phi, \\qquad \\theta' \\leftarrow (1-\\tau)\\,\\theta' + \\tau\\,\\theta . \\tag{5} $$

    **探索**：确定性策略自己不会探索，所以执行时加噪声 $a = \\mathrm{clip}\\bigl(\\mu_\\theta(s) + \\varepsilon,\\ -a_{\\max}, a_{\\max}\\bigr)$，$\\varepsilon \\sim \\mathcal{N}(0, \\sigma^2)$。
    原论文用的是有时间相关性的 Ornstein-Uhlenbeck 噪声；后来 TD3 论文发现简单的高斯噪声效果一样，本课用高斯噪声。

    因为演员的梯度只需要“状态”，而评论家的目标 (3) 对任何行为策略收集的 $(s,a,r,s')$ 都成立，DDPG 是**离策略**的：
    回放缓冲里几万步以前的数据也能用。
    """),
    math_tip("软更新 = 一阶低通滤波", """
    式 (5) 就是指数滑动平均：$\\phi'_n = \\sum_k \\tau (1-\\tau)^{n-k}\\phi_k$，越新的参数权重越大。
    它和 classic-pnc 第 10 课的一阶数字低通滤波器 $y_n = (1-\\alpha) y_{n-1} + \\alpha x_n$ 一模一样，时间常数约 $1/\\tau$ 次更新。
    **算一个数**：$\\tau = 0.005$ 时，目标网络大约每 $1/\\tau = 200$ 次更新才跟上在线网络的 63%，半衰期 $\\ln 2/\\tau \\approx 139$ 次更新。
    """),
    caution("式 (2) 里的状态分布被偷换了", """
    定理要求状态按**当前策略**的折扣分布 $\\rho^\\mu$ 抽样，而 DDPG 从回放缓冲里抽，状态来自过去各种带噪声的策略。
    严格说这已经不是 $J(\\theta)$ 的真梯度，而是“在回放状态分布上让 Q 更大”。实践中它好用，但这是 DDPG 理论保证弱的原因之一。
    """),
    md("""
    ### DDPG 为什么会过估计

    演员一直在做 $\\mu_\\theta(s) \\approx \\arg\\max_a Q_\\phi(s,a)$，所以式 (3) 的目标其实是

    $$ y \\approx r + \\gamma \\max_{a'} Q_{\\phi'}(s', a') , $$

    和 DQN 一模一样。第 09 课已经证明：每个 $Q_\\phi(s,a)$ 单独看都是无偏的，挑出最大值之后却平均偏高：

    $$ \\mathbb{E}\\bigl[ Q_\\phi(s, \\hat a) - Q(s, \\hat a) \\bigr] \\ge 0, \\qquad \\hat a = \\arg\\max_a Q_\\phi(s,a). \\tag{6} $$

    原因还是“赢家诅咒”：$\\hat a$ 是因为它的估计**碰巧偏高**才被挑中的，所以它的估计误差在被挑中的条件下均值为正。
    DDPG 里没有显式的 max，但演员做梯度上升，效果相同。而且偏差还会顺着 bootstrap 传下去：
    目标偏高 → $Q_\\phi$ 被训练得偏高 → 下一轮目标更高。

    下面的小实验把这件事单独拿出来看：固定一个状态，真实的 $Q(a) = -2(a-0.3)^2$；两个评论家 $\\hat Q_1$、$\\hat Q_2$ 分别等于真实值加上一条独立的、光滑的随机误差曲线（标准差 σ）。
    “演员”在 $\\hat Q_1$ 上找最大值 $\\hat a$，然后用三种方式给 $\\hat a$ 打分，看平均偏差。
    """),
    Fig(F.fig_overestimation_toy(), wide=True,
              caption="左：一次抽样（σ 改变时误差的形状不变、只按比例缩放）。竖虚线是演员挑中的 â，三个点分别是 Q̂₁(â)、Q̂₂(â) 和真实 Q(â)。"
                      "右：4000 次抽样的平均偏差，大圆点是当前 σ。"),
    md("""
    σ = 0.2 时：同一个评论家既挑又评，平均偏高 @toy_single_02@；换一个独立的评论家来评，偏差只有 @toy_double_02@（统计上就是 0）；
    两个取小则是 @toy_clipped_02@，**轻微低估**。σ = 0.8 时三者分别是 @toy_single_08@、@toy_double_08@、@toy_clipped_08@。
    另外，演员因为评论家的误差而挑错动作，真实价值平均损失 @toy_regret_02@（σ = 0.2）。
    """),
    try_it("把 σ 从 0.05 拖到 0.8：红点（同一个评论家打分）在黄点（真实值）上方，而且离得越来越远；竖虚线也离真正的最优动作 0.3 越来越远（挑错了）。"
           "蓝点（独立评论家）这一次碰巧在黄点下方：它的误差和“挑哪个动作”无关，换一次抽样可能在上也可能在下，平均下来贴着 0（右图蓝线）。"
           "右图红线随 σ 快速上升（σ 翻一倍，偏差变成原来的 2.5 ~ 4 倍），这正是式 (6) 的偏差：误差越大，“挑中的那个碰巧偏高”就越严重。"),
    md("""
    除了过估计，DDPG 还有一个**不稳定**的来源：演员的更新方向完全来自 $\\nabla_a Q_\\phi$。
    评论家在某处有一个错误的尖峰，演员就会冲过去；演员一变，评论家的目标 (3) 又跟着变。两个网络互相追赶，
    在训练曲线上表现为“学会了又突然掉下去”。第 5 节的实验里会看到这种回落。

    ### TD3 技巧 1：双 Q 取小（clipped double Q）

    第 09 课的 Double DQN 用“在线网络选、目标网络评”来去掉偏差。Fujimoto 等人（2018）发现这在演员-评论家里不太管用：
    演员变化很慢，在线评论家和目标评论家几乎是同一个网络，误差高度相关，“换一个人评”起不到作用。

    TD3 的做法是训练**两个独立初始化**的评论家 $Q_{\\phi_1}$、$Q_{\\phi_2}$，都回归**同一个**目标，目标里取两个目标评论家的较小值：

    $$ y = r + \\gamma (1-d) \\min_{i=1,2} Q_{\\phi_i'}\\bigl(s', \\tilde a'\\bigr). \\tag{7} $$

    **算一个数**：$r = 1$、$\\gamma = 0.99$、两个目标评论家给出 5.2 和 4.6，则 $y = 1 + 0.99 \\times 4.6 = 5.554$（DDPG 只用第一个，得 6.148）。

    取小会**低估**（上面小实验右图的青线）。为什么低估比高估好？因为演员只会去追**高**分：
    一个被低估的动作，演员不会去选它，它的低估也就不会被 bootstrap 反复放大；被高估的动作则会被演员主动选中、反复强化。
    低估的误差“不传染”，高估的误差会“传染”。演员只用第一个评论家 $Q_{\\phi_1}$ 求梯度。

    ### TD3 技巧 2：延迟策略更新

    评论家的误差大时，式 (4) 的梯度方向本身就不可靠，演员跟着它更新只会把误差带进策略、再反过来污染评论家的目标。
    TD3 让评论家每更新 $d = 2$ 次，演员才更新 1 次，目标网络的软更新 (5) 也跟着演员一起，每 $d$ 次做一次。

    这和 classic-pnc 第 11 课串级控制的原则一样：**内环（评论家）要比外环（演员）快**，外环看到的才是一个已经基本收敛的内环。
    代价是演员学得慢了一倍，目标网络跟得也慢了一倍（第 6 节会算出这个“慢一倍”在价值传播上的具体影响）。

    ### TD3 技巧 3：目标策略平滑（target policy smoothing）

    算目标时，给目标演员的动作加一点**截断的**高斯噪声：

    $$ \\tilde a' = \\mathrm{clip}\\Bigl( \\mu_{\\theta'}(s') + \\mathrm{clip}(\\varepsilon, -c, c),\\ -a_{\\max},\\ a_{\\max} \\Bigr), \\qquad \\varepsilon \\sim \\mathcal{N}(0, \\tilde\\sigma^2). \\tag{8} $$

    默认 $\\tilde\\sigma = 0.2\\,a_{\\max}$、$c = 0.5\\,a_{\\max}$。因为每次抽样的噪声不同，评论家实际回归的是“目标动作附近一小片”的平均价值：

    $$ y \\approx r + \\gamma\\, \\mathbb{E}_{\\varepsilon}\\bigl[ Q_{\\phi'}(s', \\mu_{\\theta'}(s') + \\varepsilon) \\bigr]. $$

    想法是：**相近的动作应该有相近的价值**。评论家在某个很窄的动作区间上的“幻觉尖峰”，被周围的平均值抹平了，演员就没有尖峰可钻。
    它也可以看成对评论家的一种正则化，和第 05 课 Expected SARSA “对下一步动作取期望”是同一个思路。
    """),
    Fig(F.fig_smoothing_toy(), caption="评论家（红）在 a = −0.6 附近有一个宽度只有 0.03 的假尖峰，高到盖过了真正的最优动作 0.3。"
                                              "青线是对动作加截断高斯噪声后的平均（数值积分），黄星是它的最大值。"),
    try_it("先把 σ 拖到 0（不平滑）：青线和红线重合，黄星停在假尖峰 −0.6 上，演员会被骗过去；σ 调到 0.05 以上，尖峰被抹平，黄星回到 0.3 附近。"
           "再看指标“真实峰值被压低了”：σ 越大，真正的峰也被压得越低，这就是平滑的代价。"),
    math_tip("平均会把峰压低多少", """
    把 $f(a + \\varepsilon)$ 在 $a$ 处做二阶泰勒展开：$f(a+\\varepsilon) \\approx f(a) + f'(a)\\varepsilon + \\tfrac12 f''(a)\\varepsilon^2$。
    取期望，$\\mathbb{E}[\\varepsilon] = 0$、$\\mathbb{E}[\\varepsilon^2] \\approx \\sigma^2$（截断很宽时），得 $\\mathbb{E}[f(a+\\varepsilon)] \\approx f(a) + \\tfrac12 \\sigma^2 f''(a)$。
    峰顶 $f'' < 0$，所以平均值比峰值低 $\\tfrac12\\sigma^2 |f''|$。**算一个数**：$f = -2(a-0.3)^2$ 时 $f'' = -4$，σ = 0.2 时压低 $2\\sigma^2 = 0.08$，
    和交互图里的数值积分结果一致。峰越尖（$|f''|$ 越大）压得越多：尖峰几乎被完全抹掉，平缓的真峰只被压低一点。
    """),
    md("""
    ### 三个技巧各解决什么

    | 技巧 | 改了哪里 | 针对的毛病 | 副作用 |
    |---|---|---|---|
    | 双 Q 取小 | 目标 (7) 用 $\\min(Q_1', Q_2')$ | 演员钻评论家的高估空子，偏差经 bootstrap 累积 | 轻微低估；多一个评论家，计算量约 1.5 倍 |
    | 延迟策略更新 | 演员与目标网络每 $d=2$ 次评论家更新才更新一次 | 评论家没站稳时，演员沿错误梯度更新，两者互相追赶 | 演员学得慢；目标网络跟得慢，价值传播慢一倍 |
    | 目标策略平滑 | 目标动作加截断噪声 (8) | 评论家在窄动作区间的尖峰被演员利用 | 学到的是“附近一片动作”的平均价值；噪声比任务精度粗时会伤害性能 |

    最后一列的副作用不是理论上的担心：第 5 节的车道保持实验里，“目标策略平滑”就实打实地把性能拉低了。
    """),
)

# ===========================================================================
# 4 算法与实现
# ===========================================================================
page.section(
    "algorithm",
    pp.Steps([
        ("初始化", "演员 $\\mu_\\theta$、评论家 $Q_{\\phi_1}$（TD3 还有 $Q_{\\phi_2}$）、它们的目标网络（拷贝一份）、回放缓冲 $\\mathcal{D}$。"),
        ("收集数据", "前 1000 步用均匀随机动作填充回放；之后执行 $a = \\mathrm{clip}(\\mu_\\theta(s) + \\mathcal{N}(0,\\sigma^2))$，把 $(s,a,r,s',d)$ 存进回放。"),
        ("更新评论家", "每个环境步抽一个小批量，按式 (3)（DDPG）或式 (7)(8)（TD3）算目标 $y$，最小化 $(Q - y)^2$ 的批平均。"),
        ("更新演员与目标网络", "DDPG 每次、TD3 每 $d=2$ 次：沿式 (4) 更新演员，再按式 (5) 软更新所有目标网络。"),
    ]),
    pp.Pseudo(
        """
        输入：总步数 T，随机探索步数 T0，批大小 B，折扣 γ，软更新 τ，探索噪声 σ
              TD3 额外：延迟 d = 2，平滑噪声 σ̃ = 0.2·a_max，截断 c = 0.5·a_max
        初始化 μ_θ，Q_φ1，Q_φ2；θ' ← θ，φ1' ← φ1，φ2' ← φ2；回放 D ← ∅
        for t = 1 … T:
            if t ≤ T0:  a ← 均匀随机动作
            else:       a ← clip(μ_θ(s) + N(0, σ²), −a_max, a_max)          # 探索噪声
            执行 a，得到 r, s', 终止 d（时间到的截断不算终止）；D ← D ∪ {(s, a, r, s', d)}
            if t > T0:
                从 D 抽 B 条 (s, a, r, s', d)
                ã' ← μ_θ'(s')
                [TD3 技巧 3] ã' ← clip(ã' + clip(N(0, σ̃²), −c, c), −a_max, a_max)
                y ← r + γ(1 − d)·Q_φ1'(s', ã')
                [TD3 技巧 1] y ← r + γ(1 − d)·min(Q_φ1'(s', ã'), Q_φ2'(s', ã'))
                φ_i ← φ_i − α_Q ∇ mean (Q_φi(s, a) − y)²      （DDPG 只有 i = 1）
                [TD3 技巧 2] 下面两行只在 t mod d = 0 时做（t 从 T0 之后开始数）
                θ ← θ + α_μ ∇_θ mean Q_φ1(s, μ_θ(s))            # 式 (4)
                θ' ← (1 − τ)θ' + τθ；φ_i' ← (1 − τ)φ_i' + τφ_i    # 式 (5)
        """,
        title="DDPG / TD3（方括号里的行打开就是 TD3）",
    ),
    md("""
    下面是仓库里的实现（`rlcourse/algos/ddpg_td3.py`）。一个配置类 `TD3Config` 用三个开关覆盖 DDPG、TD3 和中间的 6 种组合，
    消融实验只改这三个开关，网络大小、学习率、批大小等全部相同（和 TD3 论文里的 “OurDDPG” 一样，用高斯噪声、不用批归一化）。

    **网络**：演员输出过 tanh 再乘 $a_{\\max}$，保证动作在范围内；评论家把状态和动作拼起来输入，这样才能对动作求导。
    """),
    pp.CodeFile("rlcourse/algos/ddpg_td3.py", snippet="nets", collapsed=False),
    md("**TD 目标**，对应式 (3)、(7)、(8)：三个技巧里有两个都只在这十几行里。注意整个函数在 `torch.no_grad()` 下，目标不参与求导。"),
    pp.CodeFile("rlcourse/algos/ddpg_td3.py", snippet="target", collapsed=False),
    md("**一次更新**：(1) 评论家回归目标；(2) 演员用 `-Q1(s, μ(s)).mean()` 作损失，自动求导就是式 (4) 的链式法则；(3) 软更新式 (5)。"
       "延迟更新就是 `if self.n_updates % cfg.policy_delay == 0`。"),
    pp.CodeFile("rlcourse/algos/ddpg_td3.py", snippet="update", collapsed=False),
    caution("演员的梯度会流进评论家吗", """
    `loss_a = -critic1(s, actor(s)).mean()` 反向传播时，梯度确实会算到评论家的参数上，但我们只调用 `opt_actor.step()`，
    评论家参数不会被改；下一次评论家更新前 `opt_critic.zero_grad()` 会清掉这些梯度。顺序写错才会出 bug：例如先对演员损失 `backward()`、再算评论家损失并 `backward()`，而中间没有 `opt_critic.zero_grad()`，演员损失的梯度就会和评论家的梯度加在一起，被 `opt_critic.step()` 用上。另一种写法是对演员 backward 前把评论家参数临时设成 `requires_grad_(False)`，更省计算。
    """),
    md("""
    **训练循环与过估计测量**。每 500 步评估一次：贪心策略（不加噪声）在 4 条固定的 episode 上跑，记录回报；
    同时在这些 episode 前 200 步经过的每个状态上，比较评论家的估计 $Q_{\\phi_1}(s_t, \\mu(s_t))$ 与**实际拿到的折扣回报** $G_t$
    （评估 episode 拉长到 400 步，让每个 $G_t$ 至少往后累加 200 步：被截掉的尾巴权重不超过 $\\gamma^{200}$，
    γ = 0.9 时可以忽略；γ = 0.99 时约 0.13，但倒立摆摆稳以后每步奖励接近 0，截掉的部分也很小）。两者之差的平均就是过估计，这是 TD3 论文图 1 的测法。
    """),
    pp.CodeFile("rlcourse/algos/ddpg_td3.py", snippet="train"),
    md("""
    ### 车道保持环境

    第二个实验环境是自己写的车道保持（`rlcourse/algos/ddpg_td3_env.py`）：车以 15 m/s 沿随机弯道行驶，
    智能体每 0.1 s 给一次前轮转角（归一化到 $[-1, 1]$，对应 ±0.1 rad）。状态用相对车道中心线的误差描述，
    与 classic-pnc 第 14 课 LQR 横向控制的误差模型相同：

    $$ \\dot e_y = v \\sin e_\\psi, \\qquad \\dot e_\\psi = \\frac{v \\tan \\delta}{L} - v \\kappa . $$

    奖励 $r = 1/(1 + c)$，$c = (e_y/0.3)^2 + 0.3(e_\\psi/0.05)^2 + 0.3(\\Delta a / 0.1)^2$：在车道中央、方向正、方向盘不乱动时每步拿 1 分；
    $|e_y| > 1.5$ m 算出车道，episode 终止，以后再也拿不到分。观测是 $[e_y,\\ e_\\psi/0.1,\\ a_{\\text{prev}},\\ \\kappa/\\kappa_{\\max},\\ \\kappa_{+1\\,\\text{s}}/\\kappa_{\\max}]$，
    包含 1 秒后的道路曲率（相当于给了预瞄）。经典对照是 **LQR + 曲率前馈**：在线性化模型上用 Riccati 方程求反馈增益，
    状态权重取奖励里 $e_y$、$e_\\psi$ 的二次项（转角的权重 $R$ 手调，因为奖励罚的是转角**变化**，标准 LQR 罚不了），前馈转角 $\\delta_{ff} = \\arctan(L\\kappa)$ 抵消弯道。
    """),
    pp.CodeFile("rlcourse/algos/ddpg_td3_env.py", snippet="lane-dynamics", title="车道保持：动力学与奖励"),
    pp.CodeFile("rlcourse/algos/ddpg_td3_env.py", snippet="lqr", title="LQR 基线（classic-pnc 第 14 课）"),
    md("理论小实验（DPG 定理验证、过估计、平滑）的代码在 `rlcourse/algos/ddpg_td3_theory.py`，例如式 (2) 的“沿轨迹累加”："),
    pp.CodeFile("rlcourse/algos/ddpg_td3_theory.py", snippet="dpg-check"),
    pp.Code(
        """
        from rlcourse.common import set_torch_threads
        from rlcourse.algos.ddpg_td3 import TD3Config, train

        set_torch_threads(1)
        cfg = TD3Config.td3(env_id="Pendulum-v1", total_steps=10_000)   # 或 TD3Config.ddpg(...)
        out = train(cfg, seed=0)
        print(out["step"], out["return"])                 # 评估回报曲线
        print(out["q_est"] - out["g_true"])               # 过估计 Q − G
        """,
        title="自己跑一下（单线程 CPU 约 1 分钟）",
    ),
)

# ===========================================================================
# 5 交互仿真
# ===========================================================================
page.section(
    "simulation",
    md("""
    所有训练都是 @nseed@ 个 seed，每个 seed 训练 10000 个环境步（前 1000 步随机探索），每 500 步评估一次。
    两个环境：**倒立摆**（gymnasium Pendulum-v1，把摆从任意角度甩上去并稳住，每 episode 200 步，回报最好约 −150，随机策略约 −1200 ~ −1500）
    和上面的**车道保持**（每 episode 200 步，满分 200）。车道保持用 $\\gamma = 0.9$，原因见第 6 节。

    ### DDPG vs TD3
    """),
    Fig(F.fig_main(), wide=True,
              caption="左：评估回报（贪心策略）；右：评论家估计减去实际折扣回报，Q − G > 0 就是过估计。实线是 @nseed@ 个 seed 的均值，色带是最小 ~ 最大范围。"
                      "训练前期策略还很差时，Q − G 很大：倒立摆评论家从 0 开始，而实际折扣回报 G 约 −700，价值要过很久才传得过来（第 6 节会算这个滞后），"
                      "这不是过估计。所以右图和指标栏只统计“已学会”的评估点：评估回报 ≥ −200（倒立摆）或 ≥ 150（车道保持），没学会的 seed 不参与该点的均值和范围。"),
    md("""
    **倒立摆**：DDPG 学得更快（全程平均回报 @p_dd_auc@ vs TD3 @p_td_auc@），但**不稳**：有一个 seed 在 8000 步以后反复“学会又掉下去”，
    从最好成绩回落了 @p_dd_drop_max@，所以后期回报的均值只有 @p_dd_final@（各 seed @p_dd_final_r@）；TD3 起步慢，后期 @p_td_final@（@p_td_final_r@），最差 seed 的回落是 @p_td_drop_max@。
    再看右图：学会以后（评估回报 ≥ −200 的评估点），DDPG 的评论家**持续高估**，Q − G 平均 @p_dd_gap@（各 seed @p_dd_gap_r@），而且随训练逐渐变大；
    TD3 是 @p_td_gap@（@p_td_gap_r@），基本没有偏差。

    **车道保持**：结论反过来了。DDPG 后期回报 @l_dd_final@，几乎追平 LQR；默认参数的 TD3 只有 @l_td_final@（各 seed @l_td_final_r@），学习曲线还一直在抖。
    两者都没有高估（学会后 Q − G 分别为 @l_dd_gap@ 和 @l_td_gap@）。DDPG 的负值是价值还在追赶，训练结束时已回到 0 附近；
    TD3 的负值更大，训练结束时仍约 @l_td_gap_end@，其中只有约 @l_td_lag_end@ 是目标网络更新慢一倍造成的滞后（只开延迟更新的组合在结束时就是这么多），
    剩下的来自目标平滑噪声把目标往下拉（下面会解释）。这个任务里过估计根本不是主要矛盾，TD3 的技巧只剩下副作用。下面的消融实验会找出是哪个技巧在拖后腿。
    """),
    pp.Callout("warn", "注意：别只看一个环境下结论", T("""
    TD3 论文里它在 MuJoCo 上全面胜过 DDPG，但这不等于“TD3 永远更好”。这里倒立摆上 TD3 更准但更慢，车道保持上默认 TD3 更差。
    算法的“技巧”是针对特定毛病的药，没有这个病时只剩副作用。比较算法至少要看多个 seed、多个环境，以及评论家是否真的在高估。
    """)),
    md("""
    ### 三个技巧的消融

    下面每个开关就是一个技巧，8 种组合都训练了 @nseed@ 个 seed。细虚线是 DDPG（红）和 TD3（青）的均值，作参照。
    """),
    Fig(F.fig_ablation(), wide=True,
              caption="三个技巧任意组合的学习曲线与 Q − G（蓝：当前组合，@nseed@ 个 seed 的均值 ± 范围）。"),
    try_it("先选倒立摆，只打开“双 Q 取小”：右图 Q − G 从 DDPG 的红虚线降到 0 以下，左图学习速度几乎不变，但范围带底部那次崩溃还在；"
           "只打开“延迟更新”：学得慢了，但这 3 个 seed 都没再崩，范围带在后期收得很窄；可再把“目标策略平滑”也打开，后期的大回落又回来了，所以别急着下“延迟能消除崩溃”的结论（下面的表格会细说）。再切到车道保持，只打开“目标策略平滑”：后期回报明显下降、曲线开始抖，"
           "关掉它、打开另外两个，又回到和 DDPG 一样的水平。"),
    Fig(F.fig_ablation_bars(), wide=True,
              caption="8 种组合的摘要：条形是 @nseed@ 个 seed 的均值，黑线是最小 ~ 最大。“学会后”只统计评估回报 ≥ −200 的评估点，“后期”指最后 5 次评估（8000 ~ 10000 步）。"),
    md("""
    把消融结果按技巧整理一下：

    | 组合 | 倒立摆：学会后 Q − G | 倒立摆：全程平均回报 | 倒立摆：最差 seed 的回落 | 车道保持：后期回报 |
    |---|---|---|---|---|
    | DDPG | @p_dd_gap@ | @p_dd_auc@ | @p_dd_drop_max@ | @l_dd_final@ |
    | 只开双 Q 取小 | @p_twin_gap@ | @p_twin_auc@ | @p_twin_drop_max@ | @l_twin_final@ |
    | 只开延迟更新 | @p_delay_gap@ | @p_delay_auc@ | @p_delay_drop_max@ | @l_delay_final@ |
    | 只开目标平滑 | @p_smooth_gap@ | @p_smooth_auc@ | @p_smooth_drop_max@ | @l_smooth_final@ |
    | 双 Q + 延迟（不平滑） | @p_twin_delay_gap@ | @p_twin_delay_auc@ | @p_twin_delay_drop_max@ | @l_twin_delay_final@ |
    | 双 Q + 平滑 | @p_twin_smooth_gap@ | @p_twin_smooth_auc@ | @p_twin_smooth_drop_max@ | @l_twin_smooth_final@ |
    | 延迟 + 平滑 | @p_delay_smooth_gap@ | @p_delay_smooth_auc@ | @p_delay_smooth_drop_max@ | @l_delay_smooth_final@ |
    | TD3（全开） | @p_td_gap@ | @p_td_auc@ | @p_td_drop_max@ | @l_td_final@ |

    几点观察（都是 @nseed@ 个 seed 的结果，单个 seed 差别可能很大）：

    - **双 Q 取小去掉过估计**：倒立摆上只开它，学会后的 Q − G 就从 @p_dd_gap@ 变成 @p_twin_gap@（3 个 seed 全部为负，即轻微低估，和第 3 节小实验一致），
      学习速度不受影响。但它**没有**消除崩溃：最差 seed 仍回落 @p_twin_drop_max@。
    - **延迟更新让崩溃变少、变轻，但没有根除**：只开它，最差 seed 的回落从 @p_dd_drop_max@ 降到 @p_delay_drop_max@，3 个 seed 都稳稳停在高位；
      可在别的组合里，开着延迟照样有大回落（双 Q + 延迟 @p_twin_delay_drop_max@、延迟 + 平滑 @p_delay_smooth_drop_max@）。
      把 4 个带延迟的组合和 4 个不带延迟的组合比，每个 seed 的平均回落分别是 @drop_delay_on@ 和 @drop_delay_off@：趋势是对的，但 3 个 seed、10000 步远不够下定论
      （带延迟的组合学会得晚，“学会之后”的观察窗口也更短）。它的代价是学得慢（全程平均回报 @p_delay_auc@），而且它本身并不减小 Q − G（@p_delay_gap@）。
      这和第 3 节的分析一致：延迟针对的是演员与评论家互相追赶，不是偏差本身。
    - **TD3 把两者合在一起**：Q − G @p_td_gap@（基本无偏），最差回落 @p_td_drop_max@，比 DDPG 的 @p_dd_drop_max@ 小得多、但不如只开延迟的 @p_delay_drop_max@；同时继承了延迟更新的慢。
    - **目标平滑在车道保持上是罪魁祸首**：只开它后期回报降到 @l_smooth_final@，而不开平滑的“双 Q + 延迟”有 @l_twin_delay_final@。
      原因在于奖励里有转角变化率的惩罚 $(\\Delta a / 0.1)^2$，观测里又有上一步的转角：平滑噪声 $\\tilde\\sigma = 0.2$ 让目标动作比实际动作抖 0.2，
      相当于在评论家的目标里加进了一大块根本不会发生的“打方向盘惩罚”。第 6 节会把平滑噪声调小来验证这一点。
    """),
    md("""
    ### 探索噪声 × 软更新 τ

    最后看两个最常调的超参数。下面在倒立摆上，两种算法、3 个探索噪声、3 个 τ，共 18 种组合。
    """),
    Fig(F.fig_noise_tau(), wide=True,
              caption="倒立摆：探索噪声 σ 与软更新系数 τ（@nseed@ 个 seed，均值 ± 范围）。τ = 1 等于每次都把目标网络整个换成在线网络，也就是没有目标网络。"),
    try_it("把 τ 拖到 1（没有目标网络）：DDPG 和 TD3 都在 10000 步内基本学不会，回报大多停在 −700 以下来回跳，"
           "这就是自举目标跟着正在训练的网络一起跑的后果，TD3 的延迟更新也救不回来。把 τ 调到 0.05：两种算法都学得快多了，"
           "但看 TD3 的 Q − G：掉到了 −40 以下，双 Q 取小的低估被 bootstrap 一路放大了。最后把探索噪声在 0 ~ 0.5 之间拖动："
           "倒立摆上差别不大，后期回报的差异主要来自同一个 seed 会不会崩（前 1000 步的随机动作和策略本身的变化已经提供了足够的探索）。"),
    md("""
    数字对照（后期回报 / 最差 seed 的回落 / 学会后 Q − G；“—”表示 3 个 seed 都没学会）：

    | 设置 | DDPG | TD3 |
    |---|---|---|
    | σ = 0.1，τ = 0.005（默认） | @g_DDPG_01_0005_final@ / @g_DDPG_01_0005_drop@ / @g_DDPG_01_0005_gap@ | @g_TD3_01_0005_final@ / @g_TD3_01_0005_drop@ / @g_TD3_01_0005_gap@ |
    | σ = 0.1，τ = 0.05 | @g_DDPG_01_005_final@ / @g_DDPG_01_005_drop@ / @g_DDPG_01_005_gap@ | @g_TD3_01_005_final@ / @g_TD3_01_005_drop@ / @g_TD3_01_005_gap@ |
    | σ = 0.1，τ = 1（无目标网络） | @g_DDPG_01_1_final@ / @g_DDPG_01_1_drop@ / @g_DDPG_01_1_gap@ | @g_TD3_01_1_final@ / @g_TD3_01_1_drop@ / @g_TD3_01_1_gap@ |
    | σ = 0，τ = 0.005 | @g_DDPG_0_0005_final@ / @g_DDPG_0_0005_drop@ / @g_DDPG_0_0005_gap@ | @g_TD3_0_0005_final@ / @g_TD3_0_0005_drop@ / @g_TD3_0_0005_gap@ |
    | σ = 0.5，τ = 0.005 | @g_DDPG_05_0005_final@ / @g_DDPG_05_0005_drop@ / @g_DDPG_05_0005_gap@ | @g_TD3_05_0005_final@ / @g_TD3_05_0005_drop@ / @g_TD3_05_0005_gap@ |

    “回落”是每个 seed 在回报第一次走完“从最低点到最终水平”这段路的 90% 之后，从历史最高点掉下去的最大幅度，衡量“学会了又忘”的程度，表里取 3 个 seed 中最大的。

    τ 的结果值得多说一句。τ = 0.05 时学得快，是因为价值传播的时间常数缩短了 10 倍（第 6 节）；可同样的道理也作用在偏差上：
    双 Q 取小每一步带来的一点点低估，会以同样快的速度经 bootstrap 累积起来。τ = 0.005 时这种累积在 10000 步内还没来得及发生，
    τ = 0.05 时 TD3 的 Q − G 就变成了 @g_TD3_01_005_gap@；反过来，DDPG 的平均 Q − G 也从 @g_DDPG_01_0005_gap@ 变成了 @g_DDPG_01_005_gap@（三个 seed 分别是 @g_DDPG_01_005_gap_seeds@，seed 之间差别很大）。**τ 同时决定了“好东西”和“坏东西”传得有多快。**
    """),
    md("""
    ### 车道保持：和 LQR 放在一起看

    把训练好的策略（每个 seed 一个）放到 20 条没见过的评估道路上，与 LQR + 前馈对比：

    | 控制器 | 平均回报（满分 200） | 出车道比例 | 横向误差 RMS (cm) | 转角变化率 RMS (°/s) |
    |---|---|---|---|---|
    | DDPG | @e_dd_ret@ | @e_dd_off@ | @e_dd_ey@ | @e_dd_rate@ |
    | TD3（$\\tilde\\sigma$ = 0.2，默认） | @e_td_ret@ | @e_td_off@ | @e_td_ey@ | @e_td_rate@ |
    | TD3（$\\tilde\\sigma$ = 0.05） | @e_tds_ret@ | @e_tds_off@ | @e_tds_ey@ | @e_tds_rate@ |
    | LQR + 曲率前馈 | @e_lqr_ret@ | @e_lqr_off@ | @e_lqr_ey@ | @e_lqr_rate@ |
    """),
    Fig(F.fig_lane_rollout(), wide=True,
              caption="一条评估道路上的回放（RL 策略取第 1 个 seed）。黄虚线是 LQR，青线是所选控制器；右图灰线是道路曲率。"),
    try_it("选“TD3（σ=0.2）”看右图转角：比 LQR 多了很多小抖动，这就是平滑噪声让评论家学偏后，演员没学好“别乱动方向盘”。"
           "换成“TD3（σ=0.05）”或 DDPG：转角曲线和 LQR 很接近，但看左图，RL 策略消除初始偏差时会过冲（TD3 σ=0.05 这个策略还来回摆了好几次），"
           "之后误差随弯道在几厘米内漂移；LQR 有模型和曲率前馈，不到 1 秒就干净地收敛到 0 并一直贴着中心线。没有模型的 RL 学出了一个“够用”但不如 LQR 精细的控制器。"),
)

# ===========================================================================
# 6 调参与失效模式
# ===========================================================================
page.section(
    "tuning",
    md("""
    ### 本课用的超参数

    | 超参数 | 值 | 说明 |
    |---|---|---|
    | 网络 | 演员、评论家都是 64-64 ReLU MLP | 原论文 400-300；小环境用小网络更快 |
    | 学习率 | 演员、评论家都是 1e-3（Adam） | 与 TD3 论文相同（作者后来的代码改用 3e-4） |
    | 批大小 / 回放容量 | 128 / 10 万 | 10000 步训练，回放从不溢出 |
    | γ | 倒立摆 0.99，车道保持 0.9 | 见下面“τ 与 γ 的相互作用” |
    | τ | 0.005 | 每次更新目标网络追 0.5% |
    | 探索噪声 σ | 0.1·a_max | 前 1000 步均匀随机 |
    | TD3：d、$\\tilde\\sigma$、c | 2、0.2·a_max、0.5·a_max | 车道保持上 $\\tilde\\sigma$ = 0.05 更好 |

    ### τ 与 γ 的相互作用：价值传得有多快

    做一个理想化的计算：假设每一步奖励都是 $r$，评论家每次都能完美拟合目标 $y = r + \\gamma Q'$。
    把它代进软更新 (5)，目标网络的值满足

    $$ Q'_{n+1} = (1-\\tau) Q'_n + \\tau (r + \\gamma Q'_n) = Q'_n + \\tau\\bigl(r - (1-\\gamma) Q'_n\\bigr). $$

    这是一个一阶系统，平衡点 $Q'_\\infty = r/(1-\\gamma)$，**时间常数** $1/\\bigl(\\tau(1-\\gamma)\\bigr)$ 次更新。

    **算一个数**：$\\tau = 0.005$、$\\gamma = 0.99$ 时，时间常数是 @tc99@ 次更新，比整个训练（9000 次更新）还长；
    $\\gamma = 0.9$ 时只有 @tc90@ 次。TD3 的目标网络每 2 次才更新一次，时间常数再翻一倍。
    车道保持每步奖励接近 1，所以 $\\gamma = 0.99$ 时真实价值约 97，而评论家需要几万次更新才能涨到那里。下图就是实测：
    """),
    Fig(_fig_tau, caption="车道保持、γ = 0.99（其余设置同上，@nseed@ 个 seed）：实线是评论家的平均 Q 估计，点线是实际折扣回报 G，"
                                "灰虚线是上面一阶系统的理论曲线（取 r ≈ 0.97）。"),
    md("""
    DDPG 的 Q 在训练结束时是 @g99_q_end@，理论曲线预测 @g99_theory@，几乎重合；而实际 $G$ 是 @g99_g_end@
    （比 97 略低，一是偶尔有几步奖励不到 1，二是评估 episode 只拉长到 400 步，γ = 0.99 时 $G_t$ 被截掉的尾巴权重最多 $\\gamma^{200} \\approx 0.13$，在前 200 步上平均约 6%，即价值 97 里少算了五六分）。
    也就是说，这个任务里评论家的“低估”几乎完全是**软更新太慢**造成的，与过估计、网络容量都无关。
    TD3 更慢（@g99_td_q_end@），因为目标网络每 2 次才更新一次，再加上平滑噪声把目标往下拉。

    所以车道保持用了 $\\gamma = 0.9$（有效视野约 $1/(1-\\gamma) = 10$ 步 = 1 秒，与观测里的 1 秒曲率预瞄相当，正好够做横向控制）。
    另一个办法是把 τ 调大，但 τ 越大目标网络的“稳定器”作用就越弱，见第 5 节 τ = 1 的结果。
    """),
    caution("Q 估计偏低 ≠ 没有过估计问题", """
    上图里 Q 一直比 G 低很多，但这是“价值还没传过来”的**滞后**，不是统计意义上的偏差。判断过估计要在评论家已经跟上之后看，
    或者像第 5 节那样看 Q − G 的**趋势**和不同算法之间的**差别**。只看某一时刻的 Q − G 正负，很容易下错结论。
    """),
    md("""
    ### 目标平滑噪声要和任务的“动作精度”匹配

    第 5 节的消融说明车道保持上是平滑噪声拖了后腿。把 $\\tilde\\sigma$ 从 0.2 调到 0.05（截断从 0.5 调到 0.125，比例不变）：
    """),
    Fig(F.fig_lane_smoothing(), caption="车道保持，@nseed@ 个 seed：默认平滑噪声（σ = 0.2）的两条曲线明显偏低且抖动；平滑噪声 σ = 0.05 的 TD3 与 DDPG 持平。黄虚线是 LQR。"),
    md("""
    TD3（$\\tilde\\sigma$ = 0.05）后期回报 @l_tds_final@（各 seed @l_tds_final_r@），默认 $\\tilde\\sigma$ = 0.2 时是 @l_td_final@，DDPG 是 @l_dd_final@。
    道理在第 3 节已经算过：平滑会把真正的峰压低 $\\tfrac12\\tilde\\sigma^2|f''|$。车道保持的评论家对转角**很敏感**
    （转角变化 0.1 就让代价项涨 0.3），$|f''|$ 很大，$\\tilde\\sigma = 0.2$ 远远超出了“相近动作价值相近”成立的范围。
    倒立摆的扭矩是粗调，平滑 0.2 无伤大雅。**平滑噪声该多大，取决于在多大的动作范围内价值确实是平的。**

    ### 常见的失效模式
    """),
    pp.Cards([
        ("没有目标网络（τ = 1）", "目标 $y$ 跟着正在训练的 $Q_\\phi$ 一起动，倒立摆上 DDPG 和 TD3 在 10000 步内都基本学不会（第 5 节交互图）。"
                               "这是第 07 课“致命三角”在连续动作里的样子。"),
        ("τ 太小 / γ 太大", "价值传不过来，Q 远低于真实值，演员拿到的梯度方向还行但很弱；"
                          "用上面的时间常数 $1/(\\tau(1-\\gamma))$ 估一下是否比训练长度还长。"),
        ("动作饱和", "演员最后一层 tanh 饱和后梯度消失，动作卡在 ±a_max 不动。常见原因是评论家在动作边界外推出了很高的值；"
                   "可以对演员输出前的激活加小惩罚，或检查奖励尺度。"),
        ("奖励尺度不当", "Q 的量级 ≈ r/(1−γ)。奖励放大 100 倍，评论家的损失和梯度也放大，学习率就相当于变了。倒立摆的奖励是 −16 ~ 0，"
                      "如果换成 0 ~ 1600 的版本，要相应调学习率或做奖励缩放。"),
        ("把截断当终止", "时间到（truncated）不是终止，目标里仍要 bootstrap。代码里 `buf.add(obs, a, r, obs2, term)` 只记 terminated；"
                      "倒立摆永远不会终止，若把 200 步截断当成终止，评论家会以为每个 episode 末尾“世界结束”，严重低估。"),
        ("只看一个 seed", "第 5 节同一配置的不同 seed，后期回报可以差几十分。本课的结论都基于 " + V["nseed"] + " 个 seed，"
                       "真要做算法选型，seed 数应该更多（TD3 论文用 10 个）。"),
    ], columns=2),
)

# ===========================================================================
# 7 工程实践
# ===========================================================================
page.section(
    "production",
    md("""
    ### 在工业界的位置

    TD3（以及下一课的 SAC）是连续控制里最常用的离策略基线：机器人抓取、四足运动、无人机姿态控制的仿真训练，
    以及各种“在仿真器里调一个控制器”的任务。相比 PPO，它们样本效率高（回放数据反复用），适合仿真很贵或者能收集离线日志的场景；
    代价是超参数更敏感、训练过程更不稳定，需要监控 Q 值。DDPG 本身现在主要作为教学和对照，新项目一般直接从 TD3/SAC 起步。

    ### 在自动驾驶里怎么用

    在量产的规划控制栈里，端到端用 DDPG/TD3 直接输出方向盘几乎没有。原因在第 5 节的表里已经看到了：
    车道保持这样的任务，LQR + 前馈（classic-pnc 第 14 课）或 MPC（classic-pnc 第 18 课）有模型、有稳定性分析、调参直观，
    RL 花 10000 步交互、仔细设计奖励，最好的结果也只是追平。RL 更现实的用法是：
    """),
    pp.Cards([
        ("残差策略（residual RL）", "保留 LQR/MPC 作为主控制器，RL 只学一个有界的修正量 $a = a_{\\text{LQR}} + \\Delta a$，"
                                  "用来补偿模型误差（轮胎非线性、执行器延迟）。安全性由主控制器兜底。"),
        ("调参与自动标定", "把控制器参数（LQR 权重、PID 增益、MPC 代价）当作“动作”，用 RL 或贝叶斯优化在仿真里搜索，"
                         "输出的仍是一个可解释的经典控制器。"),
        ("仿真中的对手/交通流", "用 TD3/SAC 训练激进或有挑战性的交通参与者，给规划模块做压力测试。"),
        ("决策层而不是控制层", "连续的速度规划、跟车距离选择这类较慢、较高层的问题比直接控制方向盘更适合 RL，见第 17 课和 classic-pnc 第 49 课的讨论。"),
    ]),
    eng("监控 Q 值", """
    本课的“Q − G”测量在工程上很有用：训练时定期用当前策略跑几条评估 episode，比较评论家的 Q 和实际回报。
    Q 远高于 G 并且还在上升，几乎可以肯定是过估计在发散，应该检查双 Q、学习率和奖励尺度；Q 远低于 G 则先算一下软更新的时间常数。
    这比只盯着回报曲线能更早发现问题。
    """),
    eng("动作约束和变化率", """
    真实车辆的转角和转角速率都有限制。tanh 只管住了动作的幅值；变化率要么像本课一样放进奖励（并把上一步的动作放进观测），
    要么在演员输出后加一个速率限制器。后者更安全，但要注意：限制器也是环境的一部分，评论家看到的必须是**限幅之后**实际执行的动作。
    """),
    pp.Callout("note", "与 classic-pnc 的对照", T("""
    - 横向误差模型、LQR 设计：classic-pnc 第 14 课；带约束的横向 MPC：classic-pnc 第 18 课。
    - 软更新 = 一阶低通滤波：classic-pnc 第 10 课；延迟策略更新 ≈ 串级控制“内环快、外环慢”：classic-pnc 第 11 课。
    - 确定性策略梯度与最优控制里的“伴随法/庞特里亚金”同源：都是沿轨迹把“这一步动作对未来的影响”累加起来（classic-pnc 第 15 课、第 20 课 iLQR）。
    - RL 与经典 PnC 的整体对比：classic-pnc 第 49 课。
    """)),
)

# ===========================================================================
# 8 练习与延伸阅读
# ===========================================================================
page.section(
    "exercises",
    md("""
    ### 本课小结

    1. **确定性策略梯度**：$\\nabla_\\theta J = \\frac{1}{1-\\gamma}\\mathbb{E}_{s\\sim\\rho^\\mu}[\\nabla_\\theta\\mu_\\theta(s)\\nabla_a Q^\\mu(s,a)|_{a=\\mu_\\theta(s)}]$，式 (2)。
       不需要对状态分布求导，也不需要对动作积分，只要评论家对动作可导。
    2. **DDPG** = 确定性演员 + Q 评论家 + 经验回放 + 软更新的目标网络 + 探索噪声；离策略，样本效率高。
    3. **过估计**：演员追评论家的最大值，目标里隐含了 max，偏差和 DQN 一样会经 bootstrap 累积；实验中倒立摆上 DDPG 的 Q − G 为 @p_dd_gap@，TD3 为 @p_td_gap@。
    4. **TD3 三个技巧**：双 Q 取小（去掉过估计）、延迟策略更新（让评论家先站稳；实验里它让崩溃变少变轻，但 3 个 seed 不足以说根除）、目标策略平滑（抹平评论家的尖峰）。
       每个都有代价：低估、学得慢、平滑噪声太粗时伤性能（车道保持上默认 TD3 只有 @l_td_final@，调小平滑噪声后 @l_tds_final@）。
    5. **软更新的时间常数** $1/(\\tau(1-\\gamma))$ 决定了价值传播的速度；τ 和 γ 要一起考虑。

    **下一课预告**：TD3 的探索靠人为加的高斯噪声，噪声大小全凭经验；平滑噪声也要手调。
    能不能让策略**自己**决定该有多随机，并把“保持随机”直接写进目标函数？这就是第 14 课的**最大熵强化学习 SAC**。
    """),
    md("""
    ### 练习一：确认理解

    **1.** DQN 不能直接用于方向盘转角控制，最根本的原因是什么？DDPG 用什么代替了 $\\max_a Q(s,a)$？
    """),
    answer("DQN 每一步都要算 $\\max_a Q(s,a)$；动作连续时这是一个需要在线求解的非凸优化问题。"
           "DDPG 训练一个演员 $\\mu_\\theta(s)$ 来近似 $\\arg\\max_a Q(s,a)$，用梯度上升“摊销”这个优化，执行时只需一次前向计算。"),
    md("**2.** 在上面的标量 LQ 例子里（$A=B=q=\\rho=1$、$\\gamma=0.9$、$s_0=1$），取 $k = 0.5$。"
       "先算 $c$、$P$、$J$，再用 $dJ/dk = -2(\\rho k - \\gamma P B c)s_0^2/(1-\\gamma c^2)$ 判断应该增大还是减小 $k$。"),
    answer("$c = 1 - 0.5 = 0.5$，$P = (1 + 0.25)/(1 - 0.9 \\times 0.25) = 1.25/0.775 \\approx 1.613$，$J \\approx -1.613$。"
           "$dJ/dk = -2(0.5 - 0.9 \\times 1.613 \\times 0.5)/0.775 = -2(0.5 - 0.726)/0.775 \\approx +0.583 > 0$，应增大 $k$"
           "（与最优 $k^* = @lq_kstar@$ 一致）。"),
    md("**3.** 两个目标评论家对 $(s', \\tilde a')$ 的估计分别是 8.0 和 7.5，$r = -0.5$、$\\gamma = 0.9$、未终止。分别写出 DDPG（只用第一个）和 TD3 的目标。"
       "如果这一步是**终止**呢？"),
    answer("DDPG：$y = -0.5 + 0.9 \\times 8.0 = 6.7$。TD3：$y = -0.5 + 0.9 \\times 7.5 = 6.25$。终止时两者都是 $y = r = -0.5$。"),
    md("**4.** $\\tau = 0.01$ 时，目标网络大约多少次更新后跟上在线网络的 63%？如果 $\\gamma = 0.95$，按第 6 节的公式，价值传播的时间常数是多少次更新？TD3（$d=2$）呢？"),
    answer("$1/\\tau = 100$ 次。价值传播时间常数 $1/(\\tau(1-\\gamma)) = 1/(0.01 \\times 0.05) = 2000$ 次；TD3 目标网络每 2 次更新一次，约 4000 次。"),
    md("**5.** 目标策略平滑的噪声 $\\varepsilon$ 为什么要先截断到 $[-c, c]$，最后还要再截断到 $[-a_{\\max}, a_{\\max}]$？两次截断各防的是什么？"),
    answer("第一次截断防止偶尔抽到很大的噪声，让目标动作跑到离 $\\mu'(s')$ 很远、和“附近一小片”无关的地方；"
           "第二次截断保证目标动作是环境里**合法**的动作，评论家从没在范围外见过数据，对那里的估计没有意义。"),
    md("""
    ### 练习二：动手实践

    **6.** 在 `train` 里把探索噪声换成 Ornstein-Uhlenbeck 过程 $x_{t+1} = x_t - \\theta x_t\\,dt + \\sigma\\sqrt{dt}\\,\\mathcal{N}(0,1)$（$\\theta = 0.15$、$\\sigma = 0.2$），
    在倒立摆上与高斯噪声各跑 3 个 seed 比较。时间相关的噪声在车道保持上会更好还是更差？（提示：想想转角变化率惩罚。）

    **7.** 只用 `TD3Config(twin=True)`（双 Q 取小、无延迟、无平滑），但让演员用 $\\min(Q_1, Q_2)$ 而不是 $Q_1$ 求梯度。
    在倒立摆上比较 Q − G 和学习速度，解释差别。

    **8.** 在车道保持上做一个 $\\tilde\\sigma \\in \\{0, 0.02, 0.05, 0.1, 0.2\\}$ 的扫描（截断取 $2.5\\tilde\\sigma$），画出后期回报随 $\\tilde\\sigma$ 的变化。
    再把奖励里的转角变化率权重 `w_da` 设为 0 重做一遍，曲线怎么变？这验证了第 6 节的哪个解释？

    **9.** 实现**残差策略**：车道保持里让演员输出 $\\Delta a \\in [-0.2, 0.2]$，实际动作 $= a_{\\text{LQR}} + \\Delta a$。
    把 `LaneKeepParams` 的轴距改成 3.0（模型失配：LQR 仍按 2.7 设计），比较纯 LQR、纯 TD3、LQR + 残差 TD3 的学习速度和最终回报。

    ### 练习三：思考题

    **10.** 第 3 节说“低估不传染、高估会传染”。构造一个反例：在什么情况下双 Q 取小带来的低估也会伤害学习？
    （提示：想想稀疏奖励、需要先探索一个看起来不好的区域才能拿到大奖励的任务。）

    **11.** 确定性策略梯度要求 $\\nabla_a Q$ 存在。如果车道保持的奖励里有一个“出车道就 −100”的不连续项，$Q$ 在车道边界附近会是什么形状？
    这对演员的梯度意味着什么？目标策略平滑在这里会起什么作用？

    **12.** LQR 在本课的车道保持上不比调好的 DDPG/TD3 差，而且不需要训练。请列出至少三个让 RL 方案**值得**考虑的条件（从模型、目标函数、约束、数据几个角度想），
    以及在量产里上线前必须补上的三项安全措施。

    ### 延伸阅读

    - D. Silver et al., “Deterministic Policy Gradient Algorithms”, ICML 2014（DPG 定理与离策略演员-评论家）。
    - T. Lillicrap et al., “Continuous control with deep reinforcement learning”, ICLR 2016（DDPG）。
    - S. Fujimoto, H. van Hoof, D. Meger, “Addressing Function Approximation Error in Actor-Critic Methods”, ICML 2018（TD3，本课的过估计测法与消融都参照它）。
    - OpenAI Spinning Up：DDPG、TD3 两节（简洁的伪代码与实现细节）。
    - H. van Hasselt, “Double Q-learning”, NIPS 2010（双估计器去偏的源头，第 09 课）。
    - T. Johannink et al., “Residual Reinforcement Learning for Robot Control”, ICRA 2019（残差策略）。
    """),
)


if __name__ == "__main__":
    page.write()
    print(f"[13] 页面生成完毕，总用时 {time.time() - T0:.0f} s")
