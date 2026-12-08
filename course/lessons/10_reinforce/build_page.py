"""10 策略梯度：REINFORCE 与基线 → 生成 index.html。

运行：  make page LESSON=10_reinforce
   或： env PYTHONPATH= ~/miniconda3/envs/rl-course/bin/python lessons/10_reinforce/build_page.py
输出：  lessons/10_reinforce/index.html
页面上的数字全部来自 figures.py 里的实验（缓存在 course/.cache/10_reinforce/）。
冷启动：136 个 CartPole 训练 + 4 次梯度方差测量，4 进程并行；有缓存时 1 分钟内重建。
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
from rlcourse.algos import reinforce as R  # noqa: E402

T0 = time.time()
F.run_all()                      # 先并行训练（fork 前父进程不做 torch 训练）
print(f"CartPole 训练/读缓存用时 {time.time() - T0:.1f} s")

# ---------------------------------------------------------------------------
# 页面里用到的数字
# ---------------------------------------------------------------------------
cor = F.corridor_numbers()
cor_tab = F.corridor_table()
toy = F.toy_numbers()
gtab = F.grid_table()
var = F.variance_results()
D = F.DEFAULT

h_ex = np.array([2.0, 1.0, 0.0])
pi_ex = R.softmax(h_ex)
g_ex = [R.softmax_logprob_grad(h_ex, a) for a in range(3)]
gmu_ex, gls_ex = R.gaussian_logprob_grad(1.5, 0.0, 0.0)


def f0(x):
    return f"{x:.0f}"


def f1(x):
    return f"{x:.1f}"


def f2(x):
    return f"{x:.2f}"


def f3(x):
    return f"{x:.3f}"


def g3(x):
    return f"{x:.3g}"


def gs(lr, b, bs):
    return gtab[(lr, b, bs)]


def gauss_final(alpha, R0, base):
    mus, stds, Js = F.gauss_runs(alpha, R0, base)
    return mus[:, -1]


def est(step, k):
    return var[step]["est"][k]


def ratio(step, a, b="value"):
    return est(step, a)["tr_var"] / est(step, b)["tr_var"]


n_params = int(var[0]["n_params"])
B_IDX = {b: i for i, b in enumerate(var[0]["batch_sizes"])}
gm_nb30 = gauss_final(0.01, 30.0, False)
gm_b30 = gauss_final(0.01, 30.0, True)
gm_nb0 = gauss_final(0.01, 0.0, False)

V = {
    # 短走廊
    "p_star": f2(cor["p_star"]), "j_star": f1(cor["j_star"]), "eg_r": f0(cor["eg_right"]),
    "eg_l": f0(cor["eg_left"]), "j_half": f1(cor["j_half"]), "j_005": f1(cor["j_005"]),
    "cor_nb_last": f1(cor_tab[(-13, False)][0]), "cor_nb_first": f1(cor_tab[(-13, False)][1]),
    "cor_b_last": f1(cor_tab[(-9, True)][0]), "cor_b_first": f1(cor_tab[(-9, True)][1]),
    "cor_nb9_last": f1(cor_tab[(-9, False)][0]), "cor_nb9_p": f2(cor_tab[(-9, False)][2]),
    "cor_nb14_last": f1(cor_tab[(-14, False)][0]), "cor_nb13_p": f2(cor_tab[(-13, False)][2]),
    "cor_nb9_stuck": f"{int((F.corridor_runs(-9, False)[0][:, -100:].mean(1) < -100).sum())}",
    # softmax / 高斯数值例
    "pi0": f3(pi_ex[0]), "pi1": f3(pi_ex[1]), "pi2": f3(pi_ex[2]),
    "g00": f3(g_ex[0][0]), "g01": f3(g_ex[0][1]), "g02": f3(g_ex[0][2]),
    "g10": f3(g_ex[1][0]), "g11": f3(g_ex[1][1]), "g12": f3(g_ex[1][2]),
    "g20": f3(g_ex[2][0]), "g21": f3(g_ex[2][1]), "g22": f3(g_ex[2][2]),
    "gmu": f2(gmu_ex), "gls": f2(gls_ex),
    # 一维高斯玩具
    "toy_true": f0(toy["true"]), "toy_bstar": f0(toy["b_star"]), "toy_J": f0(toy["J"]),
    "var_b0": f0(toy["var_b0"]), "var_bstar": f1(toy["var_bstar"]), "var_bm": f1(toy["var_bm"]),
    "var_ratio": f1(toy["var_b0"] / toy["var_bstar"]),
    "emp0_m": f2(toy["emp"][0.0][0]), "emp0_se": f2(1.96 * toy["emp"][0.0][1]),
    "emp20_m": f2(toy["emp"][20.0][0]), "emp20_se": f2(1.96 * toy["emp"][20.0][1]),
    "emp6_m": f2(toy["emp"][6.0][0]), "emp6_se": f2(1.96 * toy["emp"][6.0][1]),
    "toy_n": f"{F.TOY_N}",
    # 高斯策略 REINFORCE
    "gm_nb30_sd": f2(gm_nb30.std()), "gm_b30_sd": f3(gm_b30.std()), "gm_nb0_sd": f2(gm_nb0.std()),
    "gm_nb30_ok": (lambda n: "没有一个" if n == 0 else f"只有 {n} 个")(int((np.abs(gm_nb30 - 1) < 0.1).sum())),
    "gm_b30_ok": f"{int((np.abs(gm_b30 - 1) < 0.1).sum())}",
    # CartPole 网格
    "total": f"{F.TOTAL:,}", "nseeds": f"{len(F.SEEDS)}", "n_params": f"{n_params:,}",
    "d_lr": f"{D['lr']:g}", "d_bs": f"{D['batch_episodes']}",
}
for b in F.BASE_LABELS:
    for lr in F.LRS:
        for bs in F.BATCHES:
            s = gs(lr, b, bs)
            tag = f"{b}_{lr:g}_{bs}"
            V[f"m_{tag}"] = f0(s["mean"])
            V[f"min_{tag}"] = f0(s["min"])
            V[f"n_{tag}"] = f"{s['n475']}"
            V[f"auc_{tag}"] = f0(s["auc"])
for step in F.SNAP_STEPS:
    r = var[step]
    V[f"ret_{step}"] = f0(r["mean_return"])
    V[f"r2_{step}"] = f2(r["value_r2"])
    for k in R.ESTIMATORS:
        V[f"var_{k}_{step}"] = f"{est(step, k)['tr_var']:.2g}"
        V[f"rel_{k}_{step}"] = f2(est(step, k)["tr_var"] / est(step, "full")["tr_var"])
        for B in (1, 4, 16, 64):
            V[f"cos_{k}_{B}_{step}"] = f2(est(step, k)["cos_mean"][B_IDX[B]])
            V[f"pos_{k}_{B}_{step}"] = f0(100 * est(step, k)["pos_frac"][B_IDX[B]])
    V[f"ratio_{step}"] = f1(ratio(step, "full"))
    V[f"vc_{step}"] = f1(ratio(step, "const"))


def T(text):
    """把 @名字@ 换成上面 V 里的数字；有漏掉的占位符就报错。"""
    out = text
    for k, v in V.items():
        out = out.replace(f"@{k}@", v)
    left = re.findall(r"@[A-Za-z_0-9.\-]+@", out)
    if left:
        raise KeyError(f"未替换的占位符：{left}")
    return out


def try_it(body):
    return pp.Callout("tip", "试试看", T(body))


def answer(body, summary="点击查看答案"):
    return pp.Answer(T(body), summary)


page = pp.LessonPage(
    "10_reinforce",
    lead="前面九课都在学\"打分\"：先估计每个动作值多少分，再挑分最高的。这一课换一条路：不打分，直接调整\"做每个动作的概率\"。"
         "我们一步一步推出策略梯度定理，写出最朴素的策略梯度算法 REINFORCE，再亲手测量它最大的毛病——梯度估计的方差——"
         "并用\"基线\"把方差压下来。",
    prerequisites=[("04 蒙特卡洛方法：回报 G_t", "04_monte_carlo"), ("08 DQN：用 PyTorch 训练网络", "08_dqn"),
                   "高中概率：期望、方差；微积分：链式法则、对数求导"],
    roadmap_note="阶段 3「策略方法」的第一课。前面的方法都是\"先学价值、再由价值导出策略\"；从这一课开始，策略本身就是学习对象。"
                 "第 11 课把这里的价值基线升级成会自举的评论家（Actor-Critic），第 12 课的 PPO 是工业界最常用的策略梯度算法。",
    reading_minutes=65,
)

# ===========================================================================
# 1 地图定位
# ===========================================================================
page.section(
    "map",
    """
    **本课要回答的问题**：为什么有时候要跳过价值函数、直接学策略？"让好动作的概率变大"怎样写成一个能求导的公式？
    REINFORCE 为什么学得那么抖？基线凭什么能降方差、又不改变梯度的期望？回报标准化又算什么？
    """,
    pp.Cards([
        ("学完这一课，你能", "- 说出直接学策略的三个理由：连续动作、随机策略可能更优、策略可能比价值简单\n"
                          "- 不跳步地推出策略梯度定理：对数导数技巧、环境模型被消掉、因果性去掉过去的奖励\n"
                          "- 写出 softmax 策略和高斯策略的 $\\nabla\\log\\pi$，并用一个数检查\n"
                          "- 证明基线不改变期望梯度，求出方差最小的常数基线\n"
                          "- 从零实现 REINFORCE（无基线 / 回报标准化 / 价值基线），读懂学习率、批大小、基线对学习曲线的影响\n"
                          "- 用实验直接测量梯度估计的方差，并解释\"为什么每次更新要多采几个 episode\""),
        ("本课代码", "- `rlcourse/algos/reinforce.py`：`reward_to_go`、`softmax_logprob_grad`、`gaussian_logprob_grad`、"
                   "短走廊（解析解 + numpy 版 REINFORCE）、一维高斯策略玩具问题、`train_reinforce`（CartPole，PyTorch）、"
                   "`measure_gradient_variance`（四种梯度估计量的方差测量）\n"
                   "- `lessons/10_reinforce/figures.py`：全部实验与交互图\n"
                   "- `lessons/10_reinforce/test_reinforce.py`：14 个测试函数（$\\nabla\\log\\pi$ 与自动求导一致、"
                   "梯度估计无偏的 z 检验、基线方差公式、收敛到短走廊的最优随机策略、CartPole 能学会……）"),
    ]),
    """
    阅读建议：第 2 节讲为什么要直接学策略。第 3 节是本课的重心，分三块：**策略梯度定理**（第 1～6 步，每一步只做一件事）、
    **两种策略的 $\\nabla\\log\\pi$**（softmax 与高斯）、**方差与基线**（证明 + 交互图）。第一次读可以先跳过折叠的选读推导。
    第 5 节有五个实验（四张交互图 + 一组逐 seed 曲线），从最小的短走廊一路做到 CartPole，最后一张\"梯度方差的直接测量\"是本课的核心实验。
    """,
)

# ===========================================================================
# 2 直觉
# ===========================================================================
page.section(
    "intuition",
    T("""
    ### 不打分，直接改"习惯"

    回想你学开车的时候，教练很少告诉你\"这一脚刹车值 7.3 分\"。他更常说的是：\"刚才那段跟车跟得很稳\"或者\"刚才那次并线太急了\"。
    你听完之后，并没有在心里给每个动作算分，而是直接调整了**习惯**：下次遇到类似情况，多做一点刚才那些\"好\"的动作，少做一点\"差\"的动作。

    这就是策略梯度（policy gradient）的全部想法：

    - 把\"在什么情况下做什么动作\"写成一个带参数的**概率分布** $\\pi_\\theta(a\\mid s)$，叫作**策略**（policy），$\\theta$ 是网络的参数；
    - 按这个策略开一整段（一个 episode），看看这一段的总回报；
    - 回报高，就把这一段里做过的动作的概率**调大**；回报低，就**调小**。调多少，由梯度决定。

    前面九课的方法（Q-learning、DQN）走的是另一条路：先学一个打分函数 $Q(s,a)$，再取分数最高的动作。
    这种做法叫**基于价值**（value-based），这一课的叫**基于策略**（policy-based）。
    """),
    pp.Callout("tip", "一句话直觉", "试过的动作，结果**比平时好**就提高它的概率，**比平时差**就降低它的概率。"
               "\"比平时\"三个字就是这一课后半段要讲的**基线**。"),
    T("""
    ### 为什么要直接学策略

    既然 DQN 已经能学会平衡小车，为什么还要换一条路？有三个理由。

    **理由 1：连续动作。** 跟车时的动作是加速度，在 $[-5, 2]$ m/s² 之间连续取值。DQN 每一步要算 $\\max_a Q(s,a)$，
    动作只有 2 个、5 个时挨个比较就行；动作连续时，这个 $\\max$ 本身就是一个优化问题，每一步都要解一次。
    第 08 课只好把加速度切成几档，量化误差就带进来了。策略方法直接输出一个分布，比如高斯分布 $\\mathcal N(\\mu_\\theta(s), \\sigma^2)$，
    采样一次就得到动作，连续动作天然就能处理。

    **理由 2：最好的策略可能本来就是随机的。** 下面这个例子来自 Sutton 和 Barto 的教材（例 13.1），叫\"短走廊\"：
    一共 4 格，从最左边出发，走到最右边结束，每走一步奖励 $-1$。两个动作\"左\"\"右\"，但**第 2 格的方向是反的**（按右实际往左走）。
    难点在于：智能体的传感器分不清自己在哪一格——四格看起来一模一样，所以它在每一格只能用**同一个**策略：以概率 $p$ 按右。

    - 确定性策略只有两种：永远按右（会在第 2 格被弹回第 1 格，永远走不到）、永远按左（撞墙原地不动）。都是 $-\\infty$。
    - 给确定性策略加 ε-greedy 探索（ε = 0.1）：偏右的策略 $p = 0.95$，价值 @eg_r@；偏左的 $p = 0.05$，价值 @eg_l@。
    - 而随机策略 $p^* = @p_star@$ 的价值是 **@j_star@**，比 ε-greedy 好得多。

    基于价值的方法最后取 $\\arg\\max$，学出来的总是（近似）确定性策略；策略方法可以直接学到 $p^* = @p_star@$ 这个\"恰到好处的随机\"。
    开车时也有类似的情形：传感器有盲区、看不全局面时（部分可观测），或者在和其他车辆\"博弈\"时（见 classic-pnc 第 41 课的混合策略均衡），
    一点随机性反而更好。
    """),
    pp.Figure(F.fig_corridor_value(), caption="短走廊的起点价值 $J(p)$：解 3 个状态的贝尔曼方程得到的解析解（第 02 课的方法），不是实验估计。"
                                              "$p$ 靠近 0 或 1 时价值趋于 $-\\infty$；最优点不在端点。"),
    T("""
    **理由 3：策略往往比价值简单。** 跟车时，\"间距太小就减速，太大就加速\"这条规则几乎一句话就能说清；
    而要准确算出\"间距 23.4 m、速度差 −1.2 m/s 时，未来 30 秒的折扣回报是多少\"，难得多。
    很多问题里，学一个\"够用\"的策略比学一个准确的价值函数省力。另外，策略参数的小改动只会让动作概率小幅变化；
    而基于价值的方法里，$Q$ 的一点点变化就可能让 $\\arg\\max$ 突然跳到另一个动作，训练更容易振荡。
    """),
    pp.Cards([
        ("它在估计什么", "策略 $\\pi_\\theta(a\\mid s)$ 本身——不是价值。学习的方向是期望回报 $J(\\theta)$ 对参数的梯度 "
                       "$\\nabla_\\theta J$，REINFORCE 每次用采样得到的一个**估计**代替它。"),
        ("用什么目标更新", "没有\"目标值\"，只有\"权重\"：$\\theta \\leftarrow \\theta + \\alpha\\,\\Psi_t\\,\\nabla_\\theta\\log\\pi_\\theta(A_t\\mid S_t)$，"
                         "其中 $\\Psi_t$ 是蒙特卡洛回报 $G_t$（第 04 课），或者减去基线后的 $G_t - b(S_t)$。"),
        ("和 08 课 DQN 比", "DQN 回归一个 TD 目标，动作由 $\\arg\\max Q$ 决定，离策略、可以用回放；"
                         "REINFORCE 直接改动作概率，**同策略**（on-policy）：每批数据只用一次就扔掉。"),
        ("和 04 课蒙特卡洛比", "都要等 episode 结束、用完整回报 $G_t$；04 课用 $G_t$ 估计价值，"
                            "这里用 $G_t$ 给\"这一步的动作该加强多少\"加权。所以 REINFORCE 也叫**蒙特卡洛策略梯度**。"),
    ]),
)

# ===========================================================================
# 3 原理
# ===========================================================================
page.section(
    "theory",
    T(r"""
    ### 策略长什么样

    策略是一个**条件概率分布**：给定状态 $s$，每个动作被选中的概率是 $\pi_\theta(a\mid s)$。我们用两种最常见的写法。

    **离散动作：softmax 策略。** 网络对每个动作输出一个实数 $h(s,a;\theta)$，叫**偏好**（preference，也叫 logit），再用 softmax 变成概率：

    $$
    \pi_\theta(a\mid s) = \frac{e^{h(s,a;\theta)}}{\sum_{b} e^{h(s,b;\theta)}} . \tag{1}
    $$

    算一个数：3 个动作的偏好是 $h = [2, 1, 0]$，则 $e^h = [7.39, 2.72, 1]$，总和 11.11，
    概率 $\pi = [@pi0@,\ @pi1@,\ @pi2@]$。偏好大的动作概率大，但每个动作都有机会被选中——这就是随机策略。

    **连续动作：高斯策略。** 网络输出均值 $\mu_\theta(s)$，标准差 $\sigma$ 可以也由网络输出，或者是一个单独的参数：

    $$
    \pi_\theta(a\mid s) = \frac{1}{\sqrt{2\pi}\,\sigma}\exp\!\Big(-\frac{(a-\mu_\theta(s))^2}{2\sigma^2}\Big) . \tag{2}
    $$

    $\mu$ 是"最想做的动作"（比如 0.8 m/s² 的加速度），$\sigma$ 是"探索的幅度"。$\sigma$ 大，动作散得开；$\sigma \to 0$，就退化成确定性策略。

    ### 目标：让期望回报最大

    把策略开一整段，得到一条**轨迹**（trajectory）$\tau = (S_0, A_0, R_1, S_1, A_1, R_2, \dots, S_T)$，它的回报是
    $G(\tau) = \sum_{k=0}^{T-1}\gamma^k R_{k+1}$。轨迹是随机的：策略在采样、环境也可能随机。我们要最大化的是**期望**回报：

    $$
    J(\theta) = \mathbb{E}_{\tau\sim\pi_\theta}\big[G(\tau)\big] . \tag{3}
    $$

    如果能算出梯度 $\nabla_\theta J$，就可以做**梯度上升**：$\theta \leftarrow \theta + \alpha\nabla_\theta J$（和梯度下降一样，只是方向反过来，因为要最大化）。
    难点是：$J$ 是一个期望，$\theta$ 藏在"按什么分布采样"里，不能直接对 $G(\tau)$ 求导——$G$ 甚至可能根本不可导（撞车就是 $-100$，没有梯度）。
    下面用 6 步把它变成一个能用样本估计的式子。
    """),
    pp.Callout("math", "数学小贴士：期望与求和", r"离散情况下，期望就是“概率 × 取值”再求和：$\mathbb{E}[f(X)] = \sum_x P(x) f(x)$。"
               r"反过来，只要一个量写成了 $\sum_x P(x)\,(\cdots)$ 的形式，就能用“按 $P$ 采样 $N$ 次、对括号里的量取平均”来估计它。"
               r"这正是我们要的：把梯度写成某个东西的期望，再用采样来估计。"),
    T(r"""
    ### 策略梯度定理：6 步推导

    **第 1 步：把期望写成求和。** 记 $P(\tau;\theta)$ 为策略 $\pi_\theta$ 下出现轨迹 $\tau$ 的概率，则

    $$ J(\theta) = \sum_\tau P(\tau;\theta)\, G(\tau) . $$

    **第 2 步：两边对 $\theta$ 求梯度。** 求和与求导可以交换；$G(\tau)$ 只是轨迹上奖励的和，和 $\theta$ 无关，当作常数：

    $$ \nabla_\theta J = \sum_\tau \nabla_\theta P(\tau;\theta)\, G(\tau) . $$

    这个式子还不能用：$\sum_\tau \nabla P \cdot G$ 不是"概率 × 某个量"的形式，没法用采样估计。

    **第 3 步：对数导数技巧。** 由 $\nabla \log P = \nabla P / P$，得到 $\nabla P = P\,\nabla\log P$。代入：

    $$ \nabla_\theta J = \sum_\tau P(\tau;\theta)\,\nabla_\theta\log P(\tau;\theta)\, G(\tau) . $$

    **第 4 步：变回期望。** 现在是"概率 × 某个量"的形式了：

    $$ \nabla_\theta J = \mathbb{E}_{\tau\sim\pi_\theta}\big[\nabla_\theta\log P(\tau;\theta)\; G(\tau)\big] . \tag{4} $$

    读法：按当前策略开一段，算出这段的 $\nabla\log P(\tau)$，乘上这段的回报，就是梯度的一个**无偏样本**。

    **第 5 步：展开轨迹概率，环境模型被消掉。** 一条轨迹的概率是一连串条件概率的乘积：

    $$ P(\tau;\theta) = p(S_0)\prod_{t=0}^{T-1}\pi_\theta(A_t\mid S_t)\; p(S_{t+1}, R_{t+1}\mid S_t, A_t) . $$

    取对数，乘积变成求和：$\log P = \log p(S_0) + \sum_t\big[\log\pi_\theta(A_t\mid S_t) + \log p(S_{t+1},R_{t+1}\mid S_t,A_t)\big]$。
    对 $\theta$ 求梯度时，初始分布 $p(S_0)$ 和环境的转移概率 $p(\cdot\mid S_t, A_t)$ 都与 $\theta$ 无关，梯度为 0，只剩策略那一项：

    $$ \nabla_\theta\log P(\tau;\theta) = \sum_{t=0}^{T-1}\nabla_\theta\log\pi_\theta(A_t\mid S_t) . $$

    这一步非常关键：**我们不需要知道环境模型**（车辆动力学、其他车怎么开），只需要知道自己的策略怎么对参数求导。

    **第 6 步：因果性——现在的动作不影响过去的奖励。** 把第 5 步代回 (4)：

    $$ \nabla_\theta J = \mathbb{E}\Big[\sum_{t}\nabla_\theta\log\pi_\theta(A_t\mid S_t)\sum_{k}\gamma^k R_{k+1}\Big] . $$

    对第 $t$ 步的动作，$k<t$ 的奖励 $R_{k+1}$ 在 $A_t$ 之前就已经拿到了。下面的引理会证明：这些项的期望恰好是 0。去掉它们，
    剩下 $\sum_{k\ge t}\gamma^k R_{k+1} = \gamma^t G_t$，其中 $G_t = R_{t+1}+\gamma R_{t+2}+\cdots$ 是第 04 课的"从第 $t$ 步起的回报"（reward-to-go）：

    $$
    \boxed{\;\nabla_\theta J = \mathbb{E}_{\pi_\theta}\Big[\sum_{t=0}^{T-1}\gamma^t\, G_t\,\nabla_\theta\log\pi_\theta(A_t\mid S_t)\Big]\;} \tag{5}
    $$

    这就是（回合制任务的）**策略梯度定理**。直接用 (5) 的样本做梯度上升，就是 REINFORCE 算法（Williams, 1992）。
    """),
    pp.Callout("key", "引理：得分函数的期望为 0", r"""
    对任意状态 $s$：$\;\mathbb{E}_{a\sim\pi_\theta(\cdot|s)}\big[\nabla_\theta\log\pi_\theta(a\mid s)\big] = 0$。

    第 1 步，写成求和：$\sum_a \pi_\theta(a|s)\,\nabla\log\pi_\theta(a|s)$。
    第 2 步，用 $\pi\nabla\log\pi = \nabla\pi$：$= \sum_a\nabla\pi_\theta(a|s)$。
    第 3 步，求和与求导交换：$= \nabla\sum_a\pi_\theta(a|s) = \nabla 1 = 0$（概率之和恒为 1，不随 $\theta$ 变）。

    $\nabla_\theta\log\pi$ 叫**得分函数**（score function）。它告诉我们"往哪个方向改参数，能让这个动作的概率变大"；平均下来，所有动作的"变大方向"互相抵消。
    第 6 步里，过去的奖励 $R_{k+1}$（$k<t$）在给定到第 $t$ 步为止的历史 $(S_0, A_0, R_1, \dots, S_t)$ 时已经确定，可以提到对 $A_t$ 的期望外面；而 $A_t$ 只依赖 $S_t$，剩下的正是这个期望，等于 0。
    """),
    pp.Callout("warn", "注意：代码里通常省掉 $\\gamma^t$", r"""
    严格按 (5)，第 $t$ 步的权重是 $\gamma^t G_t$：越往后的步，权重越小。实际代码（包括本课和 easyRL、Stable-Baselines3）几乎都用 $G_t$、不乘 $\gamma^t$。
    这样算出来的不再是折扣目标 $J$ 的精确梯度（Thomas, 2014），但更接近"每一步都同样重要"的直觉，效果通常更好。
    本课的梯度方差测量用 $\gamma = 1$（CartPole 最多 500 步，是有限时域），此时两者完全一样，所有"无偏"的结论都严格成立。
    """),
    T(r"""
    ### softmax 策略的 ∇log π

    (5) 里唯一要我们自己算的，是 $\nabla_\theta\log\pi_\theta$。先对偏好 $h$ 求导，再用链式法则传到网络参数（PyTorch 自动完成）。

    **第 1 步，取对数。** 由 (1)：$\log\pi(a) = h_a - \log\sum_b e^{h_b}$。

    **第 2 步，对 $h_c$ 求偏导。** 第一项 $h_a$ 对 $h_c$ 的导数是 $\mathbb 1[a=c]$（$a=c$ 时为 1，否则为 0）；
    第二项用链式法则：$\partial\log\sum_b e^{h_b}/\partial h_c = e^{h_c}/\sum_b e^{h_b} = \pi(c)$。合起来：

    $$
    \frac{\partial\log\pi(a)}{\partial h_c} = \mathbb 1[a=c] - \pi(c), \qquad
    \nabla_h\log\pi(a) = \mathrm{onehot}(a) - \pi . \tag{6}
    $$

    算一个数：接着上面 $\pi = [@pi0@, @pi1@, @pi2@]$ 的例子。如果采样到了动作 0，$\nabla_h\log\pi(0) = [@g00@,\ @g01@,\ @g02@]$：
    沿这个方向改偏好，动作 0 的偏好上升、另外两个下降。如果这一步的回报为正，梯度上升就会这样做。
    再验证一下引理：$@pi0@\times[@g00@, @g01@, @g02@] + @pi1@\times[@g10@, @g11@, @g12@] + @pi2@\times[@g20@, @g21@, @g22@] = [0, 0, 0]$。
    """),
    T(r"""
    ### 高斯策略的 ∇log π

    **第 1 步，取对数。** 由 (2)：$\log\pi(a) = -\dfrac{(a-\mu)^2}{2\sigma^2} - \log\sigma - \tfrac12\log 2\pi$。

    **第 2 步，对 $\mu$ 求导**：只有第一项含 $\mu$，$\dfrac{\partial\log\pi}{\partial\mu} = \dfrac{a-\mu}{\sigma^2}$。

    **第 3 步，对 $\log\sigma$ 求导。** 实际中参数化 $\ell = \log\sigma$（这样 $\sigma = e^\ell$ 永远为正）。
    第一项写成 $-\tfrac12(a-\mu)^2 e^{-2\ell}$，对 $\ell$ 求导得 $(a-\mu)^2 e^{-2\ell}$；第二项 $-\ell$ 的导数是 $-1$：

    $$
    \frac{\partial\log\pi}{\partial\mu} = \frac{a-\mu}{\sigma^2}, \qquad
    \frac{\partial\log\pi}{\partial\log\sigma} = \frac{(a-\mu)^2}{\sigma^2} - 1 . \tag{7}
    $$

    读法：如果采样到的动作 $a$ 结果不错（$\Psi>0$），$\mu$ 就往 $a$ 挪；如果这个 $a$ 离 $\mu$ 超过一个 $\sigma$ 还不错，
    说明"大胆一点有好处"，$\sigma$ 变大；如果 $a$ 离 $\mu$ 很近才好，$\sigma$ 变小。
    算一个数：$\mu = 0$、$\sigma = 1$，采样到加速度 $a = 1.5$，得 $\partial\log\pi/\partial\mu = @gmu@$、$\partial\log\pi/\partial\log\sigma = @gls@$。
    """),
    pp.Figure(F.fig_gauss_logprob(), caption="一维高斯策略（$\\mu = 0$）的密度与 $\\nabla\\log\\pi$，由 `gaussian_logprob_grad` 计算。"
                                             "$\\partial/\\partial\\mu$ 是一条直线，斜率 $1/\\sigma^2$；$\\partial/\\partial\\log\\sigma$ 是抛物线，在 $|a-\\mu| = \\sigma$ 处为 0。"),
    try_it("把 σ 拖到 0.5：红线变陡 4 倍。σ 小的时候，一个稍微偏离的动作就会产生很大的梯度——"
           "这也是高斯策略的 σ 不能太小的原因之一（实际代码里常给 log σ 设下限）。"),
    T(r"""
    ### 毛病：方差太大

    (5) 是**无偏**的：采样很多次取平均，就会趋近真梯度。但是一次（或几次）采样的估计**方差**很大。看一个最简单的例子：

    只有一步的决策。动作 $a\sim\mathcal N(\mu, \sigma^2)$（比如"给定车况选一个加速度"），奖励 $r(a) = R_0 - (a - a^*)^2$，
    最好的动作是 $a^* = 1$，$R_0 = 10$ 是一个固定的"底分"。取 $\mu = 0$、$\sigma = 1$，真梯度可以直接算出：
    $J = R_0 - (\mu - a^*)^2 - \sigma^2 = @toy_J@$，$\partial J/\partial\mu = -2(\mu - a^*) = @toy_true@$。

    REINFORCE 的单样本估计是 $\hat g = r(a)\cdot\frac{a-\mu}{\sigma^2}$。问题出在底分 $R_0$：几乎每个 $a$ 的奖励都在 10 附近，都是正的，
    所以**每一个**采到的动作都会被"加强"，只是加强得多一点或少一点；真正有用的信息——哪个动作比别的好——淹没在 $R_0$ 带来的大幅波动里。
    在 $b=0$ 时这个估计的方差是 @var_b0@，而我们要估计的量只有 2。
    """),
    T(r"""
    ### 基线：减掉"平时的水平"

    把 $G_t$ 换成 $G_t - b(S_t)$，$b$ 叫**基线**（baseline），可以是任意一个**只依赖状态、不依赖动作**的函数：

    $$
    \nabla_\theta J = \mathbb{E}\Big[\sum_t \big(G_t - b(S_t)\big)\,\nabla_\theta\log\pi_\theta(A_t\mid S_t)\Big] . \tag{8}
    $$

    **为什么不改变期望？** 只要证明多出来的那一项期望为 0：

    **第 1 步**，固定第 $t$ 步，先对动作 $A_t$ 取期望：$\mathbb E\big[b(S_t)\nabla\log\pi(A_t|S_t)\big] = \mathbb E_{S_t}\Big[\sum_a\pi(a|S_t)\, b(S_t)\,\nabla\log\pi(a|S_t)\Big]$。

    **第 2 步**，$b(S_t)$ 与 $a$ 无关，提到求和外面：$= \mathbb E_{S_t}\Big[b(S_t)\sum_a\pi(a|S_t)\nabla\log\pi(a|S_t)\Big]$。

    **第 3 步**，括号里的求和正是引理里的得分函数期望，等于 0。所以整项为 0，(8) 和 (5) 的期望完全相同。

    **为什么能降方差？** 期望不变，但每个样本的大小变了。$b$ 取"平时的水平"时，$G_t - b$ 有正有负：比平时好的动作被加强、比平时差的被削弱，
    不再是"所有动作都加强、只是程度不同"。

    下面的交互图就是上面的一步决策问题。每个 $b$ 取 @toy_n@ 个单样本估计画成直方图。
    """),
    pp.Figure(F.fig_toy_baseline(), caption="一维高斯策略（$\\mu=0,\\ \\sigma=1,\\ a^*=1,\\ R_0=10$）：左图是 @toy_n@ 个单样本估计的直方图"
                                            "（超出 ±50 的样本计入两端的柱子；所有 b 用同一组动作样本，只有 b 不同），红线为样本均值，黄色虚线为真梯度；右图是方差的解析式（`variance_of_estimate`），"
                                            "黄色虚线是方差最小的 $b^*$。".replace("@toy_n@", V["toy_n"])),
    try_it("从 b = 0 开始，依次拖到 6、20、−10。直方图的**宽度**变化很大（b = 0 时方差 @var_b0@，b = 6 时 @var_bstar@），"
           "但红线（样本均值）始终在黄线附近：b = 0 时均值 @emp0_m@ ± @emp0_se@，b = 6 时 @emp6_m@ ± @emp6_se@，"
           "b = 20 时 @emp20_m@ ± @emp20_se@（± 是 95% 置信区间）。这就是\"基线不改变期望、只改变方差\"。"),
    pp.Answer(T(r"""
    记 $g = \partial\log\pi/\partial\mu$，单样本估计 $\hat g = (r - b)\,g$。

    第 1 步，期望与 $b$ 无关（上面已证）：$\mathbb E[\hat g] = \nabla J$。

    第 2 步，方差 $= \mathbb E[\hat g^2] - (\nabla J)^2 = \mathbb E[(r-b)^2 g^2] - (\nabla J)^2$，只有第一项和 $b$ 有关。

    第 3 步，对 $b$ 求导并令其为 0：$-2\,\mathbb E[(r-b)\,g^2] = 0$，得

    $$ b^* = \frac{\mathbb E[r\,g^2]}{\mathbb E[g^2]} . $$

    第 4 步，代入这个例子。$a = \mu + \sigma z$，$z\sim\mathcal N(0,1)$，记 $c = \mu - a^*$，则 $g = z/\sigma$，$r = R_0 - (c + \sigma z)^2$。
    用 $\mathbb E[z^2] = 1$、$\mathbb E[z^4] = 3$、奇数阶矩为 0：$\mathbb E[g^2] = 1/\sigma^2$，$\mathbb E[r g^2] = (R_0 - c^2 - 3\sigma^2)/\sigma^2$，
    所以 $b^* = R_0 - c^2 - 3\sigma^2 = 10 - 1 - 3 = @toy_bstar@$，方差从 @var_b0@ 降到 @var_bstar@（@var_ratio@ 倍）。

    第 5 步，和"平均奖励" $J = @toy_J@$ 比一比：$b = J$ 时方差是 @var_bm@，和最优值差得不多。
    这说明实际中用**状态价值** $b(s)\approx V^\pi(s)$（"在这个状态下平时能拿多少"）当基线，已经足够好；精确的 $b^*$ 很少有人去算。
    """), summary="选读：方差最小的常数基线 $b^*$"),
    T(r"""
    ### 常用的三种权重 Ψ_t

    | 做法 | $\Psi_t$ | 期望梯度 | 说明 |
    |---|---|---|---|
    | 无基线 | $G_t$ | 无偏 | 最朴素，方差最大 |
    | 价值基线 | $G_t - V_w(S_t)$ | 无偏（$V_w$ 不依赖动作） | 另训一个价值网络 $V_w$，用 $G_t$ 做 MC 回归（第 07 课） |
    | 回报标准化 | $(G_t - \bar G)/\mathrm{std}(G)$ | 近似无偏 | $\bar G$、std 在同一批数据上算；减均值 ≈ 常数基线，除以标准差 ≈ 自适应地缩放学习率 |

    $G_t - V(S_t)$ 有一个名字：**优势**（advantage）的蒙特卡洛估计——"这一步的实际结果，比这个状态的平均水平好多少"。第 11 课会用 TD 误差来估计它。
    """),
    pp.Callout("warn", "注意：回报标准化不是严格无偏的", r"""
    均值和标准差是用**同一批**数据算的，基线就和这批数据里的动作有了一点点关系，严格说有微小的偏差（批越大越可忽略）。
    更要紧的是除以标准差：它把每一批梯度的尺度都拉到差不多，相当于"自动调学习率"——好处是换一个奖励尺度不用重调学习率，
    坏处是当策略已经很好、一批里回报都差不多时，微小的差别也会被放大成和以前一样大的更新。第 6 节会看到它在 CartPole 上的表现。
    """),
)

# ===========================================================================
# 4 算法与实现
# ===========================================================================
page.section(
    "algorithm",
    pp.Steps([
        ("采样", "用当前策略 $\\pi_\\theta$ 跑 $N$ 个完整的 episode（$N$ = 每次更新的 episode 数，也叫批大小）。"),
        ("算回报", "每个 episode 从后往前：$G_t = R_{t+1} + \\gamma G_{t+1}$，$G_T = 0$。"),
        ("算权重", "$\\Psi_t$ 取 $G_t$、标准化后的 $G_t$、或 $G_t - V_w(S_t)$。"),
        ("更新策略", "沿 $\\frac1N\\sum\\Psi_t\\nabla\\log\\pi_\\theta(A_t|S_t)$ 做一步梯度上升（式 (8)，省掉 $\\gamma^t$）。"),
        ("更新基线", "（价值基线）让 $V_w(S_t)$ 回归 $G_t$。然后**扔掉这批数据**，回到第 1 步。"),
    ]),
    pp.Pseudo(
        """
        输入：策略网络 π_θ，价值网络 V_w（可选），学习率 α_θ、α_w，每次更新的 episode 数 N，折扣 γ
        循环，直到环境步数用完：
            用 π_θ 采 N 个完整 episode：S_0, A_0, R_1, …, S_{T−1}, A_{T−1}, R_T
            对每个 episode，从 t = T−1 倒着算：G_t ← R_{t+1} + γ G_{t+1}（G_T = 0）
            选权重 Ψ_t：
                无基线：      Ψ_t = G_t
                回报标准化：  Ψ_t = (G_t − 均值) / 标准差   （在这一批的所有步上算）
                价值基线：    Ψ_t = G_t − V_w(S_t)
            θ ← θ + α_θ · (1/N) Σ_episode Σ_t Ψ_t ∇_θ log π_θ(A_t | S_t)
            若用价值基线：w ← w − α_w ∇_w 平均_t (V_w(S_t) − G_t)²   （对这一批的所有步取平均）
            丢掉这批数据（同策略：下一次必须用新策略重新采样）
        """,
        title="REINFORCE（带基线）",
    ),
    """
    ### 最小的实现：短走廊（numpy，约 40 行）

    先看最小的版本。短走廊的策略只有一个数 $p = \\sigma(\\theta_R - \\theta_L)$（两个偏好的 softmax），
    $\\nabla\\log\\pi$ 直接用式 (6) 手算；每走一步奖励 $-1$，所以 $G_t = -(T - t)$。基线是一个数 $w$，用 $w \\leftarrow w + \\alpha_w(G_t - w)$ 向回报靠拢。
    这里每一步都立刻更新（Sutton & Barto 第 13.3 节的写法），和后面\"一批更新一次\"的期望方向相同。
    """,
    pp.CodeFile("rlcourse/algos/reinforce.py", snippet="corridor", collapsed=False,
                caption="对应伪代码：第 1 段采样，第 2 段算 $G_t$，第 3 段用 $(G_t - b)\\nabla\\log\\pi$ 更新。"),
    """
    ### 回报与 ∇log π

    `reward_to_go` 对应第 2 步；`softmax_logprob_grad` 是式 (6)，`gaussian_logprob_grad` 是式 (7)。
    网络版本不用手写这两个式子（PyTorch 的 `log_softmax` + 自动求导会算），但测试里会拿它们和自动求导对照，确认推导没错。
    """,
    pp.CodeFile("rlcourse/algos/reinforce.py", snippet="returns", collapsed=False),
    pp.CodeFile("rlcourse/algos/reinforce.py", snippet="logprob", collapsed=True, title="softmax 与高斯的 log π 及其梯度（式 (6)(7)）"),
    """
    ### 网络版：CartPole 上的 REINFORCE

    策略网络是 4 → 32 → 32 → 2 的 MLP（tanh 激活），输出两个动作的偏好 $h$；最后一层用很小的初始化（增益 0.01），
    让初始策略接近\"左右各一半\"。三种权重 $\\Psi_t$ 写在一个函数里：
    """,
    pp.CodeFile("rlcourse/algos/reinforce.py", snippet="weights", collapsed=False),
    """
    训练循环。注意第 4 段的\"损失\"：$L(\\theta) = -\\frac1N\\sum\\Psi_t\\log\\pi_\\theta(A_t|S_t)$，其中 $\\Psi_t$ 当作常数（不求导）。
    对它求梯度恰好得到式 (8) 的样本估计取负号，所以\"最小化 $L$\"就是\"沿策略梯度上升\"。
    采样时用 numpy 前向（比每一步调用一次 PyTorch 快很多），更新时再用 PyTorch 对整批数据一次求梯度。
    """,
    pp.CodeFile("rlcourse/algos/reinforce.py", snippet="train", collapsed=False),
    pp.Callout("warn", "注意：这个\"损失\"不是真正的损失", r"""
    监督学习里，损失越小说明模型越好。这里的 $L$ 只是一个**求梯度的工具**：它的值取决于这一批采到了什么、$\Psi$ 的尺度，
    策略变好时 $L$ 可能变大也可能变小。想看训练进展，要看**回报**曲线，而不是 $L$。另外，$\Psi_t$ 必须 `detach`（这里是 numpy 数组，天然不带梯度）：
    否则策略损失的梯度会顺着 $V_w(S_t)$ 流进价值网络，把价值网络往“让策略损失变小”而不是“拟合 $G_t$”的方向推。
    """),
    """
    ### 连续动作：高斯策略的 REINFORCE

    把第 3 节的一步决策问题拿来训练：参数是 $\\mu$ 和 $\\log\\sigma$，每次采 4 个动作，用式 (7) 的梯度更新。
    基线用奖励的指数滑动平均（只用**更新之前**的数据，所以和这一批的动作无关，不引入偏差）。
    """,
    pp.CodeFile("rlcourse/algos/reinforce.py", snippet="gauss-reinforce", collapsed=True, title="高斯策略 REINFORCE（numpy）"),
    pp.Callout("note", "和 easyRL 仓库的实现对照", r"""
    easyRL 的 `algorithms/policy_gradient/agent.py` 也是 REINFORCE：每个 episode 更新一次（$N=1$）、回报标准化、学习率 $5\times10^{-4}$、
    隐藏层 128（ReLU）、梯度范数裁剪到 0.5、训练 2000 个 episode。两处值得注意：① 它的网络最后一层是 `Softmax`，再交给 `Categorical(probs)` 取对数，
    数值上不如直接输出偏好、用 `log_softmax`（或 `Categorical(logits=...)`）稳定；② 它在采样时就保存了 `log_prob` 的计算图，
    本课是采样完再对整批数据重新算一次前向——两种写法梯度相同，后者更省内存、也方便换成多 episode 的批更新。
    """),
)


# ===========================================================================
# 5 交互仿真
# ===========================================================================
page.section(
    "simulation",
    T("""
    这一节有五个实验，由小到大：短走廊（验证\"能学到随机策略\"）→ 一维高斯策略（连续动作）→ CartPole 参数网格 →
    三种基线的逐 seed 对比 → 梯度方差的直接测量。

    ### 实验 1：短走廊上的 REINFORCE

    初始策略 $\\pi(\\text{右}) = 0.05$（几乎总往左撞墙），每个 episode 最多 200 步（走不出去就截断），每组参数 30 个 seed、各 1000 个 episode。
    """),
    pp.Figure(F.fig_corridor_learning(), wide=True,
              caption="短走廊（Sutton & Barto 例 13.1），30 个 seed。左：每 episode 回报（10 个 episode 滑动平均），"
                      "黄色虚线是最优随机策略的价值 −11.7；右：每个 episode 结束时的 π(右)，黄色虚线是 p* = 0.59。"
                      "实线是 30 个 seed 的均值，色带是 25%~75% 分位。"),
    try_it("先看无基线、k = −13（S&B 图 13.1 的设置）：回报从前 100 个 episode 平均 @cor_nb_first@ 提高到最后 100 个的 @cor_nb_last@，π(右) 从 0.05 慢慢爬向 0.59（1000 个 episode 后平均 @cor_nb13_p@），说明 REINFORCE 确实学到了**随机**策略。"
           "然后把 k 拖到 −9：无基线时最后 100 个 episode 平均 @cor_nb9_last@——步长太大，30 个 seed 里有 @cor_nb9_stuck@ 个冲过头变成近似确定性：π(右) ≈ 1 的在前两格之间来回弹，π(右) ≈ 0 的一直对着墙撞，都走不出去；"
           "切到\"有基线\"，同样的 k = −9 前 100 个 episode 平均就有 @cor_b_first@，最后 100 个 @cor_b_last@，没有一个 seed 卡住。"
           "基线的作用在这里体现为：**能用的步长范围更宽**，因此可以学得更快。"),
    T("""
    ### 实验 2：连续动作——高斯策略学一个加速度

    第 3 节的一步决策问题：$a\\sim\\mathcal N(\\mu, \\sigma^2)$，奖励 $R_0 - (a-1)^2$，从 $\\mu = -1$、$\\sigma = 1$ 出发，每次更新采 4 个动作。
    $\\mu$ 被限制在 $[-5, 5]$（相当于执行器的加速度上下限），$\\log\\sigma$ 被限制在 $[-3, 1]$。
    """),
    pp.Figure(F.fig_gauss_reinforce(), wide=True,
              caption="高斯策略 REINFORCE（`gauss_toy_reinforce`），20 个 seed。左：均值 μ，黄色虚线是最优动作 a* = 1；右：标准差 σ。"
                      "实线是均值，色带是 20 个 seed 的最小~最大范围。"),
    try_it("步长 α = 0.01、无基线，把奖励偏移 R0 从 0 拖到 10、30：期望梯度完全一样（R0 是常数，对 μ 没有影响），"
           "但最终 μ 的标准差从 @gm_nb0_sd@ 涨到 @gm_nb30_sd@，R0 = 30 时 20 个 seed 中@gm_nb30_ok@落在 a* ± 0.1 里。"
           "切到\"有基线\"：三个 R0 的最终结果几乎一样（R0 = 30 时前几十步基线还没跟上，色带比另外两个宽一些；R0 = 30 时标准差 @gm_b30_sd@，@gm_b30_ok@/20 个 seed 收敛）——基线把 R0 自动减掉了。"
           "再看右图：σ 在训练中逐渐变小，策略自己决定\"该少探索了\"。"),
    T("""
    ### 实验 3：CartPole 参数网格

    CartPole：小车上立一根杆，动作是向左推或向右推，杆每多立住一步奖励 +1，最多 500 步。
    每组参数 @nseeds@ 个 seed、各 @total@ 个环境步，γ = 0.99，策略网络 @n_params@ 个参数，Adam 优化器，价值基线的网络结构相同、学习率 0.01。
    """),
    pp.Figure(F.fig_cartpole_grid(), wide=True,
              caption="CartPole 上的 REINFORCE，@nseeds@ 个 seed。左：每 episode 回报（训练时随机策略采样，20 个 episode 滑动平均，按环境步数对齐）；"
                      "右：策略熵，越低说明策略越确定（两个动作时上限 ln 2 ≈ 0.69）。实线是均值，色带是最小~最大范围。".replace("@nseeds@", V["nseeds"])),
    try_it("默认设置（学习率 @d_lr@、每次 @d_bs@ 个 episode）下，依次切换三种基线：最后 20 个 episode 的平均回报分别是 "
           "@m_none_0.003_4@、@m_normalize_0.003_4@、@m_value_0.003_4@，学习曲线下的面积（全程平均回报）@auc_none_0.003_4@、"
           "@auc_normalize_0.003_4@、@auc_value_0.003_4@。"
           "再把\"每次更新的 episode 数\"拖到 1、学习率拖到 1e−02、选\"无基线\"：平均只有 @m_none_0.01_1@，右图的熵在某些 seed 上掉到 0——"
           "策略\"坍塌\"成了永远只按一个方向（回报 9 左右）。同样设置换成价值基线，平均 @m_value_0.01_1@。"),
    T("""
    ### 实验 4：三种做法的逐 seed 曲线

    同一组超参数（学习率 @d_lr@、每次 @d_bs@ 个 episode），把 @nseeds@ 个 seed 的曲线全部画出来（细线），粗线是平均。
    """),
    pp.Figure(F.fig_baseline_compare(), wide=True,
              caption="CartPole，学习率 @d_lr@、每次更新 @d_bs@ 个 episode。细线：每个 seed（20 个 episode 滑动平均）；粗线：@nseeds@ 个 seed 的均值。"
                      .replace("@d_lr@", V["d_lr"]).replace("@d_bs@", V["d_bs"]).replace("@nseeds@", V["nseeds"])),
    T("""
    三种做法最后都能接近 500，但无基线的曲线更散、爬得更慢。差距没有教科书里说的那么夸张，原因之一是我们用了 **Adam**：
    它按梯度的历史均方根自动缩放步长，\"回报尺度太大\"的问题被它吸收了一大半。剩下的差别来自**方向**上的噪声——这正是下一个实验要直接测量的。

    ### 实验 5：梯度方差的直接测量

    上面的学习曲线是\"间接证据\"。这里直接测：取价值基线训练过程中的 4 个策略快照，**冻结**策略参数，然后

    1. 先跑 150 个 episode，拟合常数基线（$G_t$ 的平均）和价值网络 $V(s)$；
    2. 再跑 400 个 episode，用方差最小的估计量取平均，作为\"真梯度\"的参考方向；
    3. 最后再跑 400 个 episode，每个 episode 分别算四种估计量 $\\hat g = \\sum_t\\Psi_t\\nabla\\log\\pi(A_t|S_t)$：
       $\\Psi_t = G_0$（整条回报，式 (4)）、$G_t$（只看之后的回报，式 (5)）、$G_t - b$（常数基线）、$G_t - V(S_t)$（价值基线）。

    三批数据互相独立，所以四种估计量的期望都等于同一个真梯度；γ = 1，没有省略 $\\gamma^t$ 的问题。
    """),
    pp.Figure(F.fig_gradient_variance(), wide=True,
              caption="CartPole，策略网络 @n_params@ 个参数，每个快照 400 个 episode 的单 episode 梯度估计。"
                      "(a) 方差 = $\\mathbb E\\|\\hat g - \\mathbb E\\hat g\\|^2$（各参数方差之和），以\"整条回报\"为 1；"
                      "(b) 从 400 个估计中有放回地抽 B 个取平均（重复 300 次），与参考梯度夹角余弦的平均；"
                      "(c) 每个点是一个 episode 的估计投影到两个方向上（横轴：参考梯度方向；纵轴：与之垂直、整条回报估计波动最大的方向），黑线和星号是参考梯度——和单个 episode 估计的波动相比，它短得几乎看不见，这正是\"方差大\"的直观含义；"
                      "(d) 沿参考方向的分量与参考梯度之差，误差棒同时计入两批数据的抽样误差。".replace("@n_params@", V["n_params"])),
    try_it("选\"训练 1 万步\"（快照策略平均回报 @ret_10000@）：(a) 里整条回报 → reward-to-go → 常数基线 → 价值基线，方差依次是 1、@rel_rtg_10000@、"
           "@rel_const_10000@、@rel_value_10000@；(b) 里每次用 4 个 episode 时，四种估计与真梯度夹角的余弦平均是 @cos_full_4_10000@、@cos_rtg_4_10000@、"
           "@cos_const_4_10000@、@cos_value_4_10000@——用整条回报时，哪怕平均 64 个 episode，余弦也只有 @cos_full_64_10000@，还不如价值基线只用 1 个 episode 的 @cos_value_1_10000@。"
           "(c) 里红点（整条回报）散成一大片，青色点（价值基线）紧紧围着黑色星号（参考梯度）。(d) 里四个点都在 0 附近：**期望一样，方差不一样**。"
           "再切到\"训练开始\"：此时 episode 很短、回报主要由随机动作决定，价值网络只能解释一部分回报（R² = @r2_0@），价值基线和常数基线的方差差不多（@rel_value_0@ 对 @rel_const_0@）。"),
    pp.Callout("key", "实验 5 说明了什么", T("""
    - **因果性**（用 $G_t$ 代替 $G_0$）是免费的降方差：训练 1 万步的快照上方差降到原来的 @rel_rtg_10000@。
    - **基线**再降一截；基线越能预测回报（$V$ 的 R² 越高），降得越多。训练 2 万步时价值基线比整条回报的方差小 @ratio_20000@ 倍。
    - 方差直接决定**每次更新需要多少数据**：要让方向基本靠谱（余弦 > 0.5），整条回报需要的 episode 数比价值基线多一个数量级以上。
    - 四种估计量的均值在误差范围内一致——基线不改变期望，这是实测出来的，不只是推导出来的。
    """)),
)

# ===========================================================================
# 6 调参与失效模式
# ===========================================================================
def grid_md_table():
    head = "| 基线 | N（每次更新的 episode 数） | " + " | ".join(f"学习率 {lr:g}" for lr in F.LRS) + " |\n"
    head += "|---|---|" + "---|" * len(F.LRS) + "\n"
    rows = []
    for bs in F.BATCHES:
        for b, label in F.BASE_LABELS.items():
            cells = []
            for lr in F.LRS:
                s = gs(lr, b, bs)
                best = max(gs(lr2, b2, bs)["auc"] for lr2 in F.LRS for b2 in F.BASE_LABELS)
                txt = f"{s['mean']:.0f}（{s['auc']:.0f}）"
                cells.append(f"**{txt}**" if s["auc"] == best else txt)
            rows.append(f"| {label} | {bs} | " + " | ".join(cells) + " |")
    return head + "\n".join(rows)


fails = F.fail_stats()
upd = {bs: int(np.mean([len(lg["update_steps"]) for lg in F.runs_of(1e-3, "value", bs)])) for bs in F.BATCHES}
V.update({"fail0_peak": f0(fails[0]["peak"]), "fail0_at": f"{fails[0]['peak_at'] / 1000:.0f}k",
          "fail0_final": f0(fails[0]["final"]), "fail2_final": f0(fails[2]["final"]),
          "fail3_final": f0(fails[3]["final"]), "fail3_at": f"{fails[3]['peak_at'] / 1000:.0f}k",
          "fail3_peak": f0(fails[3]["peak"]), "fail1_final": f0(fails[1]["final"]),
          "upd1": f"{upd[1]}", "upd16": f"{upd[16]}"})
n_vb, worst = 0, []
for lr in F.LRS:
    for bs in F.BATCHES:
        if max(F.BASE_LABELS, key=lambda b: gs(lr, b, bs)["auc"]) == "value":
            n_vb += 1
        if not (lr == 1e-2 and bs == 1):
            worst.append(gs(lr, "value", bs)["min"])
V["n_value_best"] = f"{n_vb}"
V["value_worst"] = f0(np.floor(min(worst) / 10) * 10)
for bs in F.BATCHES:
    V[f"best_lr_{bs}"] = f"{max(F.LRS, key=lambda lr: gs(lr, 'value', bs)['auc']):g}"

page.section(
    "tuning",
    T("""
    ### 敏感性一览

    下表是实验 3 全部 27 组参数的结果：每格是\"最后 20 个 episode 的平均回报（全程平均回报）\"，@nseeds@ 个 seed 平均；
    N 相同的每三行（9 格）里，全程平均最高的一格加粗。全程平均（学习曲线下的面积）同时反映\"学得多快\"和\"最后多好\"。
    """),
    pp.Markdown(grid_md_table()),
    T("""
    从表里能读出三条规律：

    1. **价值基线最稳。** @n_value_best@ 个 (学习率, N) 组合里，价值基线的全程平均都是三种做法中最高的；
       除了学习率 0.01、N = 1 那组有一个 seed 崩溃到个位数，其余组合都没有 seed 崩溃（最差的 seed 也有 @value_worst@ 分以上，低分主要是学得慢）。
    2. **学习率和 N 要一起调。** 环境步数固定为 @total@ 时，N 越大，更新次数越少：价值基线、学习率 0.001 时，N = 1 平均做了 @upd1@ 次更新，N = 16 只有 @upd16@ 次，
       所以 N = 16 配 0.001 学不完。大批次的梯度更准，可以配更大的学习率（N = 16 时 0.01 最好）；小批次的梯度噪声大，学习率要小。
    3. **无基线 + 小批次 + 大学习率是最危险的组合。** 学习率 0.01、N = 1、无基线时平均只有 @m_none_0.01_1@。
    """),
    pp.Callout("prod", "调参经验", """
    先固定一个够用的 N（离散动作的小任务 4~16 个 episode，或者按环境步数凑够几千步），再扫学习率（按 3 倍间隔：1e−4、3e−4、1e−3……）。
    学习率是 REINFORCE 最敏感的超参数；基线首选价值网络，回报标准化作为\"零成本\"的备选。至少 3 个 seed 再下结论——
    从上表可以看到，同一组参数最好和最差的 seed 可以差几百分。
    """),
    T("""
    ### 失效模式 1：学会了又忘掉

    下面四条曲线都是从上面的网格里挑出来的**真实** seed，不是专门构造的。
    """),
    pp.Figure(F.fig_failure(), wide=True,
              caption="从 CartPole 参数网格中挑出的 4 个失败 seed。左：回报；右：策略熵。熵掉到 0 意味着策略变成了确定性的。"),
    T("""
    红线（学习率 0.01、无基线、N = 4）在 @fail0_at@ 步左右回报已经到了 @fail0_peak@，之后突然掉到 @fail0_final@，右图的熵同时掉到 0。
    发生了什么？

    - 一次噪声很大的更新把策略推到了\"几乎总按同一个方向\"的区域；
    - 策略差了，**下一批数据也是这个差策略采的**（同策略），episode 只有十来步，基本得不到有用的信号；
    - 更糟的是，当 $\\pi(a|s)\\to 1$ 时，由式 (6)，被选中动作的 $\\nabla_h\\log\\pi = \\mathrm{onehot}(a) - \\pi \\to 0$，另一个动作又几乎采不到——梯度消失，再也爬不出来。

    黄线（同样无基线、学习率 0.01，但 N = 1）也一样，最后熵接近 0、回报 @fail1_final@。价值基线也不能完全避免这种情况（蓝线，学习率 0.01、N = 1，最后 @fail2_final@），
    回报标准化在 N = 1 时也会\"学会又掉下去\"（绿线，@fail3_at@ 步到 @fail3_peak@ 后掉到 @fail3_final@）。
    根本原因是：策略梯度只告诉我们\"往哪个方向走\"，没告诉我们\"走多远还安全\"。
    """),
    pp.Callout("warn", "注意：只看一个 seed 会得出完全相反的结论", T("""
    红线那个 seed 在 @fail0_at@ 步时滑动平均回报已经是 @fail0_peak@，如果只跑这一个 seed、在那时停止训练，你会以为\"学习率 0.01 无基线很好\"。
    RL 的结论一定要看多个 seed，并且看完整的训练曲线，而不是某个时刻的最好成绩。
    """)),
    pp.Cards([
        ("学习率太大", "熵迅速掉到 0、回报突然崩溃且回不来。办法：减小学习率；梯度范数裁剪（easyRL 的代码裁到 0.5）。"),
        ("学习率太小 / N 太大", "曲线平稳但爬得很慢，预算用完还没学会。办法：按更新次数而不是 episode 数思考，N 大时配大学习率。"),
        ("没有基线", "单个 seed 曲线锯齿很大，seed 之间差别大；奖励整体偏移（比如每步 +1 的存活奖励）会直接放大方差。办法：价值基线或回报标准化。"),
        ("熵过早坍塌", "策略还没学好就变成确定性的，之后再也采不到另一个动作。办法：在损失里加熵奖励 $-\\beta\\,H(\\pi)$（第 11 课），或者限制每次更新的幅度（第 12 课 PPO）。"),
    ]),
    """
    ### 失效模式 2：稀疏奖励与长时域

    REINFORCE 要等 episode 结束才能更新。如果奖励只在最后出现（比如\"安全到达目的地 +1\"），而随机策略几乎到不了终点，
    所有 $G_t$ 都是 0，梯度也是 0，什么都学不到。时域越长，$G_t$ 里叠加的随机奖励越多，方差越大。
    这两个问题在第 11 课（用 TD 自举代替完整回报）和第 16 课（模仿学习先给一个像样的初始策略）里处理。
    """,
)

# ===========================================================================
# 7 工程实践
# ===========================================================================
page.section(
    "production",
    T("""
    ### REINFORCE 在工业界的位置

    几乎没有人直接用原版 REINFORCE 训练一个车载策略：它是**同策略**的，每批数据只用一次，样本效率很低——
    CartPole 这样的玩具问题也要几万步，换成高保真的驾驶仿真，几万个 episode 意味着几百上千小时的仿真时间。
    工程上用的是它的后代：**PPO**（第 12 课，同一批数据多用几轮，并限制每次更新的幅度）和 **SAC**（第 14 课，离策略、可以用回放）。

    但这一课的三个核心零件——**得分函数估计** $\\Psi\\nabla\\log\\pi$、**基线**、**回报标准化**——在这些算法里一个不少。读懂了 REINFORCE，后面的策略方法就只是\"换一个更好的 $\\Psi$\"和\"给步长加约束\"。
    """),
    pp.Cards([
        ("不可导的评价指标", "规划模块的很多评价指标不可导：碰撞与否、是否违反交规、通过率、人工评分。只要模型输出的是一个**分布**（比如从多条候选轨迹中按概率选一条），"
                          "就能用 $\\nabla\\log\\pi$ 乘以评价得分来更新——不需要评价函数可导，也不需要仿真器可导。"),
        ("组内基线（GRPO / RLOO）", "大语言模型的强化学习微调里很流行的 GRPO、RLOO，本质就是本课的 REINFORCE + 基线：对同一个输入采样一组输出，"
                                 "用组内平均得分当基线（RLOO 用\"除自己以外\"的平均，严格无偏），GRPO 再除以组内标准差——正是第 3 节的\"回报标准化\"。"
                                 "同样的思路可以用在\"同一场景采样多条轨迹、互相比较\"的轨迹生成模型上。"),
        ("高斯策略的工程细节", "$\\log\\sigma$ 作为独立参数（不随状态变）最稳；给 $\\log\\sigma$ 设上下限；动作有物理上下限时，"
                            "用 tanh 把采样结果压到范围内并修正 log-prob（第 14 课），而不是简单截断。"),
        ("观测与奖励的尺度", "观测做标准化（运行均值方差）；奖励尺度相差悬殊时，回报标准化或价值基线必不可少；"
                          "同时监控策略熵、梯度范数和 KL 散度，熵突然掉到 0 往往是崩溃的前兆（第 6 节红线）。"),
    ]),
    pp.Callout("prod", "和 classic-pnc 对照", """
    classic-pnc 第 49 课用策略梯度最直观的版本（随机搜索）调 LQR 的两个增益：结构（线性反馈）由人定，数据只负责定几个数——那是\"参数少、结构强\"的极端，要估计的梯度只有两维，方差小得多；
    本课的 CartPole 策略有 1,282 个参数、几乎没有先验结构，梯度是 1,282 维的，噪声大得多。工程上越往\"给策略加结构\"的方向靠，策略梯度越好用：
    比如只学 IDM / ACC 跟车模型的几个参数（见 classic-pnc 第 39 课），或者只学 Frenet 采样规划（classic-pnc 第 33 课）里候选轨迹的代价权重，
    而不是从像素直接学方向盘转角。另外，classic-pnc 第 41 课的博弈中出现的**混合策略**，就是本课第 2 节\"随机策略可能更优\"的博弈版本。
    """),
    pp.Callout("warn", "注意：线上不能\"随机试\"", """
    策略梯度靠采样探索：σ 越大探索越多。训练只能在仿真里做；部署时一般取均值动作（$a = \\mu_\\theta(s)$，即确定性执行），
    并且所有动作都要经过安全层（第 17 课）。训练用的随机策略和部署用的确定性策略表现会不同，评估时要分开报告（第 08 课的\"训练回报 vs 评估回报\"）。
    """),
)

# ===========================================================================
# 8 练习与延伸阅读
# ===========================================================================
page.section(
    "exercises",
    T("""
    ### 本课小结

    1. 策略方法直接学 $\\pi_\\theta(a|s)$：能处理连续动作，能学到随机策略（短走廊的 $p^* = @p_star@$，价值 @j_star@，远好于 ε-greedy 的 @eg_r@）。
    2. 策略梯度定理：$\\nabla J = \\mathbb E[\\sum_t \\gamma^t G_t\\nabla\\log\\pi_\\theta(A_t|S_t)]$（代码里通常省掉 $\\gamma^t$）。三个关键步骤：对数导数技巧把梯度变成期望；环境模型在 $\\nabla\\log P(\\tau)$ 里被消掉；因果性去掉过去的奖励。
    3. softmax：$\\nabla_h\\log\\pi(a) = \\mathrm{onehot}(a) - \\pi$；高斯：$\\partial_\\mu\\log\\pi = (a-\\mu)/\\sigma^2$，$\\partial_{\\log\\sigma}\\log\\pi = (a-\\mu)^2/\\sigma^2 - 1$。
    4. 基线 $b(s)$ 不改变期望梯度（因为 $\\mathbb E[\\nabla\\log\\pi] = 0$），却能大幅降方差；CartPole 上实测，价值基线的方差只有整条回报的几十分之一（训练 2 万步时小 @ratio_20000@ 倍）。
    5. REINFORCE 的弱点：同策略、要等 episode 结束、学习率稍大就会熵坍塌\"学会又忘掉\"。下一课的 Actor-Critic 用 TD 误差代替 $G_t - V(S_t)$，不必等到 episode 结束就能更新。
    """),
    """
    ### 练习一：确认理解

    **1.** 三个动作的偏好 $h = [1, 0, -1]$。求 softmax 概率 $\\pi$，以及采样到动作 2（偏好为 −1 的那个）时的 $\\nabla_h\\log\\pi$。
    """,
    answer("$e^h = [2.718, 1, 0.368]$，和为 4.086，$\\pi = [0.665, 0.245, 0.090]$（和第 3 节的例子一样——偏好整体平移不改变 softmax）。"
           "$\\nabla_h\\log\\pi(2) = \\mathrm{onehot}(2) - \\pi = [-0.665, -0.245, 0.910]$。"),
    """
    **2.** 高斯策略 $\\mu = 0.5$、$\\sigma = 0.5$，采样到 $a = 1$，这一步的权重 $\\Psi = -3$（比平时差）。梯度上升后 $\\mu$ 和 $\\sigma$ 分别往哪个方向变？
    """,
    answer("$\\partial_\\mu\\log\\pi = (1-0.5)/0.25 = 2$，乘以 $\\Psi=-3$ 得 $-6$：$\\mu$ **变小**，远离这个不好的动作。"
           "$\\partial_{\\log\\sigma}\\log\\pi = 0.25/0.25 - 1 = 0$：这个动作恰好在一个 $\\sigma$ 处，$\\sigma$ 不变。"),
    """
    **3.** 基线为什么可以依赖状态 $s$，却不能依赖动作 $a$？如果用 $b = Q(s, a)$ 当基线，会发生什么？
    """,
    answer("证明里第 2 步要把 $b$ 提到 $\\sum_a$ 外面，只有 $b$ 不含 $a$ 才行。若 $b$ 依赖 $a$，多出来的项 $\\mathbb E[b(s,a)\\nabla\\log\\pi]$ 一般不为 0，梯度就有偏了。"
           "特别地，$\\Psi_t = G_t - Q(S_t, A_t)$ 的期望（给定 $S_t, A_t$）是 0，梯度估计的期望变成 0，什么都学不到。正确的做法是 $Q(s,a) - V(s)$，即第 11 课的优势函数。"),
    """
    **4.** 一批数据里所有 episode 的回报都一样（比如都是 500），回报标准化之后会怎样？价值基线呢？
    """,
    answer("注意标准化用的是每一步的 $G_t$，不是 episode 回报。同一个 episode 里 $G_t$ 随剩余步数递减（γ = 0.99、500 步的 episode：开头 $G_0\\approx 99$，最后几十步才明显下降，最后一步 $G_{T-1} = 1$），"
           "所以标准差不为 0；标准化后前段为正、最后一段为负——这会\"惩罚\"episode 末尾的动作，即使它们并没有做错（只是剩下的步数少）。"
           "价值基线若能根据状态预测出\"剩下多少步\"，$G_t - V(S_t)\\approx 0$，更新几乎为 0，更合理。这也是价值基线比标准化更好的一个原因。"),
    """
    **5.** 为什么 REINFORCE 是同策略的？能不能像 DQN 一样把旧数据放进回放池里反复用？
    """,
    answer("式 (5) 的期望是在**当前**策略 $\\pi_\\theta$ 下取的，样本必须来自 $\\pi_\\theta$。旧数据来自旧策略，直接用会得到错误方向。"
           "要复用旧数据，需要用重要性采样比 $\\pi_\\theta(a|s)/\\pi_{\\text{old}}(a|s)$ 修正——这正是第 12 课 PPO 的出发点。"),
    T("""
    ### 练习二：动手实践

    **6.** 在实验 3 的交互图里，固定价值基线，找出 N = 1、4、16 各自最好的学习率。最好的学习率随 N 怎样变化？和\"梯度噪声越小可以走得越大\"一致吗？

    **7.**（编程）在 `train_reinforce` 的损失里加熵奖励：`loss = loss - beta * entropy`，取 β = 0.01、0.05，用第 6 节的红线设置（学习率 0.01、无基线、N = 4，seed 4）重跑。熵还会坍塌吗？最终回报呢？

    **8.**（编程）按式 (5) 严格加上 $\\gamma^t$ 因子（每个 episode 内第 $t$ 步的权重乘 $0.99^t$），在默认设置上跑 3 个 seed，和不加的版本比较。哪个学得快？为什么？

    **9.**（编程）把高斯策略 REINFORCE 用到跟车环境：`CarFollowingEnv(horizon=100)`，策略网络输出 $\\mu$，$\\log\\sigma$ 是独立参数，动作 = 加速度裁剪到 $[-5, 2]$。
    用价值基线，训练 20 万步、3 个 seed，和 `acc_baseline` 比较平均回报与碰撞率。
    """),
    answer("**第 6 题**：按全程平均回报，N = 1 时最好的学习率是 @best_lr_1@，N = 4 时 @best_lr_4@，N = 16 时 @best_lr_16@。N 越大，单次估计越准、更新次数越少，最优学习率越大，与直觉一致。"
           "\n\n**第 7 题**：熵奖励把策略往\"更随机\"的方向拉，使 $\\pi$ 不容易贴到 0 或 1，梯度不会消失；β 太大则策略一直很随机，回报上不去。"
           "\n\n**第 8 题**：加 $\\gamma^t$ 后，episode 后段的动作权重变小（第 300 步只剩 $0.99^{300}\\approx 0.05$），CartPole 里\"后期别倒\"的学习信号被削弱，通常学得更慢。"
           "这就是实践中省掉 $\\gamma^t$ 的原因。"
           "\n\n**第 9 题**：注意观测和奖励的尺度，σ 的初值不要太大（例如 1 m/s²）；碰撞惩罚很大时价值基线尤其重要。和 ACC 比较时要用均值动作评估。",
           summary="第 6~9 题提示"),
    T("""
    ### 练习三：思考题

    **10.** 第 5 步说\"不需要环境模型\"。可是 classic-pnc 第 15 课的最优控制要用模型求导。如果我们**有**一个可导的车辆模型，
    除了 REINFORCE，还可以怎样求 $\\nabla_\\theta J$？两种梯度估计各有什么优缺点？

    **11.** 实验 5 训练开始时（快照回报约 @ret_0@），价值基线的方差和常数基线差不多（@rel_value_0@ 对 @rel_const_0@）；训练 2 万步后，价值基线的方差只有常数基线的 1/@vc_20000@。
    用\"基线越能预测回报，降方差越多\"解释这个变化。如果状态里没有包含\"已经过了多少步\"，CartPole 的 $V(s)$ 最多能有多准？

    **12.** 短走廊里最优策略是随机的，因为智能体分不清自己在哪一格。自动驾驶中有哪些\"看起来一样、其实不一样\"的状态？
    遇到这种情况，你会让车辆的策略\"随机一点\"，还是想办法让状态更完整（加传感器、加历史帧、加地图）？
    """),
    answer("**第 10 题**：可以沿着模型反向传播（路径导数 / 重参数化，pathwise derivative）：$a = \\mu_\\theta(s) + \\sigma\\epsilon$，奖励和动力学都可导时，"
           "直接对 $\\theta$ 求导，方差通常远小于得分函数估计；代价是需要可导且足够准的模型，碰撞这类不连续事件不可导，模型误差会被策略利用。"
           "第 13、14 课的 DDPG/SAC 用学到的 Q 函数代替模型做路径导数，第 15 课的模型基 RL 会再谈。"
           "\n\n**第 11 题**：基线能消掉的，只是回报里\"能由状态预测\"的那部分波动。初始策略下 episode 只有二十步左右，回报主要由随机动作决定，状态只能预测一部分（R² = @r2_0@，而且是在拟合数据上算的，偏乐观）；梯度方差里每一步的 $\\Psi_t$ 还要乘上 $\\nabla\\log\\pi$，基线要在“$\\Psi_t$ 大、得分函数也大”的那些步上预测准才真正有用，所以这时它的方差和常数基线差不多，并没有明显更小。"
           "策略变好后，杆的角度、角速度和小车位置能较好地预测\"还能撑多久\"，R² 升到 @r2_20000@。"
           "CartPole 的观测不含时间，而 500 步的截断与时间有关，所以接近 500 步时 $V(s)$ 无法区分\"还剩 10 步\"和\"还剩 400 步\"，这部分方差基线消除不了。"
           "\n\n**第 12 题**：开放问题。例如：被大车遮挡的路口（看不到横向来车）、施工区临时改道、无保护左转时对向车的意图。"
           "工程上首选让状态更完整（多传感器融合、历史轨迹、高精地图、意图预测）；对剩下的不确定性，用保守的确定性策略加安全层，"
           "而不是让车\"随机地\"走——随机性在仿真训练里有用，在实车上往往难以验证。",
           summary="第 10~12 题提示"),
    """
    ### 延伸阅读

    - R. J. Williams, *Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning*, Machine Learning 8, 1992.（REINFORCE 的原始论文，已经提出了基线）
    - R. S. Sutton, D. McAllester, S. Singh, Y. Mansour, *Policy Gradient Methods for Reinforcement Learning with Function Approximation*, NeurIPS 2000.（策略梯度定理）
    - R. S. Sutton, A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed., 2018，第 13 章（例 13.1 短走廊、图 13.1/13.2 有无基线的对比）。
    - E. Greensmith, P. L. Bartlett, J. Baxter, *Variance Reduction Techniques for Gradient Estimates in Reinforcement Learning*, JMLR 5, 2004.（最优基线）
    - P. Thomas, *Bias in Natural Actor-Critic Algorithms*, ICML 2014.（省略 $\\gamma^t$ 带来的偏差）
    - J. Peters, S. Schaal, *Reinforcement Learning of Motor Skills with Policy Gradients*, Neural Networks 21, 2008.（策略梯度在机器人连续控制上的综述）
    - J. Achiam, *Spinning Up in Deep RL: Intro to Policy Optimization*, OpenAI, 2018.（\"reward-to-go\"与基线的通俗推导）
    - A. Ahmadian et al., *Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs*, ACL 2024.（RLOO）
    - Z. Shao et al., *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*, 2024.（GRPO：组内基线 + 标准化）
    """,
)

if __name__ == "__main__":
    out = page.write()
    size = os.path.getsize(out) / 1e6
    print(f"写入 {out}（{size:.2f} MB），总用时 {time.time() - T0:.1f} s")
