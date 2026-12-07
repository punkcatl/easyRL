"""08 DQN：经验回放与目标网络 → 生成 index.html。

运行：  make page LESSON=08_dqn
   或： env PYTHONPATH= ~/miniconda3/envs/rl-course/bin/python lessons/08_dqn/build_page.py
输出：  lessons/08_dqn/index.html
页面上的数字全部来自 figures.py 里的实验（缓存在 course/.cache/08_dqn/）。
冷启动（无缓存）约 62 个训练任务，4 进程并行；有缓存时 1 分钟内重建。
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
F.correlation_data()
F.run_all()                      # 先并行训练（fork 前父进程不做 torch 训练）
print(f"训练/读缓存用时 {time.time() - T0:.1f} s")

# ---------------------------------------------------------------------------
# 页面里用到的数字
# ---------------------------------------------------------------------------
B = F.BASE
corr = F.correlation_data()
abl = dict(F.ablation_table())
sw = F.sweep_table()
h_mse, h_hub = F.huber_stats()
car = F.car_summary()
speed = F.env_speed()
nparams = F.q_net_params()
q_end, _ = F.terminal_td_error()
steps_d, ev_d, tr_d, logs_d = F.default_stats()


def f0(x):
    return f"{x:.0f}"


def f1(x):
    return f"{x:.1f}"


def f2(x):
    return f"{x:.2f}"


def g3(x):
    return f"{x:.3g}"


def sci(x):
    """1.3e+07 → 1.3×10⁷（正文里比 e 记法好读）。"""
    m, e = f"{x:.1e}".split("e")
    sup = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return f"{m}×10{str(int(e)).translate(sup)}"


def sweep_row(label, idx):
    return sw[label][idx]


LR, BUF, TP, EPS = (s[0] for s in F.SWEEP)
ac_theta = corr["ac"]["杆角 θ"]
ac_x = corr["ac"]["位置 x"]
hw_ms = speed["highway-v0（highway-env 默认配置）"] * 1e3
cp_us = speed["CartPole-v1"] * 1e6
car_us = speed["跟车 CarFollowingEnv"] * 1e6
eps_500 = max(0.01, 0.995 ** 500)
# 第 3 步"追自己尾巴"的数值例子
eta, gam = 0.5, 0.99

# 跟车闭环回放：追尾最多的 seed 与回报最好的 seed（"试试看"用）
_car_rolls = [lg["rollouts"] for lg in F.car_logs()]
_acc_rolls = F.acc_reference()["rolls"]
_worst = int(np.argmax([sum(r["collision"] for r in rs) for rs in _car_rolls]))
_best = int(np.argmax([sum(r["return"] for r in rs) for rs in _car_rolls]))
_switch = np.mean([(np.diff(r["a"]) != 0).sum() for rs in _car_rolls for r in rs])

V = {
    "gamma": f"{B.gamma}", "lr": f"{B.lr:g}", "batch": f"{B.batch_size}", "buf": f"{B.buffer_size:,}",
    "tf": f"{B.train_freq}", "tp": f"{B.target_period}", "tp_env": f"{B.target_period * B.train_freq}",
    "eps_end": f"{B.eps_end}", "eps_decay": f"{B.eps_decay_steps:,}", "steps": f"{B.total_steps:,}",
    "starts": f"{B.learning_starts:,}", "hidden": "×".join(map(str, B.hidden)),
    "nseeds": f"{len(F.SEEDS)}", "ngrid": f"{len(F.GRID_SEEDS)}",
    "reuse": f0(B.batch_size / B.train_freq),
    "n_updates": f"{logs_d[0]['n_updates']:,}",
    "params_cp": f"{nparams['cartpole']:,}", "params_hw": f"{nparams['highway']:,}",
    "ac1": f2(ac_theta[1]), "ac10": f2(ac_theta[10]), "ac30": f2(ac_theta[30]), "acx30": f2(ac_x[30]),
    "std_seq": f"{corr['std_seq']:.3f}", "std_rand": f"{corr['std_rand']:.3f}",
    "std_ratio": f1(corr["std_rand"] / corr["std_seq"]),
    # 消融
    "full_last": f0(abl["完整 DQN"]["last"]), "full_best": f0(abl["完整 DQN"]["best"]),
    "full_auc": f0(abl["完整 DQN"]["auc"]), "full_q": f0(abl["完整 DQN"]["qlast"]),
    "full_qmax": f0(abl["完整 DQN"]["qmax"]),
    "norep_last": f0(abl["去掉经验回放"]["last"]), "norep_auc": f0(abl["去掉经验回放"]["auc"]),
    "norep_qmax": g3(abl["去掉经验回放"]["qmax"]),
    "notgt_last": f0(abl["去掉目标网络"]["last"]), "notgt_auc": f0(abl["去掉目标网络"]["auc"]),
    "notgt_qmax": g3(abl["去掉目标网络"]["qmax"]),
    "none_last": f0(abl["两者都去掉"]["last"]), "none_auc": f0(abl["两者都去掉"]["auc"]),
    "none_qmax": g3(abl["两者都去掉"]["qmax"]), "none_best": f0(abl["两者都去掉"]["best"]),
    "pure_last": f0(abl[F.PURE]["last"]), "pure_auc": f0(abl[F.PURE]["auc"]), "pure_qmax": sci(abl[F.PURE]['qmax']),
    "full_jump": f0(abl["完整 DQN"]["jump"]), "norep_jump": f0(abl["去掉经验回放"]["jump"]),
    "notgt_jump": f0(abl["去掉目标网络"]["jump"]), "none_jump": f0(abl["两者都去掉"]["jump"]),
    "pure_jump": f0(abl[F.PURE]["jump"]),
    # 训练 vs 评估
    "tr_last": f0(tr_d[:, -5:].mean()), "ev_last": f0(ev_d[:, -5:].mean()),
    # 敏感性
    "lr1": f0(sweep_row(LR, 0)[1]), "lr3": f0(sweep_row(LR, 2)[1]), "lr4": f0(sweep_row(LR, 3)[1]),
    "lr4_q": g3(sweep_row(LR, 3)[2]),
    "buf1": f0(sweep_row(BUF, 0)[1]), "buf2": f0(sweep_row(BUF, 1)[1]), "buf3": f0(sweep_row(BUF, 2)[1]),
    "buf4": f0(sweep_row(BUF, 3)[1]),
    "tp1": f0(sweep_row(TP, 0)[1]), "tp1_q": g3(sweep_row(TP, 0)[2]), "tp2": f0(sweep_row(TP, 1)[1]),
    "tp2_q": g3(sweep_row(TP, 1)[2]), "tp3": f0(sweep_row(TP, 2)[1]), "tp4": f0(sweep_row(TP, 3)[1]),
    "tp4_q": g3(sweep_row(TP, 3)[2]),
    "eps1": f0(sweep_row(EPS, 0)[1]), "eps2": f0(sweep_row(EPS, 1)[1]), "eps4": f0(sweep_row(EPS, 3)[1]),
    "grid_default": f0(sweep_row(LR, 1)[1]),
    # Huber
    "mse_last": f0(h_mse["last"]), "hub_last": f0(h_hub["last"]), "mse_q": f0(h_mse["qlast"]),
    "hub_q": f0(h_hub["qlast"]), "q_end": f0(q_end), "term_delta": f0(q_end - 1),
    # 跟车
    "car_last": f1(car["dqn_last"]), "car_best": f1(car["dqn_best"]), "acc": f1(car["acc"]),
    "acc_disc": f1(car["acc_disc"]), "car_coll": f"{car['dqn_coll']}", "car_nroll": f"{car['n_roll']}",
    "acc_coll": f0(car["acc_coll100"] * 100), "car_steps": f"{F.CAR_CFG.total_steps:,}",
    "car_ep": f0(car["n_ep"]),
    "car_min": f0(car["ev"].min()), "car_min_step": f"{int(car['steps'][np.unravel_index(car['ev'].argmin(), car['ev'].shape)[1]]):,}",
    "car_worst": f"{_worst + 1}",
    "car_worst_scen": "、".join(f"{i + 1}" for i, r in enumerate(_car_rolls[_worst]) if r["collision"]),
    "car_best_seed": f"{_best + 1}",
    "car_best_rets": " / ".join(f1(r["return"]) for r in _car_rolls[_best]),
    "acc_rets": " / ".join(f1(r["return"]) for r in _acc_rolls),
    "car_switch": f0(_switch), "car_horizon": f"{F.CAR_CFG.env_kwargs['horizon']}",
    # 环境速度
    "hw_ms": f0(hw_ms), "cp_us": f0(cp_us), "car_us": f0(car_us), "hw_ratio": f"{hw_ms * 1e3 / cp_us / 1e4:.0f} 万", "hw_ratio_car": f"{hw_ms * 1e3 / car_us / 1e4:.0f} 万",
    "hw_500ep_min": f0(500 * 40 * hw_ms / 1e3 / 60),
    "eps_500": f"{eps_500:.3f}",
    # 第 3 步数值例
    "k0": f"{1 - eta:.3f}", "k1": f"{1 - eta * (1 - gam):.3f}", "k105": f"{1 - eta * (1 - gam * 1.05):.4f}",
    "k105_100": f"{(1 - eta * (1 - gam * 1.05)) ** 100:.1f}",
}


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
    "08_dqn",
    lead="状态是连续的几个实数时，Q 表再也列不下。DQN 用一个神经网络代替 Q 表，再加两件\"稳定器\"："
         "经验回放打乱样本之间的相关性，目标网络把会跟着自己移动的学习目标暂时冻住。"
         "这一课在 CartPole 上从零实现 DQN，逐个拆掉这两件稳定器看它怎么坏掉，最后把它搬到跟车问题上和经典 ACC 比一比。",
    prerequisites=[("05 时序差分：Q-learning", "05_td_learning"), ("07 函数逼近与致命三角", "07_function_approx"),
                   "会读简单的 Python；PyTorch 不要求，文中会补"],
    roadmap_note="阶段 2「值函数逼近」的第二课：07 课用线性函数逼近说明了\"函数逼近 + 自举 + 离策略\"会不稳定，"
                 "这一课用两个工程技巧把它稳住，第 09 课再修补 DQN 的过估计等问题。",
    reading_minutes=60,
)

# ===========================================================================
# 1 地图定位
# ===========================================================================
page.section(
    "map",
    """
    **本课要回答的问题**：Q-learning 换成神经网络以后，为什么直接照搬会学崩？经验回放和目标网络各自解决了哪个问题？
    一个能用的 DQN 由哪几段代码组成，哪些超参数最要紧？它离"上车"还差多远？
    """,
    pp.Cards([
        ("学完这一课，你能", "- 说清 DQN \"估计什么\"（$Q^*$）、\"用什么目标更新\"（目标网络给出的 $r+\\gamma\\max Q$）\n"
                          "- 用一个数值例子解释\"相关样本\"和\"目标漂移\"为什么让朴素在线 Q 网络不稳定\n"
                          "- 从零写出 DQN：Q 网络、ε-greedy、回放、目标网络、Huber / 均方损失、ε 衰减、终止与截断的处理\n"
                          "- 读懂消融实验和超参数敏感性曲线，知道学习率、回放容量、目标同步周期、ε 日程各自\"太大/太小\"会怎样\n"
                          "- 看懂 easyRL 仓库 `algorithms/dqn` 在 highway 上的配置，并指出可以改进的地方"),
        ("本课代码", "- `rlcourse/algos/dqn.py`：`DQNConfig`、`make_q_net`、`huber`、`td_targets`、`DQNAgent`"
                   "（`act` / `update`）、`train_dqn`、批量贪心评估、跟车闭环回放\n"
                   "- 复用：`rlcourse/common` 的 `ReplayBuffer`、`mlp`、`hard_update`、ε 日程、缓存与并行\n"
                   "- `lessons/08_dqn/figures.py`：全部实验与交互图\n"
                   "- `lessons/08_dqn/test_dqn.py`：10 组测试（收敛到已知 $Q^*$、截断不当终止、可复现……）"),
    ]),
    """
    阅读建议：第 2 节只讲直觉。第 3 节分三块：**从 Q 表到 Q 网络**（第 1～2 步，含 PyTorch 小贴士）、
    **为什么会不稳定、怎么稳住**（第 3～5 步）、**三个工程细节**（第 6～8 步：Huber 损失、ε 衰减、终止与截断）。
    第 5 节的两张交互图是本课的核心实验，建议读完第 5 步再去拖。没写过 PyTorch 的读者，第 4 节的代码可以和第 3 节对照着读。
    """,
)

# ===========================================================================
# 2 直觉
# ===========================================================================
page.section(
    "intuition",
    T("""
    ### 从\"记笔记\"到\"举一反三\"

    第 05 课的 Q-learning 像一个新手司机的笔记本：每个路口（状态）、每种操作（动作）各占一格，写着\"这么做长期来看值多少分\"。
    路口少的时候，这个本子很好用。可开车时的状态是**连续**的：间距 31.2 m 和 31.3 m 是两个不同的格子，车速、相对速度、加速度再一组合，
    格子数是无穷的。本子写不下，就算写得下，也不可能每一格都亲自试过。

    老司机不是这样开车的。他见过\"跟车 30 m、比前车快 2 m/s\"，遇到\"32 m、快 1.8 m/s\"时自然知道该怎么做——
    相近的情况，用相近的判断。这就是**函数逼近**（第 07 课）：用一个函数 $Q_\\theta(s,a)$ 代替表格，参数 $\\theta$ 一共几万个，
    却能对任何状态给出答案。DQN（deep Q-network）就是用**神经网络**当这个函数的 Q-learning。

    ### 两件\"稳定器\"

    可是直接把 Q 表换成网络、每走一步就用这一步更新一次，训练会非常不稳定。原因有两个，各配一件稳定器：

    **相关样本 → 经验回放。** 想象你在高速上连续开了半小时：这半小时的每一秒都和上一秒几乎一样。
    如果每一秒都拿来\"复习\"，你学到的全是\"高速巡航\"，前几天学会的\"路口左转\"反而被冲淡了。
    经验回放（experience replay）的做法是：把行车记录都存进一个大仓库，复习时**随机抽一小把**，高速、路口、停车场混在一起学。

    **目标漂移 → 目标网络。** Q-learning 的学习目标 $r+\\gamma\\max_{a'}Q(s',a')$ 里也含有 $Q$ 自己。
    用网络时，每更新一次参数，目标也跟着变——就像调 PID 时，参考轨迹会随着你调的参数一起动，你永远追不上。
    目标网络（target network）是 $Q$ 的一份**旧副本**，专门用来算目标，隔一段时间才同步一次：先把\"考卷答案\"冻住，认真学一阵，再换新答案。
    """),
    pp.Callout("tip", "一句话直觉", "DQN = Q-learning + 神经网络 + 两件稳定器：**经验回放**让样本像独立抽取的一样，**目标网络**让学习目标暂时不动。"
               "两件都去掉，就是一个\"追着自己尾巴跑\"、还只记得最近几秒的网络。"),
    pp.Cards([
        ("它在估计什么", "最优动作价值 $Q^*(s,a)$：在状态 $s$ 做动作 $a$、之后一直按最优策略走的期望折扣回报。"
                       "用网络 $Q_\\theta(s,\\cdot)$ 一次输出所有动作的值。"),
        ("用什么目标更新", "TD 目标 $y = r + \\gamma\\,(1-d)\\max_{a'} Q_{\\theta^-}(s',a')$，其中 $\\theta^-$ 是**目标网络**的参数，"
                         "$d=1$ 表示 $s'$ 是终止状态。目标被当作常数（不对它求导）。"),
        ("和 05 课 Q-learning 比", "目标的形式完全一样（都是 $\\max$，所以都是离策略）；区别是\"改一格\"变成了\"沿梯度改一批参数\"，"
                                "以及样本来自回放、目标来自旧网络。"),
        ("和 07 课半梯度 TD 比", "07 课的线性逼近 + 自举 + 离策略会发散（致命三角）。DQN 三样全占，"
                              "所以需要回放与目标网络来\"降温\"——它们不能保证收敛，但在实践中让训练稳定得多。"),
    ]),
    T("""
    ### 相邻的样本到底有多像

    下面是在 CartPole（小车上立一根杆，左右推车让杆不倒）里连续采集的状态。左图：连续 400 步里杆的角度——一条光滑的曲线，
    相邻两步几乎一样。右图：**自相关系数**，相隔 $k$ 步的两个状态的相关程度。杆角相隔 1 步的相关系数是 @ac1@，
    相隔 10 步还有 @ac10@；小车位置 $x$ 隔 30 步仍有 @acx30@。如果直接把连续的 @batch@ 步当一个 batch，这个 batch
    里杆角的标准差平均只有 @std_seq@ rad；从 2 万步里随机抽 @batch@ 条，标准差是 @std_rand@ rad，覆盖范围是连续 batch 的 @std_ratio@ 倍。
    """),
    pp.Figure(F.fig_correlation(), caption="CartPole，手写的\"杆往哪边倒就往哪边推\"策略加 30% 随机动作，共采集 2 万步。"
                                          "自相关越接近 1，两个样本越像；神经网络的随机梯度下降却假设样本是独立抽取的。"),
)

# ===========================================================================
# 3 原理
# ===========================================================================
page.section(
    "theory",
    T(r"""
    ### 第 1 步：用网络代替 Q 表

    CartPole 的状态是 4 个实数：小车位置 $x$、速度 $\dot x$、杆角 $\theta$、角速度 $\dot\theta$；动作只有 2 个：向左推、向右推。
    杆每多立住一步奖励 $+1$，倒下（$|\theta|>12^\circ$）或小车出界就**终止**，坚持满 500 步则被**截断**。

    Q 表的做法是给每个 $(s,a)$ 一个格子。现在 $s$ 是连续的，我们改用一个函数：

    $$
    Q_\theta(s,\cdot) = \text{MLP}_\theta(s) \in \mathbb{R}^{|\mathcal A|} \tag{1}
    $$

    输入 4 个数，**一次输出所有动作的 Q 值**（这里是 2 个）。这样选最优动作 $\arg\max_a Q_\theta(s,a)$ 只要一次前向计算。
    本课的网络是 4 → @hidden@ → 2 的多层感知机（MLP），一共 @params_cp@ 个参数。
    """),
    pp.Callout("note", "PyTorch 小贴士：网络、损失、优化器",
               "PyTorch 把\"算数\"和\"求导\"打包在一起，写 DQN 只需要四样东西：\n\n"
               "1. **张量**（`torch.Tensor`）：多维数组，和 numpy 数组很像。一批 128 个状态就是形状 `(128, 4)` 的张量。\n"
               "2. **网络**（`nn.Module`）：`nn.Linear(4, 128)` 是一层 $y = Wx + b$，`nn.ReLU()` 是 $\\max(0, x)$；"
               "用 `nn.Sequential` 串起来就是 MLP。`q(obs)` 就是前向计算，输出 `(128, 2)`。\n"
               "3. **损失**：一个标量，比如 `((y - q_sa) ** 2).mean()`。调用 `loss.backward()`，PyTorch 会用链式法则自动算出损失对**每个参数**的梯度。\n"
               "4. **优化器**：`torch.optim.Adam(q.parameters(), lr=5e-4)`。每次更新三行：`opt.zero_grad()`（清掉上次的梯度）→ "
               "`loss.backward()`（求梯度）→ `opt.step()`（参数沿负梯度走一小步）。\n\n"
               "另外两个常用写法：`with torch.no_grad():` 里的计算不记录求导信息（算目标值、选动作时用）；"
               "`q(obs).gather(1, act[:, None])` 按每行的动作编号取出对应那一列。"),
    pp.Code("""
        import torch, torch.nn as nn
        q = nn.Sequential(nn.Linear(4, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 2))
        opt = torch.optim.Adam(q.parameters(), lr=5e-4)

        obs = torch.randn(128, 4)                 # 一批 128 个状态
        act = torch.randint(0, 2, (128,))         # 每个状态当时选的动作
        y = torch.randn(128)                      # 先随便造一个目标
        q_sa = q(obs).gather(1, act[:, None]).squeeze(1)   # (128, 2) → 按动作取列 → (128,)
        loss = 0.5 * ((y - q_sa) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()       # 一次梯度下降
        """, title="十行 PyTorch：一次拟合 Q(s,a) ≈ y"),
    T(r"""
    ### 第 2 步：把 Q-learning 改写成"回归"

    回忆第 05 课表格 Q-learning 的更新：

    $$
    Q(s,a) \leftarrow Q(s,a) + \alpha\,\bigl[\,y - Q(s,a)\,\bigr],\qquad y = r + \gamma \max_{a'} Q(s',a') \tag{2}
    $$

    网络没有"格子"可以直接改，只能改参数 $\theta$。我们换个角度看式 (2)。

    第 1 步，定义一条样本的损失：$\ell(\theta) = \tfrac12\bigl(y - Q_\theta(s,a)\bigr)^2$，并且**把 $y$ 当作常数**。

    第 2 步，对 $\theta$ 求梯度。外层是平方，内层是 $Q_\theta$，用链式法则：

    $$
    \nabla_\theta \ell = -\bigl(y - Q_\theta(s,a)\bigr)\,\nabla_\theta Q_\theta(s,a) \tag{3}
    $$

    第 3 步，梯度下降 $\theta \leftarrow \theta - \alpha\nabla_\theta\ell$：

    $$
    \theta \leftarrow \theta + \alpha\,\underbrace{\bigl(y - Q_\theta(s,a)\bigr)}_{\text{TD 误差 }\delta}\,\nabla_\theta Q_\theta(s,a) \tag{4}
    $$

    第 4 步，检查它是不是式 (2) 的推广：如果"网络"就是一张表，$\theta$ 的每个分量就是一格，$\nabla_\theta Q_\theta(s,a)$
    只在 $(s,a)$ 那一格是 1、其余是 0，式 (4) 正好退回式 (2)。

    所以 DQN 的每一步都是一次**回归**：让 $Q_\theta(s,a)$ 去拟合目标 $y$。"把 $y$ 当常数"叫**半梯度**（第 07 课）——$y$ 里其实也有 $\theta$，但我们不对它求导。

    **算一个数**：$\gamma=0.99$，$r=1$，网络对下一状态的估计 $\max_{a'}Q(s',a')=50$，则 $y = 1 + 0.99\times 50 = 50.5$。
    若当前 $Q_\theta(s,a)=48$，TD 误差 $\delta = 2.5$，这条样本的均方损失 $\tfrac12\times2.5^2 = 3.125$。
    """),
    pp.Callout("math", None, r"**链式法则**：$f(g(\theta))$ 对 $\theta$ 的导数等于 $f'(g)\cdot g'(\theta)$。这里 $f(u)=\tfrac12(y-u)^2$，$f'(u) = -(y-u)$；"
               r"$g(\theta)=Q_\theta(s,a)$。$\nabla_\theta$ 是把对每个参数的偏导排成一个向量（梯度）。PyTorch 的 `backward()` 做的就是这件事，网络有几层就连乘几次。"),
    T(r"""
    ### 第 3 步：朴素在线 Q 网络为什么不稳定

    最直接的做法是"走一步、用这一步按式 (4) 更新一次"。它有两个毛病。

    **毛病一：相关样本。** 随机梯度下降之所以能用一小批样本的梯度代替全部数据的梯度，前提是这批样本是从数据分布里**独立**抽出来的。
    第 2 节的实验显示，相邻状态的相关系数高达 @ac1@：连续的一段经验只覆盖状态空间里很小的一块，梯度会一直把网络往"最近这一块"拉，
    别处学到的东西被慢慢覆盖（灾难性遗忘）。而且策略变了，数据分布也跟着变，网络在追一个移动的分布。

    **毛病二：目标漂移。** 目标 $y = r + \gamma\max_{a'}Q_\theta(s',a')$ 也是用 $\theta$ 算的。神经网络会**泛化**：
    改 $Q(s,a)$ 时，相似状态 $s'$ 的值也会跟着变——而 $s'$ 恰恰是 $s$ 的下一步，两者非常相似。

    我们用一个最简单的模型把它算清楚。设一次更新让 $Q(s,a)$ 朝目标移动 $\eta\,\delta$（$0<\eta\le 1$ 是"有效步长"），
    由于泛化，$Q(s',\cdot)$ 同时被带着移动 $k\,\eta\,\delta$，$k$ 表示两个状态有多"像"（$k=0$ 互不影响，$k=1$ 一样）。

    第 1 步，更新后的预测：$Q(s,a) + \eta\delta$。

    第 2 步，更新后的目标：$r + \gamma\,[Q(s') + k\eta\delta] = y + \gamma k\eta\delta$。

    第 3 步，新的 TD 误差 = 新目标 − 新预测：

    $$
    \delta' = (y + \gamma k \eta\delta) - (Q(s,a) + \eta\delta) = \delta\,\bigl[\,1 - \eta\,(1 - \gamma k)\,\bigr] \tag{5}
    $$

    **算一个数**：$\eta = 0.5$，$\gamma=0.99$。$k=0$（表格情形）时每步误差乘 @k0@，几步就消掉了；
    $k=1$ 时每步只乘 @k1@，要上千步才降下来；$k=1.05$（泛化"过头"一点）时每步乘 @k105@，**误差在变大**，100 步后放大到 @k105_100@ 倍——发散。
    这就是第 07 课"致命三角"在神经网络里的样子：预测往前走一步，目标也往前跑了几乎一样远。
    第 5 节的"纯在线"变体就是这个朴素做法：CartPole 上 Q 值一路涨到 @pure_qmax@（合理范围不超过 100），杆一次也没立住。
    """),
    pp.Callout("warn", "注意：不是\"网络太小\"或\"学习率太大\"那么简单",
               "式 (5) 里即使步长 $\\eta$ 很小，只要 $\\gamma k > 1$，误差照样增长，只是慢一点。调小学习率能拖延发散，但治不了根。"),
    T(r"""
    ### 第 4 步：经验回放——让样本"像"独立抽取的

    做法很朴素：把每一步的转移 $(s, a, r, s', d)$ 存进一个容量为 $N$ 的**回放缓冲**（replay buffer），满了就挤掉最老的；
    每次更新时从里面**均匀随机**抽 $B$ 条组成一个 batch。它带来三个好处：

    - **打破相关性**：一个 batch 里的样本来自不同 episode、不同时刻，杆角的覆盖范围是连续 batch 的 @std_ratio@ 倍（第 2 节的数据）；
    - **平滑分布漂移**：缓冲里混着过去很多个策略产生的数据，分布不会因为策略一变就跳过去；
    - **数据复用**：本课每 @tf@ 步做一次更新、每次抽 @batch@ 条，平均每条经验被学 $@batch@/@tf@ = @reuse@$ 次。真实环境交互很贵时，这一点最值钱。

    为什么可以拿"旧策略"产生的数据来学？因为 Q-learning 的目标用的是 $\max_{a'}$，学的是**最优**策略的价值，和数据是谁产生的无关——
    它是**离策略**（off-policy）的（第 05 课）。换成 SARSA 那样的同策略目标，就不能这样随便回放旧数据。
    """),
    T(r"""
    ### 第 5 步：目标网络——把目标冻住一阵子

    再拷贝一份网络，参数记作 $\theta^-$，只用来算目标：

    $$
    y = r + \gamma\,(1-d)\max_{a'} Q_{\theta^-}(s', a') \tag{6}
    $$

    $\theta^-$ 不参加梯度下降，每做 $C$ 次梯度更新才整体复制一次：$\theta^- \leftarrow \theta$。

    回到式 (5)：在两次同步之间，目标里的 $Q_{\theta^-}(s')$ 不随 $\theta$ 变化，相当于 $k=0$，于是 $\delta' = (1-\eta)\delta$——
    **这一段时间里就是一个普通的有监督回归问题**，标签固定，误差稳定下降。同步一次，相当于做了一步"值迭代"
    $Q \leftarrow \mathcal{T}Q$（第 03 课）。整个 DQN 可以看成"用回归近似地做值迭代"（fitted Q iteration）。

    $C$ 的取舍：$C$ 太小（例如 1），目标几乎每步都在动，等于没有目标网络；$C$ 太大，每次同步只往前传一步价值，学得慢。
    以 CartPole 为例：每步奖励 1、$\gamma=0.99$ 时 $Q$ 的上限是 $1/(1-\gamma)=100$，而每同步一次 $Q$ 大约只能往上长一步——
    要先同步几十上百次，$Q$ 才能长到位。本课默认 $C=@tp@$ 次更新（= @tp_env@ 个环境步）。

    另一种常见写法是**软更新**（Polyak 平均）：每次更新都做 $\theta^- \leftarrow \tau\theta + (1-\tau)\theta^-$，$\tau$ 很小（例如 0.005）。
    它的"等效同步周期"约为 $1/\tau$ 次更新——easyRL 仓库的 DQN 用的就是这一种（第 7 节）。

    把第 4、5 步合起来，DQN 最小化的是

    $$
    L(\theta) = \mathbb{E}_{(s,a,r,s',d)\sim \mathcal{U}(\mathcal{D})}\Bigl[\ \ell\bigl(\,r + \gamma(1-d)\max_{a'}Q_{\theta^-}(s',a') - Q_\theta(s,a)\,\bigr)\Bigr] \tag{7}
    $$

    $\mathcal{U}(\mathcal{D})$ 表示从回放缓冲里均匀抽样，$\ell$ 是逐样本损失（下一步讲）。
    """),
    pp.Callout("math", "数学小贴士：期望与\"均匀抽样\"",
               "$\\mathbb{E}_{x\\sim\\mathcal{U}(\\mathcal{D})}[f(x)]$ 就是\"从集合 $\\mathcal{D}$ 里等概率抽一个 $x$，$f(x)$ 的平均值\"，"
               "也就是 $\\frac{1}{|\\mathcal{D}|}\\sum_{x\\in\\mathcal{D}} f(x)$。随机抽 $B$ 条取平均，是这个期望的无偏估计；"
               "前提是\"随机抽\"，连续的 $B$ 条就不是了——这正是第 4 步要解决的问题。"),
    T(r"""
    ### 第 6 步：Huber 损失——给大误差"限力"

    式 (7) 里的 $\ell$ 最常见的两种选择：

    $$
    \ell_{\text{MSE}}(\delta) = \tfrac12\delta^2,\qquad
    \ell_{\text{Huber}}(\delta) = \begin{cases} \tfrac12\delta^2, & |\delta|\le\kappa \\ \kappa\,(|\delta| - \tfrac12\kappa), & |\delta|>\kappa \end{cases} \tag{8}
    $$

    两段在 $|\delta|=\kappa$ 处数值和斜率都接上（代入 $\delta=\kappa$：两段都等于 $\tfrac12\kappa^2$，斜率都是 $\kappa$）。
    关键看**梯度**：均方误差的梯度是 $\delta$，误差越大推得越狠；Huber 的梯度是 $\mathrm{clip}(\delta,-\kappa,\kappa)$，
    误差再大也只推 $\kappa$ 那么大的力。DQN 原论文（Atari）把这叫"误差裁剪"，防止偶尔一条离谱的样本把网络一下子推飞。

    **算一个数**：第 2 步的例子 $\delta=2.5$、$\kappa=1$：Huber 损失 $=1\times(2.5-0.5)=2.0$（均方是 3.125），梯度 1（均方是 2.5）。
    """),
    pp.Figure(F.fig_huber_shape(), caption="左：损失；右：梯度。|δ| 小于 κ 时 Huber 和均方完全一样；超过 κ 以后 Huber 的梯度被\"削平\"。"),
    pp.Callout("warn", "注意：Huber 不是免费的午餐",
               T("Huber 把 $|\\delta|>\\kappa$ 的样本都当成\"一样大的误差\"。如果 Q 值本身是几十上百的量级，κ=1 就太小了："
                 "CartPole 里杆倒下的那条**终止转移**，目标是 1；训练末期网络在一般状态上的估计（Q 探针平均）约 @q_end@，"
                 "只要网络对这条转移的估计也在这个量级，误差就有几十（例如 @q_end@ − 1 = @term_delta@）——"
                 "恰恰是最有信息量的样本，却只能和一条误差 1.5 的普通样本\"推\"一样的力。第 6 节有实测对比。"
                 "Atari 能用 κ=1，是因为它同时把奖励裁剪到了 [−1, 1]。")),
    T(r"""
    ### 第 7 步：ε 衰减——先多试，后少试

    DQN 用 ε-greedy 探索（第 01、05 课）：以概率 $\varepsilon$ 随机选动作，否则选 $\arg\max_a Q_\theta(s,a)$。
    一开始网络什么都不懂，应该多试；网络靠谱以后，应该少试。最常用的是**线性衰减**：

    $$
    \varepsilon_t = \varepsilon_{\text{start}} + \min\!\Bigl(1,\ \frac{t}{T_\varepsilon}\Bigr)\,(\varepsilon_{\text{end}} - \varepsilon_{\text{start}}) \tag{9}
    $$

    $t$ 是环境步数，$T_\varepsilon$ 是衰减用的步数。本课 $\varepsilon$ 从 1 用 @eps_decay@ 步降到 @eps_end@，此后保持不变。
    另外，最开始的 @starts@ 步只收集数据、不更新网络（learning starts），让回放里先有一些多样的样本。

    **算一个数**：$t = 5000$ 时 $\varepsilon = 1 + 0.5\times(0.05-1) = 0.525$，大约一半的动作还是随机的。
    """),
    pp.Figure(F.fig_eps_schedules(), caption="ε 日程。衰减得太快，网络还没学好就不再探索；太慢，训练回报长期被随机动作拖低。第 5 节可以拖滑块看实际效果。"),
    T(r"""
    ### 第 8 步：终止和截断要分开

    式 (6) 里的 $d$ 只在 $s'$ 是**真正的终止状态**时取 1：杆倒了、车撞了，以后再也没有奖励，目标就是 $y=r$。
    CartPole 坚持满 500 步时 episode 也会结束，但那是**截断**（truncated）：是我们为了方便人为设的时间上限，杆其实还立着，以后的奖励照样存在，
    所以目标必须照常自举 $y = r + \gamma\max_{a'}Q_{\theta^-}(s',a')$。

    **算一个数**：杆稳稳立着的状态，真实的 $Q \approx 1/(1-0.99) = 100$。如果把第 500 步的截断误当终止，这条样本的目标变成 $y=1$，
    网络会被告知"这个好状态只值 1 分"——而它和其他好状态几乎一模一样，错误会通过泛化传染开。

    gymnasium 的 `step()` 分别返回 `terminated` 和 `truncated`：存进回放的 `done` 只用前者，判断要不要 `reset()` 用两者之一。
    `test_dqn.py` 里有一个专门的测试：一个永不终止、每 5 步截断一次的环境，正确实现学到的 $Q\approx 1/(1-0.9) = 10$；把截断当终止，每 5 条样本里有 1 条目标被置为 $r$，
    $Q$ 满足 $Q = 1 + 0.9\times\tfrac45 Q$，只有 $1/0.28\approx 3.6$。
    """),
)

# ===========================================================================
# 4 算法与实现
# ===========================================================================
page.section(
    "algorithm",
    pp.Pseudo(
        """
        输入：学习率 α，折扣 γ，回放容量 N，batch 大小 B，更新间隔 K，目标同步周期 C，ε 日程
        初始化 Q 网络参数 θ；目标网络 θ⁻ ← θ；回放缓冲 D ← 空（容量 N）
        s ← env.reset()
        for t = 1 … T（环境步数）:
            ε ← ε_t（式 9）
            以概率 ε：a ← 随机动作；否则 a ← argmax_a Q_θ(s, a)
            执行 a，得到 r, s', terminated, truncated
            把 (s, a, r, s', d = terminated) 存进 D          ← 截断不算 done
            s ← s'；若 terminated 或 truncated：s ← env.reset()
            if t ≥ learning_starts 且 t mod K = 0:
                从 D 均匀随机抽 B 条 (sⱼ, aⱼ, rⱼ, s'ⱼ, dⱼ)
                yⱼ ← rⱼ + γ (1 − dⱼ) max_a' Q_θ⁻(s'ⱼ, a')    ← 目标网络，不求导
                L ← (1/B) Σⱼ ℓ(yⱼ − Q_θ(sⱼ, aⱼ))             ← ℓ：均方或 Huber
                θ ← θ − α ∇_θ L（Adam，梯度范数裁剪）
                每 C 次更新：θ⁻ ← θ
        """,
        title="DQN（经验回放 + 目标网络）",
    ),
    T("""
    下面逐段对照伪代码看 `rlcourse/algos/dqn.py`。默认超参数都在 `DQNConfig` 里：学习率 @lr@、$\\gamma$ = @gamma@、batch @batch@、
    回放容量 @buf@、每 @tf@ 步更新一次、目标网络每 @tp@ 次更新同步、ε 用 @eps_decay@ 步从 1 线性降到 @eps_end@、共 @steps@ 个环境步。

    **第一段：Q 网络**，对应式 (1)。复用公共的 `mlp`，输出层不加激活（Q 值可正可负、没有上下界）：
    """),
    pp.CodeFile("rlcourse/algos/dqn.py", snippet="qnet", collapsed=None),
    "**第二段：ε-greedy 选动作**。随机数用显式传入的 `rng`，保证可复现；选动作时不需要梯度：",
    pp.CodeFile("rlcourse/algos/dqn.py", snippet="act", collapsed=None),
    "**第三段：TD 目标**，对应式 (6)。`@torch.no_grad()` 让目标成为常数——这就是第 2 步的\"半梯度\"。`done` 只在终止时为 1（第 8 步）：",
    pp.CodeFile("rlcourse/algos/dqn.py", snippet="td-target", collapsed=None),
    "**第四段：Huber 损失**，对应式 (8)。写成两段 `torch.where`，测试里验证了它与 PyTorch 自带的 `smooth_l1_loss` 逐点相等：",
    pp.CodeFile("rlcourse/algos/dqn.py", snippet="huber", collapsed=None),
    T("""
    **第五段：一次梯度更新**，对应伪代码的\"抽样之后\"那几行和式 (7)。①～⑤ 五个注释正好是一次 DQN 更新的五个动作。
    `target_period=0` 时直接用在线网络算目标——这就是消融实验里的\"去掉目标网络\"：
    """),
    pp.CodeFile("rlcourse/algos/dqn.py", snippet="update", collapsed=False),
    T("""
    **第六段：训练主循环**，对应伪代码的外层循环。注意三处：`buf.add(..., term)` 只记终止；`term or trunc` 都要重置环境；
    去掉回放（`use_replay=False`）时缓冲只有 @batch@ 条容量，每次拿\"刚发生的连续 @batch@ 步\"来更新——batch 大小、更新次数都不变，
    唯一的区别就是样本是连续的还是随机的。每 1000 步用**贪心策略**在 5 个固定种子的 episode 上评估一次（不带探索），并记录 Q 探针（第 5 节解释）：
    """),
    pp.CodeFile("rlcourse/algos/dqn.py", snippet="train-loop", collapsed=False),
    pp.Callout("note", "单元测试验证了什么",
               "`lessons/08_dqn/test_dqn.py` 的 10 组测试：① 网络输出维度与参数个数；② Huber 的数值、梯度 = clip(δ, −κ, κ)、与 `smooth_l1_loss` 一致；"
               "③ TD 目标：终止只取 r，未终止（含截断）取 r + γ max Q⁻；④ 目标网络在两次同步之间纹丝不动，第 C 次更新时与在线网络完全相同；"
               "⑤ 在已知解的 5 状态链式 MDP 上，用全部转移反复做 DQN 更新（均方 / Huber 各一次），Q 收敛到值迭代的 $Q^*$，贝尔曼最优方程残差 < 0.02；"
               "⑥ 永不终止、只截断的环境里学到 $Q \\approx 1/(1-\\gamma)$，而把截断误记成终止的对照组只学到约 3.6；⑦ 完整训练循环在链式环境学会\"一路向右\"，Q 值接近 $\\gamma^k$；"
               "⑧ 同一 seed 两次训练逐位相同；⑨ 批量贪心评估与逐个 episode 评估结果相同；⑩ ε 日程的端点。"),
    pp.Code("""
        from rlcourse.algos.dqn import DQNConfig, train_dqn
        log = train_dqn("CartPole-v1", DQNConfig(total_steps=30_000), seed=0)     # 单线程约 20 秒
        print(log["eval_steps"][-5:], log["eval_returns"][-5:])                  # 贪心策略的评估回报
        print(log["q_probe"][-1])                                                # 固定状态上的平均 max Q

        # 消融：去掉经验回放 / 去掉目标网络
        log_norep = train_dqn("CartPole-v1", DQNConfig(use_replay=False), seed=0)
        log_notgt = train_dqn("CartPole-v1", DQNConfig(target_period=0), seed=0)
        """, title="自己跑一下"),
)

# ===========================================================================
# 5 交互仿真
# ===========================================================================
page.section(
    "simulation",
    T("""
    ### (a) 消融：拆掉一件稳定器会怎样

    每条曲线是 @nseeds@ 个随机种子的均值（实线）和最小~最大范围（色带）。横轴是**环境步数**；纵轴是**评估回报**：
    每 1000 步暂停训练，用贪心策略（不探索）在 5 个固定初始状态的 episode 上跑，取平均，满分 500。

    右图是 **Q 探针**：事先用随机策略收集 500 个固定状态，每次评估时算网络在这些状态上 $\\max_a Q_\\theta(s,a)$ 的平均。
    它不需要真实答案就能看出 Q 值\"健不健康\"：CartPole 每步奖励 1，$Q$ 不可能超过 $1/(1-\\gamma)=100$（黄色虚线），
    长到远远超过 100 就是在**过估计**甚至**发散**。注意右图是对数轴。
    """),
    pp.Figure(F.fig_ablation(), wide=True,
              caption=T("CartPole-v1，@steps@ 环境步，@nseeds@ 个 seed（线 = 均值，带 = 最小~最大）。下拉框切换和完整 DQN 对比的变体。")),
    T("""
    | 变体 | 最后 5 次评估平均 | 全程评估平均 | 后半程平均跳变 | Q 探针最大值 |
    |---|---|---|---|---|
    | 完整 DQN | @full_last@ | @full_auc@ | @full_jump@ | @full_qmax@ |
    | 纯在线（每步 1 条，无回放、无目标网络） | @pure_last@ | @pure_auc@ | @pure_jump@ | @pure_qmax@ |
    | 去掉经验回放（用最近 @batch@ 条连续样本） | @norep_last@ | @norep_auc@ | @norep_jump@ | @norep_qmax@ |
    | 去掉目标网络 | @notgt_last@ | @notgt_auc@ | @notgt_jump@ | @notgt_qmax@ |
    | 两者都去掉（用最近 @batch@ 条连续样本） | @none_last@ | @none_auc@ | @none_jump@ | @none_qmax@ |

    \"全程评估平均\"是整条评估曲线的平均高度（曲线下面积），同时反映学得快不快；
    \"后半程平均跳变\"是后 15,000 步里相邻两次评估之差的平均绝对值，越大说明曲线越\"大起大落\"。
    """),
    try_it("默认显示的\"纯在线\"就是第 3 步的朴素做法：每走一步拿这一步更新一次。评估回报一直停在 9 左右（杆一推就倒），"
           "右图的 Q 探针涨到 @pure_qmax@——式 (5) 描述的发散。"
           "选\"去掉经验回放\"：batch 大小和更新次数与完整 DQN 完全相同，只是样本换成连续的，全程平均从 @full_auc@ 降到 @norep_auc@，跳变翻倍。"
           "选\"去掉目标网络\"并盯着右图：Q 探针最高到 @notgt_qmax@，超过了不可能超过的 100——估计已经和真实价值脱节了。"),
    pp.Callout("warn", "注意：别被\"最后 5 次\"骗了",
               T("表里\"两者都去掉\"的最后 5 次评估平均是 @none_last@，比完整 DQN 的 @full_last@ 还高。只看这一个数，会得出\"稳定器没用\"的结论。"
                 "可是切到它看色带：@nseeds@ 个 seed 都冲到过 500（峰值平均 @none_best@），其中一个 seed 在满分上停了几千步后一下掉回 9，后半程平均跳变 @none_jump@，是完整 DQN（@full_jump@）的两倍；"
                 "它在最后几个评估点上恰好处在\"高位\"。完整 DQN 的峰值没有那么高，但曲线平稳、4 个 seed 挤在一起。"
                 "RL 实验一定要看整条曲线、看多个 seed，并说清用的是什么指标。"
                 "另外，CartPole 是一个很小的问题、训练也只有 3 万步；DQN 原论文在 Atari 上做的同样消融里，两件都去掉时多数游戏的得分下降一个数量级以上。"
                 "小实验上的消融结论比大问题上\"温和\"，这本身也是一个值得记住的经验。")),
    T("""
    ### (b) 超参数敏感性：一次只改一个

    以默认设置为基准（灰色虚线），每次只改一个超参数，取 4 个档位，@ngrid@ 个 seed。上面的下拉框选\"改哪个\"，滑块选档位（从小到大），
    当前取值显示在指标栏里。各档位的取值：学习率 1e-4 / **5e-4** / 2e-3 / 5e-3；回放容量 500 / 2,000 / 10,000 / **50,000**；
    目标同步周期 1 / 10 / **100** / 1,000 次更新；ε 衰减步数 1,000 / 5,000 / **10,000** / 25,000（粗体为默认）。
    """),
    pp.Figure(F.fig_sweep(), wide=True,
              caption=T("CartPole-v1，@steps@ 环境步，每个设置 @ngrid@ 个 seed。灰色虚线是默认设置（同样 @ngrid@ 个 seed），深青色是当前设置。")),
    try_it("选\"目标同步周期 C\"，把档位从 3（默认 100）拖到 1 和 2：评估回报看起来差不多（最后 5 次 @tp1@、@tp2@），"
           "但右图 Q 探针分别冲到 @tp1_q@ 和 @tp2_q@，远超上限 100——**策略还凑合，价值估计已经坏了**，只看回报曲线发现不了。"
           "（C = 1 的 3 条曲线和 (a) 里\"去掉目标网络\"的前 3 个 seed 逐点相同：每次更新前刚同步过，目标网络就是在线网络本身。）"
           "拖到 4（C = 1000）：Q 探针被\"拴\"在很低的位置（最大 @tp4_q@），前 1 万步几乎学不动。"
           "再选\"学习率\"：5e-4 拖到 2e-3，曲线先升到 200 多再滑到 100 多（学会了又忘掉，最后 5 次只剩 @lr3@）；拖到 1e-4，前 1 万步很慢，但后程反而最好（@lr1@）。"),
    T("""
    ### (c) 训练回报 vs 评估回报

    训练时有 ε 的随机动作，所以**训练回报**（每个刚结束的 episode 的回报）比**评估回报**（贪心策略）低、也更抖。
    报告结果时要说清是哪一种；本课所有\"学得好不好\"的结论都用评估回报。
    """),
    pp.Figure(F.fig_train_vs_eval(),
              caption=T("完整 DQN，@nseeds@ 个 seed。训练回报按环境步数对齐（每个网格点取最近一个已结束 episode 的回报）。"
                        "最后 5 个评估点上，训练回报平均 @tr_last@，评估回报平均 @ev_last@。")),
)

# ===========================================================================
# 6 调参与失效模式
# ===========================================================================
page.section(
    "tuning",
    T("""
    先把交互图 (b) 的结论汇总成一张表（\"最后 5 次评估平均\"，@ngrid@ 个 seed）：

    | 超参数 | 档位 1 | 档位 2 | 档位 3 | 档位 4 |
    |---|---|---|---|---|
    | 学习率 | 1e-4：@lr1@ | **5e-4：@grid_default@** | 2e-3：@lr3@ | 5e-3：@lr4@ |
    | 回放容量 | 500：@buf1@ | 2,000：@buf2@ | 10,000：@buf3@ | **50,000：@buf4@** |
    | 目标同步周期 C | 1：@tp1@ | 10：@tp2@ | **100：@tp3@** | 1,000：@tp4@ |
    | ε 衰减步数 | 1,000：@eps1@ | 5,000：@eps2@ | **10,000：@grid_default@** | 25,000：@eps4@ |
    """),
    pp.Cards([
        ("学习率", T("太小：起步慢（1e-4 时前 4 千步原地不动、1 万步时评估回报才 100 左右），但这里后程反而最好（@lr1@）；"
                   "太大：学会了又忘掉（2e-3 时最后只剩 @lr3@）。DQN 常用 1e-4～1e-3（Adam），训练越长越可以往小取。")),
        ("回放容量 N", T("太小：缓冲里只剩最近的经验，又回到\"相关样本\"的老问题，也很快忘记早期见过的失败（500 时 3 个 seed 一个高一个低、差得很远）；"
                       "太大：混着很多旧策略的数据，学得慢一点，但通常更稳。CartPole 上 2,000～50,000 差别不大；常见取 1e4～1e6。")),
        ("目标同步周期 C", "太小：目标追着预测跑，Q 发散；太大：每次同步只传一步价值，学得慢。"
                         "经验上让 $C \\times$ 每次更新的环境步数在几百到几千步之间；软更新的 $\\tau$ 对应 $1/C$。"),
        ("ε 日程", T("衰减太快：网络还没见过足够多的状态就不再探索（1,000 步时最后 @eps1@）；太慢：训练回报长期被随机动作拖低，"
                   "能用来\"利用\"的步数也少（25,000 步时 @eps4@）。难探索的问题（稀疏奖励）对它更敏感。")),
    ], columns=2),
    T("""
    ### 失效模式一：目标同步太勤 → Q 值发散

    交互图 (b) 里 $C=1$、$C=10$ 时，Q 探针的最大值是 @tp1_q@ 和 @tp2_q@，远超理论上限 100；纯在线版本更是涨到 @pure_qmax@。
    这正是第 3 步式 (5) 描述的现象：$\\gamma k$ 一旦超过 1，误差被一轮轮放大。有意思的是，$C=1$、$C=10$ 的评估回报并不差——
    贪心策略只关心\"哪个动作的 Q 更大\"，所有 Q 一起偏高时排序可能还对。但这种状态很脆弱，换一个问题、训练更久就可能崩；
    而且下游一旦要用 Q 的**数值**（比如拿它当风险评分、做安全判断），就完全不可信了。
    在实际项目里，**Q 值的大小是最便宜的健康检查**：知道奖励的范围，就知道 Q 的合理范围（例如每步奖励在 $[0,1]$ 时 $Q\\in[0, 1/(1-\\gamma)]$），超出就该警觉。

    ### 失效模式二：学会了又忘掉

    完整 DQN 的评估回报**峰值**平均 @full_best@，最后 5 次的平均却是 @full_last@；学习率 2e-3 时更明显。曲线不是单调上升的，
    有的 seed 一度接近 500，过一会儿又掉下来。原因之一是策略变好以后，回放里\"杆快倒了\"的样本越来越少，网络渐渐忘了怎么处理它们；
    原因之二是 Q 的估计误差会被 $\\max$ 放大，偶尔把一个差动作排到前面。工程上的对策是**评估时保存最好的检查点**，而不是只要最后一个。

    ### 失效模式三：过估计

    去掉目标网络时 Q 探针最高到 @notgt_qmax@，比任何策略能拿到的价值（不超过 100）都高——这是确凿的**过估计**。原因是 $\\max$：
    几个动作的估计都有噪声时，取最大值会系统性地偏高（第 05 课的最大化偏差），而自举又把这个偏高一步步传下去。
    目标网络减轻了它，但没有消除它；第 09 课的 **Double DQN** 只改一行代码就能进一步缓解。

    ### 失效模式四：损失函数的尺度不对

    第 3 节第 6 步说过：Q 值是几十上百的量级时，κ=1 的 Huber 会把关键的终止转移\"限力\"。下面是在默认设置上只把均方误差换成 Huber(κ=1) 的实测：
    """),
    pp.Figure(F.fig_huber_runs(), caption=T("@ngrid@ 个 seed。最后 5 次评估平均：均方误差 @mse_last@，Huber(κ=1) @hub_last@；"
                                            "最终 Q 探针：均方 @mse_q@，Huber @hub_q@。")),
    T("""
    这不是说 Huber 不好，而是说 κ 要和**误差的尺度**匹配：要么把奖励缩放/裁剪到小范围（Atari 的做法），要么把 κ 设大，
    要么用均方误差加梯度范数裁剪（本课的默认）。经验上：奖励尺度不确定、偶有离群值时 Huber 更安全；奖励尺度已知且干净时均方误差学得更快。

    ### 失效模式五：换到跟车问题上，比不过一个两参数的 ACC

    最后把同一份 DQN 搬到第 00 课介绍过的跟车环境：观测是 [间距, 车速, 相对速度, 上一步加速度]，动作是 5 档加速度 $\\{-3,-1,0,1,2\\}$ m/s²，
    奖励惩罚间距误差、相对速度、加速度和冲击度，追尾奖励 −100 并终止。为了让 DQN 好学一些，决策周期取 0.2 s（一个 episode 150 步 = 30 s），
    $\\gamma = 0.95$，奖励乘 0.1 再存进回放（缩小 Q 的量级），用 Huber 损失，训练 @car_steps@ 步（约 @car_ep@ 个 episode）。
    """),
    pp.Figure(F.fig_car_curve(), caption=T("3 个 seed；评估回报 = 贪心策略在 5 个固定前车场景上的平均。最后 5 次评估平均：DQN @car_last@；经典 ACC 线性反馈 @acc@（量化到同样 5 档也有 @acc_disc@）。"
                                           "有一个 seed 在 @car_min_step@ 步时评估回报跌到 @car_min@，超出纵轴范围。")),
    pp.Figure(F.fig_car_rollout(), wide=True,
              caption=T("同一个前车场景下，DQN（深青色）与 ACC（黄）的闭环轨迹。3 个 seed × 3 个场景共 @car_nroll@ 次回放中，DQN 追尾 @car_coll@ 次；"
                        "ACC 在 100 个随机场景里的追尾率是 @acc_coll@%。")),
    try_it("先看 DQN seed 1：加速度指令几乎每两三步就换一档（9 次回放平均每 @car_horizon@ 步换档 @car_switch@ 次），"
           "间距常常低于期望间距。切到 DQN seed @car_worst@，再把场景切到 @car_worst_scen@：前车急刹直到停下时，它跟得太近，最大也只有 −3 m/s² 的减速档可用（场景 3 里甚至夹着几次 +2 的加速），间距一路降到 0——追尾。"
           "最后看 DQN seed @car_best_seed@：3 个场景的回报 @car_best_rets@，已经接近 ACC 的 @acc_rets@，但加速度照样在几档之间跳。"
           "同一套超参数、只差一个随机种子，安全性就差这么多——这正是只看一个 seed 下结论的危险。"),
    T("""
    DQN 的加速度在 5 档之间来回跳（冲击度大），间距误差也大；ACC 只有两个增益，却又平顺又稳。这并不意外：

    - ACC 的结构（\"间距误差 × 增益 + 速度差 × 增益\"）本身就包含了大量先验知识，DQN 要从几百个 episode 里自己发现这一点；
    - 离散的 5 档动作天然会抖，连续控制要等第 13、14 课的 DDPG / TD3 / SAC；
    - 前车急刹（10% 概率）是稀有事件，回放里样本很少，正是 DQN 最容易出错的地方。

    这和 classic-pnc 第 49 课的结论一致：**模型和结构已知时，经典方法用极少的\"样本\"就能做得很好**；RL 的价值在于难以建模的部分。
    跟车问题在第 15 课（学模型 + MPC、SAC）和第 17 课（RL + MPC 混合）还会以连续动作版回来，到时再看更强的方法离 ACC 还有多远。
    """),
)

# ===========================================================================
# 7 工程实践
# ===========================================================================
page.section(
    "production",
    T("""
    ### easyRL 仓库的 `algorithms/dqn`：highway 上的设置

    easyRL 仓库自带一份 DQN（`algorithms/dqn/agent.py`、`train.py`、`config.py`），在 highway-env 的高速场景上做离散决策。
    把它的设置和本课对照：

    | 项目 | easyRL `algorithms/dqn` | 本课（CartPole） | 说明 |
    |---|---|---|---|
    | 观测 | Kinematics，5 辆车 × 5 个特征，展平成 25 维 | 4 维 | 自车 + 最近 4 辆他车的位置、速度 |
    | 动作 | DiscreteMetaAction，5 个元动作 | 2 个 | 左换道 / 保持 / 右换道 / 加速 / 减速，底层由 PID 执行 |
    | 网络 | 25 → 128 → 128 → 5，@params_hw@ 个参数 | 4 → @hidden@ → 2 | 都是两层隐藏层的 MLP |
    | 学习率 / 优化器 | 1e-3 / Adam | @lr@ / Adam | |
    | γ | 0.99 | @gamma@ | |
    | 回放容量 / batch | 50,000 / 64 | @buf@ / @batch@ | |
    | 更新频率 | 每步 1 次 | 每 @tf@ 步 1 次 | |
    | 目标网络 | 软更新 τ = 0.005（等效周期约 200 次更新） | 硬同步，每 @tp@ 次更新 | 第 5 步 |
    | 损失 | SmoothL1（Huber κ=1）+ 梯度范数裁剪 10 | 均方误差 + 梯度范数裁剪 10 | 第 6 步 |
    | ε 日程 | 每个 **episode** 乘 0.995，从 1.0 到下限 0.01 | 每个**环境步**线性下降 | 第 7 步 |
    | 训练长度 | 500 个 episode | @steps@ 个环境步 | |
    | done | 只存 `terminated`（撞车） | 只存 `terminated` | 第 8 步，两边都对 |
    """),
    pp.Callout("prod", "工程经验：从这份配置里能读出的三件事",
               T("1. **ε 根本降不到下限。** 每个 episode 乘 0.995，500 个 episode 后 $\\varepsilon = 0.995^{500} = @eps_500@$，离 0.01 还差得远——"
                 "训练全程有 8% 以上的动作是随机的，训练曲线看起来会比真实水平差。按 episode 衰减时，先算一下\"多少个 episode 能降到底\"；"
                 "或者像本课一样按环境步数衰减，和 episode 长短无关。\n\n"
                 "2. **Huber 的 κ 和奖励尺度。** highway 的每步奖励在 [0, 1] 左右，$\\gamma=0.99$ 时 Q 的量级可达几十；"
                 "SmoothL1 的 κ=1 意味着撞车那条终止转移（最关键的样本）的梯度被削到和普通样本一样。"
                 "可以试试把奖励缩小、或增大 κ（用 `nn.HuberLoss(delta=κ)`；注意 `nn.SmoothL1Loss(beta=b)` 等于 Huber(κ=b) 再除以 b，"
                 "梯度上限仍是 1，调大 `beta` 并不能放大大误差的梯度），或改用均方误差 + 梯度裁剪，用第 6 节的方法多 seed 对比。\n\n"
                 "3. **别开渲染训练。** `train.py` 默认 `render_mode=\"human\"`，每一步都要画图。本机（同时运行着其他训练任务）实测 highway-v0 默认配置（50 辆车）不渲染时一步约 @hw_ms@ ms，"
                 "是 CartPole（@cp_us@ μs）的约 @hw_ratio@倍、本课跟车环境（@car_us@ μs）的约 @hw_ratio_car@倍；500 个 episode（按每个 40 步算）光环境就要约 @hw_500ep_min@ 分钟。"
                 "调参阶段先关渲染、开多进程，只在看效果时渲染。")),
    T("""
    ### 在仓库里改 DQN 时的建议

    - **先在 CartPole 上回归。** highway 一次训练要很久，改了 `agent.py`（比如加 Double DQN）以后，先用本课的 CartPole 设置跑 3 个 seed，确认没有改坏，再上 highway。
    - **多 seed、看评估回报。** `train.py` 记录的是带探索的训练回报；建议另外每隔一段时间用贪心策略在固定的几个场景上评估，和本课第 5 节 (c) 一样分开画。
    - **记录 Q 值大小。** 在 TensorBoard 里加一条\"batch 平均 Q\"或本课的 Q 探针曲线，发散一眼就能看出来。
    - **保存最好的检查点。** DQN 常常学会了又忘掉（第 6 节失效模式二），只保存最后一个模型容易拿到一个变差的版本。
    - **注意环境接口。** 仓库的 `train.py` / `eval.py` 通过 `envs.highway_lane_keeping` 里的 `make_lane_keeping_env` 创建环境；
      如果运行时报 ImportError，先检查这个文件里是否有该函数（本课所在分支的版本里只有 `make_racetrack_env`）。
    """),
    T("""
    ### 自动驾驶里的 DQN

    DQN 类方法在自动驾驶研究里最常见的用法是**高层离散决策**：换道 / 保持 / 加减速这样的元动作（正是 highway-env 的设定），
    底层轨迹和控制仍交给经典规划器与控制器。它很少直接输出加速度或方向盘——离散动作会抖（第 6 节的跟车实验），
    而且 Q 值的过估计和不稳定让安全论证很难做。量产系统里，学习得到的决策通常只作为**候选或打分的一项**，
    再经过规则和安全层校验（见 classic-pnc 第 49 课）；纵向跟车这种模型清楚的问题，仍是 PID / LQR / MPC 的地盘（见 classic-pnc 第 8 课的 PID 速度跟踪）。
    """),
    pp.Callout("prod", "工程经验：DQN 上线前的检查清单",
               "① 奖励范围已知，Q 值的合理范围也就已知，训练和部署时都监控它；② 用多个 seed、在固定的评估场景上报告贪心策略的表现；"
               "③ 终止与截断分开处理（换环境、改时间上限时最容易出错）；④ 回放里的稀有危险事件（急刹、加塞）要有足够比例，"
               "必要时做场景重采样或优先回放（第 09 课）；⑤ 学到的动作在执行前经过安全层（第 17 课）。"),
)

# ===========================================================================
# 8 练习与延伸阅读
# ===========================================================================
page.section(
    "exercises",
    T("""
    ### 本课小结

    1. DQN = Q-learning + 神经网络：每一步都是一次回归，让 $Q_\\theta(s,a)$ 拟合 TD 目标 $y$，目标当常数（半梯度）。
    2. 朴素在线 Q 网络有两个毛病：**相关样本**（相邻状态的相关系数 @ac1@）和**目标漂移**（式 (5)：$\\gamma k>1$ 时误差被放大）。
    3. **经验回放**用均匀随机抽样打破相关性、复用数据（这要求离策略）；**目标网络**把目标冻住 $C$ 次更新，每段变成普通回归。
       CartPole 上纯在线版本的 Q 值发散到 @pure_qmax@；去掉回放后全程平均从 @full_auc@ 降到 @norep_auc@；去掉目标网络后 Q 探针超过上限 100。
    4. 工程细节：Huber 损失给大误差限力，但 κ 要和误差尺度匹配；ε 按环境步数衰减；**只有终止才把目标置为 r，截断照常自举**。
    5. 最该盯的超参数是目标同步周期和学习率；最该盯的诊断量是 Q 值大小。DQN 仍有过估计、学会又忘掉等问题——下一课的 Double / Dueling / PER / n-step 逐个修补。
    """),
    """
    ### 练习一：确认理解

    **1.** DQN 的 Q 网络为什么设计成\"输入状态、输出所有动作的 Q 值\"，而不是\"输入 (状态, 动作)、输出一个数\"？
    """,
    answer("因为 ε-greedy 选动作和计算目标 $\\max_{a'}Q(s',a')$ 都要比较所有动作：前一种结构一次前向就得到全部 Q 值；"
           "后一种要对每个动作各算一次。动作是连续的时候没法这样做，这也是 DQN 只能处理离散动作的原因（连续动作见第 13 课）。"),
    """
    **2.** $\\gamma = 0.9$，$r = -1$，目标网络对 $s'$ 的两个动作给出 $[4,\\ 6]$，$s'$ 不是终止状态。TD 目标是多少？如果 $s'$ 是终止状态呢？如果只是截断呢？
    """,
    answer("非终止：$y = -1 + 0.9\\times 6 = 4.4$。终止：$y = -1$。截断：仍然是 $4.4$——截断不代表以后没有奖励。"),
    """
    **3.** 当前估计 $Q_\\theta(s,a) = 10$，目标 $y = 14$。分别算均方损失 $\\tfrac12\\delta^2$ 和 Huber 损失（κ = 1）的值和对 $Q$ 的梯度大小。
    """,
    answer("$\\delta = 4$。均方：损失 8，梯度大小 4。Huber：损失 $1\\times(4 - 0.5) = 3.5$，梯度大小 1（被裁剪到 κ）。"),
    """
    **4.** 为什么经验回放可以用在 Q-learning 上，却不能直接用在 SARSA 上？
    """,
    answer("Q-learning 的目标用 $\\max_{a'}$，估计的是最优策略的价值，与产生数据的策略无关（离策略）；"
           "SARSA 的目标 $r+\\gamma Q(s',a')$ 里的 $a'$ 必须来自当前策略（同策略），回放里的旧数据是旧策略产生的，会学成旧策略的价值。"),
    T("""
    **5.** 本课默认每 @tf@ 个环境步做一次更新、batch 大小 @batch@、训练 @steps@ 步、@starts@ 步后才开始更新。一共做了多少次梯度更新？目标网络同步了多少次？
    """),
    answer("更新次数约 $(30000 - 1000)/4 + 1 \\approx 7251$（代码里实际是 @n_updates@ 次）；同步次数 $= \\lfloor @n_updates@ / 100 \\rfloor$，约 72 次。"
           "这也说明为什么 C 不能太大：只同步几十次，Q 值才长得到位。"),
    """
    ### 练习二：动手实践

    **6.** 在交互图 (b) 里把\"回放容量\"从 50,000 拖到 500。容量 500 大约是 CartPole 几个 episode 的长度？结合第 4 步解释曲线的变化。

    **7.**（编程）把 `rlcourse/algos/dqn.py` 的硬同步改成软更新：每次更新后调用 `rlcourse.common.nets.soft_update(self.q_target, self.q, tau)`。
    分别取 τ = 0.001、0.01、0.1，各跑 3 个 seed，和 C = 100 的硬同步比较。哪个 τ 和 C = 100 最接近？和\"等效周期 1/τ\"的说法一致吗？

    **8.**（编程）故意制造第 8 步的错误：在训练循环里把 `buf.add(..., term)` 改成 `buf.add(..., term or trunc)`。
    CartPole 上 Q 探针和评估回报有什么变化？提示：只有坚持到 500 步的 episode 才会截断，所以要等策略学得不错以后才看得出差别。

    **9.**（编程）把跟车实验的动作改成 9 档（例如 $-4, -3, -2, -1, 0, 0.5, 1, 1.5, 2$ m/s²），其余不变，3 个 seed。评估回报和加速度曲线的抖动有什么变化？训练是变快还是变慢？
    """,
    answer("**第 6 题**：CartPole 学得较好时一个 episode 有一两百到 500 步，500 条只相当于最近一两个 episode；"
           "缓冲里几乎全是\"当前策略最近的经验\"，又回到相关样本和遗忘的问题，失败的样本很快被挤出缓冲。"
           "\n\n**第 8 题**：截断的样本目标变成 $y=1$，而它们恰恰是\"最好\"的状态，Q 探针会被往下拉，评估回报可能在接近 500 时反复掉下来。"
           "差别有多大取决于有多少 episode 能坚持到 500 步，请用多个 seed 下结论。"
           "\n\n**第 9 题**：动作更细，量化误差小，理论上能更平顺；但动作数变多，每个动作被试到的次数变少、$\\max$ 的过估计也更严重，"
           "通常学得更慢。这是离散化方法的固有矛盾，也是连续动作算法（第 13、14 课）存在的理由。",
           summary="第 6、8、9 题提示"),
    T("""
    ### 练习三：思考题

    **10.** 式 (5) 里的 $k$ 代表\"改 $Q(s)$ 时 $Q(s')$ 被带着变多少\"。表格 Q-learning 的 $k$ 是多少？线性函数逼近 $Q = w^\\top\\phi(s)$ 时 $k$ 等于什么？
    为什么在 CartPole 里 $k$ 往往接近 1？

    **11.** 有人说：\"目标网络让目标变得'过时'，用的是旧参数，这难道不会让学习变慢？\"你同意吗？在什么情况下这种\"过时\"的代价最明显？

    **12.** 第 6 节里 DQN 在跟车问题上不如 ACC。如果你是一个 PnC 工程师，必须在跟车上用 RL，你会怎样把 ACC 的知识\"喂\"给它？
    （提示：奖励设计、动作空间、残差学习、模仿学习、安全层。）
    """),
    answer("**第 10 题**：表格时不同状态互不影响，$k=0$（$s'=s$ 的自环除外）。线性逼近时一次更新 $\\Delta w = \\alpha\\delta\\phi(s)$，"
           "$Q(s)$ 变化 $\\alpha\\delta\\|\\phi(s)\\|^2$，$Q(s')$ 变化 $\\alpha\\delta\\,\\phi(s')^\\top\\phi(s)$，所以 $k = \\phi(s')^\\top\\phi(s)/\\|\\phi(s)\\|^2$。"
           "CartPole 每步只有 0.02 s，$s'$ 和 $s$ 几乎一样（第 2 节自相关 @ac1@），特征也几乎一样，$k\\approx 1$；神经网络的特征在训练中还会变，$k$ 甚至可能大于 1。"
           "\n\n**第 11 题**：会变慢一点，这是用速度换稳定。代价在\"需要很多步价值传播\"的问题上最明显：每同步一次价值大约只往前传一步，"
           "奖励很远（长视野、$\\gamma$ 接近 1）时需要同步很多次。交互图 (b) 里 C = 1000 的曲线就是例子。软更新、n 步回报（第 09 课）可以缓解。"
           "\n\n**第 12 题**：开放问题。可以考虑：① 残差学习，RL 只输出对 ACC 加速度的修正量，ACC 保底；② 先用 ACC 的轨迹做行为克隆或预填回放（第 16 课）；"
           "③ 动作空间改成连续或更细的档位，并惩罚冲击度；④ 奖励里直接用 ACC 的间距策略作为期望间距；⑤ 安全层在 TTC 过小时接管（第 17 课）。",
           summary="第 10、11、12 题提示"),
    """
    ### 延伸阅读

    - V. Mnih et al., *Playing Atari with Deep Reinforcement Learning*, NeurIPS Deep Learning Workshop, 2013.（DQN 的第一篇，经验回放）
    - V. Mnih et al., *Human-level control through deep reinforcement learning*, Nature 518, 2015.（加入目标网络、误差裁剪，本课的主线）
    - L.-J. Lin, *Self-Improving Reactive Agents Based on Reinforcement Learning, Planning and Teaching*, Machine Learning 8, 1992.（经验回放的出处）
    - M. Riedmiller, *Neural Fitted Q Iteration*, ECML 2005.（"用回归做值迭代"的视角）
    - R. S. Sutton, A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed., 2018，第 9–11 章（函数逼近与致命三角）、第 16.5 节（DQN）。
    - J. Fan et al., *A Theoretical Analysis of Deep Q-Learning*, L4DC 2020.（目标网络与回放的理论分析）
    - E. Leurent, *An Environment for Autonomous Driving Decision-Making*（highway-env），GitHub, 2018.
    - S. Huang et al., *CleanRL: High-quality Single-file Implementations of Deep Reinforcement Learning Algorithms*, JMLR 2022.（单文件 DQN 参考实现）
    """,
)

if __name__ == "__main__":
    out = page.write()
    print("wrote", out, f"{os.path.getsize(out) / 1e6:.2f} MB", f"总用时 {time.time() - T0:.1f} s")
