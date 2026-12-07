"""05 时序差分：TD(0)、SARSA、Q-learning。

运行：  make page LESSON=05_td_learning
   或： env PYTHONPATH= ~/miniconda3/envs/rl-course/bin/python lessons/05_td_learning/build_page.py
输出：  lessons/05_td_learning/index.html

算法在 rlcourse/algos/td.py，图在 figures.py；本文件只写正文。
页面上的数字都来自 figures.NUMS（由训练结果算出），正文用 @键@ 占位、T() 替换。
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
COURSE = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(COURSE, "site"))
sys.path.insert(0, HERE)
import rl_page as pp  # noqa: E402

from rlcourse.common import set_torch_threads  # noqa: E402

set_torch_threads(1)

import figures as F  # noqa: E402

T0 = time.time()
F.precompute(workers=4)                      # 先并行训练（写缓存），再在父进程作图
FIG_DRIVE = F.fig_drive_home()
FIG_RW = F.fig_random_walk()
F.batch_numbers()
FIG_NOISE = F.fig_max_noise()
FIG_MB = F.fig_max_bias()
FIG_CLIFF = F.fig_cliff()
FIG_SWEEP = F.fig_alpha_sweep()
print(f"[05] 作图完成，累计 {time.time() - T0:.1f}s")

N = F.NUMS


def _f(x, nd=1):
    return f"{x:.{nd}f}"


V = {
    "td_best": _f(N["rw_td_best"], 3), "mc_best": _f(N["rw_mc_best"], 3),
    "td01": _f(N["rw_td_0.1"], 3), "mc002": _f(N["rw_mc_0.02"], 3),
    "batch_td": _f(N["batch_td_rms"], 3), "batch_mc": _f(N["batch_mc_rms"], 3),
    "s_last": _f(N["cl_sarsa_last100"]), "q_last": _f(N["cl_q_learning_last100"]),
    "e_last": _f(N["cl_expected_sarsa_last100"]), "d_last": _f(N["cl_double_q_last100"]),
    "s_falls": _f(N["cl_sarsa_falls"], 2), "q_falls": _f(N["cl_q_learning_falls"], 2),
    "s_plen": f"{N['cl_sarsa_plen']:.0f}", "q_plen": f"{N['cl_q_learning_plen']:.0f}",
    "e_plen": f"{N['cl_expected_sarsa_plen']:.0f}", "d_plen": f"{N['cl_double_q_plen']:.0f}",
    "s_hug": str(N["cl_sarsa_hug"]), "q_hug": str(N["cl_q_learning_hug"]),
    "s_reached": str(N["cl_sarsa_reached"]), "d_reached": str(N["cl_double_q_reached"]),
    "eps0_s": f"{N['cl_eps0_sarsa_plen']:.0f}", "eps0_q": f"{N['cl_eps0_q_plen']:.0f}",
    "eps03_s": f"{N['cl_eps03_sarsa_plen']:.0f}",
    "td15_min": _f(N["rw_td15_min"], 3), "td15_arg": str(N["rw_td15_argmin"]), "td15_end": _f(N["rw_td15_end"], 3),
    "q_last005": _f(N["cl_q_last_eps0.05"]), "q_last03": _f(N["cl_q_last_eps0.3"]),
    "g09_s": _f(N["cl_g09_s_last"]), "g09_q": _f(N["cl_g09_q_last"]),
    "g09_sr": str(N["cl_g09_s_reached"]), "g09_sr03": str(N["cl_g09_s_reached_eps03"]),
    "g1_sr03": str(N["cl_g1_s_reached_eps03"]),
    "g1_s03": _f(N["cl_g1_s_last_eps03"]), "g09_s03": _f(N["cl_g09_s_last_eps03"]),
    "s_r01": str(N["cl_s_reached_a0.1"]), "s_r03": str(N["cl_s_reached_a0.3"]), "s_r09": str(N["cl_s_reached_a0.9"]),
    "mb_q50_last": f"{N['mb_50_q_last']:.0f}",
    "nseeds": str(F.N_SEEDS), "nep": str(F.N_EP),
    "mn_s10": _f(N["mn_single_10"], 2), "mn_d10": _f(N["mn_double_10"], 2),
    "mb_q_peak": f"{N['mb_10_q_peak']:.0f}", "mb_q_last": _f(N["mb_10_q_last"]),
    "mb_d_last": _f(N["mb_10_d_last"]), "mb_q1_peak": f"{N['mb_1_q_peak']:.0f}",
    "mb_q50_peak": f"{N['mb_50_q_peak']:.0f}", "mb_q1_last": _f(N["mb_1_q_last"]),
    "sw_s_i05": _f(N["sw_interim_sarsa"][0.5]), "sw_s_i10": _f(N["sw_interim_sarsa"][1.0]),
    "sw_s_a01": _f(N["sw_asym_sarsa"][0.1]), "sw_s_a10": _f(N["sw_asym_sarsa"][1.0]),
    "sw_e_a10": _f(N["sw_asym_expected_sarsa"][1.0]), "sw_e_a01": _f(N["sw_asym_expected_sarsa"][0.1]),
    "sw_q_a10": _f(N["sw_asym_q_learning"][1.0]),
    "sw_d_i01": _f(N["sw_interim_double_q"][0.1]), "sw_q_i01": _f(N["sw_interim_q_learning"][0.1]),
    "e_reached": str(N["cl_expected_sarsa_reached"]), "q_reached": str(N["cl_q_learning_reached"]), "e_r01": str(N["cl_e_reached_a0.1"]),
    "q_rmin": str(N["cl_q_reached_min"]), "eps005_s": f"{N['cl_eps005_sarsa_plen']:.0f}",
}
# 正文里以文字形式写死的定性结论，在这里用数据核对，结论变了就报错（避免页面和实验对不上）
assert N["cl_q_plen_all_eps"] == [13.0], N["cl_q_plen_all_eps"]          # "Q-learning 的路始终是 13 步"
assert N["cl_q_reached_min"] == F.N_SEEDS                                 # "Q-learning 全部 seed 都能到"
assert N["cl_eps005_sarsa_plen"] == 17                                    # "ε=0.05 时已退到最上面一行（17 步）"
assert N["cl_g09_s_last"] < N["cl_g09_q_last"]                            # "γ=0.9 时 SARSA 训练回报反而比 Q-learning 差"
assert N["cl_g09_s_reached_eps03"] < N["cl_g1_s_reached_eps03"]           # "γ 小时（ε=0.3）能到终点的 seed 更少"
assert N["rw_mc_best"] == N["rw_mc_0.02"] and N["rw_mc_0.04"] == max(N[f"rw_mc_{a}"] for a in F.RW_MC_ALPHAS)  # "MC 折中的 0.02 最低、0.04 停得最高"


def T(text):
    for k, v in V.items():
        text = text.replace(f"@{k}@", v)
    if "@" in text.replace("@{", ""):
        import re
        left = re.findall(r"@[a-z0-9_]+@", text)
        if left:
            raise KeyError(f"未替换的占位符：{left}")
    return text


def math_tip(title, body):
    return pp.Callout("math", f"数学小贴士：{title}", body)


def caution(title, body):
    return pp.Callout("warn", f"注意：{title}", body)


def eng(title, body):
    return pp.Callout("prod", f"工程经验：{title}", body)


def try_it(body):
    return pp.Callout("tip", "试试看", body)


page = pp.LessonPage(
    "05_td_learning",
    lead="不知道环境模型，又不想像蒙特卡洛那样等到一局结束才学：时序差分（TD）每走一步，就用“下一步的估计”修正“这一步的估计”。"
         "这一课从 TD(0) 讲到 SARSA、Q-learning、Expected SARSA 和 Double Q-learning，并在悬崖行走上亲眼看到"
         "“贴着路沿开”和“留出余量”这两种策略是怎么学出来的。",
    prerequisites=["会读简单的 Python 和 NumPy", "知道期望就是“平均值”（文中会复习）",
                   ("02 MDP 与贝尔曼方程", "02_mdp"), ("03 动态规划", "03_dynamic_programming"),
                   ("04 蒙特卡洛方法", "04_monte_carlo")],
    roadmap_note="TD 位于“表格方法”一列的中心：它把动态规划的“自举”（用估计更新估计）和蒙特卡洛的“采样”（不需要模型）合在一起。"
                 "后面的 DQN、Actor-Critic、SAC 里的“评论家”，用的都是本课的 TD 误差。",
    reading_minutes=50,
)

# ===========================================================================
# 1 地图定位
# ===========================================================================
page.section(
    "map",
    """
    **本课要回答的问题**：不知道环境模型，也不想等一整局结束，怎样边走边学会价值和策略？
    同样是“学最优”，为什么有的算法学会贴着悬崖走最短路，有的却学会绕远、留出安全余量？
    """,
    pp.Cards([
        ("学完这一课，你能", "- 说清 **TD 误差**、**自举**（bootstrap）的含义，算出一个 TD 目标\n"
                          "- 在随机游走上比较 **TD(0)** 和 **MC** 的误差，解释偏差与方差的取舍\n"
                          "- 推导并实现 **SARSA**、**Q-learning**、**Expected SARSA**，说清同策略与离策略的区别\n"
                          "- 解释悬崖行走里“安全路 vs 最短路”的来历，以及**最大化偏差**和 **Double Q-learning**"),
        ("本课代码", "- `rlcourse/algos/td.py`：TD(0)、MC 预测，SARSA、Q-learning、Expected SARSA、Double Q、最大化偏差实验\n"
                   "- `rlcourse/envs/gridworld.py`：悬崖行走 `make_cliff()`（公共环境，只读）\n"
                   "- `lessons/05_td_learning/figures.py`：全部交互图（训练结果缓存在 `.cache/05_td_learning/`）\n"
                   "- `lessons/05_td_learning/test_td_learning.py`：收敛到 Q*、贝尔曼残差、偏差等性质的测试"),
    ]),
    """
    阅读建议：第 2 节只靠直觉，用“开车回家”的例子看 TD 和 MC 的差别；第 3 节一步一步推导，每个公式后面都会代入数字算一遍，
    中间穿插两张交互图验证结论；第 5 节是本课的主实验（悬崖行走），建议边读边拖滑块。
    """,
)

# ===========================================================================
# 2 直觉
# ===========================================================================
page.section(
    "intuition",
    """
    ### 开车回家：你什么时候修正自己的预计？

    下班时你估计“到家要 30 分钟”。走到停车场发现下雨了，你心想“雨天路堵，估计要 40 分钟”；
    上了高速一路畅通，下高速时你又改口“总共 35 分钟就够”；结果辅路上被一辆卡车压着走，最后 43 分钟才到家。

    每到一个地方，你都会**根据刚刚发生的事，修正对全程用时的预计**。问题是：之前那些预计，应该朝哪个方向改、改多少？
    有两种做法：

    - **蒙特卡洛（MC）**：等到家了，知道真实用时是 43 分钟，再回头把每一站的预计都朝 43 改。
    - **时序差分（TD）**：不用等到家。每到下一站，就用“下一站的新预计”去修正“上一站的预计”。

    下图把这两种做法画了出来（数据来自 Sutton & Barto 例 6.1，箭头是步长 $\\alpha=1$ 时每一站预计的修正量）：
    """,
    pp.Figure(FIG_DRIVE, caption="灰线是每一站对全程用时的预计。左：MC 的修正量都指向最终结果 43 分钟（黄色虚线），"
                                 "必须到家才能算。右：TD 的修正量只指向下一站的预计，到了下一站立刻就能改。"),
    T("""
    以“离开办公室”这一站为例：MC 的修正量是 $43 - 30 = +13$ 分钟；TD 的修正量是 $40 - 30 = +10$ 分钟（走到停车场时的新预计是 40）。
    再看“下雨了”这一站：MC 要它改 $43-40=+3$，TD 却要它改 $35-40=-5$。因为下了高速以后路况其实不错，TD 立刻把“下雨就会堵”的悲观预计往回拉了一点。

    两种做法最终都能学到正确的预计，但 TD 有两个明显的好处：

    1. **不用等到终点**。开车回家只要 43 分钟，可是如果一局要开 3 小时（或者根本没有终点，像一直在路上巡航），MC 就只能干等。
    2. **每次只用一步的信息**。后面路上的各种随机事件（红灯、卡车、并线）不会全部挤进这一站的修正量里，所以更新更平稳。
    """),
    pp.Callout("tip", "一句话直觉", "**用下一步的估计，修正这一步的估计。** 这种“用估计更新估计”的做法叫**自举**（bootstrap），"
                                  "名字来自“拽着自己的鞋带把自己提起来”。"),
    """
    ### 从“预计用时”到“学会开车”

    预计用时只是**预测**（prediction）：路线是定好的，我们只想知道它有多好。RL 更关心**控制**（control）：
    每一步该选哪个动作。本课后半部分会把 TD 的思想用到动作价值 $Q(s,a)$ 上，得到三个最常用的表格算法。
    下面这张卡片先把它们“估计什么、用什么目标更新”列出来，学完第 3 节再回来看会更清楚：
    """,
    pp.Cards([
        ("TD(0) 预测", "**估计**：给定策略的状态价值 $V^\\pi(s)$。\n\n**目标**：$r + \\gamma V(s')$（下一状态的估计）。"),
        ("SARSA（同策略控制）", "**估计**：当前 ε-贪心策略自己的 $Q^\\pi(s,a)$。\n\n**目标**：$r + \\gamma Q(s', a')$，$a'$ 是下一步**真的要执行**的动作。"),
        ("Q-learning（离策略控制）", "**估计**：最优动作价值 $Q^*(s,a)$。\n\n**目标**：$r + \\gamma \\max_{a'} Q(s', a')$，假设以后都选最好的。"),
        ("Expected SARSA", "**估计**：目标策略的 $Q^\\pi$（策略取贪心时就是 $Q^*$）。\n\n**目标**：$r + \\gamma \\sum_{a'} \\pi(a'|s') Q(s', a')$，对 $a'$ 求平均而不抽样。"),
        ("对照：MC（第 04 课）", "**目标**：真实回报 $G_t$，要等 episode 结束。无偏，但方差大。"),
        ("对照：DP（第 03 课）", "**目标**：$\\mathbb{E}[r + \\gamma V(s')]$，要知道模型 $p(s',r|s,a)$。"),
    ], columns=2),
    """
    ### 悬崖边的两种司机

    本课的主实验是**悬崖行走**：从左下角出发到右下角，每走一步扣 1 分，掉下悬崖扣 100 分并回到起点。
    最短的路是紧贴着悬崖走（13 步）。想象两个新手司机在一条一侧是深沟的山路上练车，方向盘偶尔会“手滑”（这就是探索 ε）：

    - **Q-learning 司机**心里想的是“以后我都会开得完美”，所以学会了**贴着路沿开**——路最短，但手一滑就掉下去；
    - **SARSA 司机**心里想的是“我以后还会手滑”，所以学会了**往里靠、留出余量**——多绕几步，但很少出事。

    哪个对？两个都对，只是回答的问题不同。第 3 节会推导这个差别，第 5 节用实验复现它。
    """,
)

# ===========================================================================
# 3 原理
# ===========================================================================
page.section(
    "theory",
    r"""
    ### 第 1 步：从 MC 的增量式更新出发

    先回顾第 04 课。常数步长 MC 在一个 episode 结束后，对经过的每个状态 $S_t$ 做

    $$ V(S_t) \leftarrow V(S_t) + \alpha\,\bigl[\,G_t - V(S_t)\,\bigr] \tag{1} $$

    其中回报 $G_t = R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \cdots$ 是从 $t$ 时刻起所有（打折的）奖励之和，
    $\alpha \in (0,1]$ 是**步长**，$\gamma \in [0,1]$ 是**折扣**。式 (1) 和第 01 课赌博机的增量更新长得一模一样：
    **新估计 = 旧估计 + 步长 × (目标 − 旧估计)**。MC 的目标是 $G_t$。

    麻烦在于：$G_t$ 要等到 episode 结束才知道。
    """,
    r"""
    ### 第 2 步：把回报拆成“一步奖励 + 剩下的回报”

    把 $G_t$ 的第一项单独拿出来，剩下的提出一个 $\gamma$：

    $$ G_t = R_{t+1} + \gamma\,\bigl(R_{t+2} + \gamma R_{t+3} + \cdots\bigr) = R_{t+1} + \gamma\,G_{t+1} . $$

    两边在策略 $\pi$ 下、从 $S_t = s$ 出发取期望。左边就是 $v_\pi(s)$ 的定义（从这里起用小写 $v_\pi$、$q_\pi$、$q_*$ 表示**真值**，也就是第 02 课的 $V^\pi$、$Q^\pi$、$Q^*$；大写 $V$、$Q$ 留给我们手里的**估计**）；右边的 $\mathbb{E}[G_{t+1} \mid S_{t+1}]$ 又是 $v_\pi(S_{t+1})$：

    $$ v_\pi(s) = \mathbb{E}_\pi\bigl[\,R_{t+1} + \gamma\,v_\pi(S_{t+1}) \;\big|\; S_t = s\,\bigr] . \tag{2} $$

    这正是第 02 课的**贝尔曼期望方程**。它告诉我们：**“一步奖励 + 下一状态的价值”的平均值，就是这一状态的价值。**
    """,
    math_tip("期望与条件期望", "$\\mathbb{E}[X]$ 是“做很多次取平均”的极限。$\\mathbb{E}[X \\mid S_t = s]$ 是“只在 $S_t = s$ 的那些次里取平均”。"
             "例如掷骰子 $\\mathbb{E}[X] = 3.5$；如果已知点数是偶数，$\\mathbb{E}[X \\mid \\text{偶数}] = (2+4+6)/3 = 4$。"
             "式 (2) 里还用到了一个性质：先在 $S_{t+1}$ 给定时求平均、再对 $S_{t+1}$ 求平均，等于直接求平均（全期望公式）。"),
    r"""
    ### 第 3 步：用估计代替真值，得到 TD(0)

    式 (2) 里有两样东西我们拿不到：期望（不知道模型）和 $v_\pi$（正是要求的）。TD 的办法是：

    - 期望 → 用**一次实际采样**代替：真的走一步，看到 $R_{t+1}$ 和 $S_{t+1}$；
    - $v_\pi(S_{t+1})$ → 用**当前的估计** $V(S_{t+1})$ 代替。

    于是 MC 的目标 $G_t$ 被换成了 $R_{t+1} + \gamma V(S_{t+1})$，叫 **TD 目标**。代回式 (1)：

    $$ V(S_t) \leftarrow V(S_t) + \alpha\,\bigl[\,\underbrace{R_{t+1} + \gamma V(S_{t+1})}_{\text{TD 目标}} - V(S_t)\,\bigr] . \tag{3} $$

    这就是 **TD(0)**（“0”的含义第 06 课会讲）。方括号里的量叫 **TD 误差**，记作

    $$ \delta_t = R_{t+1} + \gamma V(S_{t+1}) - V(S_t) . \tag{4} $$

    如果 $S_{t+1}$ 是终止状态，后面没有奖励了，约定 $V(\text{终止}) = 0$，TD 目标就只剩 $R_{t+1}$。

    **代入数字算一算。** 设 $\gamma = 0.9$，当前估计 $V(s) = 5$，走一步得到奖励 $r = -1$，下一状态的估计 $V(s') = 10$：

    - TD 目标 $= -1 + 0.9 \times 10 = 8$；
    - TD 误差 $\delta = 8 - 5 = 3$，说明“这一步之后的局面比原先想的好”；
    - 取 $\alpha = 0.1$，新估计 $V(s) = 5 + 0.1 \times 3 = 5.3$。

    整个过程只用到了**一步**的经验：走完这一步就能更新，不必等 episode 结束。
    """,
    pp.Html(F.backup_svg_prediction()),
    """
    上面是三种方法的**回溯图**（backup diagram）：空心圆是状态，实心点是动作，红线是一次更新真正用到的经验。
    MC 沿一条采样的路一直走到终点；DP 只看一步，但要把所有分支按模型加权；TD 介于两者之间——**像 MC 一样采样，像 DP 一样自举**。
    """,
    pp.Callout("key", "TD 的偏差与方差", "MC 的目标 $G_t$ 是 $v_\\pi(s)$ 的**无偏**估计，但它累加了一整局的随机性，**方差大**。"
               "TD 的目标里含有估计值 $V(s')$，在 $V$ 还没学准时是**有偏**的；但它只含一步的随机性，**方差小**。"
               "随着 $V$ 越来越准，偏差会自己消失。"),
    math_tip("偏差和方差", "想象用一把尺子量同一根杆子很多次。**偏差**是“平均读数离真值多远”（尺子本身刻度不准），"
             "**方差**是“每次读数之间相差多少”（手抖）。估计误差的平方平均 = 偏差² + 方差。"
             "MC 是刻度准、但手很抖的尺子；TD 是手稳、但刻度一开始有点偏、会越用越准的尺子。"),
    pp.Answer(
        r"""
        如果在一个 episode 里 $V$ 保持不变（更新先攒着、episode 结束再统一做），MC 误差可以写成 TD 误差的折扣和。

        第 1 步，用 $G_t = R_{t+1} + \gamma G_{t+1}$，并在式子里加一项、减一项 $\gamma V(S_{t+1})$：

        $$ G_t - V(S_t) = \underbrace{R_{t+1} + \gamma V(S_{t+1}) - V(S_t)}_{\delta_t} + \gamma\bigl(G_{t+1} - V(S_{t+1})\bigr) . $$

        第 2 步，对 $G_{t+1} - V(S_{t+1})$ 重复同样的拆法，一直拆到终止时刻 $T$（那里 $G_T - V(S_T) = 0 - 0 = 0$）：

        $$ G_t - V(S_t) = \delta_t + \gamma \delta_{t+1} + \gamma^2 \delta_{t+2} + \cdots + \gamma^{T-t-1}\delta_{T-1} . $$

        所以 MC 的一次大修正，等于把沿途每一步的 TD 小修正（打折后）加起来。TD 是“每步改一点”，MC 是“攒到最后一次改完”。
        第 06 课的资格迹就是在这两者之间连续地插值。
        """,
        summary="选读：MC 误差 = TD 误差之和",
    ),
    r"""
    ### 第 4 步：实验验证——随机游走

    结论“TD 方差小、学得快”要用实验检验。Sutton & Barto 例 6.2 的**随机游走**是最干净的测试场：
    一排 5 个状态 A–E，从中间的 C 出发，每步等概率向左或向右；走出右端奖励 +1，走出左端奖励 0，然后结束。
    不涉及动作选择，纯粹是预测问题，$\gamma = 1$。

    从状态 $i$ 出发的价值，就是“最终从右端走出去的概率”，可以精确算出：$V(A..E) = 1/6, 2/6, 3/6, 4/6, 5/6$。
    我们把所有估计初始化为 0.5，分别用 TD(0) 和常数步长 MC 学 100 个 episode，看估计离真值有多远（RMS 误差，即 5 个状态误差平方的平均再开根号）。
    """,
    pp.Figure(FIG_RW, caption=f"左：TD(0) 在第 1 次重复里，第 0、1、10、100 个 episode 之后的估计。"
                              f"右：RMS 误差随 episode 的变化，{F.RW_RUNS} 次独立重复，实线是均值，色带是 25%~75% 分位。"),
    T("""
    默认参数下，100 个 episode 后 TD(0)（$\\alpha=0.1$）的平均 RMS 误差是 @td01@，MC（$\\alpha=0.02$）是 @mc002@。
    把两个滑块各自拖到最好的位置，TD 最低能到 @td_best@，MC 最低 @mc_best@：**在这个问题上，不管 MC 的步长怎么选，都追不上 TD**。
    """),
    try_it("把 TD 的步长从 0.05 拖到 0.15：一开始下降更快，但后期误差停在更高的位置、不再下降——"
           "常数步长让估计一直跟着最近几个 episode 的噪声晃动，步长越大晃得越厉害。"
           "MC 的步长从 0.01 拖到 0.04 也有同样的取舍：α=0.01 时 100 个 episode 还没降完，α=0.04 降得最快、后期却停得最高，"
           "所以第 100 个 episode 时折中的 0.02 最低。"),
    caution("TD 的曲线后期为什么会微微上翘？", T("仔细看 $\\alpha = 0.15$ 的 TD 曲线：误差在第 @td15_arg@ 个 episode 降到最低的 @td15_min@，到第 100 个 episode 又回升到 @td15_end@。"
            "这不是 bug：一开始所有估计都等于 0.5，没有噪声，误差全是初值偏差；之后偏差很快减小，"
            "而常数步长带来的抖动却从 0 慢慢涨到一个稳定水平（$\\alpha$ 越大，抖动越大）。偏差降得快、抖动涨得慢，两者叠加就出现了“先降到谷底、再回升一点”。要让误差趋于 0，需要让步长逐渐减小（满足 $\\sum \\alpha_t = \\infty$、$\\sum \\alpha_t^2 < \\infty$）。")),
    pp.Answer(
        T(r"""
        如果只有有限的几个 episode，反复用它们训练直到 $V$ 不再变化（**批量更新**），两种方法会收敛到**不同**的答案：

        - 批量 MC 收敛到每个状态“实际回报的样本平均”；
        - 批量 TD(0) 收敛到“按观察到的转移频率建一个 MDP 模型，再精确求解”的答案，叫**确定性等价**（certainty-equivalence）估计。

        用 10 个随机游走 episode 做批量更新，本课代码算出：批量 TD 的 RMS 误差 @batch_td@，批量 MC @batch_mc@。
        TD 利用了“状态之间是马尔可夫衔接的”这个结构：经过 D 的经验也会帮助估计 C，而 MC 把每个状态的回报孤立地平均。
        测试文件里验证了批量 TD 的结果在经验模型下满足贝尔曼方程（残差为 0）。
        """),
        summary="选读：批量更新时 TD 和 MC 收敛到哪里",
    ),
    r"""
    ### 第 5 步：从预测到控制——为什么要估计动作价值

    有了 $V$，怎么选动作？第 03 课的做法是往前看一步：$\arg\max_a \sum p(s',r|s,a)\,[r + \gamma V(s')]$。
    但这需要模型 $p$，而我们恰恰不知道。

    办法是直接估计**动作价值** $Q(s,a)$：在状态 $s$ 做动作 $a$，以后按策略走，能拿到的期望回报。
    有了 $Q$，选动作只要 $\arg\max_a Q(s,a)$，不需要模型。把式 (3) 里的 $V(S_t)$ 换成 $Q(S_t, A_t)$，问题只剩一个：
    **TD 目标里“下一步的价值”用什么？** 三种回答，就是三个算法。
    """,
    pp.Html(F.backup_svg_control()),
    r"""
    ### 第 6 步：SARSA——用下一步真的要做的动作

    第一种回答最直接：下一步按当前策略（ε-贪心）**真的选一个动作** $A_{t+1}$，用它的 Q 值：

    $$ Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha\,\bigl[\,R_{t+1} + \gamma\, Q(S_{t+1}, A_{t+1}) - Q(S_t, A_t)\,\bigr] . \tag{5} $$

    一次更新用到 $(S_t, A_t, R_{t+1}, S_{t+1}, A_{t+1})$ 五个量，首字母连起来就是 **SARSA**。

    式 (5) 是对下面这个贝尔曼方程的采样版本：$q_\pi(s,a) = \mathbb{E}_\pi[R_{t+1} + \gamma q_\pi(S_{t+1}, A_{t+1}) \mid s, a]$。
    所以 SARSA 估计的是**它自己正在执行的那个策略**（带着 ε 探索）的价值 $q_\pi$。
    产生数据的策略和被评估的策略是同一个，这叫**同策略**（on-policy）。
    策略本身又根据 $Q$ 做 ε-贪心，于是“评估 → 改进 → 再评估”交替进行，这就是第 03 课广义策略迭代的采样版。
    """,
    r"""
    ### 第 7 步：Q-learning——假设以后都选最好的

    第二种回答：不管下一步实际会选什么，都用**最好的那个动作**的 Q 值：

    $$ Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha\,\bigl[\,R_{t+1} + \gamma \max_{a'} Q(S_{t+1}, a') - Q(S_t, A_t)\,\bigr] . \tag{6} $$

    式 (6) 是**贝尔曼最优方程** $q_*(s,a) = \mathbb{E}[R_{t+1} + \gamma \max_{a'} q_*(S_{t+1}, a') \mid s, a]$ 的采样版，所以它直接估计 $q_*$。
    行为上它仍用 ε-贪心去探索，但学的是“如果以后不再探索”的最优价值。产生数据的策略（ε-贪心，叫**行为策略**）和被学习的策略（贪心，叫**目标策略**）不同，这叫**离策略**（off-policy）。

    离策略的好处是：数据从哪来都行——随机探索、旧版本的策略、甚至人类司机的驾驶记录，都能拿来学最优策略（第 16 课离线 RL 的出发点）。
    """,
    r"""
    ### 第 8 步：Expected SARSA——不抽样，直接求平均

    第三种回答：SARSA 用的是一个**随机抽到的** $A_{t+1}$，这引入了额外的随机性。既然我们知道策略 $\pi$ 选每个动作的概率，不如直接算平均：

    $$ Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha\,\Bigl[\,R_{t+1} + \gamma \sum_{a'} \pi(a' \mid S_{t+1})\, Q(S_{t+1}, a') - Q(S_t, A_t)\,\Bigr] . \tag{7} $$

    对 ε-贪心策略、$|\mathcal{A}|$ 个动作，每个动作的概率是 $\varepsilon/|\mathcal{A}|$，贪心动作再加上 $1-\varepsilon$。

    **代入数字算一算。** 设 $Q(s', \cdot) = [-3,\ -1,\ -2,\ -5]$，$\varepsilon = 0.1$，$r = -1$，$\gamma = 1$：

    - 动作概率：$[0.025,\ 0.925,\ 0.025,\ 0.025]$（第 2 个动作是贪心动作）；
    - Q-learning 目标：$-1 + (-1) = -2$；
    - Expected SARSA 目标：$-1 + [0.025 \times (-3) + 0.925 \times (-1) + 0.025 \times (-2) + 0.025 \times (-5)] = -1 - 1.175 = -2.175$；
    - SARSA 目标：92.5% 的时候是 $-2$，各 2.5% 的时候是 $-4$、$-3$、$-6$——平均下来也是 $-2.175$，但每次都在跳。

    Expected SARSA 和 SARSA 的**平均**目标一样，但去掉了“抽 $A_{t+1}$”这一层随机性，方差更小；代价是每步要对所有动作求和。
    当 $\varepsilon = 0$ 时，$\pi$ 是贪心策略，式 (7) 就变成了式 (6)：**Q-learning 是 Expected SARSA 在目标策略取贪心时的特例**。
    """,
    pp.Cards([
        ("SARSA", "目标 $r + \\gamma Q(s', a')$，$a' \\sim \\pi$\n\n同策略，学 $q_{\\pi_\\varepsilon}$；目标有抽样噪声"),
        ("Q-learning", "目标 $r + \\gamma \\max_{a'} Q(s', a')$\n\n离策略，学 $q_*$；对最大值有偏差（第 10 步）"),
        ("Expected SARSA", "目标 $r + \\gamma \\sum_{a'} \\pi(a'|s') Q(s', a')$\n\n同策略或离策略皆可；方差最小"),
        ("三者共同点", "都只用一步经验、都自举、都不需要模型。表格情形下，只要每个 (s,a) 被无限次访问、步长按 $\\sum \\alpha_t = \\infty$、$\\sum \\alpha_t^2 < \\infty$ 递减，Q-learning 收敛到 $q_*$；"
                  "固定 ε 时 SARSA 和 Expected SARSA 学的是 ε-贪心策略自己的价值，要收敛到 $q_*$ 还需要让 ε 逐渐减到 0"),
    ]),
    T(r"""
    ### 第 9 步：悬崖边为什么会分出两条路

    现在可以解释“两种司机”了。设 SARSA 沿悬崖边一路向右走。每一步它有 $\varepsilon/4 = 0.025$ 的概率随机选到“向下”，掉崖扣 100 分。
    因为 SARSA 估计的是**带着探索的**策略的价值，这个风险会被算进 $Q$ 里。粗略估算：贴边走 10 步，期望掉崖损失约

    $$ 10 \times 0.025 \times 100 = 25 \text{ 分}, $$

    而往上绕一行只多走 2 步、多扣 2 分（绕两行多扣 4 分）。所以对“会手滑的自己”来说，绕远更划算。

    Q-learning 的目标里是 $\max$，它假设“以后都选最好的、不会手滑”，掉崖风险不进入 $Q$，于是学到真正的最短路：13 步，回报 $-13$。
    但训练时它仍然在 ε-探索，贴着悬崖走就会时不时掉下去。

    第 5 节的实验（$\alpha=0.5$、$\varepsilon=0.1$、@nseeds@ 个 seed、各 @nep@ 个 episode）给出：

    | | SARSA | Q-learning |
    |---|---|---|
    | 贪心路径长度（能到终点的 seed 取中位数） | @s_plen@ 步 | @q_plen@ 步 |
    | 贴着悬崖走的 seed 数 / 贪心路径能到终点的 seed 数 | @s_hug@ / @s_reached@ | @q_hug@ / @q_reached@ |
    | 训练中最后 100 个 episode 的平均回报 | @s_last@ | @q_last@ |
    | 训练中最后 100 个 episode 平均每个 episode 掉崖次数 | @s_falls@ | @q_falls@ |

    Q-learning **学到的策略更好**（$-13$ 比 $-@s_plen@$），但**训练时的表现更差**（@q_last@ 比 @s_last@）。
    这两句话并不矛盾：前者评价的是“不再探索时”的贪心策略，后者评价的是“正在探索时”的实际行为。
    """),
    caution("训练回报 ≠ 策略好坏", "看一条训练曲线下结论时，一定要分清它是**带探索的训练回报**还是**贪心策略的评估回报**。"
            "在悬崖上，只看训练回报会得出“SARSA 更好”，只看评估回报会得出“Q-learning 更好”。"),
    r"""
    ### 第 10 步：最大化偏差——max 会让人过度乐观

    Q-learning 的目标里有 $\max_{a'} Q(s', a')$。问题是 $Q$ 是**有噪声的估计**。对一组有噪声的估计取最大值，结果会系统性地偏高。

    举个例子：10 家店的菜其实都一样（真实评分都是 $-0.1$），你每家只吃一次，每次的感受有 $\pm 1$ 左右的随机波动。
    最后你会觉得“最好的那家”有多好？
    """,
    pp.Figure(FIG_NOISE, caption="每个动作的真值都是 −0.1（黄色虚线），每个估计是 1 个 N(−0.1, 1) 样本。"
                                 "单表取最大值（红线）随动作个数增加越偏越高；双表（紫线）始终在真值附近。每点 2000 次重复平均。"),
    T(r"""
    10 个动作时，$\max$ 的期望是 @mn_s10@，比真值 $-0.1$ 高出一大截。原因可以这样理解：

    第 1 步，每个估计 $\hat Q(a) = q(a) + \text{噪声}_a$，噪声均值为 0，所以每个估计单独看都是无偏的：$\mathbb{E}[\hat Q(a)] = q(a)$。

    第 2 步，$\max$ 会挑出“噪声恰好最大”的那一个。对任何一个固定的 $a$，都有 $\max_{b} \hat Q(b) \ge \hat Q(a)$，两边取期望：
    $\mathbb{E}[\max_b \hat Q(b)] \ge \mathbb{E}[\hat Q(a)] = q(a)$。对所有 $a$ 都成立，所以
    $\mathbb{E}[\max_b \hat Q(b)] \ge \max_a q(a)$。只要噪声不为零，通常是严格大于。

    第 3 步，**Double Q-learning** 的办法：维护两张独立的表 $Q_1, Q_2$。用 $Q_1$ **选**动作 $a^* = \arg\max_a Q_1(a)$，用 $Q_2$ **评**这个动作 $Q_2(a^*)$。
    $Q_2$ 的噪声和“$a^*$ 是怎么选出来的”无关，所以 $\mathbb{E}[Q_2(a^*) \mid a^*] = q(a^*)$，不再偏高。
    上图的紫线正是这样算的：10 个动作时双表估计的平均是 @mn_d10@，和真值几乎一样。
    更新时每一步抛硬币决定更新哪张表，两张表轮流当“选手”和“裁判”：

    $$ Q_1(S_t,A_t) \leftarrow Q_1(S_t,A_t) + \alpha\,\bigl[R_{t+1} + \gamma\, Q_2\bigl(S_{t+1}, \arg\max_{a'} Q_1(S_{t+1}, a')\bigr) - Q_1(S_t,A_t)\bigr] \tag{8} $$

    （另一半时间把 1 和 2 对调。）
    """),
    r"""
    最大化偏差在强化学习里会造成什么后果？Sutton & Barto 例 6.7 设计了一个小陷阱：
    状态 A 有两个动作。**向右**立即结束，奖励 0。**向左**到状态 B（奖励 0），B 有很多个动作，每个都立即结束，奖励服从 $N(-0.1, 1)$。
    向左的期望回报是 $-0.1$，所以**向右才是最优**；在 ε-贪心（$\varepsilon = 0.1$）下，最优行为只会因为探索才偶尔向左，比例是 $\varepsilon/2 = 5\%$。
    """,
    pp.Figure(FIG_MB, caption=f"在状态 A 选择“向左”的比例。{F.MB_GROUPS * F.MB_PER_GROUP} 次独立重复分成 {F.MB_GROUPS} 组，"
                              f"实线是全部重复的均值，色带是 {F.MB_GROUPS} 组均值的最小~最大范围；做了 5 个 episode 的滑动平均。"
                              "α = 0.1，ε = 0.1，γ = 1。"),
    T("""
    B 有 10 个动作时，Q-learning 在早期有高达 @mb_q_peak@% 的 episode 选择了向左：$\\max$ 让它误以为 B 很值钱。
    到了最后 50 个 episode（第 251–300 个），它仍有 @mb_q_last@% 的时候向左，而 Double Q-learning 是 @mb_d_last@%，很快就接近最优的 5%。
    """),
    try_it(T("把“状态 B 的动作数”从 1 拖到 50：只有 1 个动作时没有“挑最大”这回事，Q-learning 的峰值只有 @mb_q1_peak@%（就是一开始两边打平、随机二选一的那几个 episode），最后 50 个 episode 降到 @mb_q1_last@%；"
             "50 个动作时峰值达到 @mb_q50_peak@%，最后 50 个 episode 里仍有 @mb_q50_last@% 的时候向左。动作越多，被噪声骗的机会越多。Double Q 的曲线几乎不受影响。")),
)

# ===========================================================================
# 4 算法与实现
# ===========================================================================
page.section(
    "algorithm",
    """
    ### 伪代码

    四个控制算法的主循环几乎一样，区别只在 **TD 目标**那一行（下面在行末用 ★ 标出）。先看 TD(0) 预测和 SARSA：
    """,
    pp.Pseudo(
        """
        输入：要评估的策略 π，步长 α，折扣 γ
        V(s) ← 任意初值，对所有 s；V(终止) ← 0
        for 每个 episode:
            s ← 起点
            repeat:
                a ← π(s)；执行 a，观察 r, s′
                V(s) ← V(s) + α [ r + γ V(s′) − V(s) ]      ★
                s ← s′
            until s 是终止状态
        """,
        title="伪代码 1：TD(0) 预测（式 3）",
    ),
    pp.Pseudo(
        """
        输入：步长 α，探索率 ε，折扣 γ
        Q(s, a) ← 0，对所有 s, a
        for 每个 episode:
            s ← 起点
            a ← ε-贪心(Q, s)
            repeat:
                执行 a，观察 r, s′
                a′ ← ε-贪心(Q, s′)              # 先选好下一步动作
                Q(s, a) ← Q(s, a) + α [ r + γ Q(s′, a′) − Q(s, a) ]      ★
                s ← s′；a ← a′                   # 下一步真的执行 a′
            until s 是终止状态
        """,
        title="伪代码 2：SARSA（式 5）",
    ),
    pp.Pseudo(
        """
        输入：步长 α，探索率 ε，折扣 γ
        Q(s, a) ← 0，对所有 s, a
        for 每个 episode:
            s ← 起点
            repeat:
                a ← ε-贪心(Q, s)                 # 行为策略
                执行 a，观察 r, s′
                Q(s, a) ← Q(s, a) + α [ r + γ max_a′ Q(s′, a′) − Q(s, a) ]      ★
                s ← s′
            until s 是终止状态

        Expected SARSA：★ 行的目标换成  r + γ Σ_a′ π(a′|s′) Q(s′, a′)
        Double Q：抛硬币选 (QA, QB) = (Q1, Q2) 或 (Q2, Q1)
            ★ 行换成  QA(s, a) ← QA(s, a) + α [ r + γ QB(s′, a*) − QA(s, a) ]
            其中 a* = argmax_a′ QA(s′, a′)；行为策略对 Q1 + Q2 做 ε-贪心
        """,
        title="伪代码 3：Q-learning（式 6）及两个变体（式 7、式 8）",
    ),
    """
    ### Python 实现

    下面是 `rlcourse/algos/td.py` 里的实现，逐段对应上面的伪代码。先是两个小工具：TD 误差（式 4）和 ε-贪心。
    注意 `greedy_action` 在并列时**随机**挑：初始 Q 全为 0，如果总选第 0 个动作，智能体会一直往一个方向撞墙。
    """,
    pp.CodeFile("rlcourse/algos/td.py", snippet="td-error", collapsed=False),
    pp.CodeFile("rlcourse/algos/td.py", snippet="epsilon-greedy", collapsed=False),
    "TD(0) 预测（对应伪代码 1、式 3）。和下面折叠起来的 MC 版本对比：TD 在每一步里更新，MC 要等 `random_walk_episode` 返回整条轨迹再从后往前算回报。",
    pp.CodeFile("rlcourse/algos/td.py", snippet="td0", collapsed=False),
    pp.CodeFile("rlcourse/algos/td.py", snippet="mc", title="对照：常数步长 MC 预测（第 04 课）"),
    "SARSA（伪代码 2、式 5）。关键是 `a2`：它先被选出来用于目标，然后在下一轮循环里**真的被执行**。",
    pp.CodeFile("rlcourse/algos/td.py", snippet="sarsa", collapsed=False),
    "Q-learning（伪代码 3、式 6）。和 SARSA 只差一行：目标里用 `Q[s2].max()`，而下一步的动作在下一轮循环开头重新用 ε-贪心选。",
    pp.CodeFile("rlcourse/algos/td.py", snippet="q-learning", collapsed=False),
    "Expected SARSA（式 7）用 `epsilon_greedy_probs` 求期望；Double Q-learning（式 8）用两张表交替“选”和“评”：",
    pp.CodeFile("rlcourse/algos/td.py", snippet="expected-sarsa"),
    pp.CodeFile("rlcourse/algos/td.py", snippet="double-q"),
    pp.CodeFile("rlcourse/algos/td.py", snippet="max-bias", title="最大化偏差实验（例 6.7，第 10 步的交互图）"),
    caution("终止（terminated）和截断（truncated）", "代码里写的是 `target = r if terminated else r + gamma * ...`："
            "只有**真正的终止**（到达终点）才不再自举。如果是因为步数上限被**截断**，后面其实还有路要走，"
            "目标仍然要加上 $\\gamma Q(s', \\cdot)$。把截断当成终止，会让智能体以为“时间到了就没有后果”，第 08 课 DQN 里这是常见 bug。"),
    caution("SARSA 的 a′ 必须真的执行", "初学者常犯的错误：用 $a'$ 算完目标，下一轮又重新抽一个动作去执行。"
            "这样被执行的动作和目标里的动作不一致，算法就不再是 SARSA 了（更像一个有噪声的 Expected SARSA）。"),
    pp.Code(
        """
        from rlcourse.envs import make_cliff
        from rlcourse.algos import td

        env = make_cliff()
        for algo in (td.sarsa, td.q_learning):
            res = algo(env, n_episodes=500, alpha=0.5, eps=0.1, gamma=1.0, seed=0)
            print(algo.__name__, "最后 100 个 episode 平均回报:", res.returns[-100:].mean())
            print(env.render_text(res.Q.argmax(axis=1)))     # 箭头画出贪心策略
        """,
        title="自己跑一下",
    ),
    """
    `make_cliff()` 来自公共环境 `rlcourse/envs/gridworld.py`：动作 0 上、1 右、2 下、3 左，每步奖励 −1，掉崖奖励 −100 并回到起点（不终止）。
    控制算法只调用 `env.reset()` 和 `env.step(a)`，完全不读转移模型 `env.P`——这正是“无模型”的含义。
    `env.P` 只在测试里用来算标准答案 $q_*$（值迭代）。
    """,
)

# ===========================================================================
# 5 交互仿真
# ===========================================================================
page.section(
    "simulation",
    T("""
    ### 悬崖行走：SARSA vs Q-learning

    下面的结果全部是预先训练好的：步长 α、探索率 ε、折扣 γ 共 5 × 5 × 3 = 75 种组合，每种组合每个算法训练 @nseeds@ 个 seed、各 @nep@ 个 episode。
    拖动滑块就会切换到对应组合的结果。上图是训练曲线；下图是学到的贪心路径（各取第一个贪心路径能走到终点的 seed），点“播放”看两辆小车各自怎么走。
    图例可以点击：Expected SARSA 默认隐藏，点它的名字就会显示（Double Q-learning 只在第 6 节的步长扫描里出现）。
    为了不让早期“原地打转”的 episode 拖垮训练，单个 episode 最多 1000 步（到上限算**截断**，不算终止）。
    """),
    pp.Figure(FIG_CLIFF, wide=True,
              caption=f"上：训练中每个 episode 的回报（含 ε 探索），{F.N_SEEDS} 个 seed，实线是均值，色带是最小~最大范围；"
                      "先做 10 个 episode 的滑动平均，纵轴截在 −250 以上（早期的 episode 回报可以低到几千；"
                      "α、ε 都大（尤其 γ=0.9）的少数组合里，SARSA 后期的曲线也会低于 −250，数值看指标栏）。"
                      "黄色虚线是最短路的回报 −13。下：学到的贪心路径（argmax Q），两条线上下错开一点以免重叠。"),
    try_it(T("""
    1. **默认参数**（α=0.5、ε=0.1、γ=1）：SARSA（青色）的路往上绕，Q-learning（红色）紧贴悬崖。但上图里青线在红线上方：
       训练的最后 100 个 episode 里，Q-learning 平均每个 episode 掉崖 @q_falls@ 次，SARSA 只有 @s_falls@ 次。
    2. **把 ε 拖到 0**：两条曲线几乎重合，两条路都变成 13 步最短路（中位数 SARSA @eps0_s@ 步、Q-learning @eps0_q@ 步）。
       不探索时，SARSA 的“下一步动作”就是贪心动作，式 (5) 和式 (6) 完全一样。
       （ε=0 也能学会，是因为 Q 初值 0 比所有真实回报都高，没试过的动作看起来总是最好的，这叫**乐观初值**。）
    3. **把 ε 从 0.05 拖到 0.3**：SARSA 在 ε=0.05 时就已经退到最上面一行（中位数 @eps005_s@ 步，这张地图只有 4 行，退无可退），所以路线不再变；
       Q-learning 的路始终是 13 步，但训练回报从 @q_last005@ 一路掉到 @q_last03@——手越滑，贴边越吃亏。
    4. **把 γ 拖到 0.9**（ε=0.1）：SARSA 的训练回报从 γ=1 时的 @s_last@ 掉到 @g09_s@，反而比 Q-learning 的 @g09_q@ 还差。
       再把 ε 拖到 0.3：γ=0.9 时只有 @g09_sr03@/@nseeds@ 个 SARSA 的贪心路径能走到终点（γ=1 时是 @g1_sr03@/@nseeds@）。
       原因见第 6 节“失效模式”：γ 小时“原地打转”和“回家”的价值差别很小，学习信号太弱。
    """)),
    T("""
    ### 用驾驶的语言再说一遍

    把 ε 想象成**执行误差**：控制跟踪不准、路面打滑、感知有噪声，车不总是去你想去的地方。

    - **Q-learning 学到的是“完美执行”下的最优轨迹**：路沿就在旁边也照样贴着开。如果将来部署时执行是完美的（ε 关掉），这条路最好：@q_plen@ 步。
    - **SARSA 学到的是“考虑到自己会犯错”的最优轨迹**：它把执行误差算进了价值里，自动留出横向余量。只要部署时仍然存在同样的误差，这条路更安全。

    这和经典规划里的做法一一对应：规划器在障碍物和路沿外面加一圈**安全缓冲**（buffer），本质上就是在为“跟踪误差”预留余量。
    区别在于，规划里的余量是工程师手调的常数，而 SARSA 的余量是从“自己到底会犯多大的错”里算出来的。
    """),
    pp.Callout("key", "同策略与离策略的取舍", "**同策略**（SARSA）学的是“我现在这样做到底有多好”，结果偏保守，但和实际行为一致；"
               "**离策略**（Q-learning）学的是“如果我以后做到最好能有多好”，结果更优，但训练时的行为和学到的价值脱节。"
               "如果最终部署时会把探索关掉，Q-learning 的贪心策略更好；如果执行误差一直存在，应该把误差建模进环境里（练习二第 7 题）。"),
)

# ===========================================================================
# 6 调参与失效模式
# ===========================================================================
page.section(
    "tuning",
    """
    ### 步长 α：学得快 vs 学得稳

    下图固定 ε = 0.1、γ = 1，把步长 α 从 0.1 扫到 1.0（Sutton & Barto 图 6.3 的小规模版本）。
    左图是前 100 个 episode 的平均回报（看“学得快不快”），右图是第 401–500 个 episode 的平均回报（看“学稳之后好不好”）。
    """,
    pp.Figure(FIG_SWEEP, caption=f"每个点是 {F.N_SEEDS} 个 seed 的均值，色带是 seed 之间的最小~最大范围。纵轴是训练中（含 ε 探索）每个 episode 的平均回报。"),
    T("""
    几个值得注意的现象（数字都来自上图）：

    - **Expected SARSA 对 α 最不敏感**：α 从 0.1 到 1.0，它的后期回报从 @sw_e_a01@ 变到 @sw_e_a10@。悬崖环境是确定性的，
      它的目标里唯一的随机性（抽 $a'$）已经被期望消掉了，所以 α = 1 也不会被噪声带偏。
    - **SARSA 在 α 大时变差**：后期回报从 α=0.1 的 @sw_s_a01@ 掉到 α=1.0 的 @sw_s_a10@。α 大时，每次更新几乎完全听信最新那一个抽样目标，Q 表被探索噪声搅得乱跳。
    - **Q-learning 的后期回报几乎不随 α 变**（α=1.0 时 @sw_q_a10@），在 α ≤ 0.7 时都是四者中最低的。这不是没学会，而是它贴崖走、探索时掉崖（第 9 步）。
    - **Double Q 起步慢**：α=0.1 时前 100 个 episode 平均 @sw_d_i01@，Q-learning 是 @sw_q_i01@。每张表只拿到一半的更新，学得自然慢一些。
    """),
    pp.Cards([
        ("α 太大", "目标里的噪声被原样搬进 Q 表。SARSA 的 Q 值在悬崖附近剧烈抖动，个别 seed 的贪心策略甚至会卡住（见下文“失效模式”）。"),
        ("α 太小", "每次只挪一点点，前 100 个 episode 几乎都在“交学费”（左图 α=0.1 的点都偏低）。"),
        ("ε 太大", "训练回报被探索拖低。SARSA 在 ε=0.05 时就已退到最上面一行，再大也无路可退；Q-learning 掉崖越来越多。"),
        ("ε = 0", "这里能学会，全靠乐观初值（Q=0 高于真实回报）。如果奖励是正的、初值却是 0，纯贪心会锁死在第一个碰巧有收益的动作上。"),
    ]),
    T("""
    ### 失效模式：贪心策略卡在原地

    第 5 节的指标里有一项“贪心路径”，经常会显示“某几个 seed 未到”。ε=0.1、γ=1 时，SARSA 的贪心路径能走到终点的 seed 数：
    α=0.1 时 @s_r01@/@nseeds@，α=0.3 时 @s_r03@/@nseeds@，α=0.9 时只有 @s_r09@/@nseeds@；而 Q-learning 在这些设置下全部 @q_rmin@/@nseeds@ 个都能到。
    没走到的那些，打开 Q 表一看，贪心策略**对着墙原地不动，或者在两到四个格子之间来回打转**（多半发生在地图左侧几列），永远走不出去。

    原因有两层。第一，SARSA 的目标里含有抽样的 $a'$，α 越大，Q 表被这种噪声搅得越乱（α=0.1 时没到的 seed 则是另一回事：步长太小，500 个 episode 还没学完，Expected SARSA 在 α=0.1 时也只有 @e_r01@/@nseeds@ 个能到），离终点较远的那些格子里，“朝终点走”和“撞墙/往回走”的 Q 值差别本来就小，很容易被噪声颠倒。
    第二，训练时有 ε 探索兜底，偶尔随机一步就离开了这个格子，所以这个错误的 Q 值从来没有被充分纠正；评估时关掉探索，错误就暴露了。

    γ 小时情况更糟：γ=0.9 时，“永远原地打转”的价值是 $-1/(1-\\gamma) = -10$，而从左上角沿顶行走 14 步回家的价值是
    $-(1-0.9^{14})/(1-0.9) \\approx -7.7$，两者只差 2 分多一点，学习信号很弱。ε=0.1 时 SARSA 的训练回报从 γ=1 的 @s_last@ 掉到 @g09_s@；
    ε=0.3 时训练回报从 @g1_s03@ 掉到 @g09_s03@，贪心路径能到终点的 seed 也从 @g1_sr03@ 个降到 @g09_sr03@ 个。
    Expected SARSA 去掉了 $a'$ 的抽样噪声，在默认参数（α=0.5、ε=0.1、γ=1）下 @e_reached@/@nseeds@ 个 seed 能到终点。
    """),
    caution("只看一个 seed 会被骗", "上面的“卡住”只发生在部分 seed 上。如果你恰好只跑了一个 seed，"
            "可能得出“SARSA 学不会悬崖”或者“SARSA 一定能学会”两种相反的结论。表格方法很便宜，至少跑 10 个 seed。"),
    pp.Callout("note", "最大化偏差什么时候要紧", "第 3 节第 10 步的实验说明：当某个状态有**很多动作**、**奖励噪声大**时，Q-learning 会被 max 骗。"
               "悬崖环境是确定性的，没有奖励噪声，Double Q 在这里的主要代价是起步慢（每张表的更新减半）。"
               "另外，默认参数下它的贪心路径中位数是 " + V["d_plen"] + " 步、并不贴崖：500 个 episode 内它还没有收敛到 $q_*$（$q_*$ 的贪心路径是 13 步）。原因是贴崖那一行的状态只在探索时偶尔被访问，早期掉崖留下的悲观估计要靠“另一张表”来纠正，而每张表只拿到一半的更新，纠正得很慢（我们实测，用本页的前几个 seed：训练到 15000 个 episode 时，6 个 seed 的贪心路径仍全部绕远路（15 或 17 步）；训练到 60000 个 episode，3 个 seed 中也只有 2 个变成贴崖的 13 步）。"
               "深度 RL 里神经网络的近似误差相当于一种“噪声”，最大化偏差会严重得多，所以第 09 课的 Double DQN 几乎是标配。"),
)

# ===========================================================================
# 7 工程实践
# ===========================================================================
page.section(
    "production",
    """
    表格 TD 算法本身在自动驾驶里很少直接用：真实的状态（位置、速度、周围车辆）是连续的、高维的，列不成表。
    但本课的每一个概念，后面都会原样出现在工业界真正在用的算法里：

    | 本课概念 | 后面在哪里出现 | 工业界的用法 |
    |---|---|---|
    | TD 误差 $\\delta$ | 第 08 课 DQN、第 11 课 Actor-Critic、第 14 课 SAC 的评论家 | 几乎所有值函数方法的损失函数都是 $\\delta^2$ |
    | Q-learning 的 max 目标 | 第 08 课 DQN | 离散决策（换道、让行）的基础 |
    | Double Q | 第 09 课 Double DQN、第 13 课 TD3 的双评论家 | 抑制过估计的标配 |
    | 同策略 vs 离策略 | 第 12 课 PPO（同策略） vs 第 08/14 课 DQN、SAC（离策略） | 仿真里大量采样用同策略；数据宝贵或要用日志数据时用离策略 |
    | 离策略可以用别人的数据 | 第 16 课离线 RL | 用车队日志学策略，不必上路探索 |
    """,
    eng("探索永远不能直接上实车", "本课的 ε-贪心意味着“每 10 步随机乱打一次方向盘”。实车上绝不能这样做："
        "探索只在仿真里进行，或者经过安全层过滤（第 17 课）。这也是离策略方法在自动驾驶里受欢迎的原因之一——"
        "它可以从安全的人类驾驶日志里学习，而不必自己去试错。"),
    eng("把执行误差建进仿真，而不是指望 SARSA", "悬崖实验里 SARSA 的“安全余量”来自 ε 探索，这其实是个巧合：探索噪声恰好像执行误差。"
        "工程上更可靠的做法是把真实的执行误差（控制跟踪误差、打滑、延迟）直接放进仿真环境，"
        "这样不管用 SARSA 还是 Q-learning，学到的最优策略都会自动留出余量（练习二第 7 题会验证：悬崖加上 5% 打滑后，连 Q* 都会离开悬崖边）。"),
    eng("训练表现和评估表现分开记录", "工程上一定要定期关掉探索、用贪心策略跑一组固定场景做评估，并和训练曲线分开画。"
        "本课悬崖实验里两者给出的“谁更好”是相反的，第 08 课以后所有训练曲线都会区分这两者。"),
    """
    ### 和经典 PnC 对照

    - **确定性最短路**：悬崖上 Q-learning 收敛到的 $q_*$，和对同一张图跑 Dijkstra 得到的最短路完全一样（都是 13 步）。
      区别是 Dijkstra 要知道整张地图，Q-learning 只靠试错。见 classic-pnc 第 29 课（图搜索）。
    - **安全余量**：规划里给障碍物和路沿加缓冲、在代价函数里惩罚离边界太近，相当于手工写进去的“SARSA 式保守”。
      见 classic-pnc 第 32 课（碰撞检测）、第 33 课（Frenet 采样规划的代价函数）。
    - **鲁棒性的来源**：SARSA 的保守来自“把自己的执行噪声算进价值”，这和鲁棒控制“对最坏/典型扰动留裕量”的思路相通。见 classic-pnc 第 45 课（鲁棒控制）。
    - **RL 与经典方法的全面对比**（样本效率、可解释性、安全性），以及同一个停车任务上 Q-learning 与值迭代、LQR 的实测比较，见 classic-pnc 第 49 课。
    """,
)

# ===========================================================================
# 8 练习与延伸阅读
# ===========================================================================
page.section(
    "exercises",
    """
    ### 本课小结

    1. **TD 的核心是自举**：用 $r + \\gamma V(s')$（下一步的估计）代替真实回报 $G_t$ 做目标，每走一步就能更新，不需要模型，也不用等 episode 结束。
    2. **TD 误差** $\\delta_t = r + \\gamma V(s') - V(s)$ 是后面所有值函数方法的核心量。TD 目标有偏、方差小；MC 目标无偏、方差大。随机游走上 TD 明显学得更快。
    3. **SARSA**（同策略）用真实的下一步动作 $a'$，学的是带探索的策略自身的价值，会自动避开“探索时危险”的状态；
       **Q-learning**（离策略）用 $\\max_{a'}$，直接学 $q_*$，学到的策略更优但训练时更冒险；**Expected SARSA** 对 $a'$ 求期望，方差最小、对步长最不敏感。
    4. 对有噪声的估计取 $\\max$ 会**系统性偏高**（最大化偏差）；**Double Q-learning** 把“选动作”和“评动作”交给两张独立的表来消除它。
    5. 训练回报和贪心策略的评估回报要分开看；随机性要用多个 seed 判断。

    **下一课预告**：TD(0) 只看一步，MC 看到终点，两者是两个极端。能不能看 $n$ 步？能不能把所有步数的目标加权平均？
    这就是 **06 n 步回报与资格迹 TD(λ)**：它让我们在偏差和方差之间连续地调节。
    """,
    """
    ### 练习一：确认理解

    **1.** $\\gamma = 0.95$，$V(s) = -4$，走一步得到 $r = -1$，到达 $s'$，$V(s') = -2$。TD 目标、TD 误差各是多少？取 $\\alpha = 0.5$，更新后的 $V(s)$ 是多少？
    """,
    pp.Answer(r"TD 目标 $= -1 + 0.95 \times (-2) = -2.9$；TD 误差 $= -2.9 - (-4) = 1.1$；更新后 $V(s) = -4 + 0.5 \times 1.1 = -3.45$。"),
    "**2.** 在“开车回家”的例子里，“下高速”这一站（已用 20 分钟、预计还要 15 分钟）的 MC 修正量和 TD 修正量分别是多少（$\\alpha = 1$）？",
    pp.Answer(T("预计全程 $20+15 = 35$ 分钟。MC：朝最终结果 43 改，修正量 $+8$。"
                "TD：下一站“辅路上跟在卡车后面”的新预计是 $30+10=40$，修正量 $+5$。和第 2 节的图一致。")),
    "**3.** 4 个动作、$\\varepsilon = 0.2$、$Q(s', \\cdot) = [0, 2, 1, 2]$（两个动作并列最大），$r = 0$，$\\gamma = 1$。分别写出 Q-learning 和 Expected SARSA 的目标。",
    pp.Answer(r"Q-learning：$0 + 2 = 2$。Expected SARSA：每个动作先分到 $0.2/4 = 0.05$，两个并列贪心动作再平分 $0.8$，概率为 $[0.05, 0.45, 0.05, 0.45]$；"
              r"期望 $= 0.05 \times 0 + 0.45 \times 2 + 0.05 \times 1 + 0.45 \times 2 = 1.85$，目标 $= 1.85$。"),
    "**4.** 为什么 $\\varepsilon = 0$ 时 SARSA 和 Q-learning 在悬崖上学到同样的路？",
    pp.Answer("ε = 0 时下一步动作就是 $\\arg\\max_{a'} Q(s', a')$，所以 $Q(s', a') = \\max_{a'} Q(s', a')$，式 (5) 与式 (6) 完全相同。"
              "两者唯一的差别（目标里是否包含探索的风险）消失了。"),
    "**5.** 判断对错：“Q-learning 的训练回报比 SARSA 低，说明 Q-learning 学到的策略比 SARSA 差。”",
    pp.Answer("错。训练回报包含了 ε 探索的后果。Q-learning 学到的贪心策略是最短路（−13），比 SARSA 的贪心策略更好；"
              "它训练回报低，是因为贴崖走时探索会掉下去。评价策略要关掉探索单独评估。"),
    """
    ### 练习二：动手实践

    **6.** **ε 衰减**：修改 `sarsa`，让 ε 随 episode 递减（例如 $\\varepsilon_k = 0.1 / k^{0.5}$，或用 `rlcourse.common.linear_schedule`）。
    训练 2000 个 episode 后，SARSA 的贪心路径会怎样变化？和理论“ε → 0 时 SARSA 收敛到 $q_*$”是否一致？

    **7.** **把执行误差放进环境**：用 `make_cliff(slip=0.05)`（以 5% 的概率滑向两侧），重新训练 Q-learning，再用 `td.q_value_iteration` 算出这个环境的 $q_*$。
    最优路径还贴着悬崖吗？（提示：本课代码可以验证，打滑 5% 时 $q_*$ 的贪心路径已经离开悬崖边一行。）这对“SARSA 更安全”的结论意味着什么？

    **8.** **随机游走的步长衰减**：把 `td0_prediction` 的常数步长改为 $\\alpha_n(s) = 1/N(s)$（$N(s)$ 是访问次数），重画第 4 步的 RMS 曲线，后期的“上翘”还在吗？

    **9.** **最大化偏差反过来**：把 `maximization_bias_run` 的 `b_mean` 改成 $+0.1$（此时向左才是最优），比较 Q-learning 和 Double Q 学会“向左”的速度。Double Q 会不会因为“悲观”而变慢？

    ### 练习三：思考题

    **10.** 部署时如果车辆的执行几乎没有误差（ε 等于 0），你会选 SARSA 学到的策略还是 Q-learning 学到的策略？如果执行误差和训练时的 ε 一样大呢？

    **11.** 用人类司机的驾驶日志训练 Q-learning（离策略），日志里几乎没有“开到路沿外”的样本。Q 表里这些状态-动作的值会是什么样？会出现什么风险？（第 16 课离线 RL 会专门讨论。）

    **12.** 规划器在一组候选轨迹里挑代价最小的那条，而每条轨迹的代价都是带噪声的估计（预测误差、感知误差）。这和最大化偏差有什么关系？被选中的轨迹，它的真实代价通常会比估计值高还是低？

    ### 延伸阅读

    - R. S. Sutton, A. G. Barto, *Reinforcement Learning: An Introduction*（第 2 版），第 6 章：本课的随机游走、开车回家、悬崖行走、最大化偏差例子都来自这一章。
    - R. S. Sutton, "Learning to predict by the methods of temporal differences", *Machine Learning*, 1988：TD 方法的原始论文。
    - C. J. C. H. Watkins, P. Dayan, "Q-learning", *Machine Learning*, 1992：Q-learning 及其收敛性证明。
    - G. A. Rummery, M. Niranjan, "On-line Q-learning using connectionist systems", 1994：SARSA 的最早提出（当时叫 modified connectionist Q-learning）。
    - H. van Seijen, H. van Hasselt, S. Whiteson, M. Wiering, "A theoretical and empirical analysis of Expected Sarsa", 2009。
    - H. van Hasselt, "Double Q-learning", NeurIPS 2010；以及第 09 课会用到的 Double DQN（van Hasselt 等，2016）。
    """,
)

if __name__ == "__main__":
    page.write()
    print(f"[05] 页面生成完成，总用时 {time.time() - T0:.1f}s")
