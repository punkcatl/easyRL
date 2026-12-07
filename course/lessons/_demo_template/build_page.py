"""示例课：演示 rl_page 模板的全部组件（8 节结构、公式、提示框、卡片、步骤、伪代码、代码、
折叠答案、参数网格交互、多 seed 均值±范围、时间回放、并排图）。

运行：  make page LESSON=_demo_template
   或： env PYTHONPATH= ~/miniconda3/envs/rl-course/bin/python lessons/_demo_template/build_page.py
输出：  lessons/_demo_template/index.html
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
COURSE = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(COURSE, "site"))
sys.path.insert(0, HERE)
import rl_page as pp  # noqa: E402  （导入后 course/ 已在 sys.path，可 import rlcourse）

from rlcourse.common import set_torch_threads  # noqa: E402

set_torch_threads(1)

import figures  # noqa: E402

page = pp.LessonPage(
    "_demo_template",
    lead="这是一篇模板示例：用多臂赌博机和网格世界演示公式、可折叠代码、预计算的交互图和统一的 8 节结构。",
    prerequisites=["会读简单的 Python", "高中概率：期望、平均值", ("01 多臂赌博机", "01_bandits"),
                   ("02 MDP 与贝尔曼方程", "02_mdp")],
    roadmap_note="示例课不在正式目录里，所以谱系图上没有黄色站牌。正式课程的位置由 `site/catalog.py` 的 family 字段决定。",
    reading_minutes=10,
)

# ---------------------------------------------------------------------------
page.section(
    "intuition",
    """
    假设公司附近有 10 家早餐店，你每天早上只能去一家。每家店的"好吃程度"你事先不知道，
    只能一家家去试，而且同一家店每天的发挥也有好有坏。
    每天都去目前觉得最好的那家，可能永远错过真正的第一名；每天都乱试，又浪费了太多早餐。

    这就是**探索与利用**（exploration vs. exploitation）的两难。开车也一样：
    导航每天推荐你走最熟的那条路，但偶尔试一条新路，也许会发现更快的。
    """,
    pp.Callout("tip", "一句话直觉", "大多数时候**利用**已知最好的选择，偶尔以小概率 ε **探索**别的选择。"),
    pp.Cards([
        ("它在估计什么", "每个选项（臂）的平均奖励 $q_*(a)$，估计值记作 $Q(a)$。"),
        ("用什么目标更新", "刚拿到的奖励 $r$：$Q(a) \\leftarrow Q(a) + \\alpha\\,[r - Q(a)]$。"),
        ("适用场景", "只有一个状态、动作有限、反馈即时：推荐、A/B 测试、路线选择。"),
        ("不适用", "动作会改变后续状态（开车的每一步都会），需要第 02 课的 MDP。"),
    ]),
)

page.section(
    "theory",
    """
    ### 增量式平均

    设某个臂已经拉了 $n$ 次，得到奖励 $r_1, \\dots, r_n$，样本平均是

    $$ Q_n = \\frac{1}{n}\\sum_{i=1}^{n} r_i . $$

    第 1 步，把最后一项单独拿出来：$Q_n = \\frac{1}{n}\\left(r_n + \\sum_{i=1}^{n-1} r_i\\right)$。

    第 2 步，前 $n-1$ 项之和等于 $(n-1)\\,Q_{n-1}$，代入并整理：

    $$ Q_n = Q_{n-1} + \\frac{1}{n}\\,\\bigl(r_n - Q_{n-1}\\bigr). $$

    算一个数：已有估计 $Q=2.0$，第 5 次拉到 $r=4.0$，新估计 $= 2.0 + \\tfrac{1}{5}(4.0-2.0) = 2.4$。

    | 步长 | 记忆 | 适合 |
    |---|---|---|
    | $1/n$（样本平均） | 所有历史一样重 | 平稳问题 |
    | 常数 $\\alpha$ | 越新的奖励越重（指数遗忘） | 非平稳问题（路况会变） |
    """,
    pp.Callout("math", None, "**期望**就是\"做很多次取平均\"的极限。$q_*(a) = \\mathbb{E}[R \\mid A=a]$ 读作\"选了 $a$ 之后奖励的平均值\"。"),
    pp.Callout("warn", None, "ε = 0 不等于\"最聪明\"：一开始估计全是 0，纯贪心可能锁死在第一个碰巧给了正奖励的臂上。"),
    pp.Answer(
        """
        常数步长 $\\alpha$ 展开后：$Q_{n} = (1-\\alpha)^n Q_0 + \\sum_{i=1}^{n} \\alpha (1-\\alpha)^{n-i} r_i$，
        第 $i$ 个奖励的权重随"距今步数"指数衰减。
        """,
        summary="选读：为什么常数步长 = 指数遗忘",
    ),
)

page.section(
    "algorithm",
    pp.Steps([
        ("初始化", "所有 $Q(a)=0$、$N(a)=0$。"),
        ("选动作", "以概率 ε 随机选，否则选 $\\arg\\max_a Q(a)$（平局随机）。"),
        ("更新", "拉杆得到 $r$，$N(a) \\mathrel{+}= 1$，$Q(a) \\mathrel{+}= \\frac{1}{N(a)}(r - Q(a))$。"),
    ]),
    pp.Pseudo(
        """
        输入：臂数 k，探索率 ε，步数 T
        Q(a) ← 0，N(a) ← 0，对所有 a
        for t = 1 … T:
            以概率 ε：a ← 随机臂
            否则：    a ← argmax_a Q(a)
            r ← 拉动臂 a
            N(a) ← N(a) + 1
            Q(a) ← Q(a) + (r − Q(a)) / N(a)
        """,
        title="ε-greedy 赌博机",
    ),
    "下面是仓库里的实现（`rlcourse/algos/_demo.py`），每行注释对应上面的伪代码：",
    pp.CodeFile("rlcourse/algos/_demo.py", snippet="eps-greedy", collapsed=False),
    pp.CodeFile("rlcourse/algos/_demo.py", snippet="value-iteration",
                caption="值迭代（第 03 课详细讲），这里只用来画下面第二张交互图。"),
    pp.Code(
        """
        from rlcourse.envs import GaussianBandit
        from rlcourse.algos._demo import run_eps_greedy
        import numpy as np

        rewards, optimal = run_eps_greedy(GaussianBandit(seed=0), eps=0.1, alpha=None,
                                          steps=1000, rng=np.random.default_rng(1))
        print(rewards[-200:].mean(), optimal[-200:].mean())
        """,
        title="自己跑一下",
    ),
)

page.section(
    "simulation",
    pp.Figure(figures.fig_bandit_grid(), wide=True,
              caption="10 臂高斯赌博机，8 个随机种子：实线为均值，色带为 8 个 seed 的最小~最大范围。横轴是环境步数（拉杆次数）。"),
    pp.Callout("tip", "试试看",
               "把 ε 拖到 0：平均奖励很快停在较低的水平，色带也变宽，说明有的 seed 锁死在差的臂上。"
               "再把 ε 拖到 0.3：学得快，但长期奖励被频繁的乱试拖低了。"),
    pp.Figure(figures.fig_gridworld(), wide=True,
              caption="停车场网格世界的值迭代结果：颜色越深价值越高，箭头是贪心策略，黄线是从起点出发的贪心路径（点\"播放\"看小车走一遍）。"),
    pp.Callout("tip", "试试看",
               "把打滑概率调到 0.3：靠近\"禁停\"格的箭头会绕远，宁可多走几步也不冒险贴边。"
               "把 γ 调到 0.5：远处终点的价值几乎传不回起点，收敛只需很少几轮。"),
)

page.section(
    "tuning",
    pp.Cards([
        ("ε 太大", "长期一直在乱试，平均奖励上不去。"),
        ("ε 太小", "可能永远发现不了最好的臂；不同 seed 之间差别巨大。"),
        ("步长太大", "估计跟着噪声乱跳，最优臂比例在高位抖动。"),
        ("步长 1/N 遇到非平稳", "后期步长趋于 0，路况变了也学不动。"),
    ], columns=2),
    pp.Callout("key", None, "调参结论一定要看多个 seed：单个 seed 的\"好结果\"可能只是运气。"),
)

page.section(
    "production",
    """
    工程上很少直接用 ε-greedy 做线上决策，更常见的是 UCB 和 Thompson 采样（见第 01 课）。
    在自动驾驶里，赌博机思想出现在**仿真场景采样**（优先测试更可能出问题的场景）和**参数在线选择**中。
    """,
    pp.Callout("prod", None, "线上探索要有安全兜底：探索动作必须先过规则/安全层，见第 17 课；"
               "与 classic-pnc 的对照见 classic-pnc 第 49 课。"),
)

page.section(
    "exercises",
    """
    ### 练习

    1. （理解）ε = 0.1、10 个臂时，每一步选中当前最优估计臂的概率是多少？
    """,
    pp.Answer("$0.9 + 0.1 \\times \\frac{1}{10} = 0.91$。"),
    """
    2. （动手）把 `GaussianBandit(nonstationary_std=0.01)` 代入，对比步长 1/N 与常数 0.1。
    3. （思考）A* 搜索和 ε-greedy 都在"选下一步"，它们对"未知"的态度有什么不同？

    ### 延伸阅读

    - Sutton & Barto, *Reinforcement Learning: An Introduction*（第 2 版），第 2 章。
    - Lattimore & Szepesvári, *Bandit Algorithms*，第 1–7 章。

    ### 本节小结

    - 探索与利用的两难：只利用会错过更好的选择，只探索会浪费机会。
    - 增量式更新：新估计 = 旧估计 + 步长 × (目标 − 旧估计)，后面所有 RL 算法都长这样。
    - RL 结果有随机性，要用多个 seed 的均值和范围来判断。
    """,
)

if __name__ == "__main__":
    page.write()
