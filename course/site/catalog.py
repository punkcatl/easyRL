"""课程目录：阶段 / 课程编号 / 目录名（slug）/ 标题 / 路线图位置。

这是首页导航、课程页面包屑、"本阶段路线"、上一课/下一课链接和 RL 方法谱系图的唯一数据源。
课程目录名（slug）一旦确定就不要改：lessons/<slug>/ 必须与这里一致。

每课一条：(编号, slug, 标题, 工业常用★, 谱系图分区 family, 谱系图短名 short)
family 取自 FAMILIES 的 key，决定这课出现在谱系图（site/rl_map.py）的哪一列。
"""
from collections import OrderedDict, namedtuple

#: 谱系图的列（从左到右）。title：列标题；sub：一句话说明这一类方法"学的是什么"
FAMILIES = OrderedDict([
    ("basics", {"title": "问题设定", "sub": "奖励、探索、MDP"}),
    ("tabular", {"title": "表格方法", "sub": "查表：V(s)、Q(s,a)"}),
    ("approx", {"title": "值函数逼近", "sub": "神经网络 Qθ(s,a)"}),
    ("pg", {"title": "策略梯度", "sub": "直接学 πθ(a|s)"}),
    ("ac", {"title": "Actor-Critic", "sub": "πθ + 评论家 V/Q"}),
    ("beyond", {"title": "模型·离线·模仿", "sub": "模型、数据、示范"}),
])

STAGES = OrderedDict([
    ("0", {
        "name": "入门",
        "blurb": "RL 想解决什么问题、和 PnC/最优控制是什么关系；从最简单的赌博机体会探索与利用。",
        "lessons": [
            ("00", "00_tour", "课程导览：RL 是什么，与 PnC/最优控制的关系", False, "basics", "导览"),
            ("01", "01_bandits", "多臂赌博机：探索与利用", False, "basics", "多臂赌博机"),
        ],
    }),
    ("1", {
        "name": "表格方法",
        "blurb": "状态少到能列成表时，RL 的全部核心思想都能看得清清楚楚：贝尔曼方程、DP、MC、TD。",
        "lessons": [
            ("02", "02_mdp", "MDP 与贝尔曼方程", False, "basics", "MDP·贝尔曼"),
            ("03", "03_dynamic_programming", "动态规划：策略迭代与值迭代", False, "tabular", "动态规划"),
            ("04", "04_monte_carlo", "蒙特卡洛方法", False, "tabular", "蒙特卡洛"),
            ("05", "05_td_learning", "时序差分：TD(0)、SARSA、Q-learning", True, "tabular", "TD·Q-learning"),
            ("06", "06_nstep_eligibility", "n 步回报与资格迹 TD(λ)", False, "tabular", "n 步·TD(λ)"),
        ],
    }),
    ("2", {
        "name": "值函数逼近",
        "blurb": "状态连续、多到列不成表：用函数（神经网络）近似 Q，并学会让训练稳定下来。",
        "lessons": [
            ("07", "07_function_approx", "函数逼近与致命三角", False, "approx", "函数逼近"),
            ("08", "08_dqn", "DQN：经验回放与目标网络", True, "approx", "DQN"),
            ("09", "09_dqn_improvements", "DQN 改进：Double / Dueling / PER / n-step", True, "approx", "DQN 改进"),
        ],
    }),
    ("3", {
        "name": "策略方法",
        "blurb": "不再绕道 Q 值，直接优化策略：从 REINFORCE 到 PPO、TD3、SAC，覆盖离散与连续控制。",
        "lessons": [
            ("10", "10_reinforce", "策略梯度 REINFORCE 与基线", False, "pg", "REINFORCE"),
            ("11", "11_actor_critic", "Actor-Critic 与 GAE", True, "ac", "A2C·GAE"),
            ("12", "12_ppo", "PPO", True, "ac", "PPO"),
            ("13", "13_ddpg_td3", "连续控制：DDPG 与 TD3", True, "ac", "DDPG·TD3"),
            ("14", "14_sac", "SAC 最大熵强化学习", True, "ac", "SAC"),
        ],
    }),
    ("4", {
        "name": "进阶与应用",
        "blurb": "用上模型、离线数据和人类示范；最后把这些拼成一个能讲清安全性的自动驾驶 RL 项目。",
        "lessons": [
            ("15", "15_model_based", "基于模型的 RL：Dyna 与学习模型 + MPC", False, "beyond", "Dyna·模型MPC"),
            ("16", "16_imitation_offline", "模仿学习与离线 RL：BC、DAgger、CQL", True, "beyond", "模仿·离线"),
            ("17", "17_rl_for_driving", "自动驾驶中的 RL：奖励设计、安全层与 RL+MPC 混合（综合项目）", False, "beyond", "驾驶综合项目"),
        ],
    }),
])

#: 示例课（演示模板能力），不进首页正式目录与谱系图
DEMO_LESSON = ("D0", "_demo_template", "页面模板示例", False, "basics", "模板示例")

STAR_LABEL = "★ 工业常用"
STAR_TITLE = "工业界（含自动驾驶研发）实际在用或作为基线的方法"

Lesson = namedtuple("Lesson", "stage_key stage_name num slug title star family short")


def all_lessons():
    """按顺序返回 [Lesson(stage_key, stage_name, num, slug, title, star, family, short), ...]。"""
    out = []
    for key, st in STAGES.items():
        for num, slug, title, star, family, short in st["lessons"]:
            out.append(Lesson(key, st["name"], num, slug, title, star, family, short))
    return out


def find_lesson(slug):
    """按 slug 查找课程，找不到返回 None。示例课也能查到（stage_key = "demo"）。"""
    for item in all_lessons():
        if item.slug == slug:
            return item
    if slug == DEMO_LESSON[1]:
        num, slug_, title, star, family, short = DEMO_LESSON
        return Lesson("demo", "模板示例", num, slug_, title, star, family, short)
    return None


def lesson_dir(slug):
    import os
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lessons", slug)


def lesson_ready(slug):
    """页面已生成（lessons/<slug>/index.html 存在）。首页用它决定"可阅读"。"""
    import os
    return os.path.exists(os.path.join(lesson_dir(slug), "index.html"))


def lesson_available(slug):
    """课程是否已发布：已有 index.html，或有 build_page.py（会在本次 make pages 中生成）。

    用 build_page.py 判定，使"本阶段路线""上一课/下一课"和前置知识链接不依赖各课的生成顺序。
    """
    import os
    d = lesson_dir(slug)
    return os.path.exists(os.path.join(d, "index.html")) or os.path.exists(os.path.join(d, "build_page.py"))
