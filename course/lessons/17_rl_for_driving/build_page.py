"""17 自动驾驶中的 RL（综合项目）：奖励设计、安全层与 RL+MPC 混合 → 生成 index.html。

运行：  make page LESSON=17_rl_for_driving
   或： env PYTHONPATH= ~/miniconda3/envs/rl-course/bin/python lessons/17_rl_for_driving/build_page.py
输出：  lessons/17_rl_for_driving/index.html
页面上的数字全部来自 experiments.py 的实验（缓存在 course/.cache/17_rl_for_driving/）。
冷启动 39 个训练任务 + 196 个评估任务（4 进程并行，机器空闲时约 10~15 分钟）；有缓存时几秒重建。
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

import experiments as E  # noqa: E402
from rlcourse.algos import driving as D  # noqa: E402

T0 = time.time()
E.run_all()                     # 先并行训练与评估（fork 前父进程不做 torch 训练）
print(f"训练/评估/读缓存用时 {time.time() - T0:.1f} s")
import figures as F  # noqa: E402

# ---------------------------------------------------------------------------
# 页面里用到的数字
# ---------------------------------------------------------------------------
P = E.PRESET_NAMES
LS = {p: E.lane_summary(p, None) for p in P}
LS3 = {p: E.lane_summary(p, 3.0) for p in P}
RULE0 = E.lane_summary(E.RULE, None)
CUR = {p: E.lane_curves(p) for p in P}
HUB = E.lane_curves(P[0], "huber")
CS = {(m, pl): E.car_summary(m, pl) for m in E.CAR_METHODS for pl in E.PLANT_NAMES}
CC = {m: E.car_curves(m) for m in ("pure", "residual", "weights")}
HW = {p: E.hw_summary(p) for p in E.HW_POLICIES}
LT = {p: E.light_summary(p) for p in E.HW_POLICIES}
PL0, PL_LAG, PL_BRK, PL_HB = E.PLANT_NAMES
M_ACC, M_MPC, M_MPC2, M_PURE, M_RES, M_W = list(E.CAR_METHODS)


def pct(t):
    return f"{t[0] * 100:.0f}%"


def prng(t):
    return f"{t[1] * 100:.0f}%～{t[2] * 100:.0f}%"


def f1(t):
    return f"{t[0]:.1f}"


def f2(t):
    return f"{t[0]:.2f}"


gamma, HZN = E.LANE_CFG.gamma, E.LANE_PARAMS.horizon
V = {
    "gamma": f"{gamma:g}", "T": f"{HZN}", "steps": f"{E.LANE_CFG.total_steps:,}",
    "drive_h": f"{E.LANE_CFG.total_steps * 0.5 / 3600:.1f}",
    "sac_steps": f"{E.SAC_CFG.total_steps:,}", "sac_min": f"{E.SAC_CFG.total_steps * D.CAR_DT / 60:.0f}",
    "neval": f"{E.N_EVAL}", "nevalcar": f"{E.N_EVAL_CAR}", "nhw": f"{E.N_EVAL_HW * len(E.SEEDS)}", "nhw1": f"{E.N_EVAL_HW}",
    "vs05": f"{D.survival_value(-0.5, gamma, HZN):.1f}", "vs03": f"{D.survival_value(0.3, gamma, HZN):.1f}",
    "vs1": f"{D.survival_value(1.0, gamma, HZN):.1f}",
    "vs02": f"{D.survival_value(-0.2, gamma, HZN):.1f}", "vs08": f"{D.survival_value(0.8, gamma, HZN):.1f}",
    "geo": f"{D.survival_value(1.0, gamma, HZN):.2f}",
    # 式 (2)：w_c = 5 时，r̄ 低于这个值撞车就更划算
    "rb5": f"{-5.0 / D.survival_value(1.0, gamma, HZN):.2f}",
    "ttc12": f"{D.min_safe_ttc(12.0, 6.0, 0.5):.1f}", "ttc12b": f"{D.min_safe_ttc(12.0, 3.0, 0.5):.1f}",
    # 规则司机
    "rule_col": pct(RULE0["collision"]), "rule_v": f1(RULE0["speed"]), "rule_j": f1(RULE0["jerk_rms"]),
    "rule_lc": f1(RULE0["lane_per_min"]), "rule_ret": f1(RULE0["return"]),
}
for i, p in enumerate(P, 1):
    s, s3 = LS[p], LS3[p]
    V.update({f"c{i}": pct(s["collision"]), f"c{i}r": prng(s["collision"]), f"v{i}": f1(s["speed"]),
              f"j{i}": f1(s["jerk_rms"]), f"lc{i}": f1(s["lane_per_min"]), f"ret{i}": f1(s["return"]),
              f"c{i}s": pct(s3["collision"]), f"v{i}s": f1(s3["speed"]), f"ov{i}": pct(s3["override"]),
              f"tc{i}": f"{CUR[p]['train_collisions'].mean():.0f}",
              f"te{i}": f"{CUR[p]['train_episodes'].mean():.0f}"})
V.update({"hub_c": f"{HUB['collision'][:, -3:].mean() * 100:.0f}%",
          "mse_c": f"{CUR[P[0]]['collision'][:, -3:].mean() * 100:.0f}%",
          "s1c": pct(E.lane_summary(P[0], 1.0)["collision"]), "s2c2": pct(E.lane_summary(P[1], 1.0)["collision"]),
          "c2s1": pct(E.lane_summary(P[1], 1.0)["collision"]), "c2s2": pct(E.lane_summary(P[1], 2.0)["collision"]),
          "c2s4": pct(E.lane_summary(P[1], 4.0)["collision"]), "v2s4": f1(E.lane_summary(P[1], 4.0)["speed"]),
          "ov2s4": pct(E.lane_summary(P[1], 4.0)["override"]),
          "c3s1": pct(E.lane_summary(P[2], 1.0)["collision"]), "c4s1": pct(E.lane_summary(P[3], 1.0)["collision"]),
          "c3s2": pct(E.lane_summary(P[2], 2.0)["collision"]), "c4s2": pct(E.lane_summary(P[3], 2.0)["collision"]),
          "hw_j2": f"{E.hw_summary('DQN（基准奖励）')['jerk_rms'][0]:.1f}"})


def _ep1_lane_changes(p):
    lanes = np.asarray(LS[p]["traj"]["lane"])
    return int((np.diff(lanes) != 0).sum())


V.update({"lc6_seeds": "、".join(f"{E.lane_eval(P[5], s_, None)['lane_per_min']:.1f}" for s_ in E.SEEDS),
          "lc6_ep1": f"{_ep1_lane_changes(P[5])}", "lc1_ep1": f"{_ep1_lane_changes(P[0])}"})


def car(m, pl, k, fmt=f1):
    return fmt(CS[(m, pl)][k])


for tag, m in (("acc", M_ACC), ("mpc", M_MPC), ("mpc2", M_MPC2), ("pure", M_PURE), ("res", M_RES), ("w", M_W)):
    for ptag, pl in (("", PL0), ("_lag", PL_LAG), ("_brk", PL_BRK), ("_hb", PL_HB)):
        V[f"{tag}{ptag}_ret"] = car(m, pl, "return")
        V[f"{tag}{ptag}_col"] = car(m, pl, "collision", pct)
        V[f"{tag}{ptag}_j"] = car(m, pl, "jerk_rms", f2)
        V[f"{tag}{ptag}_ge"] = car(m, pl, "gap_rmse", f2)
for tag, m in (("pure", "pure"), ("res", "residual"), ("w", "weights")):
    tc = CC[m]["train_collisions"]
    V[f"{tag}_tc"] = f"{tc.mean():.0f}"
    V[f"{tag}_tcr"] = f"{tc.min()}～{tc.max()}"
    V[f"{tag}_first"] = f"{CC[m]['return'][:, 0].mean():.0f}"
_rm = CC["residual"]["return"].mean(0)
V["res_dip"] = f"{_rm.min():.0f}"
V["res_dip_step"] = f"{int(CC['residual']['step'][int(np.argmin(_rm))]):,}"
_wm = CC["weights"]["return"].mean(0)
V["w_dip"] = f"{_wm.min():.0f}"
V["w_dip_step"] = f"{int(CC['weights']['step'][int(np.argmin(_wm))]):,}"
V["mpc_ref5"] = f"{E.car_curve_ref(M_MPC):.1f}"          # 学习曲线所用的同一批 5 个场景上的舒适型 MPC
V["neval_sac"] = f"{E.SAC_CFG.eval_episodes}"
for i, p in enumerate(E.HW_POLICIES):
    V[f"hw{i}_c"] = pct(HW[p]["collision"])
    V[f"hw{i}_cr"] = prng(HW[p]["collision"])
    V[f"hw{i}_v"] = f1(HW[p]["speed"])
    V[f"lt{i}_c"] = pct(LT[p]["collision"])
    V[f"lt{i}_v"] = f1(LT[p]["speed"])


def T(text):
    out = text
    for k, v in V.items():
        out = out.replace(f"@{k}@", v)
    left = re.findall(r"@[A-Za-z_0-9]+@", out)
    if left:
        raise KeyError(f"未替换的占位符：{left}")
    return out


def try_it(body):
    return pp.Callout("tip", "试试看", T(body))


def preset_table():
    rows = ["| 奖励方案 | 碰撞率（3 个 seed 范围） | 平均车速 m/s | jerk 均方根 m/s³ | 换道 次/分钟 | 评估回报（按各自奖励） |",
            "|---|---|---|---|---|---|"]
    rows.append(f"| {E.RULE}（不学习，对照） | {pct(RULE0['collision'])} | {f1(RULE0['speed'])} | "
                f"{f1(RULE0['jerk_rms'])} | {f1(RULE0['lane_per_min'])} | {f1(RULE0['return'])}（按①） |")
    for p in P:
        s = LS[p]
        rows.append(f"| {p} | {pct(s['collision'])}（{prng(s['collision'])}） | {f1(s['speed'])} | "
                    f"{f1(s['jerk_rms'])} | {f1(s['lane_per_min'])} | {f1(s['return'])} |")
    return pp.Markdown("\n".join(rows))


def car_table():
    rows = ["| 方法 | " + " | ".join(E.PLANT_NAMES) + " | 训练中碰撞 |", "|---|" + "---|" * (len(E.PLANT_NAMES) + 1)]
    for m in E.CAR_METHODS:
        cells = []
        for pl in E.PLANT_NAMES:
            s = CS[(m, pl)]
            cells.append(f"{s['return'][0]:.1f} / {s['collision'][0] * 100:.0f}%")
        kind, arg = E.CAR_METHODS[m]
        tc = f"{CC[arg]['train_collisions'].mean():.0f} 次" if kind == "rl" else "—"
        rows.append(f"| {m} | " + " | ".join(cells) + f" | {tc} |")
    return pp.Markdown("\n".join(rows))


def hw_table():
    rows = ["| 策略 | 本课轻量环境：碰撞率 / 车速 | highway-env：碰撞率（范围）/ 车速 |", "|---|---|---|"]
    for i, p in enumerate(E.HW_POLICIES):
        rows.append(f"| {p} | {V[f'lt{i}_c']} / {V[f'lt{i}_v']} | {V[f'hw{i}_c']}（{V[f'hw{i}_cr']}）/ {V[f'hw{i}_v']} |")
    return pp.Markdown("\n".join(rows))


page = pp.LessonPage(
    "17_rl_for_driving",
    lead="第 01–16 课学的是\"零件\"。这一课把它们装成一辆车：在换道和跟车两个驾驶任务上，从观测、动作、奖励设计开始，"
         "训练 DQN 和 SAC，用碰撞率、车速、jerk 评估；亲眼看奖励黑客怎样把\"高回报\"变成\"主动撞车\"；"
         "再给 RL 加上 TTC 安全层、把它和 MPC 组合成残差 RL 与\"RL 调权重\"；最后把策略搬进 highway-env，体会仿真到实车的鸿沟。",
    prerequisites=[("08 DQN", "08_dqn"), ("14 SAC", "14_sac"), ("15 基于模型的 RL", "15_model_based"),
                   ("16 模仿学习与离线 RL", "16_imitation_offline"),
                   "经典 MPC 的基本思路（见 classic-pnc 第 17 课）"],
    roadmap_note="阶段 4「进阶与应用」的最后一课，也是整门课程的综合项目：不引入新算法，而是回答"
                 "\"把 RL 用到自动驾驶上，工程上要多做哪些事\"。",
    reading_minutes=70,
)

# ===========================================================================
# 1 地图定位
# ===========================================================================
page.section(
    "map",
    """
    **本课要回答的问题**：拿到一个驾驶任务，怎样把它变成 RL 问题？奖励的几项权重各管什么，写错了会发生什么？
    RL 策略为什么一定要配安全层？RL 和 MPC 能怎样组合，各自负责什么？仿真里学好的策略换个仿真器（更不用说换成实车）还能开吗？
    """,
    pp.Cards([
        ("学完这一课，你能", "- 为换道和跟车设计观测、动作和多目标奖励，并解释每一项权重的作用\n"
                          "- 用\"存活价值\"公式判断一个奖励会不会诱导智能体主动撞车，认出常见的奖励黑客\n"
                          "- 用碰撞率、平均车速、jerk、换道频率评估策略，而不是只看回报\n"
                          "- 实现基于 TTC 的动作后校验安全层，并按制动能力选阈值\n"
                          "- 实现残差 RL 和\"RL 调 MPC 权重\"两种混合范式，和纯 RL、纯规则对比样本效率、安全性与鲁棒性\n"
                          "- 说清仿真到实车的鸿沟、域随机化的作用，以及量产为什么仍以经典 PnC 为主"),
        ("本课代码", "- `rlcourse/algos/driving.py`：换道环境 `DrivingLaneEnv` 与多目标奖励、规则司机、TTC 安全层、"
                   "DQN 训练与评估；跟车线性 MPC、三种混合接口 `HybridCarEnv`、SAC 训练；highway-env 观测转换与评估\n"
                   "- 复用：第 08 课 `DQNAgent`、第 14 课 `SACAgent`、`rlcourse/envs` 的换道与跟车环境\n"
                   "- `lessons/17_rl_for_driving/experiments.py`：全部实验（带缓存）；`figures.py`：交互图\n"
                   "- `lessons/17_rl_for_driving/test_rl_for_driving.py`：15 个测试"),
    ]),
    """
    阅读建议：这一课是"项目课"，按一个真实项目的顺序走：第 2 节建立直觉；第 3 节第 1～5 步是**换道 + 奖励设计**，
    第 6 步是**安全层**，第 7～9 步是**跟车 + RL/MPC 混合 + 实车差异**；第 5 节三组交互图分别对应这三块，建议读完对应的原理再去拖。
    第 7 节的工程实践是全课程的收尾，值得慢慢读。
    """,
)

# ===========================================================================
# 2 直觉
# ===========================================================================
page.section(
    "intuition",
    T("""
    ### 教一个新手上高速

    假设你是驾校教练，要教一个**完全不懂交通规则、但学习能力极强**的学员上高速。你不能直接告诉他怎么开，只能每 0.5 秒给他打一次分。
    你会怎么打分？

    - "开得快加分"——他会一直踩油门，追尾前车；
    - "撞车扣 5 分"——如果开快多拿的分比偶尔撞车扣的 5 分多，他会觉得"冒点撞车的风险也值"；
    - "没开到限速就扣分"——他会发现：**早点撞车，回合就结束了，后面就不用再被扣分了**；
    - "换道加分"（本意是鼓励超车）——他会在车道之间来回扭。

    这些都不是学员"笨"，恰恰相反，是他太会优化你给的分数了。这种现象叫**奖励黑客**（reward hacking）：
    RL 只会最大化你写下的那个数字，而不是你心里想要的行为。本课第 5 节会用真实训练把这四种情况一一复现出来。

    ### 副驾驶上的教练脚刹

    就算分数设计得很好，学员也会犯错——尤其是遇到没练过的情况。所以驾校的车副驾驶有一个**教练脚刹**：
    学员的操作先过教练这一关，危险时教练直接踩下去。这就是**安全层**（safety layer / shield）：
    RL 给出动作，一个简单、可验证的规则（比如"碰撞时间 TTC 小于 3 秒就不许这么做"）检查一遍，不安全就换成安全的动作。

    ### 老司机带新手

    还有一种思路：别让学员从零学起。先让一个老司机（经典控制器，比如 MPC）开，学员只学"在老司机的基础上微调多少"。
    学员一开始什么都不会时，车也开得不差；学员学会了，就能修正老司机的毛病。这就是**残差 RL**（residual RL）。
    再进一步，学员甚至不碰方向盘和踏板，只负责**调老司机的风格**——"这段路跟紧一点""这里开柔和一点"，也就是 **RL 调 MPC 权重**。
    """),
    pp.Callout("tip", "一句话直觉",
               "RL 是一个极其听话、也极其会钻空子的优化器：**奖励决定它学成什么样，安全层决定它最坏能坏到哪里，"
               "和经典控制器组合决定它从多高的起点开始学。**"),
    pp.Cards([
        ("它在估计什么", "换道（离散元动作）：DQN 估计 $Q^*(s,a)$；跟车（连续加速度）：SAC 估计软 Q 函数 $Q(s,a)$ 和策略 $\\pi_\\theta(a|s)$。"
                       "残差 RL 估计的是\"在 MPC 之上修正多少\"的价值；RL 调权重估计的是\"选这组 MPC 权重\"的价值。"),
        ("用什么目标更新", "DQN：$r + \\gamma\\max_{a'}Q^-(s',a')$（第 08 课）；SAC：$r + \\gamma[\\min Q^-(s',a') - \\alpha\\log\\pi(a'|s')]$（第 14 课）。"
                         "本课不改更新公式，改的是 $r$ 怎么定义、动作 $a$ 怎么作用到车上。"),
        ("本课新增的东西", "多目标奖励与奖励黑客、任务级评估指标、TTC 安全层、RL + MPC 的两种组合方式、执行器差异与域随机化。"),
        ("和经典 PnC 的关系", "规则司机对应 classic-pnc 第 39 课的 IDM/MOBIL；TTC 检查对应第 41 课；MPC 对应第 17 课；"
                           "完整闭环见第 42 课；RL 与经典 PnC 的全面对比见第 49 课。"),
    ]),
    pp.Steps([
        ("定义任务", "换道：40 s 内尽量快、不撞车、少折腾；跟车：保持期望间距、平顺、不追尾。"),
        ("设计观测与动作", "观测要包含做决策需要的信息（前后车距离与相对速度）；动作选离散元动作或连续加速度。"),
        ("设计奖励", "把\"想要什么\"写成每步打分，检查有没有可钻的空子。"),
        ("选算法、训练", "离散动作用 DQN（或 PPO），连续动作用 SAC（或 PPO / TD3）；多 seed。"),
        ("用任务指标评估", "碰撞率、车速、jerk、换道频率——不只看回报。"),
        ("加安全层、和经典控制器组合", "TTC 后校验；残差 RL / RL 调 MPC 权重。"),
        ("换环境检验", "执行器滞后、制动打折、换一个仿真器（highway-env），看策略还剩多少本事。"),
    ]),
)

# ===========================================================================
# 3 原理
# ===========================================================================
page.section(
    "theory",
    T(r"""
    ### 第 1 步：把换道写成 MDP——观测与动作

    环境是课程配套的三车道换道环境 `LaneChangeEnv`（设定仿照 highway-env，第 08 课介绍 DQN 在自动驾驶中的用法时见过同样的元动作），本课的版本 `DrivingLaneEnv` 改了奖励、纵向动作的含义，并把自车最低车速从 20 m/s 降到 15 m/s（交通车最慢 18 m/s，自车要能跟在慢车后面）。

    **动作**：5 个**元动作**（meta-action），与 highway-env 的 `DiscreteMetaAction` 一一对应（只是编号顺序不同：highway-env 里 0 是左换道、1 是保持），每 $\Delta t = 0.5$ s 决策一次：

    | 编号 | 动作 | 效果 |
    |---|---|---|
    | 0 | 保持 | 车道、车速都不变 |
    | 1 / 2 | 左 / 右换道 | 换到相邻车道（最左/最右再往外则等于保持） |
    | 3 | 加速 | 以 2 m/s² 加速 0.5 s：车速 +1 m/s（上限 30 m/s） |
    | 4 | 减速 | 以 6 m/s² 制动 0.5 s：车速 −3 m/s（下限 15 m/s） |

    为什么用元动作而不是直接输出方向盘和油门？决策层只需要回答"换不换道、快一点还是慢一点"，
    底层的轨迹跟踪交给控制器（就像 easyRL 仓库 `applications/rl_mpc_demo` 里 PPO 出决策、MPC 跟踪）。动作少，学得快，也更容易加安全检查。

    **观测**：16 个数。对每条车道记录**最近的前车和后车**的距离（÷100，没有车记 1）与相对速度（÷10），再加自车车道的独热编码和归一化车速：

    $$
    o = \bigl[\underbrace{d^f_l,\ \Delta v^f_l,\ d^r_l,\ \Delta v^r_l}_{l = 0,1,2}\ ,\ \text{onehot}(\text{lane}),\ \hat v\bigr] \in \mathbb{R}^{16}
    $$
    """),
    pp.Callout("warn", "注意：观测要让问题\"马尔可夫\"",
               "原始 `LaneChangeEnv` 的加速/减速是把一个**目标车速**加减 2.5 m/s，而目标车速不在观测里。连按几次加速后目标车速远超实际车速，"
               "这时按减速并不会马上减速——同一个观测下，同一个动作的后果取决于看不见的历史。本课把加速/减速改成**以当前车速为基准**，"
               "观测里有车速，问题就是马尔可夫的了。开发时我们先用原版训练，DQN 在前车面前一直按\"加速\"直到追尾，"
               "查 Q 值才发现\"减速\"的 Q 值和其他动作几乎一样——它根本学不到减速的作用。**观测和动作的设计，往往比换算法更重要。**"),
    T(r"""
    ### 第 2 步：多目标奖励

    我们想要的是"快、安全、少折腾、平顺"。把每一项写成每步的打分，加权求和：

    $$
    r_t = w_{\text{speed}}\,\hat v_t \;+\; b \;-\; w_{\text{lane}}\,\mathbb{1}[\text{本步换道}] \;-\; w_{\text{comfort}}\Bigl(\frac{j_t}{10}\Bigr)^2 \tag{1}
    $$

    碰撞那一步不用式 (1)，而是 $r_t = -w_c$ 并终止回合。其中：

    - $\hat v_t = (v_t - 15)/(30-15) \in [0,1]$ 是归一化车速，鼓励开快（效率）；
    - $b$ 是每步的常数偏置：$b = 0$ 时每步奖励 $\ge 0$（"正向奖励"）；$b = -w_{\text{speed}}$ 时速度项变成"没开到 30 m/s 的惩罚" $\in[-1, 0]$（"负向奖励"）；
    - $j_t = (a_t - a_{t-1})/\Delta t$ 是纵向 jerk（加加速度，m/s³），惩罚它让加减速平顺；
    - $w_c$ 是碰撞惩罚。

    **算一个数**：基准权重 $w_{\text{speed}}=1,\ w_c=50,\ w_{\text{lane}}=0.1$。车速 24 m/s、本步换了一次道：
    $r = (24-15)/15 - 0.1 = 0.6 - 0.1 = 0.5$。一个 40 s 的回合（80 步）一直以 24 m/s 不换道开完，不打折的回报是 $0.6\times 80 = 48$；
    中途撞车则这一步拿 −50 并结束。
    """),
    pp.Callout("math", "数学小贴士：等比数列与折扣回报",
               T(r"每步都拿 $\bar r$、共 $T$ 步的折扣回报是 $\bar r(1+\gamma+\dots+\gamma^{T-1}) = \bar r\,\dfrac{1-\gamma^T}{1-\gamma}$。"
                 r"$\gamma=@gamma@$、$T=@T@$ 时括号里约等于 @geo@——大约只“看”未来 20 步（10 s）。")),
    T(r"""
    ### 第 3 步：每步奖励的正负号，决定了"活着"值不值钱

    碰撞会**终止**回合。终止之后就再也拿不到奖励了——这件事本身就是一种奖励或惩罚，取决于每步奖励的符号。

    (a) 比较两条路：现在撞车，拿 $-w_c$ 后结束；或者一直安全开到底，以后每步平均拿 $\bar r$。

    (b) 用上面的等比数列，安全开到底的折扣回报（"存活价值"）是

    $$
    V_{\text{survive}} = \bar r\,\frac{1-\gamma^{T}}{1-\gamma}. \tag{2}
    $$

    (c) 撞车更划算的条件是 $-w_c > V_{\text{survive}}$。分两种情况：

    - **正向奖励**（$\bar r > 0$）：$V_{\text{survive}} > 0 \ge -w_c$，撞车永远不划算。即使 $w_c = 0$，"终止"本身就让智能体损失了以后所有的正奖励——**正的每步奖励自带"活着的价值"**。
      代入 $\bar r = 0.3$：$V_{\text{survive}} = @vs03@$，相当于一个隐含的碰撞惩罚。
    - **负向奖励**（$\bar r < 0$）：$V_{\text{survive}} < 0$，只要 $w_c < |V_{\text{survive}}|$，**主动撞车反而回报更高**。
      代入 $\bar r = -0.5$：$V_{\text{survive}} = @vs05@$，所以 $w_c = 0$ 甚至 $w_c = 5$ 时，撞车都比老老实实开划算。

    这就是奖励黑客实验 ④ 的理论预测：负向奖励 + 不罚碰撞 → 学会"早撞早解脱"。实验里它的碰撞率是 **@c4@**（每个评估场景都撞），
    而同样不罚碰撞的正向奖励 ③ 没有"主动"去撞，但碰撞率也有 @c3@：存活价值只是一个**隐含的、很弱的**碰撞惩罚，
    它学会了一路开到接近 30 m/s、赌自己能躲开——撞车不是目的，而是"开快"的副作用。式 (2) 只告诉你"会不会主动撞"，不保证"不撞"。
    """),
    pp.Figure(F.fig_survival(), caption=T("式 (2) 的图像：虚线（−w_c）在青色实线以下表示\"撞车更亏\"，在青色实线以上表示\"撞车更划算\"。"
                                          "负向奖励区（r̄ < 0）里，w_c = 0 的虚线处处在青色实线上方；w_c = 5 的虚线在 r̄ < @rb5@ 时在青色实线上方"
                                          "（④ 的\"速度项 + 偏置\" ∈ [−1, 0]，车速不够快时就落在这里）；w_c = 50 在整个区间都在青色实线下方，才足够。")),
    T(r"""
    ### 第 4 步：奖励黑客的一般规律

    第 3 步只是一个例子。一般地，奖励 $r$ 是你**想要的目标**的一个代理（proxy）。代理和真实目标在"正常行为"上一致，
    但优化器会找到它们**不一致的角落**，然后待在那里：

    | 奖励里的漏洞 | 智能体找到的"捷径" | 本课实验 |
    |---|---|---|
    | 负的每步奖励 + 碰撞罚太轻 | 主动撞车结束回合 | ④ |
    | 奖励换道（本意：鼓励超车） | 来回换道刷分 | ⑥ |
    | 碰撞罚相对速度奖励太轻 | 开得飞快，赌不会撞 | ② |
    | 只看速度、不看舒适 | 频繁急加速急刹车（jerk 大） | ①、⑧ 对比 |

    easyRL 仓库的 `applications/reward_shaping/hacking/` 里还收集了 highway-env 上的"换道刷分"（lane spam）和"停车不动"（碰撞罚过重，车速为 0 最安全）两个案例。
    """),
    pp.Callout("math", "数学小贴士：什么样的\"奖励修改\"不会改变最优策略",
               r"Ng 等（1999）证明：加上**势函数塑形**（potential-based shaping）$F(s,s') = \gamma\Phi(s') - \Phi(s)$ 不改变最优策略。"
               r"原因是沿任意轨迹求和时中间项两两抵消，只剩 $-\Phi(s_0)$ 这个与动作无关的常数。"
               r"反过来，像“换道 +0.3”这样不能写成势函数差的奖励，就可能改变最优策略——实验 ⑥ 就是例子。"
               r"注意：终止状态的势函数要取 0，否则“提前终止”又会被奖励或惩罚，又回到第 3 步的问题。"),
    T(r"""
    ### 第 5 步：评估要用任务指标，不能只看回报

    不同奖励方案的回报单位都不一样，没法比较；而且回报高不等于开得好（④ 的回报恰恰是"撞得早"换来的）。所以评估时要看**任务指标**，在固定的 @neval@ 个评估场景上统计：

    - **碰撞率**：撞车的场景数 / 场景总数；
    - **平均车速**（m/s）：效率；
    - **jerk 均方根** $\sqrt{\overline{j_t^2}}$（m/s³）：舒适性，越小越平顺（人一般能接受 2 m/s³ 以内）；
    - **换道频率**（次/分钟）：太多会让乘客和周围司机都不舒服。

    下表是 8 种奖励方案各训练 3 个 seed（每个 @steps@ 步，约等于开车 @drive_h@ 小时）后贪心策略的成绩，第一行是不需要训练的规则司机：
    """),
    preset_table(),
    T(r"""
    几个值得停下来想的地方：

    - **② 碰撞罚太轻**：碰撞率 @c2@，车速 @v2@ m/s，回报却不低——它学会了"开快、赌一把"。
    - **④ vs ⑤**：同样是负向奖励，碰撞罚从 0 加到 50，碰撞率从 @c4@ 降到 @c5@，和第 3 步的预测一致。
    - **⑥ 奖励换道**：每分钟换道 @lc6@ 次（基准 ① 是 @lc1@ 次），典型的刷分。不过 3 个 seed 分别是 @lc6_seeds@——只有一个 seed 学成了明显的来回换道，另外两个只比基准多一点：奖励里有漏洞，不代表每次训练都会钻进去。
    - **⑧ 加舒适项**：jerk 均方根从 @j1@ 降到 @j8@ m/s³。
    - **规则司机**：碰撞率 @rule_col@、车速 @rule_v@ m/s。在这个小环境里，训练了 @drive_h@ 小时的 DQN 并没有明显胜过一个几十行的规则——这在真实项目里很常见。
    """),
    T(r"""
    ### 第 6 步：安全层——TTC 后校验

    **碰撞时间**（time to collision，TTC）：两车保持当前速度不变，还要多久撞上。设自车与前车的间距（车尾到车头）为 $g$，自车比前车快 $\Delta v$：

    $$
    \text{TTC} = \begin{cases} g / \Delta v, & \Delta v > 0 \\ \infty, & \Delta v \le 0 \end{cases} \tag{3}
    $$

    安全层对 RL 选出的动作做**后校验**（见 classic-pnc 第 41 课）：

    (a) 预测这个动作执行后的情况：自车车速按动作变化（加速 +1、减速 −3 m/s），目标车道的车保持匀速。

    (b) 算目标车道**前车**的 TTC 和间距；如果是换道，再算目标车道**后车**追上自车的 TTC 和间距。

    (c) 若最小 TTC ≥ 阈值 $\tau$ 且最小间距 ≥ 2 m，放行；否则按 Q 值从大到小依次检查下一个动作：

    $$
    a_{\text{exec}} = \arg\max_{a \in \mathcal{A}_{\text{safe}}(s)} Q(s, a), \qquad
    \mathcal{A}_{\text{safe}}(s) = \{a:\ \text{TTC}(s,a) \ge \tau,\ g(s,a) \ge 2\ \text{m}\} \tag{4}
    $$

    (d) 如果所有动作都不安全，选"不会立刻重叠"的动作里 TTC 最大的（通常就是减速或者换到空车道）。

    **阈值怎么选？** 追近速度 $\Delta v$、反应时间 $t_r$（这里是一个决策周期 0.5 s）、最大制动减速度 $a_b$ 时，要刚好不撞，
    需要 $g \ge \Delta v\,t_r + \dfrac{\Delta v^2}{2a_b}$，两边除以 $\Delta v$：

    $$
    \tau_{\min} = t_r + \frac{\Delta v}{2a_b}. \tag{5}
    $$

    **算一个数**：$\Delta v = 12$ m/s（30 m/s 追 18 m/s 的慢车）、$a_b = 6$ m/s²、$t_r = 0.5$ s：$\tau_{\min} = 0.5 + 12/12 = @ttc12@$ s。
    如果制动能力只有 3 m/s²，就要 @ttc12b@ s。所以 TTC 阈值不能凭感觉定，它必须和**制动能力、决策周期**匹配。
    """),
    pp.Figure(F.fig_min_ttc(), caption="式 (5)：追近速度越大、制动越弱、反应越慢，需要的 TTC 阈值越大。"),
    pp.Callout("note", "安全层和\"动作屏蔽\"",
               "式 (4) 也叫动作屏蔽（action masking / shielding）。它可以只在部署时用（本课的做法），也可以训练时就用"
               "（智能体只从安全动作里探索，学到的 Q 值也只针对安全动作）。前者实现简单、和训练解耦；后者训练更安全，"
               "但安全层的保守会被\"学进\"策略里。注意：安全层的保证只对它的**预测模型**成立——它假设别人匀速，别人突然急刹或加塞就可能失效。"),
    T(r"""
    ### 第 7 步：跟车 MPC——RL 的"老司机"

    跟车用课程贯穿的跟车环境 `CarFollowingEnv`（第 00、08、15 课用过），决策周期取 $\Delta t = 0.2$ s（与第 08 课相同；环境默认 0.1 s）、回合 30 s，自车加速度 $a\in[-5, 2]$ m/s²，
    每步代价为 $w_{\text{gap}}(e/10)^2 + w_{dv}(\Delta v/5)^2 + w_{acc}(a/3)^2 + w_{jerk}(\Delta a/3)^2$（权重 1、0.5、0.1、0.1），追尾罚 −100。

    (a) 选状态：间距误差 $e = \text{gap} - (d_0 + h v)$（$d_0 = 5$ m，时距 $h = 1.5$ s）和相对速度 $\Delta v = v_{\text{lead}} - v$。

    (b) 写预测模型（假设前车匀速、一个周期内 $a$ 不变）：

    $$
    e^+ = e + \Delta t\,\Delta v - \Bigl(\tfrac12\Delta t^2 + h\Delta t\Bigr)a,\qquad \Delta v^+ = \Delta v - \Delta t\,a. \tag{6}
    $$

    (c) 把 $N = 15$ 步（3 s）的预测叠起来：$X = S_x x_0 + S_u U$，$U = [a_0, \dots, a_{N-1}]^\top$。

    (d) 代价写成 $U$ 的二次函数：$J = X^\top \bar Q X + \tfrac{r_a}{9}U^\top U + \tfrac{r_j}{9}(DU - a_{\text{prev}}e_1)^\top(DU - a_{\text{prev}}e_1)$，
    $D$ 是差分矩阵（$(DU)_k = a_k - a_{k-1}$），$e_1 = [1, 0, \dots, 0]^\top$（第一步的 jerk 要和上一步实际的 $a_{\text{prev}}$ 比）。
    $\bar Q = \mathrm{diag}(q_e/100,\ q_v/25,\ q_e/100,\ q_v/25,\ \dots)$ 是把每步的 $q_e(e/10)^2 + q_v(\Delta v/5)^2$ 叠起来写成的对角矩阵，
    $\tfrac{1}{9}$ 同理来自 $(a/3)^2$ 的缩放。$(q_e, q_v, r_a, r_j)$ 就是 MPC 的四个代价权重。

    (e) 令 $\partial J/\partial U = 0$，得 $HU^* = -g$，其中 $H = S_u^\top\bar QS_u + \tfrac{r_a}{9}I + \tfrac{r_j}{9}D^\top D$、
    $g = S_u^\top\bar QS_xx_0 - \tfrac{r_j}{9}D^\top e_1a_{\text{prev}}$。只执行 $a_0$，再限幅到 $[-5, 2]$——这是一个**线性反馈** $a_0 = K_x[e,\Delta v]^\top + K_a a_{\text{prev}}$。

    这里故意用一个"舒适型"MPC 当底座：权重 $(q_e, q_v, r_a, r_j) = (0.3, 0.1, 0.5, 2.0)$，重罚加速度和 jerk。它开起来平顺，
    但前车急刹时反应偏软：名义条件下评估回报 @mpc_ret@、碰撞率 @mpc_col@；制动效能打七折时碰撞率升到 @mpc_brk_col@。
    如果把权重改成和奖励一致的 $(1, 0.5, 0.1, 0.1)$，回报 @mpc2_ret@、不撞车——"按真实目标调好的 MPC"作为参照。
    """),
    T(r"""
    ### 第 8 步：三种 RL 动作接口

    同一个 SAC 算法、同一个 4 维观测（间距、车速、相对速度、上一步加速度），只换"RL 的输出怎么变成加速度"（$u\in[-1,1]$ 是 SAC 的输出）：

    | 接口 | 加速度 | RL 学的是 |
    |---|---|---|
    | 纯 RL | $a = -1.5 + 3.5u$ | 完整的控制律 |
    | 残差 RL | $a = a_{\text{MPC}}(s) + \beta u$，$\beta = 1$ m/s² | 对 MPC 的修正量 |
    | RL 调 MPC 权重 | $q_e \leftarrow q_e\cdot10^{u_0}$，$r_a, r_j \leftarrow r_a, r_j\cdot10^{u_1}$，$a = a_{\text{MPC}}(s;\,q,r)$ | 每个时刻 MPC 该多"紧"、多"柔" |

    **为什么残差 RL 起点高？** 训练初期 SAC 的输出 $u$ 在零附近，残差 RL 的动作就是"MPC + 小扰动"，开得和 MPC 差不多；
    纯 RL 的 $u \approx 0$ 却对应 $a = -1.5 + 3.5\times 0 = -1.5$ m/s²——一直轻踩刹车，越落越远，间距误差涨到几百米。
    第一次评估（第 1000 步，网络还没更新过；@neval_sac@ 个固定场景）纯 RL 的回报是 @pure_first@，残差 RL 是 @res_first@——
    和同一批场景上舒适型 MPC 自己的成绩（@mpc_ref5@）几乎一样。
    同一个"什么都没学"的网络，接口不同，起点就差了三个数量级。

    **为什么 RL 调权重更安全？** 不管 RL 输出什么，执行的都是一个 MPC 的解——它最多选到一组"不太好的权重"，不会给出 MPC 结构之外的离谱动作。
    代价是表达能力受限：它只能在 MPC 的解族里挑。easyRL 的调研文档把这类思路归为"RL 调 MPC 超参"（范式 C），
    还有一个更保守的变体：让 RL 从几组离线调好的权重里**离散地选**（RL-WMPC），未训练时也安全。
    """),
    pp.Callout("warn", "注意：残差加在 MPC 之后，会破坏 MPC 的约束",
               "$a_{\\text{MPC}} + \\beta u$ 可能超出 MPC 保证的范围。本课用 $\\beta=1$ m/s² 和最终限幅兜底；"
               "工程上更稳妥的做法是把残差加在 MPC 的**参考**或**代价**上（让 MPC 自己处理约束），或者让残差再过一遍安全滤波。"),
    T(r"""
    ### 第 9 步：仿真和实车的差别——执行器与域随机化

    MPC 的模型、RL 的训练环境都假设"指令加速度 = 实际加速度"。实车不是这样：

    - **执行器滞后**：发动机/制动系统的响应近似一阶惯性 $\tau\dot a = a_{\text{cmd}} - a$，离散化为 $a_{k+1} = a_k + \frac{\Delta t}{\tau + \Delta t}(a_{\text{cmd}} - a_k)$；
    - **制动效能**：湿滑路面、刹车片磨损、载重变化，实际减速度只有指令的 70%；
    - **交通更激进**：前车急刹的概率从 0.1 升到 0.3。

    本课用这三种"实车"测试所有方法（第 5 节交互 3 的下拉框）。应对方法之一是**域随机化**（domain randomization）：
    训练时每个回合随机抽一组环境参数 $\xi$，优化的是平均表现

    $$
    \max_\pi\ \mathbb{E}_{\xi\sim p(\xi)}\bigl[J(\pi;\ \xi)\bigr], \tag{7}
    $$

    让策略不依赖于某一组特定参数。换道实验里我们对车流密度（8～18 辆）和车速区间做了随机化，再把策略放进 highway-env 看效果。
    """),
)

# ===========================================================================
# 4 算法与实现
# ===========================================================================
page.section(
    "algorithm",
    pp.Pseudo(
        """
        输入：奖励权重 w，安全层阈值 τ（可关），训练步数 N
        ── 换道（DQN）──
        env ← DrivingLaneEnv(w)
        Q ← DQN 在 env 上训练 N 步（ε-greedy 探索，经验回放，目标网络，均方误差损失）
        评估（固定 30 个场景）：
            for 每一步:
                ranked ← 按 Q(s,·) 从大到小排序的动作
                if 安全层开启: a ← ranked 里第一个满足 TTC ≥ τ 且间距 ≥ 2 m 的动作（都不满足就选风险最小的）
                else:          a ← ranked[0]
                执行 a，记录碰撞、车速、jerk、换道
        ── 跟车（SAC + MPC）──
        for 接口 in {纯 RL, 残差 RL, RL 调权重}:
            env ← HybridCarEnv(接口)          # 动作 u ∈ [−1,1] → 加速度
            π ← SAC 在 env 上训练（奖励 ×10，代价截断）
            在 4 种"实车"条件下评估 π，与 ACC、两种 MPC 对比
        """,
        title="本课的完整实验流程",
    ),
    "### 1. 多目标奖励（式 (1)）",
    pp.CodeFile("rlcourse/algos/driving.py", snippet="reward", collapsed=False),
    "### 2. 环境的一步：马尔可夫的元动作",
    pp.CodeFile("rlcourse/algos/driving.py", snippet="env-step",
                caption="纵向动作以当前车速为基准；其他车的跟驰与 LaneChangeEnv 相同（_move_traffic）。"),
    "### 3. 规则司机（对照基线）",
    pp.CodeFile("rlcourse/algos/driving.py", snippet="rule",
                caption="IDM/MOBIL 的极简版：前方受阻且旁边车道更空、后车不会撞上来时换道，否则按安全间距跟车。"),
    "### 4. TTC 安全层（式 (3)、(4)）",
    pp.CodeFile("rlcourse/algos/driving.py", snippet="shield", collapsed=False),
    "### 5. 评估：任务指标",
    pp.CodeFile("rlcourse/algos/driving.py", snippet="evaluate"),
    "### 6. 跟车 MPC（式 (6) 与第 7 步的解析解）",
    pp.CodeFile("rlcourse/algos/driving.py", snippet="mpc", collapsed=False),
    "### 7. 三种 RL 动作接口与执行器模型（第 8、9 步）",
    pp.CodeFile("rlcourse/algos/driving.py", snippet="hybrid-env", collapsed=False),
    "### 8. 理论小工具（式 (2)、(5)）",
    pp.CodeFile("rlcourse/algos/driving.py", snippet="theory"),
    pp.Callout("prod", "实现细节：两个踩过的坑",
               T("① **Huber 损失会把碰撞惩罚\"截断\"**。第 08 课的 DQN 提供 Huber 损失选项（不少 DQN 实现默认用它；误差超过 κ = 1 后梯度恒为 ±1）。"
                 "碰撞的 TD 误差是几十，用 Huber 时罚 50 和罚 100 产生**完全相同**的梯度，碰撞信号被大大削弱。"
                 "本课改用均方误差：同样的奖励，最后 3 次评估的平均碰撞率 MSE @mse_c@、Huber @hub_c@（见第 6 节）。\n\n"
                 "② **SAC 的奖励尺度**。跟车每步奖励只有 −0.05 量级，熵奖励 α·H 会压过它，策略几乎只追求随机性。"
                 "本课训练时把奖励 ×10 再存进回放；同时把每步代价截断在 5 以内（纯 RL 早期间距误差几百米，单步代价上百、一个回合代价上万，会把评论家的数值搞崩），碰撞惩罚不截断。")),
)

# ===========================================================================
# 5 交互仿真
# ===========================================================================
page.section(
    "simulation",
    T("""
    ### 交互 1：奖励方案 × 安全层 → 行为与指标

    选一个奖励方案和安全层阈值：上面是评估场景 #1 的鸟瞰回放（点\"播放\"看自车怎么开，上方文字是它选的动作，红字表示被安全层改写），
    中间是同一场景的车速曲线，下面是训练过程中贪心策略的碰撞率和车速（与安全层无关）。指标栏是 3 个 seed、各 @neval@ 个场景的平均（括号里是 seed 间范围）。
    """),
    pp.Figure(F.fig_reward_grid(), wide=True,
              caption="换道 DQN：每个奖励方案训练 3 个 seed；学习曲线为均值（线）与最小～最大（带），每 1500 步用 10 个固定场景评估一次。"),
    try_it("先选 ④（负向奖励、不罚碰撞），安全层关：碰撞率 @c4@，鸟瞰图里自车很快就主动去撞车。再选 ⑤（加上碰撞 50）：碰撞率降到 @c5@。"
           "然后选 ② 碰撞罚太轻，把安全层阈值从\"关\"改成 3 s：碰撞率 @c2@ → @c2s@，车速只从 @v2@ 降到 @v2s@ m/s，"
           "安全层改写了 @ov2@ 的动作。最后选 ⑥ 奖励换道，看指标栏：每分钟换道 @lc6@ 次（3 个 seed 分别是 @lc6_seeds@），基准 ① 只有 @lc1@ 次。"
           "注意场景 #1 的回放里 ⑥ 恰好只换了 @lc6_ep1@ 次道（① 反而换了 @lc1_ep1@ 次）——单个回放只是一个样本，结论要看多场景、多 seed 的统计量。"),
    T("""
    ### 交互 2：安全层阈值怎么选

    把 6 个代表性策略在不同 TTC 阈值下的碰撞率和车速画在一起（3 个 seed 平均，竖线 = 范围）：
    """),
    pp.Figure(F.fig_ttc_sweep(), wide=True,
              caption=T("对开得最快的 ③、④，阈值 1 s 明显不够（碰撞率 @c3s1@、@c4s1@；式 (5) 给出 30 m/s 追 18 m/s 时要 1.5 s），"
                      "2 s 时降到 @c3s2@、@c4s2@，3 s 以后基本压住；从 1 s 往上，阈值越大车速越低——安全层的代价是效率。"
                      "（④ 在安全层关闭时平均车速反而较低（@v4@ m/s），是因为它每个场景都早早撞车，平均车速只统计了撞车前起步加速的那一段。）")),
    try_it("对比 ② 在 1 s、2 s、4 s 下的碰撞率：@c2s1@、@c2s2@、@c2s4@；4 s 时车速 @v2s4@ m/s、安全层改写 @ov2s4@ 的动作。"
           "规则司机自己就不撞车，安全层几乎从不出手——好的安全层应该是\"平时没存在感\"的。"),
    T("""
    ### 交互 3：跟车——纯 RL vs 残差 RL vs RL 调权重 vs 规则

    选一个控制方法和一个\"实车\"条件：上面是评估场景 #1 的间距和实际加速度，下面是学习曲线（每 1000 步在 @neval_sac@ 个固定场景上评估；基线方法不需要训练，画成同一批场景上的一条水平线）。
    所有 RL 方法训练 @sac_steps@ 步（约等于开车 @sac_min@ 分钟），3 个 seed；评估在 @nevalcar@ 个固定前车剖面上。
    """),
    pp.Figure(F.fig_hybrid(), wide=True,
              caption="跟车 RL + MPC 混合。指标栏为 3 个 seed 的平均（括号里是范围）；基线方法是确定性的，只有一个结果。"),
    T("下表汇总所有方法在 4 种条件下的\"评估回报 / 碰撞率\"（越接近 0 越好；RL 为 3 个 seed 平均）："),
    car_table(),
    try_it("先看名义条件：舒适型 MPC 回报 @mpc_ret@，残差 RL @res_ret@、RL 调权重 @w_ret@、纯 RL @pure_ret@。"
           "再看训练中碰撞次数：纯 RL @pure_tc@ 次、残差 RL @res_tc@ 次、RL 调权重 @w_tc@ 次——\"在路上学\"的代价差别很大。"
           "然后把条件换成\"制动效能只有 70%\"：舒适型 MPC 碰撞率 @mpc_brk_col@，残差 RL @res_brk_col@、RL 调权重 @w_brk_col@。"
           "最后别忘了看两条参照线：按奖励调好的 MPC 回报 @mpc2_ret@、经典 ACC @acc_ret@，**都比三种 RL 好**。"
           "RL 在这里的价值是把一个\"调歪了\"的底座修好，而不是打败一个调好的经典控制器。"),
    T("""
    \"RL 调 MPC 权重\"学到了什么？下图是它（seed 0）在评估场景 #1 上每一步选的权重倍率，右边是同一时刻的相对速度和间距误差：
    """),
    pp.Figure(F.fig_weights_trace(), wide=True,
              caption="RL 输出的是可解释的量：什么时候把跟踪权重调高（跟紧）、什么时候把平顺权重调高（开柔）。"),
)

# ===========================================================================
# 6 调参与失效模式
# ===========================================================================
page.section(
    "tuning",
    T("""
    ### 奖励权重：一次只动一个

    | 现象 | 原因 | 对策 |
    |---|---|---|
    | 回报涨了，碰撞率也高（② @c2@） | 碰撞罚相对速度奖励太轻，\"赌一把\"的期望回报更高 | 按式 (2) 估算存活价值，让 $w_c$ 明显大于它；或把碰撞改为\"乘性\"惩罚 |
    | 主动撞车（④ @c4@） | 负的每步奖励 + 终止 = 奖励\"提前结束\" | 用正向奖励，或碰撞罚 > 存活价值的绝对值；终止状态不要有\"免罚\"的漏洞 |
    | 来回换道（⑥ @lc6@ 次/分钟） | 奖励里有可以刷的正项 | 奖励只给结果（车速、进度），不给\"手段\"（换道） |
    | 不敢换道、跟着慢车（⑦ 换道 @lc7@ 次/分钟、车速 @v7@） | 换道罚太重 | 换道罚小于\"换道后多得的速度奖励\" |
    | 加减速很冲（① jerk @j1@ m/s³） | 奖励里没有舒适项 | 加 jerk 惩罚（⑧ 降到 @j8@），或者让底层控制器负责平顺 |
    """),
    pp.Callout("prod", "工程经验：把舒适项做成\"乘性\"",
               "easyRL 的 RL+MPC 调研文档引用了 CaRL（CoRL 2025）的经验：几十项加性奖励叠在一起时，PPO 在大批量训练下很容易失败；"
               "更稳的做法是以**路线完成度**为主奖励，严重违规直接终止，舒适类的软违规以 (0,1) 之间的系数**乘**在主奖励上。"
               "这样每一项的作用都有上限，不会出现\"刷某一项分\"的捷径。"),
    T("""
    ### 损失函数也会\"吃掉\"奖励设计

    同一套基准奖励（碰撞 50），把 DQN 的损失从均方误差换成 Huber：
    """),
    pp.Figure(F.fig_huber(), caption=T("Huber 损失下碰撞的大误差梯度被截成 ±1，碰撞率下降得慢得多（最后 3 次评估平均：MSE @mse_c@，Huber @hub_c@）。"
                                       "测试 test_huber_caps_collision_gradient_but_mse_does_not 验证了罚 50 和罚 100 的 Huber 梯度完全相同。")),
    T("""
    ### 安全层与混合控制的失效模式

    - **阈值太小**：低于式 (5) 的 $\\tau_{\\min}$，安全层放行的动作已经来不及刹车（1 s 时 ④ 的碰撞率仍有 @c4s1@）。
    - **阈值太大**：几乎所有换道都被拒绝，车速下降，乘客觉得\"车很怂\"；还可能在拥堵里一直减速，被后车追尾（本环境的后车会礼让，现实不一定）。
    - **安全层的模型错了**：它假设别人匀速。highway-env 里的车会换道加塞，这时安全层就可能漏判（本课样本里没有出现，但不能指望它）。
    - **残差太大**：$\\beta$ 越大，残差 RL 越接近纯 RL，样本效率和训练安全性的优势就越小；还会把 MPC 推出约束。
    - **RL 调权重训练不稳**：权重是对数尺度、对行为影响很非线性，学习曲线在 @w_dip_step@ 步左右有一次大幅下跌（3 个 seed 平均跌到 @w_dip@，选到了极端权重），之后才稳定。可以缩小权重范围，或改成在几组离线调好的权重里离散选择（RL-WMPC）。
    - **残差 RL 中途变差**：学习曲线在 @res_dip_step@ 步左右跌到 @res_dip@，远低于它的底座 MPC 在同一批场景上的 @mpc_ref5@——评论家还不准时，学出来的修正量反而有害。
      "起点高"不等于"一直高"；实车上要配合安全层，或者先在仿真里把残差训好再上车。
    - **纯 RL 训练中的碰撞**：@pure_tc@ 次（3 个 seed 平均，范围 @pure_tcr@）——在实车上这是不可接受的，所以纯 RL 只能在仿真里训练。
    """),
    pp.Callout("warn", "注意：别只看一个 seed",
               T("② 碰撞罚太轻的碰撞率在 3 个 seed 之间是 @c2r@，基准 ① 是 @c1r@。RL 的结论一定要看多个 seed 的范围，"
                 "量产评估里通常还要看最差的那个 seed / 最差的那批场景。")),
)

# ===========================================================================
# 7 工程实践
# ===========================================================================
page.section(
    "production",
    T("""
    ### 仿真到实车的鸿沟：先在\"另一个仿真器\"上试试

    我们没有实车，但可以做一个小型的\"sim-to-sim\"实验：把在本课轻量环境里训练好的策略，**原封不动**放进 highway-env
    （同样 3 车道、0.5 s 决策、元动作、观测换算成同样的 16 个数）。两个环境的差别正是实车鸿沟的缩影：
    highway-env 的车用 IDM 跟驰、会用 MOBIL **主动换道加塞**；自车换道要花一两秒横移，不是瞬移；加减速由底层控制器跟踪目标车速，有过渡过程。
    """),
    pp.Figure(F.fig_highway(), wide=True,
              caption=T("同一批策略在两个环境里的碰撞率与车速（DQN 为 3 个 seed，highway-env 每个 seed @nhw1@ 个场景；竖线为 seed 间范围）。")),
    hw_table(),
    T("""
    - 结果和直觉不完全一样：基准 DQN 在 highway-env 里碰撞率 @hw2_c@（轻量环境里 @lt2_c@），规则司机 @hw0_c@。
      highway-env 的 IDM 车会对自车减速礼让，在这一点上反而比我们的轻量环境"温和"；但 DQN 的 jerk 均方根从 @j1@ 升到 @hw_j2@ m/s³——
      底层速度控制器的过渡过程和训练环境不同，策略频繁按加速/减速，乘坐体验变差。**鸿沟不一定表现为碰撞，也可能表现为舒适性、效率这些"软"指标。**
    - 域随机化（车流密度 8～18 辆、车速区间随机）训练的 DQN 在 highway-env 里碰撞率 @hw4_c@（seed 间 @hw4_cr@），在轻量环境里也有 @lt4_c@，都比不随机化的差。
      这说明域随机化**不是免费午餐**：训练预算不变时，要覆盖的情况多了，每种情况都学得更粗；随机化的范围选得不对（比如比目标环境更挤）还会学到不合适的行为。
      工程上通常要配合更长的训练、课程式地逐步扩大随机化范围（easyRL 的 `applications/sim_to_real` 就是这样做的）。
    - 加安全层后，DQN 与域随机化 DQN 在 highway-env 的碰撞率分别是 @hw3_c@、@hw5_c@。安全层基于物理（TTC），不依赖训练分布，所以换了环境依然有用；
      不过这里每个策略只测了 @nhw@ 个场景，样本不大，而它的匀速假设遇到加塞一样可能漏判。
    - 这就是工业界的标准答案：**学习模块负责\"开得好\"，经典的、可验证的模块负责\"不出事\"。**
    """),
    T("""
    ### 域随机化与 sim-to-real 的常用手段

    | 手段 | 做法 | 本课 / easyRL 里的对应 |
    |---|---|---|
    | 域随机化 | 训练时随机化动力学（质量、摩擦、执行器滞后）、交通（密度、车速、激进程度）、传感器噪声 | 换道：车流随机化；跟车：执行器/制动/急刹三种\"实车\"条件 |
    | 系统辨识 | 先测出实车参数，让仿真更像实车 | classic-pnc 第 28 课 |
    | 教师-学生蒸馏 | 仿真里用特权信息训练教师，再蒸馏成只看实车可得观测的学生（RMA 在线估计环境隐变量） | easyRL `applications/sim_to_real`：课程式域随机化 + 教师-学生 + RMA |
    | 残差 / 混合 | 经典控制器保底，RL 只学修正 | 本课交互 3 |
    | 安全层 | 部署时用可验证的规则过滤 | 本课交互 1、2；classic-pnc 第 41 课 |
    | 影子模式 | 策略在车上\"只算不执行\"，和人类/现有系统对比 | — |
    """),
    pp.Callout("prod", "easyRL 仓库里已有的相关实验",
               "- `applications/rl_mpc_demo`：highway-env 上 PPO 输出离散决策（加速、减速、换道）→ 映射成参考车速/横向位置 → "
               "CasADi 纵向/横向 MPC 跟踪。这是调研里的范式 F（RL 决策 + MPC 跟踪），与本课换道部分\"元动作 + 底层控制\"同构。\n"
               "- `docs/design/rl-mpc-demo/survey_mpc_rl_finetune.md`：把 RL 与 MPC 的结合分成 A 残差 RL、B MPC 作为 RL 策略（mpcrl）、"
               "C RL 调 MPC 超参、D 可微 MPC、E 学习终端代价、F RL 决策 MPC 跟踪六类。核心设计思想：**MPC 保证硬约束（相对其预测模型、可行时），"
               "RL 在其上做舒适/节能的软优化；只有当 RL 的输出经过 MPC（作为参数、参考或终端代价）或安全滤波时，硬约束才保得住**——"
               "本课的残差 RL 直接加在 MPC 输出之后，就不满足这一条。推荐路径：先加舒适奖励（乘性），再做\"参考上的残差\"，再做 RL 调权重（先离散选预调好的权重组）。\n"
               "- `applications/reward_shaping`：稀疏/稠密/势函数塑形/多目标奖励对比，以及 highway 上\"换道刷分\"\"停车不动\"等奖励黑客与修复。\n"
               "- `applications/sim_to_real`：课程式域随机化 + 教师-学生 + RMA 的完整流水线（MuJoCo 足式机器人）。"),
    T("""
    ### 为什么量产仍以经典 PnC 为主

    回顾整门课程，可以把原因归结为五点（与 classic-pnc 第 49 课的结论一致）：

    1. **可验证性**：MPC 的约束、TTC 规则可以逐条审查、形式化验证、写进功能安全文档（ISO 26262 / SOTIF）；一个 Q 网络很难说清它在没见过的场景里会做什么。
    2. **样本效率与训练安全**：本课的换道 DQN 需要约 @drive_h@ 小时的驾驶数据、训练中撞车上百次；实车上不可能这样学。
    3. **长尾与分布偏移**：交互 3 和 highway-env 实验都表明，训练分布之外的表现没有保证；而经典方法的失效模式更可预测。
    4. **可调试、可解释**：规则和 MPC 出了问题能定位到某一项权重、某一条规则；RL 出了问题往往只能\"再训一次\"。
    5. **奖励难写**：本课 8 种奖励里有 4 种（②③④⑥）出现了明显的钻空子行为。真实驾驶的目标（安全、法规、礼让、舒适、效率）远比这复杂。

    RL 在自动驾驶里真正落地的位置往往是：**仿真里的参数整定与场景生成**（对抗测试找长尾）、**在经典框架内的残差或调参**、
    **决策层在大量仿真上的后训练**（如 RAD、CaRL 等研究，配合模仿学习正则与安全层），以及作为**评估工具**。
    完整的经典 PnC 闭环（感知 → 预测 → 决策 → 规划 → 控制 → 安全兜底）见 classic-pnc 第 42 课；IDM/MOBIL 见第 39 课；TTC 与博弈见第 41 课。
    """),
)

# ===========================================================================
# 8 练习与延伸阅读
# ===========================================================================
page.section(
    "exercises",
    T("""
    ### 本课小结

    1. 把驾驶任务变成 RL 问题时，**观测和动作的设计**决定了问题是否可学：本课把元动作改成以当前车速为基准，DQN 才学会减速。
    2. 奖励是代理目标，RL 会钻它的空子。每步奖励的正负号决定\"活着\"值不值钱（式 (2)）：负向奖励 + 碰撞罚太轻 → 主动撞车（④ @c4@）；奖励换道 → 来回换道（⑥ @lc6@ 次/分钟）。
    3. 评估用任务指标（碰撞率、车速、jerk、换道频率），多 seed 看范围，不能只看回报。
    4. TTC 安全层用一个可验证的规则兜底，阈值要按式 (5) 和制动能力匹配；它在新环境里依然有用，但也受自身预测模型的限制。
    5. RL + MPC：同样 @sac_steps@ 步，三种接口里 RL 调 MPC 权重回报最好（@w_ret@）、训练中撞车最少、输出可解释，但只能在 MPC 的解族里挑；
       残差 RL 起点高、训练中撞车少（@res_tc@ 次），但中途会先变差；纯 RL 训练中撞车 @pure_tc@ 次、回报最差（@pure_ret@）。
       但它们都没有超过按真实目标调好的 MPC（@mpc2_ret@）。量产中经典 PnC 负责\"不出事\"，学习方法负责\"开得更好\"。
    """),
    """
    ### 练习一：确认理解

    **1.** $\\gamma = 0.95$、剩余 80 步、每步奖励 $\\bar r = -0.2$。碰撞惩罚至少要多大，智能体才不会想主动撞车？如果把每步奖励整体加 1（变成 $+0.8$）呢？
    """,
    pp.Answer(T("$V_{\\text{survive}} = -0.2\\times\\frac{1-0.95^{80}}{0.05} \\approx -0.2\\times 19.7 = @vs02@$，撞车更划算的条件是 $-w_c > @vs02@$，所以碰撞惩罚至少要 $w_c > 3.9$。"
                "整体加 1 后 $\\bar r = 0.8 > 0$，存活价值为正（$0.8\\times19.7 \\approx @vs08@$），$w_c = 0$ 也不会主动撞车——但注意，整体平移奖励在有终止的问题里**会改变最优策略**。")),
    """
    **2.** 追近速度 8 m/s、制动减速度 4 m/s²、决策周期 0.5 s，TTC 阈值至少取多少？
    """,
    pp.Answer("$\\tau_{\\min} = 0.5 + 8/(2\\times4) = 1.5$ s。实际再留余量（传感器误差、对方也在加速），取 2～3 s。"),
    """
    **3.** 残差 RL 的修正幅度 $\\beta$ 取 0 和取 7 m/s²（覆盖整个加速度范围）时，它分别退化成什么？
    """,
    pp.Answer("$\\beta = 0$：纯 MPC（RL 什么也改不了）；$\\beta$ 覆盖整个范围：几乎等于纯 RL（只是多了一个\"MPC 偏置\"作为初始化），失去训练安全和样本效率的优势。"),
    """
    **4.** 为什么评估换道策略时要用固定的一组评估场景（固定种子），而不是每次随机抽？
    """,
    pp.Answer("不同策略在同一组场景上比较，差异才来自策略本身，而不是场景难度的随机波动（这是\"公共随机数\"方差缩减技巧）。"),
    """
    ### 练习二：动手实践

    **5.** 在 `experiments.py` 的 `PRESETS` 里加一个方案：\"负向奖励 + 碰撞 5\"，预测（用式 (2)）它会不会主动撞车，再训练验证。

    **6.** 把安全层改成**训练时也开启**（在 `train_lane_dqn` 里用 `shield_action` 改写执行的动作，回放里存实际执行的动作），
    对比 ② 碰撞罚太轻在\"训练时开 / 只在部署时开\"两种情况下的训练中碰撞次数和最终车速。

    **7.** 在 `HybridCarEnv` 里加第四种接口：残差加在 MPC 的**期望间距**上（RL 输出 $\\Delta d \\in [-5, 5]$ m，MPC 跟踪 $d_0 + hv + \\Delta d$）。
    它能保持 MPC 的限幅约束吗？和本课的残差 RL 比较制动效能 70% 时的碰撞率。

    **8.** 对跟车的纯 RL 做域随机化训练（`Plant(randomize=True)`），在 4 种条件下评估，看鲁棒性是否提高、名义条件下是否变差。

    **9.** 把 `rule_lane_policy` 的安全间距时距 `t_gap` 从 1.2 s 改成 0.6 s，在本课环境和 highway-env 上分别评估，体会\"规则也需要调参\"。

    ### 练习三：思考题

    **10.** 安全层保证的是\"预测模型下不撞车\"。如果其他车辆可能突然加塞，你会怎样修改式 (4)？（提示：classic-pnc 第 41 课的博弈 / 最坏情况假设、RSS 的责任敏感安全模型。）

    **11.** 本课的换道 DQN 没有明显胜过规则司机。在什么样的场景里，RL 相对规则的优势会变大？（提示：交互多、规则难写的场景，如匝道汇入、无保护左转、拥堵博弈。）

    **12.** \"RL 调 MPC 权重\"的输出是可解释的。如果你要把它上车，会设计哪些离线检查和在线监控？如果 RL 只能从 3 组离线调好的权重里选，会失去什么、得到什么？

    ### 延伸阅读

    - Sutton & Barto，*Reinforcement Learning: An Introduction*（第 2 版），第 17.4 节（奖励设计）。
    - Ng, Harada & Russell (1999), *Policy invariance under reward transformations: Theory and application to reward shaping*.
    - Amodei et al. (2016), *Concrete Problems in AI Safety*（奖励黑客、安全探索）；Krakovna et al., *Specification gaming examples in AI*。
    - Alshiekh et al. (2018), *Safe Reinforcement Learning via Shielding*；Shalev-Shwartz et al. (2017), *On a Formal Model of Safe and Scalable Self-driving Cars*（RSS）。
    - Silver et al. (2018), *Residual Policy Learning*；Johannink et al. (2019), *Residual Reinforcement Learning for Robot Control*。
    - Zarrouki et al. (2024), *Safe Reinforcement Learning for Automated Vehicles via Online Weights Adaptation of MPC*（RL-WMPC，arXiv 2402.02624）。
    - Tobin et al. (2017), *Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World*；Kumar et al. (2021), *RMA: Rapid Motor Adaptation*。
    - Kiran et al. (2021), *Deep Reinforcement Learning for Autonomous Driving: A Survey*。
    - Jaeger et al. (2025), *CaRL: Learning Scalable Planning Policies with Simple Rewards*；Gao et al. (2025), *RAD*。
    - Leurent, *highway-env* 文档（github.com/Farama-Foundation/HighwayEnv）。
    - easyRL 仓库：`docs/design/rl-mpc-demo/survey_mpc_rl_finetune.md`、`applications/rl_mpc_demo`、`applications/reward_shaping`、`applications/sim_to_real`。

    ### 课程结语

    从第 00 课的\"试错学习\"，到这里的\"奖励、安全层、混合控制\"，我们一直在同一个跟车/换道的世界里换方法。
    希望你带走的不只是算法，还有一种判断：**什么时候该用学习，什么时候该用模型和规则，以及怎样让两者互相兜底。**
    """,
)

if __name__ == "__main__":
    page.write()
    print(f"总用时 {time.time() - T0:.1f} s")
