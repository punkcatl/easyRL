"""15 基于模型的 RL：Dyna 与学习模型 + MPC → 生成 index.html。

运行：  make page LESSON=15_model_based
   或： env PYTHONPATH= ~/miniconda3/envs/rl-course/bin/python lessons/15_model_based/build_page.py
输出：  lessons/15_model_based/index.html

算法在 rlcourse/algos/model_based.py（表格 Dyna）、model_based_mpc.py（学模型 + CEM-MPC）、
model_based_sac.py（无模型对照 SAC）；实验与图在 figures.py。页面上的数字全部来自缓存的实验结果
（course/.cache/15_model_based/），正文用 @键@ 占位、T() 替换。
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
F.run_all()                                    # 先并行训练 / 读缓存（父进程不做 torch 训练）
print(f"[15] 训练/读缓存用时 {time.time() - T0:.1f} s")

FIG_MAZE = F.fig_dyna_maze()
FIG_CHANGE = F.fig_changing()
FIG_ERR = F.fig_model_error()
FIG_MPC = F.fig_mpc_grid()
FIG_H = F.fig_horizon_summary()
FIG_EFF = F.fig_sample_efficiency()
FIG_COST = F.fig_dyna_cost()
print(f"[15] 作图完成，累计 {time.time() - T0:.1f} s")

# ---------------------------------------------------------------------------
# 页面里用到的数字
# ---------------------------------------------------------------------------
DS = F.dyna_stats()
CS = F.change_stats()
MS = F.model_stats()
PS = F.physics_stats()
CV = F.curve_stats()
PH_OL = F.physics_open_loop()


def f0(x):
    return f"{x:.0f}"


def f1(x):
    return f"{x:.1f}"


def f2(x):
    return f"{x:.2f}"


def steps_txt(x):
    return "未达到" if x is None else f"{x:,}"


small, big = MS[(300, 1)], MS[(3000, 5)]
mid5, mid1 = MS[(1000, 5)], MS[(1000, 1)]
s300_5 = MS[(300, 5)]
blk, sct = "blocking", "shortcut"
alpha, gamma = 0.1, 0.95

V = {
    # Dyna 迷宫
    "nseeds": f"{len(F.DYNA_SEEDS)}", "neps": f"{F.DYNA_EPISODES}", "snap_at": f"{F.__dict__['M'].SNAP_AT}",
    "ep1_0": f0(DS[0]["ep1"]), "ep1_50": f0(DS[50]["ep1"]),
    "ep2_0": f0(DS[0]["ep2"]), "ep2_5": f0(DS[5]["ep2"]), "ep2_50": f0(DS[50]["ep2"]),
    "last_0": f1(DS[0]["last10"]), "last_50": f1(DS[50]["last10"]),
    "snap_0": f1(DS[0]["snap"]), "snap_5": f1(DS[5]["snap"]), "snap_50": f1(DS[50]["snap"]),
    "eto_0": f0(DS[0]["ep_to20"]), "eto_5": f0(DS[5]["ep_to20"]), "eto_50": f0(DS[50]["ep_to20"]),
    "rto_0": f"{DS[0]['real_to20']:,.0f}", "rto_5": f"{DS[5]['real_to20']:,.0f}",
    "rto_50": f"{DS[50]['real_to20']:,.0f}", "rto_10": f"{DS[10]['real_to20']:,.0f}",
    "uto_0": f"{DS[0]['upd_to20']:,.0f}", "uto_5": f"{DS[5]['upd_to20']:,.0f}",
    "uto_50": f"{DS[50]['upd_to20']:,.0f}",
    "real_ratio": f1(DS[0]["real_to20"] / DS[50]["real_to20"]),
    "upd_ratio": f1(DS[50]["upd_to20"] / DS[0]["upd_to20"]),
    # 数值例
    "q1": f"{alpha * 1:.2f}", "q2": f"{alpha * gamma * alpha:.4f}",
    "g13": f"{gamma ** 13:.3f}",
    # 环境变化
    "nch": f"{len(F.CHANGE_SEEDS)}",
    "blk_q_before": f0(CS[(blk, 0.0, 10)]["before"]), "blk_qp_before": f0(CS[(blk, 1e-3, 10)]["before"]),
    "blk_q_after": f0(CS[(blk, 0.0, 10)]["after"]), "blk_qp_after": f0(CS[(blk, 1e-3, 10)]["after"]),
    "blk_0_after": f0(CS[(blk, 0.0, 0)]["after"]),
    "sct_q_after": f0(CS[(sct, 0.0, 50)]["after"]), "sct_qp_after": f0(CS[(sct, 1e-3, 50)]["after"]),
    "sct_qp4_after": f0(CS[(sct, 1e-4, 50)]["after"]),
    "sct_q_before": f0(CS[(sct, 0.0, 50)]["before"]), "sct_qp_before": f0(CS[(sct, 1e-3, 50)]["before"]),
    "bonus1000": f"{1e-3 * np.sqrt(1000):.3f}",
    # 模型误差
    "err1_small": f"{small['err1']:.3f}", "err30_small": f2(small["err30"]),
    "err1_big": f"{big['err1']:.3f}", "err10_big": f2(big["err10"]), "err30_big": f2(big["err30"]),
    "err30_mid5": f2(mid5["err30"]), "spread30_mid5": f2(mid5["spread30"]),
    "spread30_big": f2(big["spread30"]), "spread30_s5": f2(s300_5["spread30"]), "err30_s5": f2(s300_5["err30"]),
    "phys30": f2(PH_OL[F.OL_K]), "phys10": f2(PH_OL[10]),
    "ood_small": f0(small["mse_ood"] / small["mse_in"]), "ood_big": f0(big["mse_ood"] / big["mse_in"]),
    "fit_time": f1(mid5["fit_time"]),
    # MPC 闭环（H = 5）
    "r_small1": f"{small[5]['return']:,.0f}", "r_small5": f1(s300_5[5]["return"]),
    "r_mid1": f1(mid1[5]["return"]), "r_mid5": f1(mid5[5]["return"]), "r_big5": f1(big[5]["return"]),
    "r_big1": f1(MS[(3000, 1)][5]["return"]),
    "opt_small1": f"{small[5]['opt']:+.1f}", "opt_small5": f"{s300_5[5]['opt']:+.2f}",
    "opt_big5": f"{big[5]['opt']:+.3f}",
    "r_phys5": f1(PS[5]["return"]), "r_acc": f1(PS["acc"]),
    "r_phys2": f1(PS[2]["return"]), "r_phys40": f1(PS[40]["return"]),
    "r_big5_h2": f1(big[2]["return"]), "r_big5_h10": f1(big[10]["return"]), "r_big5_h40": f1(big[40]["return"]),
    "r_mid5_h40": f1(mid5[40]["return"]),
    "ms_h5": f0(big[5]["ms"]), "ms_h40": f0(big[40]["ms"]), "ms_h5_k1": f0(mid1[5]["ms"]),
    "ms_phys5": f0(PS[5]["ms"]),
    # CEM vs RS
    "rs5": f1(PS[("rs", 5)]["return"]), "cem5": f1(PS[5]["return"]),
    "rs20": f1(PS[("rs", 20)]["return"]), "cem20": f1(PS[20]["return"]),
    # 样本效率
    "mb_total": f"{int(CV['mb_steps'][-1]):,}", "sc_total": f"{int(CV['sc_steps'][-1]):,}",
    "mb_first": f"{int(CV['mb_steps'][0]):,}",
    "mb_final": f1(CV["mb_final"]), "sc_final": f1(CV["sc_final"]), "sc_best": f1(CV["sc_best"]),
    "acc_ref": f1(CV["acc"]), "phys_ref": f1(CV["phys"]), "acc_lvl": f1(CV["acc"] * 1.2),
    "mb_reach": steps_txt(CV["mb_reach_acc"]), "sc_reach": steps_txt(CV["sc_reach_acc"]),
    "mb_ms": f0(CV["mb_ms"]), "mb_fit": f0(CV["mb_fit"]), "mb_H": f"{F.MBRL_CFG.planner.horizon}",
    "mb_iters": f"{F.MBRL_CFG.n_iters}", "mb_K": f"{F.MBRL_CFG.n_members}",
    "pop": f"{F.MBRL_CFG.planner.population}", "elite": f"{F.MBRL_CFG.planner.n_elite}",
    "cem_iters": f"{F.MBRL_CFG.planner.iters}",
    "sac_minutes": f0(CV["sc_steps"][-1] * 0.1 / 60), "mb_minutes": f1(CV["mb_steps"][-1] * 0.1 / 60),
    "mb_reach_min": f1(CV["mb_reach_acc"] * 0.1 / 60) if CV["mb_reach_acc"] else "—",
    "sc_last_best": f1(CV["sc_seed_last"].max()), "sc_last_worst": f1(CV["sc_seed_last"].min()),
    "sc_n_reach": f"{int((CV['sc_seed_last'] >= CV['acc'] * 1.2).sum())}",
    "sc_first": f"{CV['sc_eval'][:, 0].mean():,.0f}",
    # 模型利用（H = 10）
    "r_small1_h10": f"{small[10]['return']:,.0f}", "r_small5_h10": f1(s300_5[10]["return"]),
    "opt_small1_h10": f"{small[10]['opt']:+.2f}", "opt_small5_h10": f"{s300_5[10]['opt']:+.2f}",
    "cl_small1_h10": f0(small[10]["cl"]), "cl_small5_h10": f1(s300_5[10]["cl"]),
    "r_small1_h20": f"{small[20]['return']:,.0f}", "r_big1_h10": f1(MS[(3000, 1)][10]["return"]),
    "phys10r": f1(PS[10]["return"]),
    "sct10_q_before": f0(CS[(sct, 0.0, 10)]["before"]), "sct10_qp_before": f0(CS[(sct, 1e-3, 10)]["before"]),
}


def _found_shortcut(kappa, n=50):
    """捷径迷宫最后 1000 步里到终点的次数超过 1000 / 旧最短路径长度的 seed 数：只走旧路不可能这么快，说明用上了近路。"""
    c = F.change_job(sct, kappa, n)
    old = M_.TabularMaze(M_.SHORTCUT_BEFORE).shortest_path()
    return int(((c[:, -1] - c[:, -1001]) > 1000 / old).sum())


M_ = F.M


def _shortcut_found_without_goal_before(kappa=0.0, n=50):
    """发现近路的 seed 里，变化前一次也没到过终点的个数（正文用来说明 Dyna-Q 那唯一一个"发现"是怎么来的）。"""
    c = F.change_job(sct, kappa, n)
    old = M_.TabularMaze(M_.SHORTCUT_BEFORE).shortest_path()
    t_change = M_.MAZES[sct][2]
    found = (c[:, -1] - c[:, -1001]) > 1000 / old
    return int((found & (c[:, t_change - 1] == 0)).sum())


# 正文说 Dyna-Q 唯一"发现"近路的那个 seed 在变化前从没到过终点；实验结果变了就报错，提醒改正文
assert _found_shortcut(0.0) == 1 == _shortcut_found_without_goal_before(0.0), "捷径迷宫 Dyna-Q 的正文描述需要更新"
_ex = [F.model_job(300, 1, i)["mpc"] for i in range(len(F.MODEL_SEEDS))]
V.update({
    "sct_q_found": f"{_found_shortcut(0.0)}", "sct_qp_found": f"{_found_shortcut(1e-3)}",
    "sct_old": f"{M_.TabularMaze(M_.SHORTCUT_BEFORE).shortest_path()}",
    "g15": f"{gamma ** 15:.2f}", "bonus_loop": f"{1e-3 * np.sqrt(1000) / (1 - gamma):.2f}",
    # 模型利用案例的逐场景数字（300 条、K = 1）
    "ex10_r1": f"{_ex[0][10]['return']:,.0f}", "ex10_r2": f0(_ex[1][10]["return"]), "ex10_r3": f0(_ex[2][10]["return"]),
    "ex10_opt1": f"{_ex[0][10]['optimism']:+.1f}", "ex10_opt2": f"{_ex[1][10]['optimism']:+.2f}",
    "ex10_opt3": f"{_ex[2][10]['optimism']:+.2f}", "ex10_cl1": f0(_ex[0][10]["cl_ratio"]),
    "ex20_r1": f"{_ex[0][20]['return']:,.0f}", "ex20_opt1": f"{_ex[0][20]['optimism']:+.1f}",
    "ex20_cl1": f0(_ex[0][20]["cl_ratio"]),
    "sac_ratio": f0(CV["sc_steps"][-1] / CV["mb_reach_acc"]) if CV["mb_reach_acc"] else "—",
    "ex10_opt1_abs": f1(abs(_ex[0][10]["optimism"])),
})

# 第 3 节第 5 步：模型输出（状态增量）各维的尺度（1000 条日志，与交互实验同样的采集方式）
_logs = F.P.collect_logs(1000, seed=0)
_dy_sd = (_logs["next_obs"] - _logs["obs"]).std(axis=0)
V.update({"dy_gap": f"{_dy_sd[0]:.3f}", "dy_acc": f2(_dy_sd[3]), "dy_ratio": f"{_dy_sd[3] / _dy_sd[0]:.0f}"})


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
    "15_model_based",
    lead="前面所有算法都是\"无模型\"的：想知道一个动作好不好，只能在真实环境里试。"
         "这一课让智能体先学一个环境模型，再在模型里\"预演\"：Dyna 用模型造假想经验来加速 Q-learning，"
         "学模型 + MPC 则每一步都在模型里搜索最好的动作序列。我们会看到它省下了多少真实样本，"
         "也会看到模型一旦不准，规划器会怎样钻模型的空子，以及集成模型如何缓解。",
    prerequisites=[("05 时序差分：Q-learning", "05_td_learning"), ("08 DQN：神经网络拟合", "08_dqn"),
                   ("14 SAC", "14_sac"), "了解 MPC 的滚动时域思想（classic-pnc 第 17 课）"],
    roadmap_note="阶段 4「进阶与应用」的第一课。第 04–14 课学的都是\"直接从经验学价值或策略\"（第 03 课的 DP 则假设模型已知）；"
                 "这一课换一条路：先学\"世界怎么运转\"，再用它规划。第 16 课换成从固定数据集学，第 17 课把 RL 与 MPC 拼起来。",
    reading_minutes=60,
)

# ===========================================================================
# 1 地图定位
# ===========================================================================
page.section(
    "map",
    """
    **本课要回答的问题**：无模型 RL 为什么这么费样本？如果智能体学会了一个"环境模型"，它能拿这个模型做什么？
    规划得越多学得越快吗，代价是什么？用神经网络学出来的模型能不能直接拿来做 MPC，它和 PnC 里从物理推导出来的 MPC 模型有什么不同？
    模型不准的时候会出什么问题，怎么防？
    """,
    pp.Cards([
        ("学完这一课，你能", "- 说清\"模型\"指什么（$p(s',r\\mid s,a)$），区分**背景规划**（Dyna）和**决策时规划**（MPC）\n"
                          "- 写出 Dyna-Q，并解释规划步数 $n$ 为什么能让价值在迷宫里传播得更快、代价是什么\n"
                          "- 用 Dyna-Q+ 的探索奖励 $\\kappa\\sqrt{\\tau}$ 应对环境变化\n"
                          "- 用神经网络集成学动力学 $s'=s+f_\\theta(s,a)$，用随机打靶 / CEM 在模型里做 MPC\n"
                          "- 推导多步预测误差的累积上界，解释\"模型利用\"（model exploitation）和集成为什么能缓解它\n"
                          "- 对比\"从物理推导模型\"（classic-pnc 第 17–19 课）与\"从数据学模型\"的优劣"),
        ("本课代码", "- `rlcourse/algos/model_based.py`：Dyna 迷宫 / 阻塞迷宫 / 捷径迷宫、`DynaQ`（含 Dyna-Q+）、"
                   "`run_dyna_maze`、`run_changing_maze`\n"
                   "- `rlcourse/algos/model_based_mpc.py`：跟车奖励 `car_reward`、物理模型 `physics_step`、"
                   "集成模型 `EnsembleModel`、`plan_actions`（RS / CEM）、`MPCController`、PETS 式循环 `train_mbrl`\n"
                   "- `rlcourse/algos/model_based_sac.py`：无模型对照（精简 SAC）\n"
                   "- `lessons/15_model_based/figures.py`：全部实验与交互图\n"
                   "- `lessons/15_model_based/test_model_based.py`：15 组测试（规划收敛到 $Q^*$、奖励函数与环境逐步一致、"
                   "物理模型的开环误差恰为 ½a(kΔt)²、CEM 的解接近数值优化器求出的最优值……）"),
    ]),
    """
    阅读建议：第 2 节只讲直觉。第 3 节分两半：第 1～4 步是**表格 Dyna**（模型就是一张表），第 5～9 步是**连续状态下学模型 + MPC**。
    第 5 节有四张交互图，前两张对应前半，后两张对应后半，可以读完对应的推导就去拖。
    熟悉 MPC 的读者，第 3 节第 6 步和第 9 步会很亲切——差别只在"模型从哪里来"和"用什么优化器"。
    """,
)

# ===========================================================================
# 2 直觉
# ===========================================================================
page.section(
    "intuition",
    T("""
    ### 在脑子里先开一遍

    学开车时，教练让你练倒车入库。第一种学法：上车就倒，撞了桩就记住"刚才方向打晚了"，一次一次试，
    几十次之后终于能一把进。第二种学法：倒了几次以后，你心里已经有了一个"车会怎么动"的概念——方向盘打到底、后轮大概沿什么弧线走。
    于是在等待下一次上车的时候，你可以**在脑子里预演**：从这个位置开始、方向在这里打，车尾会到哪里？还没上车，就已经"练"了好几遍。

    第一种就是我们第 04–14 课学的**无模型**（model-free）RL：Q-learning、DQN、PPO、SAC 都只从真实经验里学。
    第二种是**基于模型**（model-based）的 RL：先学一个**环境模型**——"在状态 $s$ 做动作 $a$，会到哪个 $s'$、拿到多少奖励"——
    再用它在脑子里预演，这叫**规划**（planning）。

    为什么要费这个劲？因为真实样本很贵。第 5 节的实验里，学模型 + MPC 从零开始，只用 @mb_reach@ 个环境步（相当于真车开 @mb_reach_min@ 分钟）
    就接近了经典 ACC 的水平（代价只比 ACC 多不到 20%）；无模型的 SAC 用了 @sc_total@ 步（@sac_minutes@ 分钟，其间还要经历大量"乱开"），3 个 seed 里仍没有一个稳定达到这个水平。在仿真里步数便宜，
    在实车、在昂贵的高保真仿真里，样本效率就是生死线。

    ### 用模型的两种方式

    学到模型以后，有两种很不一样的用法：

    **背景规划（Dyna）**：模型当作"陪练"。每在真实世界走一步，就让模型再编出 $n$ 条假想经验，和真实经验一起喂给 Q-learning。
    决策时仍然是查 Q 表——快。就像在等待上车时反复回想、复盘。

    **决策时规划（MPC）**：每一步要做决定的时候，都在模型里把未来几秒"试开"几百遍，挑最好的那串动作，执行第一个，下一步再重来。
    这正是 PnC 里 MPC 的做法（见 classic-pnc 第 17 课），区别只是：经典 MPC 的模型是工程师用物理推导的，这里的模型是神经网络从数据里学的。
    """),
    pp.Callout("tip", "一句话直觉", "模型 = 一个能\"预演\"的环境副本。无模型 RL 每学一点都要真实试错；"
               "有了模型，就可以用**计算**换**样本**——前提是模型够准，而且知道自己哪里不准。"),
    pp.Cards([
        ("Dyna-Q：它在估计什么", "两样东西：① 动作价值 $Q(s,a)$（和 Q-learning 一样，目标是 $Q^*$）；"
                              "② 表格模型 $\\hat{M}(s,a) = (\\hat r, \\hat s')$，记住每个 $(s,a)$ 上次的结果。"),
        ("Dyna-Q：用什么目标更新", "真实经验和假想经验**用同一个** Q-learning 目标 $r + \\gamma\\max_{a'}Q(s',a')$；"
                                "假想经验里的 $(r, s')$ 来自模型。模型本身用\"记住看到的结果\"来更新。"),
        ("学模型 + MPC：它在估计什么", "动力学模型 $\\hat s' = s + f_\\theta(s,a)$（$K$ 个网络的集成）。"
                                   "**不估计价值，也不学策略**；奖励函数 $r(s,a,s')$ 假设已知。"),
        ("学模型 + MPC：用什么目标更新", "模型：监督学习，回归目标是真实的状态增量 $s'-s$（均方误差）。"
                                     "决策：每一步在模型里最大化未来 $H$ 步的预测回报 $\\sum_{k} r(\\hat s_k, a_k, \\hat s_{k+1})$。"),
    ]),
    pp.Callout("note", "和前面课程的对照",
               "Q-learning（第 05 课）、DQN（第 08 课）：从真实经验直接学 $Q$。"
               "SAC（第 14 课）：从真实经验直接学策略 + 软 $Q$。"
               "动态规划（第 03 课）：**模型已知**，用模型反复做贝尔曼备份——Dyna 可以看成"
               "\"一边学模型、一边在已学到的那部分模型上做异步动态规划\"。"),
)

# ===========================================================================
# 3 原理
# ===========================================================================
page.section(
    "theory",
    T(r"""
    ### 第 1 步：什么是"模型"

    在 MDP 里（第 02 课），环境由转移概率 $p(s', r \mid s, a)$ 完全描述。**模型**就是智能体对它的估计 $\hat p(s', r\mid s,a)$。
    模型有两种形态：

    - **分布模型**：给出所有可能结果及其概率，例如第 03 课的 `P[s][a] = [(p, s', r, done), ...]`。动态规划要的就是它。
    - **样本模型**：给一个 $(s,a)$，吐出**一个**可能的结果 $(r, s')$，像一个模拟器。

    本课的迷宫是确定性的，一个 $(s,a)$ 只有一个结果，所以"记住上次看到的 $(r,s')$"就是一个完美的样本模型；
    跟车问题的状态连续，模型就得用函数（神经网络）来拟合。

    ### 第 2 步：Dyna-Q——一份经验用 n+1 次

    Q-learning（第 05 课）每走一步，用这一步的 $(s,a,r,s')$ 更新一次：

    $$
    Q(s,a) \leftarrow Q(s,a) + \alpha\bigl[r + \gamma\max_{a'}Q(s',a') - Q(s,a)\bigr] \tag{1}
    $$

    Dyna-Q（Sutton 1990）在每一个真实步之后多做两件事：

    第 1 步，**模型学习**：把 $(s,a)\to(r,s')$ 记进表格模型 $\hat M$。

    第 2 步，**规划**：重复 $n$ 次——从"以前见过的 $(s,a)$"里随机挑一个，问模型 $(\hat r,\hat s') = \hat M(s,a)$，
    再用**同一个**式 (1) 更新 $Q(s,a)$。

    所以每个真实步一共做 $n+1$ 次 Q 更新，其中 $n$ 次用的是"回忆"出来的经验。$n=0$ 时 Dyna-Q 就是 Q-learning。

    ### 第 3 步：为什么规划能让学习变快

    看第 5 节的 Dyna 迷宫（Sutton & Barto 例 8.1）：6×9 的格子，到终点 G 奖励 $+1$，其余 0，$\gamma=0.95$，$\alpha=0.1$。
    Q 表一开始全是 0。

    第 1 步，第一个 episode 只能乱走，平均走了 @ep1_0@ 步才碰到 G。

    第 2 步，对 $n=0$ 的 Q-learning，整个第一个 episode 只有**最后一步**的 TD 目标不为 0：
    $Q(\text{G 下方}, \uparrow) \leftarrow 0 + 0.1\times(1-0) = @q1@$。其余格子的 $Q$ 仍然是 0。

    第 3 步，第二个 episode 里，只有当智能体**恰好又走到** G 下方那格的前一格，价值才能再往回传一格：
    $Q \leftarrow 0.1\times(0 + 0.95\times @q1@) = @q2@$。价值每个 episode 大约只往回传一格，离起点 14 步的路要传十几个 episode。

    第 4 步，有了规划：第一个 episode 结束时模型已经记住了沿途所有的 $(s,a)\to s'$。之后每走一步，规划都会随机重放这些转移；
    G 附近的价值在规划里被**一格一格地往回传**，不需要智能体真的再走过去。$n=50$ 时，第二个 episode 开始后不久，
    价值就已经铺满了大半张地图（第 5 节右图：第 2 个 episode 第 @snap_at@ 步时，$n=0$ 平均只有 @snap_0@ 格有价值，$n=50$ 有 @snap_50@ 格）。

    结果：第二个 episode 的平均步数从 $n=0$ 的 @ep2_0@ 降到 $n=5$ 的 @ep2_5@、$n=50$ 的 @ep2_50@（@nseeds@ 个 seed 平均）。
    """),
    pp.Callout("math", "数学小贴士：最短路径上的价值",
               T(r"终点奖励 1、其余奖励 0 时，最短路径为 $L$ 步的起点，最优价值是 $\gamma^{L-1}\times 1$（前 $L-1$ 步奖励 0，被折扣 $L-1$ 次）。"
                 r"Dyna 迷宫最短路径 $L=14$，所以 $\max_a Q^*(S,a) = 0.95^{13} = @g13@$。测试 `test_planning_converges_to_q_star_on_known_model` "
                 r"验证了：模型完整时，只靠规划就能收敛到这个值。")),
    T(r"""
    ### 第 4 步：规划不是免费的，模型也会过时

    **代价是计算。** 每个真实步要做 $n+1$ 次更新。第 6 节的统计：要学到"一个 episode ≤ 20 步"，$n=0$ 平均用了 @rto_0@ 个真实步、
    @uto_0@ 次 Q 更新；$n=50$ 只要 @rto_50@ 个真实步（少 @real_ratio@ 倍），但 Q 更新多达 @uto_50@ 次（多 @upd_ratio@ 倍）。
    规划是在用计算换样本：真实交互越贵（实车、昂贵仿真），这笔交易越划算。

    **模型会过时。** 如果环境变了（修路、封路），模型里记的还是旧结果。Dyna-Q 只会规划"去过的地方"，
    如果旧路被堵，它在真实世界撞墙、模型随之更新，问题会自己暴露；但如果**新出现了一条近路**，模型里根本没有，
    贪心策略也不会去试，它可能永远发现不了。

    Dyna-Q+（Sutton & Barto 第 8.3 节）在规划时给"很久没在真实世界试过"的 $(s,a)$ 加一点**探索奖励**：

    $$
    \hat r \;\leftarrow\; \hat r + \kappa\sqrt{\tau(s,a)} \tag{2}
    $$

    其中 $\tau(s,a)$ 是距上次真实尝试 $(s,a)$ 的步数，$\kappa$ 是一个小系数。很久没去的地方在规划里显得越来越"诱人"，
    智能体就会定期回去看看那里是不是变了。算一个数：$\kappa=10^{-3}$，一个动作 1000 步没试过，奖励加 $10^{-3}\sqrt{1000} = @bonus1000@$——
    比终点奖励 1 小得多。但别忘了：从没试过的动作，模型假设它"原地不动"，规划时这笔奖励可以一遍又一遍地领，
    价值会累积成 $@bonus1000@ \times (1 + 0.95 + 0.95^2 + \dots) = @bonus1000@ / (1-0.95) = @bonus_loop@$。
    对比一下：捷径迷宫变化前最短路径 @sct_old@ 步，起点的终点价值是 $0.95^{15} = @g15@$。两者同一个量级，
    所以这点奖励足以把智能体引过去看一眼。
    """),
    pp.Callout("warn", "注意：探索奖励只在规划里加",
               "式 (2) 只作用于模型生成的假想经验，真实奖励不变；也不是加在 Q 值上。"
               "$\\kappa$ 太大时，智能体会把大量时间花在\"回去看看\"上，变化前的表现会变差。"),
    T(r"""
    ### 第 5 步：连续状态——用神经网络学动力学

    回到跟车问题（第 08 课用过的 `CarFollowingEnv`，那时是离散动作版，这里用连续动作版）。状态 $s = [\text{gap}/50,\ v/30,\ \Delta v/10,\ a_{\text{prev}}/3]$ 是 4 个实数，
    动作 $a$ 是加速度（m/s²），每步 $\Delta t = 0.1$ s。表格记不下，我们用 MLP 拟合：

    $$
    \hat s_{t+1} = s_t + f_\theta(s_t, a_t) \tag{3}
    $$

    第 1 步，为什么预测**增量** $s'-s$ 而不是 $s'$ 本身：0.1 s 内车距、车速、相对速度变化很小，这几维 $s'\approx s$（最后一维 $a_{\text{prev}}'$ 就是这一步的动作 $a$，很好学）。直接预测 $s'$，网络要花大部分力气学"恒等映射"，
    小小的相对误差就会淹没真正的变化；预测增量，网络只需学"变了多少"。

    第 2 步，损失函数就是普通的回归（和第 08 课拟合 TD 目标一样，只是这里目标是**真实测到的**，不是自举出来的）：

    $$
    \mathcal{L}(\theta) = \frac{1}{N}\sum_{i=1}^{N}\bigl\|\,f_\theta(s_i,a_i) - (s'_i - s_i)\,\bigr\|^2 \tag{4}
    $$

    第 3 步，输入和输出都先按数据的均值和标准差归一化。各维增量的尺度差得很远：在 1000 条日志里，0.1 s 内车距那一维（gap/50）的增量标准差只有 @dy_gap@，
    上一步加速度那一维（$a_{\text{prev}}/3$，一步之内就能从 −5 跳到 +2 m/s²）却有 @dy_acc@，相差约 @dy_ratio@ 倍。不归一化的话，损失几乎全被加速度这一维主导，车距这一维学不准。

    这是一个**纯监督学习**问题：数据 $(s,a,s')$ 来自任何策略都可以（这和第 16 课的离线学习有关）。
    奖励函数 $r(s,a,s')$ 我们假设已知——跟车的代价是工程师自己设计的，没必要学（PETS、MPC 实践里通常也这么做）。
    测试 `test_car_reward_matches_env` 检查了它和环境逐步一致。

    ### 第 6 步：在模型里做 MPC

    有了模型，每一步就可以解一个有限时域的优化问题（和 classic-pnc 第 17 课的 MPC 一模一样，只是模型换成了 $f_\theta$）：

    $$
    \max_{a_0,\dots,a_{H-1}}\ \sum_{k=0}^{H-1} r(\hat s_k, a_k, \hat s_{k+1}),\qquad
    \hat s_0 = s_t,\ \ \hat s_{k+1} = \hat s_k + f_\theta(\hat s_k, a_k),\ \ a_k\in[a_{\min},a_{\max}] \tag{5}
    $$

    只执行 $a_0$，下一步拿到新的观测再重新解——**滚动时域**（receding horizon）。神经网络模型是非线性的，式 (5) 不再是 QP，
    最简单的解法是**采样**：

    - **随机打靶**（random shooting，RS）：均匀随机撒 $N$ 条动作序列，在模型里各推演 $H$ 步，挑总奖励最大的那条。
    - **交叉熵方法**（cross-entropy method，CEM）：把"撒点"变聪明。

    CEM 的一轮迭代：

    第 1 步，从高斯分布 $\mathcal N(\mu, \operatorname{diag}\sigma^2)$ 采 $N$ 条序列（$\mu,\sigma\in\mathbb R^H$），裁到动作范围内。

    第 2 步，在模型里给每条序列打分 $J_i$（式 5 的目标）。

    第 3 步，取分数最高的 $N_e$ 条（**精英**，elite）。

    第 4 步，用精英重新拟合高斯：$\mu \leftarrow \frac{1}{N_e}\sum_{i\in E} a^{(i)}$，$\sigma^2 \leftarrow \frac{1}{N_e}\sum_{i\in E}(a^{(i)}-\mu)^2$。

    重复几轮，分布就会收缩到高分区域。本课用 $N=@pop@$、$N_e=@elite@$、迭代 @cem_iters@ 轮；下一步用"上次的 $\mu$ 左移一格"热启动。
    代码里第 4 步还做了一点平滑：新的 $\mu,\sigma$ = 0.9 × 精英的估计 + 0.1 × 旧值，防止分布一下子缩得太窄。
    """),
    pp.Callout("math", "数学小贴士：为什么第 4 步是\"均值和方差\"",
               r"第 4 步其实是在精英上做**最大似然估计**。对一维高斯，精英样本 $x_1,\dots,x_m$ 的对数似然是"
               r"$\ell(\mu,\sigma) = -\sum_i \frac{(x_i-\mu)^2}{2\sigma^2} - m\log\sigma + \text{常数}$。"
               r"对 $\mu$ 求导令其为 0：$\sum_i (x_i-\mu)/\sigma^2 = 0 \Rightarrow \mu = \frac1m\sum_i x_i$；"
               r"对 $\sigma$ 求导令其为 0：$\sum_i (x_i-\mu)^2/\sigma^3 - m/\sigma = 0 \Rightarrow \sigma^2 = \frac1m\sum_i(x_i-\mu)^2$。"
               r"CEM 的名字来自“最小化交叉熵”，和最大似然是同一件事。"),
    T(r"""
    ### 第 7 步：模型误差会累积

    模型总有误差。设一步预测误差最多是 $\epsilon$：$\|f_\theta(s,a) + s - s'_{\text{真}}\| \le \epsilon$；
    再设真实动力学对状态是 $L$-利普希茨的（两个状态差 $d$，走一步后最多差 $L d$）。
    用 $e_k = \|\hat s_k - s_k\|$ 表示开环推演 $k$ 步后的误差。

    第 1 步，第 $k+1$ 步的误差来自两部分：上一步已有的误差经过动力学"放大"，加上这一步新犯的错：

    $$
    e_{k+1} \le L\,e_k + \epsilon,\qquad e_0 = 0 \tag{6}
    $$

    第 2 步，把式 (6) 展开：$e_1\le\epsilon$，$e_2 \le L\epsilon+\epsilon$，$e_3 \le L^2\epsilon + L\epsilon + \epsilon$，……

    第 3 步，等比数列求和：

    $$
    e_k \le \epsilon\,(1 + L + \dots + L^{k-1}) = \epsilon\,\frac{L^k - 1}{L - 1}\quad (L\ne1),\qquad e_k \le k\epsilon\quad(L=1) \tag{7}
    $$

    **算一个数**：$\epsilon = 0.01$、$L = 1.05$、$k = 20$：$e_{20} \le 0.01\times(1.05^{20}-1)/0.05 = 0.01\times 33.1 = 0.33$，
    是一步误差的 33 倍。即使 $L=1$，误差也随 $k$ **线性**增长；跟车里车距是速度的积分，速度误差线性累积，车距误差还会增长得更快（测试 `test_physics_open_loop_error_is_quadratic_when_lead_accelerates` 显示：前车以 1 m/s² 加速而模型以为它匀速时，车距误差恰好是 $\tfrac12\cdot1\cdot(k\Delta t)^2$，按平方增长）。

    所以时域 $H$ 是一把双刃剑：太短，MPC 看不到后果（跟车时看不到 1 秒后的车距）；太长，后半段的预测已经不可信，
    优化器在为一个虚构的未来做决定。第 5 节的开环实验里，在 3000 条数据上训练的模型，一步车距误差只有 @err1_big@ m，
    1 s 后 @err10_big@ m，3 s 后 @err30_big@ m。

    ### 第 8 步：模型利用与集成模型

    更阴险的问题是**模型利用**（model exploitation）：优化器的工作就是找"模型认为回报最高"的动作序列。
    如果模型在某个没见过数据的区域**错误地乐观**，优化器一定会找到它、钻进去。第 5 节里，只用 300 条数据训练的单个模型、时域 $H=10$，
    MPC 在 3 次独立重复（3 个模型 seed，各自的日志与初始化都不同，第 i 个 seed 开第 i 个评估场景）上的平均回报是 @r_small1_h10@（ACC 基线是 @r_acc@）。这个平均值几乎全由场景 1（模型 seed 0）贡献：
    场景 1 的回报是 @ex10_r1@，另外两个场景正常（@ex10_r2@、@ex10_r3@）。在场景 1 里，规划器每一步都以为未来不错
    （"模型乐观度"每步 @ex10_opt1@，即每步把奖励高估约 @ex10_opt1_abs@；另两个场景只有 @ex10_opt2@、@ex10_opt3@），实际上车被前车甩开五十多米；
    闭环里实际走过的状态上，模型的一步均方误差是它在日志上的 @ex10_cl1@ 倍——规划器把车开进了模型从没见过的地方。

    两类不确定性要分开：

    - **偶然不确定性**（aleatoric）：环境本身的随机性，比如前车何时急刹。数据再多也消除不了。
    - **认知不确定性**（epistemic）：因为**没见过**而不知道。数据多了就会减少。模型利用钻的正是这个空子。

    **集成**（ensemble）是估计认知不确定性最简单的办法：训练 $K$ 个网络，初始化不同、各自用 bootstrap（有放回重采样）数据集。
    在数据多的地方它们会给出相近的预测，在没见过的地方各说各话。规划时每条候选动作序列让**每个成员各推演一条轨迹**，
    回报取平均：只有"所有成员都认为好"的序列才会被选中，某个成员的胡说八道被其他成员平均掉。
    同样 300 条数据、同样 $H=10$，换成 $K=5$ 的集成后，MPC 回报变成 @r_small5_h10@，乐观度 @opt_small5_h10@，闭环一步均方误差只有日志上的 @cl_small5_h10@ 倍。

    这就是 PETS（Chua et al. 2018，probabilistic ensembles with trajectory sampling）的核心思想。
    PETS 的每个成员还输出一个高斯分布来表示偶然不确定性；本课用确定性成员，概念相同、代码更短。

    MBPO（Janner et al. 2019）走的是 Dyna 路线：用集成模型从**真实状态出发**做很短的推演（1～5 步），把假想经验放进 SAC 的回放缓冲。
    推演短，式 (7) 的误差就小；起点是真实状态，就不会漂到模型没见过的地方。它是第 2 步 Dyna 思想在深度 RL 里的直接继承。

    ### 第 9 步：与经典 MPC 的关系

    式 (5) 和 classic-pnc 第 17 课（线性 MPC 跟车）、第 18 课（LTV MPC 横向）、第 19 课（非线性 MPC）的问题**形式完全相同**，
    不同的是模型从哪里来、用什么优化器：
    """),
    pp.Markdown(T("""
    | | 经典 MPC（classic-pnc 第 17–19 课） | 学模型 + 采样 MPC（本课） |
    |---|---|---|
    | 模型来源 | 物理推导（运动学 / 动力学方程）+ 参数辨识（classic-pnc 第 28 课） | 神经网络从 $(s,a,s')$ 数据回归 |
    | 模型结构 | 少量有物理意义的参数，可解释、可外推 | 黑箱，只在数据覆盖的区域可信 |
    | 典型优化器 | QP（线性模型）/ SQP、iLQR（非线性） | 随机打靶、CEM、MPPI（不需要梯度） |
    | 约束 | 硬约束，QP 直接处理 | 通常通过裁剪动作、在回报里加罚分处理 |
    | 每步耗时 | 毫秒级（QP 求解器高度优化） | 本课 Python 实现 @ms_h5@ ms（$H=5$）～@ms_h40@ ms（$H=40$） |
    | 适合 | 物理清楚的问题：跟车、车道保持 | 物理难建模的部分：轮胎极限、他车交互、复杂执行器 |
    """)),
    T(r"""
    本课的"物理模型 MPC"用的就是 classic-pnc 第 17 课（线性 MPC 跟车）的预测模型（自车 $v' = v + a\Delta t$，前车按匀速预测），只是优化器换成同一个 CEM，
    便于与学到的模型公平比较。它唯一的误差来源是"不知道前车会怎么加减速"——这一点学到的模型也不知道，因为前车的行为不取决于自车的动作，
    属于偶然不确定性。
    """),
    pp.Callout("key", "要点",
               "规划 = 用模型代替真实环境去\"试\"。规划越多越省样本，但花计算；模型越不准，规划越可能把你带沟里。"
               "实践中的三件法宝：**短时域**（误差来不及累积）、**集成**（知道自己不知道）、**从真实状态出发**（不漂到没见过的地方）。"),
)

# ===========================================================================
# 4 算法与实现
# ===========================================================================
page.section(
    "algorithm",
    """
    ### Dyna-Q

    先看伪代码。标 ★ 的两行用的是同一个 Q-learning 更新（式 1），区别只在经验来自真实环境还是模型。
    """,
    pp.Pseudo(
        """
        输入：步长 α，折扣 γ，探索率 ε，规划步数 n（Dyna-Q+ 另有 κ）
        Q(s, a) ← 0；模型 M ← 空
        repeat（每个真实时间步）:
            s ← 当前状态
            a ← ε-贪心(Q, s)
            执行 a，观察 r, s′
            Q(s, a) ← Q(s, a) + α [ r + γ max_a′ Q(s′, a′) − Q(s, a) ]       ★ 直接 RL
            M(s, a) ← (r, s′)                                                  模型学习
            repeat n 次:                                                       规划
                (s̃, ã) ← 随机挑一个见过的 (s, a)
                （Dyna-Q+：s̃ 从见过的状态里挑，ã 任选；没试过的动作，M 假设"原地不动、奖励 0"）
                (r̃, s̃′) ← M(s̃, ã)
                （Dyna-Q+：r̃ ← r̃ + κ √τ(s̃, ã)）
                Q(s̃, ã) ← Q(s̃, ã) + α [ r̃ + γ max_a′ Q(s̃′, a′) − Q(s̃, ã) ]   ★ 假想经验
        """,
        title="伪代码 1：Dyna-Q / Dyna-Q+（式 1、式 2）",
    ),
    """
    实现里 Q 表和模型都用 Python 的列表 / 字典存（迷宫只有 54 格，标量操作比 numpy 快）。
    `observe` 对应伪代码的循环体，`plan` 对应内层的 $n$ 次规划：
    """,
    pp.CodeFile("rlcourse/algos/model_based.py", snippet="dyna-q", collapsed=False,
                caption="Dyna-Q+ 分支按 Sutton & Barto 第 8.3 节脚注的做法：\"允许规划考虑从未试过的动作\"，"
                        "模型假设它原地不动、奖励 0；τ 从 0 开始计时。"),
    pp.CodeFile("rlcourse/algos/model_based.py", snippet="run-maze", caption="例 8.1 的实验循环：到终点后回到起点，记录每个 episode 的步数。"),
    pp.CodeFile("rlcourse/algos/model_based.py", snippet="run-changing", caption="例 8.2 / 8.3：在 t_change 时刻把迷宫换掉，记录累计奖励。"),
    T("""
    ### 学模型 + CEM-MPC（PETS 式循环）

    整体是一个"采数据 → 学模型 → 用模型采更好的数据"的循环。第一轮什么都不知道，只能随机开一个 episode；
    之后每一轮都用当前模型做 MPC 去开车（加一点探索噪声），新数据并入数据集，模型继续训练。
    """),
    pp.Pseudo(
        """
        输入：集成数 K，时域 H，CEM 参数 (N, N_e, 迭代轮数)，轮数 I
        D ← 随机策略开一个 episode 得到的 (s, a, s′)
        for i = 1 … I:
            用 D 训练 K 个模型 f_θ1 … f_θK（各自的 bootstrap 数据，损失式 4）
            for 每个真实时间步 t:                                         ← MPC（式 5）
                μ ← 上一步的解左移一格；σ ← σ0
                repeat 若干轮:                                             ← CEM
                    采 N 条序列 a(j) ~ N(μ, σ²)，裁剪到 [a_min, a_max]
                    J(j) ← (1/K) Σ_k Σ_h r(ŝ_h, a_h(j), ŝ_h+1)，ŝ 用第 k 个模型推演
                    E ← J 最大的 N_e 条；μ, σ ← E 的均值、标准差
                执行 μ 的第一个动作（+ 探索噪声），把 (s, a, s′) 加入 D
        """,
        title="伪代码 2：学模型 + CEM-MPC（式 3–5）",
    ),
    "**集成模型**：$K$ 个 MLP 的权重堆成 $(K,\\text{in},\\text{out})$ 的张量，一次批量矩阵乘就算完所有成员。"
    "训练用 PyTorch（式 4），规划时调用成千上万次，改用 numpy 推理（小矩阵的调用开销比 torch 小得多）。",
    pp.CodeFile("rlcourse/algos/model_based_mpc.py", snippet="ensemble", collapsed=False),
    "**在模型里打分**：每个成员各推演一条轨迹；碰撞后这条轨迹\"终止\"，与真实环境的 terminated 一致。奖励函数是已知的跟车代价：",
    pp.CodeFile("rlcourse/algos/model_based_mpc.py", snippet="reward"),
    pp.CodeFile("rlcourse/algos/model_based_mpc.py", snippet="rollout", collapsed=False),
    "**CEM 与随机打靶**：代码里的\"第 1～4 步\"对应第 3 节第 6 步。注意最后输出的是精英的**均值**序列，"
    "而不是打分最高的单条样本（单条样本里混着随机噪声，执行起来会抖）。",
    pp.CodeFile("rlcourse/algos/model_based_mpc.py", snippet="cem", collapsed=False),
    pp.CodeFile("rlcourse/algos/model_based_mpc.py", snippet="mpc", collapsed=False),
    "**物理模型**（经典 MPC 的写法，作对照）和 PETS 式循环：",
    pp.CodeFile("rlcourse/algos/model_based_mpc.py", snippet="physics"),
    pp.CodeFile("rlcourse/algos/model_based_mpc.py", snippet="mbrl"),
    pp.Code("""
        from rlcourse.algos.model_based_mpc import *
        model, logs = fit_model_on_logs(n_data=1000, n_members=5, seed=0)   # ACC+噪声的"车队日志"上训练
        ctrl = MPCController(model.predict, PlannerConfig(horizon=5), n_models=5)
        print(evaluate_policy(mpc_policy(ctrl), eval_seeds=(200,), horizon=200)["mean"])
        print(evaluate_policy(acc_policy(CarFollowingEnv()), eval_seeds=(200,), horizon=200)["mean"])
        """, title="自己跑一下：从日志学模型，再用它做 MPC"),
)

# ===========================================================================
# 5 交互仿真
# ===========================================================================
page.section(
    "simulation",
    T("""
    ### (a) Dyna 迷宫：规划步数 n

    复现 Sutton & Barto 图 8.2 / 8.3：$\\alpha=0.1$、$\\gamma=0.95$、$\\varepsilon=0.1$，@nseeds@ 个 seed，每个 seed 跑 @neps@ 个 episode。
    左图从第 2 个 episode 画起（第 1 个 episode 所有 $n$ 都要先乱走几百上千步：$n=0$ 平均 @ep1_0@ 步）。
    右图是第 2 个 episode 第 @snap_at@ 步时的 Q 表快照：只画 $\\max_a Q>0$ 的格子，颜色越深价值越高，箭头是贪心动作。
    """),
    pp.Figure(FIG_MAZE, wide=True,
              caption=T("Dyna 迷宫（S 起点，G 终点，最短 14 步，黄色点线；纵轴为对数坐标）。实线为 @nseeds@ 个 seed 的均值，色带为 25%~75% 分位；"
                        "灰色和浅灰虚线分别是 n = 0 与 n = 50 的均值，便于对比。右图取\"有价值格子数\"处于中位数的那个 seed。")),
    try_it("把 n 从 0 拖到 5、再到 50：左图曲线迅速下沉，第 2 个 episode 的平均步数从 @ep2_0@ 降到 @ep2_5@、@ep2_50@。"
           "右图更直观：n = 0 时只有终点旁边一格有价值（第 3 节第 3 步算的 @q1@），n = 50 时价值已经从终点铺回了大半张地图。"
           "再看最后 10 个 episode：所有 n 都收敛到 15~18 步左右（比 14 步多一点，是 ε = 0.1 的随机探索造成的）——"
           "规划改变的是**学得多快**，不是最终学到什么。"),
    T("""
    ### (b) 环境变了：Dyna-Q 与 Dyna-Q+

    复现例 8.2 / 8.3。**阻塞迷宫**：一开始墙的右端有缺口，1000 步后缺口挪到左端，原来的路被堵。
    **捷径迷宫**：一开始只有左端缺口，3000 步后右端再开一个更近的缺口。纵轴是累计奖励（每到一次终点 +1），斜率越大说明每次到终点用的步数越少。
    这个实验用 $\\alpha = 1$（确定性环境里一次就能记准），@nch@ 个 seed。
    """),
    pp.Figure(FIG_CHANGE, wide=True,
              caption=T("实线为 @nch@ 个 seed 的均值，色带为最小~最大范围；红色虚线是迷宫改变的时刻。下方是变化前后的地图。"
                        "κ = 0 即 Dyna-Q；n = 0 时没有规划，κ 不起作用（就是 Q-learning）。")),
    try_it("选**捷径迷宫**、n = 50：κ = 0（Dyna-Q）时，红线之后曲线斜率几乎不变，变化后新增奖励 @sct_q_after@——@nch@ 个 seed 里只有 @sct_q_found@ 个碰巧发现了近路"
           "（这个 seed 在变化前一次也没走到过终点，近路开通后才第一次找到终点，算不上\"主动发现\"）；"
           "κ = 10⁻³ 时斜率在红线后明显变陡，新增奖励 @sct_qp_after@，@nch@ 个 seed 里 @sct_qp_found@ 个用上了近路"
           "（判断标准：最后 1000 步到终点超过 1000 / @sct_old@ 次——只走 @sct_old@ 步的旧路不可能这么快）。再切到**阻塞迷宫**、n = 10：两者在被堵后都会停顿一阵（平台期），"
           "Dyna-Q+ 恢复得更快（变化后新增 @blk_qp_after@ 对 @blk_q_after@）。最后把 n 拖到 0：没有规划，学得慢得多（阻塞迷宫变化后只有 @blk_0_after@）。"),
    T("""
    ### (c) 学到的模型：开环误差会累积

    现在换到连续的跟车问题。模型在"车队日志"上训练：用 ACC 基线加标准差 1.5 m/s² 的随机扰动开车，记录 $(s,a,s')$。
    然后在 8 个**没参与训练**的测试 episode 里随机取 40 个起点，按日志里的动作**开环**推演 3 s（30 步），记录车距误差。
    """),
    pp.Figure(FIG_ERR, wide=True,
              caption="左：开环车距误差随预测时长的增长（3 个模型 seed 的均值与范围）；灰色虚线是物理模型（前车匀速假设）的误差。"
                      "黄色点划线是集成成员之间的分歧（成员预测的标准差），K = 1 时为 0。右：一个起点上每个成员的 4 s 开环预测与真实车距。"),
    try_it("先看默认的 1000 条数据、K = 5：误差在 3 s 内从毫米级涨到 @err30_mid5@ m，而且越涨越快——车距是速度的积分，速度误差线性累积、车距误差就近似按平方增长（第 3 节第 7 步）；"
           "成员分歧（@spread30_mid5@ m）和误差一起增长——集成\"知道自己越来越没把握\"。"
           "把数据量拖到 300：右图的成员开始分叉，误差变大（3 s 后 @err30_s5@ m），分歧也变大（@spread30_s5@ m）。"
           "注意灰色的物理模型：3 s 后误差 @phys30@ m，和学到的模型同一个量级——两者都不知道前车会怎么开，这部分误差谁都消除不了。"
           "指标栏最后一项：同一个模型在\"随机动作\"开出来的分布外数据上，一步均方误差是分布内的几百到上千倍（均方误差是误差的平方，换成误差本身约是几十倍）。"),
    T("""
    ### (d) 学到的模型 + MPC 闭环

    用 (c) 里的模型做 CEM-MPC（$N=@pop@$、$N_e=@elite@$、@cem_iters@ 轮），在 3 个都含前车急刹的场景里各开 20 s：
    3 个模型 seed 各开一个场景（第 i 个 seed 开场景 i），所以"场景 1 崩了"也可以读作"seed 0 的模型在这个场景上崩了"。
    图里画的是场景 1；指标是 3 个场景的平均。"模型乐观度"= 每一步（模型预测的 $H$ 步回报 − 实际拿到的 $H$ 步回报）/ $H$ 的平均，
    大于 0 说明规划器在钻模型的空子。
    """),
    pp.Figure(FIG_MPC, wide=True,
              caption="青色：学到模型的 MPC；黄色虚线：同一时域、同一 CEM 的物理模型 MPC；灰色：ACC 线性反馈基线。"
                      "回报越接近 0 越好（代价 = 车距误差² + 相对速度² + 加速度² + 冲击度²，碰撞再罚 100）。"),
    try_it("先选 300 条数据、K = 1、H = 10：图里的场景 1 车距误差冲到五十多米（车被前车甩开），这个场景回报 @ex10_r1@、"
           "乐观度 @ex10_opt1@，闭环一步均方误差是日志上的 @ex10_cl1@ 倍——这就是模型利用（指标栏是 3 个场景的平均：回报 @r_small1_h10@）。"
           "只把 K 改成 5：回报回到 @r_small5_h10@。再把数据加到 3000、K = 5、H = 5：回报 @r_big5@，和物理模型 MPC（@r_phys5@）、ACC（@r_acc@）相当。"
           "最后固定 3000 条、K = 5 拖时域 H：H = 2（0.2 s）太短，看不到车距的后果，回报 @r_big5_h2@，还有一次碰撞；"
           "H 从 5 加到 40，回报没有变好（@r_big5@ → @r_big5_h40@），每步规划耗时却从 @ms_h5@ ms 涨到 @ms_h40@ ms。"),
    pp.Figure(FIG_H, caption=T("闭环代价（= −回报，对数坐标，越低越好）随预测时域的变化，每个点是 3 个场景的平均；灰色点线是 ACC 基线。"
                               "300 条数据、K = 1 的红线在 H = 10、20 处飞到上千（都是场景 1 一个场景崩掉：H = 10 时模型过度乐观，"
                               "H = 20 时模型已错得连乐观度都变成负的），换成 K = 5 就压了回来。"
                               "物理模型在 H = 40 时也略变差：CEM 的采样预算固定，时域越长、搜索空间维数越高，解越粗糙。")),
    T("""
    ### (e) 样本效率：学模型 + MPC vs SAC

    最后是本课的核心问题：从零开始，谁用更少的真实样本学会跟车？两边都从随机动作开始，都在相同的 2 个固定评估场景（各 30 s）上评估
    （MPC 不加探索噪声、SAC 用确定性动作）。学模型这边：$K=@mb_K@$、$H=@mb_H@$，每轮采 1 个 episode（300 步）、训练模型、评估，共 @mb_iters@ 轮。
    SAC 训练 @sc_total@ 步，每 1500 步评估一次。各 3 个 seed。
    """),
    pp.Figure(FIG_EFF, wide=True,
              caption="横轴是用掉的真实环境步数（对数坐标）；实线为 3 个 seed 的均值，色带为范围。"
                      "灰色点线：ACC 基线；黑色虚线：已知物理模型的 CEM-MPC（同样的 H 与 CEM 参数）。SAC 的第一个点在 1500 步（前 1000 步是随机动作热身）。"),
    T("""
    学模型 + MPC 在 @mb_total@ 步后评估回报 @mb_final@（ACC：@acc_ref@，物理模型 MPC：@phys_ref@）；
    第一次达到 ACC 的 1.2 倍以内（回报 ≥ @acc_lvl@）用了 @mb_reach@ 步。SAC 从 @sc_first@ 起步（随机初始策略常常让车停下或撞车），
    @sc_total@ 步时 3 个 seed 的平均评估回报是 @sc_final@，最好的 seed @sc_last_best@、最差的 @sc_last_worst@，
    达到 ACC 1.2 倍以内的 seed 有 @sc_n_reach@ 个。也就是说，SAC 花了 @sac_ratio@ 倍的样本还没学会，而且 seed 之间差异巨大——这就是"样本效率"的差距。
    比较时要记住两点：学模型这边直接用了已知的奖励函数；SAC 的超参没有专门为跟车调过，也没有做奖励缩放和代价截断
    （第 17 课会看到这两招对跟车上的 SAC 很重要）。调好以后 SAC 会好一些，但第 17 课里调过的 SAC 训练 15,000 步也还没追上 ACC。

    代价在另一边：学模型 + MPC 每做一个决定要在模型里推演 @pop@ × @cem_iters@ 条长 @mb_H@ 步的轨迹，本课的 Python 实现每步约 @mb_ms@ ms；
    SAC 训练完以后，决策只是一次小网络前向，几十微秒。**MPC 把计算花在了部署时，SAC 把计算（和样本）花在了训练时。**
    """),
)

# ===========================================================================
# 6 调参与失效模式
# ===========================================================================
page.section(
    "tuning",
    T("""
    ### 各个旋钮"太大 / 太小"会怎样
    """),
    pp.Cards([
        ("规划步数 n（Dyna）", "太小：退化成 Q-learning，样本效率低。太大：计算量线性增长；模型有错时，错得更彻底（错误的价值被反复传播）。"
                            "常用 5～50。"),
        ("探索奖励 κ（Dyna-Q+）", "太小：发现不了环境变化（捷径）。太大：总在\"回去看看\"，平时表现变差。要和奖励尺度、γ 一起看。"),
        ("MPC 时域 H", "太短：看不到后果（车距是速度的积分，0.2 s 内几乎不变）。太长：模型误差累积（式 7）、搜索维数升高、每步耗时线性增长。"
                     "本课跟车 H = 5～10（0.5～1 s）最好。"),
        ("集成数 K", "K = 1 时没有认知不确定性的信号，数据少时极易被钻空子。K = 5 是 PETS / MBPO 的常用值；再多收益递减，计算线性增长。"),
        ("数据量与覆盖", "比\"多少条\"更重要的是\"覆盖了哪些状态\"：日志都是平稳跟车，模型就不知道急刹时会怎样。"
                       "这也是 PETS 循环要用当前策略不断补数据的原因。"),
        ("CEM 的 N、N_e、轮数", "N 越大越准、越慢；N_e/N 一般取 5%～20%；轮数 3～5 足够。热启动（上一步的解左移一格）非常重要。"),
    ], columns=2),
    T("""
    ### 规划的代价：真实步数 vs 计算量

    下面统计 Dyna 迷宫里截至"第一次出现 ≤ 20 步的 episode"（含这个 episode）用掉的真实步数和 Q 更新总次数（@nseeds@ 个 seed 平均）。
    """),
    pp.Figure(FIG_COST, wide=True, caption="左：真实环境步数（线性坐标）；右：Q 更新总次数 = 真实步数 × (n + 1)（对数坐标）。"),
    T("""
    $n$ 从 0 增加到 50，真实步数从 @rto_0@ 降到 @rto_50@，但计算量从 @uto_0@ 次增加到 @uto_50@ 次。
    过了 $n\\approx 10$ 以后，真实步数的下降就不明显了（$n=10$ 时 @rto_10@）：第一个 episode 的乱走无论如何省不掉，
    规划只能加速"已经见过的东西"的价值传播。

    ### 随机打靶 vs CEM

    同样的采样预算（每步 @pop@ × @cem_iters@ 条序列）、已知物理模型、3 个场景平均：

    | 时域 H | 随机打靶 | CEM |
    |---|---|---|
    | 5（0.5 s） | @rs5@ | @cem5@ |
    | 20（2 s） | @rs20@ | @cem20@ |

    时域短时 CEM 只是略好；时域长时随机打靶在 20 维空间里撒点，几乎撒不到好序列，执行起来又抖（每一步都换一条完全随机的序列）。
    CEM 的迭代收缩和热启动让它在长时域上稳得多。
    """),
    T("""
    ### 失效模式一：模型利用

    第 5 节 (d) 的 300 条数据、K = 1、H = 10 就是标准的失败案例：3 个场景平均回报 @r_small1_h10@，崩掉的场景 1 里模型乐观度每步 @ex10_opt1@。
    H = 20 时更糟（平均 @r_small1_h20@，场景 1 为 @ex20_r1@），但这时场景 1 的乐观度反而是 @ex20_opt1@：
    车已经被带到离数据很远的地方（闭环一步均方误差是日志上的 @ex20_cl1@ 倍），模型的预测连"好还是坏"都说不对了——
    乐观度只是一个信号，模型利用不一定总表现为"高估"。
    根本原因是第 3 节第 8 步说的认知不确定性：300 条数据只覆盖了"平稳跟车"附近一小块，模型在别处的预测是任意的，
    而 CEM 恰好会把动作序列推向模型预测最好的地方。数据量不变、K 改成 5，回报回到 @r_small5_h10@。
    注意它并不是每个时域都失败（H = 5 时 @r_small1@）——模型利用是否发生取决于规划器碰巧搜到哪里，这正是它危险的地方：
    换一个参数，问题可能就藏起来了。
    """),
    pp.Callout("warn", "注意：只看训练损失发现不了模型利用",
               T("模型在训练数据（和同分布的测试数据）上的误差可以很小，但规划器会把状态带到分布外。"
                 "第 5 节 (c) 的指标显示，3000 条数据、K = 5 的模型在随机动作数据上的一步均方误差是分布内的 @ood_big@ 倍（300 条、K = 1 时 @ood_small@ 倍）。"
                 "评估模型一定要在**闭环**里看：用它做 MPC，比较预测回报和实际回报。")),
    T("""
    ### 失效模式二：时域太短看不到后果，太长白花计算

    H = 2（0.2 s）时所有模型都很差（3000 条、K = 5：@r_big5_h2@，物理模型：@r_phys2@）：0.2 s 内车距几乎不变，规划器看不到"现在不减速、一秒后会追尾"。
    H 再长则收益递减甚至略差：3000 条数据、K = 5 时，H = 5 回报 @r_big5@，H = 10 为 @r_big5_h10@，H = 40 为 @r_big5_h40@（1000 条数据时 H = 40 为 @r_mid5_h40@）。
    长时域的后半段建立在累积误差之上（式 7），而且规划代价随 H 线性增长（K = 5 时 H = 5 每步 @ms_h5@ ms，H = 40 每步 @ms_h40@ ms）。
    工程上的常见补救：短时域 + 末端价值函数（用学到的 $V(s_H)$ 估计时域之后的回报，例如 TD-MPC），或像 MBPO 那样只做很短的推演。

    ### 失效模式三：环境变了，模型不知道

    第 5 节 (b) 的捷径迷宫：Dyna-Q 的模型和策略都"自洽"，所以它永远不会主动去验证近路是否出现。
    学到的动力学模型同理：车辆载重变了、路面湿了，模型不会自己察觉。需要持续在线收集数据重新训练、监控一步预测误差，
    或者像 Dyna-Q+ 那样有意识地探索。
    """),
)

# ===========================================================================
# 7 工程实践
# ===========================================================================
page.section(
    "production",
    T("""
    ### 自动驾驶里的"模型"

    PnC 工程师每天都在用模型：自行车模型、纵向动力学、轮胎模型（见 classic-pnc 第 1–3 课），MPC 的预测全靠它们。
    从这个角度看，**PnC 一直是"基于模型"的**，只是模型由人推导。学习模型在工业里的用法，大多是"补物理模型的短板"：

    - **残差模型**：$s' = f_{\\text{物理}}(s,a) + f_\\theta(s,a)$，网络只学物理模型没刻画的部分（轮胎非线性、执行器延迟、坡道）。
      外推时至少还有物理模型兜底，比纯黑箱安全得多。这也是系统辨识（classic-pnc 第 28 课）的自然延伸。
    - **学习他车的行为**：自车动力学是清楚的，难的是"前车/旁车会怎么开"。轨迹预测网络本质上就是一个学到的环境模型，
      规划器在它给出的多模态预测上做决策。本课里前车的行为是纯随机的，学到的模型和物理模型都无能为力；真实交通里他车会对自车做出反应，
      这正是学习模型最有价值的地方。
    - **世界模型 / 学习型仿真器**：用大规模驾驶日志训练生成式模型，作为闭环仿真器来评估或训练策略（Dreamer、GAIA-1 一类工作）。
      这就是 Dyna 的思想放大到了整个驾驶场景。
    - **赛车与极限操控**：用高斯过程或神经网络学轮胎极限附近的动力学，配合 MPC / MPPI 做极限驾驶，是学术界的经典案例。

    ### 计算预算

    采样 MPC 每步要推演成千上万条轨迹。本课的 Python 实现每步 @ms_h5@～@ms_h40@ ms，离 10 Hz 控制周期的余量不大；
    车端实际做法是 GPU / 向量化并行推演（MPPI 在 GPU 上每步可推演上万条轨迹）、缩短时域、
    或者用学到的模型做**线性化**后交给 QP / iLQR（classic-pnc 第 20 课），既保留学习模型的精度又保留经典求解器的速度和约束处理能力。
    """),
    pp.Callout("prod", "工程经验：用学到的模型做规划之前",
               "① 先问能不能用物理模型 + 残差，而不是纯黑箱；② 用**集成**或其他方法估计认知不确定性，规划时对不确定区域保守"
               "（回报取成员平均，或减去分歧作为惩罚）；③ 闭环评估：比较规划器的预测回报和实际回报，二者长期偏离就是模型利用的信号；"
               "④ 时域只取模型可信的长度，长期回报交给末端代价或价值函数；⑤ 硬约束（安全距离、执行器限制）不能只靠回报里的罚分，"
               "要有独立的安全层兜底（见第 17 课与 classic-pnc 第 41 课）。"),
    T("""
    ### 和本课程其他部分的关系

    - **第 03 课动态规划**：模型完全已知时的规划。Dyna 是"模型边学边用"的异步 DP。
    - **第 14 课 SAC**：MBPO = SAC + 集成模型的短推演，样本效率比 SAC 高一个数量级左右。
    - **第 16 课离线 RL**：只有固定数据集、不能再与环境交互时，模型利用问题更严重——那时"保守"是核心思想（CQL、MOPO）。
    - **第 17 课**：残差 RL（MPC + RL 修正）、RL 调 MPC 权重，以及工程实践里讨论的"RL 出决策、MPC 做跟踪""RL 学 MPC 的末端价值"，都是"学习 + 模型"的混合方案。
    """),
)

# ===========================================================================
# 8 练习与延伸阅读
# ===========================================================================
page.section(
    "exercises",
    T("""
    ### 本课小结

    1. **模型** = 对 $p(s',r\\mid s,a)$ 的估计。用法有两种：**背景规划**（Dyna：用模型造假想经验更新价值）和**决策时规划**（MPC：每步在模型里搜索动作序列）。
    2. **Dyna-Q** 每个真实步做 $n+1$ 次同样的 Q-learning 更新。迷宫里第 2 个 episode 的平均步数从 $n=0$ 的 @ep2_0@ 降到 $n=50$ 的 @ep2_50@；代价是计算量增加约 $n+1$ 倍。
       **Dyna-Q+** 的探索奖励 $\\kappa\\sqrt{\\tau}$ 让它发现环境变化。
    3. 连续状态下，用 MLP 回归状态增量 $s'-s$ 学动力学，用**随机打靶 / CEM** 解有限时域问题，滚动执行第一个动作。
       跟车问题上，它用 @mb_reach@ 步就接近了 ACC 的水平（代价只比 ACC 多不到 20%）；SAC 用了 @sc_total@ 步仍未稳定达到。
    4. 模型误差随推演步数累积（$e_k \\le \\epsilon\\,(L^k-1)/(L-1)$），规划器还会主动钻模型的空子（**模型利用**）。
       **集成**用成员分歧估计认知不确定性；**短时域**、**从真实状态出发**也能缓解。
    5. 与经典 MPC 的差别只在模型来源（物理推导 vs 数据回归）和优化器（QP vs 采样）；实践中最稳妥的是**物理模型 + 学习残差**。
       下一课我们把"只能用一份固定的数据"推到极致：模仿学习与离线 RL。
    """),
    """
    ### 练习一：确认理解

    **1.** Dyna-Q 里，$n = 0$ 时它和第 05 课的哪个算法完全相同？每个真实时间步一共做几次 Q 更新？
    """,
    answer("$n=0$ 时就是 Q-learning；一般情况下每个真实步做 $n+1$ 次 Q 更新（1 次真实 + $n$ 次规划）。"
           "测试 `test_n0_is_exactly_q_learning` 检查了这一点。"),
    T("""
    **2.** Dyna 迷宫里 $\\alpha=0.1$、$\\gamma=0.95$，Q 表初始全为 0。第一个 episode 结束时（$n=0$），哪些 $Q(s,a)$ 不为 0，值是多少？
    如果 $n = 50$，第一个 episode 结束后还会不会有更多格子有价值？
    """),
    answer("$n=0$：只有最后一步那个 $(s,a)$（从 G 下方一格向上）不为 0，$Q = 0.1\\times 1 = @q1@$。"
           "$n=50$：到达 G 的那一步之后立刻有 50 次规划，可能把价值往回传一两格；但真正的大面积传播发生在第 2 个 episode 的前几十步里"
           "（每步 50 次规划），第 5 节右图的快照就是这个时刻。"),
    """
    **3.** Dyna-Q+ 中 $\\kappa = 10^{-4}$，某个动作已经 2500 步没在真实环境里试过。规划时它的奖励被加了多少？这个加成会不会出现在真实环境的奖励里？
    """,
    answer("$10^{-4}\\times\\sqrt{2500} = 0.005$。不会：探索奖励只加在模型生成的假想经验上，真实奖励不变。"),
    """
    **4.** 学动力学模型时，为什么让网络预测 $s'-s$ 而不是 $s'$？如果 $\\Delta t$ 从 0.1 s 改成 1 s，这个理由还那么重要吗？
    """,
    answer("$\\Delta t$ 很小时 $s'\\approx s$，预测增量让网络专注于\"变化\"，误差的相对尺度也更合理。"
           "$\\Delta t$ 变大后，一步内的变化变大，两种方式的差别变小，但预测增量通常仍然更容易学（残差结构）。"),
    """
    **5.** 一步预测误差 $\\epsilon = 0.05$ m，动力学的 $L = 1$。开环推演 30 步后误差上界是多少？如果 $L = 1.1$ 呢？
    """,
    answer("$L=1$：$e_{30}\\le 30\\times0.05 = 1.5$ m。$L=1.1$：$e_{30} \\le 0.05\\times(1.1^{30}-1)/0.1 = 0.05\\times 164.5 \\approx 8.2$ m。"
           "所以\"不稳定\"的动力学（$L>1$）上做长时域开环预测非常危险。"),
    """
    ### 练习二：动手实践

    **6.** 在交互图 (a) 里，n = 1 和 n = 0 的差距有多大？结合第 3 节第 3、4 步解释：为什么第一次规划带来的收益最大？

    **7.**（编程）把 `DynaQ.plan` 里的均匀抽样改成"优先清扫"（prioritized sweeping，Sutton & Barto 第 8.4 节）：
    维护一个按 $|r+\\gamma\\max Q(s',\\cdot)-Q(s,a)|$ 排序的优先队列，每次规划取误差最大的那个，更新后把它的前驱加入队列。
    在 Dyna 迷宫上和 n 相同的 Dyna-Q 比较前 10 个 episode 的步数。

    **8.**（编程）在 `plan_actions` 里加一个"悲观"选项：候选序列的得分改成 成员平均回报 − β × 成员回报的标准差。
    用 300 条数据、K = 5，比较 β = 0、1、3 的闭环回报和模型乐观度。

    **9.**（编程）实现**残差模型**：`step = physics_step(obs, act) + f_θ(obs, act)`，网络只学物理模型的残差。
    用 300 条数据训练，和纯学习模型比较开环误差与 MPC 回报。数据少时谁更好？为什么？
    """,
    answer("**第 6 题**：从图上读数，n = 1 已经明显快于 n = 0。第一次规划把\"刚学到的价值\"立刻往回推一格，"
           "相当于把每个 episode 的价值传播速度翻倍；之后每加一次规划的边际收益递减，因为第一个 episode 的乱走省不掉。"
           "\n\n**第 8 题**：β > 0 会进一步抑制模型利用，乐观度变小；但 β 太大时规划器过于保守，会回避一切模型不熟悉的动作（例如及时的大力刹车），回报可能反而变差。"
           "\n\n**第 9 题**：数据少时残差模型通常好得多：物理部分已经正确刻画了 $v'=v+a\\Delta t$ 和车距积分，网络只需学很小的修正（这里主要是前车加速度的平均值），"
           "即使在没见过的状态上，预测也不会离谱。这就是工程上偏爱\"物理 + 学习\"的原因。",
           summary="第 6、8、9 题提示"),
    """
    ### 练习三：思考题

    **10.** 第 5 节 (c) 里，学到的模型和物理模型 3 s 后的车距误差是同一量级。是什么限制了两者的精度？
    数据再多 100 倍，学到的模型能否显著好过物理模型？

    **11.** MPC 每一步都重新规划，Dyna 只是更新 Q 表、决策时查表。在自动驾驶里，哪些决策更适合"决策时规划"，哪些更适合"背景规划"？
    考虑计算预算、对新情况的适应、可解释性。

    **12.** 有人说：\"学模型 + MPC 不需要奖励工程，因为 MPC 的代价函数是工程师设计的。\"你同意吗？
    本课假设奖励函数已知，如果奖励也要学（比如从人类驾驶数据学\"舒适度\"），会多出什么问题？
    """,
    answer("**第 10 题**：主要误差来自前车未来的加减速，它不取决于自车的动作，对两者都是偶然不确定性。"
           "数据再多，学到的模型最多学会\"前车加速度的条件均值\"（例如车速高时更可能减速），能小幅改进，但无法预测具体的急刹时刻。"
           "要显著改进，得给模型更多信息（前车的前车、红绿灯、V2X），这正是轨迹预测网络在做的事。"
           "\n\n**第 11 题**：开放问题。决策时规划适合需要对当前具体情况精确响应、且模型可信的场景（跟车、避障、泊车轨迹）；"
           "背景规划 / 学策略适合需要毫秒级响应、或状态空间大到在线搜索不完的高层决策（是否变道、路口博弈策略），"
           "也可以两者结合：学到的策略给 MPC 提供初值或末端价值。"
           "\n\n**第 12 题**：部分同意：代价函数仍然需要设计和调参，而且规划器同样会\"钻代价函数的空子\"（奖励黑客，见第 17 课）。"
           "若奖励也要学，模型利用会同时发生在动力学和奖励两个模型上：规划器会找到奖励模型错误地打高分的行为，这是逆强化学习和 RLHF 里的经典问题。",
           summary="第 10、11、12 题提示"),
    """
    ### 延伸阅读

    - R. S. Sutton, A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed., 2018，第 8 章（Dyna、优先清扫、决策时规划、MCTS）。本课的迷宫实验来自例 8.1–8.3。
    - R. S. Sutton, *Integrated Architectures for Learning, Planning, and Reacting Based on Approximating Dynamic Programming*, ICML 1990.（Dyna 的原始论文）
    - A. Nagabandi et al., *Neural Network Dynamics for Model-Based Deep Reinforcement Learning with Model-Free Fine-Tuning*, ICRA 2018.（神经网络动力学 + 随机打靶 MPC）
    - K. Chua et al., *Deep Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models*（PETS）, NeurIPS 2018.
    - M. Janner et al., *When to Trust Your Model: Model-Based Policy Optimization*（MBPO）, NeurIPS 2019.
    - G. Williams et al., *Information Theoretic MPC for Model-Based Reinforcement Learning*（MPPI）, ICRA 2017.
    - N. Hansen et al., *Temporal Difference Learning for Model Predictive Control*（TD-MPC）, ICML 2022.（短时域 MPC + 学到的末端价值）
    - D. Hafner et al., *Mastering Diverse Domains through World Models*（DreamerV3）, 2023.
    - T. M. Moerland et al., *Model-based Reinforcement Learning: A Survey*, Foundations and Trends in ML, 2023.
    - J. Kabzan et al., *Learning-Based Model Predictive Control for Autonomous Racing*, RA-L 2019.（物理模型 + 学习残差的 MPC，赛车实车）
    """,
)

if __name__ == "__main__":
    out = page.write()
    print("wrote", out, f"{os.path.getsize(out) / 1e6:.2f} MB", f"总用时 {time.time() - T0:.1f} s")
