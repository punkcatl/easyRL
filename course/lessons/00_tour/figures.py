"""00 课程导览的图与数字。所有数字都由 rlcourse/algos/tour.py 实际计算，填进 V（正文里写作 @名字@）。

训练：表格 Q-learning，ε × α 共 9 组 × 5 个 seed，每次 45 万环境步；结果缓存到 course/.cache/00_tour/。
"""
import itertools
import time

import numpy as np
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, FactorRange, LabelSet, Span

import rl_page as pp
from rlcourse.algos import tour
from rlcourse.common import cached, episode_to_step_curve, make_rng, moving_average, pmap

SLUG = "00_tour"
SEEDS = [0, 1, 2, 3, 4]
TOTAL = 450_000
EVAL_EVERY = 30_000
BUDGETS = [15_000, 45_000, 150_000, 450_000]
EPS_LIST = [0.01, 0.1, 0.3]
ALPHA_LIST = [0.02, 0.1, 0.5]
EPS0, ALPHA0 = 0.1, 0.1
VERSION = 1
SCENARIO_SEEDS = [tour.TEST_SEEDS[i] for i in (0, 4, 1, 3)]
NAMES = {"rand": "随机司机", "q": "Q-learning 司机", "rule": "规则司机（ACC）"}
COLS = {"rand": pp.COLORS["danger"], "q": pp.COLORS["primary"], "rule": pp.COLORS["accent"]}

V = {}          # 正文用到的数字：@key@ -> 字符串
TIMING = {}


def _f(x, nd=1):
    return f"{x:.{nd}f}"


# ===========================================================================
# 训练（并行 + 缓存）
# ===========================================================================
def _run(eps, alpha, seed):
    default = (eps == EPS0 and alpha == ALPHA0)

    def compute():
        out = tour.q_learning(seed, TOTAL, eps=eps, alpha=alpha, eval_every=EVAL_EVERY,
                              snapshot_steps=BUDGETS if default else ())
        ev = tour.evaluate(tour.greedy_policy(out["Q"]))
        out["final_G"], out["final_col"] = ev["G"], ev["collision"]
        if default:   # 各个"练习量"的司机在全部 50 个测试场景上的成绩
            out["budget_eval"] = {k: tour.evaluate(tour.greedy_policy(Q)) for k, Q in out["snapshots"].items()}
        return out

    return cached(SLUG, "qrun", compute, version=VERSION, eps=eps, alpha=alpha, seed=seed, total=TOTAL,
                  eval_every=EVAL_EVERY, gamma=tour.GAMMA, budgets=BUDGETS if default else ())


_t0 = time.time()
_COMBOS = list(itertools.product(EPS_LIST, ALPHA_LIST, SEEDS))
_RES = dict(zip(_COMBOS, pmap(lambda c: _run(*c), _COMBOS, workers=4)))
TIMING["Q-learning 训练（9 组 × 5 seed）"] = time.time() - _t0

_t0 = time.time()
RULE_EV = cached(SLUG, "rule_eval", lambda: tour.evaluate(tour.rule_policy), version=VERSION)
RAND_EV = cached(SLUG, "rand_eval", lambda: tour.evaluate(tour.random_policy(make_rng(7))), version=VERSION)


def _rule_cont_eval():
    """对照：规则控制器不受 5 档限制、直接输出连续加速度时的成绩。"""
    env = tour.make_env(discrete=False)
    G = []
    for sd in tour.TEST_SEEDS:
        _, info = env.reset(seed=int(sd))
        g, done = 0.0, False
        while not done:
            a = tour.acc_baseline(info["gap"], info["v_ego"], info["v_lead"])
            _, r, term, trunc, info = env.step([a])
            g, done = g + r, term or trunc
        G.append(g)
    return np.array(G)


RULE_CONT_G = cached(SLUG, "rule_cont_eval", _rule_cont_eval, version=VERSION)
TIMING["基线评估"] = time.time() - _t0

DEFAULT_RUNS = [_RES[(EPS0, ALPHA0, s)] for s in SEEDS]
RUN0 = DEFAULT_RUNS[0]


def q_at(run, b):
    """练了 b 步时的 Q 表（b = TOTAL 时取训练结束时的 Q，与 final_G 一致）。"""
    return run["Q"] if b == TOTAL else run["snapshots"][b]


def eval_at(run, b):
    """练了 b 步时的贪心策略在全部测试场景上的 (回报数组, 撞车数)。"""
    if b == TOTAL:
        return run["final_G"], int(run["final_col"].sum())
    ev = run["budget_eval"][b]
    return ev["G"], int(ev["collision"].sum())


# ===========================================================================
# 场景与回放
# ===========================================================================
def _scenario_label(k, sd):
    tr = tour.rollout(tour.rule_policy, sd)
    hb = int(np.sum(np.diff(np.concatenate([[0], (tr["a_lead"] <= -4.9).astype(int)])) == 1))
    lo, hi = tr["v_lead"].min() * 3.6, tr["v_lead"].max() * 3.6
    desc = f"前车急刹 {hb} 次" if hb else "前车无急刹"
    return f"场景 {k + 1}：{desc}，车速 {lo:.0f}~{hi:.0f} km/h"


SCEN_LABELS = [_scenario_label(k, sd) for k, sd in enumerate(SCENARIO_SEEDS)]


def _trajs(budget, scen_seed):
    return {
        "rand": tour.rollout(tour.random_policy(make_rng(scen_seed)), scen_seed),
        "q": tour.rollout(tour.greedy_policy(q_at(RUN0, budget)), scen_seed),
        "rule": tour.rollout(tour.rule_policy, scen_seed),
    }


def _budget_text(b):
    return f"{b // 1000} 千步（≈ {b * 0.1 / 60:.0f} 分钟驾驶）" if b < 60_000 else \
        f"{b // 1000} 千步（≈ {b * 0.1 / 3600:.1f} 小时驾驶）"


def fig_replay():
    n = tour.HORIZON + 1
    view_min = -85.0

    def compute(budget, scen):
        sd = SCENARIO_SEEDS[SCEN_LABELS.index(scen)]
        tr = _trajs(int(budget.split(" ")[0]) * 1000, sd)
        line, play = {}, {"t": np.arange(n) * 0.1}
        for k, d in tr.items():
            m = len(d["gap"])
            pad = lambda x, fill: np.concatenate([x, np.full(n - len(x), fill)])  # noqa: E731
            line[f"gap_{k}"] = pad(d["gap"], np.nan)
            line[f"v_{k}"] = pad(d["v_ego"] * 3.6, np.nan)
            line[f"a_{k}"] = pad(np.concatenate([d["a"], [d["a"][-1]]]), np.nan)
            g_hold = pad(d["gap"], d["gap"][-1])
            play[f"x_{k}"] = np.maximum(-g_hold, view_min)
            play[f"gap_{k}"] = g_hold
            play[f"v_{k}"] = pad(d["v_ego"] * 3.6, d["v_ego"][-1] * 3.6)
            play[f"crash_{k}"] = np.where(np.arange(n) >= m - 1, 1.0, 0.0) if d["collision"] else np.zeros(n)
            play[f"xd_{k}"] = np.maximum(-pad(d["gap_des"], d["gap_des"][-1]), view_min)   # 这位司机自己的期望间距
        ref = tr["rule"]
        line["t"] = np.arange(n) * 0.1
        line["gap_des_rule"] = ref["gap_des"]
        line["v_lead"] = ref["v_lead"] * 3.6
        for i, k in enumerate(("rand", "q", "rule")):
            play[f"y_{k}"] = np.full(n, 2.0 - i)
        play["x_lead"] = np.zeros(n)
        b = int(budget.split(" ")[0]) * 1000
        allG = np.array([eval_at(r, b)[0].mean() for r in DEFAULT_RUNS])
        allC = np.array([eval_at(r, b)[1] for r in DEFAULT_RUNS])

        def gtxt(d):
            return f"{d['G']:.1f}" + ("（撞车）" if d["collision"] else "")

        return {
            "line": line, "play": play,
            "metrics": {
                "本场景回报：随机": gtxt(tr["rand"]),
                "本场景回报：Q-learning": gtxt(tr["q"]),
                "本场景回报：规则": gtxt(tr["rule"]),
                "50 个测试场景平均：Q-learning（5 seed 均值 [范围]）":
                    f"{allG.mean():.1f} [{allG.min():.1f}, {allG.max():.1f}]，撞车 {allC.mean():.1f} 次",
                "50 个测试场景平均：规则 / 随机":
                    f"{RULE_EV['G'].mean():.1f} / {RAND_EV['G'].mean():.0f}",
            },
        }

    budget_opts = [_budget_text(b) for b in BUDGETS]
    grid = pp.ParamGrid([pp.Param("budget", budget_opts, "Q-learning 练习量（环境步数）", default=budget_opts[-1],
                                  widget="slider"),
                         pp.Param("scen", SCEN_LABELS, "测试场景", default=SCEN_LABELS[0])], compute)
    # 俯视图：以前车为原点，三条"车道"各放一位司机
    play = grid.source("play")
    marker = ColumnDataSource(data={c: [v[0]] for c, v in play.data.items()})
    f0 = pp.make_figure("回放：以前车为原点的俯视图（三位司机在同一场景里各开各的）", "相对前车的纵向位置（m）", "",
                        height=230, x_range=(view_min - 3, 8), y_range=(-0.7, 2.8), tools="save")
    for i, k in enumerate(("rand", "q", "rule")):
        f0.add_layout(Span(location=2 - i - 0.5, dimension="width", line_color="#C3CBD5", line_dash="dashed"))
    f0.scatter("x_lead", "y_rand", source=marker, marker="square", size=20, fill_color="#687382", line_color=None)
    f0.scatter("x_lead", "y_q", source=marker, marker="square", size=20, fill_color="#687382", line_color=None)
    f0.scatter("x_lead", "y_rule", source=marker, marker="square", size=20, fill_color="#687382", line_color=None)
    for k in ("rand", "q", "rule"):
        f0.scatter(f"xd_{k}", f"y_{k}", source=marker, marker="dash", size=26, angle=1.5708, line_color="#8A6200",
                   line_width=2)
        f0.scatter(f"x_{k}", f"y_{k}", source=marker, marker="square", size=20, fill_color=COLS[k],
                   line_color="#17202B", legend_label=NAMES[k])
    lab = ColumnDataSource(data={"x": [view_min - 1] * 3, "y": [2.25, 1.25, 0.25],
                                 "t": ["随机", "Q-learning", "规则"]})
    f0.add_layout(LabelSet(x="x", y="y", text="t", source=lab, text_font_size="11px", text_color="#364150"))
    f0.legend.visible = False
    f0.yaxis.visible = False
    f0.ygrid.visible = False
    player = pp.playback(play, marker, columns=list(play.data.keys()), interval_ms=60, label="时间步（0.1 s）")

    src = grid.source("line")
    f1 = pp.make_figure("间距 gap", "时间（s）", "m", height=250)
    f1.line("t", "gap_des_rule", source=src, color="#8A6200", line_dash="dashed", line_width=1.5,
            legend_label="期望间距（规则司机的）")
    f2 = pp.make_figure("自车速度", "时间（s）", "km/h", height=250, x_range=f1.x_range)
    f2.line("t", "v_lead", source=src, color="#687382", line_dash="dotted", line_width=2, legend_label="前车")
    f3 = pp.make_figure("自车加速度（动作）", "时间（s）", "m/s²", height=250, x_range=f1.x_range)
    for k in ("rand", "q", "rule"):
        f1.line("t", f"gap_{k}", source=src, color=COLS[k], line_width=2, legend_label=NAMES[k])
        f2.line("t", f"v_{k}", source=src, color=COLS[k], line_width=2)
        f3.step("t", f"a_{k}", source=src, color=COLS[k], line_width=1.6, mode="after",
                alpha=0.3 if k == "rand" else 1.0)
        f1.scatter("t", f"gap_{k}", source=marker, size=8, color=COLS[k])
        f2.scatter("t", f"v_{k}", source=marker, size=8, color=COLS[k])
    for f in (f1, f2):
        f.legend.location = "top_left"
        f.legend.label_text_font_size = "11px"
    return column(grid.controls(ncols=2), f0, player, row(f1, f2, sizing_mode="stretch_width"), f3,
                  sizing_mode="stretch_width")


# ===========================================================================
# 学习曲线：ε × α
# ===========================================================================
def fig_learning():
    grid_x = np.arange(EVAL_EVERY, TOTAL + 1, EVAL_EVERY)
    tgrid = np.arange(5_000, TOTAL + 1, 5_000)

    def compute(eps, alpha):
        runs = [_RES[(eps, alpha, s)] for s in SEEDS]
        ev = np.array([r["eval_G"][1:len(grid_x) + 1] for r in runs])
        tr = np.array([episode_to_step_curve(moving_average(r["ep_returns"], 50), r["ep_lengths"], tgrid)
                       for r in runs])
        fin = np.array([r["final_G"].mean() for r in runs])
        col = np.array([r["final_col"].sum() for r in runs])
        unvis = np.array([(r["visits"] == 0).sum() for r in runs])
        return {
            "eval": pp.band_data(grid_x / 1000, ev),
            "train": pp.band_data(tgrid / 1000, tr),
            "metrics": {
                "训练结束评估回报（50 场景，5 seed 均值 [范围]）": f"{fin.mean():.1f} [{fin.min():.1f}, {fin.max():.1f}]",
                "评估撞车次数（每 seed 50 场景）": f"{col.mean():.1f}",
                "从没试过的 (s,a) 格子（共 405）": f"{unvis.mean():.0f}",
                "规则司机 / 随机司机": f"{RULE_EV['G'].mean():.1f} / {RAND_EV['G'].mean():.0f}",
            },
        }

    grid = pp.ParamGrid([pp.Param("eps", EPS_LIST, "探索率 ε", default=EPS0),
                         pp.Param("alpha", ALPHA_LIST, "步长（学习率）α", default=ALPHA0)], compute)
    f = pp.make_figure("学习曲线（5 个 seed）", "环境步数（千步）", "每 episode 回报", height=340,
                       y_range=(-130, 5))
    pp.add_band(f, grid.source("eval"), legend_label="评估回报：贪心策略，20 个测试场景平均")
    pp.add_band(f, grid.source("train"), color=pp.COLORS["muted"], alpha=0.12, line_dash="dashed",
                legend_label="训练回报：带 ε 探索，50 episode 滑动平均")
    f.add_layout(Span(location=float(RULE_EV["G"][:20].mean()), dimension="width", line_color=pp.COLORS["accent"],
                      line_width=2, line_dash="dotdash"))
    f.line([0], [float(RULE_EV["G"][:20].mean())], color=pp.COLORS["accent"], line_dash="dotdash", line_width=2,
           legend_label=f"规则司机（同 20 个场景：{RULE_EV['G'][:20].mean():.1f}）")
    f.legend.location = "bottom_right"
    f.legend.label_text_font_size = "11px"
    return grid.layout(f, ncols=2)


# ===========================================================================
# 策略就是一张表
# ===========================================================================
def fig_policy_table():
    e_lab, dv_lab = tour.bin_labels(tour.E_EDGES), tour.bin_labels(tour.DV_EDGES)
    acts = [f"{a:+g}" if a != 0 else "0" for a in tour.ACTIONS]
    pal = ["#B8433A", "#E39A8F", "#EEF1F4", "#7FB8BF", "#0F6E7A"]
    rule_tab = tour.rule_action_table()

    def cells(actions, visited):
        xs, ys, colr, txt = [], [], [], []
        for i in range(tour.N_E):
            for j in range(tour.N_DV):
                s = i * tour.N_DV + j
                xs.append(e_lab[i])
                ys.append(dv_lab[j])
                if visited is not None and not visited[s]:
                    colr.append("#FFFFFF")
                    txt.append("?")
                else:
                    colr.append(pal[actions[s]])
                    txt.append(acts[actions[s]])
        return {"x": xs, "y": ys, "c": colr, "t": txt}

    def compute(budget):
        b = int(budget.split(" ")[0]) * 1000
        Q = q_at(RUN0, b)
        vis = (RUN0["visits"] if b == TOTAL else RUN0["visit_snapshots"][b]).sum(axis=1) > 0
        pol = np.argmax(Q, axis=1)
        agree = (pol == rule_tab)[vis].mean() * 100
        return {"q": cells(pol, vis),
                "metrics": {"访问过的状态（共 81）": f"{vis.sum()}",
                            "与规则司机选同一档的格子（访问过的里）": f"{agree:.0f}%"}}

    opts = [_budget_text(b) for b in BUDGETS]
    grid = pp.ParamGrid([pp.Param("budget", opts, "Q-learning 练习量（seed 0）", default=opts[-1], widget="slider")],
                        compute)

    def heat(title, src):
        f = pp.make_figure(title, "间距误差 e = gap − gap_des（m）", "相对速度 Δv = v_lead − v_ego（m/s）",
                           height=380, x_range=FactorRange(*e_lab), y_range=FactorRange(*dv_lab), tools="save")
        f.rect("x", "y", width=0.95, height=0.95, source=src, fill_color="c", line_color="#DBE1E7")
        f.text("x", "y", text="t", source=src, text_align="center", text_baseline="middle",
               text_font_size="10px", text_color="#17202B")
        f.xaxis.major_label_orientation = 0.8
        f.grid.visible = False
        return f

    fq = heat("Q-learning 学到的表：每格选哪一档（m/s²）", grid.source("q"))
    fr = heat("规则司机（ACC 反馈）在每格的选择", ColumnDataSource(data=cells(rule_tab, None)))
    return grid.layout(row(fq, fr, sizing_mode="stretch_width"))


# ===========================================================================
# 折扣因子 γ：回报怎么算
# ===========================================================================
def fig_gamma():
    sd = SCENARIO_SEEDS[2]
    tr = _trajs(BUDGETS[-1], sd)
    k = np.arange(tour.HORIZON)

    def compute(gamma):
        out = {"w": {"k": k * 0.1, "w": gamma ** k}}
        cols = {"t": k * 0.1}
        for name in ("q", "rule"):
            G = tour.returns_backward(tr[name]["r"], gamma)
            cols[f"G_{name}"] = np.concatenate([G, np.full(tour.HORIZON - len(G), np.nan)])
        out["G"] = cols
        horizon = "∞（不打折）" if gamma >= 1 else f"{1 / (1 - gamma):.0f} 步 = {0.1 / (1 - gamma):.1f} s"
        out["metrics"] = {"有效时域 1/(1−γ)": horizon}
        for name in ("rand", "q", "rule"):
            g = tour.discounted_return(tr[name]["r"], gamma)
            out["metrics"][f"G₀：{NAMES[name]}"] = f"{g:.2f}"
        return out

    grid = pp.ParamGrid([pp.Param("gamma", [0.0, 0.5, 0.9, 0.95, 0.98, 0.99, 1.0], "折扣因子 γ", default=0.98)],
                        compute)
    f1 = pp.make_figure("第 k 步奖励的权重 γᵏ", "这一步离现在多远（s，每步 0.1 s）", "权重", height=280,
                        y_range=(-0.03, 1.05))
    f1.line("k", "w", source=grid.source("w"), color=pp.COLORS["primary"], line_width=2.4)
    f2 = pp.make_figure(f"每个时刻的回报 G_t（{SCEN_LABELS[2].split('：')[0]}）", "时间 t（s）", "G_t", height=280)
    s = grid.source("G")
    f2.line("t", "G_q", source=s, color=COLS["q"], line_width=2, legend_label=NAMES["q"])
    f2.line("t", "G_rule", source=s, color=COLS["rule"], line_width=2, legend_label=NAMES["rule"])
    f2.legend.location = "bottom_right"
    return grid.layout(row(f1, f2, sizing_mode="stretch_width"))


# ===========================================================================
# 示意图：智能体-环境回路（SVG，颜色走 CSS 变量，深浅色自动切换）
# ===========================================================================
def svg_loop():
    box = 'rx="10" style="fill:var(--surface);stroke:var(--ink-2);stroke-width:1.6"'
    hl = 'rx="10" style="fill:var(--teal-soft);stroke:var(--teal);stroke-width:2"'
    t = 'style="fill:var(--ink);font-size:15px" text-anchor="middle"'
    ts = 'style="fill:var(--muted);font-size:12.5px" text-anchor="middle"'
    lab = 'style="fill:var(--ink-2);font-size:14px"'
    sub = 'style="fill:var(--muted);font-size:12px"'
    ln = 'style="stroke:var(--ink-2);stroke-width:1.8;fill:none" marker-end="url(#t00-arr)"'
    rw = 'style="stroke:var(--lane-ink);stroke-width:2;fill:none;stroke-dasharray:6 4" marker-end="url(#t00-arr2)"'
    sb = 'baseline-shift="sub" style="font-size:10px"'
    return f'''
<figure class="figure" style="max-width:46rem">
<svg viewBox="50 0 810 330" role="img" aria-label="智能体-环境-奖励回路" xmlns="http://www.w3.org/2000/svg"
     style="width:100%;height:auto;font-family:var(--font-sans)">
<defs>
<marker id="t00-arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto">
<path d="M0,0 L10,5 L0,10 z" style="fill:var(--ink-2)"/></marker>
<marker id="t00-arr2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto">
<path d="M0,0 L10,5 L0,10 z" style="fill:var(--lane-ink)"/></marker>
</defs>
<rect x="340" y="20" width="280" height="78" {hl}/>
<text x="480" y="52" {t}>智能体（agent）＝ 司机</text>
<text x="480" y="77" {ts}>策略 π：看到状态，决定踩多少油门/刹车</text>
<rect x="300" y="226" width="360" height="84" {box}/>
<text x="480" y="258" {t}>环境（environment）＝ 车 + 前车 + 道路</text>
<text x="480" y="283" {ts}>规律（动力学）智能体不知道，只能和它交互</text>
<path d="M620,59 L720,59 L720,268 L666,268" {ln}/>
<text x="732" y="150" {lab}>动作 a<tspan {sb}>t</tspan></text>
<text x="732" y="172" {sub}>加速度 −3 … +2 m/s²</text>
<path d="M300,250 L250,250 L250,52 L334,52" {ln}/>
<text x="262" y="132" {lab}>状态 s<tspan {sb}>t+1</tspan></text>
<text x="262" y="152" {sub}>间距误差、相对速度</text>
<path d="M300,292 L210,292 L210,84 L334,84" {rw}/>
<text x="198" y="182" text-anchor="end" style="fill:var(--lane-ink);font-size:14px">奖励 r<tspan {sb}>t+1</tspan></text>
<text x="198" y="204" text-anchor="end" {sub}>＝ −代价（一个分数）</text>
<text x="500" y="186" {ts}>每 0.1 s 转一圈：看 → 做 → 环境给出新状态和分数</text>
</svg>
<figcaption>智能体-环境回路。实线是“看”与“做”，虚线是奖励——它只是一个标量分数，不告诉智能体“正确动作是什么”。
和经典反馈控制的回路结构完全一样（见 classic-pnc 第 49 课），区别在于控制器不是设计出来的，而是从这个分数里学出来的。</figcaption>
</figure>'''


# ===========================================================================
# 课程路线表（来自 catalog）
# ===========================================================================
ROUTE_NOTES = {
    "00_tour": ("本课：全景与三种司机", "跟车（简化）"),
    "01_bandits": ("只有一个状态时怎么在“试新的”和“用最好的”之间平衡", "赌博机"),
    "02_mdp": ("把问题写成 MDP，推出贝尔曼方程", "停车场网格"),
    "03_dynamic_programming": ("模型已知：策略迭代、值迭代（≈ 最优控制里的 DP）", "停车场网格、停止线停车"),
    "04_monte_carlo": ("模型未知：用整局回报的平均来估价值", "停车场网格、21 点"),
    "05_td_learning": ("边走边学：TD、SARSA、Q-learning（本课 demo 用的就是它）", "悬崖行走"),
    "06_nstep_eligibility": ("在“走一步”和“走到底”之间折中", "随机游走、网格世界"),
    "07_function_approx": ("状态太多列不成表：用函数近似，以及为什么会发散", "随机游走、山地车"),
    "08_dqn": ("神经网络 Q + 经验回放 + 目标网络", "CartPole、跟车"),
    "09_dqn_improvements": ("Double、Dueling、优先回放、n 步", "CartPole、Acrobot"),
    "10_reinforce": ("不学 Q，直接对策略求梯度", "CartPole"),
    "11_actor_critic": ("策略 + 评论家，GAE", "CartPole、Acrobot"),
    "12_ppo": ("工业界最常用的同策略方法", "车道保持"),
    "13_ddpg_td3": ("连续动作：确定性策略梯度", "Pendulum、车道保持"),
    "14_sac": ("最大熵：边探索边稳定", "Pendulum、车道保持"),
    "15_model_based": ("先学模型，再规划（Dyna、学习模型 + MPC）", "迷宫、跟车"),
    "16_imitation_offline": ("从示范和日志数据里学：BC、DAgger、CQL", "车道保持"),
    "17_rl_for_driving": ("奖励设计、安全层、RL + MPC 混合", "跟车 + 换道"),
}


def route_table(catalog):
    rows = ["| 阶段 | 课 | 这一课解决什么 | 主要环境 |", "|---|---|---|---|"]
    for key, st in catalog.STAGES.items():
        for i, (num, slug, title, star, _fam, short) in enumerate(st["lessons"]):
            what, env = ROUTE_NOTES[slug]
            stage = f"**{key} {st['name']}**" if i == 0 else ""
            name = f"{num} {short}" + (" ★" if star else "")
            rows.append(f"| {stage} | {name} | {what} | {env} |")
    return "\n".join(rows)


# ===========================================================================
# 正文数字
# ===========================================================================
def _numbers():
    env = tour.make_env()
    # 奖励 = −代价 的算例
    e, dv, a, jerk = 4.0, -1.0, -1.5, -1.5
    terms = [env.w_gap * (e / env.gap_scale) ** 2, env.w_dv * (dv / 5) ** 2, env.w_acc * (a / 3) ** 2,
             env.w_jerk * (jerk / 3) ** 2]
    c = tour.stage_cost(e, dv, a, jerk, env)
    V.update({"c_gap": _f(terms[0], 2), "c_dv": _f(terms[1], 2), "c_acc": f"{terms[2]:.3f}",
              "c_jerk": f"{terms[3]:.3f}", "c_ex": _f(c, 2), "r_ex": _f(-c, 2)})
    # 回报算例
    rs = [-0.2, -0.3, -0.5]
    V["G_ex"] = _f(tour.discounted_return(rs, 0.9), 3)
    V["G_ex1"] = _f(tour.discounted_return(rs, 1.0), 1)
    V["G_ex_bw2"] = _f(tour.returns_backward(rs, 0.9)[1], 2)
    V["gamma"] = f"{tour.GAMMA:g}"
    V["horizon_steps"] = f"{1 / (1 - tour.GAMMA):.0f}"
    V["horizon_s"] = f"{0.1 / (1 - tour.GAMMA):.0f}"
    V["g50"] = f"{tour.GAMMA ** 50:.2f}"
    V["g150"] = f"{tour.GAMMA ** 150:.3f}"
    # Q 更新算例
    Q = np.zeros((2, tour.N_ACTIONS))
    Q[0, 1], Q[1] = -2.0, [-3.0, -1.5, -1.8, -2.2, -4.0]
    td = tour.q_update(Q, 0, 1, -0.3, 1, False, alpha=0.1, gamma=tour.GAMMA)
    V.update({"q_tgt": f"{-0.3 + tour.GAMMA * -1.5:.2f}", "q_td": f"{td:.2f}", "q_new": f"{Q[0, 1]:.3f}"})
    # 实验结果
    fin = np.array([r["final_G"].mean() for r in DEFAULT_RUNS])
    col = np.array([r["final_col"].sum() for r in DEFAULT_RUNS])
    V.update({
        "rule_G": _f(RULE_EV["G"].mean()), "rule_col": f"{RULE_EV['collision'].sum()}",
        "rule_cont_G": _f(RULE_CONT_G.mean()),
        "rand_G": f"{RAND_EV['G'].mean():.0f}", "rand_col": f"{RAND_EV['collision'].sum()}",
        "q_G": _f(fin.mean()), "q_G_lo": _f(fin.min()), "q_G_hi": _f(fin.max()),
        "q_col": f"{col.mean():.1f}", "q_col_max": f"{col.max()}", "q_col_worst": f"{col[np.argmin(fin)]}",
        "total_k": f"{TOTAL // 1000}", "total_h": f"{TOTAL * 0.1 / 3600:.1f}",
        "total_ep": f"{np.mean([len(r['ep_returns']) for r in DEFAULT_RUNS]):.0f}",
        "n_seeds": f"{len(SEEDS)}", "n_test": f"{len(tour.TEST_SEEDS)}",
        "train_crash": f"{np.mean([(r['ep_lengths'] < tour.HORIZON).sum() for r in DEFAULT_RUNS]):.0f}",
        "train_crash0": f"{(RUN0['ep_lengths'] < tour.HORIZON).sum()}",
        "train_crash0_300": f"{(RUN0['ep_lengths'][:300] < tour.HORIZON).sum()}",
        "rand_ratio": f"{RAND_EV['G'].mean() / RULE_EV['G'].mean():.0f}",
    })
    for b in BUDGETS:
        g = np.array([eval_at(r, b)[0].mean() for r in DEFAULT_RUNS])
        cc = np.array([eval_at(r, b)[1] for r in DEFAULT_RUNS])
        V[f"b{b // 1000}_G"] = _f(g.mean())
        V[f"b{b // 1000}_col"] = f"{cc.mean():.1f}"
    vis_end = np.array([(r["visits"].sum(1) > 0).sum() for r in DEFAULT_RUNS])
    V["vis_states"] = f"{vis_end.min()}~{vis_end.max()}" if vis_end.min() != vis_end.max() else f"{vis_end[0]}"
    unv = np.array([(r["visits"] == 0).sum() for r in DEFAULT_RUNS])
    V["unvisited_pairs"] = f"{unv.min()}~{unv.max()}" if unv.min() != unv.max() else f"{unv[0]}"
    v0 = RUN0["visits"].sum(1)
    top = np.sort(v0)[::-1]
    V["top10_share"] = f"{top[:10].sum() / v0.sum() * 100:.0f}"
    pol = np.argmax(RUN0["Q"], 1)
    visited = v0 > 0
    rule_tab = tour.rule_action_table()
    V["agree"] = f"{(pol == rule_tab)[visited].mean() * 100:.0f}"
    V["agree1"] = f"{(np.abs(pol - rule_tab) <= 1)[visited].mean() * 100:.0f}"
    top20 = np.argsort(-v0)[:20]
    V["top20_agree"] = f"{(pol[top20] == rule_tab[top20]).mean() * 100:.0f}"
    V["top20_agree1"] = f"{(np.abs(pol[top20] - rule_tab[top20]) <= 1).mean() * 100:.0f}"
    # ε、α 的影响
    for e in EPS_LIST:
        for al in ALPHA_LIST:
            g = np.array([_RES[(e, al, s)]["final_G"].mean() for s in SEEDS])
            key = f"e{e:g}_a{al:g}".replace(".", "")
            V[f"{key}_G"] = _f(g.mean())
            V[f"{key}_lo"] = _f(g.min())
            V[f"{key}_hi"] = _f(g.max())
    # 学习曲线上 15 万步处的评估回报（ε = 0.1）
    i150 = list(RUN0["eval_x"]).index(150_000)
    for al in ALPHA_LIST:
        V[f"ev150_a{al:g}".replace(".", "")] = _f(np.mean([_RES[(EPS0, al, s)]["eval_G"][i150] for s in SEEDS]))
    # 抖动：动作切换次数
    sw = {}
    for name, pol_fn in (("q", tour.greedy_policy(RUN0["Q"])), ("rule", tour.rule_policy)):
        n_sw = []
        for sd in tour.TEST_SEEDS[:20]:
            tr = tour.rollout(pol_fn, sd)
            n_sw.append(np.sum(np.diff(tr["a"]) != 0) / (len(tr["a"]) * 0.1))
        sw[name] = np.mean(n_sw)
    V["sw_q"], V["sw_rule"] = _f(sw["q"]), _f(sw["rule"])
    for k, lab in enumerate(SCEN_LABELS):
        V[f"scen{k + 1}"] = lab.split("：", 1)[1]
    # 四个回放场景里各位司机的回报（练习量 b 千步的 Q 司机：sq<场景>_<b>，规则：sr<场景>）
    for k, sd in enumerate(SCENARIO_SEEDS):
        V[f"sr{k + 1}"] = _f(tour.rollout(tour.rule_policy, sd)["G"])
        for b in BUDGETS:
            tr = tour.rollout(tour.greedy_policy(q_at(RUN0, b)), sd)
            V[f"sq{k + 1}_{b // 1000}"] = _f(tr["G"]) + ("（追尾）" if tr["collision"] else "")


_numbers()
