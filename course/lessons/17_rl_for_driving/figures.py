"""第 17 课的交互图。训练/评估都在 experiments.py（带缓存），这里只取结果作图。"""
from __future__ import annotations

import numpy as np
from bokeh.layouts import column, row
from bokeh.models import (ColumnDataSource, CustomJS, FactorRange, HoverTool, Label, LabelSet, Range1d, Span,
                          Whisker)
from bokeh.transform import factor_cmap

import experiments as E
import rl_page as pp
from rlcourse.algos import driving as D
from rlcourse.common import cached

C = pp.COLORS
LANE_W = 1.0


def _pct(x):
    return f"{x * 100:.0f}%"


def _rng(t, scale=1.0, fmt="{:.1f}"):
    m, lo, hi = t
    return f"{fmt.format(m * scale)}（{fmt.format(lo * scale)}～{fmt.format(hi * scale)}）"


def _add_band(fig, source, **kw):
    """pp.add_band + 两条透明线（lo、hi）：Band 是注解，不参与自动量程，不加的话范围带超出均值线的部分会被裁掉。"""
    pp.add_band(fig, source, **kw)
    if isinstance(source, dict):
        source = ColumnDataSource(data=source)
    for col in ("lo", "hi"):
        fig.line("x", col, source=source, line_alpha=0.0)


def _rng_pct(t):
    m, lo, hi = t
    return f"{m * 100:.0f}%（{lo * 100:.0f}～{hi * 100:.0f}%）"


# =============================================================================
# 理论配图
# =============================================================================
def fig_survival():
    """每步平均奖励 r̄ → "安全开到底"的折扣回报；与 −w_c 比较。"""
    gamma, T = E.LANE_CFG.gamma, E.LANE_PARAMS.horizon
    rb = np.linspace(-1.0, 1.0, 81)
    vs = np.array([D.survival_value(r, gamma, T) for r in rb])
    f = pp.make_figure("现在撞车 vs 一直安全开到底（γ = 0.95，剩余 80 步）", "每步平均奖励 r̄",
                       "折扣回报", height=300)
    f.line(rb, vs, color=C["primary"], line_width=2.5, legend_label="安全开到底：r̄(1−γ^T)/(1−γ)")
    for wc, col in ((0.0, C["danger"]), (5.0, C["accent"]), (50.0, C["muted"])):
        f.line([rb[0], rb[-1]], [-wc, -wc], color=col, line_dash="dashed", line_width=2,
               legend_label=f"现在撞车：−w_c = −{wc:g}" if wc else "现在撞车：−w_c = 0")
    f.legend.location = "bottom_right"      # 左上是 r̄ < 0 的关键区域，图例放那里会盖住 −w_c = 0 的虚线
    f.y_range = Range1d(-55, 22)
    return f


def fig_min_ttc():
    cl = np.linspace(0, 15, 61)
    f = pp.make_figure("刚好来得及刹停所需的 TTC", "追近速度 Δv [m/s]", "所需 TTC [s]", height=300)
    for (ab, tr), col in zip(((6.0, 0.5), (3.0, 0.5), (6.0, 1.0)), (C["primary"], C["danger"], C["accent"])):
        f.line(cl, [D.min_safe_ttc(c, ab, tr) for c in cl], color=col, line_width=2.4,
               legend_label=f"制动 {ab:g} m/s²，反应 {tr:g} s")
    f.legend.location = "top_left"
    return f


# =============================================================================
# 交互 1：奖励方案 × 安全层 → 行为与指标
# =============================================================================
def _bird_data(traj):
    """轨迹 → 鸟瞰回放所需的扁平数据。车道 0（最左）画在最上面。"""
    n = len(traj["t"])
    fx, fy, ff = [], [], []
    for k in range(n):
        cars = traj["cars"][k]
        m = (cars[:, 1] > -60) & (cars[:, 1] < 160)
        fx += list(cars[m, 1])
        fy += list(2 - cars[m, 0])
        ff += [k] * int(m.sum())
    lanes = np.asarray(traj["lane"], dtype=float)
    ov = list(traj["override"]) + [False]
    last = "碰撞" if traj["collision"] else "回合结束"          # 最后一帧之后没有动作
    ego = {"x": np.zeros(n), "y": 2 - lanes, "t": np.asarray(traj["t"]), "v": np.asarray(traj["v"]),
           "f": np.arange(n), "act": [D.ACTION_NAMES[a] for a in traj["act"]] + [last],
           "ov": ["安全层改写" if o else "" for o in ov]}
    return {"cars": {"x": fx, "y": fy, "f": ff}, "ego": ego,
            "ovpts": {"t": [ego["t"][k] for k in range(n - 1) if ov[k]],
                      "v": [ego["v"][k] for k in range(n - 1) if ov[k]]},
            "crash": {"t": [ego["t"][-1]] if traj["collision"] else [],
                      "v": [ego["v"][-1]] if traj["collision"] else []}}


def fig_reward_grid():
    def compute(preset, ttc):
        t = E.TTCS[E.TTC_LABELS.index(ttc)]
        s = E.lane_summary(preset, t)
        cur = E.lane_curves(preset)
        bird = _bird_data(s["traj"])
        return {
            **bird,
            "col": pp.band_data(cur["step"], cur["collision"] * 100),
            "spd": pp.band_data(cur["step"], cur["speed"]),
            "metrics": {
                "碰撞率": _rng_pct(s["collision"]), "平均车速 m/s": _rng(s["speed"]),
                "jerk 均方根 m/s³": _rng(s["jerk_rms"]), "换道 次/分钟": _rng(s["lane_per_min"]),
                "安全层改写": _pct(s["override"][0]),
            },
        }

    grid = pp.ParamGrid([
        pp.Param("preset", E.PRESET_NAMES, "奖励方案", default=E.PRESET_NAMES[0]),
        pp.Param("ttc", E.TTC_LABELS, "安全层 TTC 阈值", default="关"),
    ], compute)

    cars_full, ego_full = grid.source("cars"), grid.source("ego")
    cars_now = ColumnDataSource({"x": [], "y": []})
    ego_now = ColumnDataSource({k: [v[0]] for k, v in ego_full.data.items()})
    fb = pp.make_figure("鸟瞰回放（以自车为原点；场景 = 评估场景 #1，seed 0 的策略）", "相对自车的纵向距离 [m]", "",
                        height=200, x_range=(-60, 160), y_range=(-0.6, 2.6), tools="save")
    for yl in (-0.5, 0.5, 1.5, 2.5):
        fb.add_layout(Span(location=yl, dimension="width", line_color="#B7BEC8",
                           line_dash="solid" if yl in (-0.5, 2.5) else "dashed", line_width=1.5))
    fb.rect("x", "y", width=5.0, height=0.5, source=cars_now, fill_color=C["muted"], line_color="#4B5563")
    fb.rect("x", "y", width=5.0, height=0.5, source=ego_now, fill_color=C["primary"], line_color="#0B3D44",
            line_width=2)
    fb.add_layout(LabelSet(x="x", y="y", text="act", source=ego_now, y_offset=14, text_font_size="11px",
                           text_align="center", text_color=C["primary"]))
    fb.add_layout(LabelSet(x="x", y="y", text="ov", source=ego_now, y_offset=-26, text_font_size="11px",
                           text_align="center", text_color=C["danger"]))
    fb.yaxis.ticker = [0, 1, 2]
    fb.yaxis.major_label_overrides = {0: "右车道", 1: "中间车道", 2: "左车道"}
    fb.ygrid.visible = False

    fv = pp.make_figure("自车车速（红叉 = 碰撞，黄点 = 安全层改写了动作）", "时间 [s]", "车速 [m/s]", height=220,
                        y_range=(14, 31))
    fv.line("t", "v", source=ego_full, color=C["primary"], line_width=2)
    fv.scatter("t", "v", source=grid.source("ovpts"), size=7, color=C["accent"])
    fv.scatter("t", "v", source=grid.source("crash"), size=16, marker="x", color=C["danger"], line_width=3)
    fv.scatter("t", "v", source=ego_now, size=10, color=C["primary"], line_color="white")

    player = pp.playback(ego_full, ego_now, columns=("x", "y", "t", "v", "act", "ov"), interval_ms=180,
                         label="决策步（0.5 s/步）")
    slider = player.children[1]
    upd = CustomJS(args=dict(full=cars_full, now=cars_now, slider=slider), code="""
const i = Math.round(slider.value);
const f = full.data.f, x = full.data.x, y = full.data.y;
const nx = [], ny = [];
for (let k = 0; k < f.length; k++) { if (f[k] == i) { nx.push(x[k]); ny.push(y[k]); } }
now.data = {x: nx, y: ny};
""")
    slider.js_on_change("value", upd)
    cars_full.js_on_change("data", upd)
    d0 = cars_full.data
    cars_now.data = {"x": [x for x, f in zip(d0["x"], d0["f"]) if f == 0],
                     "y": [y for y, f in zip(d0["y"], d0["f"]) if f == 0]}

    fc = pp.make_figure("训练中：贪心策略的碰撞率", "环境步数", "碰撞率 [%]（10 个场景）", height=230,
                        y_range=(-3, 103))
    pp.add_band(fc, grid.source("col"), color=C["danger"], legend_label="3 个 seed 均值（带：最小~最大）")
    fs = pp.make_figure("训练中：贪心策略的平均车速", "环境步数", "m/s", height=230)
    _add_band(fs, grid.source("spd"), color=C["primary"])
    return column(grid.controls(ncols=2), fb, player, fv, row(fc, fs, sizing_mode="stretch_width"),
                  sizing_mode="stretch_width")


def fig_ttc_sweep():
    """不同策略 × TTC 阈值的碰撞率与车速（3 seed 均值，误差线 = 范围）。"""
    who = [E.RULE, E.PRESET_NAMES[0], E.PRESET_NAMES[1], E.PRESET_NAMES[2], E.PRESET_NAMES[3], E.PRESET_NAMES[5]]
    names = ["规则司机", "① 基准", "② 碰撞罚太轻", "③ 正向不罚碰撞", "④ 负向不罚碰撞", "⑥ 奖励换道"]
    fc = pp.make_figure("碰撞率 vs 安全层阈值", "TTC 阈值", "碰撞率 [%]", height=300,
                        x_range=FactorRange(*E.TTC_LABELS))
    fs = pp.make_figure("平均车速 vs 安全层阈值", "TTC 阈值", "m/s", height=300,
                        x_range=FactorRange(*E.TTC_LABELS))
    for p, nm, col in zip(who, names, pp.PALETTE):
        S = [E.lane_summary(p, t) for t in E.TTCS]
        src = ColumnDataSource({"x": E.TTC_LABELS, "c": [s["collision"][0] * 100 for s in S],
                                "clo": [s["collision"][1] * 100 for s in S],
                                "chi": [s["collision"][2] * 100 for s in S],
                                "v": [s["speed"][0] for s in S]})
        fc.line("x", "c", source=src, color=col, line_width=2.2, legend_label=nm)
        fc.scatter("x", "c", source=src, color=col, size=7)
        fc.add_layout(Whisker(base="x", lower="clo", upper="chi", source=src, line_color=col,
                              upper_head=None, lower_head=None))
        fs.line("x", "v", source=src, color=col, line_width=2.2)
        fs.scatter("x", "v", source=src, color=col, size=7)
    fc.legend.location = "top_right"
    return row(fc, fs, sizing_mode="stretch_width")


def fig_huber():
    f = pp.make_figure("同一套奖励（碰撞 50），只换损失函数", "环境步数", "碰撞率 [%]", height=280, y_range=(-3, 103))
    for kind, nm, col in (("main", "均方误差 MSE（本课默认）", C["primary"]), ("huber", "Huber 损失（κ = 1）", C["danger"])):
        cur = E.lane_curves(E.PRESET_NAMES[0], kind)
        pp.add_band(f, pp.band_data(cur["step"], cur["collision"] * 100), color=col, legend_label=nm)
    return f


# =============================================================================
# 交互 3：跟车 RL + MPC 混合
# =============================================================================
MODE_OF = {m: v[1] for m, v in E.CAR_METHODS.items() if v[0] == "rl"}


def fig_hybrid():
    steps = E.car_curves("pure")["step"]

    def compute(method, plant):
        s = E.car_summary(method, plant)
        tr = s["traj"]
        kind = E.CAR_METHODS[method][0]
        if kind == "rl":
            cur = E.car_curves(MODE_OF[method])
            curve = pp.band_data(steps, np.maximum(cur["return"], -200.0))
            tc = cur["train_collisions"]
            tcol = f"{tc.mean():.0f}（{tc.min()}～{tc.max()}）"
        else:
            nom = E.car_curve_ref(method)            # 与 RL 学习曲线同一批 5 个场景
            curve = pp.band_data(steps, np.full((1, len(steps)), nom))
            tcol = "不需要训练"
        return {
            "traj": {"t": tr["t"], "gap": tr["gap"], "gap_des": tr["gap_des"], "a": tr["a"],
                     "v": tr["v_ego"], "vl": tr["v_lead"]},
            "curve": curve,
            "metrics": {"评估回报": _rng(s["return"]), "碰撞率": _rng_pct(s["collision"]),
                        "jerk 均方根 m/s³": _rng(s["jerk_rms"], fmt="{:.2f}"),
                        "间距误差 RMS m": _rng(s["gap_rmse"], fmt="{:.2f}"),
                        "训练中碰撞次数": tcol},
        }

    grid = pp.ParamGrid([
        pp.Param("method", list(E.CAR_METHODS), "控制方法", default="残差 RL（MPC + SAC 修正）"),
        pp.Param("plant", E.PLANT_NAMES, "被控车辆（测试条件）", default=E.PLANT_NAMES[0]),
    ], compute)
    tr = grid.source("traj")
    fg = pp.make_figure("间距（评估场景 #1）", "时间 [s]", "m", height=250)
    fg.line("t", "gap_des", source=tr, color=C["accent"], line_dash="dashed", line_width=2, legend_label="期望间距")
    fg.line("t", "gap", source=tr, color=C["primary"], line_width=2.2, legend_label="实际间距")
    fg.add_layout(Span(location=0, dimension="width", line_color=C["danger"], line_width=1.5))
    fg.legend.location = "top_left"
    fa = pp.make_figure("实际加速度", "时间 [s]", "m/s²", height=250, y_range=(-5.5, 2.5))
    fa.line("t", "a", source=tr, color=C["primary"], line_width=1.8)
    fc = pp.make_figure("学习曲线（名义环境，5 个场景；回报低于 −200 的截在 −200）", "环境步数", "评估回报",
                        height=260)
    _add_band(fc, grid.source("curve"), color=C["primary"], legend_label="3 个 seed 均值（带：最小~最大）")
    ref = E.car_curve_ref("舒适型 MPC（RL 的底座）")    # 同一批 5 个场景上的舒适型 MPC
    fc.add_layout(Span(location=ref, dimension="width", line_color=C["muted"], line_dash="dashed", line_width=2))
    # Span 不参与自动量程：选 ACC / 调好的 MPC（回报约 −7）时纵轴只围着那条水平线，参照线会跑出画面；加一条透明线把它纳入量程
    # 选“舒适型 MPC”时曲线就是这条参照线本身，量程会塌缩成 1e-6 宽（刻度 −16.4328786…）；再撑开 ±2
    fc.line([steps[0], steps[-1]], [ref - 2.0, ref + 2.0], line_alpha=0.0)
    fc.add_layout(Label(x=steps[0], y=ref, text="舒适型 MPC（同一批场景）", text_font_size="11px",
                        text_color="#6C7787", text_align="left", y_offset=4))
    fc.legend.location = "bottom_right"
    return column(grid.controls(ncols=2), row(fg, fa, sizing_mode="stretch_width"), fc,
                  sizing_mode="stretch_width")


def weights_trace():
    """"RL 调 MPC 权重"（seed 0）在评估场景 #1 上每一步选的权重倍率。"""
    def fn():
        out = E.car_run("weights", E.SEEDS[0])
        pol = D.load_car_policy(out["actor"], "weights", E.SAC_CFG.hidden)
        env = D.HybridCarEnv("weights", D.Plant())
        obs, info = env.reset(seed=D.EVAL_SEED)
        rec = {k: [] for k in ("t", "qe", "r", "gap_err", "dv")}
        done = False
        while not done:
            u = np.clip(pol(obs), -1, 1)
            rec["qe"].append(10 ** u[0])
            rec["r"].append(10 ** u[1])
            obs, r, term, trunc, info = env.step(u)
            rec["t"].append(info["t"])
            rec["gap_err"].append(info["gap"] - info["gap_des"])
            rec["dv"].append(info["v_lead"] - info["v_ego"])
            done = term or trunc
        return {k: np.asarray(v) for k, v in rec.items()}
    return cached(E.SLUG, "weights_trace", fn, version=E.VERSION, cfg=E.SAC_CFG.__repr__())


def fig_weights_trace():
    d = weights_trace()
    f1 = pp.make_figure("RL 选的权重倍率（对数轴）", "时间 [s]", "倍率", height=250, y_axis_type="log")
    f1.line(d["t"], d["qe"], color=C["primary"], line_width=2, legend_label="跟踪权重 q_e 倍率")
    f1.line(d["t"], d["r"], color=C["accent"], line_width=2, legend_label="平顺权重 r_a, r_j 倍率")
    f1.legend.location = "bottom_left"
    f2 = pp.make_figure("同一时刻的跟车状态", "时间 [s]", "", height=250)
    f2.line(d["t"], d["dv"], color=C["danger"], line_width=2, legend_label="相对速度 Δv [m/s]")
    f2.line(d["t"], d["gap_err"], color=C["muted"], line_width=2, legend_label="间距误差 e [m]")
    f2.legend.location = "bottom_left"
    return row(f1, f2, sizing_mode="stretch_width")


# =============================================================================
# highway-env 对照
# =============================================================================
def fig_highway():
    pols = list(E.HW_POLICIES)
    envs = ["本课轻量环境", "highway-env"]
    x = [(p, e) for p in pols for e in envs]
    rows = {"x": x, "c": [], "clo": [], "chi": [], "v": [], "vlo": [], "vhi": [], "env": []}
    for p in pols:
        for e in envs:
            s = E.light_summary(p) if e == envs[0] else E.hw_summary(p)
            rows["c"].append(s["collision"][0] * 100)
            rows["clo"].append(s["collision"][1] * 100)
            rows["chi"].append(s["collision"][2] * 100)
            rows["v"].append(s["speed"][0])
            rows["vlo"].append(s["speed"][1])
            rows["vhi"].append(s["speed"][2])
            rows["env"].append(e)
    src = ColumnDataSource(rows)
    cmap = factor_cmap("x", palette=[C["primary"], C["accent"]], factors=envs, start=1, end=2)
    c_top = max(max(rows["chi"]), max(rows["c"]))            # Whisker 不参与自动量程，手动包含范围上端
    f1 = pp.make_figure("碰撞率", "", "%", height=320, x_range=FactorRange(*x),
                        y_range=(0, max(5.0, 1.12 * c_top)))
    f1.vbar(x="x", top="c", width=0.85, source=src, fill_color=cmap, line_color=None)
    f1.add_layout(Whisker(base="x", lower="clo", upper="chi", source=src, line_color="#3A4554"))
    f2 = pp.make_figure("平均车速", "", "m/s", height=320, x_range=FactorRange(*x), y_range=(15, 30))
    f2.vbar(x="x", top="v", bottom=15, width=0.85, source=src, fill_color=cmap, line_color=None)
    f2.add_layout(Whisker(base="x", lower="vlo", upper="vhi", source=src, line_color="#3A4554"))
    for f in (f1, f2):
        f.xaxis.major_label_orientation = 0.9
        # 组名（策略名）也斜着写：横着写时相邻组名在中等宽度下就连成一串，手机宽度下完全重叠
        f.xaxis.group_label_orientation = 0.5
        f.xaxis.major_label_text_font_size = "9px"
        f.xaxis.group_text_font_size = "10.5px"
        f.xgrid.visible = False
        f.add_tools(HoverTool(tooltips=[("", "@x"), ("碰撞率", "@c{0.0}%"), ("车速", "@v{0.0} m/s")]))
    return column(f1, f2, sizing_mode="stretch_width")
