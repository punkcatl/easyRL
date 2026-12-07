"""页面库 rl_page / catalog / rl_map / build_index 的测试。"""
import os
import re

import pytest

import catalog
import rl_map
import rl_page as pp

PLAN_SLUGS = [
    "00_tour", "01_bandits", "02_mdp", "03_dynamic_programming", "04_monte_carlo", "05_td_learning",
    "06_nstep_eligibility", "07_function_approx", "08_dqn", "09_dqn_improvements", "10_reinforce",
    "11_actor_critic", "12_ppo", "13_ddpg_td3", "14_sac", "15_model_based", "16_imitation_offline",
    "17_rl_for_driving",
]


def test_catalog_slugs_fixed():
    assert [x.slug for x in catalog.all_lessons()] == PLAN_SLUGS
    for x in catalog.all_lessons():
        assert x.slug.startswith(x.num + "_")
        assert x.family in catalog.FAMILIES
    assert catalog.find_lesson("_demo_template").stage_key == "demo"


def test_plan_md_lists_all_slugs():
    plan = open(os.path.join(pp.ROOT_DIR, "docs", "PLAN.md"), encoding="utf-8").read()
    for slug in PLAN_SLUGS:
        assert slug in plan


def test_markdown_cjk_join_and_math():
    out = pp.render_markdown("第一行中文\n第二行中文，公式 $a_1 * b_2$ 不动。\n\n- 列表\n- 项")
    assert "第一行中文第二行中文" in out
    assert "$a_1 * b_2$" in out
    assert "<li>列表</li>" in out


def test_markdown_star_names():
    out = pp.render_markdown("A* 与 RRT* 搜索，*斜体* 保留。")
    assert "A*" in out and "RRT*" in out and "<em>斜体</em>" in out


def test_pseudo_indent_preserved():
    html = pp.Pseudo("for t:\n    x ← 1\n\t\ty").render(None)
    assert "&nbsp;&nbsp;&nbsp;&nbsp;x" in html
    assert "&nbsp;" * 8 + "y" in html


def test_read_snippet_python():
    code = pp.read_snippet("rlcourse/algos/_demo.py", snippet="eps-greedy")
    assert code.startswith("def run_eps_greedy")
    assert "snippet-" not in code
    with pytest.raises(ValueError):
        pp.read_snippet("rlcourse/algos/_demo.py", snippet="nope")


def test_rl_map_contains_all_lessons():
    svg = rl_map.render_map(current="08_dqn", href=lambda s: f"../{s}/index.html")
    assert svg.startswith("<svg") and svg.endswith("</svg>")
    assert svg.count("rlmap-pill") >= len(PLAN_SLUGS)
    assert len(re.findall(r'class="rlmap-pill[^"]*\bcur\b', svg)) == 1
    assert 'href="../08_dqn/index.html"' not in svg  # 当前课不链接自己


def test_param_grid_and_page_render(tmp_path):
    import numpy as np

    def compute(a, mode):
        x = np.arange(5)
        runs = np.vstack([x * a, x * a + 1])
        return {"curve": pp.band_data(x, runs), "metrics": {"终值": float(a * 4), "模式": mode}}

    grid = pp.ParamGrid([pp.Param("a", [1.0, 2.0], "a"), pp.Param("mode", ["x", "y"], "模式")], compute)
    assert len(grid.results) == 4
    fig = pp.make_figure("t", "环境步数", "回报")
    pp.add_band(fig, grid.source("curve"))
    from bokeh.layouts import row
    fig2 = pp.make_figure("t2")
    fig2.line([0, 1], [0, 1])
    page = pp.LessonPage("08_dqn", lead="测试", prerequisites=[("05 时序差分", "05_td_learning"), "Python"],
                         out_path=str(tmp_path / "index.html"))
    page.section("intuition", "直觉 $x$", pp.Callout("math", None, "小贴士"), pp.Cards([("a", "b")]))
    page.section("simulation", pp.Figure(grid.layout(row(fig, fig2))))
    page.section("exercises", pp.Answer("答案"), pp.Steps([("1", "x")]), pp.Code("print(1)"))
    path = page.write()
    text = open(path, encoding="utf-8").read()
    assert "rlmap" in text and "工程实践" in text and "数学小贴士" in text
    for ph in ("{{TITLE}}", "{{CONTENT}}", "{{HERO}}", "{{bokeh:"):
        assert ph not in text
    assert "GridPlot" in text  # 并排 figure 被换成 gridplot


def test_parallel_param_grid():
    def compute(a):
        return {"d": {"x": [a, a]}}

    g = pp.ParamGrid([pp.Param("a", [1, 2, 3], "a")], compute, workers=2)
    assert [g.results[(i,)]["d"]["x"][0] for i in range(3)] == [1, 2, 3]


def test_build_index(tmp_path, monkeypatch):
    import build_index

    monkeypatch.setattr(build_index, "SITE_DIR", str(tmp_path))
    out = build_index.build()
    text = open(out, encoding="utf-8").read()
    assert "从零开始" in text and "rlmap" in text
    for st in catalog.STAGES.values():
        assert st["name"] in text


def test_generated_pages_navigation_not_stale():
    """已生成的课程页里，导航（谱系图站牌、本阶段路线、前置知识、上一课/下一课）不能把已发布的课标成"即将推出"。

    页面是静态生成的：先生成的课若当时后面的课还没有 build_page.py，会留下过期的"即将推出"。失败时重新 make pages。
    """
    by_num = {x.num: x.slug for x in catalog.all_lessons()}
    all_done = all(catalog.lesson_available(s) for s in by_num.values())
    stale = []
    for les in catalog.all_lessons() + [catalog.find_lesson("_demo_template")]:  # 示例课首页有链接，也要检查
        path = os.path.join(catalog.lesson_dir(les.slug), "index.html")
        if not os.path.exists(path):
            continue
        text = open(path, encoding="utf-8").read()
        for num in re.findall(r'class="rlmap-pill[^"]*\bsoon\b[^"]*"><title>(\d+)', text):
            if catalog.lesson_available(by_num[num]):
                stale.append((les.slug, "谱系图", num))
        for m in re.finditer(r'<span class="(?:chip|pager-cell[^"]*) soon"[^>]*>(.*?)<span class="soon-tag">', text):
            nums = re.findall(r"\b(\d\d)\b", re.sub(r"<[^>]+>", " ", m.group(1)))
            if any(n in by_num and catalog.lesson_available(by_num[n]) for n in nums[:1]):
                stale.append((les.slug, "链接", nums[:1]))
        for num in re.findall(r'<li class="stop"><span class="stop-num">(\d+)</span>', text):
            if catalog.lesson_available(by_num[num]):
                stale.append((les.slug, "本阶段路线", num))
        if all_done and "虚线站牌即将推出" in text:
            stale.append((les.slug, "谱系图说明", "-"))
        for n1, n2 in re.findall(r"(\d\d)(?:–(\d\d))? 课即将推出", text):
            if catalog.lesson_available(by_num[n1]):
                stale.append((les.slug, "上一课/下一课", n1))
    assert not stale, f"导航过期，请重新生成这些页面：{stale}"
