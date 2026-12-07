"""生成首页 site/index.html：RL 方法谱系路线图 + 按 catalog 阶段分组的课程导航。

运行：python site/build_index.py   （或 make index）
"""
import html
import os
import sys

SITE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SITE_DIR)
sys.path.insert(0, SITE_DIR)

import catalog  # noqa: E402
import rl_map  # noqa: E402

BRAND = "easyRL 强化学习"


def rel(path):
    return os.path.relpath(os.path.join(ROOT_DIR, path), SITE_DIR).replace(os.sep, "/")


def lesson_href(slug):
    return rel(f"lessons/{slug}/index.html")


def build():
    lessons = catalog.all_lessons()
    total = len(lessons)
    ready = sum(1 for x in lessons if catalog.lesson_ready(x.slug))
    stars = sum(1 for x in lessons if x.star)

    stages_html = []
    for key, st in catalog.STAGES.items():
        cards = []
        for num, slug, title, star, _fam, _short in st["lessons"]:
            star_html = f'<span class="star">{catalog.STAR_LABEL}</span>' if star else ""
            if catalog.lesson_ready(slug):
                cards.append(
                    f'<a class="lesson-card ready" href="{lesson_href(slug)}">'
                    f'<span class="num">{num}</span><span class="t">{html.escape(title)}</span>'
                    f'<span class="meta"><span class="ready-tag">可阅读</span>{star_html}</span></a>'
                )
            else:
                cards.append(
                    f'<div class="lesson-card soon"><span class="num">{num}</span>'
                    f'<span class="t">{html.escape(title)}</span>'
                    f'<span class="meta"><span>即将推出</span>{star_html}</span></div>'
                )
        stages_html.append(
            f'<section class="stage" id="stage-{key}"><header class="stage-head">'
            f'<div class="stage-key" aria-hidden="true">{key}</div>'
            f'<h2>阶段 {key}：{html.escape(st["name"])}</h2><p>{html.escape(st["blurb"])}</p></header>'
            f'<div class="lesson-cards">{"".join(cards)}</div></section>'
        )

    # "从零开始"入口：已发布课程按目录顺序串起来
    ready_list = [x for x in lessons if catalog.lesson_ready(x.slug)]
    if ready_list:
        first = ready_list[0]
        order = " → ".join(f'<a href="{lesson_href(x.slug)}">{html.escape(x.num)}</a>' for x in ready_list)
        start_block = (
            f'<a class="start-cta" href="{lesson_href(first.slug)}"><span class="start-label">从零开始</span>'
            f'<span class="start-title">{html.escape(first.num)} {html.escape(first.title)}</span></a>'
            f'<p class="start-order">然后按顺序往下读（{order}）。每课末尾的"下一课"会带你走到下一篇已发布的课程。</p>'
        )
    else:
        start_block = ('<div class="start-cta soon"><span class="start-label">从零开始</span>'
                       '<span class="start-title">00 课程导览（即将推出）</span></div>')

    demo_link = ""
    if catalog.lesson_ready(catalog.DEMO_LESSON[1]):
        demo_link = (f'<p class="demo-link">想先看看一篇课程长什么样？打开'
                     f'<a href="{lesson_href(catalog.DEMO_LESSON[1])}">页面模板示例</a>。</p>')

    svg = rl_map.render_map(current=None,
                            href=lambda s: lesson_href(s) if catalog.lesson_ready(s) else None,
                            available=catalog.lesson_ready)

    page = f"""<!DOCTYPE html>
<html lang="zh-CN" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{BRAND}：面向 PnC 工程师的零基础课程</title>
<script>(function(){{try{{var t=localStorage.getItem('rl-theme');if(t)document.documentElement.setAttribute('data-theme',t);}}catch(e){{}}}})();</script>
<link rel="stylesheet" href="{rel('site/vendor/katex/katex.min.css')}">
<link rel="stylesheet" href="static/rl.css">
</head>
<body class="page-home">
<header class="topbar">
  <a class="brand" href="index.html"><span class="brand-mark" aria-hidden="true"></span>{BRAND}</a>
  <nav class="crumbs" aria-label="位置"><span>全部课程</span></nav>
  <button class="theme-toggle" type="button" aria-label="切换深浅色"><span class="icon-sun"></span><span class="icon-moon"></span></button>
</header>
<main class="home-main">
  <section class="home-hero rl-home-hero">
    <div class="home-hero-text">
      <h1>从多臂赌博机走到能上车讨论的强化学习</h1>
      <p>面向零基础读者的强化学习课程，读者设定是自动驾驶规划控制（PnC）工程师。每一课都包含原理推导、可运行的 Python 实现、小规模实验，以及可以拖动滑块调参的交互页面。</p>
      <p>页面里的每条训练曲线都由仓库中的代码真实训练得到，并用多个随机种子的"均值 ± 范围"展示：RL 的结果天生带随机性，只看一条曲线会骗人。标 ★ 的方法在工业界真实在用或常作基线，会讲得更细。</p>
      <p>我们会反复和经典 PnC 对照：同一个跟车问题，PID、LQR、MPC 怎么做，RL 又怎么做；什么时候该用 RL，什么时候不该。</p>
    </div>
    <div class="home-hero-side">
      {start_block}
      {demo_link}
      <div class="home-stats">
        <div><b>{ready}</b><span>篇可阅读</span></div>
        <div><b>{total}</b><span>篇课程规划</span></div>
        <div><b>{stars}</b><span>个工业常用方法 ★</span></div>
      </div>
    </div>
  </section>
  <section class="home-roadmap">
    <header><h2>路线图：强化学习方法谱系</h2>
    <p>从左到右，方法从"把每个状态的价值记在表里"，走到"用神经网络近似价值"，再到"直接优化策略"，最后利用模型、离线数据和人类示范。每个站牌是一课；{'站牌可点击。' if ready == total else '实线站牌可点击，虚线站牌即将推出。'}</p></header>
    <figure class="rl-roadmap home">{svg}</figure>
  </section>
  {"".join(stages_html)}
</main>
<footer class="site-footer">easyRL 强化学习课程：面向 PnC 工程师的零基础 RL 教程。本站可离线打开。</footer>
<script src="static/rl.js"></script>
</body>
</html>
"""
    out = os.path.join(SITE_DIR, "index.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"[build_index] wrote site/index.html ({ready}/{total} lessons ready)")
    return out


if __name__ == "__main__":
    build()
