"""RL 方法谱系图（内联 SVG）：问题设定 → 表格方法 → 值函数逼近 → 策略梯度 → Actor-Critic → 模型基/离线/模仿。

首页用它当课程路线图（每课一个"站牌"，已发布的可点击）；课程页面"地图定位"一节用它标出本课位置
（本课黄色高亮，所在分区描黄边，其余课程变淡）。颜色全部走 rl.css 里的 CSS 变量，深浅色自动切换。

    import rl_map
    svg = rl_map.render_map(current="08_dqn", href=lambda slug: f"../{slug}/index.html")
"""
from __future__ import annotations

import html
from typing import Callable, Optional

import catalog

W, H = 1000, 410
COL_W, COL_GAP, X0 = 145, 22, 10
BAND_Y, BAND_H = 44, 278
PILL_Y0, PILL_H, PILL_STEP = 122, 36, 48

#: 顶部括号：(起始列, 结束列, 文字)
BRACKETS = [
    (0, 0, "基础"),
    (1, 2, "值方法（value-based）"),
    (3, 4, "策略方法（policy-based）"),
    (5, 5, "进阶"),
]


def _col_x(i: int) -> float:
    return X0 + i * (COL_W + COL_GAP)


def _esc(s: str) -> str:
    return html.escape(s, quote=True)


def render_map(current: Optional[str] = None,
               href: Optional[Callable[[str], Optional[str]]] = None,
               available: Optional[Callable[[str], bool]] = None,
               title: str = "强化学习方法谱系与课程位置") -> str:
    """返回一段 <svg>。

    current：本课 slug（高亮）；None 表示首页模式（不高亮、不变淡）。
    href(slug)：返回链接地址或 None（不可点击）。
    available(slug)：课程是否已发布；未发布的站牌画成虚线。默认 catalog.lesson_available。
    """
    available = available or catalog.lesson_available
    fams = list(catalog.FAMILIES.items())
    by_family = {k: [] for k, _ in fams}
    for les in catalog.all_lessons():
        by_family[les.family].append(les)
    cur = catalog.find_lesson(current) if current else None
    cur_family = cur.family if cur and cur.stage_key != "demo" else None

    out = [
        f'<svg class="rlmap" viewBox="0 0 {W} {H}" role="img" aria-label="{_esc(title)}" '
        f'xmlns="http://www.w3.org/2000/svg">',
        f"<title>{_esc(title)}</title>",
        '<defs><marker id="rlmap-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" '
        'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" class="rlmap-head"/>'
        "</marker></defs>",
    ]

    # 顶部括号
    for a, b, text in BRACKETS:
        x1, x2 = _col_x(a) + 6, _col_x(b) + COL_W - 6
        out.append(
            f'<path class="rlmap-bracket" d="M{x1:.0f},36 L{x1:.0f},29 L{x2:.0f},29 L{x2:.0f},36"/>'
            f'<text class="rlmap-bracket-label" x="{(x1 + x2) / 2:.0f}" y="20" text-anchor="middle">'
            f"{_esc(text)}</text>"
        )

    # 列之间的箭头（标题高度）
    for i in range(len(fams) - 1):
        xa, xb = _col_x(i) + COL_W + 3, _col_x(i + 1) - 3
        out.append(f'<path class="rlmap-arrow" d="M{xa:.0f},80 L{xb:.0f},80" marker-end="url(#rlmap-arrow)"/>')

    # 值函数逼近 → Actor-Critic 的"Q 评论家"弧线
    keys = [k for k, _ in fams]
    ca = _col_x(keys.index("approx")) + COL_W / 2
    cb = _col_x(keys.index("ac")) + COL_W / 2
    yb = BAND_Y + BAND_H
    out.append(
        f'<path class="rlmap-arrow" d="M{ca:.0f},{yb + 2} C{ca:.0f},{yb + 52} {cb:.0f},{yb + 52} {cb:.0f},{yb + 4}" '
        f'marker-end="url(#rlmap-arrow)"/>'
        f'<text class="rlmap-note" x="{(ca + cb) / 2:.0f}" y="{yb + 72}" text-anchor="middle">'
        "Q 评论家：DDPG / TD3 / SAC 沿用 DQN 的经验回放与目标网络</text>"
    )

    # 各列
    for i, (key, fam) in enumerate(fams):
        x = _col_x(i)
        band_cls = "rlmap-band" + (" cur" if key == cur_family else "")
        out.append(f'<rect class="{band_cls}" x="{x}" y="{BAND_Y}" width="{COL_W}" height="{BAND_H}" rx="12"/>')
        out.append(f'<text class="rlmap-fam" x="{x + COL_W / 2:.1f}" y="{BAND_Y + 32}" text-anchor="middle">'
                   f'{_esc(fam["title"])}</text>')
        out.append(f'<text class="rlmap-sub" x="{x + COL_W / 2:.1f}" y="{BAND_Y + 53}" text-anchor="middle">'
                   f'{_esc(fam["sub"])}</text>')
        out.append(f'<path class="rlmap-rule" d="M{x + 14},{BAND_Y + 66} L{x + COL_W - 14},{BAND_Y + 66}"/>')
        for j, les in enumerate(by_family[key]):
            y = PILL_Y0 + j * PILL_STEP
            cls = ["rlmap-pill"]
            if cur is not None:
                cls.append("cur" if les.slug == cur.slug else "dim")
            if not available(les.slug):
                cls.append("soon")
            if les.star:
                cls.append("star")
            label = (f'<tspan class="n">{_esc(les.num)}</tspan>'
                     f'<tspan dx="6">{_esc(les.short)}</tspan>')
            g = (f'<g class="{" ".join(cls)}"><title>{_esc(les.num + " " + les.title)}</title>'
                 f'<rect x="{x + 10}" y="{y}" width="{COL_W - 20}" height="{PILL_H}" rx="8"/>'
                 f'<text x="{x + COL_W / 2:.1f}" y="{y + PILL_H / 2 + 5:.1f}" text-anchor="middle">{label}</text></g>')
            link = href(les.slug) if href else None
            if link and (cur is None or les.slug != cur.slug):
                g = f'<a href="{_esc(link)}">{g}</a>'
            out.append(g)
    out.append("</svg>")
    return "".join(out)


if __name__ == "__main__":  # 快速预览：python site/rl_map.py > /tmp/map.svg
    print(render_map(current="08_dqn"))
