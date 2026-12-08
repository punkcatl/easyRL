"""rl_page：easyRL 强化学习课程页面构建库（由 classic-pnc 的 pnc_page 改造，API 保持一致）。

一篇课程 = 8 个固定小节（地图定位、直觉、原理、算法与实现、交互仿真、调参与失效模式、
工程实践、练习与延伸阅读）。课程的 build_page.py 只需要：

    import os, sys
    COURSE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    sys.path.insert(0, os.path.join(COURSE, "site"))
    import rl_page as pp                 # 导入时会把 course/ 加进 sys.path，可直接 import rlcourse

    page = pp.LessonPage("08_dqn", lead="……", prerequisites=[("05 时序差分", "05_td_learning")])
    page.section("intuition", "Markdown 正文，支持 $x$ 与 $$x$$ 公式", pp.Callout("tip", "提示", "……"))
    page.section("algorithm", pp.CodeFile("rlcourse/algos/dqn.py", snippet="update"))
    page.section("simulation", pp.Figure(layout, caption="……"))
    page.write()                         # -> lessons/08_dqn/index.html

块（block）类型：str（Markdown）、Markdown、Html、Callout、Cards、Answer、Figure、
CodeFile、Code、Pseudo、Image、Steps。参数网格交互见 ParamGrid；多 seed 曲线见 add_band；
时间回放见 playback。所有路径（CodeFile、Image）都相对 course/ 目录。
"""
from __future__ import annotations

import html
import itertools
import json
import os
import re
import sys
from collections import OrderedDict
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import markdown as _markdown

SITE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SITE_DIR)          # course/
for _p in (SITE_DIR, ROOT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import catalog  # noqa: E402
import rl_map  # noqa: E402

BRAND = "easyRL 强化学习"

# ---------------------------------------------------------------------------
# Markdown + 公式
# ---------------------------------------------------------------------------

_MATH_RE = re.compile(
    r"(\$\$.+?\$\$|\\\[.+?\\\]|\\\(.+?\\\)|(?<![\\$])\$(?!\s)[^$\n]+?(?<!\s)\$(?!\d))",
    re.S,
)
_FENCE_RE = re.compile(r"(^```.*?^```[ \t]*$|^~~~.*?^~~~[ \t]*$)", re.S | re.M)
_INLINE_CODE_RE = re.compile(r"(`+)(.+?)\1", re.S)
# 中文段落里的源码换行：浏览器会把「中文 + 换行 + 中文」渲染成一个多余的空格。
# 「中文字符/全角标点 + 换行 + 普通续行」接成一行；列表、表格、标题、引用、HTML、
# 缩进代码和 $$ 公式块开头的行不动。代码块与行内代码在调用前已被藏起。
_CJK_JOIN_RE = re.compile(
    r"([\u2e80-\u9fff\uff00-\uffef\u3000-\u303f\u2014\u201c\u201d])\n[ \t]*"
    r"(?!\$\$)(?![\s\-|>#*+<]|\d+[.)] )"
)



def _cjk_join(text: str) -> str:
    """把中文段落的源码换行接起来（标题行、表格行之后的换行保留）。"""

    def join(m):
        line_start = text.rfind("\n", 0, m.start()) + 1
        if text[line_start:m.start()].lstrip().startswith(("#", "|")):
            return m.group(0)
        return m.group(1)

    return _CJK_JOIN_RE.sub(join, text)

def _dedent(text: str) -> str:
    import textwrap

    return textwrap.dedent(text).strip("\n")


# 「A*」「ARA*」「RRT*」里紧跟大写字母的星号会被 Markdown 当成斜体 / 粗体标记。
# 公式和代码已先藏起；已有的 *斜体*（如参考文献里的 *IEEE IV*）原样保留，
# 其余「大写字母 + *」转义成字面星号，「大写字母 + ***」（粗体包住的 A*）转成 \***。
_ITALIC_SPAN_RE = re.compile(r"(?<![\w*\\])\*(?=[^\s*])(?:\\\*|[^*\n])+?(?<=[^\s\\])\*(?![\w*])")


def _escape_star_names(text: str) -> str:
    spans: List[str] = []

    def keep(m):
        spans.append(m.group(0))
        return f"\x02{len(spans) - 1}\x02"

    text = _ITALIC_SPAN_RE.sub(keep, text)
    text = re.sub(r"(?<=[A-Z])\*\*\*(?!\*)", r"\\***", text)
    text = re.sub(r"(?<=[A-Z])\*(?!\*)", r"\\*", text)
    return re.sub("\x02(\\d+)\x02", lambda m: spans[int(m.group(1))], text)


def render_markdown(text: str) -> str:
    """Markdown -> HTML，保护 $..$ / $$..$$ 公式不被 Markdown 改写。

    公式原样保留在 HTML 中，由页面里的 KaTeX auto-render 渲染。
    """
    text = _dedent(text)
    stash: List[str] = []

    def keep(m):
        stash.append(m.group(0))
        return f"\x00{len(stash) - 1}\x00"

    # 代码块/行内代码里的 $ 不是公式：先整体藏起来
    text = _FENCE_RE.sub(keep, text)
    text = _INLINE_CODE_RE.sub(keep, text)
    text = _cjk_join(text)
    code_count = len(stash)
    math_start = len(stash)

    def keep_math(m):
        stash.append(html.escape(m.group(0), quote=False))
        return f"\x01{len(stash) - 1}\x01"

    text = _MATH_RE.sub(keep_math, text)
    text = _escape_star_names(text)
    # 还原代码让 markdown 处理（代码内部会被正确转义）
    text = re.sub("\x00(\\d+)\x00", lambda m: stash[int(m.group(1))], text)
    out = _markdown.markdown(
        text,
        extensions=["tables", "fenced_code", "sane_lists", "attr_list", "def_list"],
        output_format="html5",
    )
    out = re.sub("\x01(\\d+)\x01", lambda m: stash[int(m.group(1))], out)
    # 单独成段的 $$..$$ 包一层，便于样式（横向滚动）
    out = re.sub(r"<p>\s*(\$\$.+?\$\$)\s*</p>", r'<div class="math-display">\1</div>', out, flags=re.S)
    del code_count, math_start
    return out


# ---------------------------------------------------------------------------
# 块（block）
# ---------------------------------------------------------------------------


class Block:
    """页面内容块基类。render(ctx) 返回 HTML。"""

    def render(self, ctx: "_RenderContext") -> str:  # pragma: no cover
        raise NotImplementedError


class Markdown(Block):
    def __init__(self, text: str):
        self.text = text

    def render(self, ctx):
        return render_markdown(self.text)


class Html(Block):
    """原样插入的 HTML。"""

    def __init__(self, raw: str):
        self.raw = raw

    def render(self, ctx):
        return self.raw


_CALLOUT_KINDS = {
    "note": "说明",
    "tip": "直觉",
    "warn": "注意",
    "key": "要点",
    "prod": "工程经验",
    "math": "数学小贴士",
}


class Callout(Block):
    """提示框。kind: note / tip / warn / key / prod / math。body 为 Markdown。"""

    def __init__(self, kind: str, title: Optional[str] = None, body: str = ""):
        if kind not in _CALLOUT_KINDS:
            raise ValueError(f"Callout kind 必须是 {list(_CALLOUT_KINDS)}")
        self.kind, self.title, self.body = kind, title, body

    def render(self, ctx):
        title = self.title or _CALLOUT_KINDS[self.kind]
        return (
            f'<aside class="callout callout-{self.kind}">'
            f'<div class="callout-title">{html.escape(title)}</div>'
            f'<div class="callout-body">{render_markdown(self.body)}</div></aside>'
        )


class Cards(Block):
    """卡片组：items = [(标题, Markdown), ...]，columns 列数（2 或 3）。"""

    def __init__(self, items: Sequence[Tuple[str, str]], columns: int = 2):
        self.items, self.columns = items, columns

    def render(self, ctx):
        cells = "".join(
            f'<div class="card"><h4>{render_inline(t)}</h4>{render_markdown(b)}</div>'
            for t, b in self.items
        )
        return f'<div class="cards cols-{self.columns}">{cells}</div>'


class Answer(Block):
    """可折叠的答案 / 提示 / 选读推导（默认收起）。body 为 Markdown。"""

    def __init__(self, body: str, summary: str = "点击查看答案"):
        self.body, self.summary = body, summary

    def render(self, ctx):
        return (f'<details class="answer"><summary>{render_inline(self.summary)}</summary>'
                f'<div class="answer-body">{render_markdown(self.body)}</div></details>')


class Steps(Block):
    """有序步骤（真正有先后顺序的流程才用）：items = [(标题, Markdown), ...]。"""

    def __init__(self, items: Sequence[Tuple[str, str]]):
        self.items = items

    def render(self, ctx):
        lis = "".join(
            f'<li><div class="step-title">{render_inline(t)}</div>{render_markdown(b)}</li>'
            for t, b in self.items
        )
        return f'<ol class="steps">{lis}</ol>'


class Figure(Block):
    """一个 bokeh 交互图（任意 layout）。wide=True 时比正文更宽。"""

    def __init__(self, layout, caption: str = "", wide: bool = False):
        self.layout, self.caption, self.wide = layout, caption, wide

    def render(self, ctx):
        name = ctx.add_bokeh(self.layout)
        cap = f"<figcaption>{render_inline(self.caption)}</figcaption>" if self.caption else ""
        cls = "figure bokeh-figure" + (" wide" if self.wide else "")
        return f'<figure class="{cls}"><div class="plot-panel">{{{{bokeh:{name}}}}}</div>{cap}</figure>'


class Image(Block):
    """静态图片。path 可为 course/ 内路径（相对 course/）或绝对路径。"""

    def __init__(self, path: str, caption: str = "", wide: bool = False, alt: str = ""):
        self.path, self.caption, self.wide, self.alt = path, caption, wide, alt

    def render(self, ctx):
        src = ctx.rel(self.path)
        cap = f"<figcaption>{render_inline(self.caption)}</figcaption>" if self.caption else ""
        cls = "figure" + (" wide" if self.wide else "")
        return (
            f'<figure class="{cls}"><img src="{html.escape(src)}" alt="{html.escape(self.alt or self.caption)}" '
            f'loading="lazy">{cap}</figure>'
        )


_LANG_BY_EXT = {
    ".cpp": "cpp", ".cc": "cpp", ".h": "cpp", ".hpp": "cpp", ".c": "c",
    ".py": "python", ".txt": "cmake", ".cmake": "cmake", ".yaml": "yaml",
    ".yml": "yaml", ".json": "json", ".sh": "bash", ".md": "markdown",
}
_SNIPPET_MARK_RE = re.compile(r"^\s*(//|#)\s*snippet-(begin|end):\s*([\w\-]+)\s*$")


def read_snippet(path: str, snippet: Optional[str] = None,
                 lines: Optional[Tuple[int, int]] = None) -> str:
    """读取源码片段。

    snippet：取 `# snippet-begin: NAME` 与 `# snippet-end: NAME` 之间的行（C/C++ 用 // 也可）；
    lines：(起始行, 结束行)，1 起、闭区间；
    都不给则读整个文件。所有 snippet 标记行在输出中都会被删除。
    """
    full = path if os.path.isabs(path) else os.path.join(ROOT_DIR, path)
    with open(full, encoding="utf-8") as f:
        src = f.read().splitlines()
    if snippet:
        out, inside, found = [], False, False
        for ln in src:
            m = _SNIPPET_MARK_RE.match(ln)
            if m and m.group(3) == snippet:
                inside = m.group(2) == "begin"
                found = found or inside
                continue
            if inside:
                out.append(ln)
        if not found:
            raise ValueError(f"{path} 中找不到 snippet '{snippet}'")
        src = out
    elif lines:
        src = src[lines[0] - 1: lines[1]]
    src = [ln for ln in src if not _SNIPPET_MARK_RE.match(ln)]
    import textwrap

    return textwrap.dedent("\n".join(src)).strip("\n")


def _code_html(code: str, lang: str, title: str, collapsed: bool, caption: str,
               badge: str = "") -> str:
    n = code.count("\n") + 1
    code_el = (
        f'<pre><code class="language-{lang}">{html.escape(code)}</code></pre>'
    )
    head = (
        f'<span class="code-title">{html.escape(title)}</span>'
        f'<span class="code-meta">{html.escape(badge or lang)}，{n} 行</span>'
    )
    cap = f'<div class="code-caption">{render_inline(caption)}</div>' if caption else ""
    copy_btn = '<button class="copy-btn" type="button" aria-label="复制代码">复制</button>'
    if collapsed is None:
        return (
            f'<div class="codeblock"><div class="code-head">{head}{copy_btn}</div>'
            f'{code_el}{cap}</div>'
        )
    open_attr = "" if collapsed else " open"
    return (
        f'<details class="codeblock"{open_attr}><summary class="code-head">'
        f'<span class="code-toggle" aria-hidden="true"></span>{head}{copy_btn}</summary>'
        f'{code_el}</details>{cap}'
    )


class CodeFile(Block):
    """从文件读取代码并高亮显示（默认可折叠、折叠状态）。

    path：相对 course/，例如 "rlcourse/algos/dqn.py"（Python 用 `# snippet-begin: NAME` 标记）；
    snippet / lines：截取片段，见 read_snippet；
    collapsed：True 折叠、False 展开、None 不可折叠。
    """

    def __init__(self, path: str, snippet: Optional[str] = None,
                 lines: Optional[Tuple[int, int]] = None, title: Optional[str] = None,
                 lang: Optional[str] = None, collapsed: Optional[bool] = True,
                 caption: str = ""):
        self.path, self.snippet, self.lines = path, snippet, lines
        self.title, self.lang, self.collapsed, self.caption = title, lang, collapsed, caption

    def render(self, ctx):
        code = read_snippet(self.path, self.snippet, self.lines)
        ext = os.path.splitext(self.path)[1].lower()
        lang = self.lang or ("cmake" if self.path.endswith("CMakeLists.txt") else _LANG_BY_EXT.get(ext, "plaintext"))
        title = self.title or (self.path + (f"（{self.snippet}）" if self.snippet else ""))
        return _code_html(code, lang, title, self.collapsed, self.caption)


class Code(Block):
    """直接给出的代码文本。collapsed 语义同 CodeFile，默认不可折叠。"""

    def __init__(self, code: str, lang: str = "python", title: str = "",
                 collapsed: Optional[bool] = None, caption: str = ""):
        self.code, self.lang, self.title = _dedent(code), lang, title
        self.collapsed, self.caption = collapsed, caption

    def render(self, ctx):
        return _code_html(self.code, self.lang, self.title or self.lang, self.collapsed, self.caption)


class Pseudo(Block):
    """伪代码块（等宽、无高亮、带行号）。"""

    def __init__(self, text: str, title: str = "伪代码"):
        self.text, self.title = _dedent(text), title

    @staticmethod
    def _line(ln: str) -> str:
        if not ln.strip():
            return "&nbsp;"
        # 行首缩进会被 Markdown 吃掉（4 个以上空格还会变成代码块）：先摘出来换成实体。
        # 全角空格 → &emsp;（与全角字符同宽），半角空格 → &nbsp;，制表符 → 4 个 &nbsp;
        body = ln.lstrip(" \t\u3000")
        lead = ln[:len(ln) - len(body)]
        indent = "".join("&emsp;" if c == "\u3000" else "&nbsp;" * (4 if c == "\t" else 1) for c in lead)
        return indent + render_inline(body)

    def render(self, ctx):
        lines = "".join(f"<li>{self._line(ln)}</li>" for ln in self.text.split("\n"))
        return (
            f'<div class="pseudo"><div class="pseudo-title">{html.escape(self.title)}</div>'
            f'<ol class="pseudo-lines">{lines}</ol></div>'
        )


def render_inline(text: str) -> str:
    """行内 Markdown（去掉外层 <p>）。"""
    out = render_markdown(text)
    if out.startswith("<p>") and out.endswith("</p>") and out.count("<p>") == 1:
        out = out[3:-4]
    return out


BlockLike = Union[str, Block]


def _as_block(b: BlockLike) -> Block:
    if isinstance(b, Block):
        return b
    if isinstance(b, str):
        return Markdown(b)
    # 允许直接传 bokeh layout
    try:
        from bokeh.model import Model

        if isinstance(b, Model):
            return Figure(b)
    except ImportError:  # pragma: no cover
        pass
    raise TypeError(f"不支持的块类型：{type(b)}")


# ---------------------------------------------------------------------------
# bokeh 主题 / 工具
# ---------------------------------------------------------------------------

#: 统一的数据配色（依次用于多条曲线）。第一种颜色为主色。
PALETTE = ["#0F6E7A", "#D18B00", "#C2453C", "#4A63C9", "#3C8D53", "#8A5BB5", "#6C7787"]
#: 语义色
COLORS = {
    "primary": "#0F6E7A",   # 本课主角（本课算法的曲线、智能体轨迹）
    "accent": "#D18B00",    # 参考 / 目标 / 最优值（车道线黄）
    "danger": "#C2453C",    # 误差、失败、碰撞、发散
    "muted": "#9AA3AF",     # 背景信息、对照基线
    "ref": "#B7BEC8",       # 参考路径、真值
}

_FONT = "Inter, 'Noto Sans CJK SC', 'PingFang SC', 'Microsoft YaHei', sans-serif"

BOKEH_THEME_JSON = {
    "attrs": {
        "Plot": {
            "background_fill_color": "#FFFFFF",
            "border_fill_color": "#FFFFFF",
            "outline_line_color": None,
            "min_border_left": 8,
            "min_border_right": 12,
            "min_border_top": 6,
            "min_border_bottom": 6,
        },
        "Axis": {
            "axis_line_color": "#C5CCD5",
            "major_tick_line_color": "#C5CCD5",
            "minor_tick_line_color": None,
            "major_tick_out": 4,
            "major_tick_in": 0,
            "major_label_text_color": "#5B6676",
            "major_label_text_font": _FONT,
            "major_label_text_font_size": "11px",
            "axis_label_text_color": "#3A4554",
            "axis_label_text_font": _FONT,
            "axis_label_text_font_size": "12px",
            "axis_label_text_font_style": "normal",
            "axis_label_standoff": 8,
        },
        "Grid": {"grid_line_color": "#E6EAEF", "grid_line_width": 1},
        "Title": {
            "text_color": "#1B2430",
            "text_font": _FONT,
            "text_font_size": "13px",
            "text_font_style": "bold",
            "offset": 2,
        },
        "Legend": {
            "label_text_font": _FONT,
            "label_text_font_size": "11px",
            "label_text_color": "#3A4554",
            "background_fill_alpha": 0.85,
            "border_line_color": None,
            "padding": 6,
            "spacing": 2,
            "glyph_width": 18,
            "glyph_height": 12,
            "location": "top_right",
        },
        "Toolbar": {"logo": None, "autohide": True},
    }
}


def bokeh_theme():
    from bokeh.themes import Theme

    return Theme(json=BOKEH_THEME_JSON)


def make_figure(title: str = "", x_label: str = "", y_label: str = "",
                height: int = 300, equal_aspect: bool = False, **kw):
    """创建统一风格的 bokeh figure（宽度自适应）。

    equal_aspect=True 用于 x-y 轨迹图（match_aspect，横纵比例 1:1）。
    其余关键字参数直接传给 bokeh.plotting.figure。
    """
    from bokeh.plotting import figure

    opts = dict(
        title=title or None,
        height=height,
        sizing_mode="stretch_width",
        tools="pan,wheel_zoom,box_zoom,reset,save",
        active_scroll=None,
        x_axis_label=x_label or None,
        y_axis_label=y_label or None,
    )
    if equal_aspect:
        opts["match_aspect"] = True
    opts.update(kw)
    fig = figure(**opts)
    fig.toolbar.logo = None
    return fig


#: 指标栏样式（bokeh Div 在 shadow DOM 内，页面 CSS 无法作用，需内联）
METRICS_CSS = """
:host { display: block; }
.rl-metric-row { display: flex; flex-wrap: wrap; gap: 10px; margin: 6px 0 2px; }
.rl-metric { display: flex; flex-direction: column; justify-content: center; min-width: 118px;
  padding: 8px 14px; border-radius: 8px; background: #F2F5F7; border: 1px solid #E1E6EB;
  font-family: Inter, 'Noto Sans CJK SC', 'PingFang SC', sans-serif; line-height: 1.3; }
.rl-metric .k { font-size: 11.5px; color: #687382; }
.rl-metric .v { font-size: 17px; font-weight: 700; color: #17202B; font-variant-numeric: tabular-nums; }
"""

#: 滑块标题默认不换行，窄屏（手机宽度）下长标题和当前取值会伸出面板外看不到；允许换行
SLIDER_CSS = ".bk-slider-title { white-space: normal; overflow-wrap: anywhere; }"

#: 下拉框标题同理：默认不换行，几个下拉框并排时窄屏下长标题会压到右边那个下拉框的标题上
SELECT_CSS = ".bk-input-group > label { white-space: normal; overflow-wrap: anywhere; }"

#: 并排子图在窄屏下改为上下堆叠（gridplot 的格子位置写在各子图 shadow DOM 的 :host 上）
NARROW_STACK_CSS = "@media (max-width: 640px) { :host { grid-column: 1 / -1 !important; grid-row: auto !important; } }"


class Param:
    """ParamGrid 的一个参数。

    values：候选取值（数值或字符串）；label：显示名（可含单位）；
    fmt：数值显示格式；default：默认值（必须在 values 中，缺省取中间值）；
    widget："slider"（数值，按下标滑动）或 "select"（下拉，适合字符串/离散选项）。
    """

    def __init__(self, name: str, values: Sequence, label: Optional[str] = None,
                 fmt: str = "{:g}", default=None, widget: Optional[str] = None,
                 unit: str = ""):
        self.name = name
        self.values = list(values)
        if not self.values:
            raise ValueError(f"参数 {name} 没有候选值")
        self.label = label or name
        self.fmt = fmt
        self.unit = unit
        self.widget = widget or ("select" if isinstance(self.values[0], str) else "slider")
        if default is None:
            self.default_index = len(self.values) // 2
        else:
            self.default_index = self._index_of(default)

    def _index_of(self, v) -> int:
        for i, x in enumerate(self.values):
            if x == v or (not isinstance(x, str) and not isinstance(v, str) and abs(x - v) < 1e-12):
                return i
        raise ValueError(f"默认值 {v} 不在参数 {self.name} 的候选值里")

    def text(self, v) -> str:
        s = v if isinstance(v, str) else self.fmt.format(v)
        return f"{s} {self.unit}".strip()


class ParamGrid:
    """参数网格预计算 + 滑块 / 下拉切换数据源（纯前端 CustomJS，离线可用）。

    用法::

        def compute(alpha, eps):                   # 关键字参数 = Param.name
            runs = train_many_seeds(alpha, eps)     # (n_seeds, n_episodes)，内部走磁盘缓存
            return {
                "curve": pp.band_data(episodes, runs),  # 数据源名 -> 列字典
                "metrics": {"最终回报": runs[:, -10:].mean()},  # 可选：标量指标
            }

        grid = ParamGrid([Param("alpha", [0.05, 0.1, 0.5], "学习率 α"),
                          Param("eps", [0.01, 0.1], "探索率 ε")], compute)
        src = grid.source("curve")                 # 当前组合的数据（ColumnDataSource）
        pp.add_band(fig, src)
        layout = grid.layout(fig)                  # 控件 + 指标 + 图
        page.section("simulation", pp.Figure(layout))

    每个组合只计算一次；网格大小 = 各参数候选数之积，建议 ≤ 500，
    数据量建议整页 ≤ 10 MB（必要时降采样，或 dtype=float32）。

    RL 训练较慢时：compute 内部用 rlcourse.common.cache 缓存结果；workers>1 时用
    fork 进程池并行计算各组合（compute 可以是闭包；子进程内 torch 线程数自动设为 1）。
    """

    def __init__(self, params: Sequence[Param], compute: Callable[..., dict],
                 metric_formats: Optional[Dict[str, str]] = None, dtype: str = "float32",
                 workers: int = 1):
        import numpy as np

        self.params = list(params)
        self.metric_formats = metric_formats or {}
        self._np = np
        self._dtype = dtype
        self._store: Dict[str, Dict[str, Dict[str, object]]] = {}
        self._metrics: Dict[str, str] = {}
        self._sources = None
        self._widgets = None
        self._metrics_div = None
        self.results: Dict[Tuple[int, ...], dict] = {}

        default_key = None
        combos = list(itertools.product(*[range(len(p.values)) for p in self.params]))
        all_kwargs = [{p.name: p.values[i] for p, i in zip(self.params, idx)} for idx in combos]
        if workers and workers > 1 and len(combos) > 1:
            from rlcourse.common.parallel import pmap
            outs = pmap(lambda kw: compute(**kw), all_kwargs, workers=workers)
        else:
            outs = [compute(**kw) for kw in all_kwargs]
        for idx, res in zip(combos, outs):
            self.results[idx] = res
            key = "-".join(map(str, idx))
            data = {}
            for sname, cols in res.items():
                if sname == "metrics":
                    continue
                data[sname] = {c: self._arr(v) for c, v in cols.items()}
            self._store[key] = data
            self._metrics[key] = self._metrics_html(res.get("metrics"))
            if idx == tuple(p.default_index for p in self.params):
                default_key = key
        self.default_key = default_key
        self.has_metrics = any(v for v in self._metrics.values())

    def _arr(self, v):
        np = self._np
        a = np.asarray(v)
        if a.dtype.kind in "fiu":
            return a.astype(self._dtype)
        return list(a.tolist())

    def _metrics_html(self, metrics: Optional[dict]) -> str:
        if not metrics:
            return ""
        items = []
        for k, v in metrics.items():
            fmt = self.metric_formats.get(k, "{:.3g}")
            val = v if isinstance(v, str) else fmt.format(v)
            items.append(f'<div class="rl-metric"><span class="k">{html.escape(k)}</span>'
                         f'<span class="v">{html.escape(val)}</span></div>')
        return '<div class="rl-metric-row">' + "".join(items) + "</div>"

    # -- 生成 bokeh 对象 --------------------------------------------------
    def source(self, name: str):
        """取得名为 name 的 ColumnDataSource（初值 = 默认组合的数据）。"""
        self._ensure_built()
        return self._sources[name]

    @property
    def widgets(self) -> list:
        self._ensure_built()
        return self._widgets

    @property
    def metrics_div(self):
        self._ensure_built()
        return self._metrics_div

    def _ensure_built(self):
        if self._sources is not None:
            return
        from bokeh.models import ColumnDataSource, CustomJS, Div, InlineStyleSheet, Select, Slider

        first = self._store[self.default_key]
        self._sources = OrderedDict(
            (name, ColumnDataSource(data={c: v for c, v in cols.items()}, name=f"grid_{name}"))
            for name, cols in first.items()
        )
        widgets, specs = [], []
        for p in self.params:
            if p.widget == "select":
                opts = [p.text(v) for v in p.values]
                w = Select(title=p.label, options=opts, value=opts[p.default_index],
                           sizing_mode="stretch_width", css_classes=["rl-select"],
                           stylesheets=[InlineStyleSheet(css=SELECT_CSS)])
                specs.append({"kind": "select", "options": opts})
            else:
                w = Slider(start=0, end=max(1, len(p.values) - 1), step=1, value=p.default_index,
                           title=f"{p.label} = {p.text(p.values[p.default_index])}",
                           show_value=False, sizing_mode="stretch_width",
                           disabled=len(p.values) == 1, css_classes=["rl-slider"],
                           bar_color=COLORS["primary"], stylesheets=[InlineStyleSheet(css=SLIDER_CSS)])
                specs.append({"kind": "slider", "label": p.label,
                              "texts": [p.text(v) for v in p.values]})
            widgets.append(w)
        self._widgets = widgets
        self._metrics_div = Div(text=self._metrics[self.default_key],
                                css_classes=["rl-metrics"], sizing_mode="stretch_width",
                                visible=self.has_metrics,
                                stylesheets=[InlineStyleSheet(css=METRICS_CSS)])
        cb = CustomJS(
            args=dict(widgets=widgets, specs=specs, sources=dict(self._sources),
                      store=self._store, metrics=self._metrics, mdiv=self._metrics_div),
            code="""
const idx = [];
for (let i = 0; i < widgets.length; i++) {
  const w = widgets[i], sp = specs[i];
  if (sp.kind === 'select') {
    idx.push(Math.max(0, sp.options.indexOf(w.value)));
  } else {
    const k = Math.round(w.value);
    idx.push(k);
    w.title = sp.label + ' = ' + sp.texts[k];
  }
}
const key = idx.join('-');
const d = store[key];
if (!d) return;
for (const name in sources) {
  if (d[name] !== undefined) sources[name].data = Object.assign({}, d[name]);
}
mdiv.text = metrics[key];
""",
        )
        for w in widgets:
            w.js_on_change("value", cb)

    def controls(self, ncols: int = 2):
        """控件面板（滑块网格 + 指标栏）。"""
        from bokeh.layouts import column, gridplot, row

        self._ensure_built()
        ws = self._widgets
        rows = [row(*ws[i:i + ncols], sizing_mode="stretch_width") for i in range(0, len(ws), ncols)]
        del gridplot
        return column(*rows, self._metrics_div, sizing_mode="stretch_width",
                      css_classes=["rl-controls"])

    def layout(self, *figures, ncols: int = 2, fig_cols: int = 1):
        """控件 + 指标 + 若干图（fig_cols 列排布）的完整布局。"""
        from bokeh.layouts import column, row

        figs = list(figures)
        frows = [row(*figs[i:i + fig_cols], sizing_mode="stretch_width")
                 for i in range(0, len(figs), fig_cols)] if fig_cols > 1 else figs
        return column(self.controls(ncols), *frows, sizing_mode="stretch_width")


def playback(full_source, marker_source, columns: Sequence[str] = ("x", "y", "yaw"),
             interval_ms: int = 40, step: int = 1, label: str = "时间步"):
    """时间回放控件：「播放」按钮 + 进度滑块，把 full_source 第 i 行写入 marker_source。

    full_source 换数据（例如 ParamGrid 切换参数）时进度会自动复位。
    返回 bokeh row，可放进任意 layout。
    """
    from bokeh.layouts import row
    from bokeh.models import Button, CustomJS, InlineStyleSheet, Slider

    n = len(next(iter(full_source.data.values()))) if full_source.data else 1
    slider = Slider(start=0, end=max(1, n - 1), value=0, step=1, title=label,
                    sizing_mode="stretch_width", css_classes=["rl-slider"],
                    bar_color=COLORS["accent"], stylesheets=[InlineStyleSheet(css=SLIDER_CSS)])
    button = Button(label="▶ 播放", width=92, css_classes=["rl-play"])
    cols = list(columns)
    move = CustomJS(args=dict(full=full_source, marker=marker_source, cols=cols, slider=slider), code="""
const i = Math.round(slider.value);
const d = {};
for (const c of cols) { const a = full.data[c]; d[c] = [a[Math.min(i, a.length - 1)]]; }
marker.data = d;
""")
    slider.js_on_change("value", move)
    # 换数据时直接把第 0 行写进 marker：进度条本来就在 0 时，设 value = 0 不会触发
    # js_on_change("value")，只靠 move 回调会让标记停在旧数据上。
    reset = CustomJS(args=dict(full=full_source, marker=marker_source, slider=slider, cols=cols), code="""
const n = full.data[cols[0]].length;
slider.end = Math.max(1, n - 1);
slider.value = 0;
const d = {};
for (const c of cols) { const a = full.data[c]; d[c] = a.length ? [a[0]] : []; }
marker.data = d;
""")
    full_source.js_on_change("data", reset)
    toggle = CustomJS(args=dict(slider=slider, button=button, interval=interval_ms, step=step), code="""
if (window._rlTimers === undefined) window._rlTimers = {};
const id = button.id;
if (window._rlTimers[id]) {
  clearInterval(window._rlTimers[id]); delete window._rlTimers[id];
  button.label = '▶ 播放'; return;
}
if (slider.value >= slider.end) slider.value = 0;
button.label = '❚❚ 暂停';
window._rlTimers[id] = setInterval(() => {
  if (slider.value >= slider.end) {
    clearInterval(window._rlTimers[id]); delete window._rlTimers[id];
    button.label = '▶ 播放'; return;
  }
  slider.value = Math.min(slider.end, slider.value + step);
}, interval);
""")
    button.js_on_click(toggle)
    return row(button, slider, sizing_mode="stretch_width", css_classes=["rl-playback"])


def band_data(x, runs, lo_pct: float = 0.0, hi_pct: float = 100.0) -> dict:
    """多 seed 曲线 -> {"x", "mean", "lo", "hi"} 列字典（可直接放进 ParamGrid 的数据源）。

    runs：形状 (n_seeds, len(x)) 的数组；lo/hi 默认取各 seed 的最小/最大值（"范围"），
    也可传 25/75 等分位数。
    """
    import numpy as np

    r = np.asarray(runs, dtype=float)
    if r.ndim == 1:
        r = r[None, :]
    return {"x": np.asarray(x, dtype=float), "mean": r.mean(axis=0),
            "lo": np.percentile(r, lo_pct, axis=0), "hi": np.percentile(r, hi_pct, axis=0)}


def add_band(fig, source, color: Optional[str] = None, legend_label: Optional[str] = None,
             x: str = "x", mean: str = "mean", lo: str = "lo", hi: str = "hi",
             line_width: float = 2.2, alpha: float = 0.18, line_dash="solid"):
    """在 fig 上画"均值线 + 范围带"（多 seed 结果的标准画法，见 docs/STYLE.md）。

    source 可以是 ColumnDataSource（例如 ParamGrid.source(...)），也可以是 band_data(...) 的字典。
    返回 (line_renderer, band_renderer)。
    """
    from bokeh.models import Band, ColumnDataSource

    if isinstance(source, dict):
        source = ColumnDataSource(data=source)
    color = color or COLORS["primary"]
    band = Band(base=x, lower=lo, upper=hi, source=source, fill_color=color, fill_alpha=alpha,
                line_color=None, level="underlay")
    fig.add_layout(band)
    kw = {"legend_label": legend_label} if legend_label else {}
    line = fig.line(x, mean, source=source, color=color, line_width=line_width, line_dash=line_dash, **kw)
    # Band 是注解，不参与 DataRange1d 的自动量程：只有均值线时，范围带超出均值线的部分会被裁掉
    # （例如某个 seed 远差于均值）。加两条透明的 lo / hi 线，让自动量程把整条范围带包含进来。
    for col in (lo, hi):
        fig.line(x, col, source=source, line_alpha=0.0)
    return line, band


# ---------------------------------------------------------------------------
# 页面
# ---------------------------------------------------------------------------

SECTIONS = OrderedDict([
    ("map", "地图定位"),
    ("intuition", "直觉"),
    ("theory", "原理"),
    ("algorithm", "算法与实现"),
    ("simulation", "交互仿真"),
    ("tuning", "调参与失效模式"),
    ("production", "工程实践"),
    ("exercises", "练习与延伸阅读"),
])



def _rows_to_grids(layout):
    """把“全是 figure 的 row”换成单行 gridplot。

    bokeh 3 的 Row 在 stretch_width 下按小数像素排布并排的 figure 时，画布左缘会多画出
    一列 1px 的残影（标题、网格线、曲线的碎点）。GridPlot 没有这个问题，外观和交互一致
    （工具栏合并成一个，同样自动隐藏）。课程代码照常写 row(fig_a, fig_b)，这里统一替换。
    """
    from bokeh.layouts import gridplot
    from bokeh.models import Column, InlineStyleSheet, Plot, Row

    if isinstance(layout, Row):
        kids = list(layout.children)
        if len(kids) > 1 and all(isinstance(k, Plot) for k in kids):
            mode = layout.sizing_mode
            if mode is None and any(k.sizing_mode == "stretch_width" for k in kids):
                mode = "stretch_width"
            # 窄屏（手机）上并排的图挤成两三百像素宽，标题、图例、刻度都会被截断或重叠：
            # 每个子图的 :host 加一条媒体查询，让它占满整行，自动排成上下堆叠
            for k in kids:
                k.stylesheets = list(k.stylesheets) + [InlineStyleSheet(css=NARROW_STACK_CSS)]
            grid = gridplot([kids], sizing_mode=mode,
                            merge_tools=True, toolbar_location="right")
            grid.toolbar.logo = None
            grid.toolbar.autohide = True
            if layout.css_classes:
                grid.css_classes = list(layout.css_classes)
            return grid
    if isinstance(layout, (Row, Column)):
        layout.children = [_rows_to_grids(k) for k in layout.children]
    return layout


class _RenderContext:
    def __init__(self, out_dir: str):
        self.out_dir = out_dir
        self.bokeh_models: "OrderedDict[str, object]" = OrderedDict()

    def add_bokeh(self, layout) -> str:
        name = f"plot{len(self.bokeh_models)}"
        self.bokeh_models[name] = _rows_to_grids(layout)
        return name

    def rel(self, path: str) -> str:
        full = path if os.path.isabs(path) else os.path.join(ROOT_DIR, path)
        return os.path.relpath(full, self.out_dir).replace(os.sep, "/")


class LessonPage:
    """一篇课程页面。

    slug：课程目录名（需与 site/catalog.py 一致，如 "08_dqn"），
          标题/编号/阶段/谱系图位置默认从 catalog 读取，可用参数覆盖；
    lead：标题下的一句话导语（这课解决什么问题）；
    prerequisites：前置知识列表，元素为字符串，或 (文字, slug) 以生成链接（未发布显示"即将推出"）；
    roadmap_note：谱系图下方的说明（Markdown），例如"本课在谱系中的位置意味着什么"；
    roadmap_box：保留参数（兼容 pnc_page，忽略）；
    out_path：输出文件，默认 course/lessons/<slug>/index.html。
    """

    def __init__(self, slug: str, title: Optional[str] = None, lead: str = "",
                 prerequisites: Iterable = (), stage: Optional[str] = None,
                 number: Optional[str] = None, star: Optional[bool] = None,
                 roadmap_box: Optional[Tuple[float, float, float, float]] = None,
                 roadmap_note: str = "", reading_minutes: Optional[int] = None,
                 out_path: Optional[str] = None):
        info = catalog.find_lesson(slug)
        if info is None and (title is None or number is None):
            raise ValueError(f"catalog 中没有 {slug}；请传入 title 与 number")
        stage_key, stage_name, num, _, cat_title, cat_star, _family, _short = info or (
            None, "", "", slug, "", False, None, "")
        self.slug = slug
        self.stage_key = stage_key
        self.title = title or cat_title
        self.number = number or num
        self.stage = stage or (f"阶段 {stage_key}：{stage_name}" if stage_key and stage_key.isdigit() else stage_name)
        self.star = cat_star if star is None else star
        self.roadmap_box = roadmap_box
        self.roadmap_note = roadmap_note
        self.lead = lead
        self.prerequisites = list(prerequisites)
        self.reading_minutes = reading_minutes
        self.out_path = out_path or os.path.join(ROOT_DIR, "lessons", slug, "index.html")
        self._sections: "OrderedDict[str, dict]" = OrderedDict(
            (k, {"title": t, "blocks": []}) for k, t in SECTIONS.items()
        )

    # -- 内容 -------------------------------------------------------------
    def section(self, key: str, *blocks: BlockLike, title: Optional[str] = None) -> "LessonPage":
        """向小节 key 追加内容块（可多次调用）。key 取自 SECTIONS。"""
        if key not in self._sections:
            raise KeyError(f"未知小节 {key}，可选：{list(SECTIONS)}")
        if title:
            self._sections[key]["title"] = title
        self._sections[key]["blocks"].extend(_as_block(b) for b in blocks)
        return self

    # -- 输出 -------------------------------------------------------------
    def render(self) -> str:
        out_dir = os.path.dirname(os.path.abspath(self.out_path))
        ctx = _RenderContext(out_dir)
        static = ctx.rel("site/static")
        vendor = ctx.rel("site/vendor")
        home = ctx.rel("site/index.html")

        sections_html, toc = [], []
        for i, (key, sec) in enumerate(self._sections.items(), start=1):
            body = ""
            if key == "map":
                body += self._map_block(ctx)
            body += "\n".join(b.render(ctx) for b in sec["blocks"])
            if not body.strip():
                body = '<p class="placeholder">本节内容编写中。</p>'
            body, subs = _collect_h3(body, key)
            toc.append((key, i, sec["title"], subs))
            sections_html.append(
                f'<section class="lesson-section" id="{key}" data-index="{i}">'
                f'<header class="section-head"><span class="section-num">{i}</span>'
                f'<h2>{html.escape(sec["title"])}</h2></header>'
                f'<div class="section-body">{body}</div></section>'
            )
        content = "\n".join(sections_html)

        bokeh_head = ""
        if ctx.bokeh_models:
            from bokeh.embed import components
            from bokeh.embed.bundle import bundle_for_objs_and_resources
            from bokeh.resources import INLINE

            models = list(ctx.bokeh_models.values())
            script, divs = components(dict(ctx.bokeh_models), theme=bokeh_theme())
            bundle = bundle_for_objs_and_resources(models, INLINE)
            js = "\n".join(f"<script>{s}</script>" for s in bundle.js_raw)
            css = "\n".join(f"<style>{s}</style>" for s in bundle.css_raw)
            bokeh_head = css + js
            for name, div in divs.items():
                content = content.replace(f"{{{{bokeh:{name}}}}}", div)
            content += script

        toc_html = self._toc_html(toc)
        prev_link, next_link = self._neighbors(ctx)
        hero = self._hero_html(ctx)
        stage_crumb = html.escape(self.stage) if self.stage else ""

        page = _PAGE_TEMPLATE
        repl = {
            "TITLE": html.escape(f"{self.number} {self.title} | {BRAND}"),
            "BRAND": html.escape(BRAND),
            "STATIC": static,
            "VENDOR": vendor,
            "HOME": home,
            "BOKEH_HEAD": bokeh_head,
            "CRUMB_STAGE": stage_crumb,
            "CRUMB_NUM": html.escape(self.number),
            "HERO": hero,
            "TOC": toc_html,
            "CONTENT": content,
            "PAGER": _pager_html(prev_link, next_link),
        }
        for k, v in repl.items():
            page = page.replace("{{" + k + "}}", v)
        return page

    def write(self, path: Optional[str] = None) -> str:
        """渲染并写出 HTML，返回输出路径。"""
        if path:
            self.out_path = path
        os.makedirs(os.path.dirname(os.path.abspath(self.out_path)), exist_ok=True)
        text = self.render()
        with open(self.out_path, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"[rl_page] wrote {os.path.relpath(self.out_path, ROOT_DIR)} ({len(text) / 1e6:.2f} MB)")
        return self.out_path

    # -- 内部 -------------------------------------------------------------
    def _hero_html(self, ctx) -> str:
        badges = []
        if self.stage:
            badges.append(f'<span class="badge badge-stage">{html.escape(self.stage)}</span>')
        if self.star:
            badges.append(f'<span class="badge badge-star" title="{catalog.STAR_TITLE}">{catalog.STAR_LABEL}</span>')
        if self.reading_minutes:
            badges.append(f'<span class="badge">约 {self.reading_minutes} 分钟</span>')
        lead = f'<p class="lead">{render_inline(self.lead)}</p>' if self.lead else ""
        return (
            f'<header class="hero"><div class="hero-num" aria-hidden="true">{html.escape(self.number)}</div>'
            f'<div class="hero-text"><div class="badges">{"".join(badges)}</div>'
            f'<h1>{html.escape(self.title)}</h1>{lead}</div></header>'
        )

    def _prereq_html(self, ctx) -> str:
        if not self.prerequisites:
            return '<p class="prereq-none">无需前置知识，可以直接开始。</p>'
        chips = []
        for p in self.prerequisites:
            if isinstance(p, (tuple, list)):
                text, slug = p
                if catalog.lesson_available(slug):
                    href = ctx.rel(os.path.join("lessons", slug, "index.html"))
                    chips.append(f'<a class="chip" href="{href}">{html.escape(text)}</a>')
                else:
                    chips.append(f'<span class="chip soon" title="即将推出">{html.escape(text)}'
                                 f'<span class="soon-tag">即将推出</span></span>')
            else:
                chips.append(f'<span class="chip">{render_inline(p)}</span>')
        return f'<div class="chips">{"".join(chips)}</div>'

    def _map_block(self, ctx) -> str:
        def href(slug):
            if not catalog.lesson_available(slug):
                return None
            return ctx.rel(os.path.join("lessons", slug, "index.html"))

        svg = rl_map.render_map(current=self.slug, href=href)
        note = render_markdown(self.roadmap_note) if self.roadmap_note else ""
        # 本阶段课程条
        strip = ""
        if self.stage_key in catalog.STAGES:
            items = []
            for num, slug, title, star, _fam, _short in catalog.STAGES[self.stage_key]["lessons"]:
                cur = slug == self.slug
                done = catalog.lesson_available(slug)
                cls = "stop" + (" current" if cur else "") + (" done" if done else "")
                inner = f'<span class="stop-num">{num}</span><span class="stop-title">{html.escape(title)}</span>'
                if done and not cur:
                    href_ = ctx.rel(os.path.join("lessons", slug, "index.html"))
                    items.append(f'<li class="{cls}"><a href="{href_}">{inner}</a></li>')
                else:
                    aria = ' aria-current="page"' if cur else ""
                    items.append(f'<li class="{cls}"{aria}>{inner}</li>')
            strip = (f'<div class="route"><div class="route-label">本阶段路线</div>'
                     f'<ol class="route-stops">{"".join(items)}</ol></div>')
        all_done = all(catalog.lesson_available(x.slug) for x in catalog.all_lessons())
        soon_note = "站牌可点击跳转。" if all_done else "实线站牌可点击跳转，虚线站牌即将推出。"
        return (
            f'<figure class="roadmap rl-roadmap">{svg}'
            f'<figcaption>黄色站牌是本课在强化学习方法谱系中的位置，黄框是它所属的方法家族；'
            f'{soon_note}</figcaption></figure>'
            f'<div class="map-grid rl-map-side"><div class="map-side"><h3 class="no-toc">前置知识</h3>'
            f'{self._prereq_html(ctx)}</div><div class="map-note">{note}</div></div>'
            f'{strip}'
        )

    def _toc_html(self, toc) -> str:
        items = []
        for key, i, title, subs in toc:
            sub = ""
            if subs:
                sub = "<ol>" + "".join(f'<li><a href="#{sid}">{html.escape(st)}</a></li>' for sid, st in subs) + "</ol>"
            items.append(
                f'<li data-target="{key}"><a href="#{key}"><span class="toc-num">{i}</span>'
                f'<span class="toc-title">{html.escape(title)}</span></a>{sub}</li>'
            )
        return f'<ol class="toc-list">{"".join(items)}</ol>'

    def _neighbors(self, ctx):
        """上一课/下一课：紧邻课程已发布就链接它；否则跳到该方向上最近的已发布课程，
        并注明中间跳过了哪几课。该方向上没有已发布课程时，显示紧邻课程（即将推出）。"""
        lessons = catalog.all_lessons()
        slugs = [x.slug for x in lessons]
        if self.slug not in slugs:
            return None, None
        i = slugs.index(self.slug)

        def link(step):
            j = i + step
            if not 0 <= j < len(lessons):
                return None
            k = j
            while 0 <= k < len(lessons) and not catalog.lesson_available(lessons[k].slug):
                k += step
            if not 0 <= k < len(lessons):
                num, title = lessons[j].num, lessons[j].title
                return (num, title, None, "")
            num, slug, title = lessons[k].num, lessons[k].slug, lessons[k].title
            href = ctx.rel(os.path.join("lessons", slug, "index.html"))
            skipped = ""
            if k != j:
                a, b = sorted((lessons[j].num, lessons[k - step].num))
                skipped = f"{a} 课即将推出" if a == b else f"{a}–{b} 课即将推出"
            return (num, title, href, skipped)

        return link(-1), link(+1)


def _pager_html(prev_link, next_link) -> str:
    if not prev_link and not next_link:
        return ""
    def cell(item, cls, label):
        if not item:
            return f'<span class="pager-cell {cls} empty"></span>'
        num, title, href, skipped = item
        if skipped:
            label = f"{label}（{skipped}）"
        inner = (f'<span class="pager-label">{html.escape(label)}</span>'
                 f'<span class="pager-title">{html.escape(num)} {html.escape(title)}</span>')
        if href:
            return f'<a class="pager-cell {cls}" href="{href}">{inner}</a>'
        return f'<span class="pager-cell {cls} soon">{inner}<span class="soon-tag">即将推出</span></span>'

    return f'<nav class="pager">{cell(prev_link, "prev", "上一课")}{cell(next_link, "next", "下一课")}</nav>'


_H3_RE = re.compile(r"<h3(?![^>]*no-toc)([^>]*)>(.*?)</h3>", re.S)


def _collect_h3(body: str, key: str):
    subs = []

    def rep(m):
        attrs, inner = m.group(1), m.group(2)
        idm = re.search(r'id="([^"]+)"', attrs)
        sid = idm.group(1) if idm else f"{key}-{len(subs) + 1}"
        text = re.sub(r"<[^>]+>", "", inner)
        subs.append((sid, html.unescape(text)))
        if idm:
            return m.group(0)
        return f'<h3 id="{sid}"{attrs}>{inner}</h3>'

    return _H3_RE.sub(rep, body), subs


_PAGE_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{TITLE}}</title>
<script>(function(){try{var t=localStorage.getItem('rl-theme');if(t)document.documentElement.setAttribute('data-theme',t);}catch(e){}})();</script>
<link rel="stylesheet" href="{{VENDOR}}/katex/katex.min.css">
<link rel="stylesheet" href="{{STATIC}}/rl.css">
{{BOKEH_HEAD}}
</head>
<body class="page-lesson">
<a class="skip-link" href="#content">跳到正文</a>
<header class="topbar">
  <a class="brand" href="{{HOME}}"><span class="brand-mark" aria-hidden="true"></span>{{BRAND}}</a>
  <nav class="crumbs" aria-label="位置"><a href="{{HOME}}">全部课程</a><span class="sep">/</span><span>{{CRUMB_STAGE}}</span><span class="sep">/</span><span class="crumb-num">{{CRUMB_NUM}}</span></nav>
  <button class="theme-toggle" type="button" aria-label="切换深浅色"><span class="icon-sun"></span><span class="icon-moon"></span></button>
</header>
<div class="lesson-layout">
  <aside class="toc" aria-label="本课目录">
    <div class="toc-road"><div class="toc-car" aria-hidden="true"></div>{{TOC}}</div>
  </aside>
  <main id="content" class="lesson-main">
    {{HERO}}
    {{CONTENT}}
    {{PAGER}}
  </main>
</div>
<footer class="site-footer">easyRL 强化学习课程：面向 PnC 工程师的零基础 RL 教程。本页可离线打开。</footer>
<script src="{{VENDOR}}/katex/katex.min.js"></script>
<script src="{{VENDOR}}/katex/contrib/auto-render.min.js"></script>
<script src="{{VENDOR}}/highlight/highlight.min.js"></script>
<script src="{{STATIC}}/rl.js"></script>
</body>
</html>
"""
