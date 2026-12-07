# easyRL 课程开发约定

本文件写给开发各课的人（包括并行工作的多个 agent）。课程内容规划见 [PLAN.md](PLAN.md)，写作风格见 [STYLE.md](STYLE.md)。
课程位于 easyRL 仓库的 `course/` 目录（git worktree `easyRL-course`，分支 `feat/rl-course`）。**只改 `course/` 里的文件**。

## 1. 环境

- conda 环境 `rl-course`（由 `easyrl` 克隆，另装 bokeh 3.9、pygments）：Python 3.10、numpy 1.26、torch 2.4（CPU）、gymnasium 0.29、highway-env 1.9、pytest、markdown。
- 统一用 `~/miniconda3/envs/rl-course/bin/python`，并**清空 PYTHONPATH**（`env PYTHONPATH= ...`；Makefile 已处理）。
- 只有 CPU（GPU 驱动不可用）。多个 agent 共用 12 核：每个训练进程 `torch.set_num_threads(1~2)`（`rlcourse.common.set_torch_threads`），单课并行进程 ≤ 4。

重建环境：

```bash
conda create --clone easyrl -n rl-course -y
~/miniconda3/envs/rl-course/bin/pip install --index-url https://pypi.org/simple "bokeh>=3,<4" pygments
```

## 2. 常用命令（在 `course/` 下）

```bash
make test                       # pytest：tests/ + lessons/*/test_*.py
make test LESSON=08_dqn         # 公共测试 + 这一课
make page LESSON=08_dqn         # 生成 lessons/08_dqn/index.html + 首页
make pages                      # 全部课程 + 首页
make index                      # 只生成首页 site/index.html
make shot LESSON=08_dqn         # headless chrome 整页截图到 /tmp/rlcourse-shots/08_dqn.png
make shot                       # 首页截图
make clean-cache LESSON=08_dqn  # 删这一课的训练缓存
```

截图后用图片查看工具检查（长图可以用 PIL 切成几段再看）。`WIDTH=1400 HEIGHT=9000` 可调。

## 3. 目录

```
course/
  Makefile  pytest.ini  conftest.py  .gitignore
  rlcourse/                 课程算法 Python 包（不依赖 bokeh）
    envs/                   小环境：bandit、gridworld（含悬崖）、car_following、lane_change
    algos/                  各课算法：每课一个（或几个）模块
    common/                 公共工具：seeding、cache、parallel、replay、nets、stats、schedules
  lessons/NN_slug/          每课：build_page.py、figures.py、test_<名>.py、index.html（生成）
  lessons/_demo_template/   模板示例（演示全部组件）
  site/                     页面库 rl_page.py、catalog.py、rl_map.py（谱系图 SVG）、build_index.py、
                            static/（rl.css、rl.js）、vendor/（KaTeX、highlight.js，离线）、index.html（生成）
  docs/                     PLAN.md、STYLE.md、DEVELOPING.md
  tests/                    公共代码测试
  .cache/                   训练结果缓存（gitignore）
```

生成的 `lessons/*/index.html` 与 `site/index.html` 要提交（离线可读）；`.cache/` 不提交。

## 4. 文件归属（并行开发时谁能改什么）

| 文件 | 归属 |
|---|---|
| `lessons/NN_slug/**` | 第 NN 课 |
| `rlcourse/algos/<模块>.py`（模块名见 PLAN.md 表格，可再加 `<模块>_*.py`） | 第 NN 课 |
| `rlcourse/common/**`、`rlcourse/envs/**` | 集成阶段统一维护；各课**只读不改** |
| `site/**`（rl_page、catalog、rl_map、主题、首页） | 集成阶段统一维护；各课**只读不改** |
| `docs/**`、`Makefile`、`pytest.ini`、`conftest.py`、`tests/**` | 集成阶段统一维护 |

规则：

- 每课只改自己的文件。需要公共功能（新环境参数、新工具函数）时，先在自己的 `algos/<模块>.py` 里实现，并在交付说明里写"建议提升到 common"，由集成阶段合并。
- 可以 `import` 前面课程的算法模块（如 09 课 `from rlcourse.algos.dqn import ...`），但不要改它；如果要不同的行为，在自己的模块里继承/包装。
- 测试文件命名 `lessons/NN_slug/test_<名>.py`，名字全局唯一（例如 `test_dqn.py`）。
- 公共 API 若必须变更，需保持向后兼容。

## 5. 公共 Python API

### rlcourse.common

```python
from rlcourse.common import (make_rng, spawn_seeds, set_global_seed, set_torch_threads,
                             cached, disk_cache, hash_key, pmap,
                             aggregate, moving_average, ema, episode_to_step_curve,
                             linear_schedule, exponential_schedule)
from rlcourse.common.replay import ReplayBuffer
from rlcourse.common.nets import mlp, soft_update, hard_update, to_tensor, num_params
```

| 函数 | 说明 |
|---|---|
| `make_rng(seed)` | `np.random.default_rng`。算法内部一律用显式传入的 Generator，不用全局 `np.random.*` |
| `spawn_seeds(base, n)` | 派生 n 个独立种子（多 seed 实验） |
| `set_global_seed(seed, torch_threads=None)` | python/numpy/torch 全局种子（深度 RL） |
| `set_torch_threads(n=1)` | torch 与 BLAS 线程数 |
| `cached(lesson, name, fn, version=1, **key)` | 有缓存读缓存，否则 `fn()` 并写入 `.cache/<lesson>/<name>-<hash>.pkl` |
| `@disk_cache(lesson, version=1)` | 按函数名 + 全部参数缓存 |
| `pmap(fn, items, workers=None)` | fork 进程池并行 map（fn 可为闭包，返回值需可 pickle；子进程 torch 1 线程）。默认 workers = `$RLCOURSE_WORKERS` 或 4 |
| `aggregate(runs, lo_pct=0, hi_pct=100)` | (n_seeds, T) → mean/lo/hi/std |
| `moving_average(x, w)`、`ema(x, alpha)` | 平滑（长度不变） |
| `episode_to_step_curve(returns, lengths, grid)` | episode 回报 → 环境步数网格 |
| `linear_schedule(a, b, T)`、`exponential_schedule(a, b, decay)` | ε / 学习率日程 |
| `ReplayBuffer(capacity, obs_dim, act_dim=None)` | `add(o,a,r,o2,done)`、`sample(B, rng)` → dict；`act_dim=None` 为离散动作。done 只记 terminated |
| `mlp(in, out, hidden=(64,64), activation=nn.ReLU, out_activation=None, out_gain=None)` | 全连接网络 |
| `soft_update(target, src, tau)`、`hard_update(target, src)` | 目标网络 |

### rlcourse.envs

| 环境 | 说明 |
|---|---|
| `GaussianBandit(k=10, seed, q_mean, q_std, reward_std, nonstationary_std)`、`BernoulliBandit(probs, seed)` | `pull(a)`、`q_true`、`optimal_action` |
| `GridWorld(layout, step_reward=-1, goal_reward=0, pit_reward=-100, pit_terminal=False, slip=0, max_steps=None, seed)` | 表格 MDP。`P[s][a] = [(p, s2, r, terminated)]`；`matrices()` → `(T[a,s,s'], R[a,s])`；`reset(seed)`、`step(a)` → `(s2, r, term, trunc, info)`；`to_rc`/`to_s`/`cell`/`terminal`/`wall`/`render_text(policy)`。地图 `LAYOUTS`：`basic4x4`、`cliff`、`parking` |
| `make_cliff(**kw)` | 悬崖行走 4×12（掉崖 −100 回起点） |
| `CarFollowingEnv(dt=0.1, horizon=300, a_min=-5, a_max=2, d0=5, t_headway=1.5, w_gap, w_dv, w_acc, w_jerk, collision_penalty=-100, hard_brake_prob=0.1, discrete_actions=None)` | gymnasium 跟车。观测 `[gap/50, v/30, Δv/10, a_prev/3]`；连续动作 = 加速度 m/s²；`discrete_actions=[...]` 时为 Discrete；info 含 gap、v_ego、v_lead、gap_des、cost_terms、collision |
| `acc_baseline(gap, v_ego, v_lead, ...)` | 经典 ACC 线性反馈基线 |
| `LaneChangeEnv(n_lanes=3, n_cars=12, dt=0.5, horizon=80, ...)` | gymnasium 换道，动作 0 保持 1 左 2 右 3 加速 4 减速；观测 16 维；info 含 lane、v、collision |

gymnasium 自带环境（CartPole-v1、MountainCar-v0、Pendulum-v1、Blackjack-v1）和 highway-env 也可用，但 highway-env 慢，尽量少用。

## 6. 写页面：rl_page

`lessons/NN_slug/build_page.py` 骨架（完整示例见 `lessons/_demo_template/`）：

```python
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
COURSE = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(COURSE, "site"))
sys.path.insert(0, HERE)                 # 让 import figures 找到本课的 figures.py
import rl_page as pp                     # 导入后 course/ 已在 sys.path，可 import rlcourse

from rlcourse.common import set_torch_threads
set_torch_threads(1)
import figures

page = pp.LessonPage(
    "08_dqn",                            # 与 catalog.py 一致；标题、编号、阶段、★、谱系图位置自动读取
    lead="一句话说明这课解决什么问题。",
    prerequisites=["会用 PyTorch 写一个 MLP", ("05 时序差分", "05_td_learning")],  # (文字, slug) 生成链接/即将推出
    roadmap_note="可选：本课在谱系图中的位置说明。",
    reading_minutes=25,
)
page.section("intuition", "Markdown……", pp.Callout("tip", "一句话直觉", "……"))
page.section("algorithm", pp.Pseudo("……"), pp.CodeFile("rlcourse/algos/dqn.py", snippet="update"))
page.section("simulation", pp.Figure(figures.fig_lr_sweep(), caption="……"))
if __name__ == "__main__":
    page.write()                         # -> lessons/08_dqn/index.html
```

- `figures.py` 放作图函数（每个返回一个 bokeh layout）；算法放 `rlcourse/algos/`；`build_page.py` 主要是文字。
- 同一课多个 agent 不要同时生成页面。

### 8 个小节（key 固定，顺序固定）

| key | 标题 | 内容 |
|---|---|---|
| `map` | 地图定位 | 自动生成：RL 谱系图（本课黄色高亮）、前置知识、本阶段路线；可追加内容 |
| `intuition` | 直觉 | 具体驾驶/生活场景；"它在估计什么、用什么目标更新"卡片 |
| `theory` | 原理 | 公式推导（不跳步） |
| `algorithm` | 算法与实现 | 伪代码 → Python（CodeFile + snippet） |
| `simulation` | 交互仿真 | ParamGrid 调参，多 seed 均值±范围 |
| `tuning` | 调参与失效模式 | 超参数敏感性、失败案例 |
| `production` | 工程实践 | 工业/自动驾驶里怎么用，与 classic-pnc 对照 |
| `exercises` | 练习与延伸阅读 | 分层练习、参考文献、本节小结 |

`page.section(key, *blocks, title=None)` 可以多次调用。小节里的 `### 三级标题` 自动进入左侧目录（`<h3 class="no-toc">` 除外）。

### 内容块

| 块 | 用途 |
|---|---|
| `str` / `pp.Markdown(text)` | Markdown（表格、列表、代码围栏），`$..$`、`$$..$$` 公式（KaTeX）。普通字符串里反斜杠写两次（`\\frac`），或用 `r"""…"""`。中文行之间的源码换行会自动合并（不出现多余空格）；`A*`、`RRT*` 这类星号自动转义 |
| `pp.Callout(kind, title, body)` | `note` 说明、`tip` 直觉、`warn` 注意、`key` 要点、`prod` 工程经验、`math` 数学小贴士；title=None 用默认标题 |
| `pp.Cards([(标题, md), …], columns=2)` | 并列对比 |
| `pp.Steps([(标题, md), …])` | 有先后顺序的步骤 |
| `pp.Pseudo(text, title="伪代码")` | 带行号伪代码，行首缩进保留（半角空格/全角空格/Tab） |
| `pp.CodeFile(path, snippet=None, lines=None, title=None, collapsed=True, caption="")` | 读 course/ 下的源文件（如 `rlcourse/algos/dqn.py`）。`collapsed=True` 折叠、`False` 展开、`None` 不可折叠 |
| `pp.Code(text, lang="python", title="")` | 直接给出的代码 |
| `pp.Answer(md, summary="点击查看答案")` | 折叠答案 / 选读推导 |
| `pp.Figure(bokeh_layout, caption="", wide=False)` | bokeh 交互图 |
| `pp.Image(path, caption="")` | 静态图片（course/ 内路径） |
| `pp.Html(raw)` | 原样 HTML |

代码片段标记（标记行不会出现在页面上）：

```python
# snippet-begin: update
def update(self, batch): ...
# snippet-end: update
```

### 作图

- `pp.make_figure(title, x_label, y_label, height=300, equal_aspect=False, **kw)`：统一风格，宽度自适应。
- 配色：`pp.COLORS["primary"]`（本课算法）、`["accent"]`（目标/最优值/基线）、`["danger"]`（失败/发散/碰撞）、`["muted"]`、`["ref"]`；多条曲线依次用 `pp.PALETTE`。
- 并排图直接写 `row(fig_a, fig_b, sizing_mode="stretch_width")`，渲染时自动换成 gridplot（消除 bokeh 并排残影）。
- **多 seed 曲线**：`pp.band_data(x, runs, lo_pct=0, hi_pct=100)` → `{"x","mean","lo","hi"}`；`pp.add_band(fig, source_or_dict, color=None, legend_label=None)` 画均值线 + 范围带。
- **回放**：`pp.playback(full_source, marker_source, columns=("x","y"), interval_ms=40, label="时间步")`；数据源随参数切换时进度自动复位。

### 参数网格（核心交互方式）

```python
def compute(lr, target_period):                      # 关键字 = Param.name
    runs = cached("08_dqn", "sweep", lambda: train_seeds(lr, target_period), version=1,
                  lr=lr, period=target_period)       # (n_seeds, n_points)，带缓存
    return {
        "curve": pp.band_data(steps, runs),          # 数据源名 -> 列字典
        "metrics": {"最终评估回报": runs[:, -1].mean()},
    }

grid = pp.ParamGrid([
    pp.Param("lr", [1e-4, 3e-4, 1e-3, 3e-3], "学习率", fmt="{:.0e}", default=1e-3),
    pp.Param("target_period", [1, 100, 1000], "目标网络同步周期", unit="步"),
], compute, workers=1)
fig = pp.make_figure("学习曲线", "环境步数", "评估回报（贪心策略，5 次平均）")
pp.add_band(fig, grid.source("curve"))
layout = grid.layout(fig, ncols=2)
```

- 所有组合在构造时一次算完，存进页面，滑块用 CustomJS 切换数据源，离线可用。字符串参数自动变下拉框。
- `workers>1` 时各组合用 fork 进程池并行（compute 可为闭包）。也可以先用 `pmap` 把所有 (组合, seed) 并行训练并缓存，再在 compute 里只读缓存——更容易控制并行度。
- 每个数据源在所有组合里列名必须一致，长度可以不同。组合数 ≤ 500，单页 ≤ 10 MB（曲线降采样，float32）。
- `grid.controls(ncols)` 只要控件和指标栏；`grid.results[(i, j)]` 取原始结果。

## 7. 训练与缓存约定

- 训练函数放 `rlcourse/algos/`，签名带 `seed`，内部用 `make_rng(seed)` / `set_global_seed(seed)`，**结果可复现**。
- 页面用到的训练结果全部经 `cached(...)` / `@disk_cache(...)` 缓存到 `.cache/<slug>/`；算法改动导致旧结果作废时把 `version` 加 1。`RLCOURSE_NO_CACHE=1` 强制重算。
- 预算：单课冷启动（无缓存）生成页面 ≤ 15 分钟；有缓存时 ≤ 1 分钟。用小环境、短训练、3~5 个 seed（表格方法可 10~30 个）。在 build_page 开头打印各阶段耗时便于检查。
- 多 seed / 多组合用 `pmap(..., workers≤4)`；子进程自动 torch 单线程。
- 测试（`test_*.py`）要快（单课 ≤ 30 s）：测算法的正确性（小问题上的已知解、收敛方向、形状），不要跑完整训练；测试不读写真实缓存（conftest 已把 `RLCOURSE_CACHE_DIR` 指向 /tmp）。

## 8. 课程完成标准

- `make test LESSON=NN_slug` 通过；`make page LESSON=NN_slug` 一次跑通，输出 `lessons/NN_slug/index.html`。
- 8 个小节都有内容；公式与代码一致；滑块可用；离线可打开；截图检查过排版（含深色模式可读性）。
- 训练曲线：多 seed 均值±范围，横轴单位清楚；每课至少一个超参数交互演示。
- 正文用中文；与 classic-pnc 的呼应只写"见 classic-pnc 第 N 课"。
- 不要 `git commit` / `push`（由负责人统一提交）。

## 9. 已知事项

- "上一课/下一课""本阶段路线"、谱系图站牌按"该课是否有 `build_page.py`（或 index.html）"判断是否已发布（`catalog.lesson_available`）；首页的"可阅读"按 index.html 是否存在（`catalog.lesson_ready`）。新增课程后跑一次 `make pages` 刷新所有页面导航。
- bokeh 的 Div 在 shadow DOM 里，页面 CSS 作用不到；指标栏样式内联在 `rl_page.METRICS_CSS`。图表面板在深色模式下保持白底。
- `pmap` / `ParamGrid(workers>1)` 用 fork：在已经启动了 torch 多线程计算的父进程里 fork 偶尔会卡住，所以在 build_page 开头就 `set_torch_threads(1)`，并尽量在父进程做 torch 训练之前完成并行部分。
- `CarFollowingEnv` 的连续动作空间不是 [-1, 1]（直接是 m/s²），gymnasium 的 env_checker 会给出警告；策略网络输出 tanh 后自行缩放到 `[a_min, a_max]`。
