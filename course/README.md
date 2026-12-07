# easyRL Reinforcement Learning Course

A from-scratch reinforcement learning course for beginners, written with autonomous-driving PnC engineers in mind. It has 18 lessons. Each lesson contains the theory, a Python implementation, small experiments, and one interactive single-page HTML.

- The style matches the classic-pnc course (classic planning and control for autonomous driving). Every page has the same 8 sections: map position, intuition, principles, algorithm, interactive simulation, tuning and failure modes, engineering practice, and exercises with further reading. The writing assumes no background and builds up step by step.
- Most examples come from driving: car following (the same problem as PID / LQR / MPC car following in classic-pnc), lane changing, and a parking-lot grid world. Pages refer to matching classic-pnc lessons in plain text ("see classic-pnc lesson N").
- The pages work offline. They are bokeh single-page HTML files with all results precomputed over parameter grids and switched in the browser with CustomJS. KaTeX and highlight.js are vendored locally.
- Everything runs on CPU. Each training process uses 1–2 threads. The experiments are small (small environments, few seeds, short training), and results are cached in `course/.cache/` (git-ignored).

Start reading at [`site/index.html`](site/index.html).

## Setup

The conda environment `rl-course` is a clone of the project's `easyrl` environment with bokeh and pygments added. It provides Python 3.10, numpy 1.26, torch 2.4 (CPU), gymnasium 0.29, highway-env 1.9, pytest, and markdown.

```bash
conda env create -f ../environment.yml           # only if the easyrl env does not exist yet
conda create --clone easyrl -n rl-course -y
~/miniconda3/envs/rl-course/bin/pip install --index-url https://pypi.org/simple "bokeh>=3,<4" pygments
```

The Makefile calls `~/miniconda3/envs/rl-course/bin/python` directly. It clears `PYTHONPATH` and caps the BLAS/torch threads at `THREADS=2`.

## Commands

Run these from the `course/` directory:

```bash
make test                         # pytest: tests/ + lessons/*/test_*.py
make test LESSON=08_dqn           # shared tests + one lesson
make pages                        # build every lesson page, then the index page
make page LESSON=08_dqn           # build one lesson + the index page
make index                        # build only site/index.html
make shot LESSON=08_dqn           # headless-Chrome full-page screenshot to /tmp/rlcourse-shots/
make clean-cache [LESSON=08_dqn]  # delete cached training results (all, or one lesson)
```

With a warm cache, `make pages` finishes in about 3 minutes. Without one, each lesson needs at most about 15 minutes of training.

## Layout

```
course/
├── site/          # index page, rl_page page builder, RL method map, catalog.py (lesson list), vendored KaTeX/highlight.js
├── rlcourse/      # shared Python package: common/ (cache, parallel map, seeding, replay buffer, networks, schedules, statistics), envs/, algos/ (one module per lesson)
├── lessons/<slug>/# build_page.py, figures, test_*.py, and the generated index.html
├── tests/         # shared tests (site, environments, common utilities)
└── docs/          # PLAN.md (syllabus), STYLE.md (writing style), DEVELOPING.md (dev conventions)
```

## Syllabus

| # | Lesson | Topic |
|---|---|---|
| 00 | `00_tour` | Course tour: what RL is and how it relates to PnC and optimal control |
| 01 | `01_bandits` | Multi-armed bandits: exploration vs. exploitation |
| 02 | `02_mdp` | MDPs and the Bellman equations |
| 03 | `03_dynamic_programming` | Dynamic programming: policy iteration and value iteration |
| 04 | `04_monte_carlo` | Monte Carlo methods |
| 05 | `05_td_learning` | Temporal difference: TD(0), SARSA, Q-learning |
| 06 | `06_nstep_eligibility` | n-step returns and eligibility traces, TD(λ) |
| 07 | `07_function_approx` | Function approximation and the deadly triad |
| 08 | `08_dqn` | DQN: experience replay and target networks |
| 09 | `09_dqn_improvements` | DQN improvements: Double / Dueling / PER / n-step |
| 10 | `10_reinforce` | Policy gradient: REINFORCE and baselines |
| 11 | `11_actor_critic` | Actor-Critic and GAE |
| 12 | `12_ppo` | PPO |
| 13 | `13_ddpg_td3` | Continuous control: DDPG and TD3 |
| 14 | `14_sac` | SAC: maximum-entropy RL |
| 15 | `15_model_based` | Model-based RL: Dyna and learned models + MPC |
| 16 | `16_imitation_offline` | Imitation learning and offline RL: BC, DAgger, CQL |
| 17 | `17_rl_for_driving` | RL in autonomous driving: reward design, safety layers, RL+MPC hybrids (capstone) |

Stages: 0 Getting started (00–01), 1 Tabular methods (02–06), 2 Value function approximation (07–09), 3 Policy methods (10–14), 4 Advanced topics and applications (15–17). `lessons/_demo_template` shows every page component and is not part of the syllabus.

---

# easyRL 强化学习课程

面向零基础读者的强化学习课程，读者设定为自动驾驶 PnC 工程师，共 18 课。每课包含原理讲解、Python 实现、小规模实验和一份交互式单页 HTML。

- 风格与 classic-pnc（自动驾驶经典规划控制课程）一致。每页都是同样的 8 节：地图定位、直觉、原理、算法、交互仿真、调参与失效模式、工程实践、练习与延伸阅读。写法不假设任何基础，一步步往上搭。
- 例子大多来自驾驶：跟车（与 classic-pnc 的 PID / LQR / MPC 跟车是同一个问题）、换道、停车场网格世界。和 classic-pnc 对应的地方只用文字写"见 classic-pnc 第 N 课"。
- 页面可离线打开。它们是 bokeh 单页 HTML：结果按参数网格预先算好，在浏览器里用 CustomJS 切换。KaTeX 和 highlight.js 都放在本地 vendor 目录里。
- 全部在 CPU 上运行，每个训练进程用 1~2 个线程。实验都很小（小环境、少 seed、短训练），训练结果缓存在 `course/.cache/`（已 gitignore）。

从 [`site/index.html`](site/index.html) 开始阅读。

## 环境安装

conda 环境 `rl-course` 由项目的 `easyrl` 环境克隆而来，另外装了 bokeh 和 pygments。环境里有 Python 3.10、numpy 1.26、torch 2.4（CPU）、gymnasium 0.29、highway-env 1.9、pytest 和 markdown。

```bash
conda env create -f ../environment.yml           # 只在还没有 easyrl 环境时需要
conda create --clone easyrl -n rl-course -y
~/miniconda3/envs/rl-course/bin/pip install --index-url https://pypi.org/simple "bokeh>=3,<4" pygments
```

Makefile 直接调用 `~/miniconda3/envs/rl-course/bin/python`，会清空 `PYTHONPATH`，并把 BLAS/torch 线程数限制为 `THREADS=2`。

## 常用命令

在 `course/` 目录下运行：

```bash
make test                         # pytest：tests/ + lessons/*/test_*.py
make test LESSON=08_dqn           # 公共测试 + 这一课
make pages                        # 逐课生成页面，最后生成首页
make page LESSON=08_dqn           # 只生成一课 + 首页
make index                        # 只生成首页 site/index.html
make shot LESSON=08_dqn           # headless chrome 整页截图到 /tmp/rlcourse-shots/
make clean-cache [LESSON=08_dqn]  # 删除训练缓存（全部，或某一课）
```

有缓存时 `make pages` 大约 3 分钟跑完。没有缓存时，每课的训练时间最多约 15 分钟。

## 目录结构

```
course/
├── site/          # 首页、页面生成器 rl_page、RL 方法谱系图、catalog.py（课程清单）、本地 KaTeX/highlight.js
├── rlcourse/      # 公共 Python 包：common/（缓存、并行 map、随机种子、回放缓冲、网络、日程、统计）、envs/、algos/（每课一个模块）
├── lessons/<slug>/# build_page.py、图表、test_*.py，以及生成的 index.html
├── tests/         # 公共测试（站点、环境、公共工具）
└── docs/          # PLAN.md（课程规划）、STYLE.md（写作风格）、DEVELOPING.md（开发约定）
```

## 课程表

| 编号 | 目录 | 标题 |
|---|---|---|
| 00 | `00_tour` | 课程导览：RL 是什么，与 PnC/最优控制的关系 |
| 01 | `01_bandits` | 多臂赌博机：探索与利用 |
| 02 | `02_mdp` | MDP 与贝尔曼方程 |
| 03 | `03_dynamic_programming` | 动态规划：策略迭代与值迭代 |
| 04 | `04_monte_carlo` | 蒙特卡洛方法 |
| 05 | `05_td_learning` | 时序差分：TD(0)、SARSA、Q-learning |
| 06 | `06_nstep_eligibility` | n 步回报与资格迹 TD(λ) |
| 07 | `07_function_approx` | 函数逼近与致命三角 |
| 08 | `08_dqn` | DQN：经验回放与目标网络 |
| 09 | `09_dqn_improvements` | DQN 改进：Double / Dueling / PER / n-step |
| 10 | `10_reinforce` | 策略梯度 REINFORCE 与基线 |
| 11 | `11_actor_critic` | Actor-Critic 与 GAE |
| 12 | `12_ppo` | PPO |
| 13 | `13_ddpg_td3` | 连续控制：DDPG 与 TD3 |
| 14 | `14_sac` | SAC 最大熵强化学习 |
| 15 | `15_model_based` | 基于模型的 RL：Dyna 与学习模型 + MPC |
| 16 | `16_imitation_offline` | 模仿学习与离线 RL：BC、DAgger、CQL |
| 17 | `17_rl_for_driving` | 自动驾驶中的 RL：奖励设计、安全层与 RL+MPC 混合（综合项目） |

阶段划分：阶段 0 入门（00–01）、阶段 1 表格方法（02–06）、阶段 2 值函数逼近（07–09）、阶段 3 策略方法（10–14）、阶段 4 进阶与应用（15–17）。`lessons/_demo_template` 演示页面的全部组件，不算正式课程。
