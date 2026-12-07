# easyRL 强化学习课程规划

面向零基础读者（设定为自动驾驶 PnC 工程师）的强化学习课程，共 18 课 + 1 篇模板示例。
每课 = 原理 + Python 实现（`rlcourse/algos/`）+ 小规模实验 + 一份交互式单页 HTML（`lessons/<slug>/index.html`）。
写作风格见 [STYLE.md](STYLE.md)，开发约定见 [DEVELOPING.md](DEVELOPING.md)。

课程目录名（slug）已固定，与 `site/catalog.py` 一致，不要改。

## 总体设计

- **贯穿例子**：
  - 表格阶段：网格世界（`GridWorld`，含"停车场"地图）和悬崖行走（`make_cliff`），02→06 课反复使用，DP / MC / TD / n 步在同一张地图上对比。
  - 深度阶段：跟车环境（`CarFollowingEnv`，与 classic-pnc 的 PID / LQR / MPC 跟车是同一个问题），00、08 课用离散动作版，15、17 课用连续版；经典 ACC 反馈 `acc_baseline` 作为对照基线。连续控制（12/13/14/16 课）实际用的是各课自带的车道保持（横向控制）环境 + LQR 基线（`algos/ppo_lane_keeping.py`、`algos/ddpg_td3_env.py`、`algos/imitation_offline_env.py`；14 课复用 13 课的环境，另加 Pendulum）。
  - 决策阶段：三车道换道（`LaneChangeEnv`），17 课使用（11 课的 `make_env("LaneChange")` 留作练习入口，正文实验用 CartPole 和 RoadChain）；CartPole（gymnasium 自带）作为深度 RL 的"冒烟测试"环境（10、11 课）。
- **与 classic-pnc 呼应**：只写文字"见 classic-pnc 第 N 课"，不做跨仓库链接。
- **计算预算**：只用 CPU；每个训练进程 `torch.set_num_threads(1~2)`；单课生成页面的总训练时间 ≤ 15 分钟（有缓存时 ≤ 1 分钟）；多 seed（通常 3~5 个）用 `pmap` 并行，单课并行进程 ≤ 4。
- **展示随机性**：所有训练曲线都是多 seed"均值 ± 范围"，横轴写明是 episode 还是环境步数。

## 阶段与课程

| 编号 | slug | 标题 | 谱系分区 | 算法模块（建议） |
|---|---|---|---|---|
| 00 | 00_tour | 课程导览：RL 是什么，与 PnC/最优控制的关系 | 问题设定 | `algos/tour.py` |
| 01 | 01_bandits | 多臂赌博机：探索与利用 | 问题设定 | `algos/bandits.py` |
| 02 | 02_mdp | MDP 与贝尔曼方程 | 问题设定 | `algos/mdp.py` |
| 03 | 03_dynamic_programming | 动态规划：策略迭代与值迭代 | 表格方法 | `algos/dynamic_programming.py` |
| 04 | 04_monte_carlo | 蒙特卡洛方法 | 表格方法 | `algos/monte_carlo.py` |
| 05 | 05_td_learning | 时序差分：TD(0)、SARSA、Q-learning | 表格方法 | `algos/td.py` |
| 06 | 06_nstep_eligibility | n 步回报与资格迹 TD(λ) | 表格方法 | `algos/nstep.py` |
| 07 | 07_function_approx | 函数逼近与致命三角 | 值函数逼近 | `algos/function_approx.py` |
| 08 | 08_dqn | DQN：经验回放与目标网络 | 值函数逼近 | `algos/dqn.py` |
| 09 | 09_dqn_improvements | DQN 改进：Double / Dueling / PER / n-step | 值函数逼近 | `algos/dqn_ext.py` |
| 10 | 10_reinforce | 策略梯度 REINFORCE 与基线 | 策略梯度 | `algos/reinforce.py` |
| 11 | 11_actor_critic | Actor-Critic 与 GAE | Actor-Critic | `algos/actor_critic.py` |
| 12 | 12_ppo | PPO | Actor-Critic | `algos/ppo.py` |
| 13 | 13_ddpg_td3 | 连续控制：DDPG 与 TD3 | Actor-Critic | `algos/ddpg_td3.py` |
| 14 | 14_sac | SAC 最大熵强化学习 | Actor-Critic | `algos/sac.py` |
| 15 | 15_model_based | 基于模型的 RL：Dyna 与学习模型 + MPC | 模型·离线·模仿 | `algos/model_based.py` |
| 16 | 16_imitation_offline | 模仿学习与离线 RL：BC、DAgger、CQL | 模型·离线·模仿 | `algos/imitation_offline.py` |
| 17 | 17_rl_for_driving | 自动驾驶中的 RL：奖励设计、安全层与 RL+MPC 混合（综合项目） | 模型·离线·模仿 | `algos/driving.py` |

阶段划分：阶段 0 入门（00–01）；阶段 1 表格方法（02–06）；阶段 2 值函数逼近（07–09）；阶段 3 策略方法（10–14）；阶段 4 进阶与应用（15–17）。

## 各课要点

每课都要回答：**它在估计什么？用什么目标更新？** 下面的"交互"是至少要有的 ParamGrid 演示，可以更多。

### 阶段 0：入门

**00_tour 课程导览**
- 智能体-环境循环、状态/动作/奖励/回报、策略与价值；RL 与监督学习的区别（没有标签，只有延迟的奖励）。
- 与最优控制的对应：代价 ↔ 负奖励、动力学模型 ↔ 环境、LQR/HJB ↔ 贝尔曼方程（见 classic-pnc 第 15 课）；MPC 是"在线规划"，RL 是"离线学一个策略"（见 classic-pnc 第 17、49 课）。
- 交互：跟车环境里，经典 ACC 基线 vs 随机策略 vs 一个预训练的小策略（缓存），看轨迹与累计奖励；一张 RL 方法谱系图（复用首页 SVG）。
- 课程路线与读法。

**01_bandits 多臂赌博机**
- ε-greedy、乐观初值、UCB、梯度赌博机（softmax 偏好）、Thompson 采样（选讲）；平稳 vs 非平稳（常数步长）。
- 驾驶例子：通勤路线选择、仿真测试场景采样。
- 交互：ε × 步长网格；算法下拉对比（多 seed 均值±范围，横轴=拉杆次数）；非平稳开关。

### 阶段 1：表格方法

**02_mdp MDP 与贝尔曼方程**
- 马尔可夫性、转移概率、折扣回报、策略、$V^\pi$、$Q^\pi$、贝尔曼期望方程与最优方程；矩阵形式 $V=(I-\gamma P^\pi)^{-1}R^\pi$ 直接求解。
- 交互：停车场网格中 γ × 打滑概率 × 策略（随机/贪心/手写）切换，看 $V^\pi$ 热力图；"回报"随 γ 的直觉（有效视野 $1/(1-\gamma)$）。
- 呼应：classic-pnc 第 15 课（HJB 是连续时间的贝尔曼方程）。

**03_dynamic_programming 动态规划**
- 策略评估（迭代）、策略改进定理、策略迭代、值迭代、收敛性（压缩映射，直觉层面）、异步 DP。
- 交互：迭代轮数滑块回放 V 与策略的演化；策略迭代 vs 值迭代收敛速度；γ、打滑概率的影响。
- 呼应：classic-pnc 第 29 课（Dijkstra 是确定性最短路的 DP）、第 35 课（ST 图 DP 速度规划）。

**04_monte_carlo 蒙特卡洛方法**
- 首次访问 / 每次访问 MC 预测、MC 控制（探索性起点、ε-soft）、离策略与重要性采样（普通 vs 加权，方差问题）。
- 环境：悬崖 / 21 点（可选，gymnasium Blackjack）。
- 交互：episode 数 × ε 网格；估计误差 vs episode（多 seed）；重要性采样方差演示。

**05_td_learning 时序差分**
- TD(0) 预测、bootstrap 的含义；SARSA（同策略）vs Q-learning（离策略）vs 期望 SARSA；最大化偏差（引出 Double Q）。
- 交互：悬崖行走经典对比（SARSA 走安全路、Q-learning 贴崖），α × ε 网格，路径可视化与回放；TD vs MC 在随机游走上的误差曲线。
- 驾驶类比：保守驾驶策略 vs 最优但贴边的策略。

**06_nstep_eligibility n 步回报与资格迹**
- n 步 TD、n 步 SARSA、λ-回报、前向/后向视角、资格迹（累积/替换）、TD(λ) 与 SARSA(λ)。
- 交互：n × α 网格的 RMS 误差 U 形曲线（Sutton 图 7.2 风格），λ 滑块看资格迹衰减与学习速度。

### 阶段 2：值函数逼近

**07_function_approx 函数逼近与致命三角**
- 线性函数逼近、特征（状态聚合、tile coding、RBF）、半梯度 TD、致命三角（函数逼近 + bootstrap + 离策略）与 Baird 反例。
- 交互：特征类型 × 分辨率看逼近质量；Baird 反例中权重发散的演示（离策略开关）。
- 环境：随机游走 1000 状态 / 山地车（gymnasium MountainCar，tile coding）。

**08_dqn DQN**
- 神经网络 Q、经验回放（打破相关性）、目标网络（稳定目标）、ε 日程、Huber 损失、terminated vs truncated 的正确处理。
- 环境：CartPole（冒烟）→ 离散动作跟车 `CarFollowingEnv(discrete_actions=...)`，与 `acc_baseline` 对比。
- 交互：回放容量 × 目标网络更新周期（消融：去掉回放/目标网络）；训练曲线横轴=环境步数；学到的策略回放（间距、速度、加速度曲线）。
- 呼应：classic-pnc 第 8 课（PID 跟车）。

**09_dqn_improvements DQN 改进**
- Double DQN（过估计）、Dueling 结构、优先经验回放（SumTree，重要性权重）、n-step 回报；Rainbow 一览。
- 交互：组件开关组合（下拉）对比学习曲线；Q 值过估计曲线（估计 Q vs 真实回报）。

### 阶段 3：策略方法

**10_reinforce 策略梯度**
- 策略参数化（softmax / 高斯）、策略梯度定理（对数导数技巧，推导不跳步）、REINFORCE、基线降方差、回报标准化。
- 环境：CartPole、短视野跟车。
- 交互：有无基线 × 学习率；梯度估计方差随 batch 大小的变化。

**11_actor_critic Actor-Critic 与 GAE**
- 优势函数、A2C（同步多环境）、TD 误差作优势、GAE(λ) 在偏差-方差之间折中、熵正则。
- 环境：CartPole、换道 `LaneChangeEnv`。（实际实现：CartPole + 可精确求解的 RoadChain 小 MDP。）
- 交互：λ × γ 网格；评论家学习率相对演员学习率。

**12_ppo PPO**
- 信赖域直觉（TRPO 一句话）、裁剪目标、多轮小批量更新、价值裁剪/优势标准化/学习率退火等工程细节、KL 监控。
- 环境：换道决策（离散），或连续跟车。（实际实现：向量化车道保持环境 + LQR 基线，`algos/ppo_lane_keeping.py`。）
- 交互：裁剪系数 ε × 更新轮数；KL 与裁剪比例曲线；"PPO 的 37 个细节"中最关键的几个开关。

**13_ddpg_td3 连续控制：DDPG 与 TD3**
- 确定性策略梯度、DDPG（Actor + Q 评论家 + 回放 + 目标网络 + 探索噪声）、TD3 三件套（双 Q 取小、目标策略平滑、延迟更新）。
- 环境：连续跟车 `CarFollowingEnv()`，与 `acc_baseline`、LQR（见 classic-pnc 第 14、15 课）对比。（实际实现：车道保持环境 + LQR 横向控制基线，`algos/ddpg_td3_env.py`。）
- 交互：探索噪声 × τ；DDPG vs TD3 的过估计与稳定性（多 seed）。

**14_sac SAC**
- 最大熵目标、软 Q 与软贝尔曼方程、重参数化技巧、tanh 压缩的对数概率修正、自动温度调节。
- 环境：连续跟车（与 13 课同设定对比）。（实际实现：Pendulum + 13 课的车道保持环境。）
- 交互：温度 α（固定/自动）× 目标熵；策略熵曲线；与 TD3 对比样本效率。

### 阶段 4：进阶与应用

**15_model_based 基于模型的 RL**
- Dyna-Q（表格，规划步数）；学习动力学模型（MLP / 集成）+ 随机打靶 / CEM 的 MPC；模型误差累积与"模型利用"问题。
- 环境：网格世界（Dyna）、跟车（学模型 + MPC），与已知模型 MPC（见 classic-pnc 第 17、19 课）对比。
- 交互：Dyna 规划步数 × 环境变化；模型数据量 × MPC 视野看闭环效果。

**16_imitation_offline 模仿学习与离线 RL**
- 行为克隆（BC）与协变量偏移（误差复合）、DAgger、离线 RL 的分布外动作问题、CQL（保守 Q）。
- 数据：用 `acc_baseline` / 规则换道策略生成专家与混合质量数据集。（实际实现：车道保持环境 + LQR 专家，`algos/imitation_offline_env.py`。）
- 交互：示范数据量 × 噪声；BC vs DAgger vs CQL 在不同数据质量下的表现。

**17_rl_for_driving 自动驾驶中的 RL（综合项目）**
- 奖励设计（稀疏 vs 稠密、奖励黑客实例、多目标权重）、安全层（动作屏蔽、基于 TTC/RSS 的安全过滤，见 classic-pnc 第 41 课）、RL + MPC 混合（RL 出决策/参考，MPC 跟踪；残差 RL）、sim-to-real 与评估。
- 环境：跟车 + 换道组合；可选 highway-env 作对照。
- 交互：奖励权重 × 安全层开关看碰撞率与舒适度；纯 RL vs RL+安全层 vs 纯规则对比表。
- 呼应：classic-pnc 第 39（IDM/MOBIL）、42（完整 PnC 闭环）、49（RL 与经典 PnC 对比）课。

## 模板示例

`lessons/_demo_template`：演示 rl_page 全部组件（8 节结构、公式、提示框、卡片、步骤、伪代码、代码文件片段、折叠答案、参数网格、多 seed 均值±范围、时间回放、并排图）。不进首页正式目录与谱系图。

## 完成状态（2026-12-08）

### 课程清单

18 课全部完成（00_tour … 17_rl_for_driving），另有模板示例 `_demo_template`。每课都有 `rlcourse/algos/` 实现、`lessons/<slug>/test_*.py` 测试和生成好的 `index.html`。首页 `site/index.html` 显示 18/18 课已就绪。

- 页面大小 1.9–3.7 MB（全部 < 4 MB；最大的是 07 课 3.7 MB、06 课 3.6 MB）。有缓存时 `make pages` 全部重新生成约 2 分 50 秒。
- 用 headless Chrome 加载首页和 19 个课程页：JS 报错 0、KaTeX 错误 0，bokeh 文档都正常进入 idle；1349 个本地 href/src 和页内锚点全部存在。bokeh 内联 JS 里有一个 MathJax CDN 地址，但只有图表标签里写了 TeX 才会去加载；本课程的图表标签里没有 TeX，所以页面仍能离线打开。

### 测试

`make test`：327 个测试全部通过，约 125 s（2 线程）。

| 范围 | 测试数 |
|---|---|
| tests/（common / envs / site） | 34 |
| 00–05 | 9 / 19 / 17 / 12 / 15 / 22 |
| 06–11 | 24 / 20 / 10 / 11 / 16 / 18 |
| 12–17 | 12 / 26 / 17 / 15 / 13 / 15 |
| _demo_template | 2 |

### 单课 review 统计

每课 review 循环在 0 个明显 bug 时停，最多 3 轮。下表把两次 workflow 运行（wf_9db3460c-f01、wf_dba026b7-2d3）里成功完成的轮次合并在一起，按顺序列出每轮发现的明显 bug 数。所有明显 bug 都已修复。

| 课 | 成功轮数 | 各轮明显 bug | 合计 | 结束状态 |
|---|---|---|---|---|
| 00 | 3 | 5, 3, 0 | 8 | 清零 |
| 01 | 4 | 1, 2, 2, 0 | 5 | 清零 |
| 02 | 3 | 3, 1, 0 | 4 | 清零 |
| 03 | 3 | 4, 1, 1 | 6 | 到 3 轮上限 |
| 04 | 4 | 5, 1, 1, 0 | 7 | 清零 |
| 05 | 2 | 3, 1 | 4 | 第 2 轮 API 断连，未闭环 |
| 06 | 3 | 1, 2, 1 | 4 | 到 3 轮上限 |
| 07 | 4 | 7, 2, 1, 2 | 12 | 到 3 轮上限 |
| 08 | 2 | 4, 0 | 4 | 清零 |
| 09 | 3 | 4, 1, 0 | 5 | 清零 |
| 10 | 3 | 5, 2, 3 | 10 | 到 3 轮上限 |
| 11 | 0 | — | 0 | 每次都 API 断连，没有单课 review |
| 12 | 3 | 3, 3, 0 | 6 | 清零 |
| 13 | 3 | 5, 3, 0 | 8 | 清零 |
| 14 | 3 | 3, 3, 0 | 6 | 清零 |
| 15 | 0 | — | 0 | 每次都 API 断连，没有单课 review |
| 16 | 1 | 3 | 3 | 第 2 轮 API 断连，未闭环 |
| 17 | 3 | 4, 3, 2 | 9 | 到 3 轮上限 |
| 合计 | 47 | | 101 | |

没有闭环的课（03/05/06/07/10/11/15/16/17）后面都由整体 review 的分区审稿人继续审查了 6 轮。

### 整体 review 统计

5 位审稿人并行审查：G1 = site/common/docs + 00–03，G2 = 04–08，G3 = 09–13，G4 = 14–17，G5 = 跨课一致性、全站渲染与链接、测试质量。目标是连续 3 轮 0 个明显 bug，最多 6 轮。

| 轮 | G1 | G2 | G3 | G4 | G5 | 合计 |
|---|---|---|---|---|---|---|
| 1 | 1 | 0 | 2 | 2 | 4 | 9 |
| 2 | 1 | 1 | 0 | 2 | 0 | 4 |
| 3 | 0 | 0 | 0 | 0 | 2 | 2 |
| 4 | 0 | 0 | 0 | 0 | 2 | 2 |
| 5 | 0 | 0 | 0 | 0 | 1 | 1 |
| 6 | 0 | 0 | 0 | 2 | 2 | 4 |

6 轮共发现 22 个明显 bug，都已修复。但一直没有达到连续 3 轮无 bug：第 6 轮仍发现 4 个（15 课正文把"达到 ACC 的 1.2 倍以内"写成"追上 ACC"、15 课 ms_per_step 分母、15/03 课路线说明的课数与"第一课"表述、driving.py 注释里的 dt），修完后没有再审一轮验证。G1–G3 区域已连续 4 轮为 0。

### 遗留问题

1. 整体 review 在 6 轮上限停止，没有满足"连续 3 轮无明显 bug"；第 6 轮的 4 处修复没有经过下一轮复核（已重跑 pytest、重新生成页面、headless 检查通过）。
2. 11、15 课从未完成单课 review，05、16 课的单课 review 没有闭环；这几课只经过整体 review（G3/G4/G2 各 6 轮）。
3. 03 课 `stop_line_step`：一步内速度降到 0 时仍按 (v+0)/2·dt 算位移，低速最后一步的停车距离略大。docstring 写明了这一点，DP 与 LQR 用的是同一模型，所以对比结论不受影响；为了不让 03 课缓存和页面数字全部失效，没有改。
4. 深色模式下 bokeh 图仍是白底面板（公共 rl.css 的设计）。
5. 页面里少量计时数字（如 03 课"约 0.6 s"）会随机器负载变化。
6. 小的措辞问题：13 课把 TD3 曲线叫"蓝绿线"，其他地方叫"青"；10 课实验 2 的模板计数为 0 时显示"只有 0 / 20 个 seed"。
7. 冷启动（无缓存）重算整站没有一次完整计时；单课冷启动最慢的是 00 课，约 325 s。
