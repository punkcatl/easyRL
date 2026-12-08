"""第 16 课：模仿学习（BC、DAgger）与离线 RL（离线 DQN、CQL）。

内容：
  1. 走钢丝玩具：BC 的期望失误数 ≈ εT²/2，DAgger ≈ εT（解析式 + 蒙特卡洛）
  2. 行为克隆 BC：在专家示范 (s, a*) 上做监督回归
  3. DAgger：让学生自己开，专家在学生到过的状态上补标签，数据聚合后重训
  4. 一维"外推误差"玩具：只在少数动作上有数据时，拟合出的 Q 在没数据的动作上乱估，max 专挑高估的
  5. 离线 DQN 与 CQL（离散动作）：同一份固定数据集，比较 Q 值估计与真实表现

环境与专家见 imitation_offline_env.py。所有训练函数带 seed，结果可复现。
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field, replace
from typing import Optional

import numpy as np

from .imitation_offline_env import (LaneParams, LQRExpert, OBS_DIM, RASTER_DIM, eval_set, init_states,
                                    lane_raster, make_roads, observe, rollout)


# ===========================================================================
# 1. 走钢丝玩具：误差复合 O(T²) vs O(T)
# ===========================================================================
# snippet-begin: tightrope
def tightrope_expected_cost(eps: float, T: int):
    """走钢丝：学生在"专家见过的状态"上每步以概率 eps 犯错；一旦犯错就掉进没见过的状态，
    之后每一步都算犯错（再也回不来）。返回 (BC 的期望失误数, DAgger 的期望失误数) 随 t=1..T 的累计值。

    BC：第 t 步还没掉下去的概率 (1-eps)^(t-1)，所以第 t 步犯错的概率 = 1 - (1-eps)^t，
        累计 Σ_{t=1}^T [1 - (1-eps)^t] ≈ eps T² / 2（eps T 小时）。
    DAgger：学生在自己会到的状态上也学过，每一步的犯错概率都是 eps，累计 eps T。
    """
    t = np.arange(1, T + 1)
    bc = np.cumsum(1.0 - (1.0 - eps) ** t)
    dagger = eps * t.astype(float)
    return bc, dagger


def tightrope_simulate(eps: float, T: int, n: int, rng: np.random.Generator):
    """蒙特卡洛验证：n 次 BC 学生走钢丝，返回每次的累计失误数 (n, T)。"""
    err = rng.random((n, T)) < eps
    fallen = np.cumsum(err, axis=1) > 0          # 第一次犯错之后一直"掉在下面"
    return np.cumsum(fallen, axis=1)
# snippet-end: tightrope


# ===========================================================================
# 2-3. BC 与 DAgger
# ===========================================================================
@dataclass
class ILConfig:
    hidden: tuple = (64, 64)
    lr: float = 1e-3
    batch: int = 256
    steps_first: int = 1500     # 第一次训练的梯度步数
    steps_iter: int = 500       # DAgger 每轮重训（热启动）的梯度步数
    features: str = "raster"    # 学生的输入："raster" = 车道线鸟瞰图（300 维）；"state" = 真实低维状态


def featurize(obs: np.ndarray, cfg: ILConfig, p: LaneParams = LaneParams()) -> np.ndarray:
    return lane_raster(obs, p) if cfg.features == "raster" else np.asarray(obs, dtype=np.float32)


def make_policy_net(cfg: ILConfig):
    import torch.nn as nn
    from rlcourse.common.nets import mlp

    in_dim = RASTER_DIM if cfg.features == "raster" else OBS_DIM
    return mlp(in_dim, 1, hidden=cfg.hidden, out_activation=nn.Tanh)


def torch_policy(net, cfg: ILConfig, p: LaneParams = LaneParams()):
    """把网络包成"低维观测进、转角出"的策略函数（内部先把观测画成学生看到的图）。"""
    import torch

    def act(obs):
        with torch.no_grad():
            x = torch.as_tensor(featurize(obs, cfg, p))
            return net(x).squeeze(-1).numpy().astype(float)
    return act


# snippet-begin: bc
def bc_fit(net, X: np.ndarray, Y: np.ndarray, steps: int, cfg: ILConfig,
           rng: np.random.Generator, opt=None):
    """行为克隆 = 监督回归：最小化 (1/N) Σ_i (π_θ(x_i) - a*_i)²。X 是学生看到的输入，Y 是专家动作。"""
    import torch

    if opt is None:
        opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    X = torch.as_tensor(X, dtype=torch.float32)
    Y = torch.as_tensor(Y, dtype=torch.float32).reshape(-1, 1)
    losses = np.empty(steps)
    for k in range(steps):
        idx = torch.as_tensor(rng.integers(0, len(X), size=min(cfg.batch, len(X))))
        loss = ((net(X[idx]) - Y[idx]) ** 2).mean()           # 均方误差：回归专家动作
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses[k] = loss.item()
    return opt, losses
# snippet-end: bc


def collect_demos(n_demos: int, noise: float, seed: int, p: LaneParams = LaneParams()):
    """专家在 n_demos 条随机道路上各开一遍。执行的是 a* + 噪声，记录的标签是干净的 a*。"""
    rng = np.random.default_rng(seed)
    roads = make_roads(rng, n_demos, p)
    ey0, epsi0 = init_states(rng, n_demos, p)
    expert = LQRExpert(p)
    out = rollout(expert, roads, ey0, epsi0, p, noise=noise, rng=rng, label_fn=expert)
    return out["obs"], out["label"]


def evaluate_policy(policy, p: LaneParams = LaneParams(), n: int = 24, seed: int = 777, gamma: float = 0.95):
    roads, ey0, epsi0 = eval_set(n, seed, p)
    o = rollout(policy, roads, ey0, epsi0, p, gamma=gamma)
    return {"abs_ey": np.abs(o["ey"]).mean(axis=0), "offroad": float(o["offroad"].mean()),
            "ret": float(o["ret"].mean()), "ret_sum": float(o["ret_sum"].mean()),
            "steps_alive": float(o["alive"].sum(axis=1).mean() - 1)}


def train_bc(n_demos: int, noise: float, seed: int, cfg: ILConfig = ILConfig(),
             p: LaneParams = LaneParams(), n_eval: int = 24, return_net: bool = False):
    """行为克隆：专家开 n_demos 条道路（执行时加噪声 noise，标签是干净的专家动作），一次训练。"""
    from rlcourse.common import set_global_seed

    set_global_seed(seed)
    rng = np.random.default_rng(seed + 1)
    obs, act = collect_demos(n_demos, noise, seed, p)
    net = make_policy_net(cfg)
    opt, _ = bc_fit(net, featurize(obs, cfg, p), act, cfg.steps_first, cfg, rng)
    res = evaluate_policy(torch_policy(net, cfg, p), p, n_eval)
    res["n_samples"] = len(obs)
    if return_net:
        return res, (net, opt, obs, act, rng)
    return res


# snippet-begin: dagger
def train_dagger(n_iters: int, noise: float, seed: int, cfg: ILConfig = ILConfig(),
                 p: LaneParams = LaneParams(), beta0: float = 0.5, n_eval: int = 24):
    """DAgger：第 1 轮 = 1 条专家示范上的 BC；之后第 i 轮让"混合司机"开 1 条新道路——
    每一步以概率 β_i = beta0^(i-1) 用专家的动作、否则用学生的动作（β 逐轮减小，越来越多由学生自己开）；
    专家在走到的每个状态上给标签 a*(s)，并入数据集，热启动重训。
    返回每一轮的评估结果列表：第 i 项 = 用了 i 条"专家标注的道路"后的学生。
    """
    expert = LQRExpert(p)
    res1, (net, opt, D_obs, D_act, rng) = train_bc(1, noise, seed, cfg, p, n_eval, return_net=True)
    history = [res1]
    roads_rng = np.random.default_rng(seed + 2)
    for i in range(2, n_iters + 1):
        beta = beta0 ** (i - 1)
        student = torch_policy(net, cfg, p)

        def driver(obs, student=student, beta=beta):              # 每一步：专家或学生开
            use_expert = roads_rng.random(len(obs)) < beta
            return np.where(use_expert, expert(obs), student(obs))

        roads = make_roads(roads_rng, 1, p)
        ey0, epsi0 = init_states(roads_rng, 1, p)
        o = rollout(driver, roads, ey0, epsi0, p, label_fn=expert)               # 专家在走到的状态上标注
        D_obs = np.concatenate([D_obs, o["obs"]])                                 # 数据聚合
        D_act = np.concatenate([D_act, o["label"]])
        opt, _ = bc_fit(net, featurize(D_obs, cfg, p), D_act, cfg.steps_iter, cfg, rng, opt)  # 热启动重训
        ev = evaluate_policy(torch_policy(net, cfg, p), p, n_eval)
        ev["n_samples"] = len(D_obs)
        history.append(ev)
    return history
# snippet-end: dagger


# ===========================================================================
# 4. 一维外推误差玩具（单状态、很多动作）
# ===========================================================================
def toy_true_q(a: np.ndarray) -> np.ndarray:
    """单状态问题的真实 Q(a)：最优动作在 a=0.3 附近。"""
    return 1.0 - 2.0 * (a - 0.3) ** 2


def _rbf(a, centers, width):
    return np.exp(-0.5 * ((a[:, None] - centers[None, :]) / width) ** 2)


# snippet-begin: toy_cql
def toy_fit_q(data_a: np.ndarray, data_r: np.ndarray, grid: np.ndarray, alpha: float,
              rng: np.random.Generator, n_feat: int = 15, width: float = 0.15,
              steps: int = 3000, lr: float = 0.05, init_std: float = 1.0):
    """用 RBF 特征的线性模型 Q_w(a) = w·φ(a) 拟合离线数据，损失 =
        ½·mean_i (Q(a_i) - r_i)²  +  α·[ logsumexp_a Q(a)  -  mean_i Q(a_i) ]
    第二项就是 CQL 正则：压低所有动作（按 softmax 权重）、抬高数据里的动作。
    w 随机初始化（模拟网络初始值的任意性）；没有数据的动作只受初始化和正则影响。
    """
    centers = np.linspace(grid.min(), grid.max(), n_feat)
    Phi_g = _rbf(grid, centers, width)            # (G, F)
    Phi_d = _rbf(data_a, centers, width)          # (N, F)
    w = init_std * rng.standard_normal(n_feat)
    for _ in range(steps):
        qd = Phi_d @ w
        qg = Phi_g @ w
        sm = np.exp(qg - qg.max())
        sm /= sm.sum()
        grad = Phi_d.T @ (qd - data_r) / len(data_a)            # ∂ 均方项
        grad += alpha * (Phi_g.T @ sm - Phi_d.mean(axis=0))     # ∂ CQL 项（logsumexp 的梯度是 softmax）
        w -= lr * grad
    return Phi_g @ w
# snippet-end: toy_cql


# snippet-begin: cql_tabular
def cql_tabular_fixed_point(backup: np.ndarray, pi_beta: np.ndarray, mu: np.ndarray, alpha: float) -> np.ndarray:
    """表格 CQL 策略评估的不动点（原理一节第 7 步，式 (9)）：
        Q(s,a) = B Q(s,a) - α [ μ(a|s) / π_β(a|s) - 1 ]
    backup / pi_beta / mu 形状相同（最后一维是动作）。π_β = 0 的动作在表格情形下会被压到 -∞。"""
    with np.errstate(divide="ignore"):
        return backup - alpha * (mu / pi_beta - 1.0)


def cql_tabular_solve(r: np.ndarray, pi_beta: np.ndarray, mu: np.ndarray, alpha: float,
                      steps: int = 20000, lr: float = 0.05) -> np.ndarray:
    """单状态、γ = 0 时直接对 CQL 目标做梯度下降（验证上面的不动点）：
        L(Q) = α ( Σ_a μ(a) Q(a) - Σ_a π_β(a) Q(a) ) + ½ Σ_a π_β(a) (Q(a) - r(a))²"""
    Q = np.zeros_like(r, dtype=float)
    for _ in range(steps):
        Q -= lr * (alpha * (mu - pi_beta) + pi_beta * (Q - r))
    return Q
# snippet-end: cql_tabular


# ===========================================================================
# 5. 离线 DQN / CQL（离散动作）
# ===========================================================================
ACTIONS = np.linspace(-0.6, 0.6, 7)      # 7 档归一化转角


def discretize(a: np.ndarray) -> np.ndarray:
    return np.abs(np.asarray(a)[..., None] - ACTIONS).argmin(-1)


def collect_offline_dataset(eps: float, seed: int, min_transitions: int = 6000, p: LaneParams = LaneParams(),
                            gamma: float = 0.95, batch_episodes: int = 20):
    """行为策略 = 离散化的专家，每一步以概率 eps 换成均匀随机档位。
    一批一批地开（每批 batch_episodes 条道路），直到攒够 min_transitions 条转移。返回转移数组 dict。"""
    rng = np.random.default_rng(seed)
    expert = LQRExpert(p)

    def behavior(obs):
        k = discretize(expert(obs))
        rnd = rng.random(len(k)) < eps
        k = np.where(rnd, rng.integers(0, len(ACTIONS), len(k)), k)
        return ACTIONS[k]

    parts, rets, offs, n = [], [], [], 0
    while n < min_transitions:
        roads = make_roads(rng, batch_episodes, p)
        ey0, epsi0 = init_states(rng, batch_episodes, p)
        o = rollout(behavior, roads, ey0, epsi0, p, gamma=gamma)
        parts.append(o)
        rets.append(o["ret"])
        offs.append(o["offroad"])
        n += len(o["obs"])
    cat = lambda k: np.concatenate([o[k] for o in parts])      # noqa: E731
    return {"obs": cat("obs").astype(np.float32), "act": discretize(cat("act")),
            "rew": cat("rew").astype(np.float32), "obs2": cat("obs2").astype(np.float32),
            "term": cat("term").astype(np.float32),
            "behavior_ret": float(np.concatenate(rets).mean()), "behavior_off": float(np.concatenate(offs).mean()),
            "n_episodes": len(parts) * batch_episodes}


@dataclass
class OfflineConfig:
    gamma: float = 0.95
    hidden: tuple = (64, 64)
    lr: float = 3e-4
    batch: int = 256
    steps: int = 5000
    tau: float = 0.01
    alpha: float = 0.0          # CQL 系数；0 = 普通离线 DQN
    eval_every: int = 500
    n_eval: int = 16


# snippet-begin: cql_loss
def cql_dqn_loss(q_net, q_target, batch: dict, gamma: float, alpha: float):
    """离线 DQN 的 TD 损失 + CQL(H) 正则：
        L = ½ E_D[(Q(s,a) - y)²] + α E_D[ logsumexp_a' Q(s,a') - Q(s,a) ]
        y = r + γ (1 - d) max_a' Q_target(s', a')
    alpha = 0 时就是普通 DQN。返回 (总损失, TD 部分, CQL 部分)。
    """
    import torch

    q_all = q_net(batch["obs"])                                     # (B, |A|)
    q_sa = q_all.gather(1, batch["act"][:, None]).squeeze(1)        # 数据里的动作
    with torch.no_grad():
        q_next = q_target(batch["obs2"]).max(dim=1).values
        y = batch["rew"] + gamma * (1.0 - batch["term"]) * q_next
    td = 0.5 * ((q_sa - y) ** 2).mean()
    cql = (torch.logsumexp(q_all, dim=1) - q_sa).mean()             # ≥ 0：软最大值 − 数据动作
    return td + alpha * cql, td, cql
# snippet-end: cql_loss


def q_policy(q_net):
    import torch

    def act(obs):
        with torch.no_grad():
            k = q_net(torch.as_tensor(obs, dtype=torch.float32)).argmax(dim=1).numpy()
        return ACTIONS[k]
    return act


def q_value_at_starts(q_net, p: LaneParams, n: int, seed: int = 777):
    """评估道路初始状态上 max_a Q(s0, a) 的平均——智能体"自以为"能拿到的回报。"""
    import torch

    roads, ey0, epsi0 = eval_set(n, seed, p)
    obs = observe(ey0, epsi0, roads[:, 0], p)
    with torch.no_grad():
        return float(q_net(torch.as_tensor(obs)).max(dim=1).values.mean())


# snippet-begin: offline_train
def train_offline(data: dict, cfg: OfflineConfig, seed: int, p: LaneParams = LaneParams()):
    """只用固定数据集 data 训练（不和环境交互）；每 eval_every 步记录：
    Q 估计（评估起点 max_a Q）、贪心策略的真实折扣回报、驶出率。"""
    import copy

    import torch

    from rlcourse.common import set_global_seed
    from rlcourse.common.nets import mlp, soft_update

    set_global_seed(seed)
    rng = np.random.default_rng(seed)
    q = mlp(OBS_DIM, len(ACTIONS), hidden=cfg.hidden)
    q_t = copy.deepcopy(q)
    opt = torch.optim.Adam(q.parameters(), lr=cfg.lr)
    D = {k: torch.as_tensor(data[k]) for k in ("obs", "act", "rew", "obs2", "term")}
    N = len(D["obs"])
    log = {"step": [], "q_est": [], "ret": [], "offroad": [], "td": [], "cql": []}
    for k in range(1, cfg.steps + 1):
        idx = torch.as_tensor(rng.integers(0, N, cfg.batch))
        batch = {key: v[idx] for key, v in D.items()}
        loss, td, cql = cql_dqn_loss(q, q_t, batch, cfg.gamma, cfg.alpha)
        opt.zero_grad()
        loss.backward()
        opt.step()
        soft_update(q_t, q, cfg.tau)
        if k % cfg.eval_every == 0:
            ev = evaluate_policy(q_policy(q), p, cfg.n_eval, gamma=cfg.gamma)
            log["step"].append(k)
            log["q_est"].append(q_value_at_starts(q, p, cfg.n_eval))
            log["ret"].append(ev["ret"])
            log["offroad"].append(ev["offroad"])
            log["td"].append(float(td))
            log["cql"].append(float(cql))
    return {key: np.array(v) for key, v in log.items()}
# snippet-end: offline_train


def train_discrete_bc(data: dict, seed: int, steps: int = 3000, hidden=(64, 64), lr: float = 1e-3,
                      p: LaneParams = LaneParams(), n_eval: int = 16, gamma: float = 0.95):
    """离散动作的行为克隆（交叉熵），作为离线 RL 的对照。"""
    import torch

    from rlcourse.common import set_global_seed
    from rlcourse.common.nets import mlp

    set_global_seed(seed)
    rng = np.random.default_rng(seed)
    net = mlp(OBS_DIM, len(ACTIONS), hidden=hidden)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    X = torch.as_tensor(data["obs"])
    Y = torch.as_tensor(data["act"])
    for _ in range(steps):
        idx = torch.as_tensor(rng.integers(0, len(X), 256))
        loss = torch.nn.functional.cross_entropy(net(X[idx]), Y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return evaluate_policy(q_policy(net), p, n_eval, gamma=gamma)
