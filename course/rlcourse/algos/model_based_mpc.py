"""第 15 课（下）：从数据学动力学模型 + 采样式 MPC（随机打靶 / CEM），在跟车环境上。

组成：
  - car_reward：跟车环境的奖励函数（已知，和 CarFollowingEnv.step 逐项一致），用于在模型里给假想轨迹打分；
  - physics_step：物理模型（自车运动学 + "前车匀速"假设），代表经典 MPC 的建模方式（classic-pnc 第 17 课）；
  - EnsembleModel：K 个小 MLP 组成的集成，预测归一化的状态增量 Δs，bootstrap 训练；
  - plan_actions：随机打靶（RS）/ 交叉熵方法（CEM）在模型里搜索 H 步动作序列，滚动时域只执行第一步；
  - train_mbrl：PETS 式的"学模型 → MPC 采数据 → 再学模型"循环，记录样本效率曲线。

PETS（Chua et al. 2018）用概率集成 + 轨迹采样；这里用确定性集成（每个成员各自推演一条轨迹，回报取平均），
概念相同、代码更短。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from rlcourse.envs import CarFollowingEnv, acc_baseline

OBS_SCALE = np.array([50.0, 30.0, 10.0, 3.0])        # 观测 = [gap, v_ego, Δv, a_prev] / OBS_SCALE


# ---------------------------------------------------------------------------
# 奖励函数（已知）
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CarSpec:
    """跟车环境里 MPC 需要知道的常数（与 CarFollowingEnv 的默认参数一致）。"""
    dt: float = 0.1
    a_min: float = -5.0
    a_max: float = 2.0
    d0: float = 5.0
    t_headway: float = 1.5
    v_max: float = 30.0
    w_gap: float = 1.0
    w_dv: float = 0.5
    w_acc: float = 0.1
    w_jerk: float = 0.1
    gap_scale: float = 10.0
    collision_penalty: float = -100.0

    @staticmethod
    def from_env(env: CarFollowingEnv) -> "CarSpec":
        return CarSpec(env.dt, env.a_min, env.a_max, env.d0, env.t_headway, env.v_max, env.w_gap, env.w_dv,
                       env.w_acc, env.w_jerk, env.gap_scale, env.collision_penalty)


# snippet-begin: reward
def car_reward(obs, act, next_obs, spec: CarSpec = CarSpec()):
    """跟车奖励 r(s, a, s')，numpy / torch 通用，支持任意批量维度。

    obs、next_obs：(..., 4) 归一化观测；act：(...) 加速度 m/s²。返回 (reward, collided)。
    与 CarFollowingEnv.step 完全相同：r = −(w_gap e² + w_dv (Δv/5)² + w_acc (a/3)² + w_jerk (Δa/3)²)，碰撞再加罚分。
    """
    gap, v, dv = next_obs[..., 0] * 50.0, next_obs[..., 1] * 30.0, next_obs[..., 2] * 10.0
    a_prev = obs[..., 3] * 3.0
    e_gap = (gap - (spec.d0 + spec.t_headway * v)) / spec.gap_scale
    jerk = act - a_prev
    cost = (spec.w_gap * e_gap ** 2 + spec.w_dv * (dv / 5.0) ** 2
            + spec.w_acc * (act / 3.0) ** 2 + spec.w_jerk * (jerk / 3.0) ** 2)
    collided = gap <= 0.0
    return -cost + spec.collision_penalty * collided, collided
# snippet-end: reward


# snippet-begin: physics
def physics_step(obs, act, spec: CarSpec = CarSpec()):
    """物理模型（经典 MPC 的写法）：自车 v' = v + a·dt；前车按"匀速"预测；车距按梯形积分。

    这正是 classic-pnc 第 17 课线性 MPC 的预测模型。前车真实的加减速它不知道——这是它唯一的误差来源。
    obs: (..., 4) numpy 数组，act: (...) m/s²。
    """
    dt = spec.dt
    gap, v, dv = obs[..., 0] * 50.0, obs[..., 1] * 30.0, obs[..., 2] * 10.0
    v_lead = v + dv
    v_new = np.clip(v + act * dt, 0.0, spec.v_max)
    gap_new = gap + 0.5 * ((v_lead + v_lead) - (v_new + v)) * dt
    return np.stack([gap_new / 50.0, v_new / 30.0, (v_lead - v_new) / 10.0, act / 3.0], axis=-1)
# snippet-end: physics


# ---------------------------------------------------------------------------
# 集成动力学模型
# ---------------------------------------------------------------------------
# snippet-begin: ensemble
class EnsembleModel:
    """K 个 MLP 的集成：输入 (s, a)，输出预测的下一状态 ŝ' = s + Δ̂。

    权重堆叠成 (K, in, out) 的张量，一次 torch.baddbmm 同时算 K 个成员（比 K 次循环快得多）。
    输入、输出都按训练数据的均值/标准差归一化；每个成员用 bootstrap（有放回重采样）得到的不同数据训练，
    所以它们在数据多的地方意见一致、在没见过的地方各说各话——分歧就是"模型有多没把握"的度量。
    """

    def __init__(self, obs_dim: int = 4, act_dim: int = 1, n_members: int = 5, hidden: Sequence[int] = (32, 32),
                 lr: float = 1e-3, seed: int = 0):
        import torch
        self.torch = torch
        self.K, self.obs_dim, self.act_dim = n_members, obs_dim, act_dim
        g = torch.Generator().manual_seed(int(seed) % (2 ** 31))
        dims = [obs_dim + act_dim, *hidden, obs_dim]
        self.W, self.b = [], []
        for d_in, d_out in zip(dims[:-1], dims[1:]):
            w = torch.randn(n_members, d_in, d_out, generator=g) * np.sqrt(2.0 / d_in)   # He 初始化
            self.W.append(w.requires_grad_())
            self.b.append(torch.zeros(n_members, 1, d_out, requires_grad=True))
        self.opt = torch.optim.Adam(self.W + self.b, lr=lr)
        self.rng = np.random.default_rng(seed)
        self.mu_in = torch.zeros(obs_dim + act_dim)
        self.sd_in = torch.ones(obs_dim + act_dim)
        self.mu_out = torch.zeros(obs_dim)
        self.sd_out = torch.ones(obs_dim)
        self._np = None

    def _net(self, x):
        """x: (K, B, in) 已归一化 → (K, B, obs_dim) 归一化的 Δs。"""
        for i, (w, b) in enumerate(zip(self.W, self.b)):
            x = self.torch.baddbmm(b, x, w)
            if i < len(self.W) - 1:
                x = self.torch.relu(x)
        return x

    def predict(self, obs, act):
        """numpy 推理（规划时调用成千上万次，numpy 小矩阵比 torch 的调用开销小得多）。

        obs: (K, B, obs_dim) 或 (B, obs_dim)；act: (K, B) 或 (B,)（m/s²）。返回 (K, B, obs_dim) 的 ŝ'。
        """
        if self._np is None:
            self._export()
        Ws, bs, mu_in, sd_in, mu_out, sd_out = self._np
        obs = np.asarray(obs, dtype=np.float32)
        act = np.asarray(act, dtype=np.float32)
        if obs.ndim == 2:
            obs = np.broadcast_to(obs, (self.K,) + obs.shape)
        if act.ndim == 1:
            act = np.broadcast_to(act, (self.K,) + act.shape)
        x = (np.concatenate([obs, act[..., None] / 3.0], axis=-1) - mu_in) / sd_in
        for i, (w, b) in enumerate(zip(Ws, bs)):
            x = x @ w + b
            if i < len(Ws) - 1:
                np.maximum(x, 0.0, out=x)
        return obs + x * sd_out + mu_out

    def _export(self):
        """把 torch 参数拷成 numpy（训练后调用一次）。"""
        f = lambda t: t.detach().numpy().astype(np.float32)  # noqa: E731
        self._np = ([f(w) for w in self.W], [f(b) for b in self.b], f(self.mu_in), f(self.sd_in),
                    f(self.mu_out), f(self.sd_out))

    def fit(self, obs: np.ndarray, act: np.ndarray, next_obs: np.ndarray, n_steps: int = 1500,
            batch_size: int = 256, reset_norm: bool = True) -> List[float]:
        """最小化均方误差 ‖Δ̂ − (s' − s)‖²（归一化后），每个成员用自己的 bootstrap 样本。返回损失曲线。"""
        torch = self.torch
        x = np.concatenate([obs, act.reshape(-1, 1) / 3.0], axis=1).astype(np.float32)
        y = (next_obs - obs).astype(np.float32)
        x_t, y_t = torch.from_numpy(x), torch.from_numpy(y)
        if reset_norm:
            self.mu_in, self.sd_in = x_t.mean(0), x_t.std(0) + 1e-6
            self.mu_out, self.sd_out = y_t.mean(0), y_t.std(0) + 1e-6
        xn, yn = (x_t - self.mu_in) / self.sd_in, (y_t - self.mu_out) / self.sd_out
        n = len(x)
        boot = self.rng.integers(0, n, size=(self.K, n))          # 每个成员一份 bootstrap 数据集
        losses = []
        for _ in range(n_steps):
            j = self.rng.integers(0, n, size=(self.K, min(batch_size, n)))
            idx = torch.from_numpy(np.take_along_axis(boot, j, axis=1))
            pred = self._net(xn[idx])                              # (K, B, obs_dim)
            loss = ((pred - yn[idx]) ** 2).mean()
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            losses.append(float(loss))
        self._np = None                                            # 参数变了，推理用的 numpy 副本作废
        return losses
# snippet-end: ensemble

    def one_step_mse(self, obs, act, next_obs) -> np.ndarray:
        """每个成员在给定数据上的一步预测均方误差（归一化观测单位，即 gap/50、v/30 …），形状 (K,)。"""
        pred = self.predict(obs, act)
        return ((pred - next_obs[None]) ** 2).mean(axis=(1, 2))


# ---------------------------------------------------------------------------
# 规划器：随机打靶 / CEM
# ---------------------------------------------------------------------------
@dataclass
class PlannerConfig:
    horizon: int = 15             # 预测时域 H（步，dt = 0.1 s）
    method: str = "cem"           # "cem" 或 "rs"（随机打靶）
    population: int = 100         # 每轮采样的动作序列条数
    n_elite: int = 10             # CEM：取最好的几条重新拟合高斯
    iters: int = 3                # CEM 迭代轮数（rs 时只采一轮，采样数 = population × iters，保证预算相同）
    init_std: float = 2.0         # CEM 初始标准差（m/s²）
    smoothing: float = 0.1        # CEM 均值/方差的平滑系数（新 = (1-α)·拟合 + α·旧）


# snippet-begin: rollout
def rollout_returns(step_fn: Callable, obs0, actions, spec: CarSpec, n_models: int = 1):
    """在模型里把 N 条动作序列各推演 H 步，返回每条的总奖励 (n_models, N)。

    step_fn(obs, act) → next_obs；obs 形状 (n_models, N, 4)，集成模型的每个成员各推演一条轨迹。
    碰撞后该轨迹"终止"：之后的奖励不再累加（与真实环境的 terminated 一致）。
    """
    N, H = actions.shape
    obs = np.broadcast_to(np.asarray(obs0, dtype=np.float32), (n_models, N, len(obs0)))
    total = np.zeros((n_models, N), dtype=np.float32)
    alive = np.ones((n_models, N), dtype=np.float32)
    for t in range(H):
        a = np.broadcast_to(actions[:, t].astype(np.float32), (n_models, N))
        nxt = step_fn(obs, a)
        r, crashed = car_reward(obs, a, nxt, spec)
        total += alive * r
        alive = alive * (~crashed)
        obs = nxt
    return total
# snippet-end: rollout


# snippet-begin: cem
def plan_actions(step_fn: Callable, obs0, cfg: PlannerConfig, spec: CarSpec, rng: np.random.Generator,
                 init_mean: Optional[np.ndarray] = None, n_models: int = 1):
    """采样式 MPC：在模型里搜索 H 步加速度序列，返回 (最优序列, 它在模型里的预测回报)。

    随机打靶：均匀撒 population×iters 条序列，挑最好的一条。
    CEM：从高斯 N(μ, σ²) 采样 → 用模型打分 → 取最好的 n_elite 条 → 用它们的均值和标准差更新 μ、σ → 重复。
    """
    H, lo, hi = cfg.horizon, spec.a_min, spec.a_max
    obs0 = np.asarray(obs0, dtype=np.float64)
    if cfg.method == "rs":
        acts = rng.uniform(lo, hi, size=(cfg.population * cfg.iters, H))
        ret = rollout_returns(step_fn, obs0, acts, spec, n_models).mean(0)
        k = int(np.argmax(ret))
        return acts[k], float(ret[k])
    mu = np.zeros(H) if init_mean is None else np.asarray(init_mean, dtype=float).copy()
    sd = np.full(H, cfg.init_std)
    for _ in range(cfg.iters):
        acts = np.clip(mu + sd * rng.standard_normal((cfg.population, H)), lo, hi)   # 第 1 步：采样
        acts[0] = np.clip(mu, lo, hi)                                                 # （当前均值也参加评比）
        ret = rollout_returns(step_fn, obs0, acts, spec, n_models).mean(0)           # 第 2 步：在模型里打分
        elite = acts[np.argsort(ret)[-cfg.n_elite:]]                                  # 第 3 步：挑精英
        mu = cfg.smoothing * mu + (1 - cfg.smoothing) * elite.mean(0)                 # 第 4 步：重新拟合高斯
        sd = cfg.smoothing * sd + (1 - cfg.smoothing) * elite.std(0)
    mu = np.clip(mu, lo, hi)                                                          # 输出最终的均值序列
    pred = float(rollout_returns(step_fn, obs0, mu[None], spec, n_models).mean())
    return mu, pred
# snippet-end: cem


# snippet-begin: mpc
class MPCController:
    """滚动时域：每一步都重新规划 H 步，只执行第一个动作；下一步用"上次的解左移一格"热启动。"""

    def __init__(self, step_fn: Callable, cfg: PlannerConfig, spec: CarSpec = CarSpec(), n_models: int = 1,
                 seed: int = 0):
        self.step_fn, self.cfg, self.spec, self.n_models = step_fn, cfg, spec, n_models
        self.rng = np.random.default_rng(seed)
        self.prev: Optional[np.ndarray] = None
        self.last_pred_return = 0.0

    def reset(self):
        self.prev = None

    def act(self, obs) -> float:
        init = None if self.prev is None else np.append(self.prev[1:], self.prev[-1])
        plan, pred = plan_actions(self.step_fn, obs, self.cfg, self.spec, self.rng, init, self.n_models)
        self.prev, self.last_pred_return = plan, pred
        return float(plan[0])
# snippet-end: mpc


def model_step_fn(model: EnsembleModel):
    return model.predict


def physics_step_fn(spec: CarSpec = CarSpec()):
    return lambda obs, act: physics_step(obs, act, spec)


# ---------------------------------------------------------------------------
# 闭环评估与数据采集
# ---------------------------------------------------------------------------
def run_episode(env: CarFollowingEnv, policy: Callable, seed: int, record: bool = False,
                noise_std: float = 0.0, rng: Optional[np.random.Generator] = None) -> dict:
    """跑一个 episode。policy(obs, info) → 加速度。返回回报、碰撞、步数，以及（可选）轨迹和转移数据。"""
    obs, info = env.reset(seed=int(seed))
    if hasattr(policy, "reset"):
        policy.reset()
    total, traj, trans, rewards = 0.0, [], [], []
    while True:
        a = float(policy(obs, info))
        if noise_std > 0:
            a += noise_std * rng.standard_normal()
        a = float(np.clip(a, env.a_min, env.a_max))
        obs2, r, term, trunc, info2 = env.step(np.array([a], dtype=np.float32))
        total += r
        rewards.append(r)
        trans.append((obs, a, obs2))
        if record:
            traj.append((info2["t"], info2["gap"], info2["gap_des"], info2["v_ego"], info2["v_lead"], a, r))
        obs, info = obs2, info2
        if term or trunc:
            break
    out = {"return": total, "collision": bool(term), "steps": len(trans), "rewards": np.array(rewards),
           "obs": np.array([t[0] for t in trans], dtype=np.float32),
           "act": np.array([t[1] for t in trans], dtype=np.float32),
           "next_obs": np.array([t[2] for t in trans], dtype=np.float32)}
    if record:
        out["traj"] = np.array(traj)
    return out


def acc_policy(env: CarFollowingEnv):
    return lambda obs, info: acc_baseline(info["gap"], info["v_ego"], info["v_lead"], env.d0, env.t_headway,
                                          a_min=env.a_min, a_max=env.a_max)


def mpc_policy(ctrl: MPCController):
    """把 MPCController 包成 policy(obs, info)；preds 记录每一步规划时模型给出的 H 步预测回报。"""
    class _P:
        def __init__(self):
            self.preds = []

        def __call__(self, obs, info):
            a = ctrl.act(obs)
            self.preds.append(ctrl.last_pred_return)
            return a

        def reset(self):
            ctrl.reset()
            self.preds = []
    return _P()


def optimism(preds: Sequence[float], rewards: Sequence[float], horizon: int) -> float:
    """模型"乐观度"：每一步 (模型预测的 H 步回报 − 闭环实际拿到的接下来 H 步回报) / H 的平均值。

    > 0 说明模型把未来想得比实际好——规划器在钻模型的空子（model exploitation）。
    """
    preds, rewards = np.asarray(preds), np.asarray(rewards)
    n = len(rewards) - horizon
    if n <= 0:
        return float("nan")
    real = np.array([rewards[t:t + horizon].sum() for t in range(n)])
    return float(np.mean((preds[:n] - real) / horizon))


def random_policy(env: CarFollowingEnv, rng: np.random.Generator, hold: int = 10):
    """随机动作，每个动作保持 hold 步（比逐步独立随机覆盖更多状态）。"""
    state = {"a": 0.0, "k": 0}

    def pol(obs, info):
        if state["k"] % hold == 0:
            state["a"] = float(rng.uniform(env.a_min, env.a_max))
        state["k"] += 1
        return state["a"]
    return pol


def collect_logs(n_steps: int, seed: int, noise_std: float = 1.5, horizon: int = 300) -> Dict[str, np.ndarray]:
    """"车队日志"：ACC 基线 + 高斯噪声驾驶，采 n_steps 条转移 (s, a, s')。"""
    env = CarFollowingEnv(horizon=horizon)
    rng = np.random.default_rng(seed)
    pol = acc_policy(env)
    obs, act, nxt = [], [], []
    k = 0
    while sum(len(o) for o in obs) < n_steps:
        ep = run_episode(env, pol, seed=seed * 1000 + k, noise_std=noise_std, rng=rng)
        obs.append(ep["obs"]); act.append(ep["act"]); nxt.append(ep["next_obs"])
        k += 1
    cat = lambda xs: np.concatenate(xs)[:n_steps]  # noqa: E731
    return {"obs": cat(obs), "act": cat(act), "next_obs": cat(nxt)}


def evaluate_policy(policy: Callable, eval_seeds: Sequence[int], horizon: int = 300, record_first: bool = False):
    """在固定的评估场景（seed）上跑，返回平均回报、碰撞次数（和第一个场景的轨迹）。"""
    env = CarFollowingEnv(horizon=horizon)
    rets, coll, traj, n_steps = [], 0, None, 0
    for i, s in enumerate(eval_seeds):
        ep = run_episode(env, policy, s, record=(record_first and i == 0))
        rets.append(ep["return"])
        coll += int(ep["collision"])
        n_steps += ep["steps"]
        if record_first and i == 0:
            traj = ep["traj"]
    return {"returns": np.array(rets), "mean": float(np.mean(rets)), "collisions": coll, "traj": traj,
            "steps": n_steps}


# ---------------------------------------------------------------------------
# 开环多步预测误差（模型误差累积）
# ---------------------------------------------------------------------------
def open_loop_predictions(model_or_fn, obs0: np.ndarray, actions: np.ndarray, n_models: int) -> np.ndarray:
    """给定初始状态和动作序列，在模型里开环推演，返回 (n_models, H+1, 4)。"""
    step = model_or_fn.predict if isinstance(model_or_fn, EnsembleModel) else model_or_fn
    obs = np.broadcast_to(np.asarray(obs0, dtype=np.float64), (n_models, 1, len(obs0)))
    out = [obs[:, 0].copy()]
    for a in actions:
        obs = step(obs, np.full((n_models, 1), float(a)))
        out.append(obs[:, 0].copy())
    return np.stack(out, axis=1)


def true_rollout(seed: int, actions: np.ndarray, horizon: int = 300, warmup: int = 0) -> dict:
    """在真实环境里执行给定动作序列（前 warmup 步用 ACC 开到一个"正常"状态），返回观测序列。"""
    env = CarFollowingEnv(horizon=horizon)
    obs, info = env.reset(seed=int(seed))
    acc = acc_policy(env)
    for _ in range(warmup):
        obs, _, _, _, info = env.step(np.array([acc(obs, info)], dtype=np.float32))
    seq = [obs]
    for a in actions:
        obs, _, term, _, info = env.step(np.array([a], dtype=np.float32))
        seq.append(obs)
        if term:
            break
    return {"obs": np.array(seq)}


# ---------------------------------------------------------------------------
# PETS 式学习循环（样本效率实验）
# ---------------------------------------------------------------------------
@dataclass
class MBRLConfig:
    n_members: int = 5
    hidden: tuple = (32, 32)
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    n_iters: int = 8              # 学习循环轮数（每轮采 1 个 episode）
    episode_len: int = 300        # 每个 episode 的步数（30 s）
    fit_steps_first: int = 1500   # 第一次训练模型的梯度步数
    fit_steps: int = 600          # 之后每轮在全部数据上继续训练的梯度步数
    explore_std: float = 0.5      # 采数据时在 MPC 动作上加的噪声（m/s²）
    eval_seeds: tuple = (101, 102)


# snippet-begin: mbrl
def train_mbrl(cfg: MBRLConfig, seed: int) -> dict:
    """学模型 → 用模型做 MPC 采数据 → 再学模型。每轮之后在固定评估场景上测一次 MPC（不加噪声）。"""
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    env = CarFollowingEnv(horizon=cfg.episode_len)
    spec = CarSpec.from_env(env)
    model = EnsembleModel(n_members=cfg.n_members, hidden=cfg.hidden, seed=seed)
    # 第 0 轮：随机动作采一个 episode（什么都不知道的时候只能乱试）
    ep = run_episode(env, random_policy(env, rng), seed=seed)
    data = {k: [ep[k]] for k in ("obs", "act", "next_obs")}
    steps, evals, colls, fit_time, plan_time, n_plan_steps = [], [], [], 0.0, 0.0, 0
    for it in range(cfg.n_iters):
        D = {k: np.concatenate(v) for k, v in data.items()}
        t0 = time.time()
        model.fit(D["obs"], D["act"], D["next_obs"], n_steps=cfg.fit_steps_first if it == 0 else cfg.fit_steps)
        fit_time += time.time() - t0
        ctrl = MPCController(model.predict, cfg.planner, spec, n_models=cfg.n_members, seed=seed + it)
        t0 = time.time()
        ev = evaluate_policy(mpc_policy(ctrl), cfg.eval_seeds, horizon=cfg.episode_len)
        plan_time += time.time() - t0
        n_plan_steps += ev["steps"]                  # 实际规划的步数（撞车的 episode 会提前结束）
        steps.append(len(D["obs"]))
        evals.append(ev["mean"])
        colls.append(ev["collisions"])
        # 用当前模型的 MPC（加一点探索噪声）再采一个 episode
        ep = run_episode(env, mpc_policy(ctrl), seed=seed * 7919 + it + 1, noise_std=cfg.explore_std, rng=rng)
        for k in data:
            data[k].append(ep[k])
    return {"steps": np.array(steps), "eval": np.array(evals), "collisions": np.array(colls),
            "fit_time": fit_time, "ms_per_step": 1e3 * plan_time / n_plan_steps}
# snippet-end: mbrl


def fit_model_on_logs(n_data: int, n_members: int, seed: int, n_steps: int = 2000, hidden=(32, 32)):
    """在"车队日志"上训练一个集成模型（交互实验用）。返回 (model, 日志数据)。"""
    import torch
    torch.manual_seed(seed)
    logs = collect_logs(n_data, seed=seed)
    model = EnsembleModel(n_members=n_members, hidden=hidden, seed=seed)
    model.fit(logs["obs"], logs["act"], logs["next_obs"], n_steps=n_steps)
    return model, logs
