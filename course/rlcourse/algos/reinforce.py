"""10 课：策略梯度 REINFORCE 与基线。

    from rlcourse.algos.reinforce import ReinforceConfig, train_reinforce
    log = train_reinforce(ReinforceConfig(lr=3e-3, baseline="value", batch_episodes=4), seed=0)
    log["ep_returns"], log["ep_lengths"]          # 每个 episode 的回报（随机策略采样）

模块内容：
- 对数概率的梯度：softmax 策略 ∇_h log π(a) = onehot(a) − π；高斯策略 ∂/∂μ、∂/∂log σ（numpy 解析式，测试里与 autograd 对照）
- 短走廊（Sutton & Barto 例 13.1）：解析价值 J(p)、numpy 版 REINFORCE（可选状态价值基线）
- 一维高斯策略玩具问题：精确梯度、单样本得分函数估计、方差随基线 b 的变化
- CartPole 上的 REINFORCE（PyTorch）：基线三选一（none / normalize / value）、每次更新的 episode 数
- 梯度方差的直接测量：同一个策略快照下，四种估计量（整条回报、reward-to-go、常数基线、V(s) 基线）的
  均值与方差

snippet 标记供页面 pp.CodeFile(..., snippet="...") 截取。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence

import math

import numpy as np

from rlcourse.common import make_rng


# ---------------------------------------------------------------------------
# 1. 回报与对数概率的梯度
# ---------------------------------------------------------------------------
# snippet-begin: returns
def reward_to_go(rewards: Sequence[float], gamma: float) -> np.ndarray:
    """G_t = r_{t+1} + γ r_{t+2} + …，从最后一步倒着累加（rewards[t] 是第 t 步动作之后拿到的奖励）。"""
    out = np.zeros(len(rewards))
    g = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        g = rewards[t] + gamma * g
        out[t] = g
    return out
# snippet-end: returns


# snippet-begin: logprob
def softmax(h: np.ndarray) -> np.ndarray:
    z = np.exp(h - np.max(h, axis=-1, keepdims=True))   # 减最大值防溢出，结果不变
    return z / z.sum(axis=-1, keepdims=True)


def softmax_logprob_grad(h: np.ndarray, a: int) -> np.ndarray:
    """softmax 策略 π(a) = e^{h_a} / Σ_b e^{h_b}：∂ log π(a) / ∂h = onehot(a) − π。"""
    g = -softmax(h)
    g[a] += 1.0
    return g


def gaussian_logprob(a, mu, log_std):
    """一维高斯策略 N(μ, σ²) 的 log π(a)。"""
    std = np.exp(log_std)
    return -0.5 * ((a - mu) / std) ** 2 - log_std - 0.5 * np.log(2 * np.pi)


def gaussian_logprob_grad(a, mu, log_std):
    """返回 (∂ log π / ∂μ, ∂ log π / ∂ log σ) = ((a−μ)/σ², (a−μ)²/σ² − 1)。"""
    std = np.exp(log_std)
    z = (a - mu) / std
    return z / std, z ** 2 - 1.0
# snippet-end: logprob


# ---------------------------------------------------------------------------
# 2. 短走廊（Sutton & Barto 例 13.1）：为什么需要随机策略
# ---------------------------------------------------------------------------
# 状态 0、1、2 非终止，3 为终点；每步奖励 −1。动作 1 = 右、0 = 左；
# 状态 1 里动作效果反过来（按右实际往左走）；状态 0 往左撞墙原地不动。
# 所有状态的特征相同，策略只能是“以概率 p 按右”。
CORRIDOR_START = 0
CORRIDOR_GOAL = 3


def corridor_step(s: int, a: int):
    move = 1 if a == 1 else -1
    if s == 1:
        move = -move
    s2 = max(0, s + move)
    return s2, -1.0, s2 == CORRIDOR_GOAL


def corridor_value(p: float) -> float:
    """以概率 p 按右时，起点的价值 J(p) = v(0)（γ = 1，精确解线性方程组）。"""
    if p <= 0.0 or p >= 1.0:
        return -np.inf
    # v0 = -1 + p v1 + (1-p) v0 ; v1 = -1 + p v0 + (1-p) v2 ; v2 = -1 + (1-p) v1 （按右到终点，价值 0）
    A = np.array([[p, -p, 0.0],
                  [-p, 1.0, -(1 - p)],
                  [0.0, -(1 - p), 1.0]])
    b = np.array([-1.0, -1.0, -1.0])
    return float(np.linalg.solve(A, b)[0])


def corridor_optimal():
    """解析最优：J(p) 的最大值点 p* 与 J(p*)（数值求解，网格 + 黄金分割）。"""
    lo, hi = 0.01, 0.99
    g = (np.sqrt(5) - 1) / 2
    for _ in range(200):
        a = hi - g * (hi - lo)
        b = lo + g * (hi - lo)
        if corridor_value(a) < corridor_value(b):
            lo = a
        else:
            hi = b
    p = 0.5 * (lo + hi)
    return p, corridor_value(p)


def corridor_eps_greedy_values(eps: float):
    """ε-greedy（确定性策略加探索）的两种可能：偏右 p = 1 − ε/2，偏左 p = ε/2。"""
    return {"right": corridor_value(1 - eps / 2), "left": corridor_value(eps / 2)}


# snippet-begin: corridor
def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def corridor_reinforce(alpha: float, n_episodes: int, seed: int, alpha_w: Optional[float] = None,
                       p0: float = 0.05, max_steps: int = 200):
    """短走廊上的 REINFORCE（γ = 1），可选状态价值基线（所有状态特征相同，基线就是一个数 w）。

    参数化：θ = [θ_R, θ_L]，偏好 h(右) = θ_R、h(左) = θ_L，π(右) = σ(θ_R − θ_L)。
    episode 超过 max_steps 步就截断（策略接近确定性时走不出去：π(右)≈1 在 0、1 两格之间来回，π(右)≈0 对着墙撞）。
    返回每个 episode 的回报与 episode 结束时的 π(右)。
    """
    rng = make_rng(seed)
    d = math.log(p0 / (1 - p0))                # 初始 π(右) = p0（S&B 图 13.1 用 0.05：几乎总往左）
    th_r, th_l = d / 2, -d / 2
    w = 0.0                                    # 基线 b(s) = w
    returns, probs = np.zeros(n_episodes), np.zeros(n_episodes)
    for ep in range(n_episodes):
        s, acts = CORRIDOR_START, []
        u = rng.random(max_steps)
        for t in range(max_steps):                         # 1) 用当前策略跑完一整个 episode
            a = int(u[t] < _sigmoid(th_r - th_l))
            acts.append(a)
            s, r, done = corridor_step(s, a)
            if done:
                break
        T = len(acts)
        for t in range(T):                                 # 2) 每步奖励 −1：G_t = −(T − t)
            G = -(T - t)
            p = _sigmoid(th_r - th_l)                      # 3) θ ← θ + α (G_t − b) ∇log π(A_t)
            g_r, g_l = (1 - p, -(1 - p)) if acts[t] == 1 else (-p, p)
            delta = G - (w if alpha_w is not None else 0.0)
            if alpha_w is not None:
                w += alpha_w * delta                       # 基线：向 G_t 靠拢（MC 估计 v(s)）
            th_r += alpha * delta * g_r
            th_l += alpha * delta * g_l
        returns[ep] = -T
        probs[ep] = _sigmoid(th_r - th_l)
    return returns, probs
# snippet-end: corridor


def corridor_true_grad(p: float, h: float = 1e-6) -> float:
    """∂J/∂θ_R = J'(p) · p(1−p)（链式法则；J'(p) 用中心差分）。"""
    return (corridor_value(p + h) - corridor_value(p - h)) / (2 * h) * p * (1 - p)


def corridor_pg_samples(p: float, n: int, rng, kind: str = "rtg", b: float = 0.0,
                        max_steps: int = 100_000) -> np.ndarray:
    """固定策略 π(右)=p 下跑 n 个 episode，返回每个 episode 的 ∂J/∂θ_R 单样本估计。

    kind："full" 用整条回报 G_0；"rtg" 用 G_t；"base" 用 G_t − b。
    """
    out = np.zeros(n)
    for i in range(n):
        s, acts = CORRIDOR_START, []
        for _ in range(max_steps):
            a = int(rng.random() < p)
            acts.append(a)
            s, _, done = corridor_step(s, a)
            if done:
                break
        T = len(acts)
        score = np.where(np.asarray(acts) == 1, 1 - p, -p)       # ∂ log π(A_t) / ∂θ_R
        G = -(T - np.arange(T, dtype=float))
        psi = {"full": np.full(T, G[0]), "rtg": G, "base": G - b}[kind]
        out[i] = float((psi * score).sum())
    return out


# ---------------------------------------------------------------------------
# 3. 一维高斯策略玩具问题：基线不改变期望、只改变方差
# ---------------------------------------------------------------------------
# 一步决策：动作 a ~ N(μ, σ²)（例如“给定车况选一个加速度”），奖励 r(a) = R0 − (a − a*)²。
# J(μ, σ) = E[r] = R0 − (μ − a*)² − σ²，∂J/∂μ = −2 (μ − a*)。
@dataclass(frozen=True)
class GaussToy:
    mu: float = 0.0
    log_std: float = 0.0
    a_star: float = 1.0
    R0: float = 10.0

    def reward(self, a):
        return self.R0 - (a - self.a_star) ** 2

    def J(self):
        return self.R0 - (self.mu - self.a_star) ** 2 - np.exp(2 * self.log_std)

    def true_grad_mu(self):
        return -2.0 * (self.mu - self.a_star)

    def score_estimates(self, n: int, b: float, rng):
        """n 个单样本估计 ĝ = (r(a) − b) ∂log π(a)/∂μ。"""
        a = rng.normal(self.mu, np.exp(self.log_std), size=n)
        dmu, _ = gaussian_logprob_grad(a, self.mu, self.log_std)
        return (self.reward(a) - b) * dmu

    def variance_of_estimate(self, b: float):
        """单样本估计的精确方差（高斯矩解析式）。

        设 σ=s，a = μ + s z，c = μ − a*：r − b = (R0 − b) − (c + s z)²，∂μ log π = z / s。
        ĝ = [(R0−b) − c² − 2cs z − s² z²] z / s。用 E[z²]=1、E[z⁴]=3、E[z⁶]=15、奇数阶为 0。
        """
        s = np.exp(self.log_std)
        c = self.mu - self.a_star
        k = self.R0 - b - c ** 2                 # ĝ = (k z − 2cs z² − s² z³) / s
        e2 = k ** 2 * 1 + 4 * c ** 2 * s ** 2 * 3 + s ** 4 * 15 - 2 * k * s ** 2 * 3
        mean = -2 * c                            # E[ĝ] = (−2cs·1)/s
        return e2 / s ** 2 - mean ** 2

    def optimal_baseline(self):
        """方差最小的常数基线 b* = E[r (∂log π)²] / E[(∂log π)²]（对 b 求导令其为 0）。"""
        s = np.exp(self.log_std)
        c = self.mu - self.a_star
        # E[r z²] = (R0 − c²) − s²·3 ；E[z²] = 1
        return (self.R0 - c ** 2) - 3 * s ** 2


# ---------------------------------------------------------------------------
# 4. CartPole 上的 REINFORCE（PyTorch）
# ---------------------------------------------------------------------------
BASELINES = ("none", "normalize", "value")


@dataclass(frozen=True)
class ReinforceConfig:
    lr: float = 3e-3                 # 策略网络 Adam 学习率
    baseline: str = "value"          # "none" 无基线 | "normalize" 回报标准化 | "value" 学一个 V(s)
    batch_episodes: int = 4          # 每次梯度更新用几个完整 episode
    gamma: float = 0.99
    total_steps: int = 100_000       # 环境步数预算
    hidden: Sequence[int] = (32, 32)
    value_lr: float = 1e-2           # 价值网络学习率（只在 baseline="value" 时用）
    value_iters: int = 5             # 每批数据上价值网络做几次梯度步
    env_id: str = "CartPole-v1"
    snapshot_steps: Sequence[int] = ()   # 在这些环境步数之后保存策略参数（测梯度方差用）

    def key(self) -> dict:
        d = asdict(self)
        d["hidden"] = tuple(d["hidden"])
        d["snapshot_steps"] = tuple(d["snapshot_steps"])
        return d


def make_policy(obs_dim: int, n_actions: int, hidden=(32, 32)):
    """softmax 策略网络：输出 logits（偏好 h），π = softmax(h)。最后一层增益 0.01 → 初始策略接近均匀。"""
    import torch.nn as nn

    from rlcourse.common.nets import mlp
    return mlp(obs_dim, n_actions, hidden=tuple(hidden), activation=nn.Tanh, out_gain=0.01)


def make_value(obs_dim: int, hidden=(32, 32)):
    import torch.nn as nn

    from rlcourse.common.nets import mlp
    return mlp(obs_dim, 1, hidden=tuple(hidden), activation=nn.Tanh)


def _np_params(net) -> List[np.ndarray]:
    return [p.detach().numpy().astype(np.float64).copy() for p in net.parameters()]


def _np_logits(params: List[np.ndarray], obs: np.ndarray) -> np.ndarray:
    """与 make_policy 结构相同的 numpy 前向（采样时用，比逐步调用 torch 快很多）。"""
    x = obs
    n = len(params) // 2
    for i in range(n):
        x = x @ params[2 * i].T + params[2 * i + 1]
        if i < n - 1:
            x = np.tanh(x)
    return x


def rollout(env, params, rng, max_steps: int = 10_000, seed: Optional[int] = None):
    """用 numpy 参数的 softmax 策略跑一个 episode。返回 obs (T, d)、acts (T,)、rews (T,)。"""
    obs, _ = env.reset(seed=seed)
    O, A, R = [], [], []
    for _ in range(max_steps):
        p = softmax(_np_logits(params, np.asarray(obs, dtype=np.float64)))
        a = int(rng.choice(len(p), p=p))
        O.append(obs)
        A.append(a)
        obs, r, term, trunc, _ = env.step(a)
        R.append(r)
        if term or trunc:
            break
    return np.asarray(O, dtype=np.float32), np.asarray(A), np.asarray(R, dtype=np.float64)


# snippet-begin: weights
def policy_weights(returns: np.ndarray, baseline: str, values: Optional[np.ndarray] = None) -> np.ndarray:
    """每一步 log π(A_t|S_t) 前面乘的权重 Ψ_t。returns 是整批数据拼起来的 G_t。"""
    if baseline == "none":
        return returns                                           # Ψ_t = G_t
    if baseline == "normalize":
        return (returns - returns.mean()) / (returns.std() + 1e-8)   # Ψ_t = (G_t − 均值) / 标准差
    if baseline == "value":
        return returns - values                                  # Ψ_t = G_t − V(S_t)
    raise ValueError(baseline)
# snippet-end: weights


# snippet-begin: train
def train_reinforce(cfg: ReinforceConfig, seed: int) -> Dict:
    import gymnasium as gym
    import torch

    from rlcourse.common import set_global_seed
    set_global_seed(seed)
    rng = make_rng(seed)
    env = gym.make(cfg.env_id)
    env.reset(seed=int(seed))
    obs_dim, n_act = env.observation_space.shape[0], env.action_space.n
    policy = make_policy(obs_dim, n_act, cfg.hidden)
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    if cfg.baseline == "value":
        value = make_value(obs_dim, cfg.hidden)
        vopt = torch.optim.Adam(value.parameters(), lr=cfg.value_lr)

    log = {"ep_returns": [], "ep_lengths": [], "update_steps": [], "entropy": [], "grad_norm": [],
           "snapshots": {}}
    steps, snaps = 0, sorted(cfg.snapshot_steps)
    if snaps and snaps[0] == 0:                    # 第 0 步的快照 = 初始参数（先取出，避免第一次更新后被覆盖）
        log["snapshots"][snaps.pop(0)] = _np_params(policy)
    while steps < cfg.total_steps:
        # 1) 用当前策略采 batch_episodes 个完整 episode
        params = _np_params(policy)
        batch_obs, batch_act, batch_ret = [], [], []
        for _ in range(cfg.batch_episodes):
            O, A, R = rollout(env, params, rng)
            batch_obs.append(O)
            batch_act.append(A)
            batch_ret.append(reward_to_go(R, cfg.gamma))        # 2) 每步的 G_t
            steps += len(R)
            log["ep_returns"].append(float(R.sum()))
            log["ep_lengths"].append(len(R))
        obs_t = torch.as_tensor(np.concatenate(batch_obs))
        act_t = torch.as_tensor(np.concatenate(batch_act))
        G = np.concatenate(batch_ret)

        # 3) 权重 Ψ_t：G_t、标准化后的 G_t、或 G_t − V(S_t)
        values = value(obs_t).squeeze(-1).detach().numpy() if cfg.baseline == "value" else None
        psi = torch.as_tensor(policy_weights(G, cfg.baseline, values), dtype=torch.float32)

        # 4) 损失 = −(1/N) Σ_episode Σ_t Ψ_t log π(A_t|S_t)，对它求梯度就是策略梯度的样本估计（取负号）
        logp_all = torch.log_softmax(policy(obs_t), dim=-1)
        logp = logp_all.gather(1, act_t[:, None]).squeeze(1)
        loss = -(psi * logp).sum() / cfg.batch_episodes
        opt.zero_grad()
        loss.backward()
        gn = torch.sqrt(sum((p.grad ** 2).sum() for p in policy.parameters()))
        opt.step()

        # 5) 价值基线：回归 G_t（均方误差）
        if cfg.baseline == "value":
            G_t = torch.as_tensor(G, dtype=torch.float32)
            for _ in range(cfg.value_iters):
                vloss = ((value(obs_t).squeeze(-1) - G_t) ** 2).mean()
                vopt.zero_grad()
                vloss.backward()
                vopt.step()

        ent = -(logp_all.exp() * logp_all).sum(-1).mean()
        log["update_steps"].append(steps)
        log["entropy"].append(float(ent))
        log["grad_norm"].append(float(gn))
        while snaps and steps >= snaps[0]:
            log["snapshots"][snaps.pop(0)] = _np_params(policy)
    env.close()
    for k in ("ep_returns", "ep_lengths", "update_steps", "entropy", "grad_norm"):
        log[k] = np.asarray(log[k])
    return log
# snippet-end: train


# ---------------------------------------------------------------------------
# 5. 梯度方差的直接测量
# ---------------------------------------------------------------------------
ESTIMATORS = ("full", "rtg", "const", "value")
ESTIMATOR_NAMES = {
    "full": "整条回报 G_0",
    "rtg": "reward-to-go G_t",
    "const": "G_t − 常数基线",
    "value": "G_t − V(S_t)",
}


def _set_params(net, params):
    import torch
    with torch.no_grad():
        for p, v in zip(net.parameters(), params):
            p.copy_(torch.as_tensor(v, dtype=torch.float32))


def fit_value_mc(obs: np.ndarray, returns: np.ndarray, hidden=(32, 32), iters: int = 600,
                 lr: float = 1e-2, seed: int = 0):
    """用一批 (S_t, G_t) 做 MC 回归，得到 V(s)。目标先除以尺度，便于优化。返回可调用的 numpy 函数。"""
    import torch
    torch.manual_seed(seed)
    v = make_value(obs.shape[1], hidden)
    opt = torch.optim.Adam(v.parameters(), lr=lr)
    scale = max(1.0, float(np.abs(returns).max()))
    X = torch.as_tensor(obs, dtype=torch.float32)
    Y = torch.as_tensor(returns / scale, dtype=torch.float32)
    for _ in range(iters):
        loss = ((v(X).squeeze(-1) - Y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        fitted = v(X).squeeze(-1).numpy() * scale
    r2 = 1.0 - np.mean((fitted - returns) ** 2) / max(np.var(returns), 1e-12)

    def predict(o):
        with torch.no_grad():
            return v(torch.as_tensor(o, dtype=torch.float32)).squeeze(-1).numpy().astype(np.float64) * scale
    return predict, float(r2)


# snippet-begin: grad-estimates
def episode_gradients(policy, O, A, weights: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """一个 episode 上 ĝ = Σ_t Ψ_t ∇_θ log π(A_t|S_t)，对每种权重 Ψ 各算一次（展平成向量）。"""
    import torch
    logp = torch.log_softmax(policy(torch.as_tensor(O)), dim=-1)
    logp = logp.gather(1, torch.as_tensor(A)[:, None]).squeeze(1)
    params = list(policy.parameters())
    out = {}
    for k, w in weights.items():
        g = torch.autograd.grad((torch.as_tensor(w, dtype=torch.float32) * logp).sum(), params,
                                retain_graph=True)
        out[k] = torch.cat([x.reshape(-1) for x in g]).numpy().astype(np.float64)
    return out


def estimator_weights(R: np.ndarray, O: np.ndarray, gamma: float, b_const: float, vfun) -> Dict[str, np.ndarray]:
    G = reward_to_go(R, gamma)
    return {
        "full": np.full(len(R), G[0]),     # 每一步都乘整条轨迹的回报
        "rtg": G,                          # 只乘“这一步之后”的回报（因果性）
        "const": G - b_const,              # 再减一个常数
        "value": G - vfun(O),              # 减状态价值 V(S_t)
    }
# snippet-end: grad-estimates


def measure_gradient_variance(params, seed: int, n_fit: int = 150, n_ref: int = 400, n_eval: int = 400,
                              gamma: float = 1.0, hidden=(32, 32), batch_sizes=(1, 2, 4, 8, 16, 32, 64),
                              n_boot: int = 300, env_id: str = "CartPole-v1") -> Dict:
    """在一个固定的策略快照上测量四种梯度估计量。

    第 1 批 n_fit 个 episode：拟合常数基线 b（G_t 的平均）和 V(s)（MC 回归）——与后面的数据独立，保证无偏。
    第 2 批 n_ref 个 episode：用方差最小的 "value" 估计量求平均，作为“真梯度”方向的参考。
    第 3 批 n_eval 个 episode：每个 episode 算四种估计量，统计均值、方差、与参考方向的夹角。
    γ 默认 1（CartPole 的 episode 最长 500 步，有限时域），此时四种估计量对同一个 ∇J 都无偏。
    """
    import gymnasium as gym
    import torch
    torch.manual_seed(seed)
    rng = make_rng(seed)
    env = gym.make(env_id)
    obs_dim, n_act = env.observation_space.shape[0], env.action_space.n
    policy = make_policy(obs_dim, n_act, hidden)
    _set_params(policy, params)
    seeds = rng.integers(0, 2 ** 31 - 1, size=n_fit + n_ref + n_eval)

    def run(i):
        return rollout(env, params, rng, seed=int(seeds[i]))

    # 第 1 批：基线
    fit = [run(i) for i in range(n_fit)]
    fit_O = np.concatenate([o for o, _, _ in fit])
    fit_G = np.concatenate([reward_to_go(r, gamma) for _, _, r in fit])
    b_const = float(fit_G.mean())
    vfun, r2 = fit_value_mc(fit_O, fit_G, hidden=hidden, seed=seed)

    # 第 2 批：参考梯度
    ref_samples = []
    for i in range(n_fit, n_fit + n_ref):
        O, A, R = run(i)
        g = episode_gradients(policy, O, A, {"value": estimator_weights(R, O, gamma, b_const, vfun)["value"]})
        ref_samples.append(g["value"])
    ref_samples = np.array(ref_samples)
    ref = ref_samples.mean(0)

    # 第 3 批：四种估计量
    grads = {k: [] for k in ESTIMATORS}
    ep_ret = []
    for i in range(n_fit + n_ref, n_fit + n_ref + n_eval):
        O, A, R = run(i)
        ep_ret.append(R.sum())
        g = episode_gradients(policy, O, A, estimator_weights(R, O, gamma, b_const, vfun))
        for k in ESTIMATORS:
            grads[k].append(g[k])
    env.close()
    grads = {k: np.array(v) for k, v in grads.items()}

    u1 = ref / np.linalg.norm(ref)
    resid = grads["full"] - grads["full"].mean(0)
    resid = resid - np.outer(resid @ u1, u1)
    _, _, vt = np.linalg.svd(resid, full_matrices=False)
    u2 = vt[0] - (vt[0] @ u1) * u1
    u2 /= np.linalg.norm(u2)

    ref_proj = ref_samples @ u1                             # 参考梯度自身的抽样误差（沿 u1 方向）
    out = {"ref_norm": float(np.linalg.norm(ref)), "b_const": b_const, "value_r2": r2,
           "ref_se": float(ref_proj.std(ddof=1) / np.sqrt(n_ref)),
           "mean_return": float(np.mean(ep_ret)), "n_params": int(ref.size), "batch_sizes": list(batch_sizes),
           "n_eval": n_eval, "est": {}}
    brng = make_rng(seed + 1)
    for k in ESTIMATORS:
        G_ = grads[k]
        mean = G_.mean(0)
        dev = G_ - mean
        tr_var = float((dev ** 2).sum(1).mean())            # tr Cov = E‖ĝ − E ĝ‖²（单个 episode 的估计）
        proj1 = G_ @ u1                                     # 沿参考方向的分量（应 ≈ ‖∇J‖）
        cos_mean, pos_frac = [], []
        for B in batch_sizes:                               # 用 B 个 episode 平均：夹角余弦、方向对的概率
            idx = brng.integers(0, len(G_), size=(n_boot, B))
            gb = G_[idx].mean(1)
            cos = (gb @ ref) / (np.linalg.norm(gb, axis=1) * np.linalg.norm(ref) + 1e-12)
            cos_mean.append(float(cos.mean()))
            pos_frac.append(float((cos > 0).mean()))
        out["est"][k] = {
            "tr_var": tr_var,
            "proj1_mean": float(proj1.mean()), "proj1_se": float(proj1.std(ddof=1) / np.sqrt(len(proj1))),
            "proj": np.stack([G_ @ u1, G_ @ u2], axis=1).astype(np.float32),   # 每个 episode 投影到 2 维
            "cos_mean": cos_mean, "pos_frac": pos_frac,
            "mean_vec_dist": float(np.linalg.norm(mean - ref)),
        }
    return out


# ---------------------------------------------------------------------------
# 6. 训练曲线：episode -> 环境步数网格
# ---------------------------------------------------------------------------
def step_curve(log: Dict, grid: np.ndarray, window: int = 20) -> np.ndarray:
    """每 episode 回报做 window 个 episode 的滑动平均，再换算到环境步数网格。"""
    from rlcourse.common import episode_to_step_curve, moving_average
    return episode_to_step_curve(moving_average(log["ep_returns"], window), log["ep_lengths"], grid)


# ---------------------------------------------------------------------------
# 7. 高斯策略的 REINFORCE（一步决策玩具问题，numpy）
# ---------------------------------------------------------------------------
# snippet-begin: gauss-reinforce
def gauss_toy_reinforce(toy: GaussToy, alpha: float, n_updates: int, seed: int, batch: int = 4,
                        baseline: bool = True, beta: float = 0.1, min_log_std: float = -3.0,
                        max_log_std: float = 1.0, mu_range=(-5.0, 5.0)):
    """连续动作的 REINFORCE：策略 a ~ N(μ, σ²)，参数 θ = (μ, log σ)，奖励 r(a) = R0 − (a − a*)²。

    每次更新采 batch 个动作，ĝ = mean[(r − b) ∇_θ log π(a)]，θ ← θ + α ĝ。
    baseline=True 时 b 是奖励的指数滑动平均（系数 beta），只用“更新之前”的数据，所以不引入偏差。
    log σ 限制在 [min_log_std, max_log_std]、μ 限制在 mu_range（相当于执行器的加速度上下限），
    工程上常见的做法，防止参数飞出去。
    返回每次更新后的 μ、σ、J(μ, σ)。
    """
    rng = make_rng(seed)
    mu, log_std, b = toy.mu, toy.log_std, 0.0
    mus, stds, Js = np.zeros(n_updates), np.zeros(n_updates), np.zeros(n_updates)
    for k in range(n_updates):
        a = rng.normal(mu, np.exp(log_std), size=batch)            # 1) 按当前策略采样动作
        r = toy.reward(a)                                          # 2) 拿到奖励
        g_mu, g_ls = gaussian_logprob_grad(a, mu, log_std)         # 3) ∇log π（解析式）
        w = r - (b if baseline else 0.0)
        mu = float(np.clip(mu + alpha * float(np.mean(w * g_mu)), *mu_range))   # 4) 沿 (r − b)∇log π 上升
        log_std = float(np.clip(log_std + alpha * float(np.mean(w * g_ls)), min_log_std, max_log_std))
        if baseline:
            b += beta * (float(r.mean()) - b)                      # 5) 基线跟踪平均奖励
        mus[k], stds[k] = mu, np.exp(log_std)
        Js[k] = toy.R0 - (mu - toy.a_star) ** 2 - np.exp(2 * log_std)
    return mus, stds, Js
# snippet-end: gauss-reinforce
