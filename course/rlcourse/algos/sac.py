"""第 14 课：SAC（Soft Actor-Critic，最大熵强化学习）。

本文件分四部分：
1. 最大熵的"小玩具"（纯 numpy）：一维动作上的玻尔兹曼策略 π(a) ∝ exp(Q(a)/α)、软价值 V = α log ∫exp(Q/α)；
   表格 MDP 上的软值迭代（软贝尔曼方程），用来验证推导；
2. tanh 压缩高斯的对数概率修正（numpy 与 torch 两个版本）；
3. SAC 本体：压缩高斯演员、双 Q 评论家、软 TD 目标、演员损失、自动温度 α；
4. 训练循环（Pendulum-v1 与第 13 课的车道保持环境），记录评估回报、α、策略熵、Q 值。

记号与页面一致：温度 α，目标熵 H̄（代码里 target_entropy），软价值 V_soft、软 Q 值 Q_soft。
所有对数概率都在归一化动作空间 [-1, 1] 里计算（和 Stable-Baselines3 一致），
真实动作 = max_action × 归一化动作，所以"目标熵 = −动作维数"与环境的动作单位无关。
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Dict, Optional

import numpy as np

from rlcourse.common import make_rng, set_global_seed
from rlcourse.common.replay import ReplayBuffer

LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0
LOG2 = math.log(2.0)


# =============================================================================
# 1. 最大熵的小玩具
# =============================================================================
# snippet-begin: boltzmann
def boltzmann_policy(q: np.ndarray, alpha: float, da: float):
    """一维动作网格上的最大熵最优策略 π(a) = exp((Q(a) − V)/α)。

    q：网格上的 Q(a)；da：网格间距（把求和当成积分）。
    返回 (π 的概率密度, 软价值 V = α log ∫ exp(Q/α) da, 微分熵 H = −∫ π log π da)。
    """
    z = q / alpha
    zmax = z.max()                                            # log-sum-exp 技巧，防止 exp 溢出
    log_int = zmax + np.log(np.sum(np.exp(z - zmax)) * da)    # log ∫ exp(Q/α) da
    v_soft = alpha * log_int
    log_pi = z - log_int                                      # log π = (Q − V)/α
    pi = np.exp(log_pi)
    entropy = -np.sum(pi * log_pi) * da
    return pi, v_soft, entropy
# snippet-end: boltzmann


def soft_objective(pi: np.ndarray, q: np.ndarray, alpha: float, da: float) -> float:
    """任意策略密度 π 的最大熵目标 E_π[Q] + α H(π)。boltzmann_policy 的 π 让它最大，最大值等于 V_soft。"""
    pi = np.asarray(pi, dtype=float)
    safe = np.where(pi > 0, pi, 1.0)
    return float(np.sum(pi * q) * da - alpha * np.sum(pi * np.log(safe)) * da)


# snippet-begin: soft-vi
def soft_value_iteration(T: np.ndarray, R: np.ndarray, gamma: float, alpha: float,
                         terminal: Optional[np.ndarray] = None, tol: float = 1e-10, max_iter: int = 100_000):
    """表格 MDP 上的软值迭代（离散动作的软贝尔曼方程）。

    T[a, s, s']：转移概率；R[a, s]：期望奖励；terminal[s]：终止状态（价值为 0）。
        Q(s,a) = R(s,a) + γ Σ_s' T(s'|s,a) V(s')
        V(s)   = α log Σ_a exp(Q(s,a)/α)          （α → 0 时退化为 max_a Q）
        π(a|s) = exp((Q(s,a) − V(s))/α)
    返回 (V, Q[s, a], π[s, a], 迭代轮数)。
    """
    n_a, n_s, _ = T.shape
    V = np.zeros(n_s)
    term = np.zeros(n_s, dtype=bool) if terminal is None else np.asarray(terminal, dtype=bool)
    for it in range(1, max_iter + 1):
        Q = (R + gamma * T @ V).T                             # (s, a)
        if alpha > 0:
            m = Q.max(axis=1, keepdims=True)
            V_new = (m + alpha * np.log(np.exp((Q - m) / alpha).sum(axis=1, keepdims=True))).ravel()
        else:
            V_new = Q.max(axis=1)
        V_new[term] = 0.0
        if np.max(np.abs(V_new - V)) < tol:
            V = V_new
            break
        V = V_new
    Q = (R + gamma * T @ V).T
    if alpha > 0:
        pi = np.exp((Q - V[:, None]) / alpha)
        pi /= pi.sum(axis=1, keepdims=True)
    else:
        pi = (Q == Q.max(axis=1, keepdims=True)).astype(float)
        pi /= pi.sum(axis=1, keepdims=True)
    return V, Q, pi, it
# snippet-end: soft-vi


def soft_bellman_residual(V, Q, T, R, gamma, alpha, terminal=None) -> float:
    """软贝尔曼方程两条等式的最大残差（测试用）。"""
    term = np.zeros(len(V), dtype=bool) if terminal is None else np.asarray(terminal, dtype=bool)
    r1 = np.abs(Q - (R + gamma * T @ V).T).max()
    m = Q.max(axis=1)
    v_rhs = m + alpha * np.log(np.exp((Q - m[:, None]) / alpha).sum(axis=1))
    v_rhs[term] = 0.0
    return float(max(r1, np.abs(V - v_rhs).max()))


def policy_evaluation_soft(T, R, gamma, alpha, pi, terminal=None, iters: int = 5000):
    """给定策略 π 的软价值 V^π(s) = E[Σ γ^t (r_t − α log π(a_t|s_t))]（测试"软策略改进"用）。"""
    n_a, n_s, _ = T.shape
    term = np.zeros(n_s, dtype=bool) if terminal is None else np.asarray(terminal, dtype=bool)
    safe = np.where(pi > 0, pi, 1.0)
    bonus = -(pi * np.log(safe)).sum(axis=1)                 # 每个状态的策略熵
    V = np.zeros(n_s)
    for _ in range(iters):
        Q = (R + gamma * T @ V).T
        V_new = (pi * Q).sum(axis=1) + alpha * bonus
        V_new[term] = 0.0
        if np.max(np.abs(V_new - V)) < 1e-12:
            V = V_new
            break
        V = V_new
    return V


# =============================================================================
# 2. tanh 压缩高斯的对数概率
# =============================================================================
def log_one_minus_tanh_sq(u):
    """log(1 − tanh(u)²) 的数值稳定写法：2 (log 2 − u − softplus(−2u))（numpy / torch 通用）。"""
    try:
        import torch
        if isinstance(u, torch.Tensor):
            return 2.0 * (LOG2 - u - torch.nn.functional.softplus(-2.0 * u))
    except ImportError:  # pragma: no cover
        pass
    u = np.asarray(u, dtype=float)
    return 2.0 * (LOG2 - u - np.logaddexp(0.0, -2.0 * u))


def squashed_gaussian_logp_np(a, mu: float, std: float):
    """a = tanh(u)、u ~ N(mu, std²) 时 a 的密度的对数（numpy，一维，用于作图与测试）。"""
    a = np.asarray(a, dtype=float)
    u = np.arctanh(np.clip(a, -1 + 1e-12, 1 - 1e-12))
    log_n = -0.5 * ((u - mu) / std) ** 2 - np.log(std) - 0.5 * np.log(2 * np.pi)
    return log_n - log_one_minus_tanh_sq(u)


# snippet-begin: squash
def squashed_sample(mu, log_std, eps=None, correction: bool = True):
    """重参数化采样 + tanh 压缩 + 对数概率修正（torch，形状 (B, act_dim)）。

    u = μ + σ ε,  ε ~ N(0, I)        ← 重参数化：随机性全在 ε 里，梯度能穿过 μ、σ
    a = tanh(u)  ∈ (−1, 1)
    log π(a|s) = Σ_i [ log N(u_i; μ_i, σ_i²) − log(1 − tanh²(u_i)) ]   ← 变量替换公式
    返回 (a, log π(a|s))，log π 形状 (B,)。eps 可传入固定噪声（测试用）。
    correction=False 故意去掉修正项（"调参与失效模式"一节的反面教材）。
    """
    import torch

    std = log_std.exp()
    if eps is None:
        eps = torch.randn_like(mu)
    u = mu + std * eps
    a = torch.tanh(u)
    logp = -0.5 * eps.pow(2) - log_std - 0.5 * math.log(2 * math.pi)    # log N(u; μ, σ²)，(u−μ)/σ = ε
    if correction:
        logp = logp - log_one_minus_tanh_sq(u)                          # 减去 log|da/du|
    return a, logp.sum(dim=-1)
# snippet-end: squash


# =============================================================================
# 3. SAC 本体
# =============================================================================
@dataclass(frozen=True)
class SACConfig:
    env_id: str = "Pendulum-v1"
    total_steps: int = 12_000      # 环境交互步数
    start_steps: int = 1_000       # 前若干步用均匀随机动作填充回放
    batch_size: int = 128
    hidden: tuple = (64, 64)
    lr: float = 1e-3               # 演员、评论家、温度共用一个学习率（交互图里拖的就是它）
    gamma: float = 0.99
    tau: float = 0.005             # 目标网络软更新系数
    alpha_mode: str = "auto"       # "auto"：自动调 α；"fixed"：固定 α
    alpha: float = 0.2             # fixed 时的 α；auto 时的初始 α
    target_entropy: Optional[float] = None   # 自动调 α 的目标熵 H̄，None = −动作维数
    buffer_size: int = 100_000
    eval_every: int = 500         # 每隔多少环境步做一次确定性评估
    log_every: int = 250          # 每隔多少环境步记录一次 α、熵、Q 等训练诊断量（取区间平均）
    eval_episodes: int = 5
    logp_correction: bool = True   # False = 反面教材：忘了 tanh 的对数概率修正

    def key(self) -> dict:
        return asdict(self)


def make_env(env_id: str):
    """返回 (env, 观测维数, 动作维数, 最大动作)。

    LaneKeep 是第 13 课的车道保持环境（rlcourse/algos/ddpg_td3_env.py），这里原样复用，便于和 13 课对照。
    """
    if env_id == "Pendulum-v1":
        import gymnasium as gym
        return gym.make("Pendulum-v1"), 3, 1, 2.0
    if env_id == "LaneKeep":
        from rlcourse.algos.ddpg_td3_env import ACT_DIM, OBS_DIM, LaneKeepEnv, LaneKeepParams
        return LaneKeepEnv(LaneKeepParams()), OBS_DIM, ACT_DIM, 1.0
    raise ValueError(env_id)


def env_signature(env_id: str) -> str:
    """环境实现的指纹（放进缓存键：13 课改了车道保持环境时，本课缓存自动作废）。"""
    if env_id != "LaneKeep":
        return env_id
    import hashlib
    import inspect

    from rlcourse.algos import ddpg_td3_env as m
    parts = [inspect.getsource(x) for x in (m.LaneKeepParams, m.make_road, m.lane_step, m.lane_reward,
                                            m.LaneKeepEnv)]
    return hashlib.sha1("".join(parts).encode()).hexdigest()[:12]


# snippet-begin: nets
def make_actor(obs_dim: int, act_dim: int, hidden=(64, 64), correction: bool = True):
    """压缩高斯策略：共享躯干 → 均值 μ(s) 与 log σ(s) 两个头；动作 a = tanh(μ + σ ε)（归一化到 [-1, 1]）。"""
    import torch
    import torch.nn as nn

    from rlcourse.common.nets import mlp

    class Actor(nn.Module):
        def __init__(self):
            super().__init__()
            self.trunk = mlp(obs_dim, hidden[-1], hidden[:-1], out_activation=nn.ReLU)
            self.mu = nn.Linear(hidden[-1], act_dim)
            self.log_std = nn.Linear(hidden[-1], act_dim)

        def dist_params(self, s):
            h = self.trunk(s)
            log_std = self.log_std(h).clamp(LOG_STD_MIN, LOG_STD_MAX)   # 防止 σ 变成 0 或爆炸
            return self.mu(h), log_std

        def sample(self, s, eps=None):
            mu, log_std = self.dist_params(s)
            return squashed_sample(mu, log_std, eps, correction)

        def deterministic(self, s):
            return torch.tanh(self.dist_params(s)[0])                 # 评估时用分布的"中心"

    return Actor()


def make_critic(obs_dim: int, act_dim: int, hidden=(64, 64)):
    """Q_φ(s, a)：状态和动作拼接后输入 MLP，输出一个标量（与第 13 课相同）。"""
    import torch
    import torch.nn as nn

    from rlcourse.common.nets import mlp

    class Critic(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = mlp(obs_dim + act_dim, 1, hidden)

        def forward(self, s, a):
            return self.net(torch.cat([s, a], dim=-1)).squeeze(-1)

    return Critic()
# snippet-end: nets


# snippet-begin: target
def soft_td_target(rew, next_obs, done, actor, critic1_t, critic2_t, alpha: float, gamma: float, eps=None):
    """软 TD 目标：y = r + γ (1 − done) [ min_i Q'_i(s', a') − α log π(a'|s') ],  a' ~ π(·|s')。

    和 TD3 的两点不同：a' 从当前随机策略采样（不是目标演员 + 平滑噪声）；多了熵奖励 −α log π。
    """
    import torch

    with torch.no_grad():
        a2, logp2 = actor.sample(next_obs, eps)
        q2 = torch.min(critic1_t(next_obs, a2), critic2_t(next_obs, a2))
        v2 = q2 - alpha * logp2                              # 软状态价值 V(s') 的单样本估计
        return rew + gamma * (1.0 - done) * v2
# snippet-end: target


def actor_loss_fn(actor, critic1, critic2, obs, alpha: float, eps=None):
    """演员损失 J_π = E_s E_ε [ α log π(a|s) − min_i Q_i(s, a) ],  a = tanh(μ + σ ε)（重参数化）。"""
    import torch

    a, logp = actor.sample(obs, eps)
    q = torch.min(critic1(obs, a), critic2(obs, a))
    return (alpha * logp - q).mean(), logp, a.detach()


def alpha_loss_fn(log_alpha, logp, target_entropy: float):
    """温度损失 J(α) = E[ −log α · (log π(a|s) + H̄) ]。

    熵 −log π 小于目标 H̄ 时括号为正，梯度下降让 log α 变大（更重视熵）；反之变小。
    （Haarnoja 2018b 原文写 −α(...)，这里对 log α 求导、方向相同、步长更稳，SB3 / CleanRL 也这样做。）
    """
    return -(log_alpha * (logp.detach() + target_entropy)).mean()


class SACAgent:
    def __init__(self, obs_dim: int, act_dim: int, max_action: float, cfg: SACConfig):
        import copy

        import torch

        self.cfg = cfg
        self.max_action = max_action
        self.act_dim = act_dim
        self.actor = make_actor(obs_dim, act_dim, cfg.hidden, cfg.logp_correction)
        self.critic1 = make_critic(obs_dim, act_dim, cfg.hidden)
        self.critic2 = make_critic(obs_dim, act_dim, cfg.hidden)
        self.critic1_t = copy.deepcopy(self.critic1).requires_grad_(False)
        self.critic2_t = copy.deepcopy(self.critic2).requires_grad_(False)
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr)
        self.opt_critic = torch.optim.Adam(list(self.critic1.parameters()) + list(self.critic2.parameters()),
                                           lr=cfg.lr)
        self.target_entropy = float(-act_dim if cfg.target_entropy is None else cfg.target_entropy)
        self.log_alpha = torch.tensor(math.log(cfg.alpha), requires_grad=cfg.alpha_mode == "auto")
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=cfg.lr) if cfg.alpha_mode == "auto" else None

    @property
    def alpha(self) -> float:
        return float(self.log_alpha.exp())

    def act(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """返回真实动作（已乘 max_action）。"""
        import torch

        with torch.no_grad():
            s = torch.as_tensor(np.asarray(obs, dtype=np.float32)).unsqueeze(0)
            a = self.actor.deterministic(s) if deterministic else self.actor.sample(s)[0]
            return self.max_action * a[0].numpy()

    # snippet-begin: update
    def update(self, batch: Dict[str, np.ndarray]) -> Dict[str, float]:
        """一次梯度更新 = 评论家一步 + 演员一步 + 温度一步 + 目标网络软更新。"""
        import torch
        import torch.nn.functional as F

        from rlcourse.common.nets import soft_update

        cfg = self.cfg
        s = torch.as_tensor(batch["obs"])
        a = torch.as_tensor(batch["act"]) / self.max_action      # 回放里存真实动作，网络里用归一化动作
        r = torch.as_tensor(batch["rew"])
        s2 = torch.as_tensor(batch["next_obs"])
        d = torch.as_tensor(batch["done"])
        alpha = self.alpha

        # (1) 评论家：两个 Q 都回归同一个软 TD 目标 y
        y = soft_td_target(r, s2, d, self.actor, self.critic1_t, self.critic2_t, alpha, cfg.gamma)
        q1, q2 = self.critic1(s, a), self.critic2(s, a)
        loss_c = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.opt_critic.zero_grad()
        loss_c.backward()
        self.opt_critic.step()

        # (2) 演员：最小化 α log π − min Q（重参数化，梯度穿过 Q 流回 μ、σ）
        loss_a, logp, a_new = actor_loss_fn(self.actor, self.critic1, self.critic2, s, alpha)
        self.opt_actor.zero_grad()
        loss_a.backward()
        self.opt_actor.step()

        # (3) 温度：让策略熵 −E[log π] 追踪目标熵 H̄
        if self.opt_alpha is not None:
            loss_t = alpha_loss_fn(self.log_alpha, logp, self.target_entropy)
            self.opt_alpha.zero_grad()
            loss_t.backward()
            self.opt_alpha.step()

        # (4) 目标网络软更新 φ' ← (1−τ) φ' + τ φ
        soft_update(self.critic1_t, self.critic1, cfg.tau)
        soft_update(self.critic2_t, self.critic2, cfg.tau)
        return {"critic_loss": float(loss_c), "q_mean": float(q1.mean()),
                "entropy": float(-logp.mean()), "alpha": alpha,
                "sat": float((a_new.abs() > 0.99).float().mean())}     # 动作贴着 ±1 的比例
    # snippet-end: update

    def actor_state(self) -> dict:
        return {k: v.detach().numpy().copy() for k, v in self.actor.state_dict().items()}


def load_actor(state: dict, obs_dim: int, act_dim: int, max_action: float, hidden=(64, 64)):
    """从 actor_state() 恢复演员，返回确定性策略 policy(obs) -> 真实动作。"""
    import torch

    actor = make_actor(obs_dim, act_dim, hidden)
    actor.load_state_dict({k: torch.as_tensor(v) for k, v in state.items()})
    actor.eval()

    def policy(obs):
        with torch.no_grad():
            s = torch.as_tensor(np.asarray(obs, dtype=np.float32)).unsqueeze(0)
            return max_action * actor.deterministic(s)[0].numpy()

    return policy


# =============================================================================
# 4. 评估与训练
# =============================================================================
EVAL_SEED = 10_000


def evaluate_policy(policy, env_id: str, n_episodes: int, seed: int = EVAL_SEED) -> float:
    """确定性策略在固定的 n 个 episode（种子 seed, seed+1, …）上的平均回报。所有算法共用，保证公平。"""
    env, *_ = make_env(env_id)
    rets = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        done, ret = False, 0.0
        while not done:
            obs, r, term, trunc, _ = env.step(policy(obs))
            ret += r
            done = term or trunc
        rets.append(ret)
    env.close()
    return float(np.mean(rets))


# snippet-begin: train
def train_sac(cfg: SACConfig, seed: int, keep_actor: bool = False) -> Dict[str, np.ndarray]:
    set_global_seed(seed)
    rng = make_rng(seed)
    env, obs_dim, act_dim, max_action = make_env(cfg.env_id)
    agent = SACAgent(obs_dim, act_dim, max_action, cfg)
    buf = ReplayBuffer(cfg.buffer_size, obs_dim, act_dim)

    obs, _ = env.reset(seed=seed)
    ep_ret, ep_returns, ep_ends = 0.0, [], []
    log = {k: [] for k in ("step", "return", "diag_step", "alpha", "entropy", "q_mean", "critic_loss", "sat")}
    acc = {k: [] for k in ("alpha", "entropy", "q_mean", "critic_loss", "sat")}
    t0 = time.time()
    for t in range(1, cfg.total_steps + 1):
        # 行为策略就是随机策略本身：不需要额外加探索噪声
        if t <= cfg.start_steps:
            a = rng.uniform(-max_action, max_action, size=act_dim)
        else:
            a = agent.act(obs)
        obs2, r, term, trunc, _ = env.step(a)
        buf.add(obs, a, r, obs2, term)              # 只有"终止"才不自举；时间截断照常自举
        obs = obs2
        ep_ret += r
        if term or trunc:
            ep_returns.append(ep_ret)
            ep_ends.append(t)
            ep_ret = 0.0
            obs, _ = env.reset()

        if t > cfg.start_steps:                     # 每个环境步一次梯度更新
            info = agent.update(buf.sample(cfg.batch_size, rng))
            for k in acc:
                acc[k].append(info[k])
            if (t - cfg.start_steps) % cfg.log_every == 0:
                log["diag_step"].append(t)
                for k in acc:
                    log[k].append(float(np.mean(acc[k])))
                    acc[k] = []

        if t % cfg.eval_every == 0:
            policy = lambda o: agent.act(o, deterministic=True)  # noqa: E731
            log["step"].append(t)
            log["return"].append(evaluate_policy(policy, cfg.env_id, cfg.eval_episodes))
    env.close()
    out = {k: np.asarray(v, dtype=float) for k, v in log.items()}
    out["ep_returns"] = np.asarray(ep_returns, dtype=float)
    out["ep_ends"] = np.asarray(ep_ends, dtype=int)
    out["seconds"] = time.time() - t0
    if keep_actor:
        out["actor"] = agent.actor_state()
    return out
# snippet-end: train
