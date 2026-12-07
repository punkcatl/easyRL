"""第 15 课的无模型对照：一个精简的 SAC（Haarnoja et al. 2018，自动温度），用于跟车环境的样本效率对比。

完整讲解见第 14 课；这里只保留对比实验需要的最小实现：tanh 高斯策略、双 Q + 目标网络、自动调 α。
动作输出 tanh ∈ [-1, 1] 后线性缩放到 [a_min, a_max]。
建议集成阶段改为直接调用第 14 课的 rlcourse/algos/sac.py（若接口一致）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from rlcourse.algos.sac import log_one_minus_tanh_sq
from rlcourse.common import set_global_seed
from rlcourse.common.nets import mlp, soft_update
from rlcourse.common.replay import ReplayBuffer
from rlcourse.envs import CarFollowingEnv


@dataclass
class SACConfig:
    total_steps: int = 30_000
    learning_starts: int = 1_000
    batch_size: int = 128
    buffer_size: int = 100_000
    gamma: float = 0.99
    tau: float = 0.005
    lr: float = 3e-4
    hidden: tuple = (64, 64)
    eval_every: int = 1_500
    episode_len: int = 300
    eval_seeds: tuple = (101, 102)
    env_id: str = "car"           # "car" = CarFollowingEnv；也可以是 gymnasium 的 "Pendulum-v1"（自检用）


class _Actor:
    def __init__(self, obs_dim, hidden):
        import torch.nn as nn
        self.net = mlp(obs_dim, 2, hidden)
        self.params = list(self.net.parameters())
        self.nn = nn

    def sample(self, obs, deterministic=False):
        import torch
        out = self.net(obs)
        mu, log_std = out[..., :1], torch.clamp(out[..., 1:], -5.0, 2.0)
        if deterministic:
            return torch.tanh(mu), None
        std = log_std.exp()
        u = mu + std * torch.randn_like(mu)                 # 重参数化
        a = torch.tanh(u)
        logp = (-0.5 * ((u - mu) / std) ** 2 - log_std - 0.5 * np.log(2 * np.pi)).sum(-1)
        logp = logp - log_one_minus_tanh_sq(u).sum(-1)       # tanh 的雅可比修正（数值稳定写法，见第 14 课）
        return a, logp


def make_env(cfg: SACConfig):
    """返回 (env, 动作下限, 动作上限, 观测维数)。"""
    if cfg.env_id == "car":
        env = CarFollowingEnv(horizon=cfg.episode_len)
        return env, env.a_min, env.a_max, 4
    import gymnasium as gym
    env = gym.make(cfg.env_id, max_episode_steps=cfg.episode_len)
    return env, float(env.action_space.low[0]), float(env.action_space.high[0]), env.observation_space.shape[0]


def train_sac(cfg: SACConfig, seed: int) -> dict:
    import torch
    set_global_seed(seed)
    env, lo, hi, obs_dim = make_env(cfg)
    scale = lambda a: lo + (a + 1.0) * 0.5 * (hi - lo)  # noqa: E731
    actor = _Actor(obs_dim, cfg.hidden)
    q1, q2 = mlp(obs_dim + 1, 1, cfg.hidden), mlp(obs_dim + 1, 1, cfg.hidden)
    q1t, q2t = mlp(obs_dim + 1, 1, cfg.hidden), mlp(obs_dim + 1, 1, cfg.hidden)
    q1t.load_state_dict(q1.state_dict()); q2t.load_state_dict(q2.state_dict())
    log_alpha = torch.zeros(1, requires_grad=True)
    target_entropy = -1.0
    opt_a = torch.optim.Adam(actor.params, lr=cfg.lr)
    opt_q = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=cfg.lr)
    opt_al = torch.optim.Adam([log_alpha], lr=cfg.lr)
    buf = ReplayBuffer(cfg.buffer_size, obs_dim, act_dim=1)
    rng = np.random.default_rng(seed)

    def evaluate():
        tot = []
        e = make_env(cfg)[0]
        for s in cfg.eval_seeds:
            o, _ = e.reset(seed=int(s)); R = 0.0
            while True:
                with torch.no_grad():
                    a, _ = actor.sample(torch.as_tensor(o, dtype=torch.float32).unsqueeze(0), deterministic=True)
                o, r, term, trunc, _ = e.step(np.array([scale(float(a))], dtype=np.float32))
                R += r
                if term or trunc:
                    break
            tot.append(R)
        return float(np.mean(tot))

    obs, _ = env.reset(seed=seed)
    steps, evals = [], []
    for t in range(1, cfg.total_steps + 1):
        if t <= cfg.learning_starts:
            a = float(rng.uniform(-1, 1))
        else:
            with torch.no_grad():
                a = float(actor.sample(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))[0])
        obs2, r, term, trunc, _ = env.step(np.array([scale(a)], dtype=np.float32))
        buf.add(obs, [a], r, obs2, term)
        obs = obs2
        if term or trunc:
            obs, _ = env.reset(seed=int(rng.integers(1 << 30)))
        if t > cfg.learning_starts:
            b = buf.sample(cfg.batch_size, rng)
            o = torch.as_tensor(b["obs"]); ac = torch.as_tensor(b["act"]).reshape(-1, 1)
            rw = torch.as_tensor(b["rew"]).reshape(-1); o2 = torch.as_tensor(b["next_obs"])
            d = torch.as_tensor(b["done"]).reshape(-1).float()
            alpha = log_alpha.exp().detach()
            with torch.no_grad():
                a2, logp2 = actor.sample(o2)
                x2 = torch.cat([o2, a2], -1)
                qt = torch.min(q1t(x2), q2t(x2)).squeeze(-1) - alpha * logp2
                y = rw + cfg.gamma * (1 - d) * qt                     # 软贝尔曼目标
            x = torch.cat([o, ac], -1)
            lq = ((q1(x).squeeze(-1) - y) ** 2).mean() + ((q2(x).squeeze(-1) - y) ** 2).mean()
            opt_q.zero_grad(); lq.backward(); opt_q.step()
            an, logp = actor.sample(o)
            xn = torch.cat([o, an], -1)
            la = (alpha * logp - torch.min(q1(xn), q2(xn)).squeeze(-1)).mean()
            opt_a.zero_grad(); la.backward(); opt_a.step()
            lal = -(log_alpha * (logp.detach() + target_entropy)).mean()
            opt_al.zero_grad(); lal.backward(); opt_al.step()
            soft_update(q1t, q1, cfg.tau); soft_update(q2t, q2, cfg.tau)
        if t % cfg.eval_every == 0:
            steps.append(t)
            evals.append(evaluate())
    return {"steps": np.array(steps), "eval": np.array(evals)}
