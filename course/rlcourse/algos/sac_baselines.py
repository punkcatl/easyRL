"""第 14 课的对照算法：TD3 与 PPO 的精简实现（只为和 SAC 做公平的样本效率对比）。

为什么不直接 import 第 12、13 课的模块：对比实验要求三种算法用**同一套**环境包装、网络宽度、
评估协议（rlcourse.algos.sac.evaluate_policy：确定性策略、固定的 5 个评估种子），
这里把 TD3 / PPO 写成与 sac.py 同样的结构。算法细节的讲解见第 12 课（PPO）与第 13 课（TD3）。

建议（集成阶段）：把"连续动作算法的公共评估 / 环境工厂"提升到 rlcourse/common。
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Dict

import numpy as np

from rlcourse.algos.sac import evaluate_policy, make_env
from rlcourse.common import make_rng, set_global_seed
from rlcourse.common.replay import ReplayBuffer


# =============================================================================
# TD3（Fujimoto et al. 2018）：双 Q 取小 + 目标策略平滑 + 延迟更新
# =============================================================================
@dataclass(frozen=True)
class TD3Config:
    env_id: str = "Pendulum-v1"
    total_steps: int = 6_000
    start_steps: int = 1_000
    batch_size: int = 128
    hidden: tuple = (64, 64)
    lr: float = 1e-3
    gamma: float = 0.99
    tau: float = 0.005
    expl_noise: float = 0.1        # 探索噪声标准差（相对最大动作）
    target_noise: float = 0.2
    noise_clip: float = 0.5
    policy_delay: int = 2
    buffer_size: int = 100_000
    eval_every: int = 500
    eval_episodes: int = 5

    def key(self) -> dict:
        return asdict(self)


def train_td3(cfg: TD3Config, seed: int, keep_actor: bool = False) -> Dict[str, np.ndarray]:
    import copy

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from rlcourse.algos.sac import make_critic
    from rlcourse.common.nets import mlp, soft_update

    set_global_seed(seed)
    rng = make_rng(seed)
    env, obs_dim, act_dim, max_action = make_env(cfg.env_id)
    actor = mlp(obs_dim, act_dim, cfg.hidden, out_activation=nn.Tanh)       # 归一化动作 [-1, 1]
    c1, c2 = make_critic(obs_dim, act_dim, cfg.hidden), make_critic(obs_dim, act_dim, cfg.hidden)
    actor_t = copy.deepcopy(actor).requires_grad_(False)
    c1_t, c2_t = copy.deepcopy(c1).requires_grad_(False), copy.deepcopy(c2).requires_grad_(False)
    opt_a = torch.optim.Adam(actor.parameters(), lr=cfg.lr)
    opt_c = torch.optim.Adam(list(c1.parameters()) + list(c2.parameters()), lr=cfg.lr)
    buf = ReplayBuffer(cfg.buffer_size, obs_dim, act_dim)

    def act_det(o):
        with torch.no_grad():
            return max_action * actor(torch.as_tensor(np.asarray(o, dtype=np.float32)).unsqueeze(0))[0].numpy()

    obs, _ = env.reset(seed=seed)
    log = {k: [] for k in ("step", "return", "q_mean")}
    qs, n_upd = [], 0
    t0 = time.time()
    for t in range(1, cfg.total_steps + 1):
        if t <= cfg.start_steps:
            a = rng.uniform(-max_action, max_action, size=act_dim)
        else:
            a = np.clip(act_det(obs) + rng.normal(0, cfg.expl_noise * max_action, act_dim), -max_action, max_action)
        obs2, r, term, trunc, _ = env.step(a)
        buf.add(obs, a, r, obs2, term)
        obs = obs2
        if term or trunc:
            obs, _ = env.reset()
        if t > cfg.start_steps:
            b = buf.sample(cfg.batch_size, rng)
            s, aa = torch.as_tensor(b["obs"]), torch.as_tensor(b["act"]) / max_action
            rr, s2, d = torch.as_tensor(b["rew"]), torch.as_tensor(b["next_obs"]), torch.as_tensor(b["done"])
            with torch.no_grad():
                eps = (torch.randn_like(aa) * cfg.target_noise).clamp(-cfg.noise_clip, cfg.noise_clip)
                a2 = (actor_t(s2) + eps).clamp(-1.0, 1.0)
                y = rr + cfg.gamma * (1 - d) * torch.min(c1_t(s2, a2), c2_t(s2, a2))
            q1 = c1(s, aa)
            loss_c = F.mse_loss(q1, y) + F.mse_loss(c2(s, aa), y)
            opt_c.zero_grad()
            loss_c.backward()
            opt_c.step()
            qs.append(float(q1.mean()))
            n_upd += 1
            if n_upd % cfg.policy_delay == 0:
                loss_a = -c1(s, actor(s)).mean()
                opt_a.zero_grad()
                loss_a.backward()
                opt_a.step()
                soft_update(actor_t, actor, cfg.tau)
                soft_update(c1_t, c1, cfg.tau)
                soft_update(c2_t, c2, cfg.tau)
        if t % cfg.eval_every == 0:
            log["step"].append(t)
            log["return"].append(evaluate_policy(act_det, cfg.env_id, cfg.eval_episodes))
            log["q_mean"].append(float(np.mean(qs)) if qs else np.nan)
            qs = []
    env.close()
    out = {k: np.asarray(v, dtype=float) for k, v in log.items()}
    out["seconds"] = time.time() - t0
    if keep_actor:
        out["actor"] = {k: v.detach().numpy().copy() for k, v in actor.state_dict().items()}
    return out


def load_td3_actor(state: dict, obs_dim: int, act_dim: int, max_action: float, hidden=(64, 64)):
    import torch
    import torch.nn as nn

    from rlcourse.common.nets import mlp

    actor = mlp(obs_dim, act_dim, hidden, out_activation=nn.Tanh)
    actor.load_state_dict({k: torch.as_tensor(v) for k, v in state.items()})

    def policy(o):
        with torch.no_grad():
            return max_action * actor(torch.as_tensor(np.asarray(o, dtype=np.float32)).unsqueeze(0))[0].numpy()

    return policy


# =============================================================================
# PPO（Schulman et al. 2017）：同策略，裁剪替代目标 + GAE
# =============================================================================
@dataclass(frozen=True)
class PPOConfig:
    env_id: str = "Pendulum-v1"
    total_steps: int = 60_000
    n_envs: int = 4
    n_steps: int = 512             # 每个环境每轮采样步数 → 每轮 n_envs × n_steps 条数据
    epochs: int = 10
    minibatch: int = 64
    hidden: tuple = (64, 64)
    lr: float = 1e-3
    gamma: float = 0.9             # RL Zoo 给 Pendulum 的推荐值（PPO 对 γ 敏感）
    lam: float = 0.95
    clip: float = 0.2
    vf_coef: float = 0.5
    log_std_init: float = 0.0
    eval_every: int = 2_048
    eval_episodes: int = 5

    def key(self) -> dict:
        return asdict(self)


def train_ppo(cfg: PPOConfig, seed: int) -> Dict[str, np.ndarray]:
    import torch
    import torch.nn as nn

    from rlcourse.common.nets import mlp

    set_global_seed(seed)
    envs = [make_env(cfg.env_id) for _ in range(cfg.n_envs)]
    _, obs_dim, act_dim, max_action = envs[0]
    envs = [e[0] for e in envs]
    pi_mu = mlp(obs_dim, act_dim, cfg.hidden, activation=nn.Tanh, out_gain=0.01)
    log_std = nn.Parameter(torch.full((act_dim,), cfg.log_std_init))
    vf = mlp(obs_dim, 1, cfg.hidden, activation=nn.Tanh, out_gain=1.0)
    opt = torch.optim.Adam(list(pi_mu.parameters()) + [log_std] + list(vf.parameters()), lr=cfg.lr)
    rng = make_rng(seed)

    def det(o):  # 确定性评估：高斯均值，截断到动作范围
        with torch.no_grad():
            m = pi_mu(torch.as_tensor(np.asarray(o, dtype=np.float32)).unsqueeze(0))[0].numpy()
        return np.clip(m, -1, 1) * max_action

    obs = np.stack([e.reset(seed=seed * 100 + i)[0] for i, e in enumerate(envs)]).astype(np.float32)
    #: 每轮采样后的诊断量：clip = 采样动作超出 [−1, 1]（被截断）的比例；
    #: mclip = 本轮状态里确定性均值 |μ(s)| > 1 的比例（评估时动作被截成 ±1，即 bang-bang）
    log = {"step": [], "return": [], "diag_step": [], "clip": [], "mclip": []}
    steps, next_eval = 0, cfg.eval_every
    t0 = time.time()
    while steps < cfg.total_steps:
        N, T = cfg.n_envs, cfg.n_steps
        B_obs = np.zeros((T, N, obs_dim), np.float32)
        B_act = np.zeros((T, N, act_dim), np.float32)
        B_logp, B_rew, B_val, B_nval = (np.zeros((T, N), np.float32) for _ in range(4))
        B_term, B_end = np.zeros((T, N), bool), np.zeros((T, N), bool)
        for t in range(T):
            with torch.no_grad():
                ot = torch.as_tensor(obs)
                mu = pi_mu(ot)
                dist = torch.distributions.Normal(mu, log_std.exp())
                a = dist.sample()
                B_logp[t] = dist.log_prob(a).sum(-1).numpy()
                B_val[t] = vf(ot).squeeze(-1).numpy()
            a = a.numpy()
            B_obs[t], B_act[t] = obs, a
            nxt = np.zeros_like(obs)
            final = np.zeros_like(obs)
            for i, e in enumerate(envs):
                o2, r, term, trunc, _ = e.step(np.clip(a[i], -1, 1) * max_action)
                B_rew[t, i], B_term[t, i], B_end[t, i] = r, term, term or trunc
                final[i] = o2
                nxt[i] = e.reset()[0] if (term or trunc) else o2
            with torch.no_grad():                           # 截断时用最后观测自举（第 11 课）
                B_nval[t] = vf(torch.as_tensor(final)).squeeze(-1).numpy()
            obs = nxt.astype(np.float32)
            steps += N
            if steps >= next_eval:
                log["step"].append(steps)
                log["return"].append(evaluate_policy(det, cfg.env_id, cfg.eval_episodes))
                next_eval += cfg.eval_every
        with torch.no_grad():
            m_all = pi_mu(torch.as_tensor(B_obs.reshape(T * N, obs_dim)))
        log["diag_step"].append(steps)
        log["clip"].append(float((np.abs(B_act) > 1).mean()))
        log["mclip"].append(float((m_all.abs() > 1).float().mean()))
        # GAE(λ)
        delta = B_rew + cfg.gamma * (1 - B_term) * B_nval - B_val
        adv = np.zeros_like(delta)
        run = np.zeros(N, np.float32)
        for t in reversed(range(T)):
            run = delta[t] + cfg.gamma * cfg.lam * (1 - B_end[t]) * run
            adv[t] = run
        ret = adv + B_val
        o_f = torch.as_tensor(B_obs.reshape(T * N, obs_dim))
        a_f = torch.as_tensor(B_act.reshape(T * N, act_dim))
        lp_f = torch.as_tensor(B_logp.reshape(-1))
        adv_f = torch.as_tensor(adv.reshape(-1))
        ret_f = torch.as_tensor(ret.reshape(-1))
        for _ in range(cfg.epochs):
            perm = rng.permutation(T * N)
            for s0 in range(0, T * N, cfg.minibatch):
                idx = torch.as_tensor(perm[s0:s0 + cfg.minibatch])
                mb_adv = adv_f[idx]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                dist = torch.distributions.Normal(pi_mu(o_f[idx]), log_std.exp())
                ratio = (dist.log_prob(a_f[idx]).sum(-1) - lp_f[idx]).exp()
                l_pi = -torch.min(ratio * mb_adv, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * mb_adv).mean()
                l_v = (vf(o_f[idx]).squeeze(-1) - ret_f[idx]).pow(2).mean()
                loss = l_pi + cfg.vf_coef * l_v
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(pi_mu.parameters()) + [log_std] + list(vf.parameters()), 0.5)
                opt.step()
    for e in envs:
        e.close()
    out = {k: np.asarray(v, dtype=float) for k, v in log.items()}
    out["seconds"] = time.time() - t0
    return out
