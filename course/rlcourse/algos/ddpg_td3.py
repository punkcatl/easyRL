"""第 13 课：DDPG 与 TD3（连续动作的确定性策略 Actor-Critic）。

一个训练函数覆盖两种算法和中间的所有组合（便于消融）：

    DDPG = TD3Config(twin=False, policy_delay=1, smooth=False)
    TD3  = TD3Config(twin=True,  policy_delay=2, smooth=True)

三个开关正好是 TD3 的三个技巧：
    twin          双 Q 取小（clipped double Q）：目标用 min(Q1', Q2')
    policy_delay  延迟策略更新：评论家每更新 d 次，演员和目标网络才更新 1 次
    smooth        目标策略平滑：目标动作加截断高斯噪声 a' = clip(μ'(s') + clip(ε, -c, c))

注意：这里的 "DDPG" 与 TD3 论文里的 "OurDDPG" 一样，用高斯探索噪声、不用批归一化，
网络大小和学习率与 TD3 相同，这样消融时只差上面三个开关。

训练过程中每隔 eval_every 步做一次评估：
- 评估回报：贪心（无噪声）策略在固定的几条评估 episode 上的回报；
- 过估计测量：评论家 Q1(s_t, μ(s_t)) 与从 s_t 出发实际拿到的折扣回报 G_t 的平均差（Fujimoto et al. 2018 图 1 的做法）。
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, replace
from typing import Dict, Optional

import numpy as np

from rlcourse.common import make_rng, set_global_seed
from rlcourse.common.replay import ReplayBuffer

ENV_IDS = ("Pendulum-v1", "LaneKeep")


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TD3Config:
    env_id: str = "Pendulum-v1"
    total_steps: int = 15_000      # 环境交互步数
    start_steps: int = 1_000       # 前若干步用均匀随机动作填充回放（纯探索）
    batch_size: int = 128
    hidden: tuple = (64, 64)
    actor_lr: float = 1e-3
    critic_lr: float = 1e-3
    gamma: float = 0.99
    tau: float = 0.005             # 软更新系数：θ' ← (1-τ)θ' + τθ
    expl_noise: float = 0.1        # 探索噪声标准差（相对最大动作）
    twin: bool = False             # 技巧 1：双 Q 取小
    policy_delay: int = 1          # 技巧 2：延迟策略更新（d=2）
    smooth: bool = False           # 技巧 3：目标策略平滑
    target_noise: float = 0.2      # 平滑噪声标准差（相对最大动作）
    noise_clip: float = 0.5        # 平滑噪声截断（相对最大动作）
    buffer_size: int = 100_000
    eval_every: int = 1_000
    eval_episodes: int = 4
    reward_noise: float = 0.0      # 训练时给奖励加 N(0, σ²) 噪声（期望不变），用来放大评论家误差、观察过估计

    @classmethod
    def ddpg(cls, **kw) -> "TD3Config":
        return cls(**kw)

    @classmethod
    def td3(cls, **kw) -> "TD3Config":
        return cls(**{**dict(twin=True, policy_delay=2, smooth=True), **kw})

    def key(self) -> dict:
        return asdict(self)

    def label(self) -> str:
        on = [n for n, f in (("双Q", self.twin), ("延迟", self.policy_delay > 1), ("平滑", self.smooth)) if f]
        if len(on) == 3:
            return "TD3"
        if not on:
            return "DDPG"
        return "DDPG+" + "+".join(on)


# ---------------------------------------------------------------------------
# 环境
# ---------------------------------------------------------------------------
def make_env(env_id: str, horizon: Optional[int] = None):
    """返回 (env, 观测维数, 动作维数, 最大动作, 标准 episode 长度)。horizon 可拉长单个 episode（评估用）。"""
    if env_id == "Pendulum-v1":
        import gymnasium as gym
        env = gym.make("Pendulum-v1", max_episode_steps=horizon or 200)
        return env, 3, 1, 2.0, 200
    if env_id == "LaneKeep":
        from rlcourse.algos.ddpg_td3_env import ACT_DIM, OBS_DIM, LaneKeepEnv, LaneKeepParams
        p = LaneKeepParams()
        return LaneKeepEnv(p, horizon_override=horizon), OBS_DIM, ACT_DIM, 1.0, p.horizon
    raise ValueError(env_id)


# ---------------------------------------------------------------------------
# 网络
# ---------------------------------------------------------------------------
# snippet-begin: nets
def make_actor(obs_dim: int, act_dim: int, max_action: float, hidden=(64, 64)):
    """确定性策略 μ_θ(s)：MLP + tanh，再乘最大动作，保证输出落在 [-a_max, a_max]。"""
    import torch.nn as nn

    from rlcourse.common.nets import mlp

    class Actor(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = mlp(obs_dim, act_dim, hidden, out_activation=nn.Tanh)
            self.max_action = max_action

        def forward(self, s):
            return self.max_action * self.net(s)

    return Actor()


def make_critic(obs_dim: int, act_dim: int, hidden=(64, 64)):
    """Q_φ(s, a)：把状态和动作拼在一起输入 MLP，输出一个标量。"""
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


# ---------------------------------------------------------------------------
# TD 目标（三个技巧中的两个都在这里）
# ---------------------------------------------------------------------------
# snippet-begin: target
def td_target(rew, next_obs, done, actor_t, critic1_t, critic2_t, cfg: TD3Config, max_action: float,
              noise=None):
    """y = r + γ (1 - done) Q'(s', a')。

    DDPG：a' = μ'(s')，Q' = Q1'
    技巧 3（smooth）：a' = clip(μ'(s') + clip(ε, -c, c), -a_max, a_max)，ε ~ N(0, σ²)
    技巧 1（twin）  ：Q' = min(Q1'(s', a'), Q2'(s', a'))
    noise：可传入固定的标准正态噪声（测试用）；None 时现场采样。
    """
    import torch

    with torch.no_grad():
        a2 = actor_t(next_obs)
        if cfg.smooth:
            eps = torch.randn_like(a2) if noise is None else noise
            eps = (eps * cfg.target_noise * max_action).clamp(-cfg.noise_clip * max_action,
                                                              cfg.noise_clip * max_action)
            a2 = (a2 + eps).clamp(-max_action, max_action)
        q2 = critic1_t(next_obs, a2)
        if cfg.twin:
            q2 = torch.min(q2, critic2_t(next_obs, a2))
        return rew + cfg.gamma * (1.0 - done) * q2
# snippet-end: target


class Agent:
    """演员 + 1 个或 2 个评论家 + 它们的目标网络。"""

    def __init__(self, obs_dim: int, act_dim: int, max_action: float, cfg: TD3Config):
        import copy

        import torch

        self.cfg = cfg
        self.max_action = max_action
        self.act_dim = act_dim
        self.actor = make_actor(obs_dim, act_dim, max_action, cfg.hidden)
        self.critic1 = make_critic(obs_dim, act_dim, cfg.hidden)
        self.critic2 = make_critic(obs_dim, act_dim, cfg.hidden)  # DDPG 不用（不训练）
        self.actor_t = copy.deepcopy(self.actor)
        self.critic1_t = copy.deepcopy(self.critic1)
        self.critic2_t = copy.deepcopy(self.critic2)
        for net in (self.actor_t, self.critic1_t, self.critic2_t):
            net.requires_grad_(False)
        critic_params = list(self.critic1.parameters())
        if cfg.twin:
            critic_params += list(self.critic2.parameters())
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.opt_critic = torch.optim.Adam(critic_params, lr=cfg.critic_lr)
        self.n_updates = 0

    def act(self, obs: np.ndarray) -> np.ndarray:
        import torch

        with torch.no_grad():
            return self.actor(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))[0].numpy()

    # snippet-begin: update
    def update(self, batch: Dict[str, np.ndarray]) -> Dict[str, float]:
        """一次梯度更新：评论家每次都更新；演员和目标网络每 policy_delay 次更新一次（技巧 2）。"""
        import torch
        import torch.nn.functional as F

        from rlcourse.common.nets import soft_update

        cfg = self.cfg
        s = torch.as_tensor(batch["obs"])
        a = torch.as_tensor(batch["act"])
        r = torch.as_tensor(batch["rew"])
        s2 = torch.as_tensor(batch["next_obs"])
        d = torch.as_tensor(batch["done"])

        # (1) 评论家：回归 TD 目标 y，最小化 (Q(s,a) - y)^2
        y = td_target(r, s2, d, self.actor_t, self.critic1_t, self.critic2_t, cfg, self.max_action)
        q1 = self.critic1(s, a)
        loss_c = F.mse_loss(q1, y)
        if cfg.twin:
            loss_c = loss_c + F.mse_loss(self.critic2(s, a), y)
        self.opt_critic.zero_grad()
        loss_c.backward()
        self.opt_critic.step()
        self.n_updates += 1
        info = {"critic_loss": float(loss_c), "q_mean": float(q1.mean())}

        # (2) 演员：确定性策略梯度，沿 ∇_a Q1(s, a)|_{a=μ(s)} 的方向改 μ，即最大化 Q1(s, μ(s))
        if self.n_updates % cfg.policy_delay == 0:
            loss_a = -self.critic1(s, self.actor(s)).mean()
            self.opt_actor.zero_grad()
            loss_a.backward()
            self.opt_actor.step()
            # (3) 目标网络软更新：θ' ← (1-τ)θ' + τθ
            soft_update(self.actor_t, self.actor, cfg.tau)
            soft_update(self.critic1_t, self.critic1, cfg.tau)
            if cfg.twin:
                soft_update(self.critic2_t, self.critic2, cfg.tau)
            info["actor_loss"] = float(loss_a)
        return info
    # snippet-end: update

    def q_values(self, obs: np.ndarray) -> np.ndarray:
        """Q1(s, μ(s))，用于过估计测量。"""
        import torch

        with torch.no_grad():
            s = torch.as_tensor(np.asarray(obs, dtype=np.float32))
            return self.critic1(s, self.actor(s)).numpy()

    def actor_state(self) -> dict:
        return {k: v.detach().numpy().copy() for k, v in self.actor.state_dict().items()}


def load_actor(state: dict, obs_dim: int, act_dim: int, max_action: float, hidden=(64, 64)):
    """从 actor_state() 保存的 numpy 权重恢复一个演员，返回 policy(obs) -> action（numpy）。"""
    import torch

    actor = make_actor(obs_dim, act_dim, max_action, hidden)
    actor.load_state_dict({k: torch.as_tensor(v) for k, v in state.items()})
    actor.eval()

    def policy(obs):
        with torch.no_grad():
            return actor(torch.as_tensor(np.asarray(obs, dtype=np.float32)).unsqueeze(0))[0].numpy()

    return policy


# ---------------------------------------------------------------------------
# 评估：回报 + 过估计
# ---------------------------------------------------------------------------
def discounted_returns(rewards: np.ndarray, gamma: float) -> np.ndarray:
    """G_t = r_t + γ r_{t+1} + ...（从后往前累加）。"""
    G = np.zeros(len(rewards))
    acc = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        acc = rewards[t] + gamma * acc
        G[t] = acc
    return G


def evaluate(agent: Agent, cfg: TD3Config, seed: int) -> Dict[str, float]:
    """贪心策略跑 eval_episodes 个 episode（每个拉长到 2 倍长度，以便算前半段每个状态的折扣回报）。

    返回：标准长度内的平均回报、前半段状态上的平均 Q 估计与平均实际折扣回报。
    """
    env, _, _, _, H = make_env(cfg.env_id, horizon=2 * H_OF[cfg.env_id])
    rets, qs, gs = [], [], []
    for ep in range(cfg.eval_episodes):
        obs, _ = env.reset(seed=seed + ep)
        states, rewards = [], []
        done = False
        while not done:
            states.append(obs)
            obs, r, term, trunc, _ = env.step(agent.act(obs))
            rewards.append(r)
            done = term or trunc
        rewards = np.asarray(rewards, dtype=float)
        rets.append(rewards[:H].sum())
        G = discounted_returns(rewards, cfg.gamma)
        n = min(H, len(rewards))
        qs.append(agent.q_values(np.asarray(states[:n])))
        gs.append(G[:n])
    env.close()
    q = np.concatenate(qs)
    g = np.concatenate(gs)
    return {"return": float(np.mean(rets)), "q_est": float(q.mean()), "g_true": float(g.mean())}


H_OF = {"Pendulum-v1": 200, "LaneKeep": 200}


# ---------------------------------------------------------------------------
# 训练
# ---------------------------------------------------------------------------
# snippet-begin: train
def train(cfg: TD3Config, seed: int, keep_actor: bool = True) -> Dict[str, np.ndarray]:
    set_global_seed(seed)
    rng = make_rng(seed)
    env, obs_dim, act_dim, max_action, _ = make_env(cfg.env_id)
    agent = Agent(obs_dim, act_dim, max_action, cfg)
    buf = ReplayBuffer(cfg.buffer_size, obs_dim, act_dim)

    obs, _ = env.reset(seed=seed)
    ep_ret, ep_returns, ep_ends = 0.0, [], []
    log = {"step": [], "return": [], "q_est": [], "g_true": [], "critic_loss": [], "q_train": []}
    closs, qtrain = [], []
    t0 = time.time()
    for t in range(1, cfg.total_steps + 1):
        # 行为策略 = 确定性策略 + 高斯探索噪声（前 start_steps 步纯随机）
        if t <= cfg.start_steps:
            a = rng.uniform(-max_action, max_action, size=act_dim)
        else:
            a = agent.act(obs) + rng.normal(0.0, cfg.expl_noise * max_action, size=act_dim)
            a = np.clip(a, -max_action, max_action)
        obs2, r, term, trunc, _ = env.step(a)
        r_train = r + (rng.normal(0.0, cfg.reward_noise) if cfg.reward_noise > 0 else 0.0)
        buf.add(obs, a, r_train, obs2, term)          # 只有"终止"才截断 bootstrap，时间到的截断不算
        obs = obs2
        ep_ret += r
        if term or trunc:
            ep_returns.append(ep_ret)
            ep_ends.append(t)
            ep_ret = 0.0
            obs, _ = env.reset()

        if t > cfg.start_steps:                 # 每个环境步做一次梯度更新
            info = agent.update(buf.sample(cfg.batch_size, rng))
            closs.append(info["critic_loss"])
            qtrain.append(info["q_mean"])

        if t % cfg.eval_every == 0:
            ev = evaluate(agent, cfg, seed=10_000 + 7 * seed)
            log["step"].append(t)
            for k in ("return", "q_est", "g_true"):
                log[k].append(ev[k])
            log["critic_loss"].append(float(np.mean(closs)) if closs else np.nan)
            log["q_train"].append(float(np.mean(qtrain)) if qtrain else np.nan)
            closs, qtrain = [], []
    env.close()
    out = {k: np.asarray(v, dtype=float) for k, v in log.items()}
    out["ep_returns"] = np.asarray(ep_returns, dtype=float)
    out["ep_ends"] = np.asarray(ep_ends, dtype=int)
    out["seconds"] = time.time() - t0
    if keep_actor:
        out["actor"] = agent.actor_state()
    return out
# snippet-end: train


def with_tricks(base: TD3Config, twin: bool, delay: bool, smooth: bool) -> TD3Config:
    """从 base 出发打开/关闭三个技巧（消融用）。"""
    return replace(base, twin=bool(twin), policy_delay=2 if delay else 1, smooth=bool(smooth))
