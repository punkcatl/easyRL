"""08 课：DQN（深度 Q 网络）——经验回放 + 目标网络。

    from rlcourse.algos.dqn import DQNConfig, train_dqn
    log = train_dqn("CartPole-v1", DQNConfig(total_steps=30_000), seed=0)
    log["eval_steps"], log["eval_returns"]          # 贪心策略的评估回报曲线

消融开关（交互页面用）：
    DQNConfig(use_replay=False)   去掉经验回放：每次更新只用"最近 batch_size 条连续样本"（更新频率不变）
    DQNConfig(target_period=0)    去掉目标网络：TD 目标直接用正在训练的网络计算

snippet 标记供页面 pp.CodeFile(..., snippet="...") 截取。09 课可以 import 本模块复用/继承。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, Sequence

import numpy as np
import torch
import torch.nn as nn

from rlcourse.common import exponential_schedule, linear_schedule, make_rng, set_global_seed
from rlcourse.common.nets import hard_update, mlp
from rlcourse.common.replay import ReplayBuffer


# ---------------------------------------------------------------------------
# 超参数
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DQNConfig:
    hidden: Sequence[int] = (128, 128) # Q 网络隐藏层
    lr: float = 5e-4                   # Adam 学习率
    gamma: float = 0.99                # 折扣
    batch_size: int = 128
    buffer_size: int = 50_000          # 回放容量
    learning_starts: int = 1_000       # 前这么多步只收集数据、不更新（动作仍按 ε 日程，此时 ε 接近 1）
    train_freq: int = 4                # 每几个环境步做一次梯度更新
    target_period: int = 100           # 目标网络每隔多少次梯度更新同步一次；0 = 不用目标网络
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 10_000      # ε 从 eps_start 线性降到 eps_end 用的环境步数
    eps_schedule: str = "linear"       # "linear" 或 "exp"（exp 时 eps_decay_steps 作为时间常数）
    loss: str = "mse"                  # "mse" 或 "huber"（κ = huber_kappa）
    huber_kappa: float = 1.0
    grad_clip: float = 10.0            # 梯度范数裁剪；<=0 不裁剪
    reward_scale: float = 1.0          # 存进回放前把奖励乘以这个数（只影响学习，评估回报不缩放）
    use_replay: bool = True
    total_steps: int = 30_000          # 环境步数
    eval_every: int = 1_000
    eval_episodes: int = 5
    env_kwargs: dict = field(default_factory=dict)

    def key(self) -> dict:
        """缓存键用：全部字段。"""
        d = asdict(self)
        d["hidden"] = tuple(d["hidden"])
        return d


# ---------------------------------------------------------------------------
# 环境工厂（用字符串 id，便于缓存与多进程）
# ---------------------------------------------------------------------------
CAR_ACTIONS = (-3.0, -1.0, 0.0, 1.0, 2.0)   # 离散跟车：5 档加速度（m/s²）


def make_env(env_id: str, **kw):
    if env_id == "CarFollowing":
        from rlcourse.envs import CarFollowingEnv
        kw = {"discrete_actions": CAR_ACTIONS, **kw}
        return CarFollowingEnv(**kw)
    import gymnasium as gym
    return gym.make(env_id, **kw)


# ---------------------------------------------------------------------------
# Q 网络与损失
# ---------------------------------------------------------------------------
# snippet-begin: qnet
def make_q_net(obs_dim: int, n_actions: int, hidden=(128, 128)) -> nn.Module:
    """输入状态 s（obs_dim 维），一次输出所有动作的 Q(s, ·)（n_actions 维）。"""
    return mlp(obs_dim, n_actions, hidden=hidden)       # Linear → ReLU → Linear → ReLU → Linear
# snippet-end: qnet


# snippet-begin: huber
def huber(delta: torch.Tensor, kappa: float = 1.0) -> torch.Tensor:
    """Huber 损失（逐元素）：|δ|≤κ 时 ½δ²，否则 κ(|δ| − ½κ)。κ=1 时等于 F.smooth_l1_loss。"""
    abs_d = delta.abs()
    return torch.where(abs_d <= kappa, 0.5 * delta ** 2, kappa * (abs_d - 0.5 * kappa))
# snippet-end: huber


# snippet-begin: td-target
@torch.no_grad()                                           # 目标值不参与求导（半梯度）
def td_targets(target_net: nn.Module, rew: torch.Tensor, next_obs: torch.Tensor,
               done: torch.Tensor, gamma: float) -> torch.Tensor:
    """y = r + γ (1 − done) max_a' Q_target(s', a')。done 只表示"终止"，截断时照样自举。"""
    q_next = target_net(next_obs).max(dim=1).values        # (B,)
    return rew + gamma * (1.0 - done) * q_next
# snippet-end: td-target


# ---------------------------------------------------------------------------
# 智能体
# ---------------------------------------------------------------------------
class DQNAgent:
    def __init__(self, obs_dim: int, n_actions: int, cfg: DQNConfig, rng: np.random.Generator):
        self.cfg, self.rng, self.n_actions = cfg, rng, n_actions
        self.q = make_q_net(obs_dim, n_actions, cfg.hidden)
        self.q_target = make_q_net(obs_dim, n_actions, cfg.hidden)
        hard_update(self.q_target, self.q)                  # 开始时两份参数相同
        self.opt = torch.optim.Adam(self.q.parameters(), lr=cfg.lr)
        self.n_updates = 0

    # snippet-begin: act
    def act(self, obs: np.ndarray, eps: float) -> int:
        """ε-greedy：以概率 ε 随机，否则选 argmax_a Q(s, a)。"""
        if self.rng.random() < eps:
            return int(self.rng.integers(self.n_actions))
        with torch.no_grad():
            q = self.q(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))   # (1, n_actions)
        return int(q.argmax(dim=1).item())
    # snippet-end: act

    def greedy(self, obs: np.ndarray) -> int:
        return self.act(obs, 0.0)

    # snippet-begin: update
    def update(self, batch: Dict[str, np.ndarray]) -> Dict[str, float]:
        """一次梯度更新：拟合 Q(s,a) ≈ y，y 由目标网络（或去掉目标网络时由在线网络）给出。"""
        cfg = self.cfg
        obs = torch.as_tensor(batch["obs"])
        act = torch.as_tensor(batch["act"])
        rew = torch.as_tensor(batch["rew"])
        next_obs = torch.as_tensor(batch["next_obs"])
        done = torch.as_tensor(batch["done"])

        # ① 预测：Q(s, a)。网络输出 (B, n_actions)，gather 按实际动作取出那一列 → (B,)
        q_sa = self.q(obs).gather(1, act.unsqueeze(1)).squeeze(1)
        # ② 目标：y = r + γ(1−done) max Q⁻(s', ·)；target_period=0 时 Q⁻ 就是在线网络本身
        net_for_target = self.q_target if cfg.target_period > 0 else self.q
        y = td_targets(net_for_target, rew, next_obs, done, cfg.gamma)
        # ③ 损失：均方误差 ½δ²（默认）或 Huber，对 batch 取平均
        delta = y - q_sa
        loss = huber(delta, cfg.huber_kappa).mean() if cfg.loss == "huber" else (0.5 * delta ** 2).mean()
        # ④ 反向传播 + 梯度裁剪 + Adam 一步
        self.opt.zero_grad()
        loss.backward()
        if cfg.grad_clip > 0:
            nn.utils.clip_grad_norm_(self.q.parameters(), cfg.grad_clip)
        self.opt.step()
        # ⑤ 每 target_period 次更新，把在线网络参数整体复制给目标网络
        self.n_updates += 1
        if cfg.target_period > 0 and self.n_updates % cfg.target_period == 0:
            hard_update(self.q_target, self.q)
        return {"loss": float(loss.item()), "q": float(q_sa.mean().item())}
    # snippet-end: update


# ---------------------------------------------------------------------------
# 评估与探针
# ---------------------------------------------------------------------------
EVAL_SEED = 10_000


def evaluate(policy: Callable[[np.ndarray], int], env, n_episodes: int, seed0: int = EVAL_SEED) -> float:
    """任意策略（obs -> 动作）的平均回报，固定评估种子 seed0, seed0+1, …（逐个 episode 跑）。"""
    rets = []
    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed0 + i)
        ret, done = 0.0, False
        while not done:
            obs, r, term, trunc, _ = env.step(policy(obs))
            ret += r
            done = term or trunc
        rets.append(ret)
    return float(np.mean(rets))


def evaluate_greedy(q_net: nn.Module, envs: list, seed0: int = EVAL_SEED) -> float:
    """贪心策略 argmax_a Q(s,a) 的平均回报：len(envs) 个 episode 同时跑，一次前向算完所有环境的动作。

    与 evaluate(lambda o: argmax Q, env, n) 结果完全相同（同一组评估种子），只是更快。
    """
    obs = [env.reset(seed=seed0 + i)[0] for i, env in enumerate(envs)]
    rets = np.zeros(len(envs))
    alive = list(range(len(envs)))
    while alive:
        with torch.no_grad():
            acts = q_net(torch.as_tensor(np.stack([obs[i] for i in alive]), dtype=torch.float32)).argmax(1)
        still = []
        for i, a in zip(alive, acts.tolist()):
            obs[i], r, term, trunc, _ = envs[i].step(a)
            rets[i] += r
            if not (term or trunc):
                still.append(i)
        alive = still
    return float(rets.mean())


def probe_states(env_id: str, n: int = 500, seed: int = 12345, **env_kwargs) -> np.ndarray:
    """随机策略收集的一组固定状态，用来跟踪 Q 网络输出的大小（所有 run 共用）。"""
    env = make_env(env_id, **env_kwargs)
    rng = make_rng(seed)
    out = []
    obs, _ = env.reset(seed=seed)
    while len(out) < n:
        out.append(obs)
        obs, _, term, trunc, _ = env.step(int(rng.integers(env.action_space.n)))
        if term or trunc:
            obs, _ = env.reset()
    return np.asarray(out, dtype=np.float32)


def make_eps_fn(cfg: DQNConfig):
    if cfg.eps_schedule == "exp":
        return exponential_schedule(cfg.eps_start, cfg.eps_end, cfg.eps_decay_steps)
    return linear_schedule(cfg.eps_start, cfg.eps_end, cfg.eps_decay_steps)


# ---------------------------------------------------------------------------
# 训练主循环
# ---------------------------------------------------------------------------
def train_dqn(env_id: str, cfg: DQNConfig, seed: int, keep_agent: bool = False) -> dict:
    """在 env_id 上训练 DQN，返回日志（numpy 数组，可 pickle 缓存）。"""
    set_global_seed(seed)                                   # 网络初始化可复现
    rng = make_rng(seed)
    env = make_env(env_id, **cfg.env_kwargs)
    eval_envs = [make_env(env_id, **cfg.env_kwargs) for _ in range(cfg.eval_episodes)]
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n
    agent = DQNAgent(obs_dim, n_actions, cfg, rng)
    probes = torch.as_tensor(probe_states(env_id, **cfg.env_kwargs))
    eps_fn = make_eps_fn(cfg)

    log = {k: [] for k in ("eval_steps", "eval_returns", "q_probe", "loss", "eps")}
    losses = []

    # snippet-begin: train-loop
    cap = cfg.buffer_size if cfg.use_replay else cfg.batch_size
    buf = ReplayBuffer(cap, obs_dim)                        # 去掉回放时：只存最近 batch_size 条
    obs, _ = env.reset(seed=seed)
    ep_ret, ep_rets, ep_ends = 0.0, [], []
    for t in range(1, cfg.total_steps + 1):
        eps = eps_fn(t)
        a = agent.act(obs, eps)                             # ε-greedy 选动作
        next_obs, r, term, trunc, _ = env.step(a)
        buf.add(obs, a, r * cfg.reward_scale, next_obs, term)   # 注意：只把"终止"记为 done
        obs, ep_ret = next_obs, ep_ret + r
        if term or trunc:                                   # 终止或截断都要重置环境
            ep_rets.append(ep_ret)
            ep_ends.append(t)
            obs, _ = env.reset()
            ep_ret = 0.0
        if t >= cfg.learning_starts and t % cfg.train_freq == 0 and len(buf) >= cfg.batch_size:
            if cfg.use_replay:
                batch = buf.sample(cfg.batch_size, rng)     # 从回放里均匀随机抽一个 batch
            else:
                batch = buf.get(np.arange(len(buf)))        # 只用刚刚发生的连续样本
            losses.append(agent.update(batch)["loss"])
        if t % cfg.eval_every == 0:                         # 定期用贪心策略评估（不带探索）
            log["eval_steps"].append(t)
            log["eval_returns"].append(evaluate_greedy(agent.q, eval_envs))
            with torch.no_grad():
                log["q_probe"].append(float(agent.q(probes).max(dim=1).values.mean()))
            log["loss"].append(float(np.mean(losses)) if losses else np.nan)
            log["eps"].append(eps)
            losses = []
    # snippet-end: train-loop
    out = {k: np.asarray(v, dtype=np.int64 if k == "eval_steps" else np.float32) for k, v in log.items()}
    out.update({
        "ep_returns": np.asarray(ep_rets, dtype=np.float32), "ep_ends": np.asarray(ep_ends),
        "n_updates": agent.n_updates, "seed": seed, "env_id": env_id,
    })
    if keep_agent:
        out["agent"] = agent
    return out


# ---------------------------------------------------------------------------
# 跟车：DQN 策略与经典 ACC 的闭环回放
# ---------------------------------------------------------------------------
def acc_policy(obs: np.ndarray, **acc_kw) -> np.ndarray:
    """从归一化观测还原 gap / v_ego / v_lead，调用经典 ACC 线性反馈（连续加速度）。"""
    from rlcourse.envs import acc_baseline
    gap, v_ego, dv = float(obs[0]) * 50.0, float(obs[1]) * 30.0, float(obs[2]) * 10.0
    return np.array([acc_baseline(gap, v_ego, v_ego + dv, **acc_kw)], dtype=np.float32)


def rollout_car(policy: Callable[[np.ndarray], object], env, seed: int) -> Dict[str, np.ndarray]:
    """在跟车环境里闭环跑一个 episode，记录时间、间距、期望间距、速度、加速度、每步奖励。"""
    obs, info = env.reset(seed=seed)
    rec = {k: [] for k in ("t", "gap", "gap_des", "v_ego", "v_lead", "a", "r")}
    collided, done = False, False
    while not done:
        obs, r, term, trunc, info = env.step(policy(obs))
        for k in ("gap", "gap_des", "v_ego", "v_lead"):
            rec[k].append(info[k])
        rec["t"].append(info["t"])
        rec["a"].append(info["a_prev"])
        rec["r"].append(r)
        collided = collided or info.get("collision", False)
        done = term or trunc
    out = {k: np.asarray(v, dtype=np.float32) for k, v in rec.items()}
    out["collision"] = collided
    out["return"] = float(out["r"].sum())
    return out
