"""09 课：DQN 的四个改进（Double / Dueling / PER / n-step）及其任意组合。

本模块自带一个最小的 DQN 训练循环（不依赖 08 课的代码），四个改进都是开关：

    from rlcourse.algos.dqn_ext import DQNConfig, train_dqn
    out = train_dqn(DQNConfig(env_id="CartPole-v1", double=True, dueling=True, per=True, n_step=3), seed=0)
    out["eval_steps"], out["eval_return"], out["q_est"], out["g_true"]

组成部分（页面按 snippet 名引用）：
- SumTree             优先经验回放的数据结构（求和树），O(log N) 按优先级采样
- NStepAccumulator    把连续 n 步的奖励折叠成一条 n 步转移
- NStepReplay         回放缓冲：均匀采样或优先采样（PER），存每条转移自己的折扣 γ^k
- DuelingQNet         Q = V + (A − mean A)
- td_target           普通 DQN 目标 vs Double DQN 目标
- train_dqn           训练循环；同时测"过估计"：贪心策略下 Q(s,a) 的预测值 vs 实际折扣回报
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 求和树（Sum-Tree）
# ---------------------------------------------------------------------------
# snippet-begin: sumtree
class SumTree:
    """完全二叉树：叶子存每条经验的优先级 p_i，每个内部节点存两个孩子之和，根 = Σp_i。

    数组下标：根是 1，节点 k 的孩子是 2k 与 2k+1；叶子占 [C, 2C)，C 取 ≥ capacity 的 2 的幂。
    """

    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self.C = 1 << max(0, int(np.ceil(np.log2(max(1, capacity)))))
        self.depth = int(np.log2(self.C))
        self.tree = np.zeros(2 * self.C, dtype=np.float64)

    @property
    def total(self) -> float:
        return float(self.tree[1])

    def update(self, idx, priority) -> None:
        """把叶子 idx 的优先级改成 priority，再沿路径向上重算各层的和。"""
        node = np.asarray(idx, dtype=np.int64) + self.C
        self.tree[node] = priority
        for _ in range(self.depth):
            node = node // 2
            self.tree[node] = self.tree[2 * node] + self.tree[2 * node + 1]

    def find(self, u) -> np.ndarray:
        """对每个 u ∈ [0, total) 找到叶子 i，使 p_0+…+p_{i-1} ≤ u < p_0+…+p_i。"""
        u = np.array(u, dtype=np.float64, copy=True)
        node = np.ones_like(u, dtype=np.int64)
        for _ in range(self.depth):
            left = self.tree[2 * node]
            go_right = u >= left               # 落在左子树的"和"之外 → 走右边，并减去左边的和
            u -= left * go_right
            node = 2 * node + go_right
        return node - self.C

    def leaves(self, n: int) -> np.ndarray:
        return self.tree[self.C:self.C + n]
# snippet-end: sumtree


# ---------------------------------------------------------------------------
# n 步累加器
# ---------------------------------------------------------------------------
# snippet-begin: nstep
class NStepAccumulator:
    """把 (s_t, a_t, r_t), …, (s_{t+n-1}, a_{t+n-1}, r_{t+n-1}), s_{t+n} 折叠成一条转移：

        (s_t, a_t, R = r_t + γ r_{t+1} + … + γ^{k-1} r_{t+k-1}, s_{t+k}, done, disc = γ^k)

    正常情况下 k = n；回合结束时队列里剩下的不足 n 步，也全部吐出来（k < n）。
    terminated（真终止）时 done=1，目标里不再 bootstrap；truncated（时间到）时 done=0，照常 bootstrap。
    """

    def __init__(self, n: int, gamma: float):
        self.n, self.gamma = int(n), float(gamma)
        self.q: deque = deque()

    def _emit(self, next_obs, done):
        R, g = 0.0, 1.0
        for (_, _, r) in self.q:
            R += g * r
            g *= self.gamma
        s0, a0, _ = self.q[0]
        return (s0, a0, R, next_obs, float(done), g)      # g = γ^k，k = 队列长度

    def push(self, obs, act, rew, next_obs, terminated: bool, truncated: bool):
        """加入一步，返回这一步之后"已经凑齐"的转移列表（可能为空）。"""
        self.q.append((obs, act, rew))
        out = []
        if terminated or truncated:
            while self.q:                                  # 回合结束：剩下的全部吐出
                out.append(self._emit(next_obs, terminated))
                self.q.popleft()
        elif len(self.q) == self.n:
            out.append(self._emit(next_obs, False))
            self.q.popleft()
        return out
# snippet-end: nstep


# ---------------------------------------------------------------------------
# 回放缓冲：均匀 / 优先
# ---------------------------------------------------------------------------
class NStepReplay:
    """环形回放缓冲。per=False 时均匀采样；per=True 时按 p_i^α 比例采样并返回重要性权重。"""

    def __init__(self, capacity: int, obs_dim: int, per: bool = False, alpha: float = 0.6,
                 eps: float = 1e-3):
        self.capacity = int(capacity)
        self.obs = np.zeros((capacity, obs_dim), np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), np.float32)
        self.act = np.zeros(capacity, np.int64)
        self.rew = np.zeros(capacity, np.float32)
        self.done = np.zeros(capacity, np.float32)
        self.disc = np.zeros(capacity, np.float32)
        self.ptr = 0
        self.size = 0
        self.per = per
        self.alpha, self.eps = float(alpha), float(eps)
        self.tree = SumTree(capacity) if per else None
        self.max_p = 1.0                                   # 新经验先给"目前最大"的优先级，保证至少被看一次

    def __len__(self):
        return self.size

    def add(self, obs, act, rew, next_obs, done, disc):
        i = self.ptr
        self.obs[i], self.act[i], self.rew[i] = obs, act, rew
        self.next_obs[i], self.done[i], self.disc[i] = next_obs, done, disc
        if self.per:
            self.tree.update(i, self.max_p ** self.alpha)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    # snippet-begin: per-sample
    def sample(self, B: int, rng: np.random.Generator, beta: float = 0.4):
        if not self.per:
            idx = rng.integers(0, self.size, size=B)
            w = np.ones(B, np.float32)
        else:
            total = self.tree.total
            # 分层采样：把 [0, total) 等分成 B 段，每段里均匀取一个点，再到树里找对应的叶子
            u = (np.arange(B) + rng.random(B)) * (total / B)
            idx = np.minimum(self.tree.find(np.minimum(u, total * (1 - 1e-12))), self.size - 1)
            P = self.tree.leaves(self.size)[idx] / total            # 被抽中的概率 P(i)
            P_min = self.tree.leaves(self.size).min() / total
            w = (self.size * P) ** (-beta)                           # 重要性采样权重 (N·P(i))^-β
            w = (w / (self.size * P_min) ** (-beta)).astype(np.float32)   # 除以最大可能权重 → ≤ 1
        return {"obs": self.obs[idx], "act": self.act[idx], "rew": self.rew[idx],
                "next_obs": self.next_obs[idx], "done": self.done[idx], "disc": self.disc[idx],
                "w": w, "idx": idx}

    def update_priorities(self, idx, td_abs):
        p = np.abs(td_abs) + self.eps                                # p_i = |δ_i| + ε
        self.max_p = max(self.max_p, float(p.max()))
        self.tree.update(idx, p ** self.alpha)
    # snippet-end: per-sample


# ---------------------------------------------------------------------------
# 网络
# ---------------------------------------------------------------------------
# snippet-begin: dueling
class DuelingQNet(nn.Module):
    """共享一层特征，然后分成两个头：V(s) 一个数，A(s,·) 每个动作一个数。"""

    def __init__(self, obs_dim, n_actions, hidden=64):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU())
        self.v = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.a = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_actions))

    def forward(self, x, return_parts=False):
        h = self.trunk(x)
        v, a = self.v(h), self.a(h)
        q = v + a - a.mean(dim=1, keepdim=True)        # 减去平均优势：保证 V、A 可辨识
        return (q, v, a) if return_parts else q
# snippet-end: dueling


def make_qnet(obs_dim: int, n_actions: int, hidden: int = 64, dueling: bool = False):
    """普通 Q 网络：obs → 64 → 64 → |A|；Dueling：obs → 64 → (V 头, A 头)。"""
    if dueling:
        return DuelingQNet(obs_dim, n_actions, hidden)
    return nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, n_actions))


# ---------------------------------------------------------------------------
# TD 目标
# ---------------------------------------------------------------------------
# snippet-begin: target
def td_target(q_online, q_target, batch, double: bool):
    """y = R + disc·(1−done)·Q_target(s', a')，disc = γ^k（n 步时 k = n）。

    普通 DQN：  a' = argmax_a Q_target(s', a)  —— 同一个网络既"选"又"评"，max 带来正偏差
    Double DQN：a' = argmax_a Q_online(s', a)  —— 在线网络选，目标网络评
    """
    with torch.no_grad():
        q_next_tgt = q_target(batch["next_obs"])                     # (B, |A|)
        if double:
            a_star = q_online(batch["next_obs"]).argmax(dim=1, keepdim=True)
        else:
            a_star = q_next_tgt.argmax(dim=1, keepdim=True)
        q_next = q_next_tgt.gather(1, a_star).squeeze(1)
        return batch["rew"] + batch["disc"] * (1.0 - batch["done"]) * q_next
# snippet-end: target


# ---------------------------------------------------------------------------
# 配置与训练
# ---------------------------------------------------------------------------
ENV_DEFAULTS = {
    # 每个环境的默认超参数（小预算：1.2 / 1.5 万环境步，每 2 步更新一次）
    "CartPole-v1": dict(total_steps=12_000, lr=1e-3, target_period=100, train_freq=2,
                        eps_decay_steps=6_000, eps_end=0.05, hidden=128, eval_every=1000),
    "Acrobot-v1": dict(total_steps=15_000, lr=1e-3, target_period=100, train_freq=2,
                       eps_decay_steps=6_000, eps_end=0.05, hidden=128, eval_every=1000),
}


@dataclass
class DQNConfig:
    env_id: str = "CartPole-v1"
    double: bool = False
    dueling: bool = False
    per: bool = False
    n_step: int = 1
    total_steps: int = 30_000
    gamma: float = 0.99
    lr: float = 5e-4
    batch_size: int = 64
    buffer_size: int = 50_000
    learning_starts: int = 1_000
    train_freq: int = 1
    target_period: int = 500
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 10_000
    hidden: int = 64
    per_alpha: float = 0.6
    per_beta0: float = 0.4
    eval_every: int = 1500
    eval_episodes: int = 3
    reward_noise: float = 0.0
    extra: dict = field(default_factory=dict)

    @classmethod
    def for_env(cls, env_id: str, **kw) -> "DQNConfig":
        base = dict(ENV_DEFAULTS.get(env_id, {}))
        base.update(kw)
        return cls(env_id=env_id, **base)

    def key(self) -> dict:
        return asdict(self)


def _discounted_to_go(rewards: np.ndarray, gamma: float) -> np.ndarray:
    G = np.zeros(len(rewards))
    acc = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        acc = rewards[t] + gamma * acc
        G[t] = acc
    return G


# snippet-begin: overest
def evaluate_overestimation(qnet, env_id: str, gamma: float, episodes: int, seed: int,
                            horizon: Optional[int] = None) -> Dict[str, float]:
    """用贪心策略跑几个回合，比较网络的预测 Q(s_t, a_t) 与"实际拿到的"折扣回报 G_t。

    为了让 G_t 不被时间上限截断得太厉害，评估时把回合上限放宽到 2T（T 为环境默认上限），
    只在前 T 步上统计；被截掉的尾巴最多 γ^T·|V| ≈ 0.66（γ=0.99、T=500、|V|≤100）。
    分数 score 只算前 T 步的未折扣回报，与环境默认设定可比。
    """
    import gymnasium as gym

    T = horizon or gym.spec(env_id).max_episode_steps
    env = gym.make(env_id, max_episode_steps=2 * T, disable_env_checker=True)
    scores, qs, gs = [], [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + 1000 + ep)
        rews, qvals, done = [], [], False
        while not done:
            with torch.no_grad():
                q = qnet(torch.as_tensor(obs, dtype=torch.float32)[None])[0]
            a = int(q.argmax())
            qvals.append(float(q[a]))
            obs, r, term, trunc, _ = env.step(a)
            rews.append(r)
            done = term or trunc
        rews = np.asarray(rews, float)
        G = _discounted_to_go(rews, gamma)
        k = min(T, len(rews))
        scores.append(rews[:k].sum())
        qs.append(np.mean(qvals[:k]))
        gs.append(np.mean(G[:k]))
    env.close()
    return {"score": float(np.mean(scores)), "q_est": float(np.mean(qs)), "g_true": float(np.mean(gs))}
# snippet-end: overest


def train_dqn(cfg: DQNConfig, seed: int = 0) -> Dict[str, np.ndarray]:
    """训练一次，返回评估曲线与过估计测量（都按环境步数对齐）。"""
    import gymnasium as gym

    from rlcourse.common import set_global_seed
    from rlcourse.common.nets import hard_update

    set_global_seed(seed)
    rng = np.random.default_rng(seed)
    env = gym.make(cfg.env_id, disable_env_checker=True)
    obs_dim = env.observation_space.shape[0]
    n_act = env.action_space.n
    q = make_qnet(obs_dim, n_act, cfg.hidden, cfg.dueling)
    q_tgt = make_qnet(obs_dim, n_act, cfg.hidden, cfg.dueling)
    hard_update(q_tgt, q)
    opt = torch.optim.Adam(q.parameters(), lr=cfg.lr, foreach=True)
    buf = NStepReplay(cfg.buffer_size, obs_dim, per=cfg.per, alpha=cfg.per_alpha)
    acc = NStepAccumulator(cfg.n_step, cfg.gamma)

    log = {k: [] for k in ("eval_steps", "eval_return", "q_est", "g_true",
                           "ep_steps", "ep_return", "train_q", "loss")}
    obs, _ = env.reset(seed=seed)
    ep_ret, loss_acc, q_acc, n_upd = 0.0, 0.0, 0.0, 0

    def do_eval(t):
        ev = evaluate_overestimation(q, cfg.env_id, cfg.gamma, cfg.eval_episodes, seed)
        log["eval_steps"].append(t)
        log["eval_return"].append(ev["score"])
        log["q_est"].append(ev["q_est"])
        log["g_true"].append(ev["g_true"])

    do_eval(0)
    # snippet-begin: train-loop
    for t in range(1, cfg.total_steps + 1):
        eps = max(cfg.eps_end, cfg.eps_start - (cfg.eps_start - cfg.eps_end) * t / cfg.eps_decay_steps)
        if rng.random() < eps:
            a = int(rng.integers(n_act))
        else:
            with torch.no_grad():
                a = int(q(torch.as_tensor(obs, dtype=torch.float32)[None]).argmax())
        obs2, r, term, trunc, _ = env.step(a)
        ep_ret += r
        if cfg.reward_noise > 0:                                 # 可选：训练奖励加零均值噪声（期望不变）
            r = r + cfg.reward_noise * rng.standard_normal()
        for tr in acc.push(obs, a, r, obs2, term, trunc):          # n 步：可能一次吐出 0~n 条
            buf.add(*tr)
        obs = obs2
        if term or trunc:
            log["ep_steps"].append(t)
            log["ep_return"].append(ep_ret)
            obs, _ = env.reset()
            ep_ret = 0.0

        if t >= cfg.learning_starts and t % cfg.train_freq == 0:
            beta = cfg.per_beta0 + (1.0 - cfg.per_beta0) * t / cfg.total_steps   # β 线性退火到 1
            b = buf.sample(cfg.batch_size, rng, beta)
            bt = {k: torch.as_tensor(v) for k, v in b.items() if k != "idx"}
            y = td_target(q, q_tgt, bt, cfg.double)
            q_sa = q(bt["obs"]).gather(1, bt["act"][:, None]).squeeze(1)
            td = y - q_sa
            loss = (bt["w"] * F.smooth_l1_loss(q_sa, y, reduction="none")).mean()  # IS 权重乘在每个样本的损失上
            opt.zero_grad()
            loss.backward()
            opt.step()
            if cfg.per:
                buf.update_priorities(b["idx"], td.detach().abs().numpy())
            loss_acc += float(loss)
            q_acc += float(q_sa.mean())
            n_upd += 1
        if t % cfg.target_period == 0:
            hard_update(q_tgt, q)
    # snippet-end: train-loop
        if t % cfg.eval_every == 0:
            do_eval(t)
            log["train_q"].append(q_acc / max(1, n_upd))
            log["loss"].append(loss_acc / max(1, n_upd))
            loss_acc, q_acc, n_upd = 0.0, 0.0, 0
    env.close()
    out = {k: np.asarray(v, dtype=float) for k, v in log.items()}
    out["model"] = {k: v.detach().numpy().copy() for k, v in q.state_dict().items()}
    return out


def load_model(cfg: DQNConfig, state: dict, obs_dim: int, n_actions: int):
    """把 train_dqn 返回的 out["model"]（numpy）装回网络。"""
    net = make_qnet(obs_dim, n_actions, cfg.hidden, cfg.dueling)
    net.load_state_dict({k: torch.as_tensor(v) for k, v in state.items()})
    return net


# ---------------------------------------------------------------------------
# 页面用：组合名
# ---------------------------------------------------------------------------
def combo_name(double: bool, dueling: bool, per: bool, n_step: int) -> str:
    parts = [n for n, on in (("Double", double), ("Dueling", dueling), ("PER", per)) if on]
    if n_step > 1:
        parts.append(f"{n_step}-step")
    return "DQN" if not parts else "+".join(parts)
