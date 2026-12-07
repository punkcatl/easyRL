"""第 11 课：Actor-Critic 与 GAE。

本文件分三部分：
1. 优势估计（纯 numpy）：TD 误差、n 步优势、GAE(λ)；
2. 一个能精确求解的小 MDP（"单车道路段"），用来精确测量各种优势估计的偏差与方差；
3. 深度 RL（PyTorch，CPU）：同步多环境 VecEnv、Actor-Critic 网络、A2C 训练、作对比的 REINFORCE。

约定（与页面公式一致）：
- terminated（真终止，例如杆倒了）后不再自举：V(s_{t+1}) 记为 0；
- truncated（时间到了被截断）不是终止：仍用 V(真实的最后一个观测) 自举；
- 两者都会切断 GAE 的递推（下一步属于新的 episode）。
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

from rlcourse.common import make_rng, set_global_seed


# =============================================================================
# 1. 优势估计
# =============================================================================
# snippet-begin: gae
def compute_gae(rewards, values, next_values, terminated, ends, gamma: float, lam: float):
    """GAE(λ) 优势。所有输入形状 (T,) 或 (T, N)（T 个时间步，N 个并行环境）。

    rewards[t]     = r_{t+1}
    values[t]      = V(s_t)
    next_values[t] = V(s_{t+1})（截断时是真实最后观测的价值）
    terminated[t]  = s_{t+1} 是终止状态（不自举）
    ends[t]        = 这一步之后 episode 结束（终止或截断，切断递推）
    返回 (advantages, returns)，returns = advantages + values 是评论家的回归目标（λ-回报）。
    """
    r = np.asarray(rewards, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    nv = np.asarray(next_values, dtype=np.float64)
    not_term = 1.0 - np.asarray(terminated, dtype=np.float64)
    not_end = 1.0 - np.asarray(ends, dtype=np.float64)

    delta = r + gamma * not_term * nv - v              # 式 (5)：TD 误差 δ_t
    adv = np.zeros_like(delta)
    running = np.zeros_like(delta[0])
    for t in reversed(range(len(delta))):              # 式 (9)：A_t = δ_t + γλ A_{t+1}
        running = delta[t] + gamma * lam * not_end[t] * running
        adv[t] = running
    return adv, adv + v
# snippet-end: gae


def td_errors(rewards, values, next_values, terminated, gamma: float):
    r = np.asarray(rewards, dtype=np.float64)
    return r + gamma * (1.0 - np.asarray(terminated, dtype=np.float64)) * np.asarray(next_values) - np.asarray(values)


def nstep_advantage(rewards, values, next_values, terminated, ends, gamma: float, n: int):
    """n 步优势 A_t^(n) = r_{t+1} + … + γ^{n-1} r_{t+n} + γ^n V(s_{t+n}) − V(s_t)。

    rollout 末尾不够 n 步时用能用到的最后一步自举（与 A2C 的做法一致）；episode 结束则在结束处截止。
    只用于检验与教学，写成直接求和（O(T·n)）。输入形状 (T,)。
    """
    r = np.asarray(rewards, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    nv = np.asarray(next_values, dtype=np.float64)
    term = np.asarray(terminated, dtype=bool)
    end = np.asarray(ends, dtype=bool)
    T = len(r)
    out = np.zeros(T)
    for t in range(T):
        g, disc = 0.0, 1.0
        k = t
        while True:
            g += disc * r[k]
            disc *= gamma
            if term[k]:
                break
            if end[k] or k == t + n - 1 or k == T - 1:
                g += disc * nv[k]
                break
            k += 1
        out[t] = g - v[t]
    return out


def gae_weights(lam: float, n_max: int):
    """GAE 对 n 步优势的权重 (1-λ)λ^{n-1}，n = 1..n_max；最后一项把剩余的尾巴 λ^{n_max-1} 全部给 n_max。"""
    n = np.arange(1, n_max + 1)
    w = (1.0 - lam) * lam ** (n - 1)
    w[-1] = lam ** (n_max - 1)
    return w


# =============================================================================
# 2. 可精确求解的小 MDP：单车道路段
# =============================================================================
class RoadChain:
    """一维路段：位置 0..n-1，到达位置 n（路口）终止。

    动作 0 = 后退一格、1 = 前进一格；以概率 slip 动作反向（路面打滑 / 被迫让行）。位置 0 后退时原地不动。
    每步奖励 −1（耗时），再叠加均值 0、标准差 reward_std 的噪声（路况的随机性）。
    策略固定：每个位置前进的概率 p_forward。
    """

    def __init__(self, n: int = 8, slip: float = 0.1, p_forward: float = 0.7, reward_std: float = 1.0):
        self.n, self.slip, self.p_forward, self.reward_std = n, slip, p_forward, reward_std
        # P[a, s, s'] 在 n+1 个状态上（第 n 个是终止）
        P = np.zeros((2, n + 1, n + 1))
        for s in range(n):
            for a in range(2):
                for move, p in ((1 if a == 1 else -1, 1 - slip), (-1 if a == 1 else 1, slip)):
                    s2 = min(max(s + move, 0), n)
                    P[a, s, s2] += p
        P[:, n, n] = 1.0
        self.P = P
        self.pi = np.array([1 - p_forward, p_forward])

    def exact(self, gamma: float):
        """精确的 V^π(s) 与 Q^π(s,a)（终止状态价值 0）。"""
        n = self.n
        P_pi = self.pi[0] * self.P[0, :n, :n] + self.pi[1] * self.P[1, :n, :n]
        V = np.linalg.solve(np.eye(n) - gamma * P_pi, -np.ones(n))
        Vfull = np.append(V, 0.0)
        Q = np.stack([-1.0 + gamma * self.P[a, :n] @ Vfull for a in range(2)], axis=1)
        return V, Q

    def sample(self, s0: int, a0: int, M: int, H: int, rng):
        """从 (s0, a0) 出发、之后按 π 走，采样 M 条长 H 的轨迹。

        返回 states (M, H+1)（终止后停在 n）、rewards (M, H)（终止后为 0）、alive (M, H)（第 k 步是否还在路上）。
        """
        n = self.n
        states = np.empty((M, H + 1), dtype=np.int64)
        rewards = np.zeros((M, H))
        alive = np.zeros((M, H), dtype=bool)
        s = np.full(M, s0)
        states[:, 0] = s
        for k in range(H):
            live = s < n
            a = np.full(M, a0) if k == 0 else (rng.random(M) < self.p_forward).astype(np.int64)
            fwd = np.where(a == 1, 1, -1)
            move = np.where(rng.random(M) < self.slip, -fwd, fwd)
            s2 = np.clip(s + move, 0, n)
            s2 = np.where(live, s2, s)
            rewards[:, k] = np.where(live, -1.0 + self.reward_std * rng.standard_normal(M), 0.0)
            alive[:, k] = live
            s = s2
            states[:, k + 1] = s
        return states, rewards, alive


def critic_with_error(V, kappa: float, seed: int = 0):
    """人为做一个"不准"的评论家：V̂(s) = V(s) + κ · mean|V| · z_s，z_s 是固定的标准正态。"""
    z = make_rng(seed).standard_normal(len(V))
    return V + kappa * np.mean(np.abs(V)) * z


def expected_deltas(chain: RoadChain, gamma: float, Vh_states, s0: int, a0: int, H: int):
    """精确的 E[δ_k]，k = 0..H-1：从 (s0, a0) 出发、之后按 π 走（用状态分布递推，不采样）。"""
    n = chain.n
    Vh = np.append(np.asarray(Vh_states, dtype=float)[:n], 0.0)
    P_pi = chain.pi[0] * chain.P[0] + chain.pi[1] * chain.P[1]
    mean_delta = -1.0 + gamma * P_pi @ Vh - Vh          # 每个状态的期望 TD 误差（按 π 选动作）
    mean_delta[n] = 0.0                                 # 终止后不再有 TD 误差
    out = np.zeros(H)
    out[0] = -1.0 + gamma * chain.P[a0, s0] @ Vh - Vh[s0]   # 第 0 步动作固定为 a0
    d = chain.P[a0, s0].copy()
    for k in range(1, H):
        out[k] = d @ mean_delta
        d = d @ P_pi
    return out


def advantage_stats(chain: RoadChain, gamma: float, kappa: float, lams: Sequence[float],
                    nsteps: Sequence[int] = (1, 2, 4, 8, 16), M: int = 2000, H: int = 200,
                    seed: int = 0, critic_seed: int = 11) -> Dict[str, np.ndarray]:
    """在 RoadChain 的每个 (s, a) 起点上测 GAE(λ) 与 n 步优势的偏差² 和方差，再对起点取平均。

    估计目标是 Q(s,a) − V̂(s)：基线 V̂(s) 不改变策略梯度的期望（见原理第 1 步），
    所以一个"好"的优势估计只需要把 Q(s,a) 估准。λ = 1 时估计量 = 折扣回报 − V̂(s)，无偏。
    偏差用状态分布递推精确计算（expected_deltas），方差用 M 条采样轨迹估计。
    """
    V, Q = chain.exact(gamma)
    Vh = np.append(critic_with_error(V, kappa, critic_seed), 0.0)   # 终止状态价值 0（已知）
    rng = make_rng(seed)
    lams = np.asarray(lams, dtype=float)
    k = np.arange(H)
    W_gae = (gamma * lams[None, :]) ** k[:, None]                    # (H, L)：δ_k 的权重 (γλ)^k
    disc = gamma ** k
    out = {"bias2": np.zeros(len(lams)), "var": np.zeros(len(lams)),
           "bias2_n": np.zeros(len(nsteps)), "var_n": np.zeros(len(nsteps))}
    n_pairs = 0
    for s0 in range(chain.n):
        for a0 in range(2):
            target = Q[s0, a0] - Vh[s0]
            # 精确偏差：E[估计量] = Σ_k 权重_k · E[δ_k]
            md = expected_deltas(chain, gamma, Vh, s0, a0, H)
            out["bias2"] += (md @ W_gae - target) ** 2
            for j, nn_ in enumerate(nsteps):
                out["bias2_n"][j] += (md[:nn_] @ disc[:nn_] - target) ** 2
            # 采样方差
            states, rewards, alive = chain.sample(s0, a0, M, H, rng)
            delta = np.where(alive, rewards + gamma * Vh[states[:, 1:]] - Vh[states[:, :-1]], 0.0)
            out["var"] += (delta @ W_gae).var(0)
            # n 步优势 = 前 n 个 δ 的 γ^k 加权和（与 GAE 同一批样本）
            for j, nn_ in enumerate(nsteps):
                out["var_n"][j] += (delta[:, :nn_] @ disc[:nn_]).var()
            n_pairs += 1
    for key in out:
        out[key] /= n_pairs
    out["mse"] = out["bias2"] + out["var"]
    out["mse_n"] = out["bias2_n"] + out["var_n"]
    return out


def sampled_gae(chain: RoadChain, gamma: float, Vh_states, s0: int, a0: int, lam: float,
                M: int, H: int, seed: int):
    """采样 M 条轨迹，返回每条轨迹在 (s0, a0) 处的 GAE(λ) 估计值 (M,)。用于无偏性的统计检验。"""
    Vh = np.append(np.asarray(Vh_states, dtype=float), 0.0)
    states, rewards, alive = chain.sample(s0, a0, M, H, make_rng(seed))
    delta = np.where(alive, rewards + gamma * Vh[states[:, 1:]] - Vh[states[:, :-1]], 0.0)
    return delta @ ((gamma * lam) ** np.arange(H))


def exact_gae_bias(chain: RoadChain, gamma: float, Vh_states, s0: int, a0: int, lam: float, H: int = 400):
    """GAE(λ) 估计量在 (s0, a0) 处的精确期望减目标 Q(s0,a0) − V̂(s0)。用于测试。"""
    _, Q = chain.exact(gamma)
    md = expected_deltas(chain, gamma, Vh_states, s0, a0, H)
    return md @ ((gamma * lam) ** np.arange(H)) - (Q[s0, a0] - np.asarray(Vh_states, dtype=float)[s0])


# =============================================================================
# 3. 深度 RL：VecEnv、网络、A2C、REINFORCE
# =============================================================================
def make_env(env_id: str):
    import gymnasium as gym

    if env_id == "LaneChange":
        from rlcourse.envs import LaneChangeEnv
        return LaneChangeEnv()
    return gym.make(env_id)


# snippet-begin: vecenv
class VecEnv:
    """N 个环境同步前进（A2C 的"同步并行"）。episode 结束的环境自动重置。

    step 返回的 next_obs 是"真实的下一观测"（episode 结束时就是最后那个观测，用来自举截断）；
    self.obs 则已经换成新 episode 的初始观测，供下一步选动作。
    """

    def __init__(self, env_id: str, n: int, seed: int):
        self.envs = [make_env(env_id) for _ in range(n)]
        self.obs = np.stack([e.reset(seed=seed + 1000 * i)[0] for i, e in enumerate(self.envs)]).astype(np.float32)
        self.ep_ret = np.zeros(n)
        self.ep_len = np.zeros(n, dtype=np.int64)
        self.finished = []          # (结束时的总环境步数, 回报, 长度)
        self.total_steps = 0

    def step(self, actions):
        n = len(self.envs)
        next_obs = np.empty_like(self.obs)
        rew = np.zeros(n)
        term = np.zeros(n, dtype=bool)
        trunc = np.zeros(n, dtype=bool)
        for i, (e, a) in enumerate(zip(self.envs, actions)):
            o2, r, te, tr, _ = e.step(int(a))
            next_obs[i], rew[i], term[i], trunc[i] = o2, r, te, tr
            self.ep_ret[i] += r
            self.ep_len[i] += 1
            self.total_steps += 1
            if te or tr:
                self.finished.append((self.total_steps, self.ep_ret[i], self.ep_len[i]))
                self.ep_ret[i], self.ep_len[i] = 0.0, 0
                o2 = e.reset()[0]
            self.obs[i] = o2
        return next_obs, rew, term, trunc
# snippet-end: vecenv


def _build_net(obs_dim: int, n_actions: int, hidden: int = 64):
    import torch.nn as nn

    from rlcourse.common.nets import mlp

    class ActorCritic(nn.Module):
        # snippet-begin: net
        def __init__(self):
            super().__init__()
            # 演员 π_θ(a|s)：输出每个动作的 logits；最后一层小增益初始化 → 一开始接近均匀分布
            self.actor = mlp(obs_dim, n_actions, (hidden, hidden), activation=nn.Tanh, out_gain=0.01)
            # 评论家 V_φ(s)：输出一个数
            self.critic = mlp(obs_dim, 1, (hidden, hidden), activation=nn.Tanh, out_gain=1.0)

        def dist(self, obs):
            from torch.distributions import Categorical
            return Categorical(logits=self.actor(obs))

        def value(self, obs):
            return self.critic(obs).squeeze(-1)
        # snippet-end: net

    return ActorCritic()


# snippet-begin: loss
def a2c_loss(net, obs, actions, advantages, returns, vf_coef: float, ent_coef: float):
    """A2C 的总损失 = 演员损失 + vf_coef × 评论家损失 − ent_coef × 熵。返回 (loss, 各项数值)。"""
    dist = net.dist(obs)
    logp = dist.log_prob(actions)
    entropy = dist.entropy().mean()
    v = net.value(obs)
    pg_loss = -(logp * advantages).mean()           # 式 (4)：−E[log π(a|s) · Â]，Â 不求导
    v_loss = 0.5 * ((returns - v) ** 2).mean()      # 式 (6)：评论家回归到 λ-回报
    loss = pg_loss + vf_coef * v_loss - ent_coef * entropy   # 式 (11)：熵正则
    return loss, {"pg": float(pg_loss), "v": float(v_loss), "entropy": float(entropy)}
# snippet-end: loss


def _curve_from_episodes(finished, grid, window: int = 20):
    """把 (结束步数, 回报) 列表换成环境步数网格上的"最近 window 个 episode 平均回报"。"""
    if not finished:
        return np.full(len(grid), np.nan)
    ends = np.array([f[0] for f in finished])
    rets = np.array([f[1] for f in finished], dtype=float)
    c = np.concatenate([[0.0], np.cumsum(rets)])
    out = np.empty(len(grid))
    for j, g in enumerate(grid):
        i = int(np.searchsorted(ends, g, side="right"))  # 前 i 个 episode 已结束
        if i == 0:
            out[j] = rets[0]
        else:
            lo = max(0, i - window)
            out[j] = (c[i] - c[lo]) / (i - lo)
    return out


def evaluate(net, env_id: str, episodes: int, seed: int, greedy: bool = True):
    import torch

    env = make_env(env_id)
    rets = []
    for ep in range(episodes):
        o, _ = env.reset(seed=seed + ep)
        done, R = False, 0.0
        while not done:
            with torch.no_grad():
                d = net.dist(torch.as_tensor(o, dtype=torch.float32)[None])
                a = int(d.probs.argmax(-1)) if greedy else int(d.sample())
            o, r, te, tr, _ = env.step(a)
            R += r
            done = te or tr
        rets.append(R)
    return float(np.mean(rets))


# snippet-begin: a2c
def train_a2c(env_id: str = "CartPole-v1", seed: int = 0, total_steps: int = 100_000,
              n_envs: int = 8, n_steps: int = 16, gamma: float = 0.99, lam: float = 0.95,
              lr: float = 1e-3, vf_coef: float = 0.5, ent_coef: float = 0.01,
              max_grad_norm: float = 0.5, hidden: int = 64, n_points: int = 50,
              eval_episodes: int = 10) -> Dict[str, np.ndarray]:
    import torch

    set_global_seed(seed)
    venv = VecEnv(env_id, n_envs, seed)
    net = _build_net(venv.obs.shape[1], venv.envs[0].action_space.n, hidden)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    T, N = n_steps, n_envs
    log = {"step": [], "entropy": [], "v_loss": [], "expl_var": []}

    while venv.total_steps < total_steps:
        # ① 采样：N 个环境各走 T 步（策略不变）
        obs_buf = np.zeros((T, N, venv.obs.shape[1]), dtype=np.float32)
        next_obs_buf = np.zeros_like(obs_buf)
        act_buf = np.zeros((T, N), dtype=np.int64)
        rew_buf = np.zeros((T, N))
        term_buf = np.zeros((T, N), dtype=bool)
        end_buf = np.zeros((T, N), dtype=bool)
        for t in range(T):
            obs_buf[t] = venv.obs
            with torch.no_grad():
                act_buf[t] = net.dist(torch.as_tensor(venv.obs)).sample().numpy()
            next_obs_buf[t], rew_buf[t], term_buf[t], trunc = venv.step(act_buf[t])
            end_buf[t] = term_buf[t] | trunc
        # ② 评论家给出 V(s_t)、V(s_{t+1})，算 GAE 优势与 λ-回报
        with torch.no_grad():
            values = net.value(torch.as_tensor(obs_buf)).numpy()
            next_values = net.value(torch.as_tensor(next_obs_buf)).numpy()
        end_buf[-1] = True   # rollout 末尾：递推在这里截止，用 next_values 自举
        adv, ret = compute_gae(rew_buf, values, next_values, term_buf, end_buf, gamma, lam)
        # ③ 一次梯度更新（演员 + 评论家 + 熵）
        loss, info = a2c_loss(net, torch.as_tensor(obs_buf.reshape(T * N, -1)),
                              torch.as_tensor(act_buf.reshape(-1)),
                              torch.as_tensor(adv.reshape(-1), dtype=torch.float32),
                              torch.as_tensor(ret.reshape(-1), dtype=torch.float32), vf_coef, ent_coef)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), max_grad_norm)
        opt.step()
        # snippet-end: a2c
        log["step"].append(venv.total_steps)
        log["entropy"].append(info["entropy"])
        log["v_loss"].append(info["v"])
        log["expl_var"].append(1.0 - np.var(ret - values) / (np.var(ret) + 1e-8))

    grid = np.linspace(total_steps / n_points, total_steps, n_points)
    steps = np.asarray(log["step"])
    idx = np.clip(np.searchsorted(steps, grid), 0, len(steps) - 1)
    out = {
        "grid": grid,
        "curve": _curve_from_episodes(venv.finished, grid),
        "entropy": np.asarray(log["entropy"])[idx],
        "expl_var": _smooth_at(np.asarray(log["expl_var"]), idx),
        "n_episodes": len(venv.finished),
        "n_updates": len(steps),
    }
    if eval_episodes:
        out["eval"] = evaluate(net, env_id, eval_episodes, seed=10_000 + seed)
    return out


def _smooth_at(x, idx, w: int = 20):
    c = np.concatenate([[0.0], np.cumsum(x)])
    return np.array([(c[i + 1] - c[max(0, i + 1 - w)]) / (i + 1 - max(0, i + 1 - w)) for i in idx])


# snippet-begin: reinforce
def train_reinforce(env_id: str = "CartPole-v1", seed: int = 0, total_steps: int = 100_000,
                    batch_steps: int = 128, gamma: float = 0.99, lr: float = 1e-3,
                    vf_coef: float = 0.5, ent_coef: float = 0.01, max_grad_norm: float = 0.5,
                    hidden: int = 64, n_points: int = 50, eval_episodes: int = 10):
    """REINFORCE + 学习的基线 V_φ（第 10 课）：等整局结束，用蒙特卡洛回报 G_t − V(s_t) 当优势。

    每次更新用若干整局、合计至少 batch_steps 步的数据（默认 128 = A2C 的 8 环境 × 16 步）。

    与 A2C 共用网络与损失；唯一的区别就是优势怎么估：这里相当于 GAE 取 λ = 1 且不截断 rollout。
    """
    import torch

    set_global_seed(seed)
    env = make_env(env_id)
    net = _build_net(env.observation_space.shape[0], env.action_space.n, hidden)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    finished, total, ep = [], 0, 0
    while total < total_steps:
        O, O2, A, R, TERM, END = [], [], [], [], [], []
        while len(R) < batch_steps:          # 收集整局，直到本批至少 batch_steps 步（与 A2C 每次更新的样本数相同）
            o, _ = env.reset(seed=seed + 7919 * ep)
            ep += 1
            done, ret, length = False, 0.0, 0
            while not done:
                with torch.no_grad():
                    a = int(net.dist(torch.as_tensor(o, dtype=torch.float32)[None]).sample())
                o2, r, te, tr, _ = env.step(a)
                O.append(o)
                O2.append(o2)
                A.append(a)
                R.append(r)
                TERM.append(te)
                END.append(te or tr)
                ret += r
                length += 1
                total += 1
                done = te or tr
                o = o2
            finished.append((total, ret, length))
        obs = torch.as_tensor(np.array(O, dtype=np.float32))
        with torch.no_grad():
            v = net.value(obs).numpy()
        # V(s_{t+1})：同一局内就是下一行的 v；局末终止取 0，截断（时间到）用 V(最后观测) 自举
        nv = np.append(v[1:], 0.0)
        nv[np.array(END)] = 0.0
        cut = np.where(np.array(END) & ~np.array(TERM))[0]
        if len(cut):
            with torch.no_grad():
                nv[cut] = net.value(torch.as_tensor(np.array(O2, dtype=np.float32)[cut])).numpy()
        adv, ret_t = compute_gae(R, v, nv, TERM, END, gamma, lam=1.0)
        loss, _ = a2c_loss(net, obs, torch.as_tensor(A), torch.as_tensor(adv, dtype=torch.float32),
                           torch.as_tensor(ret_t, dtype=torch.float32), vf_coef, ent_coef)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), max_grad_norm)
        opt.step()
    # snippet-end: reinforce
    grid = np.linspace(total_steps / n_points, total_steps, n_points)
    out = {"grid": grid, "curve": _curve_from_episodes(finished, grid), "n_episodes": len(finished)}
    if eval_episodes:
        out["eval"] = evaluate(net, env_id, eval_episodes, seed=10_000 + seed)
    return out
