"""第 12 课：PPO（近端策略优化，Proximal Policy Optimization）。

本文件分四部分：
1. 核心公式（numpy / torch）：裁剪目标 L^CLIP、PPO 总损失（含价值裁剪）、GAE、KL 估计；
2. 一维"转角"小实验（纯 numpy）：用旧数据估计新策略好坏时，离旧策略越远越不可信——信赖域的直觉；
3. 网络：高斯策略（状态无关的 log σ）+ 独立的价值网络，正交初始化；
4. 训练：向量化车道保持环境上的完整 PPO（rollout → GAE → 多轮小批量更新），并记录 KL、裁剪比例等监控量。

符号与页面一致：比值 ρ_t(θ) = π_θ(a_t|s_t) / π_θold(a_t|s_t)，优势 Â_t，裁剪系数 ε。
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, asdict
from typing import Dict, Optional

import numpy as np

from rlcourse.algos.ppo_lane_keeping import (OBS_DIM, LaneKeepingParams, LaneKeepingVec, eval_roads,
                                             rollout)


# =============================================================================
# 1. 核心公式
# =============================================================================
# snippet-begin: clip-objective
def clip_objective(ratio, adv, eps: float):
    """逐样本的 PPO-Clip 替代目标：min(ρ Â, clip(ρ, 1-ε, 1+ε) Â)。ε = inf 表示不裁剪。"""
    ratio = np.asarray(ratio, dtype=float)
    adv = np.asarray(adv, dtype=float)
    clipped = np.clip(ratio, 1.0 - eps, 1.0 + eps)
    return np.minimum(ratio * adv, clipped * adv)
# snippet-end: clip-objective


def clip_objective_grad(ratio, adv, eps: float):
    """L^CLIP 对 ρ 的导数（几乎处处）：未被裁剪时为 Â，被裁剪（取到常数那一支）时为 0。"""
    ratio = np.asarray(ratio, dtype=float)
    adv = np.asarray(adv, dtype=float)
    unclipped_wins = ratio * adv <= np.clip(ratio, 1 - eps, 1 + eps) * adv
    inside = (ratio >= 1 - eps) & (ratio <= 1 + eps)
    return np.where(unclipped_wins | inside, adv, 0.0)


# snippet-begin: gae
def compute_gae(rewards, values, next_values, terminated, ends, gamma: float, lam: float):
    """GAE(λ)（第 11 课）。输入形状 (T, N)：T 步 × N 个并行环境。

    next_values[t] = V(s_{t+1})；截断时是旧 episode 最后观测的价值；terminated 时不自举。
    ends[t] = 这一步后 episode 结束（终止或截断），切断递推。返回 (advantages, returns)。
    """
    not_term = 1.0 - np.asarray(terminated, dtype=np.float64)
    not_end = 1.0 - np.asarray(ends, dtype=np.float64)
    delta = rewards + gamma * not_term * next_values - values        # TD 误差 δ_t
    adv = np.zeros_like(delta)
    running = np.zeros_like(delta[0])
    for t in reversed(range(len(delta))):                            # A_t = δ_t + γλ A_{t+1}
        running = delta[t] + gamma * lam * not_end[t] * running
        adv[t] = running
    return adv, adv + values
# snippet-end: gae


def approx_kl_k3(logratio):
    """KL(π_old ‖ π_new) 的无偏低方差估计（Schulman 的 k3）：E_old[(ρ − 1) − log ρ]，样本来自旧策略。"""
    lr = np.asarray(logratio, dtype=float)
    return float(np.mean(np.expm1(lr) - lr))


def gaussian_kl(mu0, std0, mu1, std1):
    """一维高斯 KL(N(mu0,std0²) ‖ N(mu1,std1²)) 的解析式（逐元素）。"""
    return np.log(std1 / std0) + (std0 ** 2 + (mu0 - mu1) ** 2) / (2 * std1 ** 2) - 0.5


# snippet-begin: ppo-loss
def ppo_loss(new_logp, old_logp, adv, new_v, old_v, returns, clip_eps: float,
             clip_vloss: Optional[float] = None, vf_coef: float = 0.5, entropy=None, ent_coef: float = 0.0):
    """PPO 的小批量损失（torch 张量）。返回 (loss, 监控量 dict)。

    策略：  L^CLIP = mean(min(ρ Â, clip(ρ, 1-ε, 1+ε) Â))，要最大化，所以损失取负号；
    价值：  (V - R)²；clip_vloss 不为 None 时用"价值裁剪"：max((V-R)², (V_old + clip(V-V_old, ±c) - R)²)；
    熵：    -ent_coef · H（鼓励探索，本课默认 0）。
    """
    import torch

    logratio = new_logp - old_logp
    ratio = torch.exp(logratio)                                       # ρ = π_θ / π_θold
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    pg_loss = -torch.min(surr1, surr2).mean()

    if clip_vloss is None:
        v_loss = 0.5 * ((new_v - returns) ** 2).mean()
    else:
        v_clipped = old_v + torch.clamp(new_v - old_v, -clip_vloss, clip_vloss)
        v_loss = 0.5 * torch.max((new_v - returns) ** 2, (v_clipped - returns) ** 2).mean()

    loss = pg_loss + vf_coef * v_loss
    if entropy is not None and ent_coef:
        loss = loss - ent_coef * entropy.mean()
    with torch.no_grad():
        info = {
            "pg_loss": float(pg_loss),
            "v_loss": float(v_loss),
            "approx_kl": float(((ratio - 1) - logratio).mean()),     # k3 估计
            "clipfrac": float(((ratio - 1.0).abs() > clip_eps).float().mean()),
        }
    return loss, info
# snippet-end: ppo-loss


# =============================================================================
# 2. 一维"转角"小实验：旧数据能可靠地评估多远的新策略？
# =============================================================================
TOY_A_STAR = 1.0        # 最好的转角（归一化）
TOY_WIDTH = 0.4         # 奖励峰的宽度
TOY_SIGMA = 0.5         # 策略标准差（固定）


def toy_reward(a):
    """一步决策的奖励：转角越接近 a* = 1 越好（高斯形状的峰，最大 1）。"""
    return np.exp(-(np.asarray(a) - TOY_A_STAR) ** 2 / (2 * TOY_WIDTH ** 2))


def toy_true_J(mu, sigma: float = TOY_SIGMA):
    """策略 N(mu, σ²) 的真实期望奖励（高斯卷积的闭式解）。"""
    s2 = TOY_WIDTH ** 2 + sigma ** 2
    return TOY_WIDTH / np.sqrt(s2) * np.exp(-(np.asarray(mu) - TOY_A_STAR) ** 2 / (2 * s2))


def toy_surrogates(mu_grid, mu_old: float, n_samples: int, eps: float, n_sets: int, seed: int,
                   sigma: float = TOY_SIGMA) -> Dict[str, np.ndarray]:
    """用旧策略 N(mu_old, σ²) 的 n_samples 个样本，估计"换成 N(mu, σ²) 能提高多少"。

    返回 (n_sets, len(mu_grid)) 的三种估计（每一行是一组独立样本）：
      true: J(mu) − J(mu_old)（真值，每行相同）
      is:   重要性采样替代目标 mean(ρ Â)            —— 期望等于真值，但离 mu_old 越远方差越大
      clip: 裁剪替代目标 mean(min(ρ Â, clip(ρ) Â))   —— 偏保守，离远了就不再变大
    以及 KL(旧‖新) = (mu − mu_old)² / (2σ²)。Â = r − mean(r)（用样本均值作基线）。
    """
    rng = np.random.default_rng(seed)
    mu_grid = np.asarray(mu_grid, dtype=float)
    out = {"is": np.zeros((n_sets, len(mu_grid))), "clip": np.zeros((n_sets, len(mu_grid)))}
    for k in range(n_sets):
        a = rng.normal(mu_old, sigma, n_samples)
        r = toy_reward(a)
        adv = r - r.mean()
        # log ρ = log N(a; mu, σ) − log N(a; mu_old, σ)
        logratio = (-(a[None, :] - mu_grid[:, None]) ** 2 + (a[None, :] - mu_old) ** 2) / (2 * sigma ** 2)
        ratio = np.exp(logratio)
        out["is"][k] = (ratio * adv[None, :]).mean(axis=1)
        out["clip"][k] = clip_objective(ratio, adv[None, :], eps).mean(axis=1)
    out["true"] = np.tile(toy_true_J(mu_grid, sigma) - toy_true_J(mu_old, sigma), (n_sets, 1))
    out["kl"] = (mu_grid - mu_old) ** 2 / (2 * sigma ** 2)
    return out


def toy_climb(n_samples: int, eps: float, steps: int = 300, lr: float = 0.02, seed: int = 0,
              sigma_old: float = TOY_SIGMA) -> Dict[str, np.ndarray]:
    """在同一批旧数据上，用 Adam 对 (μ, log σ) 反复做梯度上升（相当于 PPO 的"多轮更新"推到极端）。

    目标：裁剪替代目标 mean(min(ρÂ, clip(ρ, 1±ε)Â))，ε = inf 即普通重要性采样目标。
    返回逐步的 surrogate（替代目标值）、true（真实提升 J(μ,σ) − J(μ_old,σ_old)）、kl、mu、sigma。
    """
    import torch

    rng = np.random.default_rng(seed)
    a_np = rng.normal(0.0, sigma_old, n_samples)
    r = toy_reward(a_np)
    a = torch.as_tensor(a_np)
    adv = torch.as_tensor(r - r.mean())
    old_logp = torch.distributions.Normal(0.0, sigma_old).log_prob(a)
    mu = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    log_std = torch.full((1,), math.log(sigma_old), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([mu, log_std], lr=lr)
    hist = {k: np.zeros(steps + 1) for k in ("surrogate", "true", "kl", "mu", "sigma")}
    j_old = toy_true_J(0.0, sigma_old)
    for k in range(steps + 1):
        ratio = torch.exp(torch.distributions.Normal(mu, log_std.exp()).log_prob(a) - old_logp)
        obj = torch.min(ratio * adv, torch.clamp(ratio, 1 - eps, 1 + eps) * adv).mean()
        m, sd = float(mu), float(log_std.exp())
        hist["surrogate"][k] = float(obj)
        hist["true"][k] = toy_true_J(m, sd) - j_old
        hist["kl"][k] = gaussian_kl(0.0, sigma_old, m, sd)
        hist["mu"][k], hist["sigma"][k] = m, sd
        if k < steps:
            opt.zero_grad()
            (-obj).backward()
            opt.step()
    return hist


# =============================================================================
# 3. 网络
# =============================================================================
# snippet-begin: net
def _layer(in_dim, out_dim, gain):
    import torch.nn as nn

    layer = nn.Linear(in_dim, out_dim)
    nn.init.orthogonal_(layer.weight, gain)      # 正交初始化（"37 个细节"之一）
    nn.init.zeros_(layer.bias)
    return layer


def make_actor_critic(obs_dim: int, act_dim: int, hidden: int = 64, log_std_init: float = -0.5,
                      ortho_init: bool = True):
    """演员：obs → 64 → 64 → μ（tanh 激活）；log σ 是与状态无关的可学习参数。评论家：obs → 64 → 64 → V。"""
    import torch
    import torch.nn as nn

    class ActorCritic(nn.Module):
        def __init__(self):
            super().__init__()
            g = math.sqrt(2) if ortho_init else None

            def lin(i, o, gain):
                return _layer(i, o, gain) if ortho_init else nn.Linear(i, o)

            self.actor = nn.Sequential(lin(obs_dim, hidden, g), nn.Tanh(), lin(hidden, hidden, g), nn.Tanh(),
                                       lin(hidden, act_dim, 0.01))   # 输出层增益 0.01：初始 μ≈0
            self.critic = nn.Sequential(lin(obs_dim, hidden, g), nn.Tanh(), lin(hidden, hidden, g), nn.Tanh(),
                                        lin(hidden, 1, 1.0))
            self.log_std = nn.Parameter(torch.full((act_dim,), float(log_std_init)))

        def dist(self, obs):
            mu = self.actor(obs)
            return torch.distributions.Normal(mu, self.log_std.exp().expand_as(mu))

        def value(self, obs):
            return self.critic(obs).squeeze(-1)

    return ActorCritic()
# snippet-end: net


# =============================================================================
# 4. 训练
# =============================================================================
@dataclass
class PPOConfig:
    total_steps: int = 30_720       # 环境交互总步数（= 30 轮 rollout）
    n_envs: int = 8                 # 并行环境数
    n_steps: int = 128              # 每个环境每轮采集的步数 → 每轮 rollout 8 × 128 = 1024 步
    epochs: int = 10                # 每批数据重复训练的轮数 K
    n_minibatches: int = 4          # 每轮切成几个小批量（1024 / 4 = 256 个样本一批）
    lr: float = 3e-4
    clip_eps: float = 0.2           # 裁剪系数 ε；math.inf = 不裁剪（多轮重要性采样的普通策略梯度）
    gamma: float = 0.99
    lam: float = 0.95
    vf_coef: float = 0.5
    ent_coef: float = 0.0
    max_grad_norm: Optional[float] = 0.5   # 梯度范数裁剪；None = 不裁剪
    norm_adv: bool = True           # 小批量内优势归一化
    clip_vloss: Optional[float] = None     # 价值裁剪范围；None = 不用
    anneal_lr: bool = True          # 学习率线性退火到 0
    target_kl: Optional[float] = None      # KL 超过它就提前结束本轮更新；None = 不用
    hidden: int = 64
    log_std_init: float = -0.5      # 初始 σ ≈ 0.61
    ortho_init: bool = True
    reward_scale: float = 0.1       # 训练时奖励乘这个系数（价值目标落在 0~10 量级）
    logp_on_clipped_action: bool = False   # 故意复现的 bug：用截断到 [-1,1] 后的动作重新算 log π
    bootstrap_trunc: bool = True    # False = 把"到时间截断"当成"终止"（不自举），故意复现的常见 bug
    n_eval: int = 8                 # 每轮更新后在固定的 8 条评估道路上测确定性策略


# snippet-begin: train
def train_ppo(cfg: PPOConfig, seed: int, env_params: Optional[LaneKeepingParams] = None,
              record_traj: bool = True) -> Dict[str, np.ndarray]:
    """在向量化车道保持环境上训练 PPO，返回逐轮（每次 rollout + 更新）的监控曲线。"""
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    p = env_params or LaneKeepingParams()
    env = LaneKeepingVec(cfg.n_envs, seed=seed + 1, params=p)
    roads, ey0, epsi0 = eval_roads(cfg.n_eval, params=p)
    net = make_actor_critic(OBS_DIM, 1, cfg.hidden, cfg.log_std_init, cfg.ortho_init)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, eps=1e-5)

    T, N = cfg.n_steps, cfg.n_envs
    batch = T * N
    mb_size = batch // cfg.n_minibatches
    n_updates = cfg.total_steps // batch

    def greedy(obs):
        with torch.no_grad():
            return net.actor(torch.as_tensor(obs)).squeeze(-1).numpy()

    hist = {k: [] for k in ("steps", "eval_return", "train_return", "kl", "clipfrac", "ratio_dev",
                            "v_loss", "std", "explained_var", "epochs_done")}
    hist["steps"].append(0)
    hist["eval_return"].append(rollout(greedy, roads, ey0, epsi0, p).mean())
    for k in ("train_return", "kl", "clipfrac", "ratio_dev", "v_loss", "explained_var", "epochs_done"):
        hist[k].append(np.nan)
    hist["std"].append(float(net.log_std.exp().mean()))

    obs = env.reset()
    for update in range(n_updates):
        if cfg.anneal_lr:                                        # 学习率线性退火
            opt.param_groups[0]["lr"] = cfg.lr * (1.0 - update / n_updates)

        # ---- 第 1 步：用当前策略 π_θold 采集 T×N 步数据 ----
        buf_obs = np.zeros((T, N, OBS_DIM), np.float32)
        buf_act = np.zeros((T, N), np.float32)
        buf_logp = np.zeros((T, N), np.float32)
        buf_val = np.zeros((T, N), np.float64)
        buf_rew = np.zeros((T, N), np.float64)
        buf_term = np.zeros((T, N), bool)
        buf_end = np.zeros((T, N), bool)
        buf_trunc_v = np.zeros((T, N), np.float64)
        n_done_before = len(env.completed_returns)
        for t in range(T):
            with torch.no_grad():
                o = torch.as_tensor(obs)
                d = net.dist(o)
                a = d.sample().squeeze(-1)                       # 原始（未截断）动作
                logp = d.log_prob(a.unsqueeze(-1)).squeeze(-1)
                v = net.value(o)
            a_np = a.numpy()
            if cfg.logp_on_clipped_action:                       # bug：存截断后的动作
                a_np = np.clip(a_np, -1.0, 1.0)
            next_obs, r, term, trunc, final_obs = env.step(a_np)  # 环境内部会截断到 [-1, 1]
            buf_obs[t], buf_act[t], buf_logp[t], buf_val[t] = obs, a_np, logp.numpy(), v.numpy()
            buf_rew[t] = r * cfg.reward_scale
            buf_term[t], buf_end[t] = term, term | trunc
            if not cfg.bootstrap_trunc:                          # bug：截断也当终止，V(s_T) 当 0
                buf_term[t] = term | trunc
            if trunc.any():                                      # 截断：用最后观测的价值自举
                with torch.no_grad():
                    buf_trunc_v[t, trunc] = net.value(torch.as_tensor(final_obs[trunc])).numpy()
            obs = next_obs

        # ---- 第 2 步：GAE 计算优势与回报目标 ----
        with torch.no_grad():
            last_v = net.value(torch.as_tensor(obs)).numpy()
        next_v = np.concatenate([buf_val[1:], last_v[None]], axis=0)
        trunc_mask = buf_end & ~buf_term
        next_v = np.where(trunc_mask, buf_trunc_v, next_v)
        adv, ret = compute_gae(buf_rew, buf_val, next_v, buf_term, buf_end, cfg.gamma, cfg.lam)

        b_obs = torch.as_tensor(buf_obs.reshape(batch, OBS_DIM))
        b_act = torch.as_tensor(buf_act.reshape(batch, 1))
        b_logp = torch.as_tensor(buf_logp.reshape(batch))
        b_adv = torch.as_tensor(adv.reshape(batch), dtype=torch.float32)
        b_ret = torch.as_tensor(ret.reshape(batch), dtype=torch.float32)
        b_val = torch.as_tensor(buf_val.reshape(batch), dtype=torch.float32)
        with torch.no_grad():
            d_old = net.dist(b_obs)
            mu_old, std_old = d_old.loc.clone(), d_old.scale.clone()

        # ---- 第 3 步：同一批数据训练 K 轮，每轮打乱后切成小批量 ----
        epochs_done = 0
        v_losses = []
        for epoch in range(cfg.epochs):
            perm = torch.as_tensor(rng.permutation(batch))
            for start in range(0, batch, mb_size):
                idx = perm[start:start + mb_size]
                d = net.dist(b_obs[idx])
                new_logp = d.log_prob(b_act[idx]).squeeze(-1)
                mb_adv = b_adv[idx]
                if cfg.norm_adv:                                 # 优势归一化
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                loss, info = ppo_loss(new_logp, b_logp[idx], mb_adv, net.value(b_obs[idx]), b_val[idx],
                                      b_ret[idx], cfg.clip_eps, cfg.clip_vloss, cfg.vf_coef,
                                      d.entropy().squeeze(-1), cfg.ent_coef)
                opt.zero_grad()
                loss.backward()
                if cfg.max_grad_norm is not None:                # 梯度范数裁剪
                    torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
                opt.step()
                v_losses.append(info["v_loss"])
            epochs_done += 1
            if cfg.target_kl is not None:                        # KL 早停
                with torch.no_grad():
                    lr_ = net.dist(b_obs).log_prob(b_act).squeeze(-1) - b_logp
                if approx_kl_k3(lr_.numpy()) > cfg.target_kl:
                    break

        # ---- 第 4 步：监控——这一轮更新让策略变了多少 ----
        with torch.no_grad():
            d_new = net.dist(b_obs)
            kl = gaussian_kl(mu_old, std_old, d_new.loc, d_new.scale).mean().item()   # 精确 KL(旧‖新)
            ratio = torch.exp(d_new.log_prob(b_act).squeeze(-1) - b_logp)
            eps_ref = cfg.clip_eps if math.isfinite(cfg.clip_eps) else 0.2
            clipfrac = ((ratio - 1).abs() > eps_ref).float().mean().item()
            ratio_dev = (ratio - 1).abs().mean().item()
            y = b_ret.numpy()
            ev = 1.0 - np.var(y - b_val.numpy()) / (np.var(y) + 1e-12)
        new_eps = env.completed_returns[n_done_before:]
        hist["steps"].append((update + 1) * batch)
        hist["eval_return"].append(rollout(greedy, roads, ey0, epsi0, p).mean())
        hist["train_return"].append(np.mean(new_eps) if new_eps else np.nan)
        hist["kl"].append(kl)
        hist["clipfrac"].append(clipfrac)
        hist["ratio_dev"].append(ratio_dev)
        hist["v_loss"].append(float(np.mean(v_losses)))
        hist["std"].append(float(net.log_std.exp().mean()))
        hist["explained_var"].append(ev)
        hist["epochs_done"].append(epochs_done)
# snippet-end: train

    out = {k: np.asarray(v, dtype=float) for k, v in hist.items()}
    if record_traj:
        _, traj = rollout(greedy, roads[:1], ey0[:1], epsi0[:1], p, record=True)
        out["traj"] = {k: v[0].astype(np.float32) for k, v in traj.items()}
    out["final_params"] = {k: v.detach().numpy().copy() for k, v in net.state_dict().items()}
    return out


def config_key(cfg: PPOConfig) -> dict:
    """缓存键：PPOConfig 的全部字段（inf 转成字符串，保证可哈希且稳定）。"""
    d = asdict(cfg)
    return {k: ("inf" if isinstance(v, float) and math.isinf(v) else v) for k, v in d.items()}


def timed_train(cfg: PPOConfig, seed: int):
    t0 = time.time()
    out = train_ppo(cfg, seed)
    out["seconds"] = time.time() - t0
    return out
