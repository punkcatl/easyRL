"""第 01 课：多臂赌博机（探索与利用）。

所有智能体都"一次同时解 R 个互不相关的赌博机任务"：数组的第 0 维是任务编号，第 1 维是臂。
R = 1 时就是最普通的单个赌博机；R = 400 时一次跑完 400 个任务，用来求平均曲线（比 Python 循环快几百倍）。

智能体接口（与环境无关）：
    a = agent.act(rng)        # 形状 (R,) 的整数：每个任务这一步拉哪个臂
    agent.update(a, r)        # r 形状 (R,)：拉到的奖励

页面上的公式与代码一一对应，snippet 标记供 pp.CodeFile(..., snippet=...) 截取。
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence

import numpy as np

def _rows(R: int) -> np.ndarray:
    return np.arange(R)


# ---------------------------------------------------------------------------
# 环境：R 个高斯赌博机 / 伯努利赌博机
# ---------------------------------------------------------------------------
class BatchGaussianBandit:
    """R 个独立的 k 臂高斯赌博机（Sutton & Barto 第 2 章 10 臂测试台的批量版）。

    q_true[i, a] ~ N(q_mean, q_std²)；拉动后奖励 r ~ N(q_true[i, a], reward_std[a]²)。
    nonstationary_std > 0：每一步之后所有 q_true 做一步随机游走（非平稳问题）。
    q_true 也可以直接给定（形状 (k,) 时所有任务相同），例如通勤路线例子。
    """

    def __init__(self, k: int = 10, R: int = 1, rng: Optional[np.random.Generator] = None,
                 q_mean: float = 0.0, q_std: float = 1.0, reward_std=1.0,
                 nonstationary_std: float = 0.0, q_true: Optional[Sequence[float]] = None):
        self.rng = rng if rng is not None else np.random.default_rng()
        self.k, self.R = k, R
        if q_true is not None:
            q = np.asarray(q_true, dtype=float)
            self.q_true = np.broadcast_to(q, (R, k)).copy()
        else:
            self.q_true = self.rng.normal(q_mean, q_std, size=(R, k))
        self.reward_std = np.broadcast_to(np.asarray(reward_std, dtype=float), (k,)).copy()
        self.nonstationary_std = nonstationary_std
        self._rows = _rows(R)

    def pull(self, a: np.ndarray) -> np.ndarray:
        mean = self.q_true[self._rows, a]
        r = mean + self.reward_std[a] * self.rng.standard_normal(self.R)
        if self.nonstationary_std > 0:
            self.q_true += self.nonstationary_std * self.rng.standard_normal((self.R, self.k))
        return r

    def expected(self, a: np.ndarray) -> np.ndarray:
        """所选臂的真实平均奖励 q*(a)（用于算后悔值，智能体看不到）。"""
        return self.q_true[self._rows, a]

    @property
    def best_value(self) -> np.ndarray:
        return self.q_true.max(axis=1)

    @property
    def optimal_action(self) -> np.ndarray:
        return self.q_true.argmax(axis=1)


class BatchBernoulliBandit:
    """R 个伯努利赌博机：拉动 a 以概率 p[a] 得 1，否则 0（"这次通勤是否准时""用户是否满意"）。"""

    def __init__(self, probs, R: int = 1, rng: Optional[np.random.Generator] = None):
        self.rng = rng if rng is not None else np.random.default_rng()
        p = np.asarray(probs, dtype=float)
        self.q_true = np.broadcast_to(p, (R, p.shape[-1])).copy()
        self.R, self.k = self.q_true.shape
        self._rows = _rows(R)

    def pull(self, a: np.ndarray) -> np.ndarray:
        return (self.rng.random(self.R) < self.q_true[self._rows, a]).astype(float)

    def expected(self, a):
        return self.q_true[self._rows, a]

    @property
    def best_value(self):
        return self.q_true.max(axis=1)

    @property
    def optimal_action(self):
        return self.q_true.argmax(axis=1)


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
# snippet-begin: argmax
def argmax_random_tie(values: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """每一行取最大值的下标；有好几个并列最大时，在它们之中均匀随机选一个。

    为什么要随机打破平局：一开始所有 Q 都是 0，如果总选下标最小的臂，"贪心"就会有偏向。
    """
    is_max = values == values.max(axis=1, keepdims=True)      # 并列最大的位置为 True
    scores = rng.random(values.shape) * is_max                 # 只给并列最大的位置随机打分
    return scores.argmax(axis=1)
# snippet-end: argmax


def softmax(h: np.ndarray) -> np.ndarray:
    z = h - h.max(axis=-1, keepdims=True)                      # 减去最大值，防止 exp 溢出
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


# ---------------------------------------------------------------------------
# 智能体
# ---------------------------------------------------------------------------
# snippet-begin: eps-greedy
class EpsilonGreedy:
    """ε-greedy + 增量式价值估计。

    alpha=None：步长 1/N(a)，即样本平均（平稳问题）；alpha=常数：指数加权平均（非平稳问题）。
    q0：初始估计 Q_1(a)。q0 远大于真实奖励就是"乐观初值"。
    """

    def __init__(self, k: int, R: int = 1, eps: float = 0.1, alpha: Optional[float] = None,
                 q0: float = 0.0):
        self.k, self.eps, self.alpha = k, eps, alpha
        self.Q = np.full((R, k), float(q0))   # 价值估计 Q(a)
        self.N = np.zeros((R, k))             # 每个臂被拉过的次数 N(a)
        self._rows = _rows(R)

    def act(self, rng):
        greedy = argmax_random_tie(self.Q, rng)                  # 利用：当前估计最好的臂
        explore = rng.random(len(greedy)) < self.eps             # 以概率 ε 探索
        random_arm = rng.integers(self.k, size=len(greedy))
        return np.where(explore, random_arm, greedy)

    def update(self, a, r):
        i = self._rows
        self.N[i, a] += 1
        step = 1.0 / self.N[i, a] if self.alpha is None else self.alpha
        self.Q[i, a] += step * (r - self.Q[i, a])                # 新估计 = 旧估计 + 步长 ×（目标 − 旧估计）
# snippet-end: eps-greedy


# snippet-begin: ucb
class UCB:
    """置信上界：A_t = argmax_a [ Q(a) + c·sqrt(ln t / N(a)) ]，没拉过的臂（N=0）优先。"""

    def __init__(self, k: int, R: int = 1, c: float = 2.0, alpha: Optional[float] = None):
        self.k, self.c, self.alpha = k, c, alpha
        self.Q = np.zeros((R, k))
        self.N = np.zeros((R, k))
        self.t = 0
        self._rows = _rows(R)

    def bonus(self) -> np.ndarray:
        """探索奖励项 c·sqrt(ln t / N(a))；N(a)=0 时为 +∞。"""
        t = max(self.t, 1)
        with np.errstate(divide="ignore"):
            return np.where(self.N > 0, self.c * np.sqrt(math.log(t) / np.maximum(self.N, 1)), np.inf)

    def act(self, rng):
        self.t += 1                                                # 这是第 t 步
        return argmax_random_tie(self.Q + self.bonus(), rng)

    def update(self, a, r):
        i = self._rows
        self.N[i, a] += 1
        step = 1.0 / self.N[i, a] if self.alpha is None else self.alpha
        self.Q[i, a] += step * (r - self.Q[i, a])
# snippet-end: ucb


# snippet-begin: gradient
class GradientBandit:
    """梯度赌博机：学习偏好 H(a)，按 softmax 概率 π(a) 选臂，做随机梯度上升。

    H(a) ← H(a) + α (r − b) (1{a=A} − π(a))，b 是基线：本步之前所有奖励的平均。
    第 1 步还没有历史奖励，按 Sutton & Barto 的约定取 b = R_1（第 1 步的更新为 0）。
    """

    def __init__(self, k: int, R: int = 1, alpha: float = 0.1, baseline: bool = True):
        self.k, self.alpha, self.use_baseline = k, alpha, baseline
        self.H = np.zeros((R, k))     # 偏好 H(a)，初始全 0 → 均匀随机
        self.rbar = np.zeros(R)       # 基线：之前所有奖励的平均
        self.n = 0
        self._rows = _rows(R)

    def probs(self):
        return softmax(self.H)        # π(a) = exp H(a) / Σ_b exp H(b)

    def act(self, rng):
        cdf = np.cumsum(self.probs(), axis=1)
        u = rng.random((cdf.shape[0], 1))
        return np.minimum((cdf < u).sum(axis=1), self.k - 1)       # 按概率 π 抽一个臂

    def update(self, a, r):
        pi = self.probs()
        if self.use_baseline:
            b = r if self.n == 0 else self.rbar                     # 第 1 步：b = R_1
        else:
            b = 0.0
        one_hot = np.zeros_like(pi)
        one_hot[self._rows, a] = 1.0
        self.H += self.alpha * (r - b)[:, None] * (one_hot - pi)    # 式 (G)：随机梯度上升
        self.n += 1
        self.rbar += (r - self.rbar) / self.n                       # 基线也用增量式平均
# snippet-end: gradient


# snippet-begin: thompson
class BetaThompson:
    """伯努利奖励的 Thompson 采样：每个臂的成功率 p(a) 用 Beta(α, β) 表示"信念"。

    每一步：从每个臂的 Beta 分布各抽一个样本，拉样本最大的那个；成功 α+1，失败 β+1。
    """

    def __init__(self, k: int, R: int = 1, a0: float = 1.0, b0: float = 1.0):
        self.k = k
        self.A = np.full((R, k), float(a0))   # α(a)：先验 + 成功次数
        self.B = np.full((R, k), float(b0))   # β(a)：先验 + 失败次数
        self._rows = _rows(R)

    def act(self, rng):
        theta = rng.beta(self.A, self.B)      # 按当前信念"想象"一组成功率
        return theta.argmax(axis=1)           # 在想象的世界里贪心

    def update(self, a, r):
        i = self._rows
        self.A[i, a] += r                     # r=1 成功
        self.B[i, a] += 1.0 - r               # r=0 失败
# snippet-end: thompson


# snippet-begin: gauss-thompson
class GaussianThompson:
    """高斯奖励的 Thompson 采样（已知噪声方差 σ²，先验 q(a) ~ N(μ0, σ0²)）。

    后验仍是高斯：精度（方差的倒数）τ = 1/σ0² + N/σ²，均值 μ = (μ0/σ0² + Σr/σ²) / τ。
    """

    def __init__(self, k: int, R: int = 1, prior_mean: float = 0.0, prior_var: float = 1.0,
                 noise_var: float = 1.0):
        self.k, self.mu0, self.var0, self.noise_var = k, prior_mean, prior_var, noise_var
        self.N = np.zeros((R, k))
        self.S = np.zeros((R, k))             # 每个臂奖励之和 Σr
        self._rows = _rows(R)

    def posterior(self):
        prec = 1.0 / self.var0 + self.N / self.noise_var
        mean = (self.mu0 / self.var0 + self.S / self.noise_var) / prec
        return mean, 1.0 / prec

    def act(self, rng):
        mean, var = self.posterior()
        theta = mean + np.sqrt(var) * rng.standard_normal(mean.shape)
        return theta.argmax(axis=1)

    def update(self, a, r):
        i = self._rows
        self.N[i, a] += 1
        self.S[i, a] += r
# snippet-end: gauss-thompson


# snippet-begin: etc
class ExploreThenCommit:
    """经典 A/B 测试："先均匀轮流试 m 轮（每个臂 m 次），然后永远选样本平均最好的那个"。"""

    def __init__(self, k: int, R: int = 1, m: int = 100):
        self.k, self.m = k, m
        self.Q = np.zeros((R, k))
        self.N = np.zeros((R, k))
        self.t = 0
        self._rows = _rows(R)

    def act(self, rng):
        R = self.Q.shape[0]
        if self.t < self.k * self.m:                               # 测试期：轮流分配流量
            a = np.full(R, self.t % self.k)
        else:                                                      # 上线期：全量用赢家
            a = argmax_random_tie(self.Q, rng)
        self.t += 1
        return a

    def update(self, a, r):
        i = self._rows
        if self.t <= self.k * self.m:                              # 上线后不再更新（经典 A/B 的做法）
            self.N[i, a] += 1
            self.Q[i, a] += (r - self.Q[i, a]) / self.N[i, a]
# snippet-end: etc


AGENTS = {
    "eps": EpsilonGreedy,
    "ucb": UCB,
    "gradient": GradientBandit,
    "beta_ts": BetaThompson,
    "gauss_ts": GaussianThompson,
    "etc": ExploreThenCommit,
}


def make_agent(name: str, k: int, R: int, **params):
    return AGENTS[name](k, R, **params)


# ---------------------------------------------------------------------------
# 实验：10 臂测试台
# ---------------------------------------------------------------------------
# snippet-begin: run
def run_bandit(agent, bandit, steps: int, rng: np.random.Generator) -> Dict[str, np.ndarray]:
    """让 agent 在 bandit 上玩 steps 步。返回每一步（对 R 个任务）的：

    reward  实际拿到的奖励（R, T）       optimal  是否选中了当前真正最好的臂（R, T）
    regret  这一步的期望后悔值 q*(a*) − q*(A_t)（R, T）
    """
    R = bandit.R
    out = {name: np.zeros((R, steps)) for name in ("reward", "optimal", "regret")}
    for t in range(steps):
        a = agent.act(rng)
        out["optimal"][:, t] = a == bandit.optimal_action          # 先记录（非平稳时 q* 拉完会变）
        out["regret"][:, t] = bandit.best_value - bandit.expected(a)
        r = bandit.pull(a)
        agent.update(a, r)
        out["reward"][:, t] = r
    return out
# snippet-end: run


def testbed_curves(agent_name: str, agent_params: dict, seed: int, n_tasks: int = 400,
                   steps: int = 1000, k: int = 10, q_mean: float = 0.0, q_std: float = 1.0,
                   nonstationary_std: float = 0.0, tail: int = 200) -> Dict[str, np.ndarray]:
    """一个 seed：n_tasks 个随机生成的 10 臂任务，返回按任务平均后的曲线（长度 steps）。

    非平稳时按 Sutton & Barto 习题 2.5 的设置：所有 q* 从 0 出发一起做随机游走（q_std 被忽略）。
    另返回 tail_optimal：每个任务最后 tail 步选中最优臂的比例（看分布用）。
    """
    rng = np.random.default_rng(seed)
    if nonstationary_std > 0:
        bandit = BatchGaussianBandit(k, n_tasks, rng, q_mean=q_mean, q_std=0.0,
                                     nonstationary_std=nonstationary_std)
    else:
        bandit = BatchGaussianBandit(k, n_tasks, rng, q_mean=q_mean, q_std=q_std)
    agent = make_agent(agent_name, k, n_tasks, **agent_params)
    out = run_bandit(agent, bandit, steps, rng)
    return {
        "reward": out["reward"].mean(axis=0),
        "optimal": out["optimal"].mean(axis=0),
        "regret": np.cumsum(out["regret"], axis=1).mean(axis=0),   # 累计后悔值
        "tail_optimal": out["optimal"][:, -tail:].mean(axis=1),
    }


def multi_seed(agent_name: str, agent_params: dict, seeds: Sequence[int], **kw) -> Dict[str, np.ndarray]:
    """多个 seed：每个键形状 (n_seeds, ...)。"""
    runs = [testbed_curves(agent_name, agent_params, s, **kw) for s in seeds]
    return {key: np.stack([r[key] for r in runs]) for key in runs[0]}


# ---------------------------------------------------------------------------
# 原理部分用到的小计算
# ---------------------------------------------------------------------------
def constant_step_weights(n: int, alpha: Optional[float]) -> np.ndarray:
    """Q_{n+1} 里第 i 个奖励 r_i（i=1..n）的权重：1/n（样本平均）或 α(1−α)^{n−i}（常数步长）。"""
    i = np.arange(1, n + 1)
    if alpha is None:
        return np.full(n, 1.0 / n)
    return alpha * (1 - alpha) ** (n - i)


def track_drifting_arm(alphas: Sequence[Optional[float]], steps: int, seed: int,
                       drift_std: float = 0.05, reward_std: float = 1.0, q_start: float = 0.0):
    """单个"会变"的臂：q* 随机游走，比较不同步长的估计能否跟上。返回 (q_true, {alpha: Q 序列})。"""
    rng = np.random.default_rng(seed)
    q = q_start + np.cumsum(np.r_[0.0, drift_std * rng.standard_normal(steps - 1)])
    r = q + reward_std * rng.standard_normal(steps)
    est = {}
    for alpha in alphas:
        Q, out = 0.0, np.zeros(steps)
        for n in range(steps):
            step = 1.0 / (n + 1) if alpha is None else alpha
            Q += step * (r[n] - Q)
            out[n] = Q
        est[alpha] = out
    return q, r, est


def beta_pdf(x: np.ndarray, a: float, b: float) -> np.ndarray:
    """Beta(a, b) 的概率密度 x^{a−1}(1−x)^{b−1} / B(a, b)。"""
    x = np.clip(np.asarray(x, dtype=float), 1e-12, 1 - 1e-12)
    log_b = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    return np.exp((a - 1) * np.log(x) + (b - 1) * np.log1p(-x) - log_b)


def gradient_bandit_exact_grad(H: np.ndarray, q: np.ndarray) -> np.ndarray:
    """期望奖励 E[R] = Σ_b π(b) q(b) 对偏好 H(a) 的精确梯度：π(a) (q(a) − Σ_b π(b) q(b))。"""
    pi = softmax(H)
    return pi * (q - pi @ q)


def expected_eps_regret_slope(q_true: np.ndarray, eps: float) -> float:
    """ε-greedy 已经认准最优臂之后，每步的期望后悔值 = ε × 平均差距 (1/k)Σ_a (q* − q(a))。

    q_true 形状 (R, k)：对 R 个任务取平均。
    """
    gaps = q_true.max(axis=1, keepdims=True) - q_true
    return float(eps * gaps.mean())
