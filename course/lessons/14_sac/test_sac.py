"""第 14 课 SAC 的正确性测试（总时长约 30~60 s）。

覆盖：
- 最大熵玩具：玻尔兹曼策略确实让 E[Q] + αH 最大，最大值 = 软价值；α → 0 退化为 max Q；
- 软值迭代：软贝尔曼残差为 0；α → 0 退化为普通值迭代；软策略评估 = 软值迭代；软最优策略优于其它策略；
- tanh 压缩：修正后的密度积分为 1、与采样直方图一致；torch 与 numpy 一致；稳定写法与朴素写法一致；
- 重参数化梯度无偏（与数值积分的真实梯度做统计检验）；
- 软 TD 目标、温度损失的数值与方向；网络形状；
- 端到端：一步连续赌博机上 SAC 学到的策略 ≈ 理论最优 N(c, α/(2k))；自动 α 让熵收敛到目标熵；
- 训练可复现（同 seed 同结果）。
"""
import math

import numpy as np
import pytest
import torch

from rlcourse.algos.sac import (SACAgent, SACConfig, alpha_loss_fn, boltzmann_policy, log_one_minus_tanh_sq,
                                make_actor, make_critic, policy_evaluation_soft, soft_bellman_residual,
                                soft_objective, soft_td_target, soft_value_iteration, squashed_gaussian_logp_np,
                                squashed_sample, train_sac)
from rlcourse.common import set_global_seed, set_torch_threads
from rlcourse.envs import GridWorld

set_torch_threads(1)


# ---------------------------------------------------------------------------
# 1. 最大熵玩具
# ---------------------------------------------------------------------------
def _bimodal_q(a):
    return 1.0 * np.exp(-((a + 0.5) / 0.2) ** 2) + 0.8 * np.exp(-((a - 0.5) / 0.2) ** 2)


def test_boltzmann_is_argmax_of_soft_objective():
    a = np.linspace(-1, 1, 2001)
    da = a[1] - a[0]
    q = _bimodal_q(a)
    rng = np.random.default_rng(0)
    for alpha in (0.05, 0.2, 1.0):
        pi, v, h = boltzmann_policy(q, alpha, da)
        assert abs(pi.sum() * da - 1) < 1e-9
        best = soft_objective(pi, q, alpha, da)
        assert abs(best - v) < 1e-6                        # 最大值 = 软价值 V = α log ∫exp(Q/α)
        assert abs(best - (np.sum(pi * q) * da + alpha * h)) < 1e-9
        for _ in range(20):                                # 任意扰动后的策略都更差
            other = pi * np.exp(0.3 * rng.normal(size=pi.shape))
            other /= other.sum() * da
            assert soft_objective(other, q, alpha, da) < best
        uni = np.full_like(a, 0.5)
        assert soft_objective(uni, q, alpha, da) < best


def test_boltzmann_limits():
    a = np.linspace(-1, 1, 4001)
    da = a[1] - a[0]
    q = _bimodal_q(a)
    _, v_small, _ = boltzmann_policy(q, 1e-3, da)
    assert abs(v_small - q.max()) < 0.01                   # α → 0：软价值 → max Q
    _, _, h_big = boltzmann_policy(q, 1e3, da)
    assert abs(h_big - math.log(2.0)) < 1e-3               # α → ∞：均匀分布，熵 = log(区间长度)


# ---------------------------------------------------------------------------
# 2. 软值迭代（表格）
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def grid():
    env = GridWorld("basic4x4", slip=0.1)
    T, R = env.matrices()
    term = env.terminal | env.wall
    return T, R, term, env


def test_soft_bellman_residual_zero(grid):
    T, R, term, _ = grid
    for alpha in (0.1, 0.5, 2.0):
        V, Q, pi, _ = soft_value_iteration(T, R, 0.9, alpha, term)
        assert soft_bellman_residual(V, Q, T, R, 0.9, alpha, term) < 1e-8
        assert np.allclose(pi.sum(axis=1), 1.0)


def test_soft_vi_limits_and_ordering(grid):
    T, R, term, _ = grid
    V_hard, _, _, _ = soft_value_iteration(T, R, 0.9, 0.0, term)
    V_tiny, _, _, _ = soft_value_iteration(T, R, 0.9, 1e-4, term)
    assert np.max(np.abs(V_tiny - V_hard)) < 1e-2          # α → 0 退化为普通值迭代
    V_prev = V_hard
    for alpha in (0.05, 0.2, 1.0):                         # 软价值随 α 增大而增大（log-sum-exp ≥ max）
        V, _, _, _ = soft_value_iteration(T, R, 0.9, alpha, term)
        assert np.all(V >= V_prev - 1e-9)
        V_prev = V


def test_soft_policy_evaluation_and_improvement(grid):
    T, R, term, _ = grid
    alpha, gamma = 0.5, 0.9
    V, Q, pi, _ = soft_value_iteration(T, R, gamma, alpha, term)
    V_pi = policy_evaluation_soft(T, R, gamma, alpha, pi, term)
    assert np.max(np.abs(V_pi - V)) < 1e-6                 # 软最优策略的软价值 = 软值迭代的 V
    n_s = len(V)
    uniform = np.full((n_s, 4), 0.25)
    greedy = np.eye(4)[Q.argmax(axis=1)]
    for other in (uniform, greedy, 0.5 * pi + 0.5 * uniform):
        V_o = policy_evaluation_soft(T, R, gamma, alpha, other, term)
        assert np.all(V_o <= V + 1e-8)                      # 其它策略的软价值都不更高


# ---------------------------------------------------------------------------
# 3. tanh 压缩高斯
# ---------------------------------------------------------------------------
def test_stable_log_jacobian_matches_naive():
    u = np.linspace(-4, 4, 81)
    naive = np.log(1 - np.tanh(u) ** 2)
    assert np.allclose(log_one_minus_tanh_sq(u), naive, atol=1e-9)
    big = log_one_minus_tanh_sq(np.array([30.0, -30.0]))   # 朴素写法在这里得到 -inf
    assert np.all(np.isfinite(big))
    ut = torch.tensor(u)
    assert np.allclose(log_one_minus_tanh_sq(ut).numpy(), naive, atol=1e-9)


@pytest.mark.parametrize("mu,std", [(0.0, 0.5), (1.0, 0.8), (-0.5, 1.5)])
def test_squashed_density_integrates_and_matches_samples(mu, std):
    a = np.linspace(-1 + 1e-6, 1 - 1e-6, 200_001)
    p = np.exp(squashed_gaussian_logp_np(a, mu, std))
    assert abs(np.trapz(p, a) - 1.0) < 2e-3                # 修正后是合法的概率密度
    naive = np.exp(-0.5 * ((np.arctanh(a) - mu) / std) ** 2) / (std * np.sqrt(2 * np.pi))
    assert abs(np.trapz(naive, a) - 1.0) > 0.05            # 不修正就不是密度
    rng = np.random.default_rng(1)
    samples = np.tanh(mu + std * rng.normal(size=200_000))
    edges = np.linspace(-0.95, 0.95, 20)
    hist, _ = np.histogram(samples, bins=edges)
    for lo, hi, n in zip(edges[:-1], edges[1:], hist):
        m = (a >= lo) & (a <= hi)
        prob = np.trapz(p[m], a[m])
        assert abs(n / len(samples) - prob) < 4 * math.sqrt(prob * (1 - prob) / len(samples)) + 2e-4


def test_torch_logp_matches_numpy():
    torch.manual_seed(0)
    mu = torch.tensor([[0.3], [-1.0], [2.0]])
    log_std = torch.tensor([[-1.0], [0.0], [0.5]])
    eps = torch.randn(3, 1)
    a, logp = squashed_sample(mu, log_std, eps)
    ref = [squashed_gaussian_logp_np(a[i, 0].item(), mu[i, 0].item(), math.exp(log_std[i, 0].item()))
           for i in range(3)]
    assert np.allclose(logp.numpy(), np.array(ref, dtype=float).ravel(), atol=1e-4)
    # 多维动作：log π 是各维之和
    mu2, ls2, e2 = torch.zeros(4, 2), torch.full((4, 2), -0.5), torch.randn(4, 2)
    _, lp2 = squashed_sample(mu2, ls2, e2)
    _, lp_a = squashed_sample(mu2[:, :1], ls2[:, :1], e2[:, :1])
    _, lp_b = squashed_sample(mu2[:, 1:], ls2[:, 1:], e2[:, 1:])
    assert torch.allclose(lp2, lp_a + lp_b)


def test_reparameterization_gradient_unbiased():
    """∇_μ E[f(tanh(μ+σε))]：重参数化的样本均值 ≈ 数值积分得到的真实梯度（4 倍标准误内）。"""
    c, mu0, sig0 = 0.4, 0.2, 0.7
    x, w = np.polynomial.hermite_e.hermegauss(80)          # ∫ g(ε) φ(ε) dε 的高斯-埃尔米特求积
    w = w / w.sum()

    def J(mu, sig):
        return np.sum(w * -(np.tanh(mu + sig * x) - c) ** 2)

    h = 1e-5
    true_g_mu = (J(mu0 + h, sig0) - J(mu0 - h, sig0)) / (2 * h)
    true_g_sig = (J(mu0, sig0 + h) - J(mu0, sig0 - h)) / (2 * h)
    torch.manual_seed(0)
    n = 20_000
    mu = torch.tensor(mu0, requires_grad=True)
    sig = torch.tensor(sig0, requires_grad=True)
    eps = torch.randn(n)
    f = -(torch.tanh(mu + sig * eps) - c) ** 2             # 逐样本梯度，用 autograd 一次求
    g_mu = torch.autograd.grad(f.sum(), mu, retain_graph=True)[0].item() / n
    g_sig = torch.autograd.grad(f.sum(), sig)[0].item() / n
    u = mu0 + sig0 * eps.numpy()
    per_mu = -2 * (np.tanh(u) - c) * (1 - np.tanh(u) ** 2)
    per_sig = per_mu * eps.numpy()
    assert abs(g_mu - per_mu.mean()) < 1e-5
    assert abs(g_mu - true_g_mu) < 4 * per_mu.std() / math.sqrt(n)
    assert abs(g_sig - true_g_sig) < 4 * per_sig.std() / math.sqrt(n)


# ---------------------------------------------------------------------------
# 4. 软 TD 目标、温度损失、网络形状
# ---------------------------------------------------------------------------
class _StubActor:
    def __init__(self, a, logp):
        self.a, self.logp = a, logp

    def sample(self, s, eps=None):
        return self.a, self.logp


def test_soft_td_target_numbers():
    r = torch.tensor([1.0, 1.0])
    d = torch.tensor([0.0, 1.0])
    s2 = torch.zeros(2, 3)
    actor = _StubActor(torch.zeros(2, 1), torch.tensor([-1.0, -1.0]))
    q1 = lambda s, a: torch.tensor([5.0, 5.0])  # noqa: E731
    q2 = lambda s, a: torch.tensor([4.0, 4.0])  # noqa: E731
    y = soft_td_target(r, s2, d, actor, q1, q2, alpha=0.5, gamma=0.9)
    # 非终止：1 + 0.9 × (min(5, 4) − 0.5 × (−1)) = 1 + 0.9 × 4.5 = 5.05；终止：1
    assert torch.allclose(y, torch.tensor([5.05, 1.0]))


def test_alpha_loss_direction():
    for logp_val, should_grow in ((2.0, True), (-3.0, False)):    # 熵 = −log π：−2（太小）/ 3（太大），目标 −1
        log_alpha = torch.tensor(0.0, requires_grad=True)
        loss = alpha_loss_fn(log_alpha, torch.full((8,), logp_val), target_entropy=-1.0)
        loss.backward()
        stepped = log_alpha.item() - 0.1 * log_alpha.grad.item()
        assert (stepped > 0) == should_grow


def test_network_shapes():
    torch.manual_seed(0)
    actor = make_actor(5, 2, (32, 32))
    s = torch.randn(7, 5)
    a, logp = actor.sample(s)
    assert a.shape == (7, 2) and logp.shape == (7,)
    assert torch.all(a.abs() < 1)
    assert actor.deterministic(s).shape == (7, 2)
    critic = make_critic(5, 2, (32, 32))
    assert critic(s, a).shape == (7,)
    mu, log_std = actor.dist_params(s * 1e4)                # log σ 被截断在 [−5, 2]
    assert log_std.min() >= -5 and log_std.max() <= 2


# ---------------------------------------------------------------------------
# 5. 端到端：一步连续赌博机，理论最优策略已知
# ---------------------------------------------------------------------------
def _bandit_train(cfg, k, c, n_updates, seed=0):
    """单状态、γ 无关（done=1）的连续赌博机：r(a) = −k (a − c)²。
    最大熵最优策略 π*(a) ∝ exp(r(a)/α) = N(c, α/(2k))（截断到 (−1,1) 的影响可忽略）。"""
    set_global_seed(seed)
    rng = np.random.default_rng(seed)
    agent = SACAgent(1, 1, 1.0, cfg)
    B = cfg.batch_size
    for _ in range(n_updates):
        a = rng.uniform(-1, 1, size=(B, 1)).astype(np.float32)
        batch = {"obs": np.zeros((B, 1), np.float32), "act": a,
                 "rew": (-k * (a[:, 0] - c) ** 2).astype(np.float32),
                 "next_obs": np.zeros((B, 1), np.float32), "done": np.ones(B, np.float32)}
        agent.update(batch)
    with torch.no_grad():
        acts, logp = agent.actor.sample(torch.zeros(20_000, 1))
    return agent, acts.numpy().ravel(), logp.numpy()


def test_sac_learns_maxent_optimal_policy_fixed_alpha():
    k, c, alpha = 4.0, 0.3, 0.08
    cfg = SACConfig(lr=3e-3, alpha_mode="fixed", alpha=alpha, batch_size=128, hidden=(32, 32))
    _, acts, _ = _bandit_train(cfg, k, c, 1200)
    std_star = math.sqrt(alpha / (2 * k))                   # = 0.1
    assert abs(acts.mean() - c) < 0.03
    assert abs(acts.std() - std_star) / std_star < 0.25


def test_auto_alpha_reaches_target_entropy():
    k, c, H = 4.0, 0.0, -1.0
    cfg = SACConfig(lr=3e-3, alpha_mode="auto", alpha=0.1, target_entropy=H, batch_size=128, hidden=(32, 32))
    agent, acts, logp = _bandit_train(cfg, k, c, 1100)
    assert abs(-logp.mean() - H) < 0.2                      # 熵追上了目标熵
    # 熵 −1 的高斯 σ = e^{−1}/√(2πe) ≈ 0.089；最优策略方差 α/(2k) ⇒ α ≈ 2k σ²
    sigma = math.exp(H) / math.sqrt(2 * math.pi * math.e)
    assert abs(acts.std() - sigma) / sigma < 0.25
    assert 0.4 < agent.alpha / (2 * k * sigma ** 2) < 2.5


def test_train_reproducible_and_logs():
    cfg = SACConfig(total_steps=400, start_steps=200, eval_every=200, log_every=100, eval_episodes=1,
                    batch_size=32, hidden=(16, 16))
    o1 = train_sac(cfg, seed=3)
    o2 = train_sac(cfg, seed=3)
    assert np.allclose(o1["return"], o2["return"])
    assert np.allclose(o1["alpha"], o2["alpha"])
    assert len(o1["step"]) == 2 and len(o1["return"]) == 2
    for k in ("diag_step", "alpha", "entropy", "q_mean", "critic_loss", "sat"):
        assert len(o1[k]) == 2
    assert o1["alpha"][-1] != cfg.alpha                     # 自动 α 确实在动
