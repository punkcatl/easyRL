"""第 01 课测试：验证赌博机算法的关键性质（不是只测"能跑"）。"""
import numpy as np
import pytest

from rlcourse.algos.bandits import (BatchBernoulliBandit, BatchGaussianBandit, BetaThompson,
                                    EpsilonGreedy, ExploreThenCommit, GaussianThompson, GradientBandit,
                                    UCB, argmax_random_tie, beta_pdf, constant_step_weights,
                                    expected_eps_regret_slope, gradient_bandit_exact_grad, run_bandit,
                                    softmax)
from rlcourse.algos.bandits import testbed_curves as run_testbed  # 别名：避免 pytest 把它当测试收集


# ---------------------------------------------------------------------------
# 价值估计
# ---------------------------------------------------------------------------
def test_sample_average_update_equals_mean():
    """步长 1/N 的增量式更新 == 样本平均（逐位精确到浮点误差）。"""
    rng = np.random.default_rng(0)
    agent = EpsilonGreedy(3, R=1, eps=0.0)
    hist = {a: [] for a in range(3)}
    for _ in range(200):
        a = np.array([rng.integers(3)])
        r = rng.normal(size=1) * 2 + a
        agent.update(a, r)
        hist[int(a[0])].append(float(r[0]))
    for a in range(3):
        assert agent.Q[0, a] == pytest.approx(np.mean(hist[a]), abs=1e-12)
        assert agent.N[0, a] == len(hist[a])


@pytest.mark.parametrize("alpha", [0.05, 0.3])
def test_constant_step_is_exponential_weighting(alpha):
    """常数步长：Q_{n+1} = (1−α)^n Q_1 + Σ α(1−α)^{n−i} r_i，且权重之和 + (1−α)^n = 1。"""
    n, q0 = 30, 2.5
    rng = np.random.default_rng(1)
    rs = rng.normal(size=n)
    agent = EpsilonGreedy(1, R=1, eps=0.0, alpha=alpha, q0=q0)
    for r in rs:
        agent.update(np.array([0]), np.array([r]))
    w = constant_step_weights(n, alpha)
    assert agent.Q[0, 0] == pytest.approx((1 - alpha) ** n * q0 + w @ rs, abs=1e-12)
    assert w.sum() + (1 - alpha) ** n == pytest.approx(1.0)
    assert np.all(np.diff(w) > 0)                         # 越新的奖励权重越大
    assert constant_step_weights(n, None).sum() == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 动作选择
# ---------------------------------------------------------------------------
def test_argmax_random_tie_is_uniform_over_ties():
    rng = np.random.default_rng(2)
    v = np.tile(np.array([1.0, 3.0, 0.0, 3.0, 3.0]), (30000, 1))
    a = argmax_random_tie(v, rng)
    assert set(np.unique(a)) == {1, 3, 4}
    frac = np.bincount(a, minlength=5)[[1, 3, 4]] / len(a)
    assert np.all(np.abs(frac - 1 / 3) < 0.015)           # 约 6 个标准误


def test_eps_greedy_action_probabilities():
    """估计已固定时：选中贪心臂的概率 = 1 − ε + ε/k，其他每个臂 = ε/k。"""
    k, eps, R = 5, 0.2, 50000
    agent = EpsilonGreedy(k, R=R, eps=eps)
    agent.Q[:] = np.array([0.0, 1.0, 0.5, -1.0, 0.2])
    a = agent.act(np.random.default_rng(3))
    freq = np.bincount(a, minlength=k) / R
    expected = np.full(k, eps / k)
    expected[1] += 1 - eps
    assert np.all(np.abs(freq - expected) < 0.01)


def test_ucb_tries_every_arm_first_and_bonus_formula():
    k = 6
    rng = np.random.default_rng(4)
    bandit = BatchGaussianBandit(k, 1, rng)
    agent = UCB(k, 1, c=1.5)
    first = []
    for _ in range(k):
        a = agent.act(rng)
        agent.update(a, bandit.pull(a))
        first.append(int(a[0]))
    assert sorted(first) == list(range(k))               # N=0 的臂上界为 +∞，必先各试一次
    agent.t = 20
    assert np.allclose(agent.bonus(), 1.5 * np.sqrt(np.log(20) / agent.N))


def test_ucb_regret_grows_sublinearly():
    """UCB 的累计后悔值增长越来越慢（对数级）；ε-greedy 则保持线性斜率。"""
    probs = [0.3, 0.5, 0.45, 0.6]
    out = {}
    for name, agent in (("ucb", UCB(4, 300, c=0.5)), ("eps", EpsilonGreedy(4, 300, eps=0.1))):
        rng = np.random.default_rng(5)
        res = run_bandit(agent, BatchBernoulliBandit(probs, 300, rng), 3000, rng)
        g = res["regret"].mean(axis=0)
        out[name] = (g[:1000].sum(), g[2000:].sum())
    first, last = out["ucb"]
    assert last < 0.5 * first                            # 后 1000 步的后悔远小于前 1000 步
    _, e_last = out["eps"]
    q = np.array(probs)
    assert e_last > 0.8 * 1000 * 0.1 * (q.max() - q).mean()  # ε-greedy：每步至少 ε×平均差距，后悔不会消失
    assert last < 0.6 * e_last


# ---------------------------------------------------------------------------
# 梯度赌博机：更新方向是期望奖励梯度的无偏估计
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("baseline", [0.0, 1.7])
def test_gradient_bandit_update_is_unbiased(baseline):
    rng = np.random.default_rng(6)
    k, n = 4, 400000
    H = np.array([0.3, -0.2, 0.8, 0.0])
    q = np.array([1.0, 2.0, 0.5, 1.5])
    pi = softmax(H)
    a = rng.choice(k, size=n, p=pi)
    r = q[a] + rng.normal(size=n)
    g = (r - baseline)[:, None] * (np.eye(k)[a] - pi)    # 每个样本的更新方向 (r−b)(1{a=A}−π)
    mean, se = g.mean(axis=0), g.std(axis=0) / np.sqrt(n)
    exact = gradient_bandit_exact_grad(H, q)
    assert np.all(np.abs(mean - exact) < 4 * se)
    # 数值梯度交叉验证解析梯度
    eps = 1e-6
    num = np.array([(softmax(H + eps * np.eye(k)[i]) @ q - softmax(H - eps * np.eye(k)[i]) @ q) / (2 * eps)
                    for i in range(k)])
    assert np.allclose(num, exact, atol=1e-8)


def test_gradient_bandit_update_matches_formula():
    agent = GradientBandit(3, R=1, alpha=0.5)
    agent.H[0] = [0.2, -0.1, 0.4]
    agent.rbar[0], agent.n = 1.0, 4
    pi = softmax(agent.H[0].copy())
    agent.update(np.array([1]), np.array([3.0]))
    expect = np.array([0.2, -0.1, 0.4]) + 0.5 * (3.0 - 1.0) * (np.eye(3)[1] - pi)
    assert np.allclose(agent.H[0], expect)
    assert agent.rbar[0] == pytest.approx(1.0 + (3.0 - 1.0) / 5)


def test_gradient_bandit_first_step_baseline_is_first_reward():
    """教材约定 R̄_1 = R_1：有基线时第 1 步更新为 0，之后基线 = 历史平均；无基线时第 1 步就按 b = 0 更新。"""
    agent = GradientBandit(3, R=2, alpha=0.1)
    agent.update(np.array([0, 2]), np.array([4.0, -1.0]))
    assert np.allclose(agent.H, 0.0)
    assert np.allclose(agent.rbar, [4.0, -1.0])
    nob = GradientBandit(3, R=1, alpha=0.1, baseline=False)
    nob.update(np.array([0]), np.array([4.0]))
    assert np.allclose(nob.H[0], 0.1 * 4.0 * (np.eye(3)[0] - 1 / 3))


# ---------------------------------------------------------------------------
# Thompson 采样
# ---------------------------------------------------------------------------
def test_beta_pdf_normalised_and_mean():
    x = np.linspace(0, 1, 20001)
    for a, b in [(1, 1), (3, 5), (20, 7)]:
        p = beta_pdf(x, a, b)
        assert np.trapz(p, x) == pytest.approx(1.0, abs=2e-3)
        assert np.trapz(x * p, x) == pytest.approx(a / (a + b), abs=2e-3)


def test_beta_thompson_counts_and_choice_probability():
    agent = BetaThompson(2, R=1)
    for a, r in [(0, 1), (0, 0), (1, 1), (1, 1), (0, 1)]:
        agent.update(np.array([a]), np.array([float(r)]))
    assert agent.A[0].tolist() == [3.0, 3.0] and agent.B[0].tolist() == [2.0, 1.0]
    # 选臂概率 = P(θ1 > θ0)，θ0~Beta(3,2)、θ1~Beta(3,1)；精确值用数值积分算
    x = np.linspace(0, 1, 20001)
    cdf0 = np.cumsum(beta_pdf(x, 3, 2)) * (x[1] - x[0])
    p1 = np.trapz(beta_pdf(x, 3, 1) * cdf0, x)
    many = BetaThompson(2, R=40000)
    many.A[:] = [3, 3]
    many.B[:] = [2, 1]
    freq = (many.act(np.random.default_rng(7)) == 1).mean()
    assert freq == pytest.approx(p1, abs=0.012)


def test_gaussian_thompson_posterior_closed_form():
    agent = GaussianThompson(1, R=1, prior_mean=0.5, prior_var=2.0, noise_var=0.5)
    rs = [1.0, 2.0, 0.0, 1.5]
    for r in rs:
        agent.update(np.array([0]), np.array([r]))
    mean, var = agent.posterior()
    prec = 1 / 2.0 + len(rs) / 0.5
    assert var[0, 0] == pytest.approx(1 / prec)
    assert mean[0, 0] == pytest.approx((0.5 / 2.0 + sum(rs) / 0.5) / prec)


# ---------------------------------------------------------------------------
# 经典 A/B（先探索后承诺）
# ---------------------------------------------------------------------------
def test_explore_then_commit_commits_to_best_sample_mean():
    rng = np.random.default_rng(8)
    agent = ExploreThenCommit(3, R=200, m=50)
    bandit = BatchBernoulliBandit([0.2, 0.8, 0.5], 200, rng)
    res = run_bandit(agent, bandit, 400, rng)
    test_part = res["optimal"][:, :150]
    assert test_part.mean() == pytest.approx(1 / 3)            # 测试期：均匀轮流
    committed = res["optimal"][:, 150:]
    assert np.all(committed == committed[:, :1])              # 上线后不再改变
    assert np.allclose(agent.N, 50)                            # 测试期每组恰好 m 次，之后不再更新
    a = agent.act(rng)                                         # 上线期选的臂
    unique = (agent.Q == agent.Q.max(axis=1, keepdims=True)).sum(axis=1) == 1
    assert np.all(a[unique] == agent.Q.argmax(axis=1)[unique])  # = 测试期样本平均最好的臂
    assert committed[:, 0].mean() > 0.99                       # 差距大时几乎总能选对


# ---------------------------------------------------------------------------
# 10 臂测试台：复现 Sutton & Barto 图 2.2、2.3 的定性结论
# ---------------------------------------------------------------------------
def test_testbed_reproduces_textbook_findings():
    kw = dict(seed=11, n_tasks=300, steps=1000)
    greedy = run_testbed("eps", {"eps": 0.0}, **kw)
    eps01 = run_testbed("eps", {"eps": 0.1}, **kw)
    opt = run_testbed("eps", {"eps": 0.0, "alpha": 0.1, "q0": 5.0}, **kw)
    # 对照：完全随机选臂时最优臂比例只有 10%、奖励期望 0；ε=0.1 应远高于此
    assert eps01["optimal"][-200:].mean() > 0.7
    assert 1.2 < eps01["reward"][-200:].mean() < 1.5           # 理论上限 E[max q*] ≈ 1.54
    assert greedy["optimal"][-200:].mean() < 0.5               # 贪心常常锁死在次优臂
    assert opt["optimal"][-200:].mean() > eps01["optimal"][-200:].mean()
    # 乐观初值：前 10 步把每个臂都试一遍，第 11 步左右出现最优臂比例的尖峰
    assert opt["optimal"][10] > 0.3 and opt["optimal"][10] > opt["optimal"][20]


def test_nonstationary_constant_step_beats_sample_average():
    kw = dict(seed=12, n_tasks=200, steps=3000, nonstationary_std=0.01)
    avg = run_testbed("eps", {"eps": 0.1}, **kw)
    const = run_testbed("eps", {"eps": 0.1, "alpha": 0.1}, **kw)
    assert const["reward"][-1000:].mean() > avg["reward"][-1000:].mean() + 0.05
    assert const["optimal"][-1000:].mean() > avg["optimal"][-1000:].mean() + 0.1


def test_eps_greedy_regret_slope_matches_theory():
    """ε-greedy 认准最优臂后，累计后悔值的斜率 ≈ ε × 平均差距。"""
    seed, R = 13, 300
    res = run_testbed("eps", {"eps": 0.1}, seed=seed, n_tasks=R, steps=2000)
    q = BatchGaussianBandit(10, R, np.random.default_rng(seed)).q_true   # 与 testbed_curves 同一批任务
    slope_theory = expected_eps_regret_slope(q, 0.1)
    slope_meas = (res["regret"][-1] - res["regret"][-501]) / 500
    assert slope_meas == pytest.approx(slope_theory, rel=0.25)          # 余下是"还没认准最优臂"的任务


def test_bandit_env_statistics():
    rng = np.random.default_rng(14)
    b = BatchGaussianBandit(3, 20000, rng, q_true=[0.0, 1.0, -2.0], reward_std=[1.0, 0.5, 2.0])
    r = b.pull(np.full(20000, 2))
    assert r.mean() == pytest.approx(-2.0, abs=0.06) and r.std() == pytest.approx(2.0, abs=0.05)
    drift = BatchGaussianBandit(2, 5000, rng, q_std=0.0, nonstationary_std=0.1)
    for _ in range(100):
        drift.pull(np.zeros(5000, dtype=int))
    assert drift.q_true.std() == pytest.approx(0.1 * np.sqrt(100), rel=0.05)   # 随机游走：方差 ∝ 步数
