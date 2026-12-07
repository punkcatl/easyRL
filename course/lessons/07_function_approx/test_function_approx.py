"""第 07 课测试：随机游走真值与同策略分布、特征、最小 VE 解与 TD 不动点、
梯度 MC / 半梯度 TD 的收敛点、山地车动力学、瓦片编码、半梯度 SARSA、Baird 反例。"""
import numpy as np
import pytest

from rlcourse.algos import function_approx as fa


@pytest.fixture(scope="module")
def small_walk():
    env = fa.RandomWalk(n=20, max_jump=3)
    P, r = env.matrices()
    return env, P, r, env.true_values(), env.on_policy_distribution()


# ----------------------------------------------------------------------------- 随机游走
def test_random_walk_bellman_and_symmetry(small_walk):
    env, P, r, v, mu = small_walk
    assert np.max(np.abs(v - (r + P @ v))) < 1e-12          # 贝尔曼方程残差
    assert np.allclose(v, -v[::-1])                          # 左右对称：v(s) = −v(n−1−s)
    assert np.all(np.diff(v) > 0)                            # 越靠右越可能从右边出去
    # 每行转移概率 + 终止概率 = 1
    term = np.zeros(env.n)
    for s in range(env.n):
        term[s] = sum(1 for k in range(1, 4) for s2 in (s - k, s + k) if s2 < 0 or s2 >= env.n) / 6
    assert np.allclose(P.sum(1) + term, 1.0)


def test_true_values_match_monte_carlo():
    """从中间偏右的状态出发的平均回报 ≈ v(s)（统计检验：误差 < 4 个标准误）。"""
    env = fa.RandomWalk(n=20, max_jump=3)
    env.start = 13
    v = env.true_values()
    rng = np.random.default_rng(0)
    G = np.array([env.episode(rng)[1] for _ in range(4000)])
    assert abs(G.mean() - v[13]) < 4 * G.std() / np.sqrt(len(G))


def test_on_policy_distribution_matches_visit_frequency(small_walk):
    env, P, r, v, mu = small_walk
    assert abs(mu.sum() - 1) < 1e-12 and np.all(mu > 0)
    rng = np.random.default_rng(1)
    counts = np.zeros(env.n)
    for _ in range(3000):
        np.add.at(counts, env.episode(rng)[0], 1)
    assert np.max(np.abs(counts / counts.sum() - mu)) < 0.01


def test_paper_random_walk_values():
    """1000 状态版本：两端价值约 ∓0.92（S&B 图 9.1），中点约 0。"""
    env = fa.RandomWalk(1000, 100)
    v = env.true_values()
    assert v[0] == pytest.approx(-0.922, abs=0.005) and v[-1] == pytest.approx(0.922, abs=0.005)
    assert abs(v[499] + v[500]) < 1e-9


# ----------------------------------------------------------------------------- 特征
def test_feature_shapes_and_structure():
    n = 1000
    A = fa.aggregation_features(n, 10)
    assert A.shape == (n, 10) and np.all(A.sum(1) == 1) and np.all(A.sum(0) == 100)
    T = fa.tile_features_1d(n, 10, n_tilings=8)
    assert T.shape == (n, 8 * 11) and np.all(T.sum(1) == 8)        # 每层恰好踩中一块
    # 相邻状态共享大部分瓦片，相距一个块宽以上的状态不共享
    assert T[400] @ T[401] >= 7 and T[400] @ T[520] == 0
    Pm = fa.polynomial_features(n, 5)
    assert np.allclose(Pm[:, 0], 1) and Pm[0, 1] == -1 and Pm[-1, 1] == 1
    R = fa.rbf_features(n, 5)
    assert np.allclose(R[[0, 999], [0, 4]], 1)


def test_tabular_features_make_td_fixed_point_exact(small_walk):
    """表格（独热）特征 = 每个状态一个权重：TD 不动点就是真值，最小 VE = 0。"""
    env, P, r, v, mu = small_walk
    X = np.eye(env.n)
    assert np.allclose(fa.td_fixed_point(X, P, r, mu), v, atol=1e-10)
    assert fa.value_error(X, fa.best_weights(X, v, mu), v, mu) < 1e-20


def test_best_weights_for_aggregation_is_weighted_group_mean(small_walk):
    env, P, r, v, mu = small_walk
    X = fa.aggregation_features(env.n, 4)
    w = fa.best_weights(X, v, mu)
    for g in range(4):
        m = X[:, g] == 1
        assert w[g] == pytest.approx(np.sum(mu[m] * v[m]) / mu[m].sum(), abs=1e-10)


def test_td_fixed_point_solves_projected_bellman(small_walk):
    """w_TD 满足 A w = b，且 VE(w_TD) ≥ 最小 VE（最小 VE 是全局最小）。"""
    env, P, r, v, mu = small_walk
    X = fa.aggregation_features(env.n, 4)
    w = fa.td_fixed_point(X, P, r, mu)
    A = X.T @ (mu[:, None] * (X - P @ X))
    b = X.T @ (mu * r)
    assert np.max(np.abs(A @ w - b)) < 1e-12
    assert np.all(np.linalg.eigvals(A).real > 0)            # 同策略：A 正定 → 期望更新收敛
    ve_best = fa.value_error(X, fa.best_weights(X, v, mu), v, mu)
    ve_td = fa.value_error(X, w, v, mu)
    assert ve_td > ve_best * 1.05


def test_reference_solutions_stable_for_ill_conditioned_features():
    """50 阶多项式的列几乎线性相关：最小 VE 解必须真是最小（VE(w_TD) ≥ VE(w*)），
    TD 不动点满足 A w = b（相对残差小），且与同一张成空间下的结果一致。"""
    env = fa.RandomWalk(1000, 100)
    P, r = env.matrices()
    v, mu = env.true_values(), env.on_policy_distribution()
    X = fa.polynomial_features(1000, 50)
    ve_best = fa.value_error(X, fa.best_weights(X, v, mu), v, mu)
    w_td = fa.td_fixed_point(X, P, r, mu)
    ve_td = fa.value_error(X, w_td, v, mu)
    assert ve_best <= ve_td * (1 + 1e-9) and ve_td < 1.05 * ve_best       # 光滑真值：TD 与最小几乎一样
    # 低阶（良态）时与直接解 A w = b 一致
    X5 = fa.polynomial_features(1000, 5)
    A = X5.T @ (mu[:, None] * (X5 - P @ X5))
    b = X5.T @ (mu * r)
    assert np.allclose(fa.td_fixed_point(X5, P, r, mu), np.linalg.solve(A, b), atol=1e-8)


def test_mc_converges_to_best_and_td_to_fixed_point(small_walk):
    """小步长长时间跑：梯度 MC 的权重接近最小 VE 解，半梯度 TD 的权重接近 TD 不动点（两者不同）。"""
    env, P, r, v, mu = small_walk
    X = fa.aggregation_features(env.n, 4)
    w_best = fa.best_weights(X, v, mu)
    w_td = fa.td_fixed_point(X, P, r, mu)
    assert np.linalg.norm(w_best - w_td) > 0.05
    res = {}
    for m in ("mc", "td"):
        ws = []
        for seed in range(3):
            ws.append(fa.run_prediction(env, X, m, 0.002, 3000, seed, v, mu, eval_every=3000)["w"])
        res[m] = np.mean(ws, axis=0)
    assert np.linalg.norm(res["mc"] - w_best) < 0.4 * np.linalg.norm(w_best - w_td)
    assert np.linalg.norm(res["td"] - w_td) < 0.4 * np.linalg.norm(w_best - w_td)


def test_prediction_reduces_value_error_and_detects_divergence():
    env = fa.RandomWalk(1000, 100)
    v, mu = env.true_values(), env.on_policy_distribution()
    X = fa.tile_features_1d(1000, 10)
    out = fa.run_prediction(env, X, "td", 0.03, 300, 0, v, mu, eval_every=100)
    assert out["ve"][-1] < 0.1 * out["ve"][0] and not out["diverged"]
    bad = fa.run_prediction(env, fa.polynomial_features(1000, 5), "td", 1.0, 200, 1, v, mu, eval_every=50)
    assert bad["diverged"] and np.isinf(bad["ve"][-1])


# ----------------------------------------------------------------------------- 山地车
def test_mountain_car_matches_gymnasium():
    gym = pytest.importorskip("gymnasium")
    g = gym.make("MountainCar-v0").unwrapped
    m = fa.MountainCar()
    rng = np.random.default_rng(0)
    for ep in range(3):
        g.reset(seed=ep)
        m.set_state(*g.state)
        for t in range(300):
            a = int(rng.integers(3)) if t % 40 < 25 else 2
            _, r, term, _, _ = g.step(a)
            (p, vel), r2, term2 = m.step(a)
            assert abs(g.state[0] - p) < 1e-12 and abs(g.state[1] - vel) < 1e-12
            assert r == r2 and term == term2
            if term:
                break


def test_tile_coder_2d():
    tc = fa.make_mc_tilecoder(8, 8)
    assert tc.n_features == 8 * 9 * 9
    rng = np.random.default_rng(0)
    for _ in range(500):
        x, y = rng.uniform(-1.2, 0.6), rng.uniform(-0.07, 0.07)
        idx = np.array(tc.indices(x, y))
        assert len(set(idx)) == 8 and idx.min() >= 0 and idx.max() < tc.n_features
        assert np.all(idx // 81 == np.arange(8))                 # 每层各一个
    a, b = set(tc.indices(-0.5, 0.0)), set(tc.indices(-0.49, 0.001))
    c = set(tc.indices(0.3, 0.06))
    assert len(a & b) >= 5 and len(a & c) == 0                   # 近处共享、远处不共享（泛化是局部的）
    assert tc.indices(0.6, 0.07)                                 # 边界不越界


def test_sarsa_learns_mountain_car():
    out = fa.sarsa_mountain_car(8, 8, 0.5, 60, seed=3)
    steps = out["steps"]
    assert steps[-10:].mean() < 300 and steps[-10:].mean() < 0.5 * steps[:3].mean()
    roll = fa.greedy_rollout(out["w"], 8, 8)
    assert roll["reached"] and len(roll["act"]) < 400
    # cost-to-go 在终点附近最小、在谷底静止处较大
    ctg = fa.cost_to_go_grid(out["w"], fa.make_mc_tilecoder(8, 8), 16)
    assert ctg[8:, -1].mean() < ctg[7:9, 5:7].mean()


def test_sarsa_is_reproducible():
    a = fa.sarsa_mountain_car(4, 8, 0.5, 5, seed=1)
    b = fa.sarsa_mountain_car(4, 8, 0.5, 5, seed=1)
    assert np.array_equal(a["steps"], b["steps"]) and np.array_equal(a["w"], b["w"])


# ----------------------------------------------------------------------------- Baird
def test_baird_features():
    X = fa.baird_features("linear")
    w = np.arange(1, 9, dtype=float)
    v = X @ w
    assert np.allclose(v[:6], 2 * w[:6] + w[7]) and v[6] == w[6] + 2 * w[7]
    assert np.linalg.matrix_rank(X) == 7                     # 8 个权重、7 个状态：表达能力足够表示真值 0


def test_baird_offpolicy_td_diverges_and_triad_breakers_do_not():
    ex = fa.baird_expected("linear", "off", 0.99, "td", n_steps=1000)
    assert np.linalg.eigvals(ex["A"]).real.min() < 0         # A 不再"正定" → 期望更新不稳定
    assert np.linalg.norm(ex["W"][-1]) > 20 * np.linalg.norm(ex["W"][0])
    assert np.all(np.diff(np.linalg.norm(ex["W"][500:], axis=1)) > 0)   # 后段单调增长
    # 去掉任何一角都不发散
    for kind, dist, g, algo in [("tabular", "off", 0.99, "td"),     # 去掉函数逼近
                                ("linear", "on", 0.99, "td"),       # 去掉离策略
                                ("linear", "off", 0.0, "td"),       # 去掉 bootstrap
                                ("linear", "off", 0.99, "tdc")]:    # 换成真梯度方法
        r = fa.baird_expected(kind, dist, g, algo, n_steps=1000, alpha=0.01 if algo == "td" else 0.005)
        assert np.linalg.norm(r["W"][-1]) < 3 * np.linalg.norm(r["W"][0]), (kind, dist, g, algo)
    # 同策略时下方状态（唯一被更新的）价值趋于真值 0
    on = fa.baird_expected("linear", "on", 0.9, "td", n_steps=2000)
    assert abs(fa.baird_features() [6] @ on["W"][-1]) < 0.5


def test_baird_sampled_update_is_unbiased():
    """离策略采样更新 αρδx 的期望 = 期望更新 α Xᵀ D_μ (γ P_π X w − X w)（重要性采样无偏）。"""
    X = fa.baird_features("linear")
    w = fa.baird_w0("linear")
    gamma = 0.99
    expected = X.T @ (fa.MU_BEHAVIOR * (gamma * fa.P_TARGET @ X @ w - X @ w))
    rng = np.random.default_rng(0)
    n = 200000
    s = rng.integers(7, size=n)
    solid = rng.random(n) < 1 / 7
    s2 = np.where(solid, 6, rng.integers(6, size=n))
    rho = np.where(solid, 7.0, 0.0)
    delta = gamma * X[s2] @ w - X[s] @ w
    inc = (rho * delta)[:, None] * X[s]
    se = inc.std(0) / np.sqrt(n)
    assert np.all(np.abs(inc.mean(0) - expected) < 4 * se + 1e-9)
    # 再用实现本身 baird_sampled 核对：从 w0 出发走 1 步（起点均匀随机），alpha = 1 时增量就是 ρδx
    incs = np.array([np.diff(fa.baird_sampled("linear", "off", gamma, "td", seed, n_steps=1, alpha=1.0), axis=0)[0]
                     for seed in range(20000)])
    se2 = incs.std(0) / np.sqrt(len(incs))
    assert np.all(np.abs(incs.mean(0) - expected) < 4 * se2 + 1e-9)


def test_baird_sampled_offpolicy_diverges():
    norms = [np.linalg.norm(fa.baird_sampled("linear", "off", 0.99, "td", s, n_steps=2000)[-1]) for s in range(3)]
    assert min(norms) > 50


def test_two_state_example():
    w = fa.two_state_example(10.0, 0.1, 0.9, 10)
    assert w[1] == pytest.approx(10.8) and w[-1] == pytest.approx(10 * 1.08 ** 10)
    assert fa.two_state_example(10.0, 0.1, 0.4, 10)[-1] < 10      # γ < 0.5 时收缩
