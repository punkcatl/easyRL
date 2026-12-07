"""第 03 课测试：用已知答案和理论性质验证 DP 算法（不是只测"能跑"）。"""
import numpy as np
import pytest

from rlcourse.algos import dynamic_programming as dp
from rlcourse.envs import GridWorld, LAYOUTS, make_cliff

# Sutton & Barto 例 4.1：随机策略在 γ=1 下的真值（图 4.1 右下角）
SUTTON_41 = np.array([[0, -14, -20, -22],
                      [-14, -18, -20, -20],
                      [-20, -20, -18, -14],
                      [-22, -20, -14, 0]], dtype=float)


def grid41():
    return dp.from_gridworld(GridWorld(["GS..", "....", "....", "...G"], step_reward=-1.0))


def parking(slip=0.1):
    return GridWorld(LAYOUTS["parking"], pit_reward=-20.0, pit_terminal=True, slip=slip)


def test_policy_evaluation_matches_sutton_example_4_1():
    mdp = grid41()
    pi = dp.uniform_policy(mdp)
    V, sweeps, deltas = dp.policy_evaluation(mdp, pi, 1.0, theta=1e-10)
    assert np.allclose(V.reshape(4, 4), SUTTON_41, atol=1e-6)
    assert np.allclose(dp.evaluate_exact(mdp, pi, 1.0).reshape(4, 4), SUTTON_41, atol=1e-9)
    assert deltas[-1] < 1e-10
    # 第 2 次扫描后，紧挨终点的格子是 −1.75（教材图 4.1 显示为 −1.7）
    _, _, _, hist = dp.policy_evaluation(mdp, pi, 1.0, theta=0.0, max_sweeps=3, record=True)
    assert hist[2][1] == pytest.approx(-1.75)
    assert hist[1][5] == pytest.approx(-1.0)


def test_iterative_and_exact_evaluation_agree_with_slip_and_stochastic_policy():
    env = parking(0.2)
    mdp = dp.from_gridworld(env)
    rng = np.random.default_rng(0)
    pi = rng.dirichlet(np.ones(4), size=mdp.n_states)
    V_it, _, _ = dp.policy_evaluation(mdp, pi, 0.9, theta=1e-12)
    V_ex = dp.evaluate_exact(mdp, pi, 0.9)
    assert np.max(np.abs(V_it - V_ex)) < 1e-9
    # 贝尔曼期望方程残差为 0
    assert np.max(np.abs(dp.bellman_expectation(mdp, V_ex, pi, 0.9) - V_ex)[mdp.valid & ~mdp.terminal]) < 1e-9
    assert np.allclose(dp.evaluate_sparse(mdp, pi, 0.9)[mdp.valid], V_ex[mdp.valid], atol=1e-9)


def test_bellman_optimality_operator_is_gamma_contraction():
    mdp = dp.from_gridworld(parking(0.2))
    rng = np.random.default_rng(1)
    for gamma in (0.5, 0.9, 0.99):
        for _ in range(20):
            V, U = rng.normal(0, 30, mdp.n_states), rng.normal(0, 30, mdp.n_states)
            V[mdp.terminal] = U[mdp.terminal] = 0.0
            lhs = np.max(np.abs(dp.bellman_optimality(mdp, V, gamma) - dp.bellman_optimality(mdp, U, gamma)))
            assert lhs <= gamma * np.max(np.abs(V - U)) + 1e-9


def test_value_and_policy_iteration_agree_and_satisfy_bellman_optimality():
    for env, gamma in ((parking(0.1), 0.95), (make_cliff(slip=0.1), 0.9), (parking(0.0), 0.99)):
        mdp = dp.from_gridworld(env)
        V_vi, pi_vi, _ = dp.value_iteration(mdp, gamma, theta=1e-11)
        V_pi, pi_pi, hist = dp.policy_iteration(mdp, gamma, theta=1e-12)
        assert dp.bellman_residual(mdp, V_vi, gamma) < 1e-10
        assert np.max(np.abs(V_vi - V_pi)) < 1e-8
        # 两种算法给出的策略都是最优的：精确评估它们，价值等于 V*
        for pi in (pi_vi, pi_pi):
            assert np.max(np.abs(dp.evaluate_exact(mdp, pi, gamma) - V_vi)[mdp.valid]) < 1e-7
        # 策略迭代停下时，策略对自己的价值是贪心的
        assert np.array_equal(dp.greedy_policy(mdp, V_pi, gamma, old=pi_pi), pi_pi)
        assert len(hist) < 30


def test_policy_improvement_theorem_monotone():
    mdp = dp.from_gridworld(parking(0.2))
    _, _, hist = dp.policy_iteration(mdp, 0.95, theta=1e-12, pi0=np.zeros(mdp.n_states, dtype=int))
    Vs = np.array([dp.evaluate_exact(mdp, h["pi"], 0.95) for h in hist])
    assert len(hist) >= 5
    assert np.all(np.diff(Vs, axis=0) >= -1e-9)           # 每个状态都不变差
    assert np.all(Vs[-1] - Vs[0] >= -1e-9) and (Vs[-1] - Vs[0]).max() > 1.0


def test_modified_policy_iteration_m1_is_value_iteration_and_large_m_matches_pi():
    mdp = dp.from_gridworld(parking(0.1))
    V1, pi1, it1, sw1 = dp.modified_policy_iteration(mdp, 0.95, 1, theta=1e-8)
    V_vi, pi_vi, d = dp.value_iteration(mdp, 0.95, theta=1e-8)
    assert it1 == sw1 == len(d)
    assert np.allclose(V1, V_vi)
    V_star, _, _ = dp.value_iteration(mdp, 0.95, theta=1e-12)
    for m in (3, 10, 1000):
        Vm, _, it, sw = dp.modified_policy_iteration(mdp, 0.95, m, theta=1e-9)
        assert np.max(np.abs(Vm - V_star)) < 1e-6
        assert sw >= it


def test_inplace_value_iteration_converges_to_same_fixed_point():
    mdp = dp.from_gridworld(parking(0.1))
    V_star, _, _ = dp.value_iteration(mdp, 0.95, theta=1e-12)
    for order in ("forward", "backward", "random"):
        V, deltas = dp.value_iteration_inplace(mdp, 0.95, order, theta=1e-11, rng=np.random.default_rng(0))
        assert np.max(np.abs(V - V_star)) < 1e-8
    # 悲观初值下，倒序（从终点那头开始扫）在无打滑的停车场上比同步版少用很多扫描
    det = dp.from_gridworld(parking(0.0))
    V0 = np.full(det.n_states, -100.0)
    _, _, d_sync = dp.value_iteration(det, 0.95, theta=1e-10, V0=V0)
    _, d_back = dp.value_iteration_inplace(det, 0.95, "backward", theta=1e-10, V0=V0)
    assert len(d_back) < len(d_sync) / 2


def test_gamma_and_slip_change_optimal_route_on_icy_road():
    layout = ["........", ".######.", "S......G", "XXXXXXXX"]

    def route(gamma, slip):
        env = GridWorld(layout, step_reward=0.0, goal_reward=10.0, pit_reward=0.0, pit_terminal=True, slip=slip)
        mdp = dp.from_gridworld(env)
        _, pi, _ = dp.value_iteration(mdp, gamma, theta=1e-12)
        out = dp.grid_policy_outcomes(env, pi)
        assert out["p_goal"] + out["p_pit"] == pytest.approx(1.0)
        return len(dp.most_likely_path(env, pi)) - 1, out

    assert route(0.9, 0.0)[0] == 7                         # 不打滑：走捷径
    steps_far, out_far = route(0.99, 0.2)
    steps_near, out_near = route(0.8, 0.2)
    assert steps_far == 11 and steps_near == 7             # 有远见 → 绕行；短视 → 冒险
    assert out_far["p_pit"] < 0.05 < 0.3 < out_near["p_pit"]


def test_policy_outcomes_match_monte_carlo():
    env = GridWorld(["........", ".######.", "S......G", "XXXXXXXX"], step_reward=0.0, goal_reward=10.0,
                    pit_reward=0.0, pit_terminal=True, slip=0.2, seed=0)
    pi = np.full(env.n_states, 1)                          # 一直向右：走捷径
    exact = dp.grid_policy_outcomes(env, pi)
    n, pits = 4000, 0
    for i in range(n):
        s = env.reset(seed=i)
        while True:
            s, _, term, _, _ = env.step(pi[s])
            if term:
                pits += env.cell(s) == "X"
                break
    p_hat = pits / n
    assert abs(p_hat - exact["p_pit"]) < 4 * np.sqrt(exact["p_pit"] * (1 - exact["p_pit"]) / n)


def test_stop_line_interpolation_preserves_mean_next_state():
    cfg = dp.StopLineConfig()
    mdp = dp.make_stop_line_mdp(cfg)
    assert np.allclose(mdp.prob.sum(-1), 1.0)
    sg, vg = cfg.s_grid, cfg.v_grid
    nv = len(vg)
    S = mdp.next_s // nv
    Vi = mdp.next_s % nv
    mean_s = (mdp.prob * sg[S]).sum(-1)
    mean_v = (mdp.prob * vg[Vi]).sum(-1)
    s0, v0 = np.meshgrid(sg, vg, indexing="ij")
    for j, a in enumerate(cfg.actions):
        s2, v2 = dp.stop_line_step(cfg, s0.ravel(), v0.ravel(), a)
        inside = (s2 >= sg[0]) & (s2 <= sg[-1]) & (v2 <= vg[-1])
        assert np.allclose(mean_s[inside, j], s2[inside])   # 插值的"期望"正好是真实的下一状态
        assert np.allclose(mean_v[inside, j], v2[inside])


def test_stop_line_dp_matches_discounted_lqr_in_the_interior():
    cfg = dp.StopLineConfig()
    V, pi, it = dp.solve_stop_line(cfg)
    K, P = dp.discounted_lqr(cfg)
    # DARE 不动点
    A, B = dp.double_integrator(cfg.dt)
    Q, R, g = np.diag([cfg.q_s, cfg.q_v]), np.array([[cfg.r]]), cfg.gamma
    P2 = Q + g * A.T @ P @ A - g * A.T @ P @ B @ np.linalg.solve(R + g * B.T @ P @ B, g * B.T @ P @ A)
    assert np.allclose(P, P2, atol=1e-9)
    for s, v in ((-20.0, 5.0), (-30.0, 8.0), (-40.0, 10.0), (-10.0, 3.0)):
        u_dp = dp.dp_action(cfg, V, s, v)
        u_lqr = float(-(K @ np.array([s, v]))[0])
        assert abs(u_dp - u_lqr) <= 0.3                    # 动作网格 0.25 m/s²
        x = np.array([s, v])
        assert -dp.interp_value(cfg, V, s, v) == pytest.approx(x @ P @ x, rel=0.06, abs=1.5)
    # 闭环代价几乎相同（离散化误差 < 1%）
    rd = dp.rollout_stop_line(cfg, lambda s, v: dp.dp_action(cfg, V, s, v), -60.0, 12.0, 40)
    rl = dp.rollout_stop_line(cfg, lambda s, v: float(-(K @ np.array([s, v]))[0]), -60.0, 12.0, 40)
    assert abs(rd["cost"] - rl["cost"]) / rl["cost"] < 0.01


def test_stop_line_dp_respects_line_penalty_where_lqr_overshoots():
    cfg = dp.StopLineConfig(a_min=-3.0, line_weight=10.0, ds=2.0, dv=1.0)
    V, pi, it = dp.solve_stop_line(cfg)
    K, _ = dp.discounted_lqr(cfg)
    rd = dp.rollout_stop_line(cfg, lambda s, v: dp.dp_action(cfg, V, s, v), -30.0, 12.0, 40)
    rl = dp.rollout_stop_line(cfg, lambda s, v: float(np.clip(-(K @ np.array([s, v]))[0], cfg.a_min, cfg.a_max)),
                              -30.0, 12.0, 40)
    assert rl["overshoot"] > 1.0
    assert rd["overshoot"] < 0.3
    assert rd["a"].min() >= cfg.a_min - 1e-9
