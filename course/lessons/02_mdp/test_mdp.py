"""第 02 课测试：贝尔曼方程的精确解、迭代解、最优方程、回报的定义、跟车 MDP 的折扣交点。"""
import numpy as np
import pytest

from rlcourse.algos.mdp import (HAND_POLICY_PARKING, discounted_return, evaluate_exact,
                                evaluate_iterative, expectation_residual, following_values,
                                greedy_actions, grid_mdp, make_following_mdp, optimality_residual,
                                policy_deterministic, policy_from_text, policy_matrices,
                                policy_random, q_from_v, sample_returns, value_iteration)
from rlcourse.envs import GridWorld, LAYOUTS


def parking(slip=0.2, **kw):
    kw.setdefault("pit_reward", -20.0)
    return GridWorld(LAYOUTS["parking"], pit_terminal=True, slip=slip, **kw)


def test_policy_matrices_are_stochastic():
    env = parking()
    T, R, act = grid_mdp(env)
    P, Rp = policy_matrices(T, R, policy_random(env.n_states))
    assert np.allclose(P.sum(axis=1), 1.0)
    # 随机策略在 (3,5) 格：上 / 右(撞墙) / 下(禁停) / 左，打滑 0.2 → 期望奖励可以手算
    s = env.to_s(3, 5)
    # 向下：0.8 掉进禁停(-20)，各 0.1 滑向左(-1)/右(撞墙,-1)；向左：0.1 滑向下(-20)；向右：撞墙 0.8，0.1 滑向下(-20)；向上：不会滑进禁停
    expected = 0.25 * ((-1) + (0.8 * -20 + 0.2 * -1) + (0.9 * -1 + 0.1 * -20) + (0.9 * -1 + 0.1 * -20))
    assert Rp[s] == pytest.approx(expected)


@pytest.mark.parametrize("gamma", [0.5, 0.9, 0.99])
@pytest.mark.parametrize("which", ["random", "hand"])
def test_exact_solution_satisfies_bellman_expectation(gamma, which):
    env = parking()
    T, R, act = grid_mdp(env)
    pi = policy_random(env.n_states) if which == "random" else policy_from_text(env, HAND_POLICY_PARKING)
    V = evaluate_exact(T, R, pi, gamma, act)
    assert expectation_residual(T, R, pi, V, gamma, act) < 1e-9
    assert np.all(V[~act] == 0.0)
    # V = Σ_a π(a|s) Q(s,a)
    Q = q_from_v(T, R, V, gamma)
    assert np.allclose((pi * Q).sum(axis=1)[act], V[act], atol=1e-9)


def test_iterative_matches_exact_and_contracts_at_rate_gamma():
    env = parking(slip=0.1)
    T, R, act = grid_mdp(env)
    pi = policy_random(env.n_states)
    gamma = 0.9
    V = evaluate_exact(T, R, pi, gamma, act)
    Vi, n, deltas, errors = evaluate_iterative(T, R, pi, gamma, tol=1e-12, V_exact=V)
    assert np.max(np.abs(Vi - V)) < 1e-9
    # 压缩：每一轮误差至少缩小到 γ 倍
    ratios = errors[1:] / np.maximum(errors[:-1], 1e-300)
    assert np.all(ratios[errors[:-1] > 1e-9] <= gamma + 1e-9)
    # 误差上界 γ^k ||V||（V_0 = 0）
    k = np.arange(1, len(errors) + 1)
    assert np.all(errors <= gamma ** k * np.max(np.abs(V)) + 1e-9)


def test_deterministic_grid_known_values():
    """4×4 网格、无打滑、每步 -1：V*(s) = -(1-γ^d)/(1-γ)，d = 到终点的曼哈顿距离。"""
    env = GridWorld(LAYOUTS["basic4x4"], step_reward=-1.0, slip=0.0)
    T, R, act = grid_mdp(env)
    for gamma in [0.9, 1.0]:
        V, acts, _ = value_iteration(T, R, gamma)
        for s in np.flatnonzero(act):
            r, c = env.to_rc(s)
            d = (3 - r) + (3 - c)
            want = -d if gamma == 1.0 else -(1 - gamma ** d) / (1 - gamma)
            assert V[s] == pytest.approx(want, abs=1e-8)
    assert V[env.start] == pytest.approx(-6.0)


def test_optimal_value_dominates_every_policy():
    env = parking(slip=0.2)
    T, R, act = grid_mdp(env)
    gamma = 0.95
    Vstar, acts, _ = value_iteration(T, R, gamma)
    assert optimality_residual(T, R, Vstar, gamma, act) < 1e-8
    # 对 V* 贪心得到的策略，按期望方程精确评估，应正好等于 V*
    V_greedy = evaluate_exact(T, R, policy_deterministic(acts), gamma, act)
    assert np.allclose(V_greedy, Vstar, atol=1e-7)
    rng = np.random.default_rng(0)
    pols = [policy_random(env.n_states), policy_from_text(env, HAND_POLICY_PARKING)]
    pols += [policy_deterministic(rng.integers(4, size=env.n_states)) for _ in range(5)]
    for pi in pols:
        V = evaluate_exact(T, R, pi, gamma, act)
        assert np.all(V <= Vstar + 1e-8)
    # 期望方程的解不满足最优方程（随机策略不是最优的）
    V_rand = evaluate_exact(T, R, pols[0], gamma, act)
    assert optimality_residual(T, R, V_rand, gamma, act) > 0.1


def test_discounted_return_by_hand():
    assert discounted_return([-1, -1, -1], 0.9) == pytest.approx(-1 - 0.9 - 0.81)
    assert discounted_return([0] * 5 + [-10], 0.5) == pytest.approx(-10 * 0.5 ** 5)
    assert discounted_return([1, 2, 3], 0.0) == pytest.approx(1.0)


def test_monte_carlo_mean_matches_exact_value():
    """统计检验：样本平均回报与精确 V^π(S) 的差 < 4 个标准误。"""
    env = parking(slip=0.2)
    T, R, act = grid_mdp(env)
    gamma = 0.9
    pi = policy_from_text(env, HAND_POLICY_PARKING)
    V = evaluate_exact(T, R, pi, gamma, act)
    G = sample_returns(env, pi, gamma, 3000, seed=1)
    se = G.std(ddof=1) / np.sqrt(len(G))
    assert abs(G.mean() - V[env.start]) < 4 * se
    assert se > 0  # 打滑让回报真的有随机性
    # 从另一个状态出发也成立
    s = env.to_s(3, 4)
    G2 = sample_returns(env, policy_random(env.n_states), gamma, 1500, seed=2, start=s)
    V2 = evaluate_exact(T, R, policy_random(env.n_states), gamma, act)
    assert abs(G2.mean() - V2[s]) < 4 * G2.std(ddof=1) / np.sqrt(len(G2))


def test_gamma_one_with_looping_policy_is_singular():
    """γ = 1 且策略永远到不了终点：I - P^π 奇异，迭代值线性发散。"""
    env = GridWorld(LAYOUTS["parking"], pit_reward=-20.0, pit_terminal=True, slip=0.0)
    T, R, act = grid_mdp(env)
    up = policy_deterministic(np.zeros(env.n_states, dtype=int))
    with pytest.raises(np.linalg.LinAlgError):
        evaluate_exact(T, R, up, 1.0, act)
    V, n, deltas, _ = evaluate_iterative(T, R, up, 1.0, max_iter=200)
    assert n == 200 and V[env.start] == pytest.approx(-200.0)
    assert evaluate_exact(T, R, up, 0.99, act)[env.start] == pytest.approx(-100.0)


def test_following_mdp_discount_crossover():
    T, R = make_following_mdp()
    assert np.allclose(T.sum(axis=2), 1.0)
    out, cross = following_values([0.3, 0.9])
    keep, brake = out["一直保持车速"], out["偏近就提前轻刹"]
    assert keep[0, 1] > brake[0, 1]          # 短视（γ=0.3）：觉得不刹车更划算
    assert keep[1, 1] < brake[1, 1]          # 看得远（γ=0.9）：提前轻刹更好
    assert 0.3 < cross < 0.9
    # 交点处两者相等
    from rlcourse.algos.mdp import FOLLOW_POLICIES
    v1 = evaluate_exact(T, R, FOLLOW_POLICIES["一直保持车速"], cross)[1]
    v2 = evaluate_exact(T, R, FOLLOW_POLICIES["偏近就提前轻刹"], cross)[1]
    assert v1 == pytest.approx(v2, abs=1e-8)


def test_greedy_tie_break_is_stable():
    Q = np.array([[1.0, 1.0 - 1e-12, 0.0], [0.0, 2.0, 2.0]])
    assert list(greedy_actions(Q)) == [0, 1]


def _reaches_goal(env, acts):
    s, steps = env.start, 0
    while not env.terminal[s] and steps < 100:
        s = max(env.P[s][int(acts[s])], key=lambda o: o[0])[1]
        steps += 1
    return env.cell(s) == "G", steps


def test_survival_reward_flips_with_gamma():
    """每步 +1、停好 +10：γ < 10/11 时最优策略停车，γ 更大时“永远开下去”（V(起点) = 1/(1-γ)）。"""
    kw = dict(step_reward=1.0, goal_reward=10.0, pit_reward=-20.0)
    for gamma, should_park in [(0.9, True), (0.95, False)]:
        env = GridWorld(LAYOUTS["parking"], pit_terminal=True, slip=0.1, **kw)
        T, R, act = grid_mdp(env)
        V, acts, _ = value_iteration(T, R, gamma)
        parks, _ = _reaches_goal(env, acts)
        assert parks == should_park
        if not should_park:
            assert V[env.start] == pytest.approx(1 / (1 - gamma), abs=1e-6)
    # 标准奖励：最优路线 18 步
    env = GridWorld(LAYOUTS["parking"], pit_terminal=True, slip=0.0, pit_reward=-20.0)
    T, R, act = grid_mdp(env)
    _, acts, _ = value_iteration(T, R, 0.95)
    assert _reaches_goal(env, acts) == (True, 18)


def test_following_brake_policy_matches_hand_solution():
    """正文第 7 步的手算：V_安全 = -0.36/0.118，V_偏近 = -2 + 0.9 V_安全，V_危险 = -10 + 0.9 V_偏近。"""
    from rlcourse.algos.mdp import FOLLOW_POLICIES
    T, R = make_following_mdp()
    V = evaluate_exact(T, R, FOLLOW_POLICIES["偏近就提前轻刹"], 0.9)
    vs = -0.36 / (1 - 0.72 - 0.162)
    assert V[0] == pytest.approx(vs)
    assert V[1] == pytest.approx(-2 + 0.9 * vs)
    assert V[2] == pytest.approx(-10 + 0.9 * (-2 + 0.9 * vs))
