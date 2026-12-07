"""第 06 课测试：n 步回报、λ-回报、资格迹的关键性质（不是只测"能跑"）。"""
import numpy as np
import pytest

from rlcourse.algos.nstep import (
    WindyGridWorld, episodes_vs_steps, first_episode_credit, greedy_path, lambda_returns,
    lambda_weights, nstep_return, nstep_return_moments, nstep_sarsa, nstep_td_episode,
    offline_lambda_return_episode, random_walk_episode, random_walk_episodes,
    random_walk_true_values, run_prediction, sample_lambda_return_stats, sarsa_lambda,
    td_lambda_episode, trace_demo,
)

N = 19


def _mc_return(rewards, t, gamma):
    return sum(gamma ** (i - t) * rewards[i] for i in range(t, len(rewards)))


def test_true_values_satisfy_bellman():
    v = random_walk_true_values(N)
    for i in range(1, N + 1):
        r_left = -1.0 if i == 1 else 0.0
        r_right = 1.0 if i == N else 0.0
        rhs = 0.5 * (r_left + v[i - 1]) + 0.5 * (r_right + v[i + 1])
        assert abs(v[i] - rhs) < 1e-12


def test_nstep_return_endpoints():
    rng = np.random.default_rng(0)
    V = rng.normal(size=N + 2)
    V[0] = V[-1] = 0.0
    states, rewards = random_walk_episode(rng, N)
    T, g = len(rewards), 0.9
    for t in [0, T // 2, T - 1]:
        # n = 1：TD(0) 目标
        one = rewards[t] + (g * V[states[t + 1]] if t + 1 < T else 0.0)
        assert abs(nstep_return(V, states, rewards, t, 1, g) - one) < 1e-12
        # n ≥ T - t：MC 回报
        assert abs(nstep_return(V, states, rewards, t, T, g) - _mc_return(rewards, t, g)) < 1e-12


def test_nstep_td_large_n_equals_constant_alpha_mc():
    eps = random_walk_episodes(3, 5, N)
    V1 = np.zeros(N + 2)
    V2 = np.zeros(N + 2)
    for states, rewards in eps:
        nstep_td_episode(V1, states, rewards, 10_000, 0.1)
        for t in range(len(rewards)):            # 每次访问 MC，按时间顺序更新
            s = states[t]
            V2[s] += 0.1 * (_mc_return(rewards, t, 1.0) - V2[s])
    assert np.allclose(V1, V2, atol=1e-12)


@pytest.mark.parametrize("n", [2, 3, 5])
def test_nstep_td_matches_reference_for_intermediate_n(n):
    """中间的 n：与"按 τ 顺序、每次用当前 V 算 G_{τ:τ+n} 再更新"的直接实现逐位相同（检查推迟与 off-by-one）。"""
    eps = random_walk_episodes(5, 5, N)
    V1, V2 = np.zeros(N + 2), np.zeros(N + 2)
    for states, rewards in eps:
        nstep_td_episode(V1, states, rewards, n, 0.2, 0.9)
        for tau in range(len(rewards)):
            s = states[tau]
            V2[s] += 0.2 * (nstep_return(V2, states, rewards, tau, n, 0.9) - V2[s])
    assert np.allclose(V1, V2, atol=1e-12) and np.any(V1 != 0)


def test_nstep_td_n1_equals_td0_equals_td_lambda0():
    eps = random_walk_episodes(4, 5, N)
    Va, Vb, Vc = np.zeros(N + 2), np.zeros(N + 2), np.zeros(N + 2)
    for states, rewards in eps:
        nstep_td_episode(Va, states, rewards, 1, 0.3)
        td_lambda_episode(Vb, states, rewards, 0.0, 0.3)
        for t in range(len(rewards)):
            s, s2 = states[t], states[t + 1]
            target = rewards[t] + (0.0 if t + 1 == len(rewards) else Vc[s2])
            Vc[s] += 0.3 * (target - Vc[s])
    assert np.allclose(Va, Vc, atol=1e-12) and np.allclose(Vb, Vc, atol=1e-12)


@pytest.mark.parametrize("lam", [0.0, 0.3, 0.8, 1.0])
def test_lambda_return_is_weighted_sum_of_nstep_returns(lam):
    rng = np.random.default_rng(1)
    V = rng.normal(size=N + 2)
    V[0] = V[-1] = 0.0
    states, rewards = random_walk_episode(rng, N)
    g, T = 0.95, len(rewards)
    G = lambda_returns(V, states, rewards, lam, g)
    for t in [0, 5, T - 1]:
        w = lambda_weights(lam, T - t)
        assert abs(w.sum() - 1.0) < 1e-12
        rets = [nstep_return(V, states, rewards, t, n, g) for n in range(1, T - t + 1)]
        assert abs(G[t] - float(np.dot(w, rets))) < 1e-10
    if lam == 1.0:
        assert abs(G[0] - _mc_return(rewards, 0, g)) < 1e-12


@pytest.mark.parametrize("lam", [0.0, 0.5, 0.9, 1.0])
def test_forward_view_equals_backward_view_offline(lam):
    """离线 λ-回报（前向）与离线 TD(λ) + 累积迹（后向）逐位相等。"""
    rng = np.random.default_rng(7)
    for _ in range(5):
        V = rng.normal(size=N + 2)
        V[0] = V[-1] = 0.0
        states, rewards = random_walk_episode(rng, N)
        Vf = offline_lambda_return_episode(V.copy(), states, rewards, lam, 0.1, 0.9, sequential=False)
        Vb = td_lambda_episode(V.copy(), states, rewards, lam, 0.1, 0.9, "accumulating", online=False)
        assert np.allclose(Vf, Vb, atol=1e-10)


def test_td_lambda_converges_to_true_values():
    eps = random_walk_episodes(11, 400, N)
    v_true = random_walk_true_values(N)
    for method in ["td_acc", "td_rep", "lambda_return"]:
        err = run_prediction(method, eps, 0.8, 0.02)
        assert err[-1] < 0.08, (method, err[-1])
        assert err[-1] < err[0]


def test_exact_nstep_moments_match_sampling_and_bias_structure():
    v_true = random_walk_true_values(N)
    start = 14
    # V 准确时，任意 n 的 n 步回报都无偏（贝尔曼一致性）；n 越大方差越大
    vars_ = []
    for n in [1, 2, 4, 8, 16, 64]:
        m, var = nstep_return_moments(v_true, start, n, N)
        assert abs(m - v_true[start]) < 1e-12
        vars_.append(var)
    assert all(np.diff(vars_) > 0)
    # V 全 0 时偏差随 n 单调变小，n 很大时趋于 0（MC 无偏）
    V0 = np.zeros(N + 2)
    bias = [abs(nstep_return_moments(V0, start, n, N)[0] - v_true[start]) for n in [1, 4, 16, 64, 4000]]
    assert all(np.diff(bias) <= 1e-12) and bias[2] < bias[0] and bias[-1] < 1e-6
    # 与抽样对照：λ=0 即 1 步回报，λ=1 即 MC 回报
    V = 0.5 * v_true
    means, variances = sample_lambda_return_stats(V, start, [0.0, 1.0], 4000, seed=0, n_states=N)
    m1, v1 = nstep_return_moments(V, start, 1, N)
    mT, vT = nstep_return_moments(V, start, 10_000, N)
    assert abs(means[0] - m1) < 4 * np.sqrt(v1 / 4000) + 1e-9
    assert abs(means[1] - mT) < 4 * np.sqrt(vT / 4000)
    assert abs(variances[0] - v1) < 0.15 * v1 + 1e-9


def test_windy_gridworld_shortest_path():
    env = WindyGridWorld()
    assert env.shortest_path_length() == 15


def test_sarsa_lambda0_equals_one_step_sarsa():
    env = WindyGridWorld()
    Q1, e1, _ = sarsa_lambda(env, 0.0, 0.5, 3000, seed=5, trace="accumulating")
    Q2, e2, _ = nstep_sarsa(env, 1, 0.5, 3000, seed=5)
    assert np.allclose(Q1, Q2, atol=1e-10)
    assert np.array_equal(e1, e2)


def test_sarsa_lambda_learns_windy_and_is_faster_early():
    env = WindyGridWorld()
    last, ep8, ep0 = [], [], []
    for seed in range(4):
        _, ends, lengths = sarsa_lambda(env, 0.8, 0.5, 4000, seed=seed, trace="replacing")
        last.append(lengths[-20:].mean())
        ep8.append(episodes_vs_steps(ends, np.array([2000]))[0])
        _, ends0, _ = sarsa_lambda(env, 0.0, 0.5, 2000, seed=seed)
        ep0.append(episodes_vs_steps(ends0, np.array([2000]))[0])
    assert np.mean(last) < 26                   # ε=0.1 下接近最短 15 步（随机动作会多绕几步）
    assert np.mean(ep8) > 1.5 * np.mean(ep0)    # 资格迹：前 2000 步完成的 episode 明显更多


def test_accumulating_traces_blow_up_with_large_alpha():
    """累积迹在来回绕圈时会累加到 > 1，大 α、大 λ 下学习崩溃；替换迹不会。"""
    env = WindyGridWorld()
    acc = [len(sarsa_lambda(env, 0.95, 0.5, 3000, seed=s, trace="accumulating")[1]) for s in range(3)]
    rep = [len(sarsa_lambda(env, 0.95, 0.5, 3000, seed=s, trace="replacing")[1]) for s in range(3)]
    assert np.mean(rep) > 5 * max(np.mean(acc), 1)


def test_credit_assignment_shapes():
    env = WindyGridWorld()
    path, acts, dq1, dl0 = first_episode_credit(env, seed=0, n=1, lam=0.0)
    assert np.count_nonzero(dq1) == 1 and np.allclose(dq1, dl0)
    _, _, dq4, dl9 = first_episode_credit(env, seed=0, n=4, lam=0.9)
    assert 1 <= np.count_nonzero(dq4) <= 4
    assert dl9.max() == 1.0 and np.count_nonzero(dl9) > np.count_nonzero(dq4)


def test_trace_demo_accumulating_vs_replacing():
    acc, rep = trace_demo([2, 3, 4], 10, 0.5)
    assert np.isclose(acc[4], 1 + 0.5 + 0.25) and rep[4] == 1.0
    assert np.isclose(acc[6], acc[4] * 0.25) and np.all(rep <= 1.0)


def test_episodes_vs_steps():
    ends = np.array([10, 25, 30])
    assert episodes_vs_steps(ends, np.array([0, 10, 29, 30, 100])).tolist() == [0, 1, 2, 3, 3]
