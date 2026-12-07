"""rlcourse.envs 的小测试。"""
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from rlcourse.envs import (LAYOUTS, BernoulliBandit, CarFollowingEnv, GaussianBandit, GridWorld,
                           LaneChangeEnv, acc_baseline, make_cliff)


def test_bandits():
    b = GaussianBandit(k=5, seed=0)
    assert b.optimal_action == int(np.argmax(b.q_true))
    rs = [b.pull(b.optimal_action) for _ in range(2000)]
    assert abs(np.mean(rs) - b.q_true[b.optimal_action]) < 0.1
    bb = BernoulliBandit([0.1, 0.9], seed=0)
    assert bb.optimal_action == 1 and bb.pull(1) in (0.0, 1.0)


@pytest.mark.parametrize("name", list(LAYOUTS))
@pytest.mark.parametrize("slip", [0.0, 0.2])
def test_gridworld_model_is_stochastic_matrix(name, slip):
    env = GridWorld(LAYOUTS[name], slip=slip)
    T, R = env.matrices()
    np.testing.assert_allclose(T.sum(axis=2), 1.0)
    assert env.terminal.any()


def test_gridworld_step_matches_model():
    env = GridWorld("basic4x4")
    s = env.reset(seed=0)
    s2, r, done, trunc, _ = env.step(1)  # 右
    assert s2 == env.to_s(0, 1) and r == -1.0 and not done
    env.reset()
    s2, *_ = env.step(0)                 # 上：撞墙原地
    assert s2 == env.start
    # 有打滑时：step() 的采样频率与 matrices() 给出的 T[a, s, :] 一致，平均奖励与 R[a, s] 一致
    env = GridWorld("basic4x4", slip=0.2)
    T, R = env.matrices()
    s0, a, n = env.to_s(1, 1), 1, 20000
    env.reset(seed=0)
    counts, rsum = np.zeros(env.n_states), 0.0
    for _ in range(n):
        env.s, env.t = s0, 0
        s2, r, *_ = env.step(a)
        counts[s2] += 1
        rsum += r
    se = np.sqrt(T[a, s0] * (1 - T[a, s0]) / n)
    assert np.all(np.abs(counts / n - T[a, s0]) <= 5 * se + 1e-12)
    assert rsum / n == pytest.approx(R[a, s0], abs=0.05)


def test_cliff_rules():
    env = make_cliff()
    env.reset()
    s2, r, done, _, _ = env.step(1)      # 从起点右移掉崖
    assert r == -100.0 and s2 == env.start and not done
    # 沿最上方绕行到终点：上 3 次、右 11 次、下 3 次
    env.reset()
    total, done = 0.0, False
    for a in [0] * 3 + [1] * 11 + [2] * 3:
        _, r, done, _, _ = env.step(a)
        total += r
    assert done and total == -17.0


def test_value_iteration_basic4x4():
    """γ=1 的 4x4 网格：最优价值 = -(到终点的曼哈顿距离)。"""
    from rlcourse.algos._demo import value_iteration

    env = GridWorld("basic4x4")
    V, pi, _ = value_iteration(env, gamma=1.0)
    for s in range(env.n_states):
        r, c = env.to_rc(s)
        assert V[s] == pytest.approx(-((3 - r) + (3 - c)))


@pytest.mark.parametrize("env", [CarFollowingEnv(), CarFollowingEnv(discrete_actions=[-3, -1, 0, 1, 2]),
                                 LaneChangeEnv()])
def test_gym_api(env):
    check_env(env, skip_render_check=True)
    o1, _ = env.reset(seed=3)
    o2, _ = env.reset(seed=3)
    np.testing.assert_array_equal(o1, o2)


def test_car_following_baseline_is_safe():
    env = CarFollowingEnv()
    for seed in range(5):
        _, info = env.reset(seed=seed)
        for _ in range(env.horizon):
            a = acc_baseline(info["gap"], info["v_ego"], info["v_lead"])
            _, r, term, trunc, info = env.step([a])
            assert not term, "经典 ACC 基线不应碰撞"
            if trunc:
                break
        assert trunc


def test_lane_change_keep_policy_runs():
    env = LaneChangeEnv()
    env.reset(seed=0)
    n = 0
    while True:
        _, r, term, trunc, info = env.step(0)
        n += 1
        if term or trunc:
            break
    assert n > 1 and isinstance(info["lane"], int)
