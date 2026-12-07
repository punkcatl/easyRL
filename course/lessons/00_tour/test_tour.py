"""00 课程导览的测试：离散化、回报递推、奖励 = −代价、Q-learning 更新与收敛、规则基线、短训练能学会。"""
import numpy as np
import pytest

from rlcourse.algos import tour
from rlcourse.envs import acc_baseline


def test_discretize_bins():
    # e = 0、Δv = 0 -> 正中间的格子 (4, 4)
    info = {"gap": 20.0, "gap_des": 20.0, "v_lead": 15.0, "v_ego": 15.0}
    assert tour.discretize(info) == 4 * tour.N_DV + 4
    # e = -10（远小于 -8）、Δv = +5（大于 4）-> (0, 8)
    info = {"gap": 10.0, "gap_des": 20.0, "v_lead": 20.0, "v_ego": 15.0}
    assert tour.discretize(info) == 0 * tour.N_DV + 8
    assert tour.N_STATES == 81 and tour.N_ACTIONS == 5
    assert len(tour.bin_labels(tour.E_EDGES)) == tour.N_E
    c = tour.bin_centers(tour.E_EDGES)
    # 每个代表点都落在自己的区间里
    assert [int(np.searchsorted(tour.E_EDGES, x)) for x in c] == list(range(tour.N_E))


def test_discounted_return_matches_backward_recursion():
    rng = np.random.default_rng(0)
    r = rng.normal(size=40)
    for g in (0.0, 0.5, 0.9, 1.0):
        G = tour.returns_backward(r, g)
        assert G[0] == pytest.approx(tour.discounted_return(r, g), abs=1e-10)
        # 贝尔曼式的递推关系：G_t = r_{t+1} + γ G_{t+1}
        assert np.allclose(G[:-1], r[:-1] + g * G[1:])
    assert tour.discounted_return([3.0, 5.0], 0.0) == 3.0
    assert tour.discounted_return([-1.0] * 3, 0.9) == pytest.approx(-(1 + 0.9 + 0.81))


def test_reward_is_negative_cost():
    """最优控制的"代价"和 RL 的"奖励"只差一个负号：每步 r = −Σ cost_terms（没撞车时）。"""
    env = tour.make_env()
    _, info = env.reset(seed=3)
    for _ in range(50):
        _, r, term, trunc, info = env.step(tour.rule_policy(info))
        assert not term
        assert r == pytest.approx(-sum(info["cost_terms"].values()), rel=1e-12)


def test_q_update_numbers_and_terminal():
    Q = np.zeros((2, 2))
    Q[1] = [4.0, 10.0]
    # 目标 = r + γ max Q(s') = -1 + 0.9*10 = 8，TD 误差 8，更新 0 + 0.5*8 = 4
    td = tour.q_update(Q, 0, 1, -1.0, 1, False, alpha=0.5, gamma=0.9)
    assert td == pytest.approx(8.0) and Q[0, 1] == pytest.approx(4.0)
    # 终止时不自举：目标 = r
    td = tour.q_update(Q, 0, 0, -100.0, 1, True, alpha=1.0, gamma=0.9)
    assert Q[0, 0] == pytest.approx(-100.0)


def test_q_learning_update_converges_to_q_star():
    """在已知解析解的两状态 MDP 上反复做 Q-learning 更新，收敛到 Q*（贝尔曼最优方程残差 → 0）。"""
    gamma = 0.9
    nxt = np.array([[0, 1], [1, 0]])           # 动作 0 留下，动作 1 换状态
    rew = np.array([[0.0, 0.0], [1.0, 0.0]])
    Q = np.zeros((2, 2))
    rng = np.random.default_rng(0)
    for k in range(60_000):
        s, a = int(rng.integers(2)), int(rng.integers(2))   # 均匀地试所有 (s, a)（完全随机行为也能学到最优）
        tour.q_update(Q, s, a, rew[s, a], nxt[s, a], False, alpha=0.05, gamma=gamma)
    Qs = tour.q_star_two_state(gamma)
    assert np.allclose(Q, Qs, atol=0.05)
    resid = np.abs(Qs - (rew + gamma * Qs[nxt].max(axis=2))).max()
    assert resid < 1e-12                       # 解析 Q* 确实满足贝尔曼最优方程


def test_rule_policy_and_table_match_acc_baseline():
    info = {"gap": 30.0, "gap_des": 27.5, "v_ego": 15.0, "v_lead": 14.0}
    a = acc_baseline(info["gap"], info["v_ego"], info["v_lead"])
    assert tour.ACTIONS[tour.rule_policy(info)] == tour.ACTIONS[np.argmin(np.abs(tour.ACTIONS - a))]
    table = tour.rule_action_table()
    ce, cd = tour.bin_centers(tour.E_EDGES), tour.bin_centers(tour.DV_EDGES)
    for i in (0, 3, 4, 8):
        for j in (0, 4, 7):
            # 用代表点构造一个状态：rule_policy 与表格一致
            v = 15.0
            inf = {"gap": 5 + 1.5 * v + ce[i], "gap_des": 5 + 1.5 * v, "v_ego": v, "v_lead": v + cd[j]}
            assert table[tour.discretize(inf)] == tour.rule_policy(inf)


def test_rule_beats_random_and_is_reproducible():
    seeds = tour.TEST_SEEDS[:10]
    rule = tour.evaluate(tour.rule_policy, seeds)
    rnd = tour.evaluate(tour.random_policy(np.random.default_rng(0)), seeds)
    assert not rule["collision"].any()
    assert rule["G"].mean() > -30 and rnd["G"].mean() < 10 * rule["G"].mean()
    a = tour.rollout(tour.rule_policy, seeds[0])
    b = tour.rollout(tour.rule_policy, seeds[0])
    assert a["G"] == b["G"] and np.allclose(a["gap"], b["gap"])
    assert a["G"] == pytest.approx(rule["G"][0])


def test_short_q_learning_learns_to_follow():
    """练 6 万步（约 400 个 episode）就应该远好于随机司机，而且几乎不撞车。"""
    out = tour.q_learning(seed=0, total_steps=60_000, eps=0.1, alpha=0.1,
                          eval_every=30_000, eval_seeds=tour.TEST_SEEDS[:5], snapshot_steps=[0, 30_000])
    seeds = tour.TEST_SEEDS[:10]
    q = tour.evaluate(tour.greedy_policy(out["Q"]), seeds)
    rnd = tour.evaluate(tour.random_policy(np.random.default_rng(1)), seeds)
    assert q["G"].mean() > 0.2 * rnd["G"].mean()         # 回报（负数）至少好 5 倍
    assert q["collision"].sum() <= 2
    assert out["ep_lengths"].sum() >= 60_000
    assert set(out["snapshots"]) == {0, 30_000}
    assert list(out["eval_x"]) == [0, 30_000, 60_000]
    assert out["visits"].sum() == out["ep_lengths"].sum()


def test_stage_cost_matches_env_reward():
    env = tour.make_env()
    _, info = env.reset(seed=11)
    a_prev = 0.0
    for k in range(30):
        act = k % tour.N_ACTIONS
        _, r, term, trunc, info = env.step(act)
        a = tour.ACTIONS[act]
        c = tour.stage_cost(info["gap"] - info["gap_des"], info["v_lead"] - info["v_ego"], a, a - a_prev, env)
        if not term:
            assert r == pytest.approx(-c, rel=1e-12)
        a_prev = a
        if term or trunc:
            break
