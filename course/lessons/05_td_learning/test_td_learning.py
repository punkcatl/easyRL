"""第 05 课测试：验证 TD 预测与控制算法的关键性质（不是只测"能跑"）。"""
import numpy as np
import pytest

from rlcourse.algos import td
from rlcourse.envs import GridWorld, make_cliff


# ---------------------------------------------------------------------------
# TD 误差与目标
# ---------------------------------------------------------------------------
def test_td_target_and_error_numbers():
    # 正文里的例子：γ=0.9、下一状态价值 10、奖励 −1 → 目标 8
    assert td.td_target(-1.0, 10.0, 0.9, False) == pytest.approx(8.0)
    assert td.td_error(5.0, -1.0, 10.0, 0.9, False) == pytest.approx(3.0)
    # 终止时没有"以后"，目标只剩 r
    assert td.td_target(-1.0, 10.0, 0.9, True) == pytest.approx(-1.0)


def test_epsilon_greedy_probs_sum_and_ties():
    p = td.epsilon_greedy_probs(np.array([1.0, 3.0, 3.0, 0.0]), 0.2)
    assert p.sum() == pytest.approx(1.0)
    assert p[1] == pytest.approx(0.05 + 0.4) and p[2] == pytest.approx(0.05 + 0.4)
    assert p[0] == pytest.approx(0.05)


def test_epsilon_greedy_empirical_frequency():
    rng = np.random.default_rng(0)
    q = np.array([0.0, 1.0, 0.0, 0.0])
    acts = np.array([td.epsilon_greedy(q, 0.4, rng) for _ in range(20000)])
    freq = np.bincount(acts, minlength=4) / len(acts)
    assert np.allclose(freq, td.epsilon_greedy_probs(q, 0.4), atol=0.015)


# ---------------------------------------------------------------------------
# 随机游走：预测
# ---------------------------------------------------------------------------
def test_random_walk_episode_rewards():
    rng = np.random.default_rng(1)
    for _ in range(50):
        traj = td.random_walk_episode(rng)
        assert traj[0][0] == 3
        assert traj[-1][3] and all(not t[3] for t in traj[:-1])
        assert sum(t[1] for t in traj) == (1.0 if traj[-1][2] == 6 else 0.0)


@pytest.mark.parametrize("fn,alpha", [(td.td0_prediction, 0.05), (td.mc_prediction, 0.01)])
def test_prediction_converges_to_true_values(fn, alpha):
    """常数小步长下长期平均的估计 ≈ 真值 i/6（两种方法都无偏地收敛到 V^π 附近）。"""
    snaps_avg = []
    for seed in range(8):
        rms, snaps = fn(600, alpha, seed, snapshot_at=(600,))
        snaps_avg.append(snaps[600])
        assert rms[-1] < 0.12
    assert np.allclose(np.mean(snaps_avg, axis=0), td.RW_TRUE, atol=0.05)


def test_td_beats_mc_on_random_walk_within_100_episodes():
    """Sutton 图 6.2 的结论：同样 100 个 episode，TD(0) 的平均 RMS 误差（第 81–100 个 episode）比常数步长 MC 小。"""
    td_err = np.mean([td.td0_prediction(100, 0.1, s)[0][-20:].mean() for s in range(30)])
    mc_err = np.mean([td.mc_prediction(100, 0.02, s)[0][-20:].mean() for s in range(30)])
    assert td_err < mc_err


def test_batch_td_is_certainty_equivalence_and_mc_is_sample_mean():
    rng = np.random.default_rng(3)
    eps = [td.random_walk_episode(rng) for _ in range(6)]
    v_td = td.batch_prediction(eps, "td")
    v_mc = td.batch_prediction(eps, "mc")
    # MC 不动点：每个状态（每次访问）回报的样本平均；随机游走的回报 = 是否到右端
    for s in range(1, 6):
        G = [traj[-1][1] for traj in eps for (ss, _, _, _) in traj if ss == s]
        if G:
            assert v_mc[s - 1] == pytest.approx(np.mean(G), abs=1e-6)
    # TD 不动点：经验转移模型下的贝尔曼方程 V = r̄ + P̂ V（残差为 0）
    n = 5
    cnt = np.zeros((n + 2, n + 2))
    rsum = np.zeros(n + 2)
    for traj in eps:
        for s, r, s2, _ in traj:
            cnt[s, s2] += 1
            rsum[s] += r
    V = np.r_[0.0, v_td, 0.0]
    for s in range(1, n + 1):
        if cnt[s].sum() == 0:
            continue
        P = cnt[s] / cnt[s].sum()
        rbar = rsum[s] / cnt[s].sum()
        assert V[s] == pytest.approx(rbar + P @ V, abs=1e-6)


# ---------------------------------------------------------------------------
# 悬崖行走：控制
# ---------------------------------------------------------------------------
def test_q_learning_converges_to_q_star_on_cliff():
    """确定性环境 + α=0.5：Q-learning 学到的最优路径上的 Q 值应等于值迭代给出的 Q*。"""
    env = make_cliff()
    q_star = td.q_value_iteration(env, 1.0)
    assert q_star[env.start].max() == pytest.approx(-13.0)
    res = td.q_learning(env, 800, 0.5, 0.1, 1.0, seed=0)
    path = td.greedy_path(env, res.Q)
    assert len(path) - 1 == 13                                  # 最短路：贴着悬崖走
    assert td.cliff_adjacent_steps(env, path) == 10
    for s in path[:-1]:
        a = int(np.argmax(res.Q[s]))
        assert res.Q[s, a] == pytest.approx(q_star[s, a], abs=0.05)


def test_sarsa_takes_safer_path_than_q_learning():
    env = make_cliff()
    hug_s, hug_q, len_s = [], [], []
    for seed in range(6):
        ps = td.greedy_path(env, td.sarsa(env, 500, 0.5, 0.1, 1.0, seed).Q)
        pq = td.greedy_path(env, td.q_learning(env, 500, 0.5, 0.1, 1.0, seed).Q)
        assert env.terminal[pq[-1]]
        # 常数步长 α=0.5 时 SARSA 的 Q 表噪声较大，个别 seed 的贪心策略会在顶行原地撞墙（页面"失效模式"里讲）
        if not env.terminal[ps[-1]]:
            continue
        hug_s.append(td.cliff_adjacent_steps(env, ps))
        hug_q.append(td.cliff_adjacent_steps(env, pq))
        len_s.append(len(ps) - 1)
    assert len(hug_s) >= 4
    assert np.mean(hug_q) == 10                       # Q-learning：全部贴崖
    assert np.mean(hug_s) < 3                         # SARSA：基本离开悬崖边
    assert np.median(len_s) > 13                      # 绕远：比最短路长


def test_online_return_sarsa_better_than_q_learning():
    """训练中（带 ε 探索）的回报：SARSA 高于 Q-learning——Q-learning 贴崖走，探索时会掉下去。"""
    env = make_cliff()
    rs = np.mean([td.sarsa(env, 400, 0.5, 0.1, 1.0, s).returns[-150:].mean() for s in range(5)])
    rq = np.mean([td.q_learning(env, 400, 0.5, 0.1, 1.0, s).returns[-150:].mean() for s in range(5)])
    assert rs > rq + 5


def test_sarsa_and_expected_sarsa_target_q_of_eps_greedy_policy():
    """SARSA / Expected SARSA 在固定 ε 下估计的是 ε-贪心策略自身的 Q^π（同策略），而不是 Q*。

    用一个小网格（无悬崖）的长训练：学到的 Q 满足 Q ≈ Q^{π_ε}，其中 π_ε 由学到的 Q 自身导出。
    Expected SARSA 的目标没有抽样噪声，逐个 (s,a) 都对得上；SARSA 的目标多一层 a' 的抽样噪声，
    只检查各状态贪心动作上的值，并对 4 个 seed 取平均。
    """
    env = GridWorld(["S..", "...", "..G"])
    eps, gamma = 0.2, 0.9
    free = [s for s in range(env.n_states) if not env.terminal[s]]
    q_star = td.q_value_iteration(env, gamma)

    def q_pi_of(Q):
        probs = np.array([td.epsilon_greedy_probs(Q[s], eps) for s in range(env.n_states)])
        return td.q_policy_evaluation(env, probs, gamma)

    # Expected SARSA：所有非终止 (s,a) 都和 Q^π 一致
    res = td.expected_sarsa(env, 3000, 0.1, eps, gamma, seed=0)
    q_pi = q_pi_of(res.Q)
    assert np.max(np.abs(res.Q[free] - q_pi[free])) < 0.1
    # 同策略学到的值比 Q* 低（因为考虑了以后还会探索）
    assert res.Q[env.start].max() < q_star[env.start].max() - 0.2

    # SARSA：贪心动作上的值 ≈ Q^π，起点价值的多 seed 平均 ≈ Q^π 且明显低于 Q*
    starts, starts_pi = [], []
    for seed in range(4):
        res = td.sarsa(env, 3000, 0.05, eps, gamma, seed=seed)
        q_pi = q_pi_of(res.Q)
        g = res.Q.argmax(axis=1)
        assert max(abs(res.Q[s, g[s]] - q_pi[s, g[s]]) for s in free) < 0.3
        starts.append(res.Q[env.start].max())
        starts_pi.append(q_pi[env.start].max())
    assert abs(np.mean(starts) - np.mean(starts_pi)) < 0.1
    assert np.mean(starts) < q_star[env.start].max() - 0.2


def test_expected_sarsa_with_zero_eps_equals_q_learning_target():
    q = np.array([-3.0, -1.0, -2.0, -5.0])
    assert td.epsilon_greedy_probs(q, 0.0) @ q == pytest.approx(q.max())


@pytest.mark.parametrize("method", list(td.METHODS))
def test_truncation_still_bootstraps(method):
    """截断（步数上限）不是终止：目标仍要加 γQ(s',·)。

    走廊 "S..G"、每个 episode 只走 1 步就截断（永远到不了终点），α=1、γ=1。
    若把截断当终止，所有被更新过的 Q 都恰好是 −1；正确自举时“撞墙留在起点”的动作还要加上起点自己的价值（≤ −1），降到 −2 或更低。
    """
    env = GridWorld(["S..G"], max_steps=1)
    res = td.run_control(method, env, 200, 1.0, 0.5, 1.0, seed=0)
    assert np.all(res.lengths == 1)
    assert res.Q[env.start].min() < -1.5


def test_double_q_learns_cliff():
    env = make_cliff()
    res = td.double_q_learning(env, 800, 0.5, 0.1, 1.0, seed=1)
    path = td.greedy_path(env, res.Q)
    assert env.terminal[path[-1]]
    assert len(path) - 1 <= 17


def test_falls_per_episode_inverse():
    """由 (回报, 步数) 反推的掉崖次数，应等于训练时实际记录到的 −100 奖励次数。"""
    class CountFalls:
        def __init__(self, env):
            self.env, self.falls = env, []

        def __getattr__(self, name):
            return getattr(self.env, name)

        def reset(self, seed=None):
            self.falls.append(0)
            return self.env.reset(seed=seed)

        def step(self, a):
            out = self.env.step(a)
            self.falls[-1] += int(out[1] == -100.0)
            return out

    env = CountFalls(make_cliff())
    res = td.q_learning(env, 50, 0.5, 0.1, 1.0, seed=0)
    f = td.falls_per_episode(res.returns, res.lengths)
    assert np.allclose(f, env.falls)
    assert sum(env.falls) > 0                 # 确实发生过掉崖，测试不是空转


# ---------------------------------------------------------------------------
# 最大化偏差
# ---------------------------------------------------------------------------
def test_max_of_noisy_estimates_is_biased_but_double_is_not():
    single, double = td.max_of_noisy_estimates(10, 1, seed=0, n_trials=4000)
    assert single > 1.0                      # 10 个 N(−0.1, 1) 的最大值期望约 1.44
    assert abs(double - (-0.1)) < 0.06       # 双估计无偏


def test_double_q_reduces_maximization_bias():
    seeds = range(200)
    q_left = np.mean([td.maximization_bias_run(False, 100, s)[:50] for s in seeds])
    d_left = np.mean([td.maximization_bias_run(True, 100, s)[:50] for s in seeds])
    assert q_left > 0.3                      # Q-learning 早期大量走向"看起来更好"的左边
    assert d_left < q_left - 0.15


def test_slippery_cliff_optimal_path_leaves_edge():
    """练习二第 7 题的结论：悬崖加上 5% 打滑后，连 Q* 的贪心路径都离开悬崖边（执行误差进入了模型）。"""
    env = make_cliff(slip=0.05)
    q_star = td.q_value_iteration(env, 1.0, tol=1e-8)
    path = td.greedy_path(env, q_star)
    assert env.terminal[path[-1]]
    assert td.cliff_adjacent_steps(env, path) == 0
