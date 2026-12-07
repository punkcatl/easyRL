"""第 04 课测试：验证 MC 方法的关键性质（不是只测"能跑"）。

- 回报计算、MC 预测收敛到用模型精确求出的 V^π；
- 首次访问无偏、每次访问在回合数少时有偏（单状态循环的解析结果）；
- 自写 21 点与 gymnasium Blackjack-v1(sab=True) 回报分布一致；精确解与书中数值、贝尔曼方程一致；
- MC 控制（ES / 离策略）学到接近最优的策略，ε = 0 会卡住；
- 普通 IS 无偏、加权 IS 一致且方差更小；无限方差例子里加权 IS 恒为 1。
"""
import numpy as np
import pytest

from rlcourse.algos import monte_carlo as mc
from rlcourse.algos import monte_carlo_blackjack as bj


# ---------------------------------------------------------------------------
# 回报与 MC 预测
# ---------------------------------------------------------------------------
def test_discounted_returns_by_hand():
    G = mc.discounted_returns([-1.0, -1.0, 10.0], gamma=0.9)
    # G_2 = 10，G_1 = −1 + 0.9·10 = 8，G_0 = −1 + 0.9·8 = 6.2
    assert np.allclose(G, [6.2, 8.0, 10.0])


def test_exact_v_pi_satisfies_bellman():
    env, policy, V = mc.parking_setup(0.3)
    T, R = env.matrices()
    live = ~env.terminal & ~env.wall
    backup = np.einsum("sa,as->s", policy, R) + np.einsum("sa,ast,t->s", policy, T, V)
    assert np.max(np.abs((backup - V)[live])) < 1e-9


def test_sampler_matches_model_episode_length():
    env, policy, _ = mc.parking_setup(0.3)
    eta = mc.expected_visits(env, policy)            # 期望回合长度 = Σ η(s)
    sampler = mc.EpisodeSampler(env, policy)
    rng = np.random.default_rng(0)
    L = np.array([len(sampler.sample(rng)[0]) for _ in range(3000)])
    assert abs(L.mean() - eta.sum()) < 4 * L.std() / np.sqrt(len(L))


@pytest.mark.parametrize("first_visit", [True, False])
def test_mc_prediction_converges_to_exact(first_visit):
    env, policy, V = mc.parking_setup(0.3)
    sampler = mc.EpisodeSampler(env, policy)
    rng = np.random.default_rng(1)
    episodes = [sampler.sample(rng) for _ in range(3000)]
    Vh, N, _ = mc.mc_prediction(episodes, env.n_states, 1.0, first_visit)
    G0 = np.array([sum(r) for _, _, r in episodes])
    se = G0.std() / np.sqrt(len(G0))
    assert abs(Vh[env.start] - V[env.start]) < 4 * se       # 入口：误差在 4 个标准误之内
    mu = mc.expected_visits(env, policy)
    mu /= mu.sum()
    assert mc.weighted_rms(Vh, V, mu) < 0.4                  # 按访问频率加权的整体误差也很小
    if first_visit:
        assert N[env.start] == 3000                          # 首次访问：每趟恰好 1 个回报
    else:
        assert N[env.start] > 3000                           # 每次访问：会绕回入口，回报个数更多


def _loop_episodes(n, p_end, rng):
    """单状态循环：每步奖励 1，以 p_end 结束。真值 V = 1/p_end。"""
    L = rng.geometric(p_end, size=n)
    return [([0] * l, [0] * l, [1.0] * l) for l in L]


def test_first_visit_unbiased_every_visit_biased():
    rng = np.random.default_rng(2)
    p = 0.5                                                   # 真值 V = 2
    first, every = [], []
    for ep in _loop_episodes(20000, p, rng):                  # 每次只用 1 个回合做估计
        first.append(mc.mc_prediction([ep], 1, 1.0, True)[0][0])
        every.append(mc.mc_prediction([ep], 1, 1.0, False)[0][0])
    first, every = np.array(first), np.array(every)
    se = first.std() / np.sqrt(len(first))
    assert abs(first.mean() - 2.0) < 4 * se                   # 首次访问：E[T] = 1/p = 2，无偏
    assert abs(every.mean() - 1.5) < 4 * every.std() / np.sqrt(len(every))   # 每次访问：E[(T+1)/2] = 1.5
    # 但每次访问是一致的：回合多了以后偏差消失
    many = _loop_episodes(20000, p, rng)
    assert abs(mc.mc_prediction(many, 1, 1.0, False)[0][0] - 2.0) < 0.05


# ---------------------------------------------------------------------------
# 21 点：模拟器与精确解
# ---------------------------------------------------------------------------
def test_book_value_of_is_state():
    # Sutton & Barto 例 5.4：目标策略（20、21 停牌）在 (软 13, 庄家 2) 的价值约 −0.27726
    assert abs(bj.is_true_value() - (-0.27726)) < 1e-3


def test_optimal_policy_matches_book_and_bellman():
    hit, J, Q = bj.optimal_policy()
    o = bj.obs_index
    # 图 5.2：硬 12 对庄家 4~6 停牌、对 2、3 要牌；硬 17 以上全停；软 18 对 9、10、A 要牌、对 2~8 停
    assert all(hit[o(12, d, 0)] == 0 for d in (4, 5, 6)) and all(hit[o(12, d, 0)] == 1 for d in (2, 3))
    assert all(hit[o(sc, d, 0)] == 0 for sc in range(17, 22) for d in range(1, 11))
    assert all(hit[o(18, d, 1)] == 1 for d in (9, 10, 1)) and all(hit[o(18, d, 1)] == 0 for d in range(2, 9))
    # 贝尔曼最优方程：Q*(硬 15, 10, 要牌) = Σ_k p(k) · [爆 ? −1 : max_a Q*(15+k)]
    V = Q.max(axis=1)
    rhs = sum(p * (-1.0 if 15 + k > 21 else V[o(15 + k, 10, 0)]) for k, p in bj.CARD_P.items())
    assert abs(Q[o(15, 10, 0), bj.HIT] - rhs) < 1e-12
    assert -0.06 < J < -0.03


def test_simulator_matches_exact_and_gymnasium():
    gym = pytest.importorskip("gymnasium")
    stick17 = np.array([float(bj.index_obs(s)[0] < 17) for s in range(bj.N_STATES)])
    J_exact = bj.policy_values(stick17)[0]
    task = bj.Blackjack()
    rng = np.random.default_rng(3)
    act = lambda s: int(stick17[s])
    G = np.array([sum(task.episode(rng, act)[2]) for _ in range(100_000)])
    assert abs(G.mean() - J_exact) < 4 * G.std() / np.sqrt(len(G))
    env = gym.make("Blackjack-v1", sab=True)
    env.reset(seed=4)
    Gg = []
    for _ in range(15_000):
        obs, _ = env.reset()
        done, g = False, 0.0
        while not done:
            obs, r, term, trunc, _ = env.step(int(stick17[bj.obs_index(*obs)]))
            g += r
            done = term or trunc
        Gg.append(g)
    Gg = np.array(Gg)
    assert abs(Gg.mean() - J_exact) < 4 * Gg.std() / np.sqrt(len(Gg))
    # 胜/平/负三种结果的比例也一致（逐项 4 个标准误）
    for v in (-1.0, 0.0, 1.0):
        p_sim, p_gym = np.mean(G == v), np.mean(Gg == v)
        assert abs(p_sim - p_gym) < 4 * np.sqrt(p_gym * (1 - p_gym) / len(Gg))


# ---------------------------------------------------------------------------
# MC 控制
# ---------------------------------------------------------------------------
def test_mc_es_learns_near_optimal():
    task = bj.Blackjack()
    Q, _ = mc.mc_control_es(task, 60_000, np.random.default_rng(5))
    J = bj.policy_values((np.argmax(Q, axis=1) == bj.HIT).astype(float))[0]
    dealer_rule = bj.policy_values(np.array([float(bj.index_obs(s)[0] < 17) for s in range(bj.N_STATES)]))[0]
    assert J > dealer_rule                                    # 比"学庄家 17 停"更好
    assert J > bj.optimal_policy()[1] - 0.03


def test_off_policy_control_and_no_exploration_failure():
    task = bj.Blackjack()
    Q_off, _ = mc.mc_control_off_policy(task, 60_000, np.random.default_rng(6))
    J_off = bj.policy_values((np.argmax(Q_off, axis=1) == bj.HIT).astype(float))[0]
    Q_0, _ = mc.mc_control_eps_soft(task, 60_000, 0.0, np.random.default_rng(6))
    J_0 = bj.policy_values((np.argmax(Q_0, axis=1) == bj.HIT).astype(float))[0]
    assert J_off > -0.075
    assert J_0 < -0.10                                       # 不探索：一些动作从没试过，卡在差策略上


def test_soft_policy_value_is_mixture():
    # ε-soft 策略的期望回报介于"全随机"和"贪心"之间，且 ε=0 时等于贪心
    hit, J_opt, Q = bj.optimal_policy()
    J_soft = bj.policy_values(bj.soft_hit_prob(Q, 0.2))[0]
    J_rand = bj.policy_values(np.full(bj.N_STATES, 0.5))[0]
    assert J_rand < J_soft < J_opt
    assert abs(bj.policy_values(bj.soft_hit_prob(Q, 0.0))[0] - J_opt) < 1e-12


# ---------------------------------------------------------------------------
# 重要性采样
# ---------------------------------------------------------------------------
def test_ordinary_is_unbiased_weighted_consistent_lower_variance():
    v = bj.is_true_value()
    rng = np.random.default_rng(7)
    rho, G = bj.sample_is_episodes(400_000, 0.5, rng)
    x = rho * G
    assert abs(x.mean() - v) < 4 * x.std() / np.sqrt(len(x))     # 普通 IS：单回合估计 ρG 就无偏
    assert abs(rho.mean() - 1.0) < 4 * rho.std() / np.sqrt(len(rho))  # E_b[ρ] = 1
    assert abs(mc.weighted_is(rho, G)[-1] - v) < 0.01            # 加权 IS：样本多时收敛到真值
    # 10 个回合时，加权 IS 的 MSE 明显小于普通 IS
    ois, wis, _ = bj.is_experiment(0.5, n_runs=300, n_episodes=10, seed=8)
    assert np.mean((wis[:, -1] - v) ** 2) < 0.8 * np.mean((ois[:, -1] - v) ** 2)


def test_is_estimators_match_definitions():
    rho = np.array([0.0, 2.0, 4.0, 0.0])
    G = np.array([1.0, -1.0, 1.0, 1.0])
    assert np.allclose(mc.ordinary_is(rho, G), [0.0, -1.0, 2.0 / 3, 0.5])
    assert np.allclose(mc.weighted_is(rho, G), [0.0, -1.0, 2.0 / 6, 2.0 / 6])


def test_infinite_variance_example():
    rng = np.random.default_rng(9)
    rho, G = mc.one_state_loop_is(200_000, rng)
    w = mc.weighted_is(rho, G)
    first = np.argmax(rho > 0)
    assert np.allclose(w[first:], 1.0)                           # 加权 IS：第一个非零回合之后恒为 1
    # 以"左"结束的回合比例 = 0.05 / 0.55
    assert abs(np.mean(G) - 0.05 / 0.55) < 4 * np.sqrt(0.09 * 0.91 / len(G))
    # E_b[ρG] = Σ_L 0.45^{L-1}·0.05·2^L = 1（无偏），但 E_b[(ρG)²] = Σ 0.45^{L-1}·0.05·4^L 发散（公比 1.8）
    L = np.arange(1, 400)
    assert abs(np.sum(0.45 ** (L - 1) * 0.05 * 2.0 ** L) - 1.0) < 1e-9
    assert 0.45 * 4 > 1
